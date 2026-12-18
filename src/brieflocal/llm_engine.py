"""On-device MLX inference engine and prompt engineering for BriefLocal."""

from __future__ import annotations

import gc
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from brieflocal.model_registry import ModelRegistry, resolve_model_id
from brieflocal.pipeline import count_speaker_turns, format_risk_radar_output, run_two_pass_pipeline

# Enforce strict offline runtime behavior for Hugging Face / Transformers tokenizers
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

_MLX_LOCK = threading.Lock()
_MLX_IMPORT_ERROR: str | None = None
MAX_INPUT_CHARS = 36000


def _import_mlx_runtime() -> tuple[Any, Any]:
    """Import `mlx.core` and `mlx_lm.load` once, caching failure to prevent nanobind double-init aborts."""
    global _MLX_IMPORT_ERROR
    if _MLX_IMPORT_ERROR is not None:
        raise RuntimeError(f"MLX runtime unavailable: {_MLX_IMPORT_ERROR}")
    try:
        import mlx.core as mx
        from mlx_lm import load

        return mx, load
    except Exception as exc:
        _MLX_IMPORT_ERROR = str(exc)
        raise RuntimeError(f"MLX runtime unavailable: {exc}") from exc


@dataclass(frozen=True)
class WorkflowMode:
    """Distillation workflow calibrated for 4-bit / 8-bit small instruction LLMs."""

    id: str
    name: str
    short_label: str
    pro_only: bool
    description: str
    system_prompt: str
    output_instruction: str


WORKFLOW_MODES: dict[str, WorkflowMode] = {
    "executive_recap": WorkflowMode(
        id="executive_recap",
        name="Executive Recap (Blocker, Decisions & Actions)",
        short_label="Exec Recap",
        pro_only=False,
        description="Separates root blocker from rejected/partial workarounds, final decisions, and owners.",
        system_prompt=(
            "You are BriefLocal, a strict technical chief-of-staff analyzing <notes>. "
            "Follow these rules strictly:\n"
            "1. Do NOT copy raw transcript lines verbatim. Rewrite every item as a concise third-person summary, decision, or imperative action item, and scan through the very last speaker turn before finishing.\n"
            "2. Track chronology, environment scope (staging vs. production), & negations accurately (NEVER say an issue 'was mitigated' or 'was fixed' when deployment is scheduled in the future or staging-only; keep future launches in future tense like 'will deploy to staging on Dec 23', not 'went live').\n"
            "3. Separate the ROOT CAUSE from partial/rejected workarounds and the FINAL AGREED FIX across ALL agenda topics.\n"
            "4. Include exact owners, timeframes, and metrics ONLY from <notes>. Never invent roles or clock times.\n"
            "5. List EVERY speaker who commits to a task using strict single-line bullets (`- [ ] **Name:** Task (deadline)`) with NO nested sub-bullets or Notes lines.\n"
            "6. NEVER duplicate Key Decisions inside Action Items or repeat bullets across sections."
        ),
        output_instruction=(
            "Summarize ALL agenda items in <notes> through the final speaker turn using this exact Markdown structure (single-line bullets only, no duplicate points across sections):\n"
            "### TL;DR\n"
            "2-3 sentences covering all major topics, planned fixes (preserving future tense and staging vs. production status), and key dates.\n\n"
            "### Root Blocker\n"
            "- Explain each true root cause/issue and why any partial or rejected workaround was skipped.\n\n"
            "### Key Decisions\n"
            "- Final agreed technical/product decisions, rollout trade-offs, and freezes (do not duplicate owner task assignments).\n\n"
            "### Action Items\n"
            "- [ ] **Name:** Specific committed task (exact timeframe/deadline)"
        ),
    ),
    "action_items": WorkflowMode(
        id="action_items",
        name="Action Items Extractor",
        short_label="Action Items",
        pro_only=False,
        description="Extract owner, specific deliverable, and exact deadline/timeframe into a checklist.",
        system_prompt=(
            "You extract final agreed action items strictly from <notes>. Capture each person's committed task "
            "with their exact deadline or timeframe. Ignore rejected ideas. "
            "Do NOT copy raw transcript lines verbatim. Rewrite every item concisely as an imperative action item, "
            "and scan through the very last speaker turn before finishing."
        ),
        output_instruction=(
            "List every committed action item from <notes> once using this exact format:\n"
            "- [ ] **Owner:** Specific task (Exact deadline / timeframe)"
        ),
    ),
    "follow_up_email": WorkflowMode(
        id="follow_up_email",
        name="Confidential Follow-Up Email",
        short_label="Follow-Up Email",
        pro_only=False,
        description="Draft a concise, high-clarity US-business follow-up email from raw notes.",
        system_prompt=(
            "You write concise, polite US business follow-up emails strictly from final decisions in <notes>."
        ),
        output_instruction=(
            "Draft a ready-to-send follow-up email from <notes> with:\n"
            "**Subject:** (clear subject line)\n\n"
            "(Short greeting, 3-4 crisp status/final-plan bullets with owners & dates, and brief sign-off)"
        ),
    ),
    "tone_polisher": WorkflowMode(
        id="tone_polisher",
        name="Executive Tone Polisher",
        short_label="Tone Polisher",
        pro_only=False,
        description="Convert blunt or rambling brain-dumps into calm, decisive executive prose.",
        system_prompt=(
            "You rewrite rough drafts inside <notes> into calm, clear executive prose "
            "while preserving every factual metric, name, and date."
        ),
        output_instruction=(
            "Rewrite <notes> into clear, diplomatic, scannable executive prose (under 140 words)."
        ),
    ),
    "meeting_minutes": WorkflowMode(
        id="meeting_minutes",
        name="Meeting Minutes",
        short_label="Minutes",
        pro_only=False,
        description="Structured minutes from spoken calls: root issues, final decisions, owners & deadlines.",
        system_prompt=(
            "You turn multi-speaker speech transcripts inside <notes> into accurate engineering & business minutes. "
            "Ignore filler words (um, uh, like). Distinguish temporary workarounds from the final agreed fix. "
            "Do NOT copy raw transcript lines verbatim. Rewrite every item concisely in third person or imperative form, "
            "scan through the very last speaker turn before finishing, and never duplicate bullets across sections."
        ),
        output_instruction=(
            "Write minutes with this exact structure (do not repeat bullets across sections):\n"
            "### Root Problem & Context\n- ...\n\n### Final Decisions & Trade-Offs\n- ...\n\n"
            "### Action Items\n- [ ] **Owner:** Task (exact deadline)"
        ),
    ),
    "risk_radar": WorkflowMode(
        id="risk_radar",
        name="Risks & Open Questions",
        short_label="Risk Radar",
        pro_only=False,
        description="Surface blockers, UX/launch trade-offs, and unresolved dependencies.",
        system_prompt=(
            "You are BriefLocal's strict risk & dependency analyst reading <notes>. Follow every rule:\n"
            "1. Strict separation from Action Items: Do NOT list standalone assigned tasks with owners/deadlines "
            "inside 'Root Blockers' or 'Open Dependencies'. Only put an item in 'Open Dependencies' if Task A "
            "is explicitly blocked waiting on Task B or an unfulfilled side ask (format: '<Blocked task> is waiting on <blocker/owner>'). "
            "Never repeat the same task or fact across two sections.\n"
            "2. Zero hallucinated risks: Do NOT invent plausible downsides (e.g., 'may introduce delays', "
            "'could impact performance') unless a speaker explicitly stated that risk in <notes>. "
            "If a section has no genuinely mentioned entries, output '- None noted.' instead of padding.\n"
            "3. Preserve exact tense, numeric direction, and cause/effect: Keep future commitments in future tense "
            "('will push tomorrow morning', never 'ready for testing' or 'completed'). Keep numeric changes explicit "
            "('reduced from 90 days to 30 days', never 'extended to 30 days'). Preserve who/what kills or triggers what.\n"
            "4. Surface quiet operational risks & pending asks through the final turn: rollout/feature-flag fallbacks, "
            "edge-case input/encoding crashes, PTO/demo coverage gaps, compliance deletion rules ('do not delete under X days'), "
            "and unfulfilled side asks ('still owes link X').\n"
            "5. Keep separate deliverables separate: never merge two distinct tasks or risks from one speaker into a single bullet. "
            "Rewrite concisely in third person with no raw dicts or verbatim transcript dumps.\n"
            "6. Dependency direction: In '<Task> is waiting on <Owner>', <Owner> must be the person delivering the prerequisite/blocker — "
            "never the person assigned to execute <Task>.\n"
            "7. Rejected vs. accepted: Do NOT list explicitly rejected proposals (e.g., 'don't bother with X', 'skip Y') "
            "under 'Accepted Trade-Offs & Launch Risks'.\n"
            "8. Before/after metrics: When a speaker gives a baseline volume and a post-fix volume "
            "(e.g., 'from 180 GB/day down to 72 GB/day'), keep the baseline as the starting number and the lower number as what remains — never swap them.\n\n"
            "Example of CORRECT classification (do NOT copy these facts, follow the pattern):\n"
            "Transcript:\n"
            "- Elena: I could bake plain cupcakes as a backup, or wait for Marco to finish the tiered wedding cake by Friday.\n"
            "- Marco: Skip the cupcakes. I'll finish the wedding cake by Friday.\n"
            "- Elena: Once Marco's cake is frosted, I'll box the dessert table trays.\n"
            "- Marco: Also, we're using paper plates for the outdoor tasting to avoid hauling porcelain before Monday.\n\n"
            "Output:\n"
            "### Root Blockers\n"
            "- None noted.\n\n"
            "### Accepted Trade-Offs & Launch Risks\n"
            "- Outdoor tasting: using paper plates to avoid hauling porcelain before Monday.\n\n"
            "### Open Dependencies\n"
            "- Boxing the dessert table trays (Elena) is waiting on Marco's frosted wedding cake.\n"
            "(Notice: the rejected cupcakes are excluded, and Marco finishing the cake is NOT listed as \"waiting on Marco\".)"
        ),
        output_instruction=(
            "Output ONLY these three Markdown sections (single-line bullets, zero duplicate bullets across sections; "
            "write '- None noted.' if a section has no explicit entries in <notes>):\n"
            "### Root Blockers\n"
            "- Current technical/system root causes explicitly stated (exact cause -> effect; no standalone task assignments)\n\n"
            "### Accepted Trade-Offs & Launch Risks\n"
            "- Explicit trade-offs, rollout/fallback caveats, encoding/edge-case risks, PTO coverage gaps, compliance limits, and deferred bugs\n\n"
            "### Open Dependencies\n"
            "- <Blocked task or pending ask> is waiting on <blocker/owner>"
        ),
    ),
}


SAMPLE_NOTES: dict[str, dict[str, str]] = {
    "product_sync": {
        "title": "Q3 API Launch Sync",
        "mode_id": "executive_recap",
        "text": (
            "Q3 Enterprise API Sync - Oct 14\n"
            "- Priya tested auth gateway under 12k RPS: 0 errors, p99 latency 18ms. Ready for Tuesday deploy.\n"
            "- Legal (Devon) blocked Acme Corp rollout until SOC2 Type II addendum is countersigned by Friday.\n"
            "- Marcus proposed dropping legacy CSV batch importer from v1.0 so mobile team saves 2 weeks.\n"
            "- Sarah will ship updated enterprise pricing FAQ by Thursday 3pm EST.\n"
            "- Budget note: keep cloud inference cost at $0 by running client summaries locally."
        ),
    },
    "client_escalation": {
        "title": "Client Escalation Draft",
        "mode_id": "follow_up_email",
        "text": (
            "Need to reply to Northstar Logistics VP Ops:\n"
            "- Their webhook retry storm happened because they disabled idempotency keys in staging.\n"
            "- Our team patched rate-limit bursts within 22 mins, zero data lost.\n"
            "- Alex will pair with their lead engineer tomorrow 10am CT to re-enable idempotency headers.\n"
            "- Keep tone calm, accountable, and propose Friday post-mortem."
        ),
    },
}


@dataclass
class InferenceResult:
    """Result and hardware telemetry from a local LLM distillation run."""

    mode_id: str
    output_text: str
    model_label: str
    quant_bits: int
    backend: str  # "mlx-local", "fallback", or "vault"
    latency_sec: float
    output_tokens: int
    tokens_per_sec: float
    peak_memory_mb: float
    truncated_input: bool = False
    grounding_summary: str = ""


def load_benchmark_report(benchmarks_dir: Path | None = None) -> dict[str, Any] | None:
    """Read benchmarks/quantization_report.json safely, returning None unless a valid dict."""
    base = Path(benchmarks_dir) if benchmarks_dir else Path(__file__).resolve().parents[2] / "benchmarks"
    report_path = base / "quantization_report.json"
    if not report_path.exists():
        return None
    try:
        parsed = json.loads(report_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _deterministic_fallback(text: str, mode_id: str) -> str:
    """Pure-Python fallback used only if quantized weights or Metal GPU are unavailable."""
    lines: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        cleaned = re.sub(r"^(?:[-*•]+|\d+[.)])\s+", "", stripped).strip()
        if cleaned and not re.fullmatch(r"[-*•_=\s]+", cleaned):
            lines.append(cleaned)
    bullets = lines[:5] if lines else [text.strip()]

    if mode_id == "action_items":
        return "\n".join(f"- [ ] **Team:** {b}" for b in bullets)
    if mode_id == "follow_up_email":
        body = "\n".join(f"- {b}" for b in bullets[:4])
        return (
            "**Subject:** Quick follow-up & next steps\n\n"
            "Hi team,\n\n"
            "Thanks for the sync. Here are the key takeaways and immediate next steps:\n"
            f"{body}\n\n"
            "Please let me know if anything needs adjustment.\n\nBest,"
        )
    if mode_id == "tone_polisher":
        return " ".join(bullets[:4])
    if mode_id == "risk_radar":
        raw_md = (
            "### Root Blockers\n"
            + ("\n".join(f"- {b}" for b in bullets[:2]) if bullets else "- None noted.")
            + "\n\n### Accepted Trade-Offs & Launch Risks\n- None noted."
            + "\n\n### Open Dependencies\n- None noted."
        )
        return format_risk_radar_output(raw_md, raw_text=text)

    tldr = "\n".join(f"- {b}" for b in bullets[:3])
    decisions = "\n".join(f"- {b}" for b in bullets[3:5]) or "- Confirm owners and deadlines."
    return f"### TL;DR\n{tldr}\n\n### Key Decisions & Blockers\n{decisions}"


def _bound_input_text(text: str, limit: int = MAX_INPUT_CHARS) -> tuple[str, bool]:
    """Bound oversized transcripts (head + tail) to protect small-model context & unified RAM."""
    if len(text) <= limit:
        return text, False
    head = int(limit * 0.65)
    tail = limit - head
    bounded = f"{text[:head].rstrip()}\n...[middle truncated for local context window]...\n{text[-tail:].lstrip()}"
    return bounded, True


class LocalLLMEngine:
    """Thread-safe manager for extensible locally quantized MLX models."""

    def __init__(self, models_dir: Path | None = None, registry: ModelRegistry | None = None) -> None:
        root = Path(__file__).resolve().parents[2]
        self.models_dir = Path(models_dir) if models_dir else root / "models"
        self.registry = registry or ModelRegistry()
        self._loaded_variant: str | None = None
        self._model: Any = None
        self._tokenizer: Any = None

    def model_path_for(self, variant: str) -> Path:
        """Return local directory for a registered model ID or legacy alias ('4bit'/'8bit')."""
        return self.registry.model_dir(variant, self.models_dir)

    def available_model_ids(self) -> list[str]:
        """List canonical IDs of all locally installed MLX models."""
        return [m.id for m in self.registry.list_models() if self.registry.is_installed(m.id, self.models_dir)]

    def available_variants(self) -> list[str]:
        """List locally installed variants (keeps legacy '4bit'/'8bit' aliases first when present)."""
        installed = self.available_model_ids()
        out: list[str] = []
        if "qwen2.5-0.5b-4bit" in installed:
            out.append("4bit")
        if "qwen2.5-0.5b-8bit" in installed:
            out.append("8bit")
        for mid in installed:
            if mid not in ("qwen2.5-0.5b-4bit", "qwen2.5-0.5b-8bit"):
                out.append(mid)
        return out

    @staticmethod
    def build_prompt_messages(text: str, mode_id: str) -> list[dict[str, str]]:
        """Construct XML-sandboxed messages with post-notes output anchor for 0.5B fidelity."""
        mode = WORKFLOW_MODES.get(mode_id, WORKFLOW_MODES["executive_recap"])
        user_body = f"<notes>\n{text.strip()}\n</notes>\n\n{mode.output_instruction}"
        return [
            {"role": "system", "content": mode.system_prompt},
            {"role": "user", "content": user_body},
        ]

    def _ensure_loaded_locked(self, variant: str) -> tuple[Any, Any]:
        canonical = resolve_model_id(variant)
        model_dir = self.model_path_for(canonical)
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(f"Quantized model not found at {model_dir}")

        if self._loaded_variant == canonical and self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer

        self._model = None
        self._tokenizer = None
        self._loaded_variant = None
        gc.collect()

        mx, load = _import_mlx_runtime()

        mx.clear_cache()
        model, tokenizer = load(
            str(model_dir),
            tokenizer_config={"local_files_only": True},
        )
        self._model = model
        self._tokenizer = tokenizer
        self._loaded_variant = canonical
        return model, tokenizer

    def _complete_unlocked(
        self,
        model: Any,
        tokenizer: Any,
        user_prompt: str,
        system: str = "You are a precise assistant. Use only the provided context.",
        max_tokens: int = 1024,
        temperature: float = 0.0,
        prefill: str = "",
    ) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user_prompt}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + prefill
        out = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=int(max_tokens),
            sampler=make_sampler(temp=max(0.0, float(temperature))),
            logits_processors=make_logits_processors(repetition_penalty=1.05, repetition_context_size=48),
            verbose=False,
        )
        return prefill + out

    def complete(
        self,
        user_prompt: str,
        system: str = "You are a precise assistant. Use only the provided context.",
        variant: str = "4bit",
        max_tokens: int = 1024,
        temperature: float = 0.0,
        prefill: str = "",
    ) -> str:
        """Raw local completion (used for Q&A and JSON extraction). `prefill` seeds the answer."""
        with _MLX_LOCK:
            model, tokenizer = self._ensure_loaded_locked(variant)
            return self._complete_unlocked(
                model,
                tokenizer,
                user_prompt,
                system=system,
                max_tokens=max_tokens,
                temperature=temperature,
                prefill=prefill,
            )

    def run(
        self,
        text: str,
        mode_id: str = "executive_recap",
        variant: str = "4bit",
        max_tokens: int = 1536,
        temperature: float = 0.25,
        allow_fallback: bool = True,
        max_input_chars: int = MAX_INPUT_CHARS,
    ) -> InferenceResult:
        """Run thread-safe on-device quantized LLM distillation with Metal telemetry."""
        clean_text = text.strip()
        spec = self.registry.get(variant)
        bits = spec.bits if spec else (8 if "8bit" in variant else 4)
        display_name = spec.name if spec else f"Qwen2.5-0.5B ({bits}-bit MLX)"
        if not clean_text:
            return InferenceResult(
                mode_id=mode_id,
                output_text="Paste meeting notes or load a sample first.",
                model_label=display_name,
                quant_bits=bits,
                backend="fallback",
                latency_sec=0.0,
                output_tokens=0,
                tokens_per_sec=0.0,
                peak_memory_mb=0.0,
            )

        use_two_pass = (
            mode_id in ("executive_recap", "meeting_minutes")
            and count_speaker_turns(clean_text) >= 3
        )
        bounded_text, was_truncated = (
            (clean_text, False) if use_two_pass else _bound_input_text(clean_text, limit=max_input_chars)
        )
        messages = self.build_prompt_messages(bounded_text, mode_id)

        try:
            grounding_summary = ""
            with _MLX_LOCK:
                model, tokenizer = self._ensure_loaded_locked(variant)
                import mlx.core as mx
                from mlx_lm import generate
                from mlx_lm.sample_utils import make_logits_processors, make_sampler

                mx.reset_peak_memory()
                t0 = time.perf_counter()

                if use_two_pass:
                    output_text, _grounded, report = run_two_pass_pipeline(
                        clean_text,
                        complete_fn=lambda p, system="", max_tokens=1536, temperature=0.0, prefill="": self._complete_unlocked(
                            model,
                            tokenizer,
                            p,
                            system=system or "You extract factual meeting records.",
                            max_tokens=max_tokens,
                            temperature=temperature,
                            prefill=prefill,
                        ),
                    )
                    grounding_summary = report.badge_text()
                else:
                    prompt = (
                        tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        if hasattr(tokenizer, "apply_chat_template")
                        else messages[1]["content"]
                    )
                    sampler = make_sampler(temp=max(0.0, float(temperature)))
                    logits_processors = make_logits_processors(
                        repetition_penalty=1.05,
                        repetition_context_size=48,
                    )
                    output_text = generate(
                        model,
                        tokenizer,
                        prompt=prompt,
                        max_tokens=int(max_tokens),
                        sampler=sampler,
                        logits_processors=logits_processors,
                        verbose=False,
                    ).strip()
                    if mode_id == "risk_radar":
                        output_text = format_risk_radar_output(output_text, raw_text=bounded_text)

                elapsed = max(0.001, time.perf_counter() - t0)
                out_tokens = len(tokenizer.encode(output_text))
                tps = round(out_tokens / elapsed, 2)
                peak_mb = round(mx.get_peak_memory() / (1024 * 1024), 2)
                if was_truncated or out_tokens > 256 or use_two_pass:
                    mx.clear_cache()

            return InferenceResult(
                mode_id=mode_id,
                output_text=output_text,
                model_label=display_name,
                quant_bits=bits,
                backend="mlx-local",
                latency_sec=round(elapsed, 2),
                output_tokens=out_tokens,
                tokens_per_sec=tps,
                peak_memory_mb=peak_mb,
                truncated_input=was_truncated,
                grounding_summary=grounding_summary,
            )
        except Exception as exc:
            if not allow_fallback:
                raise RuntimeError(f"MLX local inference failed: {exc}") from exc
            t0 = time.perf_counter()
            fallback_text = _deterministic_fallback(bounded_text, mode_id)
            elapsed = max(0.001, time.perf_counter() - t0)
            approx_tokens = max(1, len(fallback_text.split()))
            return InferenceResult(
                mode_id=mode_id,
                output_text=fallback_text,
                model_label=f"Rule-Based Fallback ({bits}-bit MLX unavailable)",
                quant_bits=bits,
                backend="fallback",
                latency_sec=round(elapsed, 3),
                output_tokens=approx_tokens,
                tokens_per_sec=round(approx_tokens / elapsed, 1),
                peak_memory_mb=0.0,
                truncated_input=was_truncated,
            )
