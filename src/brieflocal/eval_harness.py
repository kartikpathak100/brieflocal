"""End-to-end 2-pass evaluation harness comparing Base vs v1 vs v2 QLoRA models."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from brieflocal.pipeline import GroundingReport, _looks_like_raw_dict, run_two_pass_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_JSON = PROJECT_ROOT / "benchmarks" / "finetune_eval_report.json"
DEFAULT_EVAL_MD = PROJECT_ROOT / "benchmarks" / "finetune_eval_report.md"


def _content_tokens(text: str) -> set[str]:
    stop = {"the", "and", "for", "with", "that", "this", "from", "into", "under", "only", "when", "after", "before"}
    return {t for t in re.findall(r"[a-z0-9]{3,}", text.lower()) if t not in stop}


def score_brief_output(
    scenario: dict[str, Any],
    rendered: str,
    grounded: dict[str, Any],
    report: GroundingReport,
    *,
    json_valid: bool = True,
) -> dict[str, Any]:
    """Deterministically score a rendered brief + grounded JSON against gold scenario references."""
    zero_raw_dict = (
        not any(_looks_like_raw_dict(line) for line in rendered.splitlines())
        and "{'owner'" not in rendered
        and '{"owner"' not in rendered
        and "{" not in rendered
        and "}" not in rendered
    )
    zero_dup_sections = (
        rendered.count("### TL;DR") == 1
        and rendered.count("### Root Blocker") == 1
        and rendered.count("### Key Decisions") == 1
        and rendered.count("### Action Items") == 1
    )

    gold_roots = scenario.get("grounded", {}).get("root_causes") or scenario.get("root_causes", [])
    pred_roots_text = " ".join(grounded.get("root_causes", [])) + " " + rendered.split("### Key Decisions")[0]
    gold_root_tokens = _content_tokens(" ".join(gold_roots))
    pred_root_tokens = _content_tokens(pred_roots_text)
    if gold_root_tokens:
        root_recall = len(gold_root_tokens & pred_root_tokens) / len(gold_root_tokens)
        root_cause_hit = root_recall >= 0.25 and "no explicit root blocker recorded" not in rendered.lower()
    else:
        root_cause_hit = True

    gold_actions = scenario.get("grounded", {}).get("action_items") or scenario.get("action_items", [])
    gold_owners = {str(a.get("owner", "")).strip().lower() for a in gold_actions if str(a.get("owner", "")).strip()}
    pred_owners = {str(a.get("owner", "")).strip().lower() for a in grounded.get("action_items", [])}
    if gold_owners:
        owner_accuracy = round(len(gold_owners & pred_owners) / len(gold_owners), 4)
    else:
        owner_accuracy = 1.0

    grounding_clean = (
        report.ungrounded_owners_dropped == 0
        and report.ungrounded_deadlines_cleared == 0
        and report.ungrounded_claims_dropped == 0
        and not report.tldr_fallback_used
    )

    failure_reasons: list[str] = []
    if not json_valid:
        failure_reasons.append("pass1_json_fallback")
    if not zero_raw_dict:
        failure_reasons.append("raw_dict_leak")
    if not zero_dup_sections:
        failure_reasons.append("dup_section")
    if not root_cause_hit:
        failure_reasons.append("missed_root_cause")
    if owner_accuracy < 1.0:
        failure_reasons.append("owner_mismatch")
    if not grounding_clean:
        failure_reasons.append("grounding_filtered")

    composite = round(
        (
            0.20 * float(json_valid)
            + 0.20 * float(zero_raw_dict)
            + 0.15 * float(zero_dup_sections)
            + 0.20 * float(root_cause_hit)
            + 0.15 * owner_accuracy
            + 0.10 * float(grounding_clean)
        )
        * 100.0,
        2,
    )
    return {
        "title": scenario.get("title", "Scenario"),
        "json_valid": json_valid,
        "zero_raw_dict": zero_raw_dict,
        "zero_dup_sections": zero_dup_sections,
        "root_cause_hit": root_cause_hit,
        "owner_accuracy": owner_accuracy,
        "grounding_clean": grounding_clean,
        "composite_score": composite,
        "failure_reasons": failure_reasons,
    }


def evaluate_mlx_model(
    label: str,
    model_path: Path,
    heldout_scenarios: list[dict[str, Any]],
    *,
    adapter_path: Path | None = None,
) -> dict[str, Any]:
    """Run real Apple MLX Metal 2-pass inference on held-out scenarios and aggregate metrics."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    model, tokenizer = load(
        str(model_path),
        adapter_path=str(adapter_path) if adapter_path is not None else None,
    )

    mx.reset_peak_memory()
    per_case: list[dict[str, Any]] = []
    all_failures: list[str] = []
    latencies: list[float] = []
    tps_list: list[float] = []

    for scen in heldout_scenarios:
        json_tracker = {"used_fallback": False}

        def complete_fn(
            prompt: str,
            system: str = "",
            max_tokens: int = 1024,
            temperature: float = 0.0,
            prefill: str = "",
        ) -> str:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
            formatted = (
                tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + prefill
            )
            out = generate(
                model,
                tokenizer,
                prompt=formatted,
                max_tokens=int(max_tokens),
                sampler=make_sampler(temp=max(0.0, float(temperature))),
                logits_processors=make_logits_processors(repetition_penalty=1.05, repetition_context_size=48),
                verbose=False,
            )
            full_out = prefill + out
            if prefill.startswith("{"):
                # Track whether Pass 1 produced balanced JSON cleanly
                if "}" not in full_out:
                    json_tracker["used_fallback"] = True
            return full_out

        t0 = time.perf_counter()
        rendered, grounded, report = run_two_pass_pipeline(scen["transcript"], complete_fn=complete_fn)
        elapsed = max(0.001, time.perf_counter() - t0)
        toks = len(tokenizer.encode(rendered))
        latencies.append(elapsed)
        tps_list.append(toks / elapsed)

        scored = score_brief_output(
            scen,
            rendered,
            grounded,
            report,
            json_valid=not json_tracker["used_fallback"],
        )
        scored["latency_sec"] = round(elapsed, 2)
        per_case.append(scored)
        all_failures.extend(scored["failure_reasons"])

    peak_mb = round(mx.get_peak_memory() / (1024 * 1024), 2)
    del model
    mx.clear_cache()

    n = max(1, len(per_case))
    return {
        "label": label,
        "model_path": str(model_path),
        "adapter_path": str(adapter_path) if adapter_path else None,
        "cases_evaluated": len(per_case),
        "composite_score": round(sum(c["composite_score"] for c in per_case) / n, 2),
        "json_valid_pct": round(100.0 * sum(1 for c in per_case if c["json_valid"]) / n, 1),
        "zero_raw_dict_pct": round(100.0 * sum(1 for c in per_case if c["zero_raw_dict"]) / n, 1),
        "zero_dup_section_pct": round(100.0 * sum(1 for c in per_case if c["zero_dup_sections"]) / n, 1),
        "root_cause_hit_pct": round(100.0 * sum(1 for c in per_case if c["root_cause_hit"]) / n, 1),
        "owner_accuracy_pct": round(100.0 * sum(c["owner_accuracy"] for c in per_case) / n, 1),
        "grounding_clean_pct": round(100.0 * sum(1 for c in per_case if c["grounding_clean"]) / n, 1),
        "avg_latency_sec": round(sum(latencies) / n, 2),
        "avg_tokens_per_sec": round(sum(tps_list) / n, 2),
        "peak_memory_mb": peak_mb,
        "failure_patterns": sorted(set(all_failures)),
        "cases": per_case,
    }


def format_eval_markdown(results: list[dict[str, Any]]) -> str:
    """Format Base vs v1 vs v2 fine-tuning evaluation results into a Markdown table."""
    lines = [
        "# BriefLocal QLoRA Fine-Tuning & Retraining Evaluation (Apple Silicon Metal)",
        "",
        "| Model Variant | Composite | JSON Valid | Zero Dict Leaks | Zero Dup Sections | Root-Cause Recall | Owner Accuracy | Avg Latency | Peak RAM |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| **{r['label']}** | `{r['composite_score']}%` | `{r['json_valid_pct']}%` | "
            f"`{r['zero_raw_dict_pct']}%` | `{r['zero_dup_section_pct']}%` | "
            f"`{r['root_cause_hit_pct']}%` | `{r['owner_accuracy_pct']}%` | "
            f"`{r['avg_latency_sec']}s` | `{r['peak_memory_mb']} MB` |"
        )
    lines.append("")
    return "\n".join(lines)


def save_eval_report(
    results: list[dict[str, Any]],
    json_path: Path = DEFAULT_EVAL_JSON,
    md_path: Path = DEFAULT_EVAL_MD,
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    md_path.write_text(format_eval_markdown(results), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BriefLocal base and LoRA adapters")
    parser.add_argument("--label", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--heldout", type=Path, default=PROJECT_ROOT / "training_data" / "heldout_scenarios.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    heldout = json.loads(args.heldout.read_text(encoding="utf-8"))
    res = evaluate_mlx_model(args.label, args.model, heldout, adapter_path=args.adapter)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
