"""Local MLX QLoRA dataset synthesis, validation, training, retraining, and adapter fusion."""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from brieflocal.pipeline import (
    _PASS1_PROMPT,
    _PASS1_SYSTEM,
    _canonical_time_tokens,
    _coerce_pass1_record,
    _looks_like_raw_dict,
    _sanitize_tldr,
    _ungrounded_explicit_time_tokens,
    count_speaker_turns,
    ground_check,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "training_data"
DEFAULT_ADAPTERS_DIR = PROJECT_ROOT / "adapters"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

PASS2_TLDR_SYSTEM = (
    "Write only two plain prose sentences for a TL;DR. Never include headings or bullet lists."
)

# Built-in gold scenarios including the real user audit transcripts + anti-hallucination traps
BUILTIN_GOLD_SCENARIOS: list[dict[str, Any]] = [
    {
        "domain": "API Launch & Latency Triage",
        "title": "Dashboard Telemetry Query Latency Launch Gate",
        "transcript": (
            "Rohan: Guys, are we all on? Mute your notifications, seriously. Dev, your mic is cutting out—can you hear me?\n"
            "Dev: Yeah, yeah, sorry, I was switching headsets. Give me two seconds, my staging logs are still scrolling.\n"
            "Priya: Guys, we literally have twelve minutes before client sync. Marketing already queued the email blast for 9 AM tomorrow, and if this build isn't locked by tonight—\n"
            "Rohan: Hold on, Priya, let Dev talk first. Dev, what's actually breaking right now?\n"
            "Dev: Okay, look. The user dashboard endpoints are choking. Under normal load it's fine, like 400 milliseconds, whatever. The second I ran a simulated spike—just double our usual traffic—the query time jumped to four point two seconds. I threw a quick Redis cache in front of it an hour ago, which got it down to 1.8, maybe 1.9 seconds, right? Better, sure, not great. The real problem is two unindexed joins on the activity table. To fix that properly without locking the prod database, I need at least until tomorrow evening.\n"
            "Priya: Tomorrow evening? No. That doesn't work. Design signed off on Tuesday, legal approved the release notes yesterday, and—\n"
            "Kabir: Wait, pause. Let's not spiral. Dev, why are those joins even running on initial page load? Isn't that just for the live telemetry graph at the bottom?\n"
            "Dev: Well, yeah, mostly. Plus the recent activity feed, though the feed is tiny, like ten rows. The telemetry graph is pulling thirty days of raw events on every refresh. Whoever wrote that endpoint last sprint didn't paginate it.\n"
            "Priya: Because the graph is literally in the hero screenshot on the landing page, Kabir! If a user logs in after clicking the announcement link and it's just missing, they're gonna think the app is broken.\n"
            "Rohan: Better missing than spinning for four seconds and throwing a 504 gateway timeout. That kills retention on day one. Priya, if we strip that component out tonight, does the dashboard layout collapse or leave a giant white box?\n"
            "Priya: No, it's built on a CSS grid, so the cards below it just shift up. It'll look slightly empty on wide monitors, honestly, not terrible. I can toggle the feature flag off in five minutes.\n"
            "Dev: Wait—if you hide it on the frontend, make sure the component doesn't still fire the API call on mount, otherwise my database still gets hammered.\n"
            "Priya: Obviously, Dev. The flag wraps the whole query hook. If it's off, the network request never fires.\n"
            "Dev: Alright, yeah, if that endpoint isn't getting hit, my response times drop straight to like 280 milliseconds. I can sleep tonight if we do that.\n"
            "Kabir: Cool, so here's how we spin it on the client call in—what, seven minutes? We tell them we're rolling out in two phases to ensure zero latency during peak launch traffic. Core platform goes live tomorrow as scheduled, and real-time analytics unlocks Monday morning once initial migration settles. Clients love hearing 'phased rollout for stability.'\n"
            "Rohan: Yeah, that actually works. Nobody argues against stability. Priya, kill that flag on staging right now and ping the channel when it's deployed so I can verify before we dial in.\n"
            "Priya: On it. Give me three minutes.\n"
            "Dev: Cool, I'll start prepping the index migration script so it's ready to run Friday night.\n"
            "Rohan: Alright, grab water, fix your mics, see you in the client room in five."
        ),
        "root_causes": [
            "Two unindexed joins on the activity table triggered by an unpaginated 30-day raw telemetry query spike latency to 4.2s under 2x traffic."
        ],
        "partial_workarounds": [
            "Redis cache only reduced query time to 1.8-1.9s, still too slow for launch traffic spikes."
        ],
        "final_decisions": [
            "Disable the real-time analytics telemetry widget via frontend feature flag (suppressing the mount API call and dropping latency to ~280ms; CSS grid shifts cleanly without collapsing).",
            "Launch core platform tomorrow at 9 AM without the telemetry graph, run index migration Friday night, and unlock analytics Monday morning framed to clients as a phased rollout for stability.",
        ],
        "action_items": [
            {"owner": "Priya", "task": "Toggle off the telemetry feature flag on staging (verifying no API call fires on mount) and ping the channel", "deadline": "3 minutes"},
            {"owner": "Rohan", "task": "Verify the staging deployment before dialing into client sync", "deadline": "5 minutes"},
            {"owner": "Dev", "task": "Prepare the non-locking index migration script", "deadline": "Friday night"},
            {"owner": "Kabir", "task": "Present the two-phase stability rollout framing on the client call", "deadline": "7 minutes"},
        ],
        "tldr": "To stop 4.2s query spikes caused by unindexed activity joins, the team will feature-flag off the telemetry graph (~280ms) for tomorrow's 9 AM launch. Dev will run the index migration Friday night so analytics unlocks Monday morning.",
    },
    {
        "domain": "Data Ingestion & Demo Gate",
        "title": "CSV Import Timeout Ahead of 4 PM Demo",
        "transcript": (
            "Neha: Keep this quick since the demo is at 4 PM.\n"
            "Aarav: The CSV import timed out after 12 minutes at 42,000 rows due to malformed created_at dates under strict validation.\n"
            "Meera: Adding an extra worker thread won't fix strict row failures; invalid timestamps still abort the whole batch.\n"
            "Aarav: Agreed. I will switch the parser to log and coerce bad rows, test on a staging copy, and push to staging before 2:00 PM, with a 1:30 PM fallback check to a mock seed if needed.\n"
            "Meera: I'll test the admin dashboard after Aarav pings me and prep demo talking points on quarantined bad rows.\n"
            "Rohan: I'll double-check demo environment credentials after lunch and before 3:00 PM."
        ),
        "root_causes": [
            "CSV import timed out after 12 minutes at 42,000 rows due to malformed created_at dates under strict validation."
        ],
        "partial_workarounds": [
            "Adding worker threads does not prevent strict validation from aborting batches on bad timestamps."
        ],
        "final_decisions": [
            "Switch parser to log and coerce bad rows into quarantine instead of aborting strict validation, pushing fix to staging before 2:00 PM with a 1:30 PM fallback check to a mock seed."
        ],
        "action_items": [
            {"owner": "Aarav", "task": "Switch parser to log/coerce bad rows, test on a staging copy, and push to staging", "deadline": "before 2:00 PM"},
            {"owner": "Meera", "task": "Test the admin dashboard after Aarav pings her and prep demo talking points on quarantined bad rows", "deadline": "none"},
            {"owner": "Rohan", "task": "Double-check demo environment credentials after lunch", "deadline": "before 3:00 PM"},
        ],
        "tldr": "Malformed created_at dates under strict validation timed out the 42,000-row CSV import after 12 minutes. Aarav will switch the parser to coerce bad rows before 2:00 PM (with a 1:30 PM mock-seed fallback check) ahead of the 4 PM demo.",
    },
]


def _build_pass2_prompt(grounded: dict[str, Any]) -> str:
    compact_facts = json.dumps(grounded, ensure_ascii=False)
    return (
        f"Grounded meeting facts:\n{compact_facts}\n\n"
        "Write a 2-sentence TL;DR summarizing the root issue, the final agreed fix, and the rollout timeline. "
        "Write ONLY two plain prose sentences with NO headings, NO markdown sections, and NO bullet lists. "
        "Do NOT invent any details outside these facts."
    )


def validate_and_ground_scenario(scenario: dict[str, Any]) -> dict[str, Any] | None:
    """Coerce and deterministically validate one scenario so training targets contain zero noise."""
    if not isinstance(scenario, dict):
        return None
    transcript = str(scenario.get("transcript", "")).strip()
    if count_speaker_turns(transcript) < 3:
        return None

    coerced = _coerce_pass1_record(
        {
            "root_causes": scenario.get("root_causes", []),
            "partial_workarounds": scenario.get("partial_workarounds", []),
            "final_decisions": scenario.get("final_decisions", []),
            "action_items": scenario.get("action_items", []),
        }
    )
    if coerced is None:
        return None

    grounded, _report = ground_check(coerced, raw_text=transcript, chunks_processed=1, duplicates_removed=0)
    # Require at least one grounded action item and one decision or root cause
    if not grounded["action_items"] or (not grounded["root_causes"] and not grounded["final_decisions"]):
        return None

    raw_tldr = _sanitize_tldr(str(scenario.get("tldr", "")))
    if raw_tldr:
        bad_toks = _ungrounded_explicit_time_tokens(raw_tldr, _canonical_time_tokens(transcript), transcript.lower())
        if bad_toks:
            raw_tldr = ""
    if not raw_tldr:
        parts = grounded["root_causes"][:1] + grounded["final_decisions"][:1]
        raw_tldr = " ".join(parts)

    return {
        "domain": str(scenario.get("domain", "Engineering")).strip() or "Engineering",
        "title": str(scenario.get("title", "Meeting Scenario")).strip() or "Meeting Scenario",
        "transcript": transcript,
        "grounded": grounded,
        "tldr": raw_tldr,
    }


def load_agent_scenarios(synthesis_path: Path) -> list[dict[str, Any]]:
    """Load and ground-validate scenarios produced by the 10 domain synthesis subagents."""
    if not synthesis_path.exists():
        return []
    raw = json.loads(synthesis_path.read_text(encoding="utf-8"))
    collected: list[dict[str, Any]] = []
    for entry in raw.get("domain_results", []):
        if not isinstance(entry, dict) or not entry.get("ok"):
            continue
        data = entry.get("data", {})
        for scen in data.get("scenarios", []):
            validated = validate_and_ground_scenario(scen)
            if validated is not None:
                collected.append(validated)
    return collected


def build_chat_examples(scenarios: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert validated scenarios into paired Pass-1 JSON and Pass-2 TL;DR chat examples."""
    examples: list[dict[str, Any]] = []
    for scen in scenarios:
        validated = scen if "grounded" in scen else validate_and_ground_scenario(scen)
        if validated is None:
            continue
        grounded = validated["grounded"]
        transcript = validated["transcript"]
        tldr = validated["tldr"]

        examples.append(
            {
                "task": "pass1_extract",
                "title": validated["title"],
                "messages": [
                    {"role": "system", "content": _PASS1_SYSTEM},
                    {"role": "user", "content": _PASS1_PROMPT.format(chunk=transcript)},
                    {"role": "assistant", "content": json.dumps(grounded, ensure_ascii=False)},
                ],
            }
        )
        examples.append(
            {
                "task": "pass2_tldr",
                "title": validated["title"],
                "messages": [
                    {"role": "system", "content": PASS2_TLDR_SYSTEM},
                    {"role": "user", "content": _build_pass2_prompt(grounded)},
                    {"role": "assistant", "content": tldr},
                ],
            }
        )
    return examples


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            # Keep only 'messages' for strict mlx_lm loader compatibility, plus optional metadata safely ignored
            fh.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")


def prepare_dataset_splits(
    synthesis_path: Path | None = None,
    out_dir: Path = DEFAULT_DATA_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble grounded train/valid/test JSONL splits plus a held-out scenario manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gold_validated = [v for s in BUILTIN_GOLD_SCENARIOS if (v := validate_and_ground_scenario(s)) is not None]
    synth_validated = load_agent_scenarios(synthesis_path) if synthesis_path else []

    # Hold out 4 unseen synthesized scenarios + 1 gold scenario in test split; rest go to train/valid
    rng = random.Random(seed)
    pool = list(synth_validated)
    rng.shuffle(pool)

    if len(pool) >= 8:
        test_scenarios = pool[:4]
        valid_scenarios = pool[4:8]
        train_scenarios = gold_validated + pool[8:]
    else:
        combined = gold_validated + pool
        test_scenarios = combined[-1:]
        valid_scenarios = combined[-2:-1] if len(combined) >= 2 else combined[:1]
        train_scenarios = combined[:-1] if len(combined) > 1 else combined

    train_rows = build_chat_examples(train_scenarios)
    valid_rows = build_chat_examples(valid_scenarios)
    test_rows = build_chat_examples(test_scenarios)

    _write_jsonl(out_dir / "train.jsonl", train_rows)
    _write_jsonl(out_dir / "valid.jsonl", valid_rows)
    _write_jsonl(out_dir / "test.jsonl", test_rows)

    # Persist structured held-out scenarios so eval_harness can run end-to-end 2-pass grading
    (out_dir / "heldout_scenarios.json").write_text(
        json.dumps(test_scenarios, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    stats = validate_jsonl_dataset(out_dir)
    stats["scenarios"] = {
        "train": len(train_scenarios),
        "valid": len(valid_scenarios),
        "test": len(test_scenarios),
        "synthesized_total": len(synth_validated),
        "gold_total": len(gold_validated),
    }
    return stats


def validate_jsonl_dataset(data_dir: Path) -> dict[str, Any]:
    """Verify train/valid/test JSONL files exist, parse cleanly, and contain no malformed entries."""
    data_dir = Path(data_dir)
    summary: dict[str, int] = {}
    for split in ("train", "valid", "test"):
        fp = data_dir / f"{split}.jsonl"
        if not fp.exists():
            raise FileNotFoundError(f"Missing split file: {fp}")
        lines = [ln.strip() for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise ValueError(f"Empty dataset split: {fp}")
        for idx, line in enumerate(lines, start=1):
            obj = json.loads(line)
            msgs = obj.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 3:
                raise ValueError(f"Invalid messages structure in {fp}:{idx}")
            assistant = msgs[-1]
            if assistant.get("role") != "assistant" or not str(assistant.get("content", "")).strip():
                raise ValueError(f"Empty or missing assistant completion in {fp}:{idx}")
            content = str(assistant["content"]).strip()
            # Pass-1 JSON examples must parse and coerce cleanly; Pass-2 TL;DRs must have no raw dicts/headings
            if content.startswith("{"):
                parsed = json.loads(content)
                if _coerce_pass1_record(parsed) is None:
                    raise ValueError(f"Invalid Pass-1 JSON schema in {fp}:{idx}")
                for dec in parsed.get("final_decisions", []):
                    if _looks_like_raw_dict(str(dec)):
                        raise ValueError(f"Raw dict leak in final_decisions {fp}:{idx}")
            elif "### Root Blocker" in content or _looks_like_raw_dict(content):
                raise ValueError(f"Section/dict leak in TL;DR {fp}:{idx}")
        summary[split] = len(lines)
    return {"splits": summary, "total_examples": sum(summary.values())}


def build_retrain_hard_negatives(
    eval_report: dict[str, Any] | None,
    base_data_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Create v2 retraining split by combining v1 train.jsonl with targeted anti-regression examples."""
    base_data_dir = Path(base_data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_train_lines = [
        json.loads(ln)
        for ln in (base_data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    # Targeted anti-hallucination & formatting scenarios (strictly distinct from heldout test set)
    hard_negative_scenarios: list[dict[str, Any]] = [
        {
            "domain": "Anti-Regression Stress: Pace Note & Dict Separation",
            "title": "Payment Webhook Retry Backoff Sync",
            "transcript": (
                "Ananya: Mute everyone's Slack alerts and let's keep this brief—partner call is at 5 PM.\n"
                "Vikram: Look, adding an nginx timeout bump to 60s only hid 15% of errors. The real root cause is Stripe webhook signatures failing verification because our Load Balancer strips raw body bytes over 16 KB.\n"
                "Ananya: No, do NOT roll back the API gateway; just enable raw-body passthrough on the webhook route.\n"
                "Vikram: Got it. I'll patch the Terraform listener config and verify with synthetic 32 KB payloads before 3:30 PM.\n"
                "Kiran: I will replay the 412 dead-letter webhooks from this morning once Vikram gives the green light."
            ),
            "root_causes": [
                "Load balancer strips raw body bytes over 16 KB, breaking Stripe webhook signature verification."
            ],
            "partial_workarounds": [
                "Raising the nginx timeout to 60s only masked 15% of webhook failures."
            ],
            "final_decisions": [
                "Keep the API gateway deployed and enable raw-body passthrough on the webhook route."
            ],
            "action_items": [
                {"owner": "Vikram", "task": "Patch Terraform listener config for raw-body passthrough and verify with 32 KB payloads", "deadline": "before 3:30 PM"},
                {"owner": "Kiran", "task": "Replay the 412 dead-letter webhooks after Vikram's confirmation", "deadline": "none"},
            ],
            "tldr": "Stripe webhook verification failed on payloads above 16 KB because the load balancer stripped raw body bytes. Vikram will patch the Terraform passthrough before 3:30 PM so Kiran can replay the 412 failed webhooks ahead of the 5 PM partner call.",
        },
        {
            "domain": "Anti-Regression Stress: Zero Deadlines & Partial Mitigation",
            "title": "Mobile Offline SQLite WAL Contention",
            "transcript": (
                "Siddharth: Grab water fast, design review starts in ten minutes.\n"
                "Tara: Adding an in-memory retry queue reduced crash counts slightly, but the true root cause is two background sync threads opening unpooled write transactions against SQLite without busy_timeout set, causing SQLITE_BUSY exceptions.\n"
                "Tara: I'll serialize all background writes through a single actor queue and set busy_timeout to 5000ms.\n"
                "Noah: I'll benchmark concurrent sync cold starts on M2 once Tara merges the actor fix."
            ),
            "root_causes": [
                "Concurrent background sync threads issue unpooled SQLite writes without busy_timeout, raising SQLITE_BUSY."
            ],
            "partial_workarounds": [
                "An in-memory retry queue only partially lowered crash volume."
            ],
            "final_decisions": [
                "Serialize SQLite writes through a single actor queue with a 5000ms busy_timeout."
            ],
            "action_items": [
                {"owner": "Tara", "task": "Serialize background SQLite writes behind a single actor queue with 5000ms busy_timeout", "deadline": "none"},
                {"owner": "Noah", "task": "Benchmark concurrent sync cold starts on M2 after Tara merges the fix", "deadline": "none"},
            ],
            "tldr": "Unpooled concurrent SQLite writes without busy_timeout caused SQLITE_BUSY crashes during mobile sync. Tara will route writes through a serialized actor queue so Noah can benchmark cold-start latency afterwards.",
        },
    ]

    # If any held-out case in eval_report failed root-cause or owner checks on Pass 1,
    # synthesize an additional analogous corrective contrast example without leaking the test transcript itself.
    v2_extras = build_chat_examples(hard_negative_scenarios)
    failure_reasons = (eval_report or {}).get("failure_patterns", [])
    if any("raw_dict" in str(r) or "dup_section" in str(r) for r in failure_reasons):
        # Double-weight strict formatting examples in v2
        v2_extras.extend(v2_extras[:2])

    merged_train = base_train_lines + [{"messages": r["messages"]} for r in v2_extras]
    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as fh:
        for row in merged_train:
            fh.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")

    # Preserve identical valid and test splits so v1 -> v2 metrics remain apples-to-apples
    for split in ("valid.jsonl", "test.jsonl", "heldout_scenarios.json"):
        src = base_data_dir / split
        if src.exists():
            (out_dir / split).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    stats = validate_jsonl_dataset(out_dir)
    stats["hard_negative_examples_added"] = len(v2_extras)
    return stats


_TRAIN_LOSS_RE = re.compile(r"Iter\s+(\d+):\s+Train loss\s+([0-9.]+)")
_VAL_LOSS_RE = re.compile(r"Iter\s+(\d+):\s+Val loss\s+([0-9.]+)")


def parse_mlx_lora_logs(log_text: str) -> dict[str, Any]:
    """Extract train/val loss progression from mlx_lm lora stdout/stderr."""
    train_losses = [{"iter": int(i), "loss": float(v)} for i, v in _TRAIN_LOSS_RE.findall(log_text)]
    val_losses = [{"iter": int(i), "loss": float(v)} for i, v in _VAL_LOSS_RE.findall(log_text)]
    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "initial_train_loss": train_losses[0]["loss"] if train_losses else None,
        "final_train_loss": train_losses[-1]["loss"] if train_losses else None,
        "initial_val_loss": val_losses[0]["loss"] if val_losses else None,
        "final_val_loss": val_losses[-1]["loss"] if val_losses else None,
    }


def run_mlx_lora_train(
    model_path: Path,
    data_dir: Path,
    adapter_path: Path,
    *,
    iters: int = 60,
    batch_size: int = 1,
    num_layers: int = 8,
    learning_rate: float = 1e-4,
    max_seq_length: int = 1536,
    grad_checkpoint: bool = True,
    mask_prompt: bool = True,
    val_batches: int = 4,
    steps_per_report: int = 10,
    steps_per_eval: int = 20,
    save_every: int = 20,
    resume_adapter_file: Path | None = None,
) -> dict[str, Any]:
    """Execute 16GB-safe MLX QLoRA training/retraining via `python -m mlx_lm lora`."""
    adapter_path = Path(adapter_path)
    adapter_path.mkdir(parents=True, exist_ok=True)
    validate_jsonl_dataset(data_dir)

    cmd: list[str] = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        str(model_path),
        "--train",
        "--data",
        str(data_dir),
        "--fine-tune-type",
        "lora",
        "--adapter-path",
        str(adapter_path),
        "--iters",
        str(int(iters)),
        "--batch-size",
        str(int(batch_size)),
        "--num-layers",
        str(int(num_layers)),
        "--learning-rate",
        str(float(learning_rate)),
        "--max-seq-length",
        str(int(max_seq_length)),
        "--val-batches",
        str(int(val_batches)),
        "--steps-per-report",
        str(int(steps_per_report)),
        "--steps-per-eval",
        str(int(steps_per_eval)),
        "--save-every",
        str(int(save_every)),
        "--seed",
        "42",
    ]
    if mask_prompt:
        cmd.append("--mask-prompt")
    if grad_checkpoint:
        cmd.append("--grad-checkpoint")
    if resume_adapter_file is not None:
        cmd.extend(["--resume-adapter-file", str(resume_adapter_file)])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = round(time.perf_counter() - t0, 2)
    combined_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    parsed = parse_mlx_lora_logs(combined_log)

    summary = {
        "model_path": str(model_path),
        "data_dir": str(data_dir),
        "adapter_path": str(adapter_path),
        "adapter_file": str(adapter_path / "adapters.safetensors"),
        "iters": iters,
        "learning_rate": learning_rate,
        "num_layers": num_layers,
        "resumed_from": str(resume_adapter_file) if resume_adapter_file else None,
        "elapsed_sec": elapsed,
        "returncode": proc.returncode,
        **parsed,
    }
    (adapter_path / "training_log.txt").write_text(combined_log, encoding="utf-8")
    (adapter_path / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"mlx_lm lora failed (rc={proc.returncode}):\n{combined_log[-1500:]}")
    return summary


def fuse_lora_model(
    base_model_dir: Path,
    adapter_path: Path,
    save_path: Path,
) -> Path:
    """Fuse trained LoRA weights back into 4-bit MLX model directory for zero-overhead inference."""
    save_path = Path(save_path)
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "fuse",
        "--model",
        str(base_model_dir),
        "--adapter-path",
        str(adapter_path),
        "--save-path",
        str(save_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        raise RuntimeError(f"mlx_lm fuse failed (rc={proc.returncode}):\n{combined[-1200:]}")
    if not (save_path / "config.json").exists():
        raise FileNotFoundError(f"Fused model missing config.json at {save_path}")
    return save_path


def _load_safetensors_numpy(path: Path) -> dict[str, Any]:
    """Load safetensors tensors (including BF16) cleanly into NumPy without requiring Metal/PyTorch."""
    import numpy as np

    raw = path.read_bytes()
    header_len = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_start = 8 + header_len
    tensors: dict[str, Any] = {}
    for name, meta in header.items():
        if name == "__metadata__" or not isinstance(meta, dict):
            continue
        start, end = meta["data_offsets"]
        shape = tuple(meta["shape"])
        dtype = str(meta["dtype"]).upper()
        chunk = raw[data_start + start : data_start + end]
        if dtype == "BF16":
            u16 = np.frombuffer(chunk, dtype=np.uint16).reshape(shape)
            tensors[name] = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F16":
            tensors[name] = np.frombuffer(chunk, dtype=np.float16).reshape(shape)
        elif dtype == "F32":
            tensors[name] = np.frombuffer(chunk, dtype=np.float32).reshape(shape)
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")
    return tensors


def convert_peft_to_mlx_adapter(peft_dir: Path, mlx_adapter_dir: Path) -> Path:
    """Convert a Hugging Face PEFT LoRA checkpoint into MLX `adapters.safetensors` + `adapter_config.json`."""
    import numpy as np
    from safetensors.numpy import save_file

    peft_dir = Path(peft_dir)
    mlx_adapter_dir = Path(mlx_adapter_dir)
    cfg_path = peft_dir / "adapter_config.json"
    weights_path = peft_dir / "adapter_model.safetensors"
    if not cfg_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Missing PEFT adapter files in {peft_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    rank = int(cfg.get("r", 16))
    alpha = float(cfg.get("lora_alpha", 32.0))
    scale = alpha / float(max(1, rank))

    raw_weights = _load_safetensors_numpy(weights_path)
    mlx_weights: dict[str, Any] = {}
    module_keys: set[str] = set()

    for key, tensor in raw_weights.items():
        clean_key = key[len("base_model.model.") :] if key.startswith("base_model.model.") else key
        if clean_key.endswith(".lora_A.weight"):
            prefix = clean_key[: -len(".lora_A.weight")]
            mlx_weights[f"{prefix}.lora_a"] = np.ascontiguousarray(tensor.T)
        elif clean_key.endswith(".lora_B.weight"):
            prefix = clean_key[: -len(".lora_B.weight")]
            mlx_weights[f"{prefix}.lora_b"] = np.ascontiguousarray(tensor.T)
        else:
            continue

        # Capture module path suffix inside a transformer block (e.g. 'self_attn.q_proj' / 'mlp.gate_proj')
        parts = prefix.split(".")
        if len(parts) >= 2:
            module_keys.add(".".join(parts[-2:]))

    if not mlx_weights:
        raise ValueError(f"No LoRA A/B weights converted from {weights_path}")

    mlx_adapter_dir.mkdir(parents=True, exist_ok=True)
    save_file(mlx_weights, str(mlx_adapter_dir / "adapters.safetensors"))
    mlx_cfg = {
        "fine_tune_type": "lora",
        "num_layers": -1,
        "lora_parameters": {
            "rank": rank,
            "scale": scale,
            "dropout": 0.0,
            "keys": sorted(module_keys),
        },
    }
    (mlx_adapter_dir / "adapter_config.json").write_text(json.dumps(mlx_cfg, indent=2), encoding="utf-8")
    return mlx_adapter_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="BriefLocal QLoRA Dataset Builder & MLX Trainer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare", help="Prepare grounded train/valid/test JSONL splits")
    prep.add_argument("--synthesis", type=Path, default=DEFAULT_DATA_DIR / "agent_synthesis.json")
    prep.add_argument("--out", type=Path, default=DEFAULT_DATA_DIR)

    tr = sub.add_parser("train", help="Run Apple Silicon QLoRA training/retraining")
    tr.add_argument("--model", type=Path, default=DEFAULT_MODELS_DIR / "qwen2.5-3b-4bit")
    tr.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    tr.add_argument("--adapter-path", type=Path, default=DEFAULT_ADAPTERS_DIR / "brieflocal-3b-v1")
    tr.add_argument("--resume", type=Path, default=None)
    tr.add_argument("--iters", type=int, default=60)
    tr.add_argument("--lr", type=float, default=1e-4)
    tr.add_argument("--layers", type=int, default=8)

    fz = sub.add_parser("fuse", help="Fuse trained LoRA adapter into local 4-bit MLX model")
    fz.add_argument("--model", type=Path, default=DEFAULT_MODELS_DIR / "qwen2.5-3b-4bit")
    fz.add_argument("--adapter-path", type=Path, required=True)
    fz.add_argument("--save-path", type=Path, default=DEFAULT_MODELS_DIR / "qwen2.5-3b-brieflocal-4bit")

    args = parser.parse_args()
    if args.cmd == "prepare":
        print(json.dumps(prepare_dataset_splits(args.synthesis, args.out), indent=2))
    elif args.cmd == "train":
        res = run_mlx_lora_train(
            args.model,
            args.data,
            args.adapter_path,
            iters=args.iters,
            learning_rate=args.lr,
            num_layers=args.layers,
            resume_adapter_file=args.resume,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "fuse":
        out = fuse_lora_model(args.model, args.adapter_path, args.save_path)
        print(json.dumps({"fused_model_dir": str(out)}, indent=2))


if __name__ == "__main__":
    main()
