"""Unit tests for QLoRA dataset generation, validation, hard-negative retraining, eval harness, and Colab notebook."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brieflocal.eval_harness import format_eval_markdown, score_brief_output
from brieflocal.model_registry import ModelRegistry
from brieflocal.pipeline import GroundingReport
from brieflocal.publish_hf import build_hf_model_card, publish_adapter_to_hf
from brieflocal.trainer import (
    BUILTIN_GOLD_SCENARIOS,
    build_chat_examples,
    build_retrain_hard_negatives,
    convert_peft_to_mlx_adapter,
    parse_mlx_lora_logs,
    prepare_dataset_splits,
    validate_and_ground_scenario,
    validate_jsonl_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_validate_and_build_chat_examples_from_gold_scenarios(tmp_path: Path) -> None:
    validated = [validate_and_ground_scenario(s) for s in BUILTIN_GOLD_SCENARIOS]
    assert all(v is not None for v in validated)
    examples = build_chat_examples(validated)  # type: ignore[arg-type]
    # Two chat pairs (Pass 1 JSON + Pass 2 TL;DR) per scenario
    assert len(examples) == len(BUILTIN_GOLD_SCENARIOS) * 2
    assert examples[0]["task"] == "pass1_extract"
    assert examples[1]["task"] == "pass2_tldr"

    stats = prepare_dataset_splits(synthesis_path=None, out_dir=tmp_path)
    assert stats["total_examples"] >= 4
    recheck = validate_jsonl_dataset(tmp_path)
    assert recheck["splits"]["train"] >= 2
    assert (tmp_path / "heldout_scenarios.json").exists()


def test_build_retrain_hard_negatives_preserves_eval_splits(tmp_path: Path) -> None:
    base_dir = tmp_path / "v1"
    v2_dir = tmp_path / "v2"
    prepare_dataset_splits(synthesis_path=None, out_dir=base_dir)
    base_counts = validate_jsonl_dataset(base_dir)

    fake_eval = {"failure_patterns": ["raw_dict_leak", "dup_section"]}
    v2_stats = build_retrain_hard_negatives(fake_eval, base_dir, v2_dir)
    assert v2_stats["hard_negative_examples_added"] >= 4
    assert v2_stats["splits"]["train"] > base_counts["splits"]["train"]
    assert v2_stats["splits"]["test"] == base_counts["splits"]["test"]
    assert v2_stats["splits"]["valid"] == base_counts["splits"]["valid"]


def test_parse_mlx_lora_logs_extracts_train_and_val_losses() -> None:
    sample_log = (
        "Iter 1: Val loss 1.842, Val took 2.10s\n"
        "Iter 10: Train loss 1.450, Learning Rate 1.000e-04, It/sec 0.55\n"
        "Iter 20: Val loss 1.210, Val took 1.98s\n"
        "Iter 20: Train loss 0.980, Learning Rate 1.000e-04, It/sec 0.57\n"
    )
    parsed = parse_mlx_lora_logs(sample_log)
    assert parsed["initial_train_loss"] == 1.45
    assert parsed["final_train_loss"] == 0.98
    assert parsed["initial_val_loss"] == 1.842
    assert parsed["final_val_loss"] == 1.21


def test_eval_harness_score_and_markdown_table() -> None:
    scenario = BUILTIN_GOLD_SCENARIOS[1]
    clean_rendered = (
        "### TL;DR\n"
        "Malformed created_at dates timed out CSV imports at 42,000 rows. Aarav will fix it before 2:00 PM.\n\n"
        "### Root Blocker\n"
        "- CSV import timed out after 12 minutes at 42,000 rows due to malformed created_at dates.\n\n"
        "### Key Decisions\n"
        "- Coerce bad rows before 2:00 PM.\n\n"
        "### Action Items\n"
        "- [ ] **Aarav:** Switch parser and push (before 2:00 PM)\n"
        "- [ ] **Meera:** Test admin dashboard\n"
        "- [ ] **Rohan:** Double-check credentials (before 3:00 PM)\n"
    )
    grounded = {
        "root_causes": ["CSV import timed out after 12 minutes at 42,000 rows due to malformed created_at dates."],
        "partial_workarounds": [],
        "final_decisions": ["Coerce bad rows before 2:00 PM."],
        "action_items": [
            {"owner": "Aarav", "task": "Switch parser and push", "deadline": "before 2:00 PM"},
            {"owner": "Meera", "task": "Test admin dashboard", "deadline": "none"},
            {"owner": "Rohan", "task": "Double-check credentials", "deadline": "before 3:00 PM"},
        ],
    }
    report = GroundingReport(chunks_processed=1, speakers_detected=["Neha", "Aarav", "Meera", "Rohan"])
    scored = score_brief_output(scenario, clean_rendered, grounded, report, json_valid=True)
    assert scored["composite_score"] == 100.0
    assert scored["failure_reasons"] == []

    # Verify formatting table
    md = format_eval_markdown(
        [
            {
                "label": "v2",
                "composite_score": 100.0,
                "json_valid_pct": 100.0,
                "zero_raw_dict_pct": 100.0,
                "zero_dup_section_pct": 100.0,
                "root_cause_hit_pct": 100.0,
                "owner_accuracy_pct": 100.0,
                "avg_latency_sec": 3.5,
                "peak_memory_mb": 2200.0,
            }
        ]
    )
    assert "| **v2** | `100.0%`" in md


def test_registry_includes_brieflocal_tuned_model_and_colab_notebook_valid(tmp_path: Path) -> None:
    reg = ModelRegistry(custom_path=tmp_path / "custom.json")
    spec = reg.get("qwen2.5-3b-brieflocal-4bit")
    assert spec is not None
    assert spec.bits == 4
    assert "BriefLocal" in spec.name

    nb_path = PROJECT_ROOT / "notebooks" / "brieflocal_colab_finetune.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
    src_blob = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "SFTTrainer" in src_blob
    assert "LoraConfig" in src_blob


def test_build_hf_model_card_and_publish_validation(tmp_path: Path) -> None:
    metrics = {
        "gpu": "NVIDIA A100-SXM4-40GB",
        "base_model": "Qwen/Qwen2.5-7B-Instruct",
        "v1_train_metrics": {"train_loss": 2.2756},
        "v1_eval_metrics": {"eval_loss": 2.0230, "eval_mean_token_accuracy": 0.5950},
        "v2_train_metrics": {"train_loss": 1.8485},
        "v2_eval_metrics": {"eval_loss": 1.7924, "eval_mean_token_accuracy": 0.6329},
    }
    card = build_hf_model_card("kartikpathak100/brieflocal-qwen2.5-7b-lora", metrics=metrics)
    assert "license: apache-2.0" in card
    assert "base_model: Qwen/Qwen2.5-7B-Instruct" in card
    assert "63.29%" in card
    assert "1.7924" in card

    empty_dir = tmp_path / "empty_adapter"
    empty_dir.mkdir()
    try:
        publish_adapter_to_hf(empty_dir, "kartikpathak100/brieflocal-qwen2.5-7b-lora")
        raised = False
    except FileNotFoundError:
        raised = True
    assert raised is True


def test_convert_peft_to_mlx_adapter_and_7b_registry(tmp_path: Path) -> None:
    import numpy as np
    from safetensors.numpy import load_file, save_file

    reg = ModelRegistry(custom_path=tmp_path / "custom.json")
    spec7 = reg.get("qwen2.5-7b-brieflocal-4bit")
    assert spec7 is not None
    assert spec7.bits == 4
    assert "A100" in spec7.name

    peft_dir = tmp_path / "peft"
    mlx_dir = tmp_path / "mlx"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text(
        json.dumps({"r": 8, "lora_alpha": 16, "peft_type": "LORA"}),
        encoding="utf-8",
    )
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": np.zeros((8, 64), dtype=np.float32),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": np.zeros((32, 8), dtype=np.float32),
        },
        str(peft_dir / "adapter_model.safetensors"),
    )

    out = convert_peft_to_mlx_adapter(peft_dir, mlx_dir)
    assert (out / "adapters.safetensors").exists()
    cfg = json.loads((out / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["lora_parameters"]["rank"] == 8
    assert cfg["lora_parameters"]["scale"] == 2.0
    assert "self_attn.q_proj" in cfg["lora_parameters"]["keys"]

    weights = load_file(str(out / "adapters.safetensors"))
    assert weights["model.layers.0.self_attn.q_proj.lora_a"].shape == (64, 8)
    assert weights["model.layers.0.self_attn.q_proj.lora_b"].shape == (8, 32)
