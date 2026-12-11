"""Tests for extensible ModelRegistry, hardware tier tuning, and 3-tier device UI layouts."""

from __future__ import annotations

from pathlib import Path

import pytest

from brieflocal import hardware
from brieflocal.model_registry import (
    BUILTIN_MODELS,
    ModelRegistry,
    fits_hardware,
    resolve_model_id,
)
from brieflocal.storage import BriefLocalStore
from brieflocal.ui import device_layout_mode


def test_builtin_registry_and_legacy_aliases(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "custom.json")
    models = reg.list_models()
    assert len(models) == len(BUILTIN_MODELS)
    assert resolve_model_id("4bit") == "qwen2.5-0.5b-4bit"
    assert resolve_model_id("8bit") == "qwen2.5-0.5b-8bit"

    spec4 = reg.get("4bit")
    assert spec4 is not None and spec4.id == "qwen2.5-0.5b-4bit"
    assert reg.is_known_id("qwen2.5-1.5b-4bit") is True
    assert reg.is_known_id("fp16") is False


def test_custom_model_persistence_and_validation(tmp_path: Path) -> None:
    reg_file = tmp_path / "custom_models.json"
    reg = ModelRegistry(reg_file)

    added = reg.add_custom_model(
        model_id="smollm2-1.7b-4bit",
        name="SmolLM2 1.7B (4-bit)",
        hf_repo="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        bits=4,
        min_ram_gb=8.0,
    )
    assert added.custom is True
    assert reg.is_known_id("smollm2-1.7b-4bit") is True

    # Persisted across reloads
    reg2 = ModelRegistry(reg_file)
    fetched = reg2.get("smollm2-1.7b-4bit")
    assert fetched is not None
    assert fetched.hf_repo == "HuggingFaceTB/SmolLM2-1.7B-Instruct"

    # Storage accepts custom model ID while still rejecting invalid/SQLi strings
    store = BriefLocalStore(tmp_path / "prefs.db")
    store.set_model_prefs("smollm2-1.7b-4bit", 250, 0.2, registry=reg2)
    assert store.get_model_prefs(registry=reg2).variant == "smollm2-1.7b-4bit"
    store.set_model_prefs("'; DROP TABLE settings; --", 250, 0.2, registry=reg2)
    assert store.get_model_prefs(registry=reg2).variant == "4bit"

    assert reg2.remove_custom_model("smollm2-1.7b-4bit") is True
    assert reg2.get("smollm2-1.7b-4bit") is None

    with pytest.raises(ValueError):
        reg.add_custom_model("BAD SLUG!", "Bad", "owner/repo")
    with pytest.raises(ValueError):
        reg.add_custom_model("valid-id", "Bad Repo", "not_a_hf_repo")
    with pytest.raises(ValueError):
        reg.add_custom_model("qwen2.5-0.5b-4bit", "Dup", "Qwen/Qwen2.5-0.5B-Instruct")


def test_hardware_ram_fit_and_per_device_tuning() -> None:
    spec_small = next(m for m in BUILTIN_MODELS if m.id == "qwen2.5-0.5b-4bit")
    spec_big = next(m for m in BUILTIN_MODELS if m.id == "qwen2.5-3b-4bit")

    assert fits_hardware(spec_small, 8.0) == "optimal"
    assert fits_hardware(spec_big, 8.0) == "too_large"
    assert fits_hardware(spec_big, 16.0) == "tight"
    assert fits_hardware(spec_big, 24.0) == "optimal"

    hw8 = hardware.HardwareProfile("Apple M1", 8.0, True, 90, True, cpu_cores=8)
    plan8 = hardware.tune(hw8, ["4bit", "8bit", "qwen2.5-3b-4bit"], ["tiny.en", "base.en"])
    assert plan8.llm_variant == "4bit"
    assert plan8.stt_model == "tiny.en"
    assert plan8.max_input_chars == 5000

    hw16 = hardware.HardwareProfile("Apple M2", 16.0, True, 100, True, cpu_cores=8)
    plan16 = hardware.tune(hw16, ["4bit", "8bit", "qwen2.5-1.5b-4bit"], ["tiny.en", "base.en"])
    assert plan16.llm_variant == "qwen2.5-1.5b-4bit"
    assert plan16.stt_model == "base.en"
    assert plan16.cpu_threads == 4

    hw24 = hardware.HardwareProfile("Apple M3 Pro", 36.0, True, 100, True, cpu_cores=12)
    plan24 = hardware.tune(hw24, ["4bit", "8bit", "qwen2.5-3b-4bit"], ["tiny.en", "small.en"])
    assert plan24.llm_variant == "qwen2.5-3b-4bit"
    assert plan24.stt_model == "small.en"
    assert plan24.cpu_threads == 6
    assert plan24.max_input_chars == 16000


@pytest.mark.parametrize(
    ("width", "expected"),
    [
        (375, "mobile"),
        (639.9, "mobile"),
        (640.0, "tablet"),
        (900.0, "tablet"),
        (1023.9, "tablet"),
        (1024.0, "desktop"),
        (1440.0, "desktop"),
        (None, "desktop"),
    ],
)
def test_three_tier_device_layout_mode(width: float | None, expected: str) -> None:
    assert device_layout_mode(width) == expected
