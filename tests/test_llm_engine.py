"""Tests for LocalLLMEngine prompt building, fallback workflows, and live 4-bit MLX inference."""

from pathlib import Path

import pytest

from brieflocal.llm_engine import SAMPLE_NOTES, WORKFLOW_MODES, LocalLLMEngine


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_prompt_building_and_fallback_across_all_workflows(tmp_path: Path) -> None:
    # Point to empty dir so deterministic fallback is guaranteed even without weights
    engine = LocalLLMEngine(models_dir=tmp_path / "empty_models")
    assert engine.available_variants() == []

    sample = SAMPLE_NOTES["product_sync"]["text"]
    for mode_id in WORKFLOW_MODES:
        msgs = engine.build_prompt_messages(sample, mode_id)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"

        res = engine.run(sample, mode_id=mode_id, variant="4bit", allow_fallback=True)
        assert res.backend == "fallback"
        assert res.output_text.strip() != ""


@pytest.mark.skipif(
    not (PROJECT_ROOT / "models" / "qwen2.5-0.5b-4bit" / "config.json").exists(),
    reason="Quantized MLX weights not present; run `uv run python src/brieflocal/quantize.py` first.",
)
def test_live_quantized_4bit_mlx_inference() -> None:
    engine = LocalLLMEngine(models_dir=PROJECT_ROOT / "models")
    assert "4bit" in engine.available_variants()
    assert "8bit" in engine.available_variants()

    res = engine.run(
        SAMPLE_NOTES["product_sync"]["text"],
        mode_id="executive_recap",
        variant="4bit",
        max_tokens=120,
        temperature=0.0,
        allow_fallback=False,
    )
    assert res.backend == "mlx-local"
    assert res.quant_bits == 4
    assert res.output_tokens > 5
    assert res.tokens_per_sec > 0
    assert len(res.output_text.strip()) > 20
