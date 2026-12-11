"""Tests for BriefLocal SQLite storage, model preferences, flags, and exports (paywall-free)."""

import json
from pathlib import Path

from brieflocal.llm_engine import InferenceResult
from brieflocal.storage import (
    BriefLocalStore,
    export_brief_markdown,
    export_vault_json,
)


def test_run_counter_and_settings_flags(tmp_path: Path) -> None:
    store = BriefLocalStore(tmp_path / "briefs.db")
    assert store.get_today_run_count("2026-12-11") == 0
    assert store.increment_run_count("2026-12-11") == 1
    assert store.increment_run_count("2026-12-11") == 2

    assert store.get_flag("autotune", True) is True
    store.set_flag("autotune", False)
    assert store.get_flag("autotune", True) is False

    store.set_text("stt_model", "tiny.en")
    assert store.get_text("stt_model") == "tiny.en"


def test_brief_crud_search_filter_and_model_prefs(tmp_path: Path) -> None:
    store = BriefLocalStore(tmp_path / "vault.db")
    store.set_model_prefs("8bit", 300, 0.35)
    prefs = store.get_model_prefs()
    assert prefs.variant == "8bit"
    assert prefs.max_tokens == 300
    assert abs(prefs.temperature - 0.35) < 0.01

    ids = []
    for idx in range(12):
        bid = store.save_brief(
            title=f"Sync #{idx}",
            mode_id="executive_recap" if idx % 2 == 0 else "action_items",
            source_text=f"Raw notes {idx}",
            output_text=f"- Bullet {idx}",
            quant_bits=4,
            tokens_per_sec=112.5,
        )
        ids.append(bid)

    assert store.brief_count() == 12
    assert len(store.list_briefs(search="Sync #3")) == 1
    assert len(store.list_briefs(mode_id="action_items")) == 6

    assert store.delete_brief(ids[0]) is True
    assert store.get_brief(ids[0]) is None


def test_markdown_and_json_exports(tmp_path: Path) -> None:
    store = BriefLocalStore(tmp_path / "export.db")
    store.save_brief("Q3 Sync", "executive_recap", "Notes", "### TL;DR\n- Shipped", 4, 145.0)
    res = InferenceResult(
        mode_id="executive_recap",
        output_text="### TL;DR\n- Shipped",
        model_label="Qwen2.5-0.5B (4-bit MLX)",
        quant_bits=4,
        backend="mlx-local",
        latency_sec=0.45,
        output_tokens=20,
        tokens_per_sec=145.0,
        peak_memory_mb=420.0,
    )
    md = export_brief_markdown(res, title="Q3 Sync")
    assert "# Q3 Sync" in md
    assert "145.0 tok/s" in md

    parsed = json.loads(export_vault_json(store.list_briefs()))
    assert len(parsed) == 1
    assert parsed[0]["title"] == "Q3 Sync"
