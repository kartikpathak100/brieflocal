"""Comprehensive edge-case, security, concurrency, and headless UI controller tests for BriefLocal."""

from __future__ import annotations

import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import flet as ft
import pytest

from brieflocal.llm_engine import (
    SAMPLE_NOTES,
    WORKFLOW_MODES,
    InferenceResult,
    LocalLLMEngine,
    _deterministic_fallback,
    load_benchmark_report,
)
from brieflocal.memory import MeetingMemory
from brieflocal.quantize import (
    _build_chat_prompt,
    directory_size_mb,
    format_benchmark_markdown,
)
from brieflocal.storage import (
    BriefLocalStore,
    export_brief_markdown,
    export_vault_json,
)
from brieflocal.stt_engine import LocalSTTEngine
from brieflocal.ui import (
    BriefLocalApp,
    Palette,
    create_app,
    is_compact_width,
)
from brieflocal.voice_recorder import VoiceRecorder


# ---------------------------------------------------------------------------
# Headless Flet Doubles for Controller State-Transition Testing
# ---------------------------------------------------------------------------


class DummyClipboard:
    """In-memory async clipboard replacement for headless Flet controller tests."""

    def __init__(self) -> None:
        self.history: list[str] = []
        self.value: str = ""

    async def set(self, data: str) -> None:
        self.value = data
        self.history.append(data)

    async def get(self) -> str:
        return self.value


class DummyPage:
    """Minimal headless Flet Page double supporting layout, dialogs, and resize hooks."""

    def __init__(self, width: float | None = 1280.0) -> None:
        self.width = width
        self.title: str = ""
        self.bgcolor: str = ""
        self.padding: Any = None
        self.theme_mode: Any = None
        self.theme: Any = None
        self.on_resized: Any = None
        self.navigation_bar: ft.NavigationBar | None = None
        self.controls: list[ft.Control] = []
        self.services: list[Any] = []
        self.dialogs: list[ft.Control] = []
        self.update_count: int = 0

    def add(self, *controls: ft.Control) -> None:
        self.controls.extend(controls)

    def update(self) -> None:
        self.update_count += 1

    def show_dialog(self, dlg: ft.Control) -> None:
        self.dialogs.append(dlg)

    def pop_dialog(self) -> None:
        if self.dialogs:
            self.dialogs.pop()

    def run_task(self, handler: Any, *args: Any, **kwargs: Any) -> None:
        return None


def _make_headless_app(
    tmp_path: Path,
    width: float | None = 1280.0,
    benchmarks_dir: Path | None = None,
) -> tuple[BriefLocalApp, DummyPage, DummyClipboard]:
    page = DummyPage(width=width)
    store = BriefLocalStore(tmp_path / "ui_test.db")
    engine = LocalLLMEngine(models_dir=tmp_path / "no_models")
    memory = MeetingMemory(tmp_path / "memory.db")
    stt = LocalSTTEngine(models_dir=tmp_path / "no_models")
    recorder = VoiceRecorder(recordings_dir=tmp_path / "recordings")
    app = BriefLocalApp(
        page=page,  # type: ignore[arg-type]
        store=store,
        engine=engine,
        benchmarks_dir=benchmarks_dir or (tmp_path / "benchmarks"),
        memory=memory,
        stt=stt,
        recorder=recorder,
    )
    clip = DummyClipboard()
    app.clipboard = clip  # type: ignore[assignment]
    return app, page, clip


# ---------------------------------------------------------------------------
# 1. LocalLLMEngine Edge Cases (Empty, Whitespace, Emoji/Unicode, 20k+ Chars)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "blank_input",
    [
        "",
        " ",
        "     ",
        "\t\n\r\f\v",
        "   \n\t  \n  ",
    ],
)
def test_llm_engine_empty_and_whitespace_inputs(tmp_path: Path, blank_input: str) -> None:
    engine = LocalLLMEngine(models_dir=tmp_path / "empty_models")
    res_4 = engine.run(blank_input, mode_id="executive_recap", variant="4bit")
    assert res_4.backend == "fallback"
    assert res_4.quant_bits == 4
    assert res_4.output_tokens == 0
    assert res_4.latency_sec == 0.0
    assert res_4.tokens_per_sec == 0.0
    assert res_4.peak_memory_mb == 0.0
    assert "Paste meeting notes" in res_4.output_text

    res_8 = engine.run(blank_input, mode_id="action_items", variant="8bit", allow_fallback=False)
    assert res_8.quant_bits == 8
    assert res_8.output_tokens == 0


def test_llm_engine_unicode_emoji_rtl_and_control_chars(tmp_path: Path) -> None:
    engine = LocalLLMEngine(models_dir=tmp_path / "empty_models")
    tricky_notes = (
        "- 🚀 Launch Q4 AI इंजन with हिन्‍दी + ગુજરાતી localization by Friday!\n"
        "- 👨‍👩‍👧‍👦 Family plan pricing: €9.99 / ¥1,500 / ₹799 — zero cloud cost 🔒\n"
        "- مرحبا بالعالم — RTL Arabic & עברית legal review complete\n"
        "- Null\x00byte & ANSI \x1b[31mred\x1b[0m & zero-width\u200bspace notes"
    )
    for mode_id in WORKFLOW_MODES:
        msgs = engine.build_prompt_messages(tricky_notes, mode_id)
        assert len(msgs) == 2
        assert "🚀" in msgs[1]["content"]
        assert "ગુજરાતી" in msgs[1]["content"]
        assert "👨‍👩‍👧‍👦" in msgs[1]["content"]

        res = engine.run(tricky_notes, mode_id=mode_id, variant="8bit", allow_fallback=True)
        assert res.backend == "fallback"
        assert res.quant_bits == 8
        assert res.output_tokens >= 1
        assert res.tokens_per_sec > 0
        assert "🚀" in res.output_text


def test_llm_engine_very_large_inputs_over_20k_chars(tmp_path: Path) -> None:
    engine = LocalLLMEngine(models_dir=tmp_path / "empty_models")

    # Multi-line 30,000+ character meeting transcript
    line_unit = "- Priya verified microservice shard #42 under 15k RPS with p99 < 12ms.\n"
    multiline_huge = line_unit * 450
    assert len(multiline_huge) > 30_000

    for mode_id in WORKFLOW_MODES:
        msgs = engine.build_prompt_messages(multiline_huge, mode_id)
        assert len(msgs[1]["content"]) > 30_000

        res = engine.run(multiline_huge, mode_id=mode_id, variant="4bit", allow_fallback=True)
        assert res.backend == "fallback"
        # Fallback caps summary to at most 5 extracted bullets so output remains bounded
        assert len(res.output_text) < 2_000
        assert res.output_tokens >= 1

    # Single unbroken 25,000-char line without newlines
    single_line_huge = "ConfidentialMergerClause_" * 1_000
    assert len(single_line_huge) == 25_000
    res_single = engine.run(single_line_huge, mode_id="tone_polisher", allow_fallback=True)
    assert res_single.backend == "fallback"
    assert "ConfidentialMergerClause_" in res_single.output_text


def test_llm_engine_unknown_mode_unknown_variant_and_strict_no_fallback(tmp_path: Path) -> None:
    engine = LocalLLMEngine(models_dir=tmp_path / "missing_models")

    # Unknown mode falls back cleanly to executive_recap prompt template
    msgs = engine.build_prompt_messages("Ship v2 on Monday", "nonexistent_mode")
    assert msgs[0]["content"] == WORKFLOW_MODES["executive_recap"].system_prompt

    # Unknown variant maps safely to 4-bit path
    assert engine.model_path_for("invalid_bits").name == "qwen2.5-0.5b-4bit"
    assert engine.model_path_for("8bit").name == "qwen2.5-0.5b-8bit"

    res = engine.run("Ship v2 on Monday", mode_id="nonexistent_mode", variant="bogus")
    assert res.quant_bits == 4
    assert "### TL;DR" in res.output_text
    assert "### Key Decisions" in res.output_text

    # When allow_fallback=False and quantized weights are absent, RuntimeError is raised
    with pytest.raises(RuntimeError, match="MLX local inference failed"):
        engine.run("Ship v2 on Monday", allow_fallback=False)


def test_llm_engine_available_variants_and_chat_prompt_helper(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    q4_dir = models_dir / "qwen2.5-0.5b-4bit"
    q8_dir = models_dir / "qwen2.5-0.5b-8bit"
    q4_dir.mkdir(parents=True)
    q8_dir.mkdir(parents=True)

    engine = LocalLLMEngine(models_dir=models_dir)
    assert engine.available_variants() == []

    (q4_dir / "config.json").write_text("{}", encoding="utf-8")
    assert engine.available_variants() == ["4bit"]

    (q8_dir / "config.json").write_text("{}", encoding="utf-8")
    assert engine.available_variants() == ["4bit", "8bit"]

    # _build_chat_prompt with and without apply_chat_template
    class PlainTokenizer:
        pass

    class TemplatedTokenizer:
        def apply_chat_template(
            self, messages: list[dict[str, str]], tokenize: bool, add_generation_prompt: bool
        ) -> str:
            assert tokenize is False
            assert add_generation_prompt is True
            return f"<|system|>{messages[0]['content']}<|user|>{messages[1]['content']}"

    assert _build_chat_prompt(PlainTokenizer(), "Raw notes") == "Raw notes"
    rendered = _build_chat_prompt(TemplatedTokenizer(), "Raw notes")
    assert "<|system|>" in rendered and "Raw notes" in rendered


# ---------------------------------------------------------------------------
# 2. SQL Injection & Quota/Persistence Edge Cases in BriefLocalStore
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sqli_payload",
    [
        "'; DROP TABLE briefs; --",
        "\" OR \"1\"=\"1\" --",
        "' UNION SELECT id, key, value, '', '', 4, 0.0, '' FROM settings --",
        "Robert'); DROP TABLE daily_usage;--",
        "'; UPDATE settings SET value='1' WHERE key='demo_pro_enabled'; --",
    ],
)
def test_storage_sql_injection_resilience(tmp_path: Path, sqli_payload: str) -> None:
    store = BriefLocalStore(tmp_path / "sqli.db")

    # Save legitimate baseline brief first
    baseline_id = store.save_brief(
        title="Baseline Brief",
        mode_id="executive_recap",
        source_text="Clean meeting notes",
        output_text="### TL;DR\n- Safe",
    )

    # Attempt SQL injection across every write & query surface
    injected_id = store.save_brief(
        title=sqli_payload,
        mode_id=sqli_payload,
        source_text=f"Source with {sqli_payload}",
        output_text=f"Output with {sqli_payload}",
        quant_bits=8,
        tokens_per_sec=99.9,
    )
    store._set_setting(sqli_payload, sqli_payload)
    assert store._get_setting(sqli_payload) == sqli_payload
    assert store.get_flag("autotune", True) is True

    # Attempt SQL injection in daily_usage date keys
    assert store.increment_run_count(sqli_payload) == 1
    assert store.get_today_run_count(sqli_payload) == 1

    # Attempt SQL injection in search and mode_id filters
    matched_by_search = store.list_briefs(search=sqli_payload)
    assert len(matched_by_search) == 1
    assert matched_by_search[0].id == injected_id
    assert matched_by_search[0].title == sqli_payload

    matched_by_mode = store.list_briefs(mode_id=sqli_payload)
    assert len(matched_by_mode) == 1
    assert matched_by_mode[0].id == injected_id

    # Verify baseline record and all tables remain completely intact
    assert store.brief_count() == 2
    assert store.get_brief(baseline_id) is not None


def test_storage_crud_quotas_and_export_integrity_edge_cases(tmp_path: Path) -> None:
    store = BriefLocalStore(tmp_path / "edge_vault.db")

    # Blank / whitespace title normalizes to 'Untitled Brief'
    bid = store.save_brief("   \t\n  ", "action_items", "src", "- [ ] Task")
    rec = store.get_brief(bid)
    assert rec is not None
    assert rec.title == "Untitled Brief"

    # Non-existent brief lookup and delete
    assert store.get_brief(999_999) is None
    assert store.delete_brief(999_999) is False
    assert store.delete_brief(bid) is True
    assert store.delete_brief(bid) is False  # second delete returns False

    # Run counter date isolation: incrementing one day does not affect another day
    store.increment_run_count("2026-12-10")
    store.increment_run_count("2026-12-10")
    assert store.get_today_run_count("2026-12-10") == 2
    assert store.get_today_run_count("2026-12-11") == 0

    # Export integrity with quotes, backslashes, markdown symbols, and Unicode
    special_id = store.save_brief(
        title='NDA "Project Ω" \\ Sync',
        mode_id="executive_recap",
        source_text="Line1\nLine2\t🚀",
        output_text="### TL;DR\n- 100% Air-Gapped 🔒",
        quant_bits=4,
        tokens_per_sec=133.7,
    )
    exported_json = export_vault_json(store.list_briefs())
    decoded = json.loads(exported_json)
    assert len(decoded) == 1
    assert decoded[0]["id"] == special_id
    assert decoded[0]["title"] == 'NDA "Project Ω" \\ Sync'
    assert "🔒" in decoded[0]["output_text"]

    # Markdown export with empty title uses default heading
    inf = InferenceResult(
        mode_id="executive_recap",
        output_text="### TL;DR\n- Done",
        model_label="Qwen2.5-0.5B (4-bit MLX)",
        quant_bits=4,
        backend="fallback",
        latency_sec=0.01,
        output_tokens=4,
        tokens_per_sec=400.0,
        peak_memory_mb=0.0,
    )
    md = export_brief_markdown(inf, title="   ")
    assert md.startswith("# BriefLocal Distilled Brief\n")


def test_storage_concurrent_multithreaded_access(tmp_path: Path) -> None:
    store = BriefLocalStore(tmp_path / "concurrent.db")

    def worker(idx: int) -> int:
        store.increment_run_count("2026-12-12")
        return store.save_brief(
            title=f"Thread Brief {idx}",
            mode_id="executive_recap",
            source_text=f"Notes {idx}",
            output_text=f"Summary {idx}",
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        created_ids = list(pool.map(worker, range(18)))

    assert len(set(created_ids)) == 18
    assert store.brief_count() == 18
    assert store.get_today_run_count("2026-12-12") == 18


# ---------------------------------------------------------------------------
# 3. Boundary Clamping on set_model_prefs & Corrupted Settings Recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("in_variant", "in_tokens", "in_temp", "exp_variant", "exp_tokens", "exp_temp"),
    [
        # Lower-bound clamping
        ("4bit", -500, -10.0, "4bit", 64, 0.0),
        ("4bit", 0, -0.001, "4bit", 64, 0.0),
        ("4bit", 63, 0.0, "4bit", 64, 0.0),
        # Exact boundaries
        ("4bit", 64, 0.0, "4bit", 64, 0.0),
        ("8bit", 4096, 1.0, "8bit", 4096, 1.0),
        # Upper-bound clamping
        ("8bit", 4097, 1.001, "8bit", 4096, 1.0),
        ("8bit", 999_999, 42.5, "8bit", 4096, 1.0),
        ("4bit", 220, float("inf"), "4bit", 220, 1.0),
        ("4bit", 220, float("-inf"), "4bit", 220, 0.0),
        # Invalid variant names normalize strictly to "4bit"
        ("", 200, 0.25, "4bit", 200, 0.25),
        ("16bit", 200, 0.25, "4bit", 200, 0.25),
        ("fp16", 200, 0.25, "4bit", 200, 0.25),
        ("8BIT", 200, 0.25, "4bit", 200, 0.25),
        ("'; DROP TABLE settings; --", 200, 0.25, "4bit", 200, 0.25),
    ],
)
def test_model_prefs_boundary_clamping(
    tmp_path: Path,
    in_variant: str,
    in_tokens: int,
    in_temp: float,
    exp_variant: str,
    exp_tokens: int,
    exp_temp: float,
) -> None:
    store = BriefLocalStore(tmp_path / "prefs.db")
    store.set_model_prefs(in_variant, in_tokens, in_temp)
    prefs = store.get_model_prefs()
    assert prefs.variant == exp_variant
    assert prefs.max_tokens == exp_tokens
    assert prefs.temperature == pytest.approx(exp_temp, abs=1e-6)


def test_get_model_prefs_recovers_from_corrupted_sqlite_settings(tmp_path: Path) -> None:
    store = BriefLocalStore(tmp_path / "corrupt_prefs.db")
    store._set_setting("model_variant", "invalid_quant")
    store._set_setting("max_tokens", "not_an_integer")
    store._set_setting("temperature", "not_a_float")

    prefs = store.get_model_prefs()
    assert prefs.variant == "4bit"
    assert prefs.max_tokens == 1536
    assert prefs.temperature == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4. Corrupted / Missing quantization_report.json in load_benchmark_report
# ---------------------------------------------------------------------------


def test_load_benchmark_report_missing_and_corrupted_files(tmp_path: Path) -> None:
    # Non-existent directory
    assert load_benchmark_report(tmp_path / "nonexistent_dir") is None

    bench_dir = tmp_path / "benchmarks"
    bench_dir.mkdir()
    report_file = bench_dir / "quantization_report.json"

    # Missing report file inside existing directory
    assert load_benchmark_report(bench_dir) is None

    # Empty file
    report_file.write_text("", encoding="utf-8")
    assert load_benchmark_report(bench_dir) is None

    # Truncated / malformed JSON syntax
    report_file.write_text('{"hf_model": "Qwen", "results": [', encoding="utf-8")
    assert load_benchmark_report(bench_dir) is None

    # Invalid UTF-8 binary bytes
    report_file.write_bytes(b"\xff\xfe\x00\x80corrupt")
    assert load_benchmark_report(bench_dir) is None

    # Valid JSON dictionary
    valid_payload = {"hf_model": "Qwen/Qwen2.5-0.5B-Instruct", "results": []}
    report_file.write_text(json.dumps(valid_payload), encoding="utf-8")
    loaded = load_benchmark_report(bench_dir)
    assert loaded == valid_payload


# ---------------------------------------------------------------------------
# 5. directory_size_mb & Quantize Markdown Formatting Edge Cases
# ---------------------------------------------------------------------------


def test_directory_size_mb_nonexistent_nested_symlinks_and_broken_links(tmp_path: Path) -> None:
    # Non-existent path -> 0.0
    assert directory_size_mb(tmp_path / "does_not_exist") == 0.0

    # Empty directory -> 0.0
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert directory_size_mb(empty_dir) == 0.0

    # Nested directories with exact byte counts: 1.50 MB + 0.75 MB = 2.25 MB
    nested_root = tmp_path / "model_weights"
    sub_a = nested_root / "shards" / "part_a"
    sub_b = nested_root / "shards" / "part_b"
    sub_a.mkdir(parents=True)
    sub_b.mkdir(parents=True)

    file_a = sub_a / "model-00001.safetensors"
    file_b = sub_b / "model-00002.safetensors"
    file_a.write_bytes(b"A" * int(1.5 * 1024 * 1024))
    file_b.write_bytes(b"B" * int(0.75 * 1024 * 1024))

    assert directory_size_mb(nested_root) == 2.25

    # Symlink pointing to an already-counted file in the tree must NOT double-count inode
    dup_symlink = nested_root / "duplicate_link.safetensors"
    os.symlink(file_a, dup_symlink)
    assert directory_size_mb(nested_root) == 2.25

    # Broken symlink inside directory must not raise FileNotFoundError
    broken_symlink = nested_root / "broken_link.safetensors"
    os.symlink(tmp_path / "vanished_blob.bin", broken_symlink)
    assert directory_size_mb(nested_root) == 2.25


def test_format_benchmark_markdown_edge_cases() -> None:
    minimal_report = {
        "hf_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "generated_at_utc": "2026-12-10 20:00 UTC",
        "runtime": "Apple Silicon Metal (MLX)",
        "group_size": 64,
        "results": [
            {
                "label": "MLX 8-bit",
                "bits": 8,
                "disk_size_mb": 530.0,
                "peak_memory_mb": 610.0,
                "tokens_per_sec": 95.4,
            }
        ],
    }
    md = format_benchmark_markdown(minimal_report)
    assert "| MLX 8-bit | 8-bit | 530.0 | 1.00x | 610.0 | 95.4 | 1.00x |" in md
    assert "## Sample 4-bit Output Preview" in md


# ---------------------------------------------------------------------------
# 6. Responsive Breakpoints & BriefLocalApp Headless Controller Transitions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("viewport_width", "expected_compact"),
    [
        (0, True),
        (0.0, True),
        (-100, True),
        (375, True),
        (719.9, True),
        (719.9999, True),
        (720, False),
        (720.0, False),
        (720.1, False),
        (1440, False),
        (None, False),
    ],
)
def test_responsive_breakpoint_edge_values(
    viewport_width: float | int | None, expected_compact: bool
) -> None:
    assert is_compact_width(viewport_width) is expected_compact


def test_headless_app_responsive_navigation_and_tab_transitions(tmp_path: Path) -> None:
    # Write a valid benchmark report so Quant Lab card rendering is exercised too
    bench_dir = tmp_path / "benchmarks"
    bench_dir.mkdir()
    (bench_dir / "quantization_report.json").write_text(
        json.dumps(
            {
                "hf_model": "Qwen/Qwen2.5-0.5B-Instruct",
                "group_size": 64,
                "runtime": "Apple Silicon Metal (MLX)",
                "generated_at_utc": "2026-12-10 20:00 UTC",
                "results": [
                    {
                        "label": "MLX 4-bit (q4)",
                        "bits": 4,
                        "disk_size_mb": 278.5,
                        "compression_ratio": 3.4,
                        "tokens_per_sec": 165.2,
                        "speedup_vs_fp16": 2.1,
                        "peak_memory_mb": 340.0,
                        "load_time_sec": 0.25,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Start in compact viewport (< 720px) -> bottom NavigationBar
    app, page, _ = _make_headless_app(tmp_path, width=719.9, benchmarks_dir=bench_dir)
    assert isinstance(page.navigation_bar, ft.NavigationBar)
    assert len(page.controls) == 1

    # Resize to desktop viewport (720.0px) -> NavigationRail, navigation_bar cleared
    page.width = 720.0
    app._on_page_resized(SimpleNamespace())  # type: ignore[arg-type]
    assert page.navigation_bar is None

    # Visit all 5 tabs and confirm clean rendering without exceptions
    for tab_idx in (1, 2, 3, 4, 0):
        app._on_nav_change(tab_idx)
        assert app.active_tab == tab_idx
        assert len(page.controls) == 1


def test_headless_app_paywall_free_studio_memory_ask_and_exports(tmp_path: Path) -> None:
    app, page, clip = _make_headless_app(tmp_path, width=1024.0)
    dummy_ev: Any = SimpleNamespace(control=SimpleNamespace(value=None))

    # 1. All workflows (including Follow-Up Email & Risk Radar) are unlocked without paywall
    for mode_id in ("follow_up_email", "tone_polisher", "meeting_minutes", "risk_radar", "action_items"):
        app._select_mode(mode_id)
        assert app.selected_mode == mode_id

    app._load_sample("client_escalation")
    assert app.selected_mode == "follow_up_email"
    assert app.current_title == SAMPLE_NOTES["client_escalation"]["title"]

    # 2. Empty input distillation shows warning toast and does not increment run count
    app.notes_field.value = "   \n  "
    asyncio.run(app._distill_click(dummy_ev))
    assert app.last_result is None
    assert app.store.get_today_run_count() == 0
    assert isinstance(page.dialogs[-1], ft.SnackBar)

    # 3. Valid input distillation runs engine fallback, increments run counter, sets last_result
    app._load_sample("product_sync")
    asyncio.run(app._distill_click(dummy_ev))
    assert app.last_result is not None
    assert app.last_result.backend == "fallback"
    assert app.store.get_today_run_count() == 1

    # Copy plain output & Markdown export both work immediately (zero paywall)
    asyncio.run(app._copy_output_click(dummy_ev))
    assert clip.value == app.last_result.output_text
    asyncio.run(app._copy_md_click(dummy_ev))
    assert clip.value.startswith("# ")

    # 8-bit model switch works directly without Pro gate
    app._update_variant("8bit")
    assert app.store.get_model_prefs().variant == "8bit"
    assert app.store.get_flag("autotune", True) is False

    # 4. Save to cross-meeting memory + search + Ask tab Q&A
    asyncio.run(app._save_meeting_click(dummy_ev))
    meetings = app.memory.list_meetings()
    assert len(meetings) == 1

    app._on_nav_change(2)
    app._on_search_change(SimpleNamespace(control=SimpleNamespace(value="SOC2")))  # type: ignore[arg-type]
    assert len(app.meetings_column.controls) == 1

    app.question_field.value = "What happened with SOC2?"
    asyncio.run(app._ask_click(dummy_ev))
    assert app.last_answer is not None
    assert app.last_answer.backend == "extractive"

    # Open saved meeting back in Studio and run live speed test
    app._open_meeting(meetings[0])
    assert app.active_tab == 0
    asyncio.run(app._speed_test(dummy_ev))
    assert app.live_speed_result is not None

    app._delete_meeting(meetings[0].id)
    assert len(app.memory.list_meetings()) == 0

    # Verify create_app helper factory
    page2 = DummyPage(width=390)
    app2 = create_app(page2, db_path=tmp_path / "factory.db")  # type: ignore[arg-type]
    assert isinstance(app2, BriefLocalApp)


def test_temperature_zero_slider_persists_zero(tmp_path: Path) -> None:
    app, _, _ = _make_headless_app(tmp_path)
    zero_event: Any = SimpleNamespace(control=SimpleNamespace(value=0.0))
    app._update_temperature(zero_event)
    assert app.store.get_model_prefs().temperature == pytest.approx(0.0)


def test_non_dict_benchmark_json_returns_none(tmp_path: Path) -> None:
    bench_dir = tmp_path / "bad_benchmarks"
    bench_dir.mkdir()
    (bench_dir / "quantization_report.json").write_text('["not_a_dict_report"]', encoding="utf-8")
    assert load_benchmark_report(bench_dir) is None


def test_fallback_regex_preserves_leading_factual_numbers() -> None:
    out = _deterministic_fallback("2026 Q3 revenue grew 3.5x\n12k RPS load test passed", "tone_polisher")
    assert "2026 Q3 revenue" in out
    assert "12k RPS" in out


def test_llm_engine_caches_mlx_import_failure_without_double_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import brieflocal.llm_engine as llm_mod

    models_dir = tmp_path / "models"
    m_dir = models_dir / "qwen2.5-0.5b-4bit"
    m_dir.mkdir(parents=True)
    (m_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")

    monkeypatch.setattr(llm_mod, "_MLX_IMPORT_ERROR", "No Metal device available")
    engine = LocalLLMEngine(models_dir=models_dir)

    res1 = engine.run("Priya: Ship fix by 2 PM.", variant="qwen2.5-0.5b-4bit", allow_fallback=True)
    res2 = engine.run("Dev: Prep migration script Friday.", variant="qwen2.5-0.5b-4bit", allow_fallback=True)
    assert res1.backend == "fallback"
    assert res2.backend == "fallback"
    with pytest.raises(RuntimeError, match="MLX runtime unavailable: No Metal device available"):
        engine.run("Priya: Ship fix.", variant="qwen2.5-0.5b-4bit", allow_fallback=False)
