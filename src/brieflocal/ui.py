"""BriefLocal Studio — Apple macOS Sequoia / iOS Dark HIG interface (Flet 1.x)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import flet as ft

from brieflocal import hardware
from brieflocal.llm_engine import (
    SAMPLE_NOTES,
    WORKFLOW_MODES,
    InferenceResult,
    LocalLLMEngine,
    load_benchmark_report,
)
from brieflocal.memory import Answer, MeetingMemory
from brieflocal.model_registry import ModelSpec, fits_hardware, resolve_model_id
from brieflocal.quantize import BENCHMARK_PROMPT_TEXT, install_and_quantize_spec
from brieflocal.stt_engine import STT_MODELS, LocalSTTEngine, TranscriptionResult, download_model as download_stt_model
from brieflocal.storage import (
    AI_VERIFICATION_DISCLAIMER,
    BriefLocalStore,
    export_brief_markdown,
)
from brieflocal.structured import extract_structured
from brieflocal.vault import DEFAULT_VAULT, export_meeting
from brieflocal.voice_recorder import (
    VoiceRecorder,
    VoiceRecordingError,
    normalize_audio_file,
    synthesize_sample_meeting_wav,
    wipe_recordings,
)

_SHARED_ENGINE: LocalLLMEngine | None = None
_SHARED_STT: LocalSTTEngine | None = None
CONSENT_NOTE = (
    "Recording laws vary (all-party consent in CA, FL, PA, WA). Audio & transcripts stay on this Mac."
)


def _engine() -> LocalLLMEngine:
    global _SHARED_ENGINE
    if _SHARED_ENGINE is None:
        _SHARED_ENGINE = LocalLLMEngine()
    return _SHARED_ENGINE


def _stt() -> LocalSTTEngine:
    global _SHARED_STT
    if _SHARED_STT is None:
        _SHARED_STT = LocalSTTEngine()
    return _SHARED_STT


class Palette:
    """Apple macOS Sequoia / iOS Dark Human Interface Guidelines color tokens."""

    BG = "#0B0B0D"
    SIDEBAR = "#141416"
    CARD = "#1C1C1E"
    SURFACE_ALT = "#2C2C2E"
    ACTIVE_PILL = "#262629"
    ACTIVE_TEXT = "#FFFFFF"
    BORDER = "#2C2C2E"
    PRIMARY = "#0A84FF"
    PRIMARY_DARK = "#FFFFFF"
    CYAN = "#64D2FF"
    EMERALD = "#30D158"
    AMBER = "#FF9F0A"
    ROSE = "#FF453A"
    TEXT = "#F5F5F7"
    MUTED = "#AEAEB2"
    SUBTLE = "#6E6E73"
    ACCENT_GRADIENT = ["#0A84FF", "#5E5CE6"]


_HAIRLINE = "#242426"
_CARD_BORDER = "#262628"
_BORDER_STRONG = "#3A3A3C"
_BLUE_TINT = "#132338"
_GREEN_TINT = "#13291C"
_ORANGE_TINT = "#2D2111"
_CYAN_TINT = "#122633"
_RED_TINT = "#2E1514"

_ANIM_FAST = ft.Animation(160, ft.AnimationCurve.EASE_OUT)
_ANIM_SMOOTH = ft.Animation(240, ft.AnimationCurve.EASE_OUT_CUBIC)


def _attach_hover(
    ctrl: ft.Container,
    *,
    normal_bg: Any,
    hover_bg: Any,
    normal_border: str | None = None,
    hover_border: str | None = None,
    hover_scale: float | None = None,
) -> ft.Container:
    ctrl.animate = _ANIM_SMOOTH
    if hover_scale is not None:
        ctrl.animate_scale = _ANIM_FAST
        ctrl.scale = 1.0

    def _on_hover(e: Any) -> None:
        hovering = e.data in (True, "true")
        e.control.bgcolor = hover_bg if hovering else normal_bg
        if normal_border is not None and hover_border is not None:
            e.control.border = ft.Border.all(1, hover_border if hovering else normal_border)
        if hover_scale is not None:
            e.control.scale = hover_scale if hovering else 1.0
        _safe_update(e.control)

    ctrl.on_hover = _on_hover
    return ctrl


TUTORIAL_STEPS: list[dict[str, Any]] = [
    {
        "id": "capture",
        "badge": "STEP 1 OF 5 · CAPTURE",
        "title": "Record or Drop Any Meeting",
        "summary": (
            "Tap the mic for zero-setup local CoreAudio capture, drop .wav/.m4a/.vtt/.srt files, "
            "or run `brieflocal watch ~/Recordings` in the background."
        ),
        "code": "brieflocal ingest meeting.vtt --repo . --export-md --json",
        "icon": ft.Icons.GRAPHIC_EQ,
        "color": Palette.EMERALD,
        "tint": _GREEN_TINT,
        "action_label": "Try Spoken / Q3 Sample",
        "action_id": "studio_sample",
    },
    {
        "id": "grounded",
        "badge": "STEP 2 OF 5 · GROUNDED JSON",
        "title": "2-Pass Evidence-Anchored Extraction",
        "summary": (
            "Turns are chunked cleanly with Pass 1 JSON extraction, speaker normalization, deduplication, "
            "and verbatim quote verification so local 3B/7B models don't hallucinate."
        ),
        "code": "cat notes.txt | brieflocal distill - --repo . --json --save",
        "icon": ft.Icons.VERIFIED_OUTLINED,
        "color": Palette.PRIMARY,
        "tint": _BLUE_TINT,
        "action_label": "Load Sample in Studio",
        "action_id": "studio_sample",
    },
    {
        "id": "memory",
        "badge": "STEP 3 OF 5 · CROSS-MEETING RAG",
        "title": "Hybrid Search & Decision Reversal Diffs",
        "summary": (
            "Query across weeks of calls using combined SQLite FTS5 + local 256-dim semantic vectors, "
            "spot overdue actions, and trace when a team reversed an earlier decision."
        ),
        "code": 'brieflocal search "webhook retention policy" --mode hybrid --json',
        "icon": ft.Icons.FORUM_OUTLINED,
        "color": Palette.CYAN,
        "tint": _CYAN_TINT,
        "action_label": "Open Ask Memory",
        "action_id": "ask",
    },
    {
        "id": "mcp",
        "badge": "STEP 4 OF 5 · FREE LOCAL MCP",
        "title": "Zero-Config Claude, Cursor & Claude Code MCP",
        "summary": (
            "100% free & read-only stdio MCP (10 tools + `meeting://latest` & `meeting://{id}` resources). "
            "Plug past decisions, blockers, and overdue tasks straight into your IDE in one command."
        ),
        "code": "brieflocal mcp install --client cursor\nbrieflocal mcp install --client claude-code",
        "icon": ft.Icons.TERMINAL,
        "color": Palette.PRIMARY,
        "tint": _BLUE_TINT,
        "action_label": "Open MCP Settings",
        "action_id": "settings_mcp",
    },
    {
        "id": "quant",
        "badge": "STEP 5 OF 5 · APPLE SILICON ENGINE",
        "title": "Per-Device MLX Quantization & Task Export",
        "summary": (
            "Auto-tuned 4-bit/8-bit Apple Silicon Metal inference with live speed benchmarks, "
            "Obsidian `[[@Speaker]]` vault sync, and one-click `TODO.md` / `gh issue create` exports."
        ),
        "code": "brieflocal export --format todo --out TODO.md\nbrieflocal sync-vault",
        "icon": ft.Icons.SPEED_OUTLINED,
        "color": Palette.AMBER,
        "tint": _ORANGE_TINT,
        "action_label": "Open Quant Lab",
        "action_id": "quant_lab",
    },
]


def is_compact_width(width: float | int | None) -> bool:
    return width is not None and float(width) < 720.0


def device_layout_mode(width: float | int | None) -> str:
    """Classify viewport into 'mobile' (<640), 'tablet' (640-1023), or 'desktop' (>=1024)."""
    if width is None:
        return "desktop"
    w = float(width)
    if w < 640.0:
        return "mobile"
    if w < 1024.0:
        return "tablet"
    return "desktop"


def field_border() -> dict[Any, Any]:
    return {
        ft.ControlState.DEFAULT: ft.OutlineInputBorder(
            side=ft.BorderSide(1, Palette.BORDER), border_radius=ft.BorderRadius.all(10)
        ),
        ft.ControlState.FOCUSED: ft.OutlineInputBorder(
            side=ft.BorderSide(1.5, Palette.PRIMARY), border_radius=ft.BorderRadius.all(10)
        ),
    }


def styled_card(
    content: ft.Control,
    padding: int = 18,
    bgcolor: str = Palette.CARD,
    border_color: str = _CARD_BORDER,
    col: Any = None,
    radius: int = 12,
    on_click: Any = None,
    interactive: bool = False,
) -> ft.Container:
    kw: dict[str, Any] = {
        "content": content,
        "padding": ft.Padding.all(padding),
        "bgcolor": bgcolor,
        "border": ft.Border.all(1, border_color),
        "border_radius": ft.BorderRadius.all(radius),
        "animate": _ANIM_SMOOTH,
    }
    if col is not None:
        kw["col"] = col
    if on_click is not None:
        kw["on_click"] = on_click
    card = ft.Container(**kw)
    if interactive or on_click is not None:
        hover_bg = "#232327" if bgcolor == Palette.CARD else Palette.SURFACE_ALT
        _attach_hover(
            card,
            normal_bg=bgcolor,
            hover_bg=hover_bg,
            normal_border=border_color,
            hover_border=_BORDER_STRONG,
            hover_scale=1.012,
        )
    return card


def pill_badge(label: str, color: str, text_color: str = Palette.TEXT) -> ft.Container:
    return ft.Container(
        content=ft.Text(label, size=11, weight=ft.FontWeight.W_500, color=text_color),
        padding=ft.Padding.symmetric(horizontal=9, vertical=3),
        bgcolor=color,
        border_radius=ft.BorderRadius.all(999),
    )


def sparkle_avatar(size: int = 30) -> ft.Container:
    return ft.Container(
        width=size,
        height=size,
        border_radius=ft.BorderRadius.all(max(6, int(size * 0.28))),
        gradient=ft.LinearGradient(
            begin=ft.Alignment.TOP_LEFT,
            end=ft.Alignment.BOTTOM_RIGHT,
            colors=Palette.ACCENT_GRADIENT,
        ),
        alignment=ft.Alignment.CENTER,
        content=ft.Icon(ft.Icons.GRAPHIC_EQ, color="#FFFFFF", size=int(size * 0.56)),
    )


def section_title(text: str, sub: str = "") -> ft.Control:
    kids: list[ft.Control] = [ft.Text(text, size=15, weight=ft.FontWeight.W_600, color=Palette.TEXT)]
    if sub:
        kids.append(ft.Text(sub, size=12, color=Palette.SUBTLE))
    return ft.Column(kids, spacing=2)


def _icon_badge(icon: Any, color: str, tint: str, size: int = 32) -> ft.Container:
    return ft.Container(
        width=size,
        height=size,
        border_radius=ft.BorderRadius.all(max(6, int(size * 0.26))),
        bgcolor=tint,
        alignment=ft.Alignment.CENTER,
        content=ft.Icon(icon, size=int(size * 0.52), color=color),
    )


def _group_header(text: str, trailing: ft.Control | None = None) -> ft.Control:
    title = ft.Text(
        text.upper(),
        size=11,
        weight=ft.FontWeight.W_600,
        color=Palette.SUBTLE,
    )
    if trailing is None:
        return ft.Container(
            padding=ft.Padding.only(left=4, bottom=4),
            content=title,
        )
    return ft.Container(
        padding=ft.Padding.only(left=4, bottom=4),
        content=ft.Row(
            [title, trailing],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
    )


def _inset_group(rows: list[ft.Control], padding: int = 0) -> ft.Container:
    spaced: list[ft.Control] = []
    for idx, row in enumerate(rows):
        if idx > 0:
            spaced.append(ft.Divider(height=1, thickness=1, color=_HAIRLINE))
        spaced.append(row)
    return ft.Container(
        padding=ft.Padding.all(padding),
        bgcolor=Palette.CARD,
        border=ft.Border.all(1, _CARD_BORDER),
        border_radius=ft.BorderRadius.all(12),
        content=ft.Column(spaced, spacing=0),
    )


def _btn_style(
    radius: int = 8,
    pad_h: int = 14,
    pad_v: int = 8,
    border_color: str | None = None,
) -> ft.ButtonStyle:
    kw: dict[str, Any] = {
        "shape": ft.RoundedRectangleBorder(radius=radius),
        "padding": ft.Padding.symmetric(horizontal=pad_h, vertical=pad_v),
    }
    if border_color is not None:
        kw["side"] = ft.BorderSide(1, border_color)
    return ft.ButtonStyle(**kw)


def _mmss(sec: float) -> str:
    s = int(sec)
    return f"{s // 60:02d}:{s % 60:02d}"


def _safe_update(ctrl: ft.Control) -> None:
    try:
        ctrl.update()
    except Exception:
        pass


TABS = ["Studio", "Ask", "Meetings", "Quant Lab", "Settings"]
TAB_ICONS = [
    ft.Icons.AUTO_AWESOME_OUTLINED,
    ft.Icons.FORUM_OUTLINED,
    ft.Icons.FOLDER_OUTLINED,
    ft.Icons.SPEED_OUTLINED,
    ft.Icons.TUNE_OUTLINED,
]


class BriefLocalApp:
    """Apple Dark HIG cross-device Flet controller for local voice-to-brief & RAG memory."""

    def __init__(
        self,
        page: ft.Page,
        store: BriefLocalStore | None = None,
        engine: LocalLLMEngine | None = None,
        benchmarks_dir: Path | None = None,
        memory: MeetingMemory | None = None,
        stt: LocalSTTEngine | None = None,
        recorder: VoiceRecorder | None = None,
    ) -> None:
        self.page = page
        self.store = store or BriefLocalStore()
        self.engine = engine or _engine()
        self.stt = stt or _stt()
        self.memory = memory or MeetingMemory()
        self.recorder = recorder or VoiceRecorder()
        self.benchmarks_dir = benchmarks_dir

        self.clipboard = ft.Clipboard()
        self.page.services.append(self.clipboard)

        self.hw = hardware.detect_hardware()
        self.plan = hardware.tune(self.hw, self.engine.available_variants(), self.stt.available_local_models())
        self.stt.cpu_threads = self.plan.cpu_threads

        self.active_tab = 0
        self.sidebar_expanded = device_layout_mode(getattr(page, "width", None)) == "desktop"
        self.selected_mode = "meeting_minutes"
        self.is_running = False
        self.is_benchmarking = False
        self.is_transcribing = False
        self.is_asking = False
        self.installing_model_id: str | None = None
        self.status_text = "Ready · 100% on-device"
        self.last_result: InferenceResult | None = None
        self.last_stt: TranscriptionResult | None = None
        self.last_audio_seconds = 0.0
        self.last_structured: dict[str, Any] = {}
        self.live_speed_result: InferenceResult | None = None
        self.last_answer: Answer | None = None
        self.show_raw = False
        self.current_title = "Untitled meeting"
        self.tutorial_step = 0
        self._pulse_phase = False
        self._last_layout_mode: str | None = None
        self._last_compact: bool | None = None
        self._shell_compact: bool | None = None

        self._init_controls()
        self._configure_page()
        self._render_shell()

    # ---- helpers -------------------------------------------------------
    def _variant(self) -> str:
        if self.store.get_flag("autotune", True):
            return self.plan.llm_variant
        return self.store.get_model_prefs().variant

    def _stt_model(self) -> str:
        pick = self.store.get_text("stt_model", "") if not self.store.get_flag("autotune", True) else self.plan.stt_model
        return pick if pick in STT_MODELS else "tiny.en"

    def _toast(self, message: str, color: str = Palette.SURFACE_ALT) -> None:
        self.page.show_dialog(
            ft.SnackBar(
                content=ft.Text(message, color=Palette.TEXT),
                bgcolor=color,
                show_close_icon=True,
            )
        )

    async def _safe_copy(self, text: str, ok: str) -> None:
        try:
            await self.clipboard.set(text)
            self._toast(ok, Palette.SURFACE_ALT)
        except Exception:
            self._toast("Clipboard blocked by browser; select text manually.", Palette.AMBER)

    def _configure_page(self) -> None:
        self.page.title = "BriefLocal — On-Device Meeting Studio"
        self.page.bgcolor = Palette.BG
        self.page.padding = 0
        self.page.theme_mode = ft.ThemeMode.DARK
        self.page.theme = ft.Theme(
            color_scheme_seed=Palette.PRIMARY,
            use_material3=True,
            font_family="-apple-system",
        )
        self.page.on_resized = self._on_page_resized

    def _tf(self, **kw: Any) -> ft.TextField:
        base: dict[str, Any] = {
            "bgcolor": Palette.SIDEBAR,
            "color": Palette.TEXT,
            "border": field_border(),
            "text_size": 14,
            "content_padding": ft.Padding.symmetric(horizontal=12, vertical=10),
        }
        base.update(kw)
        return ft.TextField(**base)

    def _init_controls(self) -> None:
        self.notes_field = ft.TextField(
            value="",
            multiline=True,
            min_lines=1,
            max_lines=6,
            expand=True,
            bgcolor=ft.Colors.TRANSPARENT,
            color=Palette.TEXT,
            border=ft.NoInputBorder(),
            content_padding=ft.Padding.symmetric(horizontal=6, vertical=6),
            hint_text="Paste meeting notes, or tap the mic to record offline...",
            hint_style=ft.TextStyle(color=Palette.SUBTLE, size=14),
            text_size=14,
            on_change=self._on_notes_change,
        )
        self.counter_text = ft.Text("", size=11, color=Palette.SUBTLE)
        self._update_counter()

        self.title_field = self._tf(value=self.current_title, label="Meeting title", on_change=self._on_title_change)
        self.import_field = self._tf(hint_text="/path/to/recording.m4a or .wav", expand=True)

        self.timer_text = ft.Text("00:00", size=14, weight=ft.FontWeight.W_600, color=Palette.ROSE)
        self._recording_dot = ft.Container(
            width=8,
            height=8,
            border_radius=ft.BorderRadius.all(4),
            bgcolor=Palette.ROSE,
            opacity=1.0,
            scale=1.0,
            animate_opacity=_ANIM_SMOOTH,
            animate_scale=_ANIM_SMOOTH,
        )
        self.level_bar = ft.ProgressBar(
            value=0.0,
            color=Palette.EMERALD,
            bgcolor=Palette.SURFACE_ALT,
            bar_height=4,
            border_radius=ft.BorderRadius.all(4),
            expand=True,
        )
        self.status_label = ft.Text(self.status_text, size=11, color=Palette.SUBTLE)

        self._top_bar_host = ft.Container()
        self._sidebar_shell = ft.Container(
            width=240 if self.sidebar_expanded else 68,
            bgcolor=Palette.SIDEBAR,
            border=ft.Border.only(right=ft.BorderSide(1, _HAIRLINE)),
            padding=ft.Padding.symmetric(horizontal=10, vertical=12),
            animate=_ANIM_SMOOTH,
        )
        self._view_switcher = ft.AnimatedSwitcher(
            content=ft.Container(key="view-init", expand=True),
            duration=220,
            reverse_duration=140,
            transition=ft.AnimatedSwitcherTransition.FADE,
            switch_in_curve=ft.AnimationCurve.EASE_OUT_CUBIC,
            switch_out_curve=ft.AnimationCurve.EASE_IN,
            expand=True,
        )
        self._body_host = ft.Container(content=self._view_switcher, expand=True)
        self._tutorial_switcher: ft.AnimatedSwitcher | None = None
        self._tutorial_dots_row: ft.Row | None = None
        self._tutorial_prev_btn: ft.TextButton | None = None
        self._tutorial_next_btn: ft.FilledButton | None = None

        self.question_field = ft.TextField(
            hint_text="Ask anything across your past meetings...",
            hint_style=ft.TextStyle(color=Palette.SUBTLE, size=14),
            bgcolor=ft.Colors.TRANSPARENT,
            color=Palette.TEXT,
            border=ft.NoInputBorder(),
            content_padding=ft.Padding.symmetric(horizontal=10, vertical=8),
            text_size=14,
            expand=True,
            on_submit=self._ask_click,
        )
        self.vault_search_field = self._tf(
            hint_text="Search meetings & transcripts...",
            prefix_icon=ft.Icons.SEARCH,
            expand=True,
            on_change=self._on_search_change,
        )
        self.meetings_column = ft.Column(spacing=10)
        self.vault_query = ""
        prefs = self.store.get_model_prefs()
        self.max_tokens_label = ft.Text(f"Max output tokens: {prefs.max_tokens}", size=12, color=Palette.MUTED)
        self.temperature_label = ft.Text(f"Temperature: {prefs.temperature:.2f}", size=12, color=Palette.MUTED)

    # ---- generic handlers ---------------------------------------------
    def _set_status(self, text: str) -> None:
        self.status_text = text
        self.status_label.value = text
        _safe_update(self.status_label)

    def _update_counter(self) -> None:
        words = len((self.notes_field.value or "").split())
        self.counter_text.value = f"{words}w · ~{int(words * 1.35)} tok" if words else ""

    def _on_notes_change(self, _e: Any) -> None:
        self._update_counter()
        _safe_update(self.counter_text)

    def _on_title_change(self, e: Any) -> None:
        self.current_title = e.control.value or "Untitled meeting"

    def _on_page_resized(self, _e: Any) -> None:
        mode = device_layout_mode(self.page.width)
        compact = is_compact_width(self.page.width)
        if (
            self._last_layout_mode is None
            or self._last_compact is None
            or mode != self._last_layout_mode
            or compact != self._last_compact
        ):
            if mode == "tablet":
                self.sidebar_expanded = False
            elif mode == "desktop":
                self.sidebar_expanded = True
            self._render_shell()

    def _on_nav_change(self, index: int) -> None:
        self.active_tab = index
        self._render_shell()

    def _toggle_sidebar(self, _e: Any) -> None:
        self.sidebar_expanded = not self.sidebar_expanded
        self._render_shell()

    def _new_brief(self, _e: Any = None) -> None:
        self.current_title = "Untitled meeting"
        self.title_field.value = self.current_title
        self.notes_field.value = ""
        self.last_result = None
        self.last_stt = None
        self.last_structured = {}
        self.last_audio_seconds = 0.0
        self._update_counter()
        self.active_tab = 0
        self._set_status("Ready · 100% on-device")
        self._render_shell()

    def _select_mode(self, mode_id: str) -> None:
        self.selected_mode = mode_id
        self._render_shell()

    def _load_sample(self, key: str) -> None:
        s = SAMPLE_NOTES[key]
        self.selected_mode = s["mode_id"]
        self.current_title = s["title"]
        self.title_field.value = s["title"]
        self.notes_field.value = s["text"]
        self.last_result = None
        self._update_counter()
        self._render_shell()

    async def _pick_sample_and_distill(self, key: str, mode_id: str | None = None) -> None:
        self._load_sample(key)
        if mode_id:
            self.selected_mode = mode_id
        await self._distill()

    def _clear_notes(self, _e: Any = None) -> None:
        self._new_brief()

    def _toggle_raw(self, _e: Any) -> None:
        self.show_raw = not self.show_raw
        self._render_shell()

    def _open_import_dialog(self, _e: Any = None) -> None:
        dlg = ft.AlertDialog(
            modal=True,
            bgcolor=Palette.CARD,
            shape=ft.RoundedRectangleBorder(radius=14),
            title=ft.Text("Import Local Audio File", size=16, weight=ft.FontWeight.W_600, color=Palette.TEXT),
            content=ft.Column(
                [
                    ft.Text(
                        "Enter a local .wav, .m4a, .mp3, .aac, or .caf path. Converted & transcribed offline.",
                        size=12,
                        color=Palette.MUTED,
                    ),
                    self.import_field,
                ],
                tight=True,
                width=400,
                spacing=10,
            ),
            actions=[
                ft.TextButton(content="Cancel", on_click=lambda _: self.page.pop_dialog()),
                ft.FilledButton(
                    content="Transcribe File",
                    bgcolor=Palette.PRIMARY,
                    color=Palette.PRIMARY_DARK,
                    style=_btn_style(),
                    on_click=self._confirm_import_dialog,
                ),
            ],
        )
        self.page.show_dialog(dlg)

    async def _confirm_import_dialog(self, e: Any) -> None:
        self.page.pop_dialog()
        await self._import_click(e)

    def _open_title_dialog(self, _e: Any = None) -> None:
        dlg = ft.AlertDialog(
            modal=True,
            bgcolor=Palette.CARD,
            shape=ft.RoundedRectangleBorder(radius=14),
            title=ft.Text("Save to Meeting Memory", size=16, weight=ft.FontWeight.W_600, color=Palette.TEXT),
            content=ft.Column([self.title_field], tight=True, width=380),
            actions=[
                ft.TextButton(content="Cancel", on_click=lambda _: self.page.pop_dialog()),
                ft.FilledButton(
                    content="Save",
                    bgcolor=Palette.PRIMARY,
                    color=Palette.PRIMARY_DARK,
                    style=_btn_style(),
                    on_click=self._confirm_save_dialog,
                ),
            ],
        )
        self.page.show_dialog(dlg)

    async def _confirm_save_dialog(self, e: Any) -> None:
        self.page.pop_dialog()
        await self._save_meeting_click(e)

    # ---- voice ---------------------------------------------------------
    async def _toggle_record(self, _e: Any) -> None:
        if self.recorder.is_recording:
            await self._stop_and_process()
            return
        if self.is_transcribing or self.is_running:
            return
        try:
            await asyncio.to_thread(self.recorder.start_recording)
        except VoiceRecordingError as exc:
            self._toast(str(exc), Palette.ROSE)
            self._set_status(f"Mic unavailable: {exc}")
            return
        self._set_status("Recording locally via CoreAudio...")
        self._render_shell()
        self.page.run_task(self._tick)

    async def _tick(self) -> None:
        while self.recorder.is_recording:
            self.timer_text.value = _mmss(self.recorder.elapsed_seconds())
            self.level_bar.value = self.recorder.normalized_level()
            self._pulse_phase = not self._pulse_phase
            self._recording_dot.opacity = 0.35 if self._pulse_phase else 1.0
            self._recording_dot.scale = 1.28 if self._pulse_phase else 1.0
            _safe_update(self.timer_text)
            _safe_update(self.level_bar)
            _safe_update(self._recording_dot)
            await asyncio.sleep(0.25)

    async def _stop_and_process(self) -> None:
        try:
            path = await asyncio.to_thread(self.recorder.stop_recording)
        except VoiceRecordingError as exc:
            self._toast(str(exc), Palette.ROSE)
            self._render_shell()
            return
        self.timer_text.value = "00:00"
        self.level_bar.value = 0.0
        await self._process_audio(path)

    async def _sample_click(self, _e: Any) -> None:
        if self.is_transcribing:
            return
        self._set_status("Synthesizing local spoken meeting sample...")
        self._render_shell()
        try:
            path = await asyncio.to_thread(synthesize_sample_meeting_wav)
        except VoiceRecordingError as exc:
            self._toast(str(exc), Palette.ROSE)
            self._render_shell()
            return
        await self._process_audio(path)

    async def _import_click(self, _e: Any) -> None:
        raw = (self.import_field.value or "").strip().strip("'\"")
        if not raw:
            self._toast("Enter the path to an audio file first.", Palette.AMBER)
            return
        try:
            path = await asyncio.to_thread(normalize_audio_file, Path(raw))
        except VoiceRecordingError as exc:
            self._toast(str(exc), Palette.ROSE)
            return
        await self._process_audio(path)

    async def _process_audio(self, path: Path) -> None:
        self.is_transcribing = True
        self._set_status("Transcribing offline with INT8 Whisper...")
        self._render_shell()
        try:
            res = await asyncio.to_thread(self.stt.transcribe_file, path, self._stt_model())
            self.last_stt = res
            self.last_audio_seconds = res.audio_duration_sec
            self.notes_field.value = res.formatted_transcript
            if self.current_title == "Untitled meeting":
                self.current_title = "Voice Meeting Brief"
                self.title_field.value = self.current_title
            self._update_counter()
            self._set_status(
                f"Transcribed {res.audio_duration_sec:.0f}s in {res.latency_sec:.1f}s ({res.rtfx:.0f}x RT)"
            )
            if self.store.get_flag("delete_audio", True):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
        except Exception as exc:
            self._toast(f"Transcription failed: {exc}", Palette.ROSE)
            self._set_status(f"Transcription failed: {exc}")
        finally:
            self.is_transcribing = False
            self._render_shell()
        if self.last_stt and self.store.get_flag("auto_distill", True):
            await self._distill()

    # ---- distill / memory ---------------------------------------------
    async def _distill_click(self, _e: Any) -> None:
        await self._distill()

    async def _distill(self) -> None:
        text = (self.notes_field.value or "").strip()
        if not text:
            self._toast("Paste notes or record audio first.", Palette.AMBER)
            return
        if self.is_running or self.is_benchmarking:
            return
        prefs = self.store.get_model_prefs()
        self.is_running = True
        self._set_status("Generating on-device via MLX...")
        self._render_shell()
        try:
            self.last_result = await asyncio.to_thread(
                self.engine.run,
                text,
                self.selected_mode,
                self._variant(),
                prefs.max_tokens,
                prefs.temperature,
                True,
                self.plan.max_input_chars,
            )
            self.store.increment_run_count()
            self._set_status("Ready · Saved runs feed Ask Memory")
        finally:
            self.is_running = False
            self._render_shell()

    async def _save_meeting_click(self, _e: Any) -> None:
        text = (self.notes_field.value or "").strip()
        if not text:
            self._toast("Nothing to save.", Palette.AMBER)
            return
        self._set_status("Extracting structured fields (summary, actions, risks)...")

        def work() -> tuple[dict[str, Any], str]:
            def complete(prompt: str, **kw: Any) -> str:
                return self.engine.complete(prompt, variant=self._variant(), **kw)

            return extract_structured(text, complete)

        try:
            structured, method = await asyncio.to_thread(work)
        except Exception:
            from brieflocal.structured import heuristic_extract

            structured, method = heuristic_extract(text), "heuristic"
        self.last_structured = structured
        brief = self.last_result.output_text if self.last_result else ""
        mid = await asyncio.to_thread(
            self.memory.add_meeting,
            self.current_title,
            text,
            brief,
            structured,
            self.last_audio_seconds,
        )
        if self.store.get_flag("auto_export", False):
            m = self.memory.get_meeting(mid)
            if m:
                export_meeting(m)
        self._toast(
            f"Saved to memory ({method}, {len(structured['action_items'])} actions).",
            Palette.SURFACE_ALT,
        )
        self._set_status("Saved · Searchable in Ask & Meetings")
        self._render_shell()

    async def _copy_output_click(self, _e: Any) -> None:
        if self.last_result:
            await self._safe_copy(self.last_result.output_text, "Copied brief.")

    async def _copy_md_click(self, _e: Any) -> None:
        if self.last_result:
            await self._safe_copy(export_brief_markdown(self.last_result, self.current_title), "Markdown copied.")

    # ---- ask -----------------------------------------------------------
    async def _ask_click(self, _e: Any) -> None:
        q = (self.question_field.value or "").strip()
        if not q or self.is_asking:
            return
        self.is_asking = True
        self._render_shell()

        def work() -> Answer:
            def gen(prompt: str) -> str:
                return self.engine.complete(prompt, variant=self._variant(), max_tokens=1024)

            try:
                return self.memory.ask(q, gen)
            except Exception:
                return self.memory.ask(q, None)

        try:
            self.last_answer = await asyncio.to_thread(work)
        finally:
            self.is_asking = False
            self._render_shell()

    # ---- meetings ------------------------------------------------------
    def _on_search_change(self, e: Any) -> None:
        self.vault_query = e.control.value or ""
        self._refresh_meetings()
        _safe_update(self.meetings_column)

    def _refresh_meetings(self) -> None:
        ms = self.memory.list_meetings()
        q = self.vault_query.lower().strip()
        if q:
            ms = [m for m in ms if q in m.title.lower() or q in m.transcript.lower()]
        cards: list[ft.Control] = []
        if not ms:
            cards.append(
                styled_card(
                    ft.Text(
                        "No saved meetings yet. Distill notes in Studio and click Save to Memory.",
                        size=13,
                        color=Palette.MUTED,
                    )
                )
            )
        for m in ms:
            n_act = len(m.structured.get("action_items", []))
            preview_line = (
                m.structured.get("summary")
                or m.brief.replace("\n", " ")[:150]
                or m.transcript[:150]
            )
            cards.append(
                styled_card(
                    ft.Column(
                        [
                            ft.Row(
                                [
                                    _icon_badge(ft.Icons.DESCRIPTION_OUTLINED, Palette.PRIMARY, _BLUE_TINT, 30),
                                    ft.Column(
                                        [
                                            ft.Text(
                                                m.title,
                                                size=14,
                                                weight=ft.FontWeight.W_600,
                                                color=Palette.TEXT,
                                                max_lines=1,
                                                overflow=ft.TextOverflow.ELLIPSIS,
                                            ),
                                            ft.Text(m.created_at, size=11, color=Palette.SUBTLE),
                                        ],
                                        spacing=1,
                                        expand=True,
                                    ),
                                    pill_badge(
                                        f"{n_act} actions",
                                        _CYAN_TINT if n_act else Palette.SURFACE_ALT,
                                        Palette.CYAN if n_act else Palette.MUTED,
                                    ),
                                ],
                                spacing=10,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            ),
                            ft.Text(preview_line, size=12, color=Palette.MUTED, max_lines=2, overflow=ft.TextOverflow.ELLIPSIS),
                            ft.Divider(height=1, thickness=1, color=_HAIRLINE),
                            ft.Row(
                                [
                                    ft.FilledButton(
                                        content="Open in Studio",
                                        bgcolor=Palette.SURFACE_ALT,
                                        color=Palette.TEXT,
                                        style=_btn_style(radius=8, pad_h=12, pad_v=6),
                                        on_click=lambda _e, mm=m: self._open_meeting(mm),
                                    ),
                                    ft.OutlinedButton(
                                        content="Export .md",
                                        style=_btn_style(radius=8, pad_h=12, pad_v=6, border_color=_CARD_BORDER),
                                        on_click=lambda _e, mm=m: self._export_one(mm),
                                    ),
                                    ft.Container(expand=True),
                                    ft.IconButton(
                                        icon=ft.Icons.DELETE_OUTLINE,
                                        icon_size=18,
                                        icon_color=Palette.ROSE,
                                        tooltip="Delete meeting",
                                        on_click=lambda _e, mid=m.id: self._delete_meeting(mid),
                                    ),
                                ],
                                spacing=8,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            ),
                        ],
                        spacing=10,
                    ),
                    padding=16,
                    radius=12,
                )
            )
        self.meetings_column.controls = cards

    def _open_meeting(self, m: Any) -> None:
        self.current_title = m.title
        self.title_field.value = m.title
        self.notes_field.value = m.transcript
        self.last_structured = m.structured
        self.last_result = (
            InferenceResult(
                mode_id=self.selected_mode,
                output_text=m.brief,
                model_label="Saved Meeting Brief",
                quant_bits=4,
                backend="vault",
                latency_sec=0.0,
                output_tokens=len(m.brief.split()),
                tokens_per_sec=0.0,
                peak_memory_mb=0.0,
            )
            if m.brief
            else None
        )
        self._update_counter()
        self.active_tab = 0
        self._render_shell()

    def _export_one(self, m: Any) -> None:
        p = export_meeting(m)
        self._toast(f"Exported to {p}", Palette.SURFACE_ALT)

    def _delete_meeting(self, mid: int) -> None:
        self.memory.delete_meeting(mid)
        self._render_shell()

    def _toggle_action(self, item_id: int, done: bool) -> None:
        self.memory.set_action_done(item_id, done)
        self._render_shell()

    # ---- settings ------------------------------------------------------
    def _flag_switch(self, key: str, default: bool) -> ft.Switch:
        return ft.Switch(
            value=self.store.get_flag(key, default),
            active_track_color=Palette.EMERALD,
            active_color="#FFFFFF",
            inactive_track_color="#39393D",
            inactive_thumb_color="#FFFFFF",
            on_change=lambda e, k=key: self._set_flag(k, bool(e.control.value)),
        )

    def _set_flag(self, key: str, value: bool) -> None:
        self.store.set_flag(key, value)
        if key == "autotune":
            self._render_shell()

    def _update_variant(self, variant: str) -> None:
        if self.is_running or self.is_benchmarking:
            return
        p = self.store.get_model_prefs(self.engine.registry)
        self.store.set_model_prefs(variant, p.max_tokens, p.temperature, self.engine.registry)
        self.store.set_flag("autotune", False)
        self._render_shell()

    def _set_autotune_enabled(self) -> None:
        self.store.set_flag("autotune", True)
        self._render_shell()

    async def _install_llm_spec(self, spec: ModelSpec) -> None:
        if self.installing_model_id:
            return
        self.installing_model_id = spec.id
        self._toast(f"Downloading & quantizing {spec.name} ({spec.est_disk_mb} MB)...", Palette.SURFACE_ALT)
        self._render_shell()
        try:
            await asyncio.to_thread(install_and_quantize_spec, spec, self.engine.models_dir)
            self.plan = hardware.tune(self.hw, self.engine.available_variants(), self.stt.available_local_models())
            self._update_variant(spec.id)
            self._toast(f"{spec.name} ready locally!", Palette.SURFACE_ALT)
        except Exception as exc:
            self._toast(f"Model install failed: {exc}", Palette.ROSE)
        finally:
            self.installing_model_id = None
            self._render_shell()

    async def _install_stt_model(self, model_id: str) -> None:
        if self.installing_model_id:
            return
        self.installing_model_id = f"stt:{model_id}"
        self._toast(f"Downloading Whisper {model_id} locally...", Palette.SURFACE_ALT)
        self._render_shell()
        try:
            await asyncio.to_thread(download_stt_model, model_id, self.stt.models_dir)
            self.store.set_text("stt_model", model_id)
            self.store.set_flag("autotune", False)
            self._toast(f"Whisper {model_id} cached offline.", Palette.SURFACE_ALT)
        except Exception as exc:
            self._toast(f"Whisper download failed: {exc}", Palette.ROSE)
        finally:
            self.installing_model_id = None
            self._render_shell()

    def _open_add_model_dialog(self, _e: Any = None) -> None:
        id_f = self._tf(label="Model ID slug", hint_text="e.g. smollm2-1.7b-4bit")
        name_f = self._tf(label="Display Name", hint_text="e.g. SmolLM2 1.7B (4-bit)")
        repo_f = self._tf(label="Hugging Face Repo", hint_text="e.g. HuggingFaceTB/SmolLM2-1.7B-Instruct")
        ram_f = self._tf(label="Min RAM (GB)", value="8")
        bits_dd = ft.Dropdown(
            label="Quantization",
            value="4",
            bgcolor=Palette.SURFACE_ALT,
            options=[
                ft.dropdown.Option(key="4", text="4-bit (fast & compact)"),
                ft.dropdown.Option(key="8", text="8-bit (higher precision)"),
            ],
        )

        def save_custom(_ev: Any) -> None:
            try:
                spec = self.engine.registry.add_custom_model(
                    model_id=id_f.value or "",
                    name=name_f.value or "",
                    hf_repo=repo_f.value or "",
                    bits=int(bits_dd.value or "4"),
                    min_ram_gb=float(ram_f.value or "8"),
                )
            except Exception as exc:
                self._toast(str(exc), Palette.ROSE)
                return
            self.page.pop_dialog()
            self._toast(f"Added {spec.name}. Click Download & Quantize to install.", Palette.SURFACE_ALT)
            self._render_shell()

        dlg = ft.AlertDialog(
            modal=True,
            bgcolor=Palette.CARD,
            shape=ft.RoundedRectangleBorder(radius=14),
            title=ft.Text("Add Custom Hugging Face Model", size=16, weight=ft.FontWeight.W_600, color=Palette.TEXT),
            content=ft.Column([id_f, name_f, repo_f, ft.Row([bits_dd, ram_f], spacing=8)], tight=True, width=420, spacing=10),
            actions=[
                ft.TextButton(content="Cancel", on_click=lambda _: self.page.pop_dialog()),
                ft.FilledButton(
                    content="Add Model",
                    bgcolor=Palette.PRIMARY,
                    color=Palette.PRIMARY_DARK,
                    style=_btn_style(),
                    on_click=save_custom,
                ),
            ],
        )
        self.page.show_dialog(dlg)

    def _remove_custom_model(self, model_id: str) -> None:
        self.engine.registry.remove_custom_model(model_id)
        if resolve_model_id(self._variant()) == model_id:
            self._set_autotune_enabled()
        else:
            self._render_shell()

    def _update_stt_model(self, e: Any) -> None:
        self.store.set_text("stt_model", e.control.value or "tiny.en")
        self.store.set_flag("autotune", False)

    def _update_max_tokens(self, e: Any) -> None:
        raw = 600 if e.control.value is None else int(round(float(e.control.value)))
        p = self.store.get_model_prefs()
        self.store.set_model_prefs(p.variant, raw, p.temperature)
        self.max_tokens_label.value = f"Max output tokens: {self.store.get_model_prefs().max_tokens}"
        _safe_update(self.max_tokens_label)

    def _update_temperature(self, e: Any) -> None:
        raw = 0.25 if e.control.value is None else float(e.control.value)
        p = self.store.get_model_prefs()
        self.store.set_model_prefs(p.variant, p.max_tokens, raw)
        self.temperature_label.value = f"Temperature: {self.store.get_model_prefs().temperature:.2f}"
        _safe_update(self.temperature_label)

    def _wipe_audio(self, _e: Any) -> None:
        self._toast(f"Deleted {wipe_recordings()} recording(s).", Palette.SURFACE_ALT)

    def _wipe_memory(self, _e: Any) -> None:
        self.memory.wipe_all()
        self.last_answer = None
        self._toast("All meeting memory deleted.", Palette.SURFACE_ALT)
        self._render_shell()

    def _export_all(self, _e: Any) -> None:
        ms = self.memory.list_meetings()
        for m in ms:
            export_meeting(m)
        self._toast(f"Exported {len(ms)} meeting(s) to {DEFAULT_VAULT}", Palette.SURFACE_ALT)

    async def _speed_test(self, _e: Any) -> None:
        if self.is_benchmarking or self.is_running:
            return
        self.is_benchmarking = True
        self._render_shell()
        try:
            self.live_speed_result = await asyncio.to_thread(
                self.engine.run,
                BENCHMARK_PROMPT_TEXT,
                "executive_recap",
                self._variant(),
                120,
                0.0,
                True,
            )
        finally:
            self.is_benchmarking = False
            self._render_shell()

    # ---- interactive tutorial ------------------------------------------
    def _build_tutorial_slide(self, step_idx: int) -> ft.Container:
        step = TUTORIAL_STEPS[step_idx]
        return ft.Container(
            key=f"tut-step-{step['id']}",
            padding=ft.Padding.only(top=6, bottom=4),
            content=ft.Column(
                [
                    ft.Row(
                        [
                            _icon_badge(step["icon"], step["color"], step["tint"], 38),
                            ft.Column(
                                [
                                    pill_badge(step["badge"], step["tint"], step["color"]),
                                    ft.Text(step["title"], size=16, weight=ft.FontWeight.W_600, color=Palette.TEXT),
                                ],
                                spacing=4,
                                expand=True,
                            ),
                        ],
                        spacing=12,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    ft.Text(step["summary"], size=13, color=Palette.MUTED),
                    ft.Container(
                        padding=ft.Padding.all(12),
                        bgcolor=Palette.SIDEBAR,
                        border=ft.Border.all(1, _HAIRLINE),
                        border_radius=ft.BorderRadius.all(8),
                        content=ft.Text(step["code"], size=11, color=Palette.CYAN, selectable=True),
                    ),
                    ft.Row(
                        [
                            ft.OutlinedButton(
                                content=step["action_label"],
                                icon=ft.Icons.ARROW_FORWARD,
                                style=_btn_style(radius=8, pad_h=12, pad_v=6, border_color=_BORDER_STRONG),
                                on_click=lambda _e, aid=step["action_id"]: self._run_tutorial_action(aid),
                            )
                        ],
                        alignment=ft.MainAxisAlignment.START,
                    ),
                ],
                spacing=12,
            ),
        )

    def _build_tutorial_dots(self, active_idx: int) -> list[ft.Control]:
        dots: list[ft.Control] = []
        for idx in range(len(TUTORIAL_STEPS)):
            is_cur = idx == active_idx
            dots.append(
                ft.Container(
                    width=24 if is_cur else 7,
                    height=7,
                    border_radius=ft.BorderRadius.all(4),
                    bgcolor=Palette.PRIMARY if is_cur else _BORDER_STRONG,
                    animate=_ANIM_SMOOTH,
                    on_click=lambda _e, t=idx: self._set_tutorial_step(t),
                )
            )
        return dots

    def _set_tutorial_step(self, step_idx: int) -> None:
        self.tutorial_step = max(0, min(len(TUTORIAL_STEPS) - 1, int(step_idx)))
        if self._tutorial_switcher is not None:
            self._tutorial_switcher.content = self._build_tutorial_slide(self.tutorial_step)
            _safe_update(self._tutorial_switcher)
        if self._tutorial_dots_row is not None:
            self._tutorial_dots_row.controls = self._build_tutorial_dots(self.tutorial_step)
            _safe_update(self._tutorial_dots_row)
        if self._tutorial_prev_btn is not None:
            self._tutorial_prev_btn.disabled = self.tutorial_step == 0
            _safe_update(self._tutorial_prev_btn)
        if self._tutorial_next_btn is not None:
            self._tutorial_next_btn.content = "Done" if self.tutorial_step == len(TUTORIAL_STEPS) - 1 else "Next"
            _safe_update(self._tutorial_next_btn)

    def _close_tutorial(self, mark_seen: bool = True) -> None:
        if mark_seen:
            self.store.set_flag("tutorial_seen", True)
        try:
            self.page.pop_dialog()
        except Exception:
            pass

    def _run_tutorial_action(self, action_id: str) -> None:
        self._close_tutorial(mark_seen=False)
        if action_id == "studio_sample":
            self.active_tab = 0
            self._load_sample("product_sync")
        elif action_id == "ask":
            self._on_nav_change(1)
        elif action_id == "quant_lab":
            self._on_nav_change(3)
        elif action_id == "settings_mcp":
            self._on_nav_change(4)

    def _open_tutorial(self, _e: Any = None) -> None:
        self.tutorial_step = 0
        self._tutorial_switcher = ft.AnimatedSwitcher(
            content=self._build_tutorial_slide(0),
            duration=220,
            reverse_duration=140,
            transition=ft.AnimatedSwitcherTransition.FADE,
            switch_in_curve=ft.AnimationCurve.EASE_OUT_CUBIC,
            switch_out_curve=ft.AnimationCurve.EASE_IN,
        )
        self._tutorial_dots_row = ft.Row(self._build_tutorial_dots(0), spacing=6, vertical_alignment=ft.CrossAxisAlignment.CENTER)
        self._tutorial_prev_btn = ft.TextButton(
            content="Back",
            disabled=True,
            on_click=lambda _: self._set_tutorial_step(self.tutorial_step - 1),
        )
        self._tutorial_next_btn = ft.FilledButton(
            content="Next",
            bgcolor=Palette.PRIMARY,
            color="#FFFFFF",
            style=_btn_style(radius=8, pad_h=16, pad_v=8),
            on_click=lambda _: (
                self._close_tutorial(True)
                if self.tutorial_step >= len(TUTORIAL_STEPS) - 1
                else self._set_tutorial_step(self.tutorial_step + 1)
            ),
        )
        dlg = ft.AlertDialog(
            modal=True,
            bgcolor=Palette.CARD,
            shape=ft.RoundedRectangleBorder(radius=16),
            title=ft.Row(
                [
                    sparkle_avatar(24),
                    ft.Text("BriefLocal Interactive Guide", size=16, weight=ft.FontWeight.W_600, color=Palette.TEXT),
                ],
                spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            content=ft.Container(
                width=480,
                content=ft.Column(
                    [
                        self._tutorial_switcher,
                        ft.Divider(height=1, thickness=1, color=_HAIRLINE),
                        self._tutorial_dots_row,
                    ],
                    spacing=12,
                    tight=True,
                ),
            ),
            actions=[
                ft.TextButton(content="Close", on_click=lambda _: self._close_tutorial(True)),
                self._tutorial_prev_btn,
                self._tutorial_next_btn,
            ],
        )
        self.page.show_dialog(dlg)

    # ---- Apple macOS Sequoia Window Chrome: Top Bar & Sidebar -----------
    def _build_top_bar(self, layout_mode: str) -> ft.Container:
        compact = layout_mode == "mobile"
        variant = self._variant()
        auto = self.store.get_flag("autotune", True)
        spec = self.engine.registry.get(variant)
        short_name = spec.name if spec else variant.upper()
        model_label = f"{short_name}" + (" · Auto" if auto else "")

        installed_ids = self.engine.available_model_ids()
        menu_items: list[ft.PopupMenuItem] = [
            ft.PopupMenuItem(
                content=ft.Text(f"Auto-Tune ({self.plan.reason})"),
                icon=ft.Icons.AUTO_FIX_HIGH,
                on_click=lambda _: self._set_autotune_enabled(),
            )
        ]
        for mid in installed_ids:
            mspec = self.engine.registry.get(mid)
            if mspec:
                menu_items.append(
                    ft.PopupMenuItem(
                        content=ft.Text(f"{mspec.name} · {mspec.est_disk_mb} MB"),
                        icon=ft.Icons.MEMORY,
                        on_click=lambda _e, target=mid: self._update_variant(target),
                    )
                )
        menu_items.append(
            ft.PopupMenuItem(
                content=ft.Text("Manage / Add Models..."),
                icon=ft.Icons.ADD_CIRCLE_OUTLINE,
                on_click=lambda _: self._on_nav_change(4),
            )
        )

        model_menu = ft.PopupMenuButton(
            bgcolor=Palette.CARD,
            content=ft.Container(
                padding=ft.Padding.symmetric(horizontal=10, vertical=5),
                border_radius=ft.BorderRadius.all(8),
                bgcolor=Palette.CARD,
                border=ft.Border.all(1, _CARD_BORDER),
                content=ft.Row(
                    [
                        ft.Container(
                            width=6,
                            height=6,
                            border_radius=ft.BorderRadius.all(3),
                            bgcolor=Palette.PRIMARY,
                        ),
                        ft.Text(
                            model_label,
                            size=12,
                            weight=ft.FontWeight.W_500,
                            color=Palette.TEXT,
                            max_lines=1,
                            overflow=ft.TextOverflow.ELLIPSIS,
                        ),
                        ft.Icon(ft.Icons.KEYBOARD_ARROW_DOWN, size=15, color=Palette.SUBTLE),
                    ],
                    spacing=6,
                    tight=True,
                ),
            ),
            items=menu_items,
        )

        left_items: list[ft.Control] = []
        if is_compact_width(self.page.width):
            left_items.extend(
                [
                    ft.IconButton(
                        icon=ft.Icons.EDIT_NOTE,
                        icon_size=20,
                        icon_color=Palette.PRIMARY,
                        tooltip="New Brief",
                        on_click=self._new_brief,
                    ),
                    ft.Text("BriefLocal", size=15, weight=ft.FontWeight.W_600, color=Palette.TEXT),
                    model_menu,
                ]
            )
        else:
            left_items.extend(
                [
                    ft.Text(TABS[self.active_tab], size=15, weight=ft.FontWeight.W_600, color=Palette.TEXT),
                    model_menu,
                ]
            )

        has_llm = bool(installed_ids)
        chip_short = self.hw.chip.replace("Apple ", "")
        status_label_text = "On-Device" if has_llm else "Fallback"
        if not compact:
            status_label_text = f"{status_label_text} · {self.hw.ram_gb:g} GB {chip_short}"
        status_pill = ft.Container(
            padding=ft.Padding.symmetric(horizontal=10, vertical=5),
            bgcolor=Palette.CARD,
            border=ft.Border.all(1, _CARD_BORDER),
            border_radius=ft.BorderRadius.all(999),
            content=ft.Row(
                [
                    ft.Container(
                        width=6,
                        height=6,
                        border_radius=ft.BorderRadius.all(3),
                        bgcolor=Palette.EMERALD if has_llm else Palette.AMBER,
                    ),
                    ft.Text(
                        status_label_text,
                        size=11,
                        weight=ft.FontWeight.W_500,
                        color=Palette.MUTED,
                    ),
                ],
                spacing=6,
                tight=True,
            ),
        )

        tutorial_btn = _attach_hover(
            ft.Container(
                padding=ft.Padding.symmetric(horizontal=10, vertical=5),
                bgcolor=Palette.CARD,
                border=ft.Border.all(1, _CARD_BORDER),
                border_radius=ft.BorderRadius.all(999),
                tooltip="Open interactive tutorial",
                on_click=self._open_tutorial,
                content=ft.Row(
                    [
                        ft.Icon(ft.Icons.SCHOOL_OUTLINED, size=14, color=Palette.PRIMARY),
                        ft.Text("Tutorial", size=11, weight=ft.FontWeight.W_500, color=Palette.TEXT)
                        if not compact
                        else ft.Container(width=0, height=0),
                    ],
                    spacing=5,
                    tight=True,
                ),
            ),
            normal_bg=Palette.CARD,
            hover_bg=Palette.SURFACE_ALT,
            normal_border=_CARD_BORDER,
            hover_border=_BORDER_STRONG,
            hover_scale=1.02,
        )

        return ft.Container(
            height=52,
            padding=ft.Padding.symmetric(horizontal=12 if compact else 22),
            bgcolor=Palette.BG,
            border=ft.Border.only(bottom=ft.BorderSide(1, _HAIRLINE)),
            content=ft.Row(
                [
                    ft.Row(left_items, spacing=10, vertical_alignment=ft.CrossAxisAlignment.CENTER, tight=True),
                    ft.Row([tutorial_btn, status_pill], spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER, tight=True),
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        )

    def _build_sidebar(self) -> ft.Container:
        expanded = self.sidebar_expanded
        width = 240 if expanded else 68

        header_row = (
            ft.Row(
                [
                    ft.Row(
                        [
                            sparkle_avatar(24),
                            ft.Text("BriefLocal", size=14, weight=ft.FontWeight.W_600, color=Palette.TEXT),
                        ],
                        spacing=8,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        tight=True,
                    ),
                    ft.IconButton(
                        icon=ft.Icons.VIEW_SIDEBAR_OUTLINED,
                        icon_size=18,
                        icon_color=Palette.MUTED,
                        tooltip="Collapse sidebar",
                        on_click=self._toggle_sidebar,
                    ),
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )
            if expanded
            else ft.Row(
                [
                    ft.IconButton(
                        icon=ft.Icons.VIEW_SIDEBAR_OUTLINED,
                        icon_size=18,
                        icon_color=Palette.MUTED,
                        tooltip="Expand sidebar",
                        on_click=self._toggle_sidebar,
                    )
                ],
                alignment=ft.MainAxisAlignment.CENTER,
            )
        )

        new_btn = _attach_hover(
            ft.Container(
                height=36,
                padding=ft.Padding.symmetric(horizontal=12),
                border_radius=ft.BorderRadius.all(8),
                bgcolor=Palette.PRIMARY,
                on_click=self._new_brief,
                content=ft.Row(
                    [
                        ft.Icon(ft.Icons.EDIT_NOTE, size=17, color="#FFFFFF"),
                        ft.Text("New Brief", size=13, weight=ft.FontWeight.W_600, color="#FFFFFF"),
                    ],
                    spacing=8,
                    alignment=ft.MainAxisAlignment.CENTER,
                ),
            )
            if expanded
            else ft.Container(
                width=42,
                height=36,
                border_radius=ft.BorderRadius.all(8),
                bgcolor=Palette.PRIMARY,
                alignment=ft.Alignment.CENTER,
                tooltip="New Brief",
                on_click=self._new_brief,
                content=ft.Icon(ft.Icons.EDIT_NOTE, size=18, color="#FFFFFF"),
            ),
            normal_bg=Palette.PRIMARY,
            hover_bg="#2194FF",
            hover_scale=1.02,
        )

        nav_items: list[ft.Control] = []
        for idx, (label, icon) in enumerate(zip(TABS, TAB_ICONS)):
            active = idx == self.active_tab
            row_controls: list[ft.Control] = [
                ft.Icon(icon, size=18, color=Palette.PRIMARY if active else Palette.MUTED)
            ]
            if expanded:
                row_controls.append(
                    ft.Text(
                        label,
                        size=13,
                        weight=ft.FontWeight.W_600 if active else ft.FontWeight.W_400,
                        color=Palette.ACTIVE_TEXT if active else Palette.MUTED,
                    )
                )
            nav_bg = Palette.ACTIVE_PILL if active else ft.Colors.TRANSPARENT
            nav_row = ft.Container(
                padding=ft.Padding.symmetric(horizontal=10, vertical=8),
                border_radius=ft.BorderRadius.all(8),
                bgcolor=nav_bg,
                tooltip=None if expanded else label,
                on_click=lambda _e, target=idx: self._on_nav_change(target),
                content=ft.Row(
                    row_controls,
                    spacing=10,
                    alignment=ft.MainAxisAlignment.START if expanded else ft.MainAxisAlignment.CENTER,
                ),
            )
            if not active:
                _attach_hover(nav_row, normal_bg=ft.Colors.TRANSPARENT, hover_bg="#1F1F23")
            else:
                nav_row.animate = _ANIM_SMOOTH
            nav_items.append(nav_row)

        recent_section: list[ft.Control] = []
        if expanded:
            meetings = self.memory.list_meetings()[:6]
            recent_section.append(
                ft.Container(
                    padding=ft.Padding.only(left=8, top=14, bottom=4),
                    content=ft.Text("RECENTS", size=11, weight=ft.FontWeight.W_600, color=Palette.SUBTLE),
                )
            )
            if not meetings:
                recent_section.append(
                    ft.Container(
                        padding=ft.Padding.symmetric(horizontal=8, vertical=6),
                        content=ft.Text("No saved meetings yet", size=12, color=Palette.SUBTLE),
                    )
                )
            else:
                for m in meetings:
                    recent_row = _attach_hover(
                        ft.Container(
                            padding=ft.Padding.symmetric(horizontal=8, vertical=6),
                            border_radius=ft.BorderRadius.all(8),
                            bgcolor=ft.Colors.TRANSPARENT,
                            on_click=lambda _e, mm=m: self._open_meeting(mm),
                            content=ft.Row(
                                [
                                    ft.Icon(ft.Icons.DESCRIPTION_OUTLINED, size=14, color=Palette.SUBTLE),
                                    ft.Text(
                                        m.title,
                                        size=12,
                                        color=Palette.MUTED,
                                        max_lines=1,
                                        overflow=ft.TextOverflow.ELLIPSIS,
                                        expand=True,
                                    ),
                                ],
                                spacing=8,
                            ),
                        ),
                        normal_bg=ft.Colors.TRANSPARENT,
                        hover_bg="#1F1F23",
                    )
                    recent_section.append(recent_row)

        footer = (
            ft.Container(
                padding=ft.Padding.only(top=10, left=6, right=6, bottom=2),
                border=ft.Border.only(top=ft.BorderSide(1, _HAIRLINE)),
                content=ft.Row(
                    [
                        ft.Container(width=6, height=6, border_radius=ft.BorderRadius.all(3), bgcolor=Palette.EMERALD),
                        ft.Text(
                            f"Offline · {len(self.memory.list_meetings())} saved",
                            size=11,
                            color=Palette.SUBTLE,
                        ),
                    ],
                    spacing=8,
                ),
            )
            if expanded
            else ft.Container(height=0)
        )

        self._sidebar_shell.width = width
        self._sidebar_shell.content = ft.Column(
            [
                header_row,
                ft.Container(padding=ft.Padding.only(top=6, bottom=6), content=new_btn),
                ft.Column(nav_items, spacing=2),
                ft.Column(recent_section, spacing=2, scroll=ft.ScrollMode.AUTO, expand=True),
                footer,
            ],
            spacing=4,
            expand=True,
        )
        return self._sidebar_shell

    # ---- Studio View (Apple Document Canvas + Refined Dock) -------------
    def _build_hero_state(self) -> ft.Control:
        is_mobile = device_layout_mode(self.page.width) == "mobile"

        def starter_card(title: str, sub: str, icon: Any, color: str, tint: str, handler: Any) -> ft.Container:
            return styled_card(
                col={"xs": 12, "sm": 6},
                padding=16,
                bgcolor=Palette.CARD,
                border_color=_CARD_BORDER,
                radius=12,
                on_click=handler,
                content=ft.Column(
                    [
                        ft.Row(
                            [
                                _icon_badge(icon, color, tint, 32),
                                ft.Icon(ft.Icons.CHEVRON_RIGHT, size=16, color=Palette.SUBTLE),
                            ],
                            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                        ft.Text(title, size=14, weight=ft.FontWeight.W_600, color=Palette.TEXT),
                        ft.Text(
                            sub,
                            size=12,
                            color=Palette.MUTED,
                            max_lines=2,
                            overflow=ft.TextOverflow.ELLIPSIS,
                        ),
                    ],
                    spacing=8,
                ),
            )

        cards = ft.ResponsiveRow(
            [
                starter_card(
                    "Spoken Voice Demo",
                    "Synthesize local speech · INT8 Whisper · 4-bit MLX brief",
                    ft.Icons.RECORD_VOICE_OVER_OUTLINED,
                    Palette.EMERALD,
                    _GREEN_TINT,
                    self._sample_click,
                ),
                starter_card(
                    "Q3 Launch Sync",
                    "Distill a confidential engineering & release recap",
                    ft.Icons.SUMMARIZE_OUTLINED,
                    Palette.PRIMARY,
                    _BLUE_TINT,
                    lambda _: self._load_sample("product_sync"),
                ),
                starter_card(
                    "Risk & Blocker Radar",
                    "Extract root blockers, trade-offs, and open questions",
                    ft.Icons.WARNING_AMBER_OUTLINED,
                    Palette.AMBER,
                    _ORANGE_TINT,
                    lambda _: self._pick_sample_and_distill("product_sync", "risk_radar"),
                ),
                starter_card(
                    "Ask Past Meetings",
                    "Search decisions & quotes across saved SQLite memory",
                    ft.Icons.FORUM_OUTLINED,
                    Palette.CYAN,
                    _CYAN_TINT,
                    lambda _: self._on_nav_change(1),
                ),
            ],
            spacing=12,
            run_spacing=12,
        )

        hero_badge = sparkle_avatar(38 if is_mobile else 46)
        hero_badge.animate_scale = _ANIM_FAST
        hero_badge.scale = 1.0
        hero_badge.on_hover = lambda e: (
            setattr(e.control, "scale", 1.08 if e.data in (True, "true") else 1.0),
            _safe_update(e.control),
        )

        return ft.Container(
            padding=ft.Padding.only(top=18 if is_mobile else 42, bottom=16),
            content=ft.Column(
                [
                    ft.Column(
                        [
                            hero_badge,
                            ft.Text(
                                "BriefLocal Studio",
                                size=26 if is_mobile else 32,
                                weight=ft.FontWeight.W_600,
                                color=Palette.TEXT,
                                text_align=ft.TextAlign.CENTER,
                            ),
                            ft.Text(
                                "Record a meeting or paste notes — transcribed & distilled entirely on this Mac.",
                                size=13 if is_mobile else 15,
                                color=Palette.MUTED,
                                text_align=ft.TextAlign.CENTER,
                            ),
                        ],
                        spacing=10,
                        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    ft.Container(height=16),
                    cards,
                ],
                spacing=8,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        )

    def _build_conversation_thread(self) -> ft.Control:
        items: list[ft.Control] = []

        notes_preview = (self.notes_field.value or "").strip()
        if notes_preview:
            stt_pills: list[ft.Control] = []
            if self.last_stt:
                r = self.last_stt
                stt_pills = [
                    pill_badge(f"{r.audio_duration_sec:.0f}s audio", Palette.SURFACE_ALT, Palette.TEXT),
                    pill_badge(f"{r.rtfx:.0f}x RT · Whisper", _GREEN_TINT, Palette.EMERALD),
                ]
            items.append(
                styled_card(
                    ft.Column(
                        [
                            ft.Row(
                                [
                                    ft.Row(
                                        [
                                            _icon_badge(ft.Icons.DESCRIPTION_OUTLINED, Palette.PRIMARY, _BLUE_TINT, 24),
                                            ft.Text(
                                                self.current_title,
                                                size=13,
                                                weight=ft.FontWeight.W_600,
                                                color=Palette.TEXT,
                                            ),
                                        ],
                                        spacing=8,
                                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                        tight=True,
                                    ),
                                    ft.Row(stt_pills, spacing=6, tight=True) if stt_pills else ft.Container(height=0),
                                ],
                                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                wrap=True,
                            ),
                            ft.Divider(height=1, thickness=1, color=_HAIRLINE),
                            ft.Text(
                                notes_preview[:900] + ("..." if len(notes_preview) > 900 else ""),
                                size=13,
                                color=Palette.MUTED,
                            ),
                        ],
                        spacing=10,
                    ),
                    padding=16,
                    radius=12,
                )
            )

        if self.is_running or self.is_transcribing:
            spec = self.engine.registry.get(self._variant())
            active_name = spec.name if spec else self._variant()
            items.append(
                styled_card(
                    ft.Row(
                        [
                            sparkle_avatar(28),
                            ft.Column(
                                [
                                    ft.Text(
                                        "Transcribing audio with INT8 Whisper..."
                                        if self.is_transcribing
                                        else f"Distilling with {active_name}...",
                                        size=13,
                                        weight=ft.FontWeight.W_500,
                                        color=Palette.TEXT,
                                    ),
                                    ft.ProgressBar(
                                        color=Palette.PRIMARY,
                                        bgcolor=Palette.SURFACE_ALT,
                                        bar_height=3,
                                        border_radius=ft.BorderRadius.all(4),
                                    ),
                                ],
                                spacing=8,
                                expand=True,
                            ),
                        ],
                        spacing=12,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    padding=16,
                    radius=12,
                )
            )

        if self.last_result:
            r = self.last_result
            body: ft.Control = (
                ft.Text(r.output_text, size=14, color=Palette.TEXT, selectable=True)
                if self.show_raw
                else ft.Markdown(
                    r.output_text,
                    selectable=True,
                    extension_set=ft.MarkdownExtensionSet.GITHUB_FLAVORED,
                )
            )
            telemetry_text = f"{r.model_label} · {r.tokens_per_sec:.0f} tok/s · {r.latency_sec:.1f}s"
            if r.peak_memory_mb > 0:
                telemetry_text += f" · {r.peak_memory_mb:.0f} MB"

            extra_notes: list[ft.Control] = []
            if r.grounding_summary:
                extra_notes.append(pill_badge(r.grounding_summary, _GREEN_TINT, Palette.EMERALD))
            if r.backend == "fallback":
                extra_notes.append(
                    pill_badge("Rule-based preview (MLX weights unavailable)", _ORANGE_TINT, Palette.AMBER)
                )
            if r.truncated_input:
                extra_notes.append(pill_badge("Long input capped to context limit", _ORANGE_TINT, Palette.AMBER))

            items.append(
                ft.Column(
                    [
                        styled_card(
                            ft.Column(
                                [
                                    ft.Row(
                                        [
                                            ft.Row(
                                                [
                                                    sparkle_avatar(24),
                                                    ft.Text(
                                                        WORKFLOW_MODES[self.selected_mode].name,
                                                        size=13,
                                                        weight=ft.FontWeight.W_600,
                                                        color=Palette.TEXT,
                                                    ),
                                                ],
                                                spacing=8,
                                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                                tight=True,
                                            ),
                                            ft.Row(extra_notes, spacing=6, wrap=True, tight=True),
                                        ],
                                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                        wrap=True,
                                    ),
                                    ft.Divider(height=1, thickness=1, color=_HAIRLINE),
                                    body,
                                    ft.Divider(height=1, thickness=1, color=_HAIRLINE),
                                    ft.Row(
                                        [
                                            ft.Row(
                                                [
                                                    ft.OutlinedButton(
                                                        content="Copy",
                                                        icon=ft.Icons.CONTENT_COPY,
                                                        style=_btn_style(radius=8, pad_h=10, pad_v=6, border_color=_CARD_BORDER),
                                                        on_click=self._copy_output_click,
                                                    ),
                                                    ft.OutlinedButton(
                                                        content="Markdown",
                                                        icon=ft.Icons.DESCRIPTION_OUTLINED,
                                                        style=_btn_style(radius=8, pad_h=10, pad_v=6, border_color=_CARD_BORDER),
                                                        on_click=self._copy_md_click,
                                                    ),
                                                    ft.FilledButton(
                                                        content="Save to Memory",
                                                        icon=ft.Icons.BOOKMARK_ADD_OUTLINED,
                                                        bgcolor=Palette.SURFACE_ALT,
                                                        color=Palette.TEXT,
                                                        style=_btn_style(radius=8, pad_h=12, pad_v=6),
                                                        on_click=self._open_title_dialog,
                                                    ),
                                                    ft.TextButton(
                                                        content="Raw" if not self.show_raw else "Preview",
                                                        on_click=self._toggle_raw,
                                                    ),
                                                ],
                                                spacing=6,
                                                wrap=True,
                                                tight=True,
                                            ),
                                            ft.Text(telemetry_text, size=11, color=Palette.SUBTLE),
                                        ],
                                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                        wrap=True,
                                    ),
                                ],
                                spacing=12,
                            ),
                            padding=20,
                            radius=12,
                            border_color=Palette.BORDER,
                        ),
                        ft.Container(
                            padding=ft.Padding.only(left=4),
                            content=ft.Text(AI_VERIFICATION_DISCLAIMER, size=10, color=Palette.SUBTLE),
                        ),
                    ],
                    spacing=6,
                )
            )

        if self.last_structured:
            st = self.last_structured
            st_rows: list[ft.Control] = [
                ft.Row(
                    [
                        _icon_badge(ft.Icons.CHECK_CIRCLE_OUTLINE, Palette.EMERALD, _GREEN_TINT, 24),
                        ft.Text("Saved Structure", size=13, weight=ft.FontWeight.W_600, color=Palette.TEXT),
                    ],
                    spacing=8,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
            ]
            if st.get("summary"):
                st_rows.append(ft.Text(st["summary"], size=12, color=Palette.MUTED))
            for a in st.get("action_items", []):
                who = f"{a['owner']}: " if a.get("owner") else ""
                due = f" · due {a['due']}" if a.get("due") else ""
                st_rows.append(ft.Text(f"☐  {who}{a['task']}{due}", size=12, color=Palette.TEXT))
            for rk in st.get("risks", []):
                st_rows.append(ft.Text(f"⚠  {rk}", size=12, color=Palette.AMBER))
            items.append(styled_card(ft.Column(st_rows, spacing=8), padding=16, radius=12))

        return ft.Column(items, spacing=14)

    def _build_floating_composer(self) -> ft.Control:
        rec = self.recorder.is_recording
        busy = self.is_running or self.is_transcribing
        mode_label = WORKFLOW_MODES[self.selected_mode].short_label

        plus_menu = ft.PopupMenuButton(
            bgcolor=Palette.CARD,
            tooltip="Add audio or sample",
            content=ft.Container(
                width=32,
                height=32,
                border_radius=ft.BorderRadius.all(8),
                bgcolor=Palette.SURFACE_ALT,
                alignment=ft.Alignment.CENTER,
                content=ft.Icon(ft.Icons.ADD, size=18, color=Palette.TEXT),
            ),
            items=[
                ft.PopupMenuItem(
                    content=ft.Text("Import audio file (.wav / .m4a / .mp3)..."),
                    icon=ft.Icons.UPLOAD_FILE,
                    on_click=self._open_import_dialog,
                ),
                ft.PopupMenuItem(
                    content=ft.Text("Generate spoken meeting sample"),
                    icon=ft.Icons.RECORD_VOICE_OVER,
                    on_click=self._sample_click,
                ),
                ft.PopupMenuItem(
                    content=ft.Text("Load Q3 Launch Sync sample"),
                    icon=ft.Icons.DESCRIPTION_OUTLINED,
                    on_click=lambda _: self._load_sample("product_sync"),
                ),
                ft.PopupMenuItem(
                    content=ft.Text("Clear composer"),
                    icon=ft.Icons.CLEAR_ALL,
                    on_click=self._clear_notes,
                ),
            ],
        )

        mode_menu = ft.PopupMenuButton(
            bgcolor=Palette.CARD,
            tooltip="Switch workflow mode",
            content=ft.Container(
                height=32,
                padding=ft.Padding.symmetric(horizontal=10),
                border_radius=ft.BorderRadius.all(8),
                bgcolor=Palette.SURFACE_ALT,
                content=ft.Row(
                    [
                        ft.Icon(ft.Icons.TUNE, size=14, color=Palette.PRIMARY),
                        ft.Text(mode_label, size=12, weight=ft.FontWeight.W_500, color=Palette.TEXT),
                        ft.Icon(ft.Icons.KEYBOARD_ARROW_DOWN, size=14, color=Palette.SUBTLE),
                    ],
                    spacing=5,
                    tight=True,
                ),
            ),
            items=[
                ft.PopupMenuItem(
                    content=ft.Text(m.name),
                    checked=(mid == self.selected_mode),
                    on_click=lambda _e, target=mid: self._select_mode(target),
                )
                for mid, m in WORKFLOW_MODES.items()
            ],
        )

        mic_btn = _attach_hover(
            ft.Container(
                width=34,
                height=34,
                border_radius=ft.BorderRadius.all(8),
                bgcolor=_RED_TINT if rec else Palette.SURFACE_ALT,
                alignment=ft.Alignment.CENTER,
                tooltip="Stop & transcribe" if rec else "Record meeting offline",
                on_click=None if (busy and not rec) else self._toggle_record,
                content=ft.Icon(
                    ft.Icons.STOP_CIRCLE if rec else ft.Icons.MIC_NONE,
                    size=18,
                    color=Palette.ROSE if rec else Palette.TEXT,
                ),
            ),
            normal_bg=_RED_TINT if rec else Palette.SURFACE_ALT,
            hover_bg=_RED_TINT if rec else "#3A3A3E",
            hover_scale=1.06,
        )

        send_btn = _attach_hover(
            ft.Container(
                width=34,
                height=34,
                border_radius=ft.BorderRadius.all(17),
                bgcolor=Palette.SURFACE_ALT if busy else Palette.PRIMARY,
                alignment=ft.Alignment.CENTER,
                tooltip="Distill on-device",
                on_click=None if busy else self._distill_click,
                content=ft.Icon(
                    ft.Icons.HOURGLASS_TOP if busy else ft.Icons.ARROW_UPWARD,
                    size=18,
                    color=Palette.SUBTLE if busy else Palette.PRIMARY_DARK,
                ),
            ),
            normal_bg=Palette.SURFACE_ALT if busy else Palette.PRIMARY,
            hover_bg=Palette.SURFACE_ALT if busy else "#2194FF",
            hover_scale=1.0 if busy else 1.08,
        )

        composer_children: list[ft.Control] = []
        if rec:
            composer_children.append(
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=12, vertical=8),
                    bgcolor=_RED_TINT,
                    border_radius=ft.BorderRadius.all(10),
                    content=ft.Row(
                        [
                            self._recording_dot,
                            self.timer_text,
                            self.level_bar,
                            ft.TextButton(content="Stop", on_click=self._toggle_record),
                        ],
                        spacing=10,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                )
            )

        composer_children.extend(
            [
                ft.Row([self.notes_field]),
                ft.Row(
                    [
                        ft.Row(
                            [plus_menu, mode_menu, self.counter_text],
                            spacing=8,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            tight=True,
                        ),
                        ft.Row(
                            [mic_btn, send_btn],
                            spacing=6,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            tight=True,
                        ),
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
            ]
        )

        return ft.Column(
            [
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=12, vertical=10),
                    bgcolor=Palette.CARD,
                    border=ft.Border.all(1, Palette.ROSE if rec else _BORDER_STRONG),
                    border_radius=ft.BorderRadius.all(16),
                    shadow=ft.BoxShadow(blur_radius=20, color="#33000000", offset=ft.Offset(0, 4)),
                    content=ft.Column(composer_children, spacing=6),
                ),
                ft.Row(
                    [self.status_label, ft.Text(CONSENT_NOTE, size=10, color=Palette.SUBTLE)],
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    wrap=True,
                ),
            ],
            spacing=6,
        )

    def _studio_view(self) -> ft.Control:
        show_hero = (
            self.last_result is None
            and self.last_stt is None
            and not self.is_running
            and not self.is_transcribing
            and not (self.notes_field.value or "").strip()
        )
        canvas = self._build_hero_state() if show_hero else self._build_conversation_thread()
        return ft.Container(
            expand=True,
            alignment=ft.Alignment.TOP_CENTER,
            content=ft.Container(
                width=820,
                expand=True,
                content=ft.Column(
                    [
                        ft.Column([canvas], scroll=ft.ScrollMode.AUTO, expand=True),
                        self._build_floating_composer(),
                    ],
                    spacing=12,
                    expand=True,
                ),
            ),
        )

    # ---- Ask Memory View (Apple Q&A Sheet) ------------------------------
    def _ask_view(self) -> ft.Control:
        n = len(self.memory.list_meetings())
        thread: list[ft.Control] = []

        if self.last_answer is None and not self.is_asking:
            thread.append(
                ft.Container(
                    padding=ft.Padding.only(top=52, bottom=20),
                    content=ft.Column(
                        [
                            _icon_badge(ft.Icons.FORUM_OUTLINED, Palette.PRIMARY, _BLUE_TINT, 48),
                            ft.Text("Ask Past Meetings", size=28, weight=ft.FontWeight.W_600, color=Palette.TEXT),
                            ft.Text(
                                f"Offline SQLite FTS5 + local LLM search across {n} saved meeting(s).",
                                size=14,
                                color=Palette.MUTED,
                                text_align=ft.TextAlign.CENTER,
                            ),
                        ],
                        spacing=10,
                        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                )
            )
        else:
            a = self.last_answer
            if a:
                thread.append(
                    ft.Row(
                        [
                            ft.Container(
                                padding=ft.Padding.symmetric(horizontal=16, vertical=10),
                                bgcolor=Palette.PRIMARY,
                                border_radius=ft.BorderRadius.all(16),
                                content=ft.Text(a.question, size=14, color="#FFFFFF"),
                            )
                        ],
                        alignment=ft.MainAxisAlignment.END,
                    )
                )
                src_pills = [
                    pill_badge(f"[{i}] {h.title} · {h.created_at}", _CYAN_TINT, Palette.CYAN)
                    for i, h in enumerate(a.sources, 1)
                ]
                thread.append(
                    styled_card(
                        ft.Column(
                            [
                                ft.Row(
                                    [
                                        sparkle_avatar(24),
                                        ft.Text("Memory Answer", size=13, weight=ft.FontWeight.W_600, color=Palette.TEXT),
                                        ft.Container(expand=True),
                                        pill_badge(f"Source: {a.backend}", Palette.SURFACE_ALT, Palette.MUTED),
                                    ],
                                    spacing=8,
                                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                ),
                                ft.Divider(height=1, thickness=1, color=_HAIRLINE),
                                ft.Markdown(
                                    a.text,
                                    selectable=True,
                                    extension_set=ft.MarkdownExtensionSet.GITHUB_FLAVORED,
                                ),
                                ft.Row(src_pills, wrap=True, spacing=6) if src_pills else ft.Container(height=0),
                            ],
                            spacing=10,
                        ),
                        padding=18,
                        radius=12,
                    )
                )

        ask_pill = ft.Container(
            padding=ft.Padding.symmetric(horizontal=12, vertical=8),
            bgcolor=Palette.CARD,
            border=ft.Border.all(1, _BORDER_STRONG),
            border_radius=ft.BorderRadius.all(16),
            shadow=ft.BoxShadow(blur_radius=18, color="#33000000", offset=ft.Offset(0, 4)),
            content=ft.Row(
                [
                    self.question_field,
                    ft.Container(
                        width=34,
                        height=34,
                        border_radius=ft.BorderRadius.all(17),
                        bgcolor=Palette.SURFACE_ALT if self.is_asking else Palette.PRIMARY,
                        alignment=ft.Alignment.CENTER,
                        on_click=None if self.is_asking else self._ask_click,
                        content=ft.Icon(
                            ft.Icons.HOURGLASS_TOP if self.is_asking else ft.Icons.ARROW_UPWARD,
                            size=18,
                            color=Palette.SUBTLE if self.is_asking else Palette.PRIMARY_DARK,
                        ),
                    ),
                ],
                spacing=8,
            ),
        )

        return ft.Container(
            expand=True,
            alignment=ft.Alignment.TOP_CENTER,
            content=ft.Container(
                width=820,
                expand=True,
                content=ft.Column(
                    [
                        ft.Column(thread, spacing=16, scroll=ft.ScrollMode.AUTO, expand=True),
                        ask_pill,
                    ],
                    spacing=12,
                    expand=True,
                ),
            ),
        )

    # ---- Meetings / Quant Lab / Settings (macOS Grouped Surfaces) -----
    def _meetings_view(self) -> ft.Control:
        self._refresh_meetings()
        actions = self.memory.open_action_items()
        act_rows: list[ft.Control] = []
        for it in actions[:12]:
            who = f"{it['owner']}: " if it["owner"] else ""
            due = f" · due {it['due']}" if it["due"] else ""
            act_rows.append(
                ft.Checkbox(
                    label=f"{who}{it['task']}{due} ({it['title']})",
                    value=False,
                    active_color=Palette.PRIMARY,
                    on_change=lambda e, i=it["id"]: self._toggle_action(i, bool(e.control.value)),
                )
            )
        if not act_rows:
            act_rows.append(ft.Text("No open action items.", size=13, color=Palette.SUBTLE))

        return ft.Container(
            expand=True,
            alignment=ft.Alignment.TOP_CENTER,
            content=ft.Container(
                width=860,
                expand=True,
                content=ft.Column(
                    [
                        _group_header("Open Action Items"),
                        styled_card(ft.Column(act_rows, spacing=4), padding=16, radius=12),
                        ft.Container(height=4),
                        _group_header(
                            "Saved Meetings · ~/.brieflocal",
                            trailing=ft.OutlinedButton(
                                content="Export All (.md)",
                                icon=ft.Icons.DOWNLOAD,
                                style=_btn_style(radius=8, pad_h=12, pad_v=6, border_color=_CARD_BORDER),
                                on_click=self._export_all,
                            ),
                        ),
                        self.vault_search_field,
                        self.meetings_column,
                    ],
                    spacing=10,
                    scroll=ft.ScrollMode.AUTO,
                    expand=True,
                ),
            ),
        )

    def _quant_lab_view(self) -> ft.Control:
        report = load_benchmark_report(self.benchmarks_dir)
        busy = self.is_benchmarking or self.is_running
        out: list[ft.Control] = [
            styled_card(
                ft.ResponsiveRow(
                    [
                        ft.Column(
                            col={"xs": 12, "md": 8},
                            spacing=4,
                            controls=[
                                ft.Text(
                                    "Quantization Lab",
                                    size=18,
                                    weight=ft.FontWeight.W_600,
                                    color=Palette.TEXT,
                                ),
                                ft.Text(
                                    "Apple Silicon Metal benchmarks — BF16 vs. 8-bit vs. 4-bit (MLX group-64).",
                                    size=12,
                                    color=Palette.MUTED,
                                ),
                            ],
                        ),
                        ft.Container(
                            col={"xs": 12, "md": 4},
                            alignment=ft.Alignment.CENTER_RIGHT,
                            content=ft.FilledButton(
                                content="Benchmarking..." if self.is_benchmarking else "Run Live Speed Test",
                                icon=ft.Icons.SPEED,
                                bgcolor=Palette.PRIMARY,
                                color=Palette.PRIMARY_DARK,
                                style=_btn_style(radius=8),
                                disabled=busy,
                                on_click=self._speed_test,
                            ),
                        ),
                    ],
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                padding=18,
                radius=12,
            )
        ]

        if self.live_speed_result:
            r = self.live_speed_result
            out.append(
                styled_card(
                    ft.Row(
                        [
                            _icon_badge(ft.Icons.BOLT, Palette.EMERALD, _GREEN_TINT, 28),
                            pill_badge(r.model_label, Palette.SURFACE_ALT, Palette.TEXT),
                            pill_badge(f"{r.tokens_per_sec:.1f} tok/s", _GREEN_TINT, Palette.EMERALD),
                            pill_badge(f"{r.latency_sec:.2f}s", Palette.SURFACE_ALT, Palette.MUTED),
                            pill_badge(f"Peak {r.peak_memory_mb:.0f} MB", _ORANGE_TINT, Palette.AMBER),
                        ],
                        wrap=True,
                        spacing=8,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    padding=14,
                    radius=12,
                    border_color=Palette.EMERALD,
                )
            )

        rows = report.get("results") if isinstance(report, dict) else None
        if isinstance(rows, list) and rows:
            valid = [r for r in rows if isinstance(r, dict) and "bits" in r]
            mx_d = max(1.0, max((float(r.get("disk_size_mb", 0)) for r in valid), default=1.0))
            mx_t = max(1.0, max((float(r.get("tokens_per_sec", 0)) for r in valid), default=1.0))
            cards = []
            for r in valid:
                bits = int(r.get("bits", 4))
                tone = Palette.EMERALD if bits == 4 else Palette.PRIMARY if bits == 8 else Palette.MUTED
                tint = _GREEN_TINT if bits == 4 else _BLUE_TINT if bits == 8 else Palette.SURFACE_ALT
                d, t = float(r.get("disk_size_mb", 0)), float(r.get("tokens_per_sec", 0))
                cards.append(
                    styled_card(
                        col={"xs": 12, "md": 4},
                        padding=18,
                        radius=12,
                        border_color=Palette.EMERALD if bits == 4 else _CARD_BORDER,
                        content=ft.Column(
                            [
                                ft.Row(
                                    [
                                        ft.Text(
                                            str(r.get("label", f"{bits}-bit")),
                                            size=14,
                                            weight=ft.FontWeight.W_600,
                                            color=Palette.TEXT,
                                            expand=True,
                                        ),
                                        pill_badge(f"{bits}-bit", tint, tone),
                                    ],
                                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                ),
                                ft.Text(f"{t:.1f}", size=26, weight=ft.FontWeight.W_600, color=Palette.TEXT),
                                ft.Text(
                                    f"tokens/sec · {float(r.get('speedup_vs_fp16', 1)):.2f}x baseline",
                                    size=11,
                                    color=Palette.SUBTLE,
                                ),
                                ft.ProgressBar(
                                    value=min(1.0, t / mx_t),
                                    color=tone,
                                    bgcolor=Palette.SURFACE_ALT,
                                    bar_height=4,
                                    border_radius=ft.BorderRadius.all(4),
                                ),
                                ft.Divider(height=1, thickness=1, color=_HAIRLINE),
                                ft.Row(
                                    [
                                        ft.Text(
                                            f"Disk {d:.0f} MB ({float(r.get('compression_ratio', 1)):.2f}x)",
                                            size=11,
                                            color=Palette.MUTED,
                                        ),
                                        ft.Text(
                                            f"{float(r.get('peak_memory_mb', 0)):.0f} MB RAM",
                                            size=11,
                                            color=Palette.SUBTLE,
                                        ),
                                    ],
                                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                ),
                                ft.ProgressBar(
                                    value=min(1.0, d / mx_d),
                                    color=Palette.SUBTLE,
                                    bgcolor=Palette.SURFACE_ALT,
                                    bar_height=4,
                                    border_radius=ft.BorderRadius.all(4),
                                ),
                            ],
                            spacing=8,
                        ),
                    )
                )
            out.append(ft.ResponsiveRow(cards, spacing=12, run_spacing=12))
        else:
            out.append(
                styled_card(
                    ft.Text("No benchmark yet: run `uv run python src/brieflocal/quantize.py`.", size=13, color=Palette.MUTED),
                    padding=16,
                    radius=12,
                )
            )

        return ft.Container(
            expand=True,
            alignment=ft.Alignment.TOP_CENTER,
            content=ft.Container(
                width=860,
                expand=True,
                content=ft.Column(out, spacing=12, scroll=ft.ScrollMode.AUTO, expand=True),
            ),
        )

    def _settings_view(self) -> ft.Control:
        prefs = self.store.get_model_prefs(self.engine.registry)
        active_canon = resolve_model_id(self._variant())
        self.max_tokens_label.value = f"Max output tokens: {prefs.max_tokens}"
        self.temperature_label.value = f"Temperature: {prefs.temperature:.2f}"

        hw_group = _inset_group(
            [
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=16, vertical=12),
                    content=ft.Row(
                        [
                            _icon_badge(ft.Icons.MEMORY, Palette.PRIMARY, _BLUE_TINT, 32),
                            ft.Column(
                                [
                                    ft.Text(
                                        f"{self.hw.chip} · {self.hw.ram_gb:g} GB RAM · {self.hw.cpu_cores} cores",
                                        size=13,
                                        weight=ft.FontWeight.W_600,
                                        color=Palette.TEXT,
                                    ),
                                    ft.Text(
                                        f"Plan: LLM {self.plan.llm_variant}, Whisper {self.plan.stt_model}, "
                                        f"cap {self.plan.max_input_chars} chars ({self.plan.reason})",
                                        size=11,
                                        color=Palette.MUTED,
                                    ),
                                ],
                                spacing=2,
                                expand=True,
                            ),
                            pill_badge(
                                "AC Power" if self.hw.on_ac_power else f"Battery {self.hw.battery_pct}%",
                                _GREEN_TINT if self.hw.on_ac_power else _ORANGE_TINT,
                                Palette.EMERALD if self.hw.on_ac_power else Palette.AMBER,
                            ),
                        ],
                        spacing=12,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                ),
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=16, vertical=10),
                    content=ft.Row(
                        [
                            ft.Column(
                                [
                                    ft.Text("Auto-tune models for this device", size=13, color=Palette.TEXT),
                                    ft.Text(
                                        f"Layout: {device_layout_mode(self.page.width)}",
                                        size=11,
                                        color=Palette.SUBTLE,
                                    ),
                                ],
                                spacing=1,
                                expand=True,
                            ),
                            self._flag_switch("autotune", True),
                        ],
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                ),
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=16, vertical=10),
                    content=ft.Column(
                        [
                            self.max_tokens_label,
                            ft.Slider(
                                min=256,
                                max=4096,
                                divisions=15,
                                value=max(256, min(4096, prefs.max_tokens)),
                                active_color=Palette.PRIMARY,
                                inactive_color=Palette.SURFACE_ALT,
                                on_change=self._update_max_tokens,
                            ),
                            self.temperature_label,
                            ft.Slider(
                                min=0.0,
                                max=1.0,
                                divisions=20,
                                value=prefs.temperature,
                                active_color=Palette.PRIMARY,
                                inactive_color=Palette.SURFACE_ALT,
                                on_change=self._update_temperature,
                            ),
                        ],
                        spacing=2,
                    ),
                ),
            ]
        )

        # --- Local LLM Model Hub (Inset Grouped Rows) ---
        model_rows: list[ft.Control] = []
        for spec in self.engine.registry.list_models():
            installed = self.engine.registry.is_installed(spec.id, self.engine.models_dir)
            selected = active_canon == spec.id
            fit = fits_hardware(spec, self.hw.ram_gb)
            fit_label, fit_color = {
                "optimal": (f"Optimal ({spec.min_ram_gb:g}+ GB)", Palette.EMERALD),
                "tight": (f"Tight ({spec.min_ram_gb:g} GB min)", Palette.AMBER),
                "too_large": (f"Needs {spec.min_ram_gb:g}+ GB", Palette.ROSE),
            }[fit]
            installing_this = self.installing_model_id == spec.id

            action_btns: list[ft.Control] = []
            if installed:
                action_btns.append(
                    ft.FilledButton(
                        content="Active" if selected else "Use",
                        bgcolor=Palette.PRIMARY if selected else Palette.SURFACE_ALT,
                        color="#FFFFFF" if selected else Palette.TEXT,
                        style=_btn_style(radius=8, pad_h=14, pad_v=6),
                        on_click=lambda _e, target=spec.id: self._update_variant(target),
                    )
                )
            else:
                action_btns.append(
                    ft.OutlinedButton(
                        content="Quantizing..." if installing_this else "Install",
                        icon=ft.Icons.DOWNLOAD,
                        style=_btn_style(radius=8, pad_h=12, pad_v=6, border_color=_BORDER_STRONG),
                        disabled=bool(self.installing_model_id),
                        on_click=lambda _e, sp=spec: self._install_llm_spec(sp),
                    )
                )
            if spec.custom:
                action_btns.append(
                    ft.IconButton(
                        icon=ft.Icons.DELETE_OUTLINE,
                        icon_size=18,
                        icon_color=Palette.ROSE,
                        tooltip="Remove custom model",
                        on_click=lambda _e, target=spec.id: self._remove_custom_model(target),
                    )
                )

            title_parts: list[ft.Control] = [
                ft.Text(spec.name, size=13, weight=ft.FontWeight.W_600, color=Palette.TEXT),
            ]
            if "brieflocal" in spec.id:
                title_parts.append(pill_badge("BriefLocal LoRA", _BLUE_TINT, Palette.PRIMARY))

            model_rows.append(
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=16, vertical=12),
                    bgcolor="#18202B" if selected else ft.Colors.TRANSPARENT,
                    content=ft.Row(
                        [
                            ft.Column(
                                [
                                    ft.Row(title_parts, wrap=True, spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                                    ft.Text(
                                        f"{fit_label} · ~{spec.est_disk_mb} MB · {spec.hf_repo}",
                                        size=11,
                                        color=fit_color if fit == "too_large" else Palette.MUTED,
                                    ),
                                ],
                                spacing=3,
                                expand=True,
                            ),
                            ft.Row(action_btns, spacing=6, tight=True),
                        ],
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                )
            )
        llm_group = _inset_group(model_rows)

        stt_installed = set(self.stt.available_local_models())
        stt_rows: list[ft.Control] = []
        for stt_id, meta in STT_MODELS.items():
            is_ready = stt_id in stt_installed
            is_active = self._stt_model() == stt_id
            stt_rows.append(
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=16, vertical=10),
                    bgcolor="#18202B" if is_active else ft.Colors.TRANSPARENT,
                    content=ft.Row(
                        [
                            ft.Text(meta["label"], size=13, color=Palette.TEXT, expand=True),
                            ft.FilledButton(
                                content="Active" if is_active else "Use",
                                bgcolor=Palette.PRIMARY if is_active else Palette.SURFACE_ALT,
                                color="#FFFFFF" if is_active else Palette.TEXT,
                                style=_btn_style(radius=8, pad_h=14, pad_v=6),
                                on_click=lambda _e, sid=stt_id: (
                                    self.store.set_text("stt_model", sid),
                                    self.store.set_flag("autotune", False),
                                    self._render_shell(),
                                ),
                            )
                            if is_ready
                            else ft.OutlinedButton(
                                content="Downloading..." if self.installing_model_id == f"stt:{stt_id}" else "Download",
                                icon=ft.Icons.DOWNLOAD,
                                style=_btn_style(radius=8, pad_h=12, pad_v=6, border_color=_BORDER_STRONG),
                                disabled=bool(self.installing_model_id),
                                on_click=lambda _e, sid=stt_id: self._install_stt_model(sid),
                            ),
                        ],
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                )
            )
        stt_group = _inset_group(stt_rows)

        priv_group = _inset_group(
            [
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=16, vertical=10),
                    content=ft.Row(
                        [
                            ft.Text("Auto-distill after voice transcription", size=13, color=Palette.TEXT, expand=True),
                            self._flag_switch("auto_distill", True),
                        ]
                    ),
                ),
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=16, vertical=10),
                    content=ft.Row(
                        [
                            ft.Text("Delete raw audio after transcription", size=13, color=Palette.TEXT, expand=True),
                            self._flag_switch("delete_audio", True),
                        ]
                    ),
                ),
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=16, vertical=10),
                    content=ft.Row(
                        [
                            ft.Text(
                                f"Auto-export saved meetings to {DEFAULT_VAULT}",
                                size=13,
                                color=Palette.TEXT,
                                expand=True,
                            ),
                            self._flag_switch("auto_export", False),
                        ]
                    ),
                ),
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=16, vertical=12),
                    content=ft.Row(
                        [
                            ft.OutlinedButton(
                                content="Delete Recordings",
                                style=_btn_style(radius=8, pad_h=12, pad_v=6, border_color=_CARD_BORDER),
                                on_click=self._wipe_audio,
                            ),
                            ft.OutlinedButton(
                                content="Delete All Memory",
                                style=_btn_style(radius=8, pad_h=12, pad_v=6, border_color=_RED_TINT),
                                on_click=self._wipe_memory,
                            ),
                        ],
                        wrap=True,
                        spacing=10,
                    ),
                ),
            ]
        )

        mcp_card = _inset_group(
            [
                ft.Container(
                    padding=ft.Padding.all(16),
                    content=ft.Column(
                        [
                            ft.Text(
                                "100% Free & Zero-Config Local MCP — plug meeting decisions, blockers, and actions into Claude or Cursor in one command:",
                                size=12,
                                color=Palette.MUTED,
                            ),
                            ft.Container(
                                padding=ft.Padding.all(12),
                                bgcolor=Palette.SIDEBAR,
                                border=ft.Border.all(1, _HAIRLINE),
                                border_radius=ft.BorderRadius.all(8),
                                content=ft.Text(
                                    "brieflocal mcp install --client claude\n"
                                    "brieflocal mcp install --client cursor",
                                    size=11,
                                    color=Palette.PRIMARY,
                                    selectable=True,
                                ),
                            ),
                            ft.Container(
                                padding=ft.Padding.all(12),
                                bgcolor=Palette.SIDEBAR,
                                border=ft.Border.all(1, _HAIRLINE),
                                border_radius=ft.BorderRadius.all(8),
                                content=ft.Text(
                                    '{"mcpServers": {"brieflocal": {"command": "<project>/.venv/bin/brieflocal-mcp", "args": []}}}',
                                    size=11,
                                    color=Palette.MUTED,
                                    selectable=True,
                                ),
                            ),
                        ],
                        spacing=8,
                        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                    ),
                )
            ]
        )

        lic_footer = ft.Container(
            padding=ft.Padding.only(left=4, top=4, bottom=12),
            content=ft.Text(
                "Models: Qwen2.5 (Apache-2.0, Alibaba Cloud), Whisper (MIT, OpenAI) via faster-whisper, "
                "Apple MLX (MIT). Data saved locally in ~/.brieflocal (0600 permissions). "
                "See THIRD_PARTY_NOTICES.md, PRIVACY.md, TERMS.md.",
                size=11,
                color=Palette.SUBTLE,
            ),
        )

        return ft.Container(
            expand=True,
            alignment=ft.Alignment.TOP_CENTER,
            content=ft.Container(
                width=860,
                expand=True,
                content=ft.Column(
                    [
                        _group_header("Hardware & Runtime"),
                        hw_group,
                        ft.Container(height=4),
                        _group_header(
                            "Local LLM Models",
                            trailing=ft.FilledButton(
                                content="Add Model",
                                icon=ft.Icons.ADD,
                                bgcolor=Palette.PRIMARY,
                                color="#FFFFFF",
                                style=_btn_style(radius=8, pad_h=12, pad_v=6),
                                on_click=self._open_add_model_dialog,
                            ),
                        ),
                        llm_group,
                        ft.Container(height=4),
                        _group_header("Speech-to-Text (Whisper INT8)"),
                        stt_group,
                        ft.Container(height=4),
                        _group_header("Privacy & Automation"),
                        priv_group,
                        ft.Container(height=4),
                        _group_header("Local MCP Server"),
                        mcp_card,
                        lic_footer,
                    ],
                    spacing=8,
                    scroll=ft.ScrollMode.AUTO,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                    expand=True,
                ),
            ),
        )

    def _active_view(self) -> ft.Control:
        return [
            self._studio_view,
            self._ask_view,
            self._meetings_view,
            self._quant_lab_view,
            self._settings_view,
        ][self.active_tab]()

    def _view_transition_key(self) -> str:
        if self.active_tab == 0:
            has_notes = bool((self.notes_field.value or "").strip())
            show_hero = (
                self.last_result is None
                and self.last_stt is None
                and not self.is_running
                and not self.is_transcribing
                and not has_notes
            )
            return f"tab-0-hero-{show_hero}-run-{self.is_running}-{self.is_transcribing}-res-{bool(self.last_result)}"
        return f"tab-{self.active_tab}"

    def _render_shell(self) -> None:
        layout_mode = device_layout_mode(self.page.width)
        compact = is_compact_width(self.page.width)
        self._last_layout_mode = layout_mode
        self._last_compact = compact

        self._top_bar_host.content = self._build_top_bar(layout_mode)
        self._body_host.padding = ft.Padding.symmetric(
            horizontal=14 if layout_mode == "mobile" else 32,
            vertical=14,
        )
        self._view_switcher.content = ft.Container(
            key=self._view_transition_key(),
            content=self._active_view(),
            expand=True,
        )

        if self._shell_compact != compact or not self.page.controls:
            self._shell_compact = compact
            self.page.controls.clear()
            if compact:
                self.page.navigation_bar = ft.NavigationBar(
                    selected_index=self.active_tab,
                    bgcolor=Palette.SIDEBAR,
                    indicator_color=Palette.ACTIVE_PILL,
                    on_change=lambda e: self._on_nav_change(int(e.control.selected_index)),
                    destinations=[ft.NavigationBarDestination(icon=i, label=t) for i, t in zip(TAB_ICONS, TABS)],
                )
                self.page.add(ft.Column([self._top_bar_host, self._body_host], spacing=0, expand=True))
            else:
                self.page.navigation_bar = None
                sidebar = self._build_sidebar()
                main_pane = ft.Column([self._top_bar_host, self._body_host], spacing=0, expand=True)
                self.page.add(ft.Row([sidebar, main_pane], spacing=0, expand=True))
        else:
            if compact and isinstance(self.page.navigation_bar, ft.NavigationBar):
                self.page.navigation_bar.selected_index = self.active_tab
            elif not compact:
                self._build_sidebar()
        self.page.update()


def create_app(page: ft.Page, db_path: Path | str | None = None) -> BriefLocalApp:
    store = BriefLocalStore(db_path=db_path) if db_path else BriefLocalStore()
    memory = MeetingMemory(Path(db_path).with_name("memory.db")) if db_path else MeetingMemory()
    return BriefLocalApp(page=page, store=store, memory=memory)
