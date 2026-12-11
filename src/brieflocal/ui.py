"""BriefLocal Studio — Gemini-inspired dark Material 3 interface (Flet 1.x)."""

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
    """Google Gemini Dark Material 3 color tokens."""

    BG = "#131314"
    SIDEBAR = "#1E1F20"
    CARD = "#1E1F20"
    SURFACE_ALT = "#282A2C"
    ACTIVE_PILL = "#004A77"
    ACTIVE_TEXT = "#C2E7FF"
    BORDER = "#333537"
    PRIMARY = "#A8C7FA"
    PRIMARY_DARK = "#062E6F"
    CYAN = "#7FCFFF"
    EMERALD = "#81C995"
    AMBER = "#FDD663"
    ROSE = "#F28B82"
    TEXT = "#E3E3E3"
    MUTED = "#C4C7C5"
    SUBTLE = "#8E918F"
    ACCENT_GRADIENT = ["#4285F4", "#9B72CB", "#D96570"]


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
            side=ft.BorderSide(1, Palette.BORDER), border_radius=ft.BorderRadius.all(14)),
        ft.ControlState.FOCUSED: ft.OutlineInputBorder(
            side=ft.BorderSide(1.5, Palette.PRIMARY), border_radius=ft.BorderRadius.all(14)),
    }


def styled_card(
    content: ft.Control,
    padding: int = 20,
    bgcolor: str = Palette.CARD,
    border_color: str = Palette.BORDER,
    col: Any = None,
    radius: int = 20,
    on_click: Any = None,
) -> ft.Container:
    kw: dict[str, Any] = {
        "content": content,
        "padding": ft.Padding.all(padding),
        "bgcolor": bgcolor,
        "border": ft.Border.all(1, border_color),
        "border_radius": ft.BorderRadius.all(radius),
    }
    if col is not None:
        kw["col"] = col
    if on_click is not None:
        kw["on_click"] = on_click
    return ft.Container(**kw)


def pill_badge(label: str, color: str, text_color: str = Palette.TEXT) -> ft.Container:
    return ft.Container(
        content=ft.Text(label, size=11, weight=ft.FontWeight.W_500, color=text_color),
        padding=ft.Padding.symmetric(horizontal=10, vertical=4),
        bgcolor=color,
        border_radius=ft.BorderRadius.all(20),
    )


def sparkle_avatar(size: int = 30) -> ft.Container:
    return ft.Container(
        width=size,
        height=size,
        border_radius=ft.BorderRadius.all(size // 2),
        gradient=ft.LinearGradient(
            begin=ft.Alignment.TOP_LEFT,
            end=ft.Alignment.BOTTOM_RIGHT,
            colors=Palette.ACCENT_GRADIENT,
        ),
        alignment=ft.Alignment.CENTER,
        content=ft.Icon(ft.Icons.AUTO_AWESOME, color="#FFFFFF", size=int(size * 0.56)),
    )


def section_title(text: str, sub: str = "") -> ft.Control:
    kids: list[ft.Control] = [ft.Text(text, size=16, weight=ft.FontWeight.W_600, color=Palette.TEXT)]
    if sub:
        kids.append(ft.Text(sub, size=12, color=Palette.SUBTLE))
    return ft.Column(kids, spacing=2)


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
    """Gemini-styled cross-device Flet controller for local voice-to-brief & RAG memory."""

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
        self._last_layout_mode: str | None = None
        self._last_compact: bool | None = None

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
        self.page.theme = ft.Theme(color_scheme_seed=Palette.PRIMARY, use_material3=True)
        self.page.on_resized = self._on_page_resized

    def _tf(self, **kw: Any) -> ft.TextField:
        base: dict[str, Any] = {
            "bgcolor": Palette.SURFACE_ALT,
            "color": Palette.TEXT,
            "border": field_border(),
            "text_size": 14,
        }
        base.update(kw)
        return ft.TextField(**base)

    def _init_controls(self) -> None:
        self.notes_field = ft.TextField(
            value="",
            multiline=True,
            min_lines=1,
            max_lines=6,
            bgcolor=ft.Colors.TRANSPARENT,
            color=Palette.TEXT,
            border=ft.NoInputBorder(),
            content_padding=ft.Padding.symmetric(horizontal=8, vertical=6),
            hint_text="Paste meeting notes, or tap the mic to record fully offline...",
            hint_style=ft.TextStyle(color=Palette.SUBTLE, size=15),
            text_size=15,
            on_change=self._on_notes_change,
        )
        self.counter_text = ft.Text("", size=11, color=Palette.SUBTLE)
        self._update_counter()

        self.title_field = self._tf(value=self.current_title, label="Meeting title", on_change=self._on_title_change)
        self.import_field = self._tf(hint_text="/path/to/recording.m4a or .wav", expand=True)

        self.timer_text = ft.Text("00:00", size=14, weight=ft.FontWeight.W_600, color=Palette.ROSE)
        self.level_bar = ft.ProgressBar(
            value=0.0,
            color=Palette.EMERALD,
            bgcolor=Palette.SURFACE_ALT,
            bar_height=4,
            border_radius=ft.BorderRadius.all(4),
            expand=True,
        )
        self.status_label = ft.Text(self.status_text, size=11, color=Palette.SUBTLE)

        self.question_field = ft.TextField(
            hint_text="Ask anything across your past meetings...",
            hint_style=ft.TextStyle(color=Palette.SUBTLE, size=15),
            bgcolor=ft.Colors.TRANSPARENT,
            color=Palette.TEXT,
            border=ft.NoInputBorder(),
            content_padding=ft.Padding.symmetric(horizontal=10, vertical=8),
            text_size=15,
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
            bgcolor=Palette.SIDEBAR,
            title=ft.Text("Import Local Audio File", size=16, weight=ft.FontWeight.W_600),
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
            bgcolor=Palette.SIDEBAR,
            title=ft.Text("Save to Meeting Memory", size=16, weight=ft.FontWeight.W_600),
            content=ft.Column([self.title_field], tight=True, width=380),
            actions=[
                ft.TextButton(content="Cancel", on_click=lambda _: self.page.pop_dialog()),
                ft.FilledButton(
                    content="Save",
                    bgcolor=Palette.PRIMARY,
                    color=Palette.PRIMARY_DARK,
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
            _safe_update(self.timer_text)
            _safe_update(self.level_bar)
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
            cards.append(
                styled_card(
                    ft.Column(
                        [
                            ft.Row(
                                [
                                    ft.Text(m.title, size=14, weight=ft.FontWeight.W_600, expand=True),
                                    pill_badge(f"{n_act} actions", Palette.SURFACE_ALT, Palette.CYAN),
                                ]
                            ),
                            ft.Text(
                                m.structured.get("summary")
                                or m.brief.replace("\n", " ")[:160]
                                or m.transcript[:160],
                                size=12,
                                color=Palette.MUTED,
                            ),
                            ft.Row(
                                [
                                    ft.Text(m.created_at, size=11, color=Palette.SUBTLE, expand=True),
                                    ft.TextButton(content="Open", on_click=lambda _e, mm=m: self._open_meeting(mm)),
                                    ft.TextButton(
                                        content="Export .md", on_click=lambda _e, mm=m: self._export_one(mm)
                                    ),
                                    ft.IconButton(
                                        icon=ft.Icons.DELETE_OUTLINE,
                                        icon_color=Palette.ROSE,
                                        on_click=lambda _e, mid=m.id: self._delete_meeting(mid),
                                    ),
                                ]
                            ),
                        ],
                        spacing=8,
                    ),
                    padding=16,
                    radius=16,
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
            active_color=Palette.PRIMARY,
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
            bgcolor=Palette.SIDEBAR,
            title=ft.Text("Add Custom Hugging Face Model", size=16, weight=ft.FontWeight.W_600),
            content=ft.Column([id_f, name_f, repo_f, ft.Row([bits_dd, ram_f], spacing=8)], tight=True, width=420, spacing=10),
            actions=[
                ft.TextButton(content="Cancel", on_click=lambda _: self.page.pop_dialog()),
                ft.FilledButton(content="Add Model", bgcolor=Palette.PRIMARY, color=Palette.PRIMARY_DARK, on_click=save_custom),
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

    # ---- Gemini Chrome: Top Bar & Sidebar ------------------------------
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
            bgcolor=Palette.SIDEBAR,
            content=ft.Container(
                padding=ft.Padding.symmetric(horizontal=10, vertical=6),
                border_radius=ft.BorderRadius.all(10),
                bgcolor=Palette.SURFACE_ALT,
                content=ft.Row(
                    [
                        ft.Text(model_label, size=12 if compact else 13, weight=ft.FontWeight.W_500, color=Palette.MUTED),
                        ft.Icon(ft.Icons.KEYBOARD_ARROW_DOWN, size=16, color=Palette.SUBTLE),
                    ],
                    spacing=4,
                    tight=True,
                ),
            ),
            items=menu_items,
        )

        left_items: list[ft.Control] = []
        if is_compact_width(self.page.width):
            left_items.append(
                ft.IconButton(
                    icon=ft.Icons.ADD_COMMENT_OUTLINED,
                    icon_color=Palette.MUTED,
                    tooltip="New brief",
                    on_click=self._new_brief,
                )
            )
        left_items.extend(
            [
                ft.Text("BriefLocal", size=17 if compact else 19, weight=ft.FontWeight.W_500, color=Palette.TEXT),
                model_menu,
            ]
        )

        has_llm = bool(installed_ids)
        pill_list: list[ft.Control] = [
            pill_badge(
                "On-Device" if has_llm else "Fallback",
                Palette.SURFACE_ALT,
                Palette.EMERALD if has_llm else Palette.AMBER,
            )
        ]
        if not compact:
            pill_list.append(
                pill_badge(
                    f"{self.hw.ram_gb:g} GB {self.hw.chip.replace('Apple ', '')}",
                    Palette.SURFACE_ALT,
                    Palette.SUBTLE,
                )
            )

        return ft.Container(
            height=56,
            padding=ft.Padding.symmetric(horizontal=12 if compact else 18),
            bgcolor=Palette.BG,
            content=ft.Row(
                [
                    ft.Row(left_items, spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER, tight=True),
                    ft.Row(pill_list, spacing=6, tight=True),
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        )

    def _build_sidebar(self) -> ft.Container:
        expanded = self.sidebar_expanded
        width = 252 if expanded else 70

        nav_items: list[ft.Control] = []
        for idx, (label, icon) in enumerate(zip(TABS, TAB_ICONS)):
            active = idx == self.active_tab
            row_controls: list[ft.Control] = [
                ft.Icon(icon, size=20, color=Palette.ACTIVE_TEXT if active else Palette.MUTED)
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
            nav_items.append(
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=14 if expanded else 12, vertical=10),
                    border_radius=ft.BorderRadius.all(24),
                    bgcolor=Palette.ACTIVE_PILL if active else ft.Colors.TRANSPARENT,
                    tooltip=None if expanded else label,
                    on_click=lambda _e, target=idx: self._on_nav_change(target),
                    content=ft.Row(
                        row_controls,
                        spacing=12,
                        alignment=ft.MainAxisAlignment.START if expanded else ft.MainAxisAlignment.CENTER,
                    ),
                )
            )

        recent_section: list[ft.Control] = []
        if expanded:
            meetings = self.memory.list_meetings()[:5]
            recent_section.append(
                ft.Container(
                    padding=ft.Padding.only(left=14, top=14, bottom=6),
                    content=ft.Text("Recent", size=12, weight=ft.FontWeight.W_600, color=Palette.SUBTLE),
                )
            )
            if not meetings:
                recent_section.append(
                    ft.Container(
                        padding=ft.Padding.symmetric(horizontal=14, vertical=6),
                        content=ft.Text("No saved meetings yet", size=12, color=Palette.SUBTLE),
                    )
                )
            else:
                for m in meetings:
                    recent_section.append(
                        ft.Container(
                            padding=ft.Padding.symmetric(horizontal=14, vertical=8),
                            border_radius=ft.BorderRadius.all(18),
                            on_click=lambda _e, mm=m: self._open_meeting(mm),
                            content=ft.Row(
                                [
                                    ft.Icon(ft.Icons.CHAT_BUBBLE_OUTLINE, size=15, color=Palette.SUBTLE),
                                    ft.Text(
                                        m.title,
                                        size=13,
                                        color=Palette.MUTED,
                                        max_lines=1,
                                        overflow=ft.TextOverflow.ELLIPSIS,
                                        expand=True,
                                    ),
                                ],
                                spacing=10,
                            ),
                        )
                    )

        new_btn = (
            ft.Container(
                padding=ft.Padding.symmetric(horizontal=16, vertical=11),
                border_radius=ft.BorderRadius.all(24),
                bgcolor=Palette.SURFACE_ALT,
                on_click=self._new_brief,
                content=ft.Row(
                    [
                        ft.Icon(ft.Icons.ADD, size=18, color=Palette.TEXT),
                        ft.Text("New brief", size=13, weight=ft.FontWeight.W_500, color=Palette.TEXT),
                    ],
                    spacing=10,
                    tight=True,
                ),
            )
            if expanded
            else ft.IconButton(
                icon=ft.Icons.ADD,
                icon_color=Palette.TEXT,
                bgcolor=Palette.SURFACE_ALT,
                tooltip="New brief",
                on_click=self._new_brief,
            )
        )

        footer = (
            ft.Container(
                padding=ft.Padding.symmetric(horizontal=14, vertical=8),
                content=ft.Row(
                    [
                        ft.Container(width=8, height=8, border_radius=ft.BorderRadius.all(4), bgcolor=Palette.EMERALD),
                        ft.Text(f"Air-gapped · {len(self.memory.list_meetings())} saved", size=11, color=Palette.SUBTLE),
                    ],
                    spacing=8,
                ),
            )
            if expanded
            else ft.Container(height=0)
        )

        return ft.Container(
            width=width,
            bgcolor=Palette.SIDEBAR,
            padding=ft.Padding.symmetric(horizontal=10, vertical=12),
            content=ft.Column(
                [
                    ft.Row(
                        [
                            ft.IconButton(
                                icon=ft.Icons.MENU,
                                icon_color=Palette.MUTED,
                                tooltip="Toggle sidebar",
                                on_click=self._toggle_sidebar,
                            ),
                        ]
                    ),
                    ft.Container(padding=ft.Padding.symmetric(vertical=6), content=new_btn),
                    ft.Column(nav_items, spacing=4),
                    ft.Column(recent_section, spacing=2, scroll=ft.ScrollMode.AUTO, expand=True),
                    footer,
                ],
                spacing=6,
                expand=True,
            ),
        )

    # ---- Studio View (Gemini Conversational Canvas + Floating Pill) ----
    def _build_hero_state(self) -> ft.Control:
        is_mobile = device_layout_mode(self.page.width) == "mobile"

        def starter_card(title: str, sub: str, icon: Any, tone: str, handler: Any) -> ft.Container:
            return styled_card(
                col={"xs": 12, "sm": 6, "md": 6, "lg": 3},
                padding=16,
                bgcolor=Palette.CARD,
                border_color=Palette.BORDER,
                radius=18,
                on_click=handler,
                content=ft.Column(
                    [
                        ft.Text(title, size=14, weight=ft.FontWeight.W_600, color=Palette.TEXT),
                        ft.Text(sub, size=12, color=Palette.SUBTLE, max_lines=2),
                        ft.Container(expand=True),
                        ft.Row(
                            [
                                ft.Container(
                                    width=32,
                                    height=32,
                                    border_radius=ft.BorderRadius.all(16),
                                    bgcolor=Palette.BG,
                                    alignment=ft.Alignment.CENTER,
                                    content=ft.Icon(icon, size=16, color=tone),
                                )
                            ],
                            alignment=ft.MainAxisAlignment.END,
                        ),
                    ],
                    spacing=6,
                    height=104 if is_mobile else 112,
                ),
            )

        cards = ft.ResponsiveRow(
            [
                starter_card(
                    "Spoken voice demo",
                    "Synthesize speech -> INT8 Whisper -> 4-bit MLX",
                    ft.Icons.RECORD_VOICE_OVER_OUTLINED,
                    Palette.EMERALD,
                    self._sample_click,
                ),
                starter_card(
                    "Q3 launch sync",
                    "Distill a confidential engineering & legal recap",
                    ft.Icons.SUMMARIZE_OUTLINED,
                    Palette.PRIMARY,
                    lambda _: self._load_sample("product_sync"),
                ),
                starter_card(
                    "Risk & blocker radar",
                    "Extract schedule risks and unresolved questions",
                    ft.Icons.WARNING_AMBER_OUTLINED,
                    Palette.AMBER,
                    lambda _: self._pick_sample_and_distill("product_sync", "risk_radar"),
                ),
                starter_card(
                    "Ask past meetings",
                    "Search across saved transcripts offline",
                    ft.Icons.FORUM_OUTLINED,
                    Palette.CYAN,
                    lambda _: self._on_nav_change(1),
                ),
            ],
            spacing=12,
            run_spacing=12,
        )

        return ft.Container(
            padding=ft.Padding.only(top=16 if is_mobile else 36, bottom=20),
            content=ft.Column(
                [
                    ft.Row(
                        [
                            sparkle_avatar(32 if is_mobile else 38),
                            ft.Text(
                                "Hello, Kartik",
                                size=24 if is_mobile else 34,
                                weight=ft.FontWeight.W_600,
                                color=Palette.TEXT,
                            ),
                        ],
                        spacing=12,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    ft.Text(
                        "Record a meeting or drop notes — transcribed & distilled 100% on-device.",
                        size=14 if is_mobile else 18,
                        color=Palette.SUBTLE,
                    ),
                    ft.Container(height=12),
                    cards,
                ],
                spacing=10,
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
                    pill_badge(f"Audio {r.audio_duration_sec:.0f}s", Palette.CARD, Palette.TEXT),
                    pill_badge(f"{r.rtfx:.0f}x RT · INT8 Whisper", Palette.CARD, Palette.EMERALD),
                ]
            items.append(
                ft.Row(
                    [
                        ft.Container(
                            width=340 if device_layout_mode(self.page.width) == "mobile" else 640,
                            padding=ft.Padding.all(14),
                            bgcolor=Palette.SURFACE_ALT,
                            border_radius=ft.BorderRadius.all(20),
                            content=ft.Column(
                                [
                                    ft.Row(
                                        [
                                            ft.Text(self.current_title, size=12, weight=ft.FontWeight.W_600, color=Palette.PRIMARY),
                                            ft.Row(stt_pills, spacing=6, tight=True) if stt_pills else ft.Container(height=0),
                                        ],
                                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                        wrap=True,
                                    ),
                                    ft.Text(
                                        notes_preview[:900] + ("..." if len(notes_preview) > 900 else ""),
                                        size=13,
                                        color=Palette.TEXT,
                                    ),
                                ],
                                spacing=6,
                            ),
                        )
                    ],
                    alignment=ft.MainAxisAlignment.END,
                )
            )

        if self.is_running or self.is_transcribing:
            items.append(
                ft.Row(
                    [
                        sparkle_avatar(30),
                        ft.Column(
                            [
                                ft.Text(
                                    "Transcribing audio with INT8 Whisper..."
                                    if self.is_transcribing
                                    else f"Distilling with {(self.engine.registry.get(self._variant()).name if self.engine.registry.get(self._variant()) else self._variant())}...",
                                    size=14,
                                    color=Palette.MUTED,
                                ),
                                ft.ProgressBar(color=Palette.PRIMARY, bgcolor=Palette.SURFACE_ALT, bar_height=3, width=260),
                            ],
                            spacing=8,
                        ),
                    ],
                    spacing=14,
                    vertical_alignment=ft.CrossAxisAlignment.START,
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
                telemetry_text += f" · {r.peak_memory_mb:.0f} MB RAM"

            extra_notes: list[ft.Control] = []
            if r.grounding_summary:
                extra_notes.append(pill_badge(r.grounding_summary, Palette.SURFACE_ALT, Palette.EMERALD))
            if r.backend == "fallback":
                extra_notes.append(
                    pill_badge("Rule-based preview (MLX weights unavailable)", Palette.SURFACE_ALT, Palette.AMBER)
                )
            if r.truncated_input:
                extra_notes.append(pill_badge("Long input truncated to fit local context cap", Palette.SURFACE_ALT, Palette.AMBER))

            items.append(
                ft.Row(
                    [
                        sparkle_avatar(30),
                        ft.Column(
                            [
                                ft.Row(
                                    [
                                        ft.Text(
                                            WORKFLOW_MODES[self.selected_mode].name,
                                            size=12,
                                            weight=ft.FontWeight.W_600,
                                            color=Palette.CYAN,
                                        ),
                                        *extra_notes,
                                    ],
                                    spacing=8,
                                    wrap=True,
                                ),
                                body,
                                ft.Text(telemetry_text, size=11, color=Palette.SUBTLE),
                                ft.Row(
                                    [
                                        ft.IconButton(
                                            icon=ft.Icons.CONTENT_COPY,
                                            icon_size=17,
                                            icon_color=Palette.MUTED,
                                            tooltip="Copy brief",
                                            on_click=self._copy_output_click,
                                        ),
                                        ft.IconButton(
                                            icon=ft.Icons.DESCRIPTION_OUTLINED,
                                            icon_size=17,
                                            icon_color=Palette.MUTED,
                                            tooltip="Copy Markdown report",
                                            on_click=self._copy_md_click,
                                        ),
                                        ft.TextButton(
                                            content="Save to memory",
                                            icon=ft.Icons.BOOKMARK_ADD_OUTLINED,
                                            on_click=self._open_title_dialog,
                                        ),
                                        ft.TextButton(
                                            content="Raw" if not self.show_raw else "Preview",
                                            on_click=self._toggle_raw,
                                        ),
                                    ],
                                    spacing=2,
                                    wrap=True,
                                ),
                                ft.Text(AI_VERIFICATION_DISCLAIMER, size=10, color=Palette.SUBTLE),
                            ],
                            spacing=8,
                            expand=True,
                        ),
                    ],
                    spacing=14,
                    vertical_alignment=ft.CrossAxisAlignment.START,
                )
            )

        if self.last_structured:
            st = self.last_structured
            st_rows: list[ft.Control] = [
                ft.Text("Extracted Structure (Saved to Memory)", size=13, weight=ft.FontWeight.W_600, color=Palette.CYAN)
            ]
            if st.get("summary"):
                st_rows.append(ft.Text(st["summary"], size=12, color=Palette.MUTED))
            for a in st.get("action_items", []):
                who = f"{a['owner']}: " if a.get("owner") else ""
                due = f" · due {a['due']}" if a.get("due") else ""
                st_rows.append(ft.Text(f"☐ {who}{a['task']}{due}", size=12, color=Palette.TEXT))
            for rk in st.get("risks", []):
                st_rows.append(ft.Text(f"⚠ {rk}", size=12, color=Palette.AMBER))
            items.append(styled_card(ft.Column(st_rows, spacing=6), padding=16, radius=18))

        return ft.Column(items, spacing=20)

    def _build_floating_composer(self) -> ft.Container:
        rec = self.recorder.is_recording
        busy = self.is_running or self.is_transcribing
        mode_label = WORKFLOW_MODES[self.selected_mode].short_label

        plus_menu = ft.PopupMenuButton(
            bgcolor=Palette.SIDEBAR,
            tooltip="Add audio or sample",
            content=ft.Container(
                width=36,
                height=36,
                border_radius=ft.BorderRadius.all(18),
                bgcolor=Palette.SURFACE_ALT,
                alignment=ft.Alignment.CENTER,
                content=ft.Icon(ft.Icons.ADD, size=19, color=Palette.TEXT),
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
            bgcolor=Palette.SIDEBAR,
            tooltip="Switch workflow mode",
            content=ft.Container(
                padding=ft.Padding.symmetric(horizontal=12, vertical=7),
                border_radius=ft.BorderRadius.all(18),
                bgcolor=Palette.SURFACE_ALT,
                content=ft.Row(
                    [
                        ft.Icon(ft.Icons.TUNE, size=15, color=Palette.PRIMARY),
                        ft.Text(mode_label, size=12, weight=ft.FontWeight.W_500, color=Palette.TEXT),
                        ft.Icon(ft.Icons.KEYBOARD_ARROW_DOWN, size=15, color=Palette.SUBTLE),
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

        mic_btn = ft.IconButton(
            icon=ft.Icons.STOP_CIRCLE if rec else ft.Icons.MIC_NONE,
            icon_color=Palette.ROSE if rec else Palette.TEXT,
            bgcolor=Palette.SURFACE_ALT,
            tooltip="Stop & transcribe" if rec else "Record meeting offline",
            disabled=busy and not rec,
            on_click=self._toggle_record,
        )

        send_btn = ft.Container(
            width=38,
            height=38,
            border_radius=ft.BorderRadius.all(19),
            bgcolor=Palette.SURFACE_ALT if busy else Palette.PRIMARY,
            alignment=ft.Alignment.CENTER,
            tooltip="Distill on-device",
            on_click=None if busy else self._distill_click,
            content=ft.Icon(
                ft.Icons.HOURGLASS_TOP if busy else ft.Icons.ARROW_UPWARD,
                size=19,
                color=Palette.SUBTLE if busy else Palette.PRIMARY_DARK,
            ),
        )

        composer_children: list[ft.Control] = []
        if rec:
            composer_children.append(
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=12, vertical=8),
                    bgcolor=Palette.SURFACE_ALT,
                    border_radius=ft.BorderRadius.all(14),
                    content=ft.Row(
                        [
                            ft.Container(width=10, height=10, border_radius=ft.BorderRadius.all(5), bgcolor=Palette.ROSE),
                            self.timer_text,
                            self.level_bar,
                            ft.TextButton(content="Stop & transcribe", on_click=self._toggle_record),
                        ],
                        spacing=10,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                )
            )

        composer_children.extend(
            [
                self.notes_field,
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
                    padding=ft.Padding.symmetric(horizontal=14, vertical=10),
                    bgcolor=Palette.SIDEBAR,
                    border=ft.Border.all(1, Palette.ROSE if rec else Palette.BORDER),
                    border_radius=ft.BorderRadius.all(26),
                    shadow=ft.BoxShadow(blur_radius=18, color="#40000000", offset=ft.Offset(0, 6)),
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
                width=840,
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

    # ---- Ask Memory View (Gemini Q&A Canvas) ---------------------------
    def _ask_view(self) -> ft.Control:
        n = len(self.memory.list_meetings())
        thread: list[ft.Control] = []

        if self.last_answer is None and not self.is_asking:
            thread.append(
                ft.Container(
                    padding=ft.Padding.only(top=48, bottom=20),
                    content=ft.Column(
                        [
                            ft.Row([sparkle_avatar(34), ft.Text("Ask your past meetings", size=28, weight=ft.FontWeight.W_600)]),
                            ft.Text(
                                f"Offline SQLite FTS5 + local Qwen2.5 RAG across {n} saved meeting(s).",
                                size=15,
                                color=Palette.SUBTLE,
                            ),
                        ],
                        spacing=8,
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
                                padding=ft.Padding.symmetric(horizontal=18, vertical=12),
                                bgcolor=Palette.SURFACE_ALT,
                                border_radius=ft.BorderRadius.all(20),
                                content=ft.Text(a.question, size=14, color=Palette.TEXT),
                            )
                        ],
                        alignment=ft.MainAxisAlignment.END,
                    )
                )
                src_pills = [
                    pill_badge(f"[{i}] {h.title} · {h.created_at}", Palette.SURFACE_ALT, Palette.CYAN)
                    for i, h in enumerate(a.sources, 1)
                ]
                thread.append(
                    ft.Row(
                        [
                            sparkle_avatar(30),
                            ft.Column(
                                [
                                    pill_badge(f"Source: {a.backend}", Palette.SURFACE_ALT, Palette.MUTED),
                                    ft.Markdown(
                                        a.text,
                                        selectable=True,
                                        extension_set=ft.MarkdownExtensionSet.GITHUB_FLAVORED,
                                    ),
                                    ft.Row(src_pills, wrap=True, spacing=6),
                                ],
                                spacing=10,
                                expand=True,
                            ),
                        ],
                        spacing=14,
                        vertical_alignment=ft.CrossAxisAlignment.START,
                    )
                )

        ask_pill = ft.Container(
            padding=ft.Padding.symmetric(horizontal=14, vertical=8),
            bgcolor=Palette.SIDEBAR,
            border=ft.Border.all(1, Palette.BORDER),
            border_radius=ft.BorderRadius.all(26),
            content=ft.Row(
                [
                    self.question_field,
                    ft.Container(
                        width=38,
                        height=38,
                        border_radius=ft.BorderRadius.all(19),
                        bgcolor=Palette.SURFACE_ALT if self.is_asking else Palette.PRIMARY,
                        alignment=ft.Alignment.CENTER,
                        on_click=None if self.is_asking else self._ask_click,
                        content=ft.Icon(
                            ft.Icons.HOURGLASS_TOP if self.is_asking else ft.Icons.ARROW_UPWARD,
                            size=19,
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
                width=840,
                expand=True,
                content=ft.Column(
                    [
                        ft.Column(thread, spacing=18, scroll=ft.ScrollMode.AUTO, expand=True),
                        ask_pill,
                    ],
                    spacing=12,
                    expand=True,
                ),
            ),
        )

    # ---- Meetings / Quant Lab / Settings (Clean Centered Cards) --------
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
                    on_change=lambda e, i=it["id"]: self._toggle_action(i, bool(e.control.value)),
                )
            )
        if not act_rows:
            act_rows.append(ft.Text("No open action items.", size=13, color=Palette.SUBTLE))

        return ft.Container(
            expand=True,
            alignment=ft.Alignment.TOP_CENTER,
            content=ft.Container(
                width=880,
                expand=True,
                content=ft.Column(
                    [
                        styled_card(ft.Column([section_title("Open action items"), *act_rows], spacing=6)),
                        styled_card(
                            ft.Column(
                                [
                                    ft.Row(
                                        [
                                            section_title("Saved Meetings", "Local SQLite FTS5 memory (~/.brieflocal)"),
                                            ft.OutlinedButton(
                                                content="Export all to Obsidian (.md)",
                                                icon=ft.Icons.DOWNLOAD,
                                                on_click=self._export_all,
                                            ),
                                        ],
                                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                        wrap=True,
                                    ),
                                    self.vault_search_field,
                                ],
                                spacing=12,
                            )
                        ),
                        self.meetings_column,
                    ],
                    spacing=14,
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
                                ft.Text("Quantization Lab — BF16 vs. 8-bit vs. 4-bit", size=17, weight=ft.FontWeight.W_600),
                                ft.Text(
                                    "Apple Silicon Metal benchmarks (`Qwen2.5-0.5B-Instruct`, MLX group-64).",
                                    size=12,
                                    color=Palette.SUBTLE,
                                ),
                            ],
                        ),
                        ft.Container(
                            col={"xs": 12, "md": 4},
                            alignment=ft.Alignment.CENTER_RIGHT,
                            content=ft.FilledButton(
                                content="Benchmarking..." if self.is_benchmarking else "Run live speed test",
                                icon=ft.Icons.SPEED,
                                bgcolor=Palette.PRIMARY,
                                color=Palette.PRIMARY_DARK,
                                disabled=busy,
                                on_click=self._speed_test,
                            ),
                        ),
                    ],
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                )
            )
        ]

        if self.live_speed_result:
            r = self.live_speed_result
            out.append(
                styled_card(
                    ft.Row(
                        [
                            pill_badge(r.model_label, Palette.SURFACE_ALT, Palette.CYAN),
                            pill_badge(f"{r.tokens_per_sec:.1f} tok/s", Palette.SURFACE_ALT, Palette.EMERALD),
                            pill_badge(f"{r.latency_sec:.2f}s", Palette.SURFACE_ALT, Palette.TEXT),
                            pill_badge(f"Peak {r.peak_memory_mb:.0f} MB", Palette.SURFACE_ALT, Palette.AMBER),
                        ],
                        wrap=True,
                        spacing=6,
                    ),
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
                tone = Palette.EMERALD if bits == 4 else Palette.CYAN if bits == 8 else Palette.MUTED
                d, t = float(r.get("disk_size_mb", 0)), float(r.get("tokens_per_sec", 0))
                cards.append(
                    styled_card(
                        col={"xs": 12, "md": 4},
                        border_color=tone if bits == 4 else Palette.BORDER,
                        content=ft.Column(
                            [
                                ft.Row(
                                    [
                                        ft.Text(str(r.get("label", f"{bits}-bit")), size=14, weight=ft.FontWeight.W_600, expand=True),
                                        pill_badge(f"{bits}-bit", Palette.SURFACE_ALT, tone),
                                    ]
                                ),
                                ft.Text(f"Disk {d:.0f} MB ({float(r.get('compression_ratio', 1)):.2f}x smaller)", size=12),
                                ft.ProgressBar(value=min(1.0, d / mx_d), color=tone, bgcolor=Palette.SURFACE_ALT, bar_height=6),
                                ft.Text(f"{t:.0f} tok/s ({float(r.get('speedup_vs_fp16', 1)):.2f}x)", size=12, color=Palette.CYAN),
                                ft.ProgressBar(value=min(1.0, t / mx_t), color=Palette.CYAN, bgcolor=Palette.SURFACE_ALT, bar_height=6),
                                ft.Text(f"Peak RAM {float(r.get('peak_memory_mb', 0)):.0f} MB", size=12, color=Palette.AMBER),
                            ],
                            spacing=6,
                        ),
                    )
                )
            out.append(ft.ResponsiveRow(cards, spacing=12, run_spacing=12))
        else:
            out.append(
                styled_card(
                    ft.Text("No benchmark yet: run `uv run python src/brieflocal/quantize.py`.", size=13, color=Palette.MUTED)
                )
            )

        return ft.Container(
            expand=True,
            alignment=ft.Alignment.TOP_CENTER,
            content=ft.Container(
                width=880,
                expand=True,
                content=ft.Column(out, spacing=14, scroll=ft.ScrollMode.AUTO, expand=True),
            ),
        )

    def _settings_view(self) -> ft.Control:
        prefs = self.store.get_model_prefs(self.engine.registry)
        auto = self.store.get_flag("autotune", True)
        active_canon = resolve_model_id(self._variant())
        self.max_tokens_label.value = f"Max output tokens: {prefs.max_tokens}"
        self.temperature_label.value = f"Temperature: {prefs.temperature:.2f}"

        hw_card = styled_card(
            ft.Column(
                [
                    section_title("Per-Device Hardware Auto-Tuner", "Balances RAM, CPU cores, and battery life"),
                    ft.Row(
                        [
                            pill_badge(self.hw.chip, Palette.SURFACE_ALT, Palette.TEXT),
                            pill_badge(f"{self.hw.ram_gb:g} GB RAM · {self.hw.cpu_cores} cores", Palette.SURFACE_ALT, Palette.CYAN),
                            pill_badge(
                                "AC power" if self.hw.on_ac_power else f"Battery {self.hw.battery_pct}%",
                                Palette.SURFACE_ALT,
                                Palette.EMERALD if self.hw.on_ac_power else Palette.AMBER,
                            ),
                            pill_badge(f"Layout: {device_layout_mode(self.page.width)}", Palette.SURFACE_ALT, Palette.MUTED),
                        ],
                        wrap=True,
                        spacing=6,
                    ),
                    ft.Text(
                        f"Active Plan: LLM {self.plan.llm_variant}, Whisper {self.plan.stt_model}, "
                        f"Context Cap {self.plan.max_input_chars} chars ({self.plan.reason}).",
                        size=12,
                        color=Palette.MUTED,
                    ),
                    ft.Row([ft.Text("Auto-tune models for this device", expand=True), self._flag_switch("autotune", True)]),
                    self.max_tokens_label,
                    ft.Slider(min=256, max=4096, divisions=15, value=max(256, min(4096, prefs.max_tokens)), on_change=self._update_max_tokens),
                    self.temperature_label,
                    ft.Slider(min=0.0, max=1.0, divisions=20, value=prefs.temperature, on_change=self._update_temperature),
                ],
                spacing=10,
            )
        )

        # --- Extensible Multi-Model Hub ---
        model_rows: list[ft.Control] = [
            ft.Row(
                [
                    section_title("Local LLM Model Hub", "Run built-in models or quantize any Hugging Face repo"),
                    ft.FilledButton(
                        content="Add Custom Model",
                        icon=ft.Icons.ADD,
                        bgcolor=Palette.PRIMARY,
                        color=Palette.PRIMARY_DARK,
                        on_click=self._open_add_model_dialog,
                    ),
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                wrap=True,
            )
        ]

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
                        bgcolor=Palette.ACTIVE_PILL if selected else Palette.SURFACE_ALT,
                        color=Palette.ACTIVE_TEXT if selected else Palette.TEXT,
                        on_click=lambda _e, target=spec.id: self._update_variant(target),
                    )
                )
            else:
                action_btns.append(
                    ft.OutlinedButton(
                        content="Quantizing..." if installing_this else "Download & Quantize",
                        icon=ft.Icons.DOWNLOAD,
                        disabled=bool(self.installing_model_id),
                        on_click=lambda _e, sp=spec: self._install_llm_spec(sp),
                    )
                )
            if spec.custom:
                action_btns.append(
                    ft.IconButton(
                        icon=ft.Icons.DELETE_OUTLINE,
                        icon_color=Palette.ROSE,
                        tooltip="Remove custom model",
                        on_click=lambda _e, target=spec.id: self._remove_custom_model(target),
                    )
                )

            model_rows.append(
                ft.Container(
                    padding=ft.Padding.all(12),
                    bgcolor=Palette.SURFACE_ALT,
                    border_radius=ft.BorderRadius.all(14),
                    border=ft.Border.all(1, Palette.PRIMARY if selected else Palette.BORDER),
                    content=ft.Row(
                        [
                            ft.Column(
                                [
                                    ft.Row(
                                        [
                                            ft.Text(spec.name, size=13, weight=ft.FontWeight.W_600, color=Palette.TEXT),
                                            pill_badge("BriefLocal LoRA", Palette.CARD, Palette.CYAN)
                                            if "brieflocal" in spec.id
                                            else ft.Container(width=0, height=0),
                                            pill_badge(fit_label, Palette.CARD, fit_color),
                                            pill_badge(f"~{spec.est_disk_mb} MB", Palette.CARD, Palette.SUBTLE),
                                        ],
                                        wrap=True,
                                        spacing=6,
                                    ),
                                    ft.Text(f"{spec.hf_repo} · {spec.description}", size=11, color=Palette.MUTED),
                                ],
                                spacing=4,
                                expand=True,
                            ),
                            ft.Row(action_btns, spacing=4, tight=True),
                        ],
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                )
            )

        stt_installed = set(self.stt.available_local_models())
        stt_rows: list[ft.Control] = [
            section_title("Local Whisper STT Models (INT8)", "Offline speech-to-text models")
        ]
        for stt_id, meta in STT_MODELS.items():
            is_ready = stt_id in stt_installed
            is_active = self._stt_model() == stt_id
            stt_rows.append(
                ft.Row(
                    [
                        ft.Text(meta["label"], size=12, color=Palette.TEXT, expand=True),
                        ft.FilledButton(
                            content="Active" if is_active else "Use",
                            bgcolor=Palette.ACTIVE_PILL if is_active else Palette.SURFACE_ALT,
                            color=Palette.ACTIVE_TEXT if is_active else Palette.TEXT,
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
                            disabled=bool(self.installing_model_id),
                            on_click=lambda _e, sid=stt_id: self._install_stt_model(sid),
                        ),
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                )
            )

        hub_card = styled_card(ft.Column(model_rows + [ft.Divider(color=Palette.BORDER)] + stt_rows, spacing=10))

        priv = styled_card(
            ft.Column(
                [
                    section_title("Privacy & Automation"),
                    ft.Row([ft.Text("Auto-distill after voice transcription", expand=True), self._flag_switch("auto_distill", True)]),
                    ft.Row([ft.Text("Delete raw audio after transcription", expand=True), self._flag_switch("delete_audio", True)]),
                    ft.Row(
                        [
                            ft.Text(f"Auto-export saved meetings to {DEFAULT_VAULT}", expand=True),
                            self._flag_switch("auto_export", False),
                        ]
                    ),
                    ft.Row(
                        [
                            ft.OutlinedButton(content="Delete all recordings", on_click=self._wipe_audio),
                            ft.OutlinedButton(content="Delete all meeting memory", on_click=self._wipe_memory),
                        ],
                        wrap=True,
                        spacing=10,
                    ),
                ],
                spacing=10,
            )
        )

        mcp = styled_card(
            ft.Column(
                [
                    section_title("Local MCP Server (Claude Desktop / Cursor)", "Read-only access to your meeting memory"),
                    ft.Text(
                        '{"mcpServers": {"brieflocal": {"command": "<project>/.venv/bin/python", '
                        '"args": ["<project>/src/brieflocal/mcp_server.py"]}}}',
                        size=11,
                        color=Palette.MUTED,
                        selectable=True,
                    ),
                ],
                spacing=6,
            )
        )

        lic = styled_card(
            ft.Text(
                "Models: Qwen2.5-0.5B-Instruct (Apache-2.0, Alibaba Cloud), Whisper (MIT, OpenAI) via faster-whisper, "
                "Apple MLX (MIT). Data saved locally in ~/.brieflocal (0600 permissions). "
                "See THIRD_PARTY_NOTICES.md, PRIVACY.md, TERMS.md.",
                size=11,
                color=Palette.SUBTLE,
            )
        )

        return ft.Container(
            expand=True,
            alignment=ft.Alignment.TOP_CENTER,
            content=ft.Container(
                width=880,
                expand=True,
                content=ft.Column([hw_card, hub_card, priv, mcp, lic], spacing=14, scroll=ft.ScrollMode.AUTO, expand=True),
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

    def _render_shell(self) -> None:
        layout_mode = device_layout_mode(self.page.width)
        compact = is_compact_width(self.page.width)
        self._last_layout_mode = layout_mode
        self._last_compact = compact
        top_bar = self._build_top_bar(layout_mode)
        body = ft.Container(
            content=self._active_view(),
            padding=ft.Padding.symmetric(horizontal=12 if layout_mode == "mobile" else 28, vertical=10),
            expand=True,
        )

        self.page.controls.clear()
        if compact:
            self.page.navigation_bar = ft.NavigationBar(
                selected_index=self.active_tab,
                bgcolor=Palette.SIDEBAR,
                indicator_color=Palette.ACTIVE_PILL,
                on_change=lambda e: self._on_nav_change(int(e.control.selected_index)),
                destinations=[ft.NavigationBarDestination(icon=i, label=t) for i, t in zip(TAB_ICONS, TABS)],
            )
            self.page.add(ft.Column([top_bar, body], spacing=0, expand=True))
        else:
            self.page.navigation_bar = None
            sidebar = self._build_sidebar()
            main_pane = ft.Column([top_bar, body], spacing=0, expand=True)
            self.page.add(ft.Row([sidebar, main_pane], spacing=0, expand=True))
        self.page.update()


def create_app(page: ft.Page, db_path: Path | str | None = None) -> BriefLocalApp:
    store = BriefLocalStore(db_path=db_path) if db_path else BriefLocalStore()
    memory = MeetingMemory(Path(db_path).with_name("memory.db")) if db_path else MeetingMemory()
    return BriefLocalApp(page=page, store=store, memory=memory)
