"""BriefLocal Studio v2: voice -> local Whisper -> local Qwen -> searchable meeting memory (Flet 1.x)."""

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
from brieflocal.quantize import BENCHMARK_PROMPT_TEXT
from brieflocal.stt_engine import STT_MODELS, LocalSTTEngine, TranscriptionResult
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
    "Recording laws vary: in many US states (e.g. CA, FL, PA, WA) all participants must consent. "
    "Audio never leaves this Mac."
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
    BG = "#07090E"
    CARD = "#0F131C"
    SURFACE_ALT = "#171D2B"
    BORDER = "#252D42"
    PRIMARY = "#7C83FF"
    CYAN = "#38D5F2"
    EMERALD = "#34D399"
    AMBER = "#FBBF24"
    ROSE = "#FB7185"
    TEXT = "#F1F5F9"
    MUTED = "#94A3B8"
    SUBTLE = "#64748B"


def is_compact_width(width: float | int | None) -> bool:
    return width is not None and float(width) < 720.0


def field_border() -> dict[Any, Any]:
    return {
        ft.ControlState.DEFAULT: ft.OutlineInputBorder(
            side=ft.BorderSide(1, Palette.BORDER), border_radius=ft.BorderRadius.all(10)),
        ft.ControlState.FOCUSED: ft.OutlineInputBorder(
            side=ft.BorderSide(2, Palette.PRIMARY), border_radius=ft.BorderRadius.all(10)),
    }


def styled_card(content: ft.Control, padding: int = 16, bgcolor: str = Palette.CARD,
                border_color: str = Palette.BORDER, col: Any = None) -> ft.Container:
    kw: dict[str, Any] = {
        "content": content, "padding": ft.Padding.all(padding), "bgcolor": bgcolor,
        "border": ft.Border.all(1, border_color), "border_radius": ft.BorderRadius.all(16),
    }
    if col is not None:
        kw["col"] = col
    return ft.Container(**kw)


def pill_badge(label: str, color: str, text_color: str = Palette.TEXT) -> ft.Container:
    return ft.Container(
        content=ft.Text(label, size=11, weight=ft.FontWeight.W_600, color=text_color),
        padding=ft.Padding.symmetric(horizontal=10, vertical=4), bgcolor=color,
        border_radius=ft.BorderRadius.all(20))


def section_title(text: str, sub: str = "") -> ft.Control:
    kids: list[ft.Control] = [ft.Text(text, size=15, weight=ft.FontWeight.BOLD, color=Palette.TEXT)]
    if sub:
        kids.append(ft.Text(sub, size=12, color=Palette.MUTED))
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
TAB_ICONS = [ft.Icons.GRAPHIC_EQ, ft.Icons.FORUM_OUTLINED, ft.Icons.FOLDER_OUTLINED, ft.Icons.SPEED, ft.Icons.TUNE]


class BriefLocalApp:
    def __init__(self, page: ft.Page, store: BriefLocalStore | None = None, engine: LocalLLMEngine | None = None,
                 benchmarks_dir: Path | None = None, memory: MeetingMemory | None = None,
                 stt: LocalSTTEngine | None = None, recorder: VoiceRecorder | None = None) -> None:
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

        self.active_tab = 0
        self.selected_mode = "meeting_minutes"
        self.is_running = False
        self.is_benchmarking = False
        self.is_transcribing = False
        self.is_asking = False
        self.status_text = "Ready. Record a meeting, import audio, or paste notes."
        self.last_result: InferenceResult | None = None
        self.last_stt: TranscriptionResult | None = None
        self.last_audio_seconds = 0.0
        self.last_structured: dict[str, Any] = {}
        self.live_speed_result: InferenceResult | None = None
        self.last_answer: Answer | None = None
        self.show_raw = False
        self.current_title = "Untitled meeting"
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

    def _toast(self, message: str, color: str = Palette.CARD) -> None:
        self.page.show_dialog(ft.SnackBar(content=ft.Text(message, color=Palette.TEXT), bgcolor=color,
                                          show_close_icon=True))

    async def _safe_copy(self, text: str, ok: str) -> None:
        try:
            await self.clipboard.set(text)
            self._toast(ok, Palette.EMERALD)
        except Exception:
            self._toast("Clipboard blocked by the browser; select the text manually.", Palette.AMBER)

    def _configure_page(self) -> None:
        self.page.title = "BriefLocal: private on-device meeting memory"
        self.page.bgcolor = Palette.BG
        self.page.padding = 0
        self.page.theme_mode = ft.ThemeMode.DARK
        self.page.theme = ft.Theme(color_scheme_seed=Palette.PRIMARY, use_material3=True)
        self.page.on_resized = self._on_page_resized

    def _tf(self, **kw: Any) -> ft.TextField:
        base: dict[str, Any] = {"bgcolor": Palette.SURFACE_ALT, "color": Palette.TEXT, "border": field_border(),
                                "text_size": 14}
        base.update(kw)
        return ft.TextField(**base)

    def _init_controls(self) -> None:
        self.notes_field = self._tf(
            value=SAMPLE_NOTES["product_sync"]["text"], multiline=True, min_lines=8, max_lines=14,
            hint_text="Record, import audio, or paste a transcript / notes...", on_change=self._on_notes_change)
        self.counter_text = ft.Text("", size=11, color=Palette.SUBTLE)
        self._update_counter()
        self.title_field = self._tf(value=self.current_title, label="Meeting title", on_change=self._on_title_change)
        self.import_field = self._tf(hint_text="Path to .wav / .m4a / .mp3 (e.g. a Voice Memo)", expand=True)
        self.timer_text = ft.Text("00:00", size=26, weight=ft.FontWeight.BOLD, color=Palette.TEXT)
        self.level_bar = ft.ProgressBar(value=0.0, color=Palette.EMERALD, bgcolor=Palette.SURFACE_ALT, bar_height=8,
                                        border_radius=ft.BorderRadius.all(6))
        self.status_label = ft.Text(self.status_text, size=12, color=Palette.MUTED)
        self.question_field = self._tf(hint_text="e.g. What did Acme promise about the SOC2 addendum?",
                                       expand=True, on_submit=self._ask_click)
        self.vault_search_field = self._tf(hint_text="Search meetings...", prefix_icon=ft.Icons.SEARCH, expand=True,
                                           on_change=self._on_search_change)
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
        self.counter_text.value = f"{words} words, ~{int(words * 1.35)} tokens"

    def _on_notes_change(self, _e: Any) -> None:
        self._update_counter()
        _safe_update(self.counter_text)

    def _on_title_change(self, e: Any) -> None:
        self.current_title = e.control.value or "Untitled meeting"

    def _on_page_resized(self, _e: Any) -> None:
        if self._last_compact is None or is_compact_width(self.page.width) != self._last_compact:
            self._render_shell()

    def _on_nav_change(self, index: int) -> None:
        self.active_tab = index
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

    def _clear_notes(self, _e: Any) -> None:
        self.notes_field.value = ""
        self.last_result = None
        self.last_stt = None
        self._update_counter()
        self._render_shell()

    def _toggle_raw(self, _e: Any) -> None:
        self.show_raw = not self.show_raw
        self._render_shell()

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
            self._set_status(f"Recording unavailable: {exc}")
            return
        self._set_status("Recording... (audio stays on this Mac)")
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
        self._set_status("Generating a spoken sample locally with macOS speech...")
        try:
            path = await asyncio.to_thread(synthesize_sample_meeting_wav)
        except VoiceRecordingError as exc:
            self._toast(str(exc), Palette.ROSE)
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
        self._set_status("Transcribing locally with INT8 Whisper...")
        self._render_shell()
        try:
            res = await asyncio.to_thread(self.stt.transcribe_file, path, self._stt_model())
            self.last_stt = res
            self.last_audio_seconds = res.audio_duration_sec
            self.notes_field.value = res.formatted_transcript
            self._update_counter()
            self._set_status(f"Transcribed {res.audio_duration_sec:.0f}s of audio in {res.latency_sec:.1f}s "
                             f"({res.rtfx:.0f}x real-time).")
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
            self._toast("Nothing to distill yet.", Palette.AMBER)
            return
        if self.is_running or self.is_benchmarking:
            return
        prefs = self.store.get_model_prefs()
        self.is_running = True
        self._set_status("Distilling on-device...")
        self._render_shell()
        try:
            self.last_result = await asyncio.to_thread(
                self.engine.run, text, self.selected_mode, self._variant(), prefs.max_tokens, prefs.temperature, True)
            self.store.increment_run_count()
            self._set_status("Done. Save it to Meetings to make it searchable.")
        finally:
            self.is_running = False
            self._render_shell()

    async def _save_meeting_click(self, _e: Any) -> None:
        text = (self.notes_field.value or "").strip()
        if not text:
            self._toast("Nothing to save.", Palette.AMBER)
            return
        self._set_status("Extracting structured data (summary, actions, risks)...")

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
            self.memory.add_meeting, self.current_title, text, brief, structured, self.last_audio_seconds)
        if self.store.get_flag("auto_export", False):
            m = self.memory.get_meeting(mid)
            if m:
                export_meeting(m)
        self._toast(f"Saved to meeting memory ({method} extraction, {len(structured['action_items'])} actions).",
                    Palette.EMERALD)
        self._set_status("Saved. Ask questions across all meetings in the Ask tab.")
        self._render_shell()

    async def _copy_output_click(self, _e: Any) -> None:
        if self.last_result:
            await self._safe_copy(self.last_result.output_text, "Copied.")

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
                return self.engine.complete(prompt, variant=self._variant(), max_tokens=260)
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
            cards.append(styled_card(ft.Text("No meetings yet. Record or paste one in Studio, then tap Save to memory.",
                                             size=13, color=Palette.MUTED)))
        for m in ms:
            n_act = len(m.structured.get("action_items", []))
            cards.append(styled_card(ft.Column([
                ft.Row([ft.Text(m.title, size=14, weight=ft.FontWeight.BOLD, expand=True),
                        pill_badge(f"{n_act} actions", Palette.SURFACE_ALT, Palette.CYAN)]),
                ft.Text(m.structured.get("summary") or m.brief.replace("\n", " ")[:160] or m.transcript[:160],
                        size=12, color=Palette.MUTED),
                ft.Row([ft.Text(m.created_at, size=11, color=Palette.SUBTLE, expand=True),
                        ft.TextButton(content="Open", on_click=lambda _e, mm=m: self._open_meeting(mm)),
                        ft.TextButton(content="Export .md", on_click=lambda _e, mm=m: self._export_one(mm)),
                        ft.IconButton(icon=ft.Icons.DELETE_OUTLINE, icon_color=Palette.ROSE,
                                      on_click=lambda _e, mid=m.id: self._delete_meeting(mid))]),
            ], spacing=6)))
        self.meetings_column.controls = cards

    def _open_meeting(self, m: Any) -> None:
        self.current_title = m.title
        self.title_field.value = m.title
        self.notes_field.value = m.transcript
        self.last_structured = m.structured
        self.last_result = None
        self._update_counter()
        self.active_tab = 0
        self._render_shell()

    def _export_one(self, m: Any) -> None:
        p = export_meeting(m)
        self._toast(f"Exported to {p}", Palette.EMERALD)

    def _delete_meeting(self, mid: int) -> None:
        self.memory.delete_meeting(mid)
        self._render_shell()

    def _toggle_action(self, item_id: int, done: bool) -> None:
        self.memory.set_action_done(item_id, done)
        self._render_shell()

    # ---- settings ------------------------------------------------------
    def _flag_switch(self, key: str, default: bool) -> ft.Switch:
        return ft.Switch(value=self.store.get_flag(key, default), active_color=Palette.PRIMARY,
                         on_change=lambda e, k=key: self._set_flag(k, bool(e.control.value)))

    def _set_flag(self, key: str, value: bool) -> None:
        self.store.set_flag(key, value)
        if key == "autotune":
            self._render_shell()

    def _update_variant(self, variant: str) -> None:
        if self.is_running or self.is_benchmarking:
            return
        p = self.store.get_model_prefs()
        self.store.set_model_prefs(variant, p.max_tokens, p.temperature)
        self.store.set_flag("autotune", False)
        self._render_shell()

    def _update_stt_model(self, e: Any) -> None:
        self.store.set_text("stt_model", e.control.value or "tiny.en")
        self.store.set_flag("autotune", False)

    def _update_max_tokens(self, e: Any) -> None:
        raw = 220 if e.control.value is None else int(round(float(e.control.value)))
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
        self._toast(f"Deleted {wipe_recordings()} recording(s).", Palette.EMERALD)

    def _wipe_memory(self, _e: Any) -> None:
        self.memory.wipe_all()
        self.last_answer = None
        self._toast("All meeting memory deleted.", Palette.EMERALD)
        self._render_shell()

    def _export_all(self, _e: Any) -> None:
        ms = self.memory.list_meetings()
        for m in ms:
            export_meeting(m)
        self._toast(f"Exported {len(ms)} meeting(s) to {DEFAULT_VAULT}", Palette.EMERALD)

    async def _speed_test(self, _e: Any) -> None:
        if self.is_benchmarking or self.is_running:
            return
        self.is_benchmarking = True
        self._render_shell()
        try:
            self.live_speed_result = await asyncio.to_thread(
                self.engine.run, BENCHMARK_PROMPT_TEXT, "executive_recap", self._variant(), 120, 0.0, True)
        finally:
            self.is_benchmarking = False
            self._render_shell()

    # ---- views ---------------------------------------------------------
    def _header(self) -> ft.Container:
        has_llm = self._variant() in self.engine.available_variants()
        badges = ft.Row([
            pill_badge(f"ON-DEVICE · {self._variant().upper()}" if has_llm else "FALLBACK PREVIEW",
                       Palette.SURFACE_ALT, Palette.EMERALD if has_llm else Palette.AMBER),
            pill_badge(f"{self.hw.ram_gb:g} GB · {self.hw.chip.replace('Apple ', '')}", Palette.SURFACE_ALT,
                       Palette.MUTED),
            pill_badge(f"{len(self.memory.list_meetings())} meetings", Palette.SURFACE_ALT, Palette.CYAN),
        ], spacing=6, wrap=True)
        return ft.Container(
            padding=ft.Padding.symmetric(horizontal=20, vertical=12), bgcolor=Palette.CARD,
            border=ft.Border.only(bottom=ft.BorderSide(1, Palette.BORDER)),
            content=ft.Row([
                ft.Row([
                    ft.Container(content=ft.Icon(ft.Icons.GRAPHIC_EQ, color=Palette.TEXT, size=18), width=34,
                                 height=34, bgcolor=Palette.PRIMARY, border_radius=ft.BorderRadius.all(10),
                                 alignment=ft.Alignment.CENTER),
                    ft.Column([ft.Text("BriefLocal", size=17, weight=ft.FontWeight.BOLD, color=Palette.TEXT),
                               ft.Text("Private meeting memory, fully on-device", size=11, color=Palette.MUTED)],
                              spacing=0),
                ], spacing=10),
                badges,
            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN, vertical_alignment=ft.CrossAxisAlignment.CENTER,
                wrap=True))

    def _voice_card(self) -> ft.Control:
        rec = self.recorder.is_recording
        busy = self.is_transcribing or self.is_running
        telemetry: list[ft.Control] = []
        if self.last_stt:
            r = self.last_stt
            telemetry = [pill_badge(f"Audio {r.audio_duration_sec:.0f}s", Palette.SURFACE_ALT, Palette.TEXT),
                         pill_badge(f"STT {r.latency_sec:.1f}s", Palette.SURFACE_ALT, Palette.CYAN),
                         pill_badge(f"{r.rtfx:.0f}x real-time", Palette.SURFACE_ALT, Palette.EMERALD),
                         pill_badge("INT8 Whisper", Palette.SURFACE_ALT, Palette.MUTED)]
        return styled_card(ft.Column([
            section_title("Voice studio", "Record or import audio. Transcribed offline with INT8 Whisper."),
            ft.Row([
                self.timer_text,
                ft.FilledButton(content="Stop & transcribe" if rec else "Record meeting",
                                icon=ft.Icons.STOP if rec else ft.Icons.MIC,
                                bgcolor=Palette.ROSE if rec else Palette.PRIMARY, color=Palette.TEXT,
                                disabled=busy and not rec, on_click=self._toggle_record),
                ft.OutlinedButton(content="Spoken sample", icon=ft.Icons.RECORD_VOICE_OVER,
                                  disabled=busy or rec, on_click=self._sample_click),
            ], spacing=12, wrap=True, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            self.level_bar,
            ft.Row([self.import_field, ft.OutlinedButton(content="Import", icon=ft.Icons.UPLOAD_FILE,
                                                         disabled=busy or rec, on_click=self._import_click)],
                   spacing=8),
            ft.Row(telemetry, wrap=True, spacing=6) if telemetry else ft.Container(height=0),
            self.status_label,
            ft.Text(CONSENT_NOTE, size=10, color=Palette.SUBTLE),
        ], spacing=10))

    def _mode_chips(self) -> ft.Row:
        chips = []
        for mid, mode in WORKFLOW_MODES.items():
            sel = mid == self.selected_mode
            chips.append(ft.Container(
                content=ft.Text(mode.short_label, size=12, color=Palette.TEXT if sel else Palette.MUTED,
                                weight=ft.FontWeight.W_600 if sel else ft.FontWeight.NORMAL),
                padding=ft.Padding.symmetric(horizontal=12, vertical=7),
                bgcolor=Palette.PRIMARY if sel else Palette.SURFACE_ALT,
                border=ft.Border.all(1, Palette.PRIMARY if sel else Palette.BORDER),
                border_radius=ft.BorderRadius.all(20), on_click=lambda _e, t=mid: self._select_mode(t)))
        return ft.Row(chips, wrap=True, spacing=8, run_spacing=8)

    def _output_panel(self) -> ft.Control:
        if not self.last_result:
            return ft.Container(
                padding=ft.Padding.all(20), bgcolor=Palette.SURFACE_ALT, border_radius=ft.BorderRadius.all(12),
                content=ft.Column([
                    ft.Icon(ft.Icons.LOCK_OUTLINE, color=Palette.CYAN, size=26),
                    ft.Text("Nothing distilled yet", size=14, weight=ft.FontWeight.BOLD),
                    ft.Text("Record or paste a meeting, pick a workflow, then press Distill.",
                            size=12, color=Palette.MUTED)], spacing=6))
        r = self.last_result
        pills = [pill_badge(r.model_label, Palette.SURFACE_ALT, Palette.AMBER if r.backend == "fallback" else Palette.CYAN),
                 pill_badge(f"{r.tokens_per_sec:.0f} tok/s", Palette.SURFACE_ALT, Palette.EMERALD),
                 pill_badge(f"{r.latency_sec:.1f}s", Palette.SURFACE_ALT, Palette.TEXT)]
        if r.peak_memory_mb > 0:
            pills.append(pill_badge(f"{r.peak_memory_mb:.0f} MB", Palette.SURFACE_ALT, Palette.AMBER))
        body: ft.Control = (ft.Text(r.output_text, size=13, color=Palette.TEXT, selectable=True) if self.show_raw else
                            ft.Markdown(r.output_text, selectable=True,
                                        extension_set=ft.MarkdownExtensionSet.GITHUB_FLAVORED))
        notes: list[ft.Control] = []
        if r.backend == "fallback":
            notes.append(ft.Text("MLX weights unavailable: showing a rule-based preview.", size=11, color=Palette.AMBER))
        if r.truncated_input:
            notes.append(ft.Text("Long input was truncated to fit the 0.5B context window.", size=11,
                                 color=Palette.AMBER))
        return ft.Column([
            ft.Row(pills, wrap=True, spacing=6), *notes,
            ft.Container(padding=ft.Padding.all(14), bgcolor=Palette.SURFACE_ALT,
                         border_radius=ft.BorderRadius.all(12), border=ft.Border.all(1, Palette.BORDER), content=body),
            ft.Text(AI_VERIFICATION_DISCLAIMER, size=10, color=Palette.SUBTLE),
            ft.Row([
                ft.OutlinedButton(content="Raw" if not self.show_raw else "Preview", on_click=self._toggle_raw),
                ft.OutlinedButton(content="Copy", icon=ft.Icons.CONTENT_COPY, on_click=self._copy_output_click),
                ft.OutlinedButton(content="Copy MD", icon=ft.Icons.DESCRIPTION_OUTLINED, on_click=self._copy_md_click),
            ], wrap=True, spacing=8),
        ], spacing=10)

    def _structured_panel(self) -> ft.Control:
        st = self.last_structured
        if not st:
            return ft.Container(height=0)
        rows: list[ft.Control] = [ft.Text("Structured extraction", size=14, weight=ft.FontWeight.BOLD)]
        if st.get("summary"):
            rows.append(ft.Text(st["summary"], size=12, color=Palette.MUTED))
        for a in st.get("action_items", []):
            who = f"{a['owner']}: " if a.get("owner") else ""
            due = f"  ·  due {a['due']}" if a.get("due") else ""
            rows.append(ft.Text(f"☐ {who}{a['task']}{due}", size=12, color=Palette.TEXT))
        for r in st.get("risks", []):
            rows.append(ft.Text(f"⚠ {r}", size=12, color=Palette.AMBER))
        return styled_card(ft.Column(rows, spacing=6))

    def _studio_view(self) -> ft.Control:
        busy = self.is_running or self.is_transcribing
        left = ft.Column([
            self._voice_card(),
            styled_card(ft.Column([
                ft.Row([section_title("Transcript / notes"),
                        ft.Row([ft.TextButton(content="Sample", on_click=lambda _: self._load_sample("product_sync")),
                                ft.TextButton(content="Clear", on_click=self._clear_notes)], spacing=0)],
                       alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                self.title_field, self._mode_chips(), self.notes_field, self.counter_text,
                ft.Row([ft.FilledButton(content="Distilling..." if self.is_running else "Distill on-device",
                                        icon=ft.Icons.AUTO_AWESOME, bgcolor=Palette.PRIMARY, color=Palette.TEXT,
                                        disabled=busy, on_click=self._distill_click),
                        ft.OutlinedButton(content="Save to memory", icon=ft.Icons.BOOKMARK_ADD_OUTLINED,
                                          disabled=busy, on_click=self._save_meeting_click)],
                       spacing=8, wrap=True),
            ], spacing=10)),
        ], spacing=14, col={"xs": 12, "md": 6})
        right = ft.Column([
            styled_card(ft.Column([section_title("Result", WORKFLOW_MODES[self.selected_mode].description),
                                   self._output_panel()], spacing=12)),
            self._structured_panel(),
        ], spacing=14, col={"xs": 12, "md": 6})
        return ft.ResponsiveRow([left, right], spacing=14, run_spacing=14)

    def _ask_view(self) -> ft.Control:
        n = len(self.memory.list_meetings())
        cards: list[ft.Control] = [styled_card(ft.Column([
            section_title("Ask your past meetings", f"Searches {n} saved meeting(s), fully offline, with sources."),
            ft.Row([self.question_field, ft.FilledButton(
                content="Thinking..." if self.is_asking else "Ask", icon=ft.Icons.SEND, bgcolor=Palette.PRIMARY,
                color=Palette.TEXT, disabled=self.is_asking, on_click=self._ask_click)], spacing=8),
        ], spacing=12))]
        a = self.last_answer
        if a:
            src: list[ft.Control] = [ft.Text("Sources", size=12, weight=ft.FontWeight.BOLD, color=Palette.MUTED)]
            for i, h in enumerate(a.sources, 1):
                src.append(ft.Text(f"[{i}] {h.title} · {h.created_at}: {h.text[:140]}…", size=11, color=Palette.SUBTLE))
            cards.append(styled_card(ft.Column([
                ft.Row([ft.Text(a.question, size=13, weight=ft.FontWeight.BOLD, expand=True),
                        pill_badge(a.backend, Palette.SURFACE_ALT, Palette.CYAN)]),
                ft.Markdown(a.text, selectable=True, extension_set=ft.MarkdownExtensionSet.GITHUB_FLAVORED),
                *src], spacing=8)))
        return ft.Column(cards, spacing=14)

    def _meetings_view(self) -> ft.Control:
        self._refresh_meetings()
        actions = self.memory.open_action_items()
        act_rows: list[ft.Control] = []
        for it in actions[:12]:
            who = f"{it['owner']}: " if it["owner"] else ""
            due = f"  ·  due {it['due']}" if it["due"] else ""
            act_rows.append(ft.Checkbox(label=f"{who}{it['task']}{due}  ({it['title']})", value=False,
                                        on_change=lambda e, i=it["id"]: self._toggle_action(i, bool(e.control.value))))
        if not act_rows:
            act_rows.append(ft.Text("No open action items.", size=12, color=Palette.MUTED))
        return ft.Column([
            styled_card(ft.Column([section_title("Open action items", "Across every saved meeting"), *act_rows],
                                  spacing=6)),
            styled_card(ft.Column([
                ft.Row([section_title("Meetings", "Stored in ~/.brieflocal/memory.db"),
                        ft.OutlinedButton(content="Export all to Markdown vault", icon=ft.Icons.DOWNLOAD,
                                          on_click=self._export_all)],
                       alignment=ft.MainAxisAlignment.SPACE_BETWEEN, wrap=True),
                self.vault_search_field], spacing=10)),
            self.meetings_column,
        ], spacing=14)

    def _quant_lab_view(self) -> ft.Control:
        report = load_benchmark_report(self.benchmarks_dir)
        busy = self.is_benchmarking or self.is_running
        out: list[ft.Control] = [styled_card(ft.ResponsiveRow([
            ft.Column(col={"xs": 12, "md": 8}, spacing=2, controls=[
                ft.Text("Quantization lab: BF16 vs 8-bit vs 4-bit", size=16, weight=ft.FontWeight.BOLD),
                ft.Text("Measured on Apple Silicon with MLX affine group-64 quantization.", size=12,
                        color=Palette.MUTED)]),
            ft.Container(col={"xs": 12, "md": 4}, alignment=ft.Alignment.CENTER_RIGHT, content=ft.FilledButton(
                content="Benchmarking..." if self.is_benchmarking else "Run live speed test", icon=ft.Icons.SPEED,
                bgcolor=Palette.PRIMARY, color=Palette.TEXT, disabled=busy, on_click=self._speed_test)),
        ], vertical_alignment=ft.CrossAxisAlignment.CENTER))]
        if self.live_speed_result:
            r = self.live_speed_result
            out.append(styled_card(ft.Row([
                pill_badge(r.model_label, Palette.SURFACE_ALT, Palette.CYAN),
                pill_badge(f"{r.tokens_per_sec:.1f} tok/s", Palette.SURFACE_ALT, Palette.EMERALD),
                pill_badge(f"{r.latency_sec:.2f}s", Palette.SURFACE_ALT, Palette.TEXT),
                pill_badge(f"Peak {r.peak_memory_mb:.0f} MB", Palette.SURFACE_ALT, Palette.AMBER)],
                wrap=True, spacing=6), border_color=Palette.EMERALD))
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
                cards.append(styled_card(col={"xs": 12, "md": 4}, border_color=tone if bits == 4 else Palette.BORDER,
                                         content=ft.Column([
                    ft.Row([ft.Text(str(r.get("label", f"{bits}-bit")), size=14, weight=ft.FontWeight.BOLD, expand=True),
                            pill_badge(f"{bits}-bit", Palette.SURFACE_ALT, tone)]),
                    ft.Text(f"Disk {d:.0f} MB ({float(r.get('compression_ratio', 1)):.2f}x smaller)", size=12),
                    ft.ProgressBar(value=min(1.0, d / mx_d), color=tone, bgcolor=Palette.SURFACE_ALT, bar_height=6),
                    ft.Text(f"{t:.0f} tok/s ({float(r.get('speedup_vs_fp16', 1)):.2f}x)", size=12, color=Palette.CYAN),
                    ft.ProgressBar(value=min(1.0, t / mx_t), color=Palette.CYAN, bgcolor=Palette.SURFACE_ALT,
                                   bar_height=6),
                    ft.Text(f"Peak RAM {float(r.get('peak_memory_mb', 0)):.0f} MB", size=12, color=Palette.AMBER),
                ], spacing=6)))
            out.append(ft.ResponsiveRow(cards, spacing=12, run_spacing=12))
        else:
            out.append(styled_card(ft.Text("No benchmark yet: run `python src/brieflocal/quantize.py`.", size=13,
                                           color=Palette.MUTED)))
        return ft.Column(out, spacing=14)

    def _settings_view(self) -> ft.Control:
        prefs = self.store.get_model_prefs()
        auto = self.store.get_flag("autotune", True)
        self.max_tokens_label.value = f"Max output tokens: {prefs.max_tokens}"
        self.temperature_label.value = f"Temperature: {prefs.temperature:.2f}"
        hw_card = styled_card(ft.Column([
            section_title("Hardware auto-tuner", "Picks models that fit your RAM and power state"),
            ft.Row([pill_badge(self.hw.chip, Palette.SURFACE_ALT, Palette.TEXT),
                    pill_badge(f"{self.hw.ram_gb:g} GB RAM", Palette.SURFACE_ALT, Palette.CYAN),
                    pill_badge("AC power" if self.hw.on_ac_power else f"Battery {self.hw.battery_pct}%",
                               Palette.SURFACE_ALT, Palette.EMERALD if self.hw.on_ac_power else Palette.AMBER)],
                   wrap=True, spacing=6),
            ft.Text(f"Plan: LLM {self.plan.llm_variant}, Whisper {self.plan.stt_model} ({self.plan.reason}).",
                    size=12, color=Palette.MUTED),
            ft.Row([ft.Text("Auto-tune models", expand=True), self._flag_switch("autotune", True)]),
            ft.Row([ft.FilledButton(content="LLM 4-bit (fast)", bgcolor=Palette.PRIMARY if (not auto and prefs.variant == "4bit") else Palette.SURFACE_ALT,
                                    color=Palette.TEXT, on_click=lambda _: self._update_variant("4bit")),
                    ft.FilledButton(content="LLM 8-bit (precise)", bgcolor=Palette.PRIMARY if (not auto and prefs.variant == "8bit") else Palette.SURFACE_ALT,
                                    color=Palette.TEXT, on_click=lambda _: self._update_variant("8bit")),
                    ft.Dropdown(value=self._stt_model(), width=160, bgcolor=Palette.SURFACE_ALT,
                                options=[ft.dropdown.Option(key=k, text=k) for k in self.stt.available_local_models() or ["tiny.en"]],
                                on_select=self._update_stt_model)], wrap=True, spacing=10),
            self.max_tokens_label,
            ft.Slider(min=64, max=512, divisions=14, value=prefs.max_tokens, on_change=self._update_max_tokens),
            self.temperature_label,
            ft.Slider(min=0.0, max=1.0, divisions=20, value=prefs.temperature, on_change=self._update_temperature),
        ], spacing=10))
        priv = styled_card(ft.Column([
            section_title("Privacy & automation"),
            ft.Row([ft.Text("Auto-distill after voice transcription", expand=True), self._flag_switch("auto_distill", True)]),
            ft.Row([ft.Text("Delete raw audio after transcription", expand=True), self._flag_switch("delete_audio", True)]),
            ft.Row([ft.Text(f"Auto-export saved meetings to {DEFAULT_VAULT}", expand=True),
                    self._flag_switch("auto_export", False)]),
            ft.Row([ft.OutlinedButton(content="Delete all recordings", on_click=self._wipe_audio),
                    ft.OutlinedButton(content="Delete all meeting memory", on_click=self._wipe_memory)],
                   wrap=True, spacing=10),
        ], spacing=10))
        mcp = styled_card(ft.Column([
            section_title("MCP server (Claude Desktop / Cursor)", "Read-only access to your meeting memory"),
            ft.Text('{"mcpServers": {"brieflocal": {"command": "<project>/.venv/bin/python", '
                    '"args": ["<project>/src/brieflocal/mcp_server.py"]}}}',
                    size=11, color=Palette.MUTED, selectable=True),
        ], spacing=6))
        lic = styled_card(ft.Text(
            "Models: Qwen2.5-0.5B-Instruct (Apache-2.0, Alibaba Cloud), Whisper (MIT, OpenAI) via faster-whisper, "
            "Apple MLX (MIT). Notes saved locally in ~/.brieflocal (user-only permissions). "
            "See THIRD_PARTY_NOTICES.md, PRIVACY.md, TERMS.md.", size=11, color=Palette.SUBTLE))
        return ft.Column([hw_card, priv, mcp, lic], spacing=14)

    def _active_view(self) -> ft.Control:
        return [self._studio_view, self._ask_view, self._meetings_view, self._quant_lab_view,
                self._settings_view][self.active_tab]()

    def _render_shell(self) -> None:
        compact = is_compact_width(self.page.width)
        self._last_compact = compact
        header = self._header()
        body = ft.Container(content=ft.Column([self._active_view()], scroll=ft.ScrollMode.AUTO, expand=True),
                            padding=ft.Padding.all(14 if compact else 20), expand=True)
        self.page.controls.clear()
        if compact:
            self.page.navigation_bar = ft.NavigationBar(
                selected_index=self.active_tab, bgcolor=Palette.CARD, indicator_color=Palette.PRIMARY,
                on_change=lambda e: self._on_nav_change(int(e.control.selected_index)),
                destinations=[ft.NavigationBarDestination(icon=i, label=t) for i, t in zip(TAB_ICONS, TABS)])
            self.page.add(ft.Column([header, body], spacing=0, expand=True))
        else:
            self.page.navigation_bar = None
            rail = ft.NavigationRail(
                selected_index=self.active_tab, bgcolor=Palette.CARD, indicator_color=Palette.PRIMARY,
                label_type=ft.NavigationRailLabelType.ALL, min_width=86,
                on_change=lambda e: self._on_nav_change(int(e.control.selected_index)),
                destinations=[ft.NavigationRailDestination(icon=i, label=t) for i, t in zip(TAB_ICONS, TABS)])
            self.page.add(ft.Column([header, ft.Row([rail, ft.VerticalDivider(width=1, color=Palette.BORDER), body],
                                                    spacing=0, expand=True)], spacing=0, expand=True))
        self.page.update()


def create_app(page: ft.Page, db_path: Path | str | None = None) -> BriefLocalApp:
    store = BriefLocalStore(db_path=db_path) if db_path else BriefLocalStore()
    memory = MeetingMemory(Path(db_path).with_name("memory.db")) if db_path else MeetingMemory()
    return BriefLocalApp(page=page, store=store, memory=memory)
