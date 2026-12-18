"""Smoke tests for BriefLocal Flet UI module, responsive helpers, animations, and interactive tutorial."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import flet as ft

import main as app_main
from brieflocal.llm_engine import LocalLLMEngine
from brieflocal.memory import MeetingMemory
from brieflocal.storage import BriefLocalStore
from brieflocal.stt_engine import LocalSTTEngine
from brieflocal.ui import (
    TUTORIAL_STEPS,
    BriefLocalApp,
    Palette,
    is_compact_width,
    pill_badge,
    styled_card,
)
from brieflocal.voice_recorder import VoiceRecorder


class _SmokePage:
    def __init__(self, width: float = 1280.0) -> None:
        self.width = width
        self.title = ""
        self.bgcolor = ""
        self.padding = 0
        self.theme_mode = None
        self.theme = None
        self.on_resized = None
        self.navigation_bar = None
        self.controls: list[Any] = []
        self.services: list[Any] = []
        self.dialogs: list[Any] = []

    def add(self, *controls: Any) -> None:
        self.controls.extend(controls)

    def update(self) -> None:
        pass

    def show_dialog(self, dlg: Any) -> None:
        self.dialogs.append(dlg)

    def pop_dialog(self) -> None:
        if self.dialogs:
            self.dialogs.pop()


def test_ui_entrypoint_and_helpers() -> None:
    assert callable(app_main.main)
    assert is_compact_width(390) is True
    assert is_compact_width(720) is False
    assert is_compact_width(None) is False

    card = styled_card(ft.Text("Offline"), col={"xs": 12, "md": 6}, interactive=True)
    badge = pill_badge("4-BIT MLX", Palette.PRIMARY)
    assert isinstance(card, ft.Container)
    assert card.animate is not None
    assert card.on_hover is not None
    assert isinstance(badge, ft.Container)


def test_interactive_tutorial_and_animated_shell(tmp_path: Path) -> None:
    assert len(TUTORIAL_STEPS) == 5

    page = _SmokePage(width=1280.0)
    app = BriefLocalApp(
        page=page,  # type: ignore[arg-type]
        store=BriefLocalStore(tmp_path / "ui.db"),
        engine=LocalLLMEngine(models_dir=tmp_path / "no_models"),
        benchmarks_dir=tmp_path / "bench",
        memory=MeetingMemory(tmp_path / "memory.db"),
        stt=LocalSTTEngine(models_dir=tmp_path / "no_models"),
        recorder=VoiceRecorder(recordings_dir=tmp_path / "rec"),
    )

    assert isinstance(app._view_switcher, ft.AnimatedSwitcher)
    assert app._sidebar_shell.animate is not None

    # Open interactive tutorial dialog, step through slides, and test quick-jump action
    app._open_tutorial()
    assert isinstance(page.dialogs[-1], ft.AlertDialog)
    assert app.tutorial_step == 0

    app._set_tutorial_step(3)
    assert app.tutorial_step == 3
    assert app._tutorial_next_btn is not None and app._tutorial_next_btn.content == "Next"

    app._set_tutorial_step(len(TUTORIAL_STEPS) - 1)
    assert app._tutorial_next_btn.content == "Done"

    app._close_tutorial(mark_seen=True)
    assert app.store.get_flag("tutorial_seen", False) is True
    assert len(page.dialogs) == 0

    app._open_tutorial()
    app._run_tutorial_action("settings_mcp")
    assert app.active_tab == 4
    assert len(page.dialogs) == 0

    # Verify hover callback safely handles event payloads without UI attach errors
    ev = SimpleNamespace(control=styled_card(ft.Text("Tile"), interactive=True), data="true")
    ev.control.on_hover(ev)
    assert ev.control.scale == 1.012

