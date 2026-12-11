"""Smoke tests for BriefLocal Flet UI module and responsive helpers."""

import flet as ft

import main as app_main
from brieflocal.ui import Palette, is_compact_width, pill_badge, styled_card


def test_ui_entrypoint_and_helpers() -> None:
    assert callable(app_main.main)
    assert is_compact_width(390) is True
    assert is_compact_width(720) is False
    assert is_compact_width(None) is False

    card = styled_card(ft.Text("Offline"), col={"xs": 12, "md": 6})
    badge = pill_badge("4-BIT MLX", Palette.PRIMARY)
    assert isinstance(card, ft.Container)
    assert isinstance(badge, ft.Container)
