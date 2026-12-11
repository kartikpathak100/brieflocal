"""Application entrypoint for BriefLocal (Apple Silicon macOS desktop & local loopback web)."""

import flet as ft

from brieflocal.ui import create_app


def main(page: ft.Page) -> None:
    """Launch the BriefLocal Flet application."""
    create_app(page)


if __name__ == "__main__":
    ft.run(main, host="127.0.0.1", no_cdn=True)
