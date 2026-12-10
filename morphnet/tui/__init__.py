"""MorphNet curses TUI package."""
from __future__ import annotations

from morphnet.tui import app as _app
from morphnet.tui.app import TUIApp, _make_sigint_handler, train_tui

__all__ = ["train_tui"]


def __getattr__(name: str):
    if name == "interrupted":
        return _app.interrupted
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
