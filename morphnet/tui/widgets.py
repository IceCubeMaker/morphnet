"""Pure drawing helpers for the MorphNet TUI."""
from __future__ import annotations

import curses
import locale
from typing import Iterable

from morphnet.tui.theme import Theme

__all__ = [
    "box",
    "hline",
    "bar",
    "sparkline",
    "table",
    "truncate",
    "kv",
    "fmt_time",
    "fmt_pct",
]


def _utf8() -> bool:
    """Return True if the terminal encoding looks like UTF-8."""
    return "UTF-8" in locale.getpreferredencoding(False).upper()


def box(stdscr, y: int, x: int, w: int, h: int, theme: Theme, title: str | None = None) -> None:
    """Draw a rectangular box with an optional title on the top edge."""
    if w < 2 or h < 2:
        return
    top = theme.tl + theme.h * (w - 2) + theme.tr
    try:
        stdscr.addstr(y, x, top[:w], theme.normal)
    except curses.error:
        pass
    for row in range(1, h - 1):
        try:
            stdscr.addstr(y + row, x, theme.v)
            stdscr.addstr(y + row, x + w - 1, theme.v)
        except curses.error:
            pass
    bottom = theme.bl + theme.h * (w - 2) + theme.br
    try:
        stdscr.addstr(y + h - 1, x, bottom[:w], theme.normal)
    except curses.error:
        pass
    if title:
        title_s = f" {title} "
        if len(title_s) <= w - 2:
            try:
                stdscr.addstr(y, x + 2, title_s, theme.bold)
            except curses.error:
                pass


def hline(stdscr, y: int, x: int, w: int, theme: Theme) -> None:
    """Draw a horizontal line of box-drawing characters."""
    if w < 1:
        return
    try:
        stdscr.addstr(y, x, theme.h * w)
    except curses.error:
        pass


def bar(value: float, width: int, filled_char: str, empty_char: str) -> str:
    """Return a proportional bar string for ``value`` in [0, 1]."""
    if width <= 0:
        return ""
    value = max(0.0, min(1.0, float(value)))
    filled = int(round(value * width))
    return filled_char * filled + empty_char * (width - filled)


def sparkline(values: Iterable[float], width: int) -> str:
    """Return a sparkline string of ``width`` characters."""
    vals = list(values)
    if not vals or width <= 0:
        return ""
    lo = min(vals)
    hi = max(vals)
    chars = "▁▂▃▄▅▆▇█" if _utf8() else ".:-=+*#"
    if hi == lo:
        mid = len(chars) // 2
        return chars[mid] * width
    out: list[str] = []
    n = len(vals)
    for i in range(width):
        idx = int(i * n / width)
        idx = min(idx, n - 1)
        norm = (vals[idx] - lo) / (hi - lo)
        cidx = int(norm * (len(chars) - 1))
        cidx = max(0, min(len(chars) - 1, cidx))
        out.append(chars[cidx])
    return "".join(out)


def table(
    headers: list[str],
    rows: list[list[str]],
    widths: list[int],
    aligns: list[str],
) -> list[str]:
    """Format a text table; return one formatted string per row."""
    lines: list[str] = []
    parts: list[str] = []
    for h, w, a in zip(headers, widths, aligns):
        s = str(h)[:w]
        if a == "r":
            parts.append(s.rjust(w))
        elif a == "c":
            parts.append(s.center(w))
        else:
            parts.append(s.ljust(w))
    lines.append(" ".join(parts))
    for row in rows:
        parts = []
        for cell, w, a in zip(row, widths, aligns):
            s = str(cell)[:w]
            if a == "r":
                parts.append(s.rjust(w))
            elif a == "c":
                parts.append(s.center(w))
            else:
                parts.append(s.ljust(w))
        lines.append(" ".join(parts))
    return lines


def truncate(text: str, width: int) -> str:
    """Truncate ``text`` to ``width`` display cells, adding an ellipsis."""
    if width <= 0:
        return ""
    text = str(text)
    if len(text) <= width:
        return text
    if width == 1:
        return "…" if _utf8() else "."
    return text[: width - 1] + ("…" if _utf8() else ".")


def kv(label: str, value: object) -> str:
    """Return a ``label: value`` string."""
    return f"{label}: {value}"


def fmt_time(seconds: float) -> str:
    """Format ``seconds`` as ``HH:MM:SS`` or ``MM:SS``."""
    s = max(0, int(seconds))
    h = s // 3600
    m = (s % 3600) // 60
    s = s % 60
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def fmt_pct(x: float) -> str:
    """Format ``x`` in [0, 1] as a right-aligned percentage."""
    return f"{x * 100:>3.0f}%"
