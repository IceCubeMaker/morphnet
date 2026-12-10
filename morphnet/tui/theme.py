"""Curses colour-pair and box-character setup for the MorphNet TUI."""
from __future__ import annotations

import curses
import json
import locale
import os

__all__ = ["Theme", "setup_colors"]


def _xterm256(hexstr: str) -> int:
    """The nearest xterm-256 colour (6x6x6 cube or grey ramp) to an rrggbb string."""
    r, g, b = (int(hexstr[i:i + 2], 16) for i in (0, 2, 4))
    steps = (0, 95, 135, 175, 215, 255)

    def near(v: int) -> int:
        return min(range(6), key=lambda i: abs(steps[i] - v))
    ci = (near(r), near(g), near(b))
    cube = 16 + 36 * ci[0] + 6 * ci[1] + ci[2]
    cd = sum((steps[c] - v) ** 2 for c, v in zip(ci, (r, g, b)))
    gi = max(0, min(23, round(((r + g + b) / 3 - 8) / 10)))
    gv = 8 + 10 * gi
    gd = sum((gv - v) ** 2 for v in (r, g, b))
    return 232 + gi if gd < cd else cube


def _system_defs() -> list[tuple[str, int, int]] | None:
    """Pairs from the shared TUI theme (~/.config/theme/tui.json, written by modules/desktop/theme/theme.nix), if present."""
    try:
        with open(os.path.expanduser("~/.config/theme/tui.json")) as f:
            c = {k: _xterm256(v) for k, v in json.load(f)["colors"].items()}
        return [
            ("header", c["onAccent"], c["accent"]),
            ("good", c["ok"], -1),
            ("warn", c["warn"], -1),
            ("bad", c["error"], -1),
            ("accent", c["accent"], -1),
            ("dim", c["dim"], -1),
            ("highlight", c["fg"], c["selection"]),
            ("paused", c["onAccent"], c["warn"]),
        ]
    except Exception:  # missing file, bad value: the built-in colours below
        return None


def setup_colors() -> dict[str, int]:
    """Initialize curses colour pairs and return a name → attribute map."""
    curses.start_color()
    curses.use_default_colors()
    pairs: dict[str, int] = {}
    system = _system_defs() if curses.COLORS >= 256 else None
    if system:
        defs = system
    elif curses.COLORS >= 256:
        defs = [
            ("header", 255, 19),
            ("good", 82, -1),
            ("warn", 220, -1),
            ("bad", 196, -1),
            ("accent", 81, -1),
            ("dim", 245, -1),
            ("highlight", 0, 226),
            ("paused", 226, 88),
        ]
    else:
        defs = [
            ("header", curses.COLOR_WHITE, curses.COLOR_BLUE),
            ("good", curses.COLOR_GREEN, -1),
            ("warn", curses.COLOR_YELLOW, -1),
            ("bad", curses.COLOR_RED, -1),
            ("accent", curses.COLOR_CYAN, -1),
            ("dim", curses.COLOR_BLACK, -1),
            ("highlight", curses.COLOR_BLACK, curses.COLOR_YELLOW),
            ("paused", curses.COLOR_YELLOW, curses.COLOR_RED),
        ]
    for i, (name, fg, bg) in enumerate(defs, 1):
        try:
            curses.init_pair(i, fg, bg)
            pairs[name] = curses.color_pair(i)
        except curses.error:
            pairs[name] = curses.A_NORMAL
    return pairs


class Theme:
    """Box-drawing characters and colour attributes for the TUI."""

    def __init__(self) -> None:
        self.encoding = locale.getpreferredencoding(False)
        self.has_color = curses.has_colors()
        self.utf8 = "UTF-8" in self.encoding.upper() and self.has_color
        self.colors = getattr(curses, "COLORS", 8)

        if self.utf8:
            self.h = "─"
            self.v = "│"
            self.tl = "┌"
            self.tr = "┐"
            self.bl = "└"
            self.br = "┘"
            self.t = "┬"
            self.b = "┴"
            self.ml = "├"
            self.mr = "┤"
            self.cross = "┼"
            self.bar_full = "█"
            self.bar_empty = "░"
            self.bar_half = "▓"
            self.ellipsis = "…"
        else:
            self.h = "-"
            self.v = "|"
            self.tl = "+"
            self.tr = "+"
            self.bl = "+"
            self.br = "+"
            self.t = "+"
            self.b = "+"
            self.ml = "+"
            self.mr = "+"
            self.cross = "+"
            self.bar_full = "#"
            self.bar_empty = "."
            self.bar_half = "="
            self.ellipsis = "."

        self.normal = curses.A_NORMAL
        self.bold = curses.A_BOLD
        self.reverse = curses.A_REVERSE
        self.dim_attr = curses.A_DIM

        if self.has_color:
            pairs = setup_colors()
        else:
            pairs = {name: curses.A_NORMAL for name in (
                "header", "good", "warn", "bad", "accent", "dim",
                "highlight", "paused",
            )}
        self.header = pairs.get("header", curses.A_NORMAL) | curses.A_BOLD
        self.good = pairs.get("good", curses.A_NORMAL)
        self.warn = pairs.get("warn", curses.A_NORMAL)
        self.bad = pairs.get("bad", curses.A_NORMAL)
        self.accent = pairs.get("accent", curses.A_NORMAL)
        self.dim = pairs.get("dim", curses.A_DIM)
        self.highlight = pairs.get("highlight", curses.A_REVERSE)
        self.paused = pairs.get("paused", curses.A_BOLD)

    def score_attr(self, score: float) -> int:
        """Return an attribute for a score / accuracy value."""
        if score >= 0.8:
            return self.good
        if score >= 0.4:
            return self.warn
        return self.bad
