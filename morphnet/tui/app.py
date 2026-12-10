"""Curses live dashboard for MorphNet training."""
from __future__ import annotations

import curses
import queue
import signal
import sys
import threading
import time
from pathlib import Path

from morphnet.engine import GenStats, Trainer
from morphnet.store import save_population
from morphnet.throttle import Throttle
from morphnet.tui import panels
from morphnet.tui.theme import Theme
from morphnet.tui import widgets as W

__all__ = ["TUIApp", "train_tui", "interrupted", "_make_sigint_handler"]

MIN_COLS = 72
MIN_ROWS = 22

interrupted = False


class TUIApp:
    """Wrapper that runs the trainer in a thread and renders with curses."""

    def __init__(self, trainer: Trainer) -> None:
        self.trainer = trainer
        self.q: queue.Queue[GenStats] = queue.Queue()
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.last_stats: GenStats | None = None
        self.run_dir = Path(trainer.cfg.out_dir)
        self.result: "RunResult" | None = None

        self.best_history: list[float] = []
        self.active_tab = 0
        self.tab_scrolls: dict[int, int] = {i: 0 for i in range(7)}
        self.log_top = 0
        self._log_wrapped: list[str] = []
        self.show_help = False
        self.theme: Theme | None = None

    def _trainer_loop(self) -> None:
        def cb(stats: GenStats) -> None:
            if self.stop_event.is_set():
                return
            try:
                self.q.put_nowait(stats)
            except queue.Full:
                pass

        try:
            self.result = self.trainer.run(
                progress_cb=cb,
                should_stop=lambda: self.stop_event.is_set(),
                pause_event=self.pause_event,
            )
        except Exception as exc:
            self.result = None
            self.q.put_nowait(
                GenStats(
                    generation=-1,
                    total_gens=0,
                    elapsed=0.0,
                    scores=[],
                    problem_stats=[],
                    log_lines=[f"ERROR: {exc}"],
                    best_score=0.0,
                    done=True,
                    champion_stats=[],
                    group_stats=[],
                    emergent_count=0,
                )
            )

    def start(self) -> None:
        self.thread = threading.Thread(target=self._trainer_loop, daemon=True)
        self.thread.start()

    def join(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            deadline = time.monotonic() + 30.0
            while self.thread.is_alive() and self.stop_event.is_set():
                self.thread.join(timeout=0.2)
                if time.monotonic() > deadline:
                    break


def _make_sigint_handler(app: TUIApp):
    def handler(signum, frame):
        global interrupted
        interrupted = True
        app.stop_event.set()
    return handler


def _draw_header(stdscr, app: TUIApp, paused: bool, y: int, cols: int) -> None:
    theme = app.theme
    stats = app.last_stats
    if stats is None:
        interior = " MorphNet ─ initializing "
    else:
        pct = stats.generation / max(1, stats.total_gens)
        bar_w = max(1, cols - 78)
        prog = W.bar(pct, bar_w, theme.bar_full, theme.bar_empty)
        elapsed = W.fmt_time(stats.elapsed)
        speed = app.trainer.throttle.label()
        n_champs = len(stats.champion_stats)
        n_groups = len(stats.group_stats)
        em = stats.emergent_count
        interior = (
            f" MorphNet ─ gen {stats.generation}/{stats.total_gens} "
            f"{prog} {int(pct * 100)}% ─ best {stats.best_score:.3f} ─ "
            f"{elapsed} ─ speed {speed} ─ "
            f"{n_champs} champs / {n_groups} groups / {em} em "
        )
    if paused:
        interior += "[PAUSED] "
    elif stats is not None and stats.done:
        interior += "[DONE] "
    if len(interior) > cols - 2:
        interior = interior[: cols - 2]
    line = theme.tl + interior + theme.h * (cols - 2 - len(interior)) + theme.tr
    _safe_addstr(stdscr, y, 0, line[:cols], theme.header)


def _draw_tabs(stdscr, app: TUIApp, labels: list[str], y: int, cols: int) -> None:
    theme = app.theme
    parts: list[str] = []
    for i, lab in enumerate(labels, 1):
        if i - 1 == app.active_tab:
            parts.append(f"[{i} {lab}]")
        else:
            parts.append(f" {i} {lab} ")
    interior = "tabs: " + " ".join(parts) + " [h Help]"
    if len(interior) > cols - 2:
        interior = interior[: cols - 2]
    line = theme.v + interior + " " * (cols - 2 - len(interior)) + theme.v
    _safe_addstr(stdscr, y, 0, line[:cols], theme.accent)


def _draw_status(stdscr, app: TUIApp, y: int, cols: int) -> None:
    theme = app.theme
    stats = app.last_stats
    msg = stats.log_lines[-1] if stats is not None and stats.log_lines else ""
    interior = f"status: {msg}"
    if len(interior) > cols - 2:
        interior = interior[: cols - 2]
    line = theme.ml + interior + theme.h * (cols - 2 - len(interior)) + theme.mr
    _safe_addstr(stdscr, y, 0, line[:cols], theme.dim)


def _draw_footer(stdscr, app: TUIApp, y: int, cols: int) -> None:
    theme = app.theme
    speed = app.trainer.throttle.label()
    interior = (
        f"q quit  space pause  +/- max_iters  [/] speed  0/9 100%/10%  "
        f"s save  r restart  tab  h help  speed {speed}"
    )
    if len(interior) > cols - 2:
        interior = interior[: cols - 2]
    line = theme.v + interior + " " * (cols - 2 - len(interior)) + theme.v
    _safe_addstr(stdscr, y, 0, line[:cols], theme.normal)


def _draw_help(stdscr, app: TUIApp, rows: int, cols: int) -> None:
    theme = app.theme
    h = min(rows - 4, 18)
    w = min(cols - 4, 62)
    y = max(0, (rows - h) // 2)
    x = max(0, (cols - w) // 2)
    W.box(stdscr, y, x, w, h, theme, title="Help")
    lines = [
        "Keys:",
        "  q          quit",
        "  space      pause/resume",
        "  +/-        adjust max_iters",
        "  [/]        adjust speed",
        "  0/9        speed 100%/10%",
        "  s          save population",
        "  r          restart",
        "  1-7/tab    switch tabs",
        "  h/?        this help",
        "  arrows     scroll",
        "  PgUp/PgDn  scroll page",
        "  Home/End   log top/bottom",
        "  g/G        log top/bottom",
        "",
        "Tabs: 1 Overview 2 Models 3 Problems",
        "      4 Champions 5 Groups 6 Emergent 7 Log",
    ]
    for i, ln in enumerate(lines):
        if i >= h - 2:
            break
        _safe_addstr(stdscr, y + 1 + i, x + 1, W.truncate(ln, w - 2))


def _safe_addstr(stdscr, y: int, x: int, text: str, attr: int = 0) -> None:
    try:
        stdscr.addstr(y, x, text, attr)
    except curses.error:
        pass


def _render(stdscr, app: TUIApp, paused: bool) -> None:
    rows, cols = stdscr.getmaxyx()
    if cols < MIN_COLS or rows < MIN_ROWS:
        stdscr.erase()
        msg = f"terminal too small (need {MIN_COLS}x{MIN_ROWS})"
        _safe_addstr(
            stdscr,
            rows // 2,
            max(0, cols // 2 - len(msg) // 2),
            msg,
            curses.A_BOLD | curses.A_BLINK,
        )
        stdscr.refresh()
        return

    stdscr.erase()
    labels = ["Overview", "Models", "Problems", "Champions", "Groups", "Emergent", "Log"]

    _draw_header(stdscr, app, paused, 0, cols)
    _draw_tabs(stdscr, app, labels, 1, cols)

    content_y = 2
    content_h = rows - 5
    content_w = cols - 2
    funcs = [
        panels.draw_overview,
        panels.draw_models,
        panels.draw_problems,
        panels.draw_champions,
        panels.draw_groups,
        panels.draw_emergent,
        panels.draw_log,
    ]
    funcs[app.active_tab](app, stdscr, 1, content_y, content_w, content_h)

    _draw_status(stdscr, app, rows - 3, cols)
    _draw_footer(stdscr, app, rows - 2, cols)
    _safe_addstr(
        stdscr,
        rows - 1,
        0,
        app.theme.bl + app.theme.h * (cols - 2) + app.theme.br,
        app.theme.normal,
    )

    if app.show_help:
        _draw_help(stdscr, app, rows, cols)

    stdscr.refresh()


def _scroll(app: TUIApp, delta: int, visible: int) -> None:
    if app.active_tab == 6:
        total = len(getattr(app, "_log_wrapped", []))
        app.log_top = max(0, min(app.log_top + delta, max(0, total - visible)))
    else:
        app.tab_scrolls[app.active_tab] = max(
            0, app.tab_scrolls.get(app.active_tab, 0) + delta
        )


def _scroll_top(app: TUIApp) -> None:
    if app.active_tab == 6:
        app.log_top = 0
    else:
        app.tab_scrolls[app.active_tab] = 0

def _scroll_bottom(app: TUIApp, visible: int) -> None:
    if app.active_tab == 6:
        total = len(getattr(app, "_log_wrapped", []))
        app.log_top = max(0, total - visible)


def _run_curses(stdscr, app: TUIApp) -> None:
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(125)
    app.theme = Theme()

    paused = False
    reset_requested = False

    while not app.stop_event.is_set():
        stats: GenStats | None = app.last_stats
        while True:
            try:
                stats = app.q.get_nowait()
            except queue.Empty:
                break
        if stats is not None:
            app.last_stats = stats
            app.best_history.append(stats.best_score)
            if stats.done:
                app.stop_event.set()

        try:
            _render(stdscr, app, paused)
        except curses.error:
            pass

        key = stdscr.getch()
        if app.show_help and key != curses.ERR:
            app.show_help = False
            continue
        if key == ord("q"):
            app.stop_event.set()
            break
        elif key == ord(" "):
            paused = not paused
            if paused:
                app.pause_event.set()
            else:
                app.pause_event.clear()
        elif key == ord("s"):
            if app.last_stats is not None:
                path = app.run_dir / f"pop-gen{app.last_stats.generation}.json"
                save_population(path, app.trainer.population)
                app.trainer._log(f"Saved population to {path}")
        elif key == ord("+"):
            app.trainer.bump_max_iters(1)
        elif key == ord("-"):
            app.trainer.bump_max_iters(-1)
        elif key == ord("r"):
            reset_requested = True
            app.stop_event.set()
            break
        elif key == ord("["):
            app.trainer.throttle.adjust(-Throttle.STEP)
        elif key == ord("]"):
            app.trainer.throttle.adjust(Throttle.STEP)
        elif key == ord("0"):
            app.trainer.throttle.set_rate(1.0)
        elif key == ord("9"):
            app.trainer.throttle.set_rate(0.1)
        elif key in (ord(str(i)) for i in range(1, 8)):
            app.active_tab = int(chr(key)) - 1
            app.log_top = max(0, len(getattr(app, "_log_wrapped", [])) - (stdscr.getmaxyx()[0] - 5))
        elif key in (ord("\t"), curses.KEY_RIGHT):
            app.active_tab = (app.active_tab + 1) % 7
        elif key in (curses.KEY_BTAB, curses.KEY_LEFT):
            app.active_tab = (app.active_tab - 1) % 7
        elif key in (ord("h"), ord("H"), ord("?")):
            app.show_help = not app.show_help
        elif key == curses.KEY_UP:
            _scroll(app, -1, stdscr.getmaxyx()[0] - 5)
        elif key == curses.KEY_DOWN:
            _scroll(app, 1, stdscr.getmaxyx()[0] - 5)
        elif key == curses.KEY_PPAGE:
            _scroll(app, -(stdscr.getmaxyx()[0] - 5), stdscr.getmaxyx()[0] - 5)
        elif key == curses.KEY_NPAGE:
            _scroll(app, stdscr.getmaxyx()[0] - 5, stdscr.getmaxyx()[0] - 5)
        elif key == curses.KEY_HOME:
            _scroll_top(app)
        elif key == curses.KEY_END:
            _scroll_bottom(app, stdscr.getmaxyx()[0] - 5)
        elif key == ord("g"):
            _scroll_top(app)
        elif key == ord("G"):
            _scroll_bottom(app, stdscr.getmaxyx()[0] - 5)
    if reset_requested:
        app.trainer.reset()
        new_app = TUIApp(app.trainer)
        new_app.start()
        _run_curses(stdscr, new_app)
    else:
        app.join()


def train_tui(trainer: Trainer) -> "RunResult":
    """Launch curses TUI; fall back to plain reporter on failure."""
    global interrupted
    interrupted = False
    app = TUIApp(trainer)
    prev_handler = signal.signal(signal.SIGINT, _make_sigint_handler(app))
    try:
        app.start()
        try:
            curses.wrapper(_run_curses, app)
        except Exception:
            app.stop_event.set()
            app.join()
            from morphnet.plain import train_plain

            print("\n[curses failed, switching to plain mode]\n", file=sys.stderr)
            return train_plain(trainer)
        if app.result is None:
            from morphnet.plain import train_plain
            return train_plain(trainer)
        return app.result
    finally:
        signal.signal(signal.SIGINT, prev_handler)
