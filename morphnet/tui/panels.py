"""Tab panel renderers for the MorphNet TUI."""
from __future__ import annotations

import curses

from morphnet.tui import widgets as W
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from morphnet.tui.app import TUIApp

__all__ = [
    "draw_overview",
    "draw_models",
    "draw_problems",
    "draw_champions",
    "draw_groups",
    "draw_emergent",
    "draw_log",
]


def _safe_addstr(stdscr, y: int, x: int, text: str, attr: int = 0) -> None:
    try:
        stdscr.addstr(y, x, text, attr)
    except curses.error:
        pass


def draw_overview(app: TUIApp, stdscr, x: int, y: int, w: int, h: int) -> None:
    """Overview tab: sparkline, key stats, and top problem mini-bars."""
    stats = app.last_stats
    if stats is None or h < 4 or w < 20:
        return
    theme = app.theme

    spark_w = max(1, w - 10)
    spark = W.sparkline(app.best_history, spark_w)
    _safe_addstr(stdscr, y, x, f"best {spark}", theme.accent)

    total_probs = len(stats.problem_stats)
    solved = sum(1 for (_, acc, _, _) in stats.problem_stats if acc >= 1.0)
    mean_fitness = (
        sum(f for (_, f, _, _, _) in stats.scores) / max(len(stats.scores), 1)
    )
    best_fitness = max((f for (_, f, _, _, _) in stats.scores), default=0.0)
    mean_acc = (
        sum(acc for (_, acc, _, _) in stats.problem_stats) / max(total_probs, 1)
    )
    gens = max(1, stats.generation)
    per_min = gens / (stats.elapsed / 60.0) if stats.elapsed > 0 else 0.0

    rows = [
        W.kv("solved", f"{solved}/{total_probs}"),
        W.kv("mean fitness", f"{mean_fitness:.3f}"),
        W.kv("best fitness", f"{best_fitness:.3f}"),
        W.kv("mean best_acc", f"{mean_acc:.3f}"),
        W.kv("champions", str(len(stats.champion_stats))),
        W.kv("groups", str(len(stats.group_stats))),
        W.kv("emergent", str(stats.emergent_count)),
        W.kv("elapsed", W.fmt_time(stats.elapsed)),
        W.kv("throughput", f"{per_min:.1f} gens/min"),
        W.kv("max_iters", str(app.trainer.cfg.max_iters)),
        W.kv("population", str(app.trainer.cfg.population)),
        W.kv("speed", app.trainer.throttle.label()),
    ]
    col_w = max(1, (w - 1) // 2)
    half = (len(rows) + 1) // 2
    for i, line in enumerate(rows):
        col = 0 if i < half else 1
        row = i % half
        line_x = x + col * (col_w + 1)
        if y + 2 + row < y + h:
            _safe_addstr(
                stdscr,
                y + 2 + row,
                line_x,
                W.truncate(line, col_w),
                theme.dim,
            )

    bar_y = y + 2 + half + 1
    for i, (pid, best_acc, _score, _evals) in enumerate(stats.problem_stats[:8]):
        py = bar_y + i
        if py >= y + h:
            break
        bar_s = W.bar(best_acc, min(10, max(1, w - 20)), theme.bar_full, theme.bar_empty)
        line = f"{W.truncate(pid, max(1, w - 15)):>10} {bar_s} {W.fmt_pct(best_acc)}"
        _safe_addstr(stdscr, py, x, W.truncate(line, w), theme.score_attr(best_acc))


def draw_models(app: TUIApp, stdscr, x: int, y: int, w: int, h: int) -> None:
    """Models tab: top population members with fitness bars."""
    stats = app.last_stats
    if stats is None or h < 2 or w < 20:
        return
    theme = app.theme
    name_w = max(8, w - 34)
    bar_w = max(1, name_w - 14)
    headers = ["#", "name", "fitness", "acc", "cost", "elts"]
    aligns = ["r", "l", "r", "r", "r", "r"]
    widths = [3, name_w, 7, 6, 6, 5]
    max_f = max((f for (_, f, _, _, _) in stats.scores), default=1.0)
    denom = max(max_f, 1e-9)
    rows: list[list[str]] = []
    for i, (name, fitness, acc, cost, elts) in enumerate(stats.scores[:12], 1):
        bar_s = W.bar(fitness / denom, bar_w, theme.bar_full, theme.bar_empty)
        rows.append(
            [
                str(i),
                f"{bar_s} {W.truncate(name, name_w - bar_w - 1)}",
                f"{fitness:.3f}",
                f"{acc:.3f}",
                str(cost),
                str(elts),
            ]
        )
    for i, line in enumerate(W.table(headers, rows, widths, aligns)):
        if i >= h:
            break
        attr = theme.normal
        data_idx = i - 1
        if i == 1 and rows:
            attr = theme.highlight
        elif 0 <= data_idx < len(rows):
            _name, fitness, _acc, _cost, _elts = stats.scores[data_idx]
            attr = theme.score_attr(fitness)
        _safe_addstr(stdscr, y + i, x, W.truncate(line, w), attr)


def draw_problems(app: TUIApp, stdscr, x: int, y: int, w: int, h: int) -> None:
    """Problems tab: per-problem accuracy bars and champion info."""
    stats = app.last_stats
    if stats is None or h < 2 or w < 20:
        return
    theme = app.theme
    champ_map = {
        pid: (name, acc, cost, loops)
        for pid, name, acc, cost, loops in stats.champion_stats
    }
    name_w = max(8, w // 3)
    bar_w = max(1, min(10, w // 6))
    headers = ["id", "best", "champ", "name", "loops"]
    aligns = ["l", "r", "r", "l", "r"]
    widths = [max(8, w - name_w - bar_w - 22), bar_w + 5, 6, name_w, 6]
    rows: list[list[str]] = []
    for pid, best_acc, _score, _evals in stats.problem_stats:
        name, cacc, _ccost, cloops = champ_map.get(pid, ("", 0.0, 0, 0))
        bar_s = W.bar(best_acc, bar_w, theme.bar_full, theme.bar_empty)
        rows.append(
            [
                W.truncate(pid, widths[0]),
                f"{bar_s} {best_acc:.2f}",
                f"{cacc:.2f}",
                W.truncate(name, widths[3]),
                str(cloops),
            ]
        )
    scroll = app.tab_scrolls.get(2, 0)
    visible = max(1, h - 1)
    scroll = max(0, min(scroll, max(0, len(rows) - visible)))
    app.tab_scrolls[2] = scroll
    sliced = rows[scroll:]
    for i, line in enumerate(W.table(headers, sliced, widths, aligns)):
        if i >= h:
            break
        attr = theme.normal
        data_idx = scroll + i - 1
        if i > 0 and 0 <= data_idx < len(rows):
            _pid, best_acc, _score, _evals = stats.problem_stats[data_idx]
            attr = theme.score_attr(best_acc)
        _safe_addstr(stdscr, y + i, x, W.truncate(line, w), attr)


def draw_champions(app: TUIApp, stdscr, x: int, y: int, w: int, h: int) -> None:
    """Champions tab: per-problem champions with input → output."""
    stats = app.last_stats
    if stats is None or h < 2 or w < 20:
        return
    theme = app.theme
    problem_map = {p.id: p for p in app.trainer.problems}
    io_w = max(8, w // 4)
    model_w = max(8, w // 4)
    headers = ["id", "i→o", "model", "acc", "cost", "loops"]
    aligns = ["l", "l", "l", "r", "r", "r"]
    widths = [max(6, w // 8), io_w, model_w, 6, 6, 6]
    rows: list[list[str]] = []
    for pid, name, acc, cost, loops in stats.champion_stats:
        p = problem_map.get(pid)
        io = f"{p.input}→{p.output}" if p else ""
        rows.append(
            [
                W.truncate(pid, widths[0]),
                W.truncate(io, widths[1]),
                W.truncate(name, widths[2]),
                f"{acc:.3f}",
                str(cost),
                str(loops),
            ]
        )
    scroll = app.tab_scrolls.get(3, 0)
    visible = max(1, h - 1)
    scroll = max(0, min(scroll, max(0, len(rows) - visible)))
    app.tab_scrolls[3] = scroll
    for i, line in enumerate(W.table(headers, rows[scroll:], widths, aligns)):
        if i >= h:
            break
        attr = theme.normal
        data_idx = scroll + i - 1
        if i > 0 and 0 <= data_idx < len(stats.champion_stats):
            _pid, _name, acc, _cost, _loops = stats.champion_stats[data_idx]
            attr = theme.score_attr(acc)
        _safe_addstr(stdscr, y + i, x, W.truncate(line, w), attr)


def draw_groups(app: TUIApp, stdscr, x: int, y: int, w: int, h: int) -> None:
    """Groups tab: group champions with size, accuracy, cost and model."""
    stats = app.last_stats
    if stats is None or h < 2 or w < 20:
        return
    theme = app.theme
    problem_map = {p.id: p for p in app.trainer.problems}
    model_w = max(8, w // 4)
    members_w = max(8, w // 4)
    headers = ["gid", "size", "acc", "cost", "model", "members"]
    aligns = ["l", "r", "r", "r", "l", "l"]
    widths = [max(6, w // 8), 5, 9, 6, model_w, members_w]
    rows: list[list[str]] = []
    for gid, size, acc, model, cost in stats.group_stats:
        # Member ids are not included in the current GenStats tuple; show size.
        members = ""
        bar_s = W.bar(acc, max(1, widths[2] - 5), theme.bar_full, theme.bar_empty)
        rows.append(
            [
                W.truncate(gid, widths[0]),
                str(size),
                f"{bar_s} {acc:.2f}",
                str(cost),
                W.truncate(model, widths[4]),
                W.truncate(members, widths[5]),
            ]
        )
    scroll = app.tab_scrolls.get(4, 0)
    visible = max(1, h - 1)
    scroll = max(0, min(scroll, max(0, len(rows) - visible)))
    app.tab_scrolls[4] = scroll
    for i, line in enumerate(W.table(headers, rows[scroll:], widths, aligns)):
        if i >= h:
            break
        attr = theme.normal
        data_idx = scroll + i - 1
        if i > 0 and 0 <= data_idx < len(stats.group_stats):
            _gid, _size, acc, _model, _cost = stats.group_stats[data_idx]
            attr = theme.score_attr(acc)
        _safe_addstr(stdscr, y + i, x, W.truncate(line, w), attr)


def draw_emergent(app: TUIApp, stdscr, x: int, y: int, w: int, h: int) -> None:
    """Emergent tab: count, recent emergent log lines and a note."""
    stats = app.last_stats
    if stats is None or h < 3 or w < 10:
        return
    theme = app.theme
    _safe_addstr(
        stdscr, y, x, f"emergent count: {stats.emergent_count}", theme.accent
    )
    note = "Emergent problems are discovered from observed input/output pairs."
    _safe_addstr(stdscr, y + 1, x, W.truncate(note, w), theme.dim)
    recent = [
        ln for ln in stats.log_lines if "emergent" in ln.lower()
    ][-(h - 2) :]
    for i, ln in enumerate(recent):
        py = y + 2 + i
        if py >= y + h:
            break
        _safe_addstr(stdscr, py, x, W.truncate(ln, w), theme.normal)


def draw_log(app: TUIApp, stdscr, x: int, y: int, w: int, h: int) -> None:
    """Log tab: wrapped log lines with scroll position."""
    stats = app.last_stats
    if stats is None or h < 1 or w < 1:
        return
    theme = app.theme
    wrapped: list[str] = []
    for ln in stats.log_lines:
        while ln:
            if len(ln) <= w:
                wrapped.append(ln)
                break
            wrapped.append(ln[:w])
            ln = ln[w:]
    app._log_wrapped = wrapped
    total = len(wrapped)
    visible = max(1, h)
    top = max(0, min(app.log_top, max(0, total - visible)))
    app.log_top = top
    for i in range(visible):
        idx = top + i
        if idx >= total:
            break
        _safe_addstr(stdscr, y + i, x, W.truncate(wrapped[idx], w), theme.dim)
