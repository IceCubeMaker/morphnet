"""Terminal chatbox for the best-overall model of a run."""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from morphnet.bestmodel import BestModel, best_overall
from morphnet.model import Network, SolveStep

__all__ = ["cmd_chat"]

_MAX_INPUT = 2000


def _banner(bm: BestModel, run_id: str) -> str:
    return (
        f"Run: {run_id}\n"
        f"Model: {bm.name}\n"
        f"Overall score: {bm.mean_score:.4f}   "
        f"accuracy: {bm.mean_acc:.4f}   "
        f"elements: {bm.elements}\n"
        "Commands: /trace  /reset  /model  /quit"
    )


def _format_trace(steps: list[SolveStep]) -> str:
    lines: list[str] = ["─ why ─"]
    cur_loop = 0
    for step in steps:
        if step.iteration != cur_loop:
            cur_loop = step.iteration
            lines.append(f"loop {cur_loop}")
        changed_marker = "*" if step.changed else " "
        rule = step.rule
        if len(rule) > 50:
            rule = rule[:47] + "..."
        detail = f"  {step.detail}" if step.detail else ""
        lines.append(
            f"  {changed_marker} {step.stage:<10} {step.before!r:<16} "
            f"\u2192 {step.after!r:<16} {rule}{detail}"
        )
    return "\n".join(lines)


def _json_line(
    inp: str,
    output: str,
    iterations: int,
    cost: int,
    steps: list[SolveStep] | None,
) -> str:
    obj: dict[str, Any] = {
        "input": inp,
        "output": output,
        "iterations": iterations,
        "cost": cost,
    }
    if steps is not None:
        obj["trace"] = [
            {
                "iteration": s.iteration,
                "stage": s.stage,
                "index": s.index,
                "rule": s.rule,
                "before": s.before,
                "after": s.after,
                "changed": s.changed,
                "detail": s.detail,
            }
            for s in steps
        ]
    return json.dumps(obj, ensure_ascii=False)


def cmd_chat(args) -> int:
    run_dir = Path(args.run)
    bm = best_overall(run_dir)
    net = bm.network
    max_iters = args.max_iters
    if max_iters is None:
        max_iters = net.max_iters

    chat_net = copy.copy(net)
    chat_net.max_iters = max(0, max_iters)

    run_id = run_dir.name
    show_trace = not args.no_trace
    json_mode = args.json
    width = shutil.get_terminal_size().columns or 80

    if json_mode:
        show_trace = False

    def banner() -> None:
        if not json_mode:
            print(_banner(bm, run_id))

    def do_solve(inp: str) -> tuple[str, int, int, list[SolveStep]]:
        steps: list[SolveStep] = []
        r = chat_net.solve(inp, trace=steps)
        return r.output, r.iterations, r.cost, steps

    banner()
    pending_interrupt = False
    prompt = "" if json_mode else "> "
    while True:
        try:
            line = input(prompt)
            pending_interrupt = False
        except EOFError:
            if not json_mode:
                print()
            return 0
        except KeyboardInterrupt:
            if not json_mode:
                print()
            if pending_interrupt:
                return 130
            pending_interrupt = True
            continue

        stripped = line.strip()
        if stripped == "":
            continue

        if stripped == "/quit":
            return 0
        if stripped == "/trace":
            show_trace = not show_trace
            print(f"trace: {'on' if show_trace else 'off'}")
            continue
        if stripped == "/reset":
            print("\n" + _banner(bm, run_id))
            continue
        if stripped == "/model":
            banner()
            continue

        if len(line) > _MAX_INPUT:
            print(
                f"warning: input truncated to {_MAX_INPUT} characters",
                file=sys.stderr,
            )
            line = line[:_MAX_INPUT]

        try:
            output, iterations, cost, steps = do_solve(line)
        except Exception as exc:
            print(f"solve error: {exc}", file=sys.stderr)
            continue

        if json_mode:
            print(_json_line(line, output, iterations, cost, steps))
        else:
            print(f"answer: {output!r}   ({iterations} loop{'s' if iterations != 1 else ''}, cost {cost})")
            if show_trace and steps:
                print(_format_trace(steps))

    return 0
