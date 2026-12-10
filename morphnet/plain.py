"""Plain-text progress reporter (no curses)."""
from __future__ import annotations

import sys
import time

from morphnet.engine import GenStats, RunResult, Trainer
from morphnet.model import Network

__all__ = ["train_plain"]


def _fmt_sec(seconds: float) -> str:
    return f"{seconds:.1f}s"


def train_plain(trainer: Trainer) -> "RunResult":
    """Run trainer and print compact per-generation progress."""
    start = time.monotonic()

    def on_stats(stats: GenStats) -> None:
        if stats.done:
            return
        solved = sum(1 for (_, acc, _, _) in stats.problem_stats if acc >= 1.0)
        mean_score = sum(f for (_, f, _, _, _) in stats.scores) / max(len(stats.scores), 1)
        print(
            f"gen {stats.generation}/{stats.total_gens} | "
            f"best {stats.best_score:.3f} | "
            f"mean {mean_score:.2f} | "
            f"solved {solved}/{len(stats.problem_stats)} | "
            f"champ {len(stats.champion_stats)} | "
            f"grp {len(stats.group_stats)} | "
            f"em {stats.emergent_count} | "
            f"t={_fmt_sec(stats.elapsed)}",
            flush=True,
        )

    result = trainer.run(progress_cb=on_stats)
    elapsed = time.monotonic() - start

    print("\n=== Champions ===")
    if result.registry:
        for pid, mn in sorted(result.registry.items()):
            inner = Network.from_dict(mn.network)
            print(
                f"{pid:12s} {inner.name:20s} "
                f"acc={mn.accuracy:.3f} cost={mn.cost:>5} loops={mn.loops:>5}"
            )
    else:
        print("No champions selected.")

    print("\n=== Groups ===")
    if result.registry.group_nodes:
        print(f"{'gid':12s} {'size':>5} {'acc':>6} {'cost':>5} {'model':20s}")
        for mn in sorted(result.registry.group_nodes, key=lambda n: n.problem_id):
            inner = Network.from_dict(mn.network)
            print(
                f"{mn.problem_id:12s} {len(mn.members):>5} "
                f"{mn.accuracy:>6.3f} {mn.cost:>5} {inner.name:20s}"
            )
    else:
        print("No group champions selected.")

    print("\n=== Problem scores ===")
    for p in trainer.problems:
        print(f"{p.id:12s} best_acc={p.best_acc:.3f} score={p.score:.3f} evals={p.evals}")

    print("\n=== Emergent ===")
    emergent = trainer.emergent
    if emergent:
        print(f"count: {len(emergent)}")
        print(f"{'id':>12s} {'input':>12s} {'output':>12s} {'model':>20s} {'acc':>6s}")
        for problem, node in sorted(emergent.items(), key=lambda x: x[0].id)[:10]:
            name = ""
            acc = problem.best_acc
            if node is not None:
                name = Network.from_dict(node.network).name
                acc = node.accuracy
            print(
                f"{problem.id:12s} {problem.input!r:>12s} {problem.output!r:>12s} "
                f"{name:>20s} {acc:>6.3f}"
            )
    else:
        print("No emergent problems.")

    print(f"\nTotal time: {_fmt_sec(elapsed)}")
    result.elapsed = elapsed
    return result
