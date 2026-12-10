"""Training statistics and result data structures."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from morphnet.problems import Problem
from morphnet.registry import ChampionRegistry
from morphnet.elements import ModelNode

__all__ = ["GenStats", "RunResult", "_snapshot"]


@dataclass
class GenStats:
    """Snapshot sent to progress callbacks / TUI."""

    generation: int
    total_gens: int
    elapsed: float
    scores: list[tuple[str, float, float, int, int]]  # name, fitness, best_acc, cost, elements
    problem_stats: list[tuple[str, float, float, int]]  # id, best_acc, score, evals
    log_lines: list[str]
    best_score: float
    done: bool = False
    champion_stats: list[tuple[str, str, float, int, int]] = field(
        default_factory=list
    )  # problem_id, model_name, accuracy, cost, loops
    group_stats: list[tuple[str, int, float, str, int]] = field(
        default_factory=list
    )  # group_id, size, agg, model_name, total_cost
    emergent_count: int = 0


@dataclass
class RunResult:
    """Result of a complete training run."""

    generations: list[GenStats]
    registry: ChampionRegistry
    champions: dict[str, "Network"]
    groups: dict[str, "Network"]
    problem_stats: dict[str, dict]
    config: "Config"
    elapsed: float
    emergent_problems: list[Problem] = field(default_factory=list)
    emergent_champions: dict[str, ModelNode] = field(default_factory=dict)
    interrupted: bool = False
    generation: int = 0


def _snapshot(
    trainer: Any, gen: int, scored: list[Any], done: bool, *, emergent_count: int = 0
) -> GenStats:
    """Build a GenStats snapshot from the current trainer state."""
    import time
    from morphnet.model import Network

    elapsed = time.monotonic() - trainer.start_time
    scored_sorted = sorted(scored, key=lambda ms: ms.fitness, reverse=True)
    scores: list[tuple[str, float, float, int, int]] = []
    for ms in scored_sorted[:12]:
        best_acc = max(ms.per_problem_acc.values()) if ms.per_problem_acc else 0.0
        avg_cost = sum(ms.per_problem_cost.values()) // max(len(ms.per_problem_cost), 1)
        scores.append(
            (ms.model.name, ms.fitness, best_acc, avg_cost, ms.elements)
        )
    problem_stats: list[tuple[str, float, float, int]] = []
    for p in trainer.problems:
        problem_stats.append((p.id, p.best_acc, p.score, p.evals))

    champion_stats: list[tuple[str, str, float, int, int]] = []
    for pid, mn in trainer.registry.items():
        inner = Network.from_dict(mn.network)
        champion_stats.append((pid, inner.name, mn.accuracy, mn.cost, mn.loops))

    group_stats: list[tuple[str, int, float, str, int]] = []
    for gid, mn in trainer.registry.groups.items():
        group_stats.append((gid, len(mn.members), mn.accuracy, mn.network["name"], mn.cost))

    best_score = scored_sorted[0].fitness if scored_sorted else 0.0
    start_gen = getattr(trainer, "start_generation", 0)
    return GenStats(
        generation=gen,
        total_gens=start_gen + trainer.cfg.generations,
        elapsed=elapsed,
        scores=scores,
        problem_stats=problem_stats,
        log_lines=list(trainer.log_buffer[-8:]),
        best_score=best_score,
        done=done,
        champion_stats=champion_stats,
        group_stats=group_stats,
        emergent_count=emergent_count,
    )
