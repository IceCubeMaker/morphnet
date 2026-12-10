"""Per-generation evaluation, emergent discovery, and statistics."""
from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from morphnet.breeding import NodePool
from morphnet.elements import ModelNode, walk_elements
from morphnet.evolve import Config, ModelScore, evaluate_model
from morphnet.model import Network, SolveResult
from morphnet.problems import Problem
from morphnet.scoring import similarity
from morphnet.stats import GenStats, _snapshot

__all__ = ["GenerationRunner"]


class GenerationRunner:
    """Runs a single generation and produces a GenStats snapshot."""

    def __init__(self, trainer: Any) -> None:
        self.trainer = trainer

    def run(
        self,
        gen: int,
        should_stop: "Callable[[], bool] | None" = None,
    ) -> GenStats:
        cfg: Config = self.trainer.cfg
        scored: list[ModelScore] = []

        def on_result(prob: Problem, net: Network, res: "SolveResult") -> None:
            if self.trainer.registry.consider(prob, net, res, gen):
                acc = similarity(res.output, prob.output)
                self.trainer._log(
                    f"New champion [{prob.id}]: {net.name} "
                    f"acc={acc:.3f} cost={res.cost} loops={res.iterations}"
                )

        for net in self.trainer.population:
            t0 = time.perf_counter()
            ms = evaluate_model(net, self.trainer.problems, cfg, on_result)
            dt = time.perf_counter() - t0
            scored.append(ms)
            self.trainer.throttle.step(dt, should_stop)
            self._observe_emergent(net, gen)

        # Update problem statistics from the already-computed accuracies.
        for ms in scored:
            for prob in self.trainer.problems:
                acc = ms.per_problem_acc.get(prob.id, 0.0)
                self.trainer.problems.bump(prob, acc)

        # Update group champions.
        self._update_groups(scored, gen)

        # Usage-weighted selection for emergent nodes.
        self._update_emergent_usage()

        self.trainer.population = self._breed_next_gen(gen + 1)

        t0 = time.perf_counter()
        stats = _snapshot(
            self.trainer,
            gen,
            scored,
            done=False,
            emergent_count=len(self.trainer.emergent) if hasattr(self.trainer, "emergent") else 0,
        )
        dt = time.perf_counter() - t0
        self.trainer.throttle.step(dt, should_stop)
        return stats

    def _observe_emergent(self, net: Network, gen: int) -> None:
        cfg: Config = self.trainer.cfg
        if not cfg.emergent_enabled:
            return
        if self.trainer.rng.random() >= cfg.emergent_sample_rate:
            return

        seen: set[tuple[str, str]] = set()
        collected: list[Problem] = []

        def observer(inp: str, out: str) -> None:
            if len(collected) >= cfg.emergent_max_pairs_per_model:
                return
            key = (inp, out)
            if key in seen:
                return
            seen.add(key)
            problem = self.trainer.emergent.observe(inp, out, cfg.emergent_max)
            if problem is not None:
                collected.append(problem)

        for prob in self.trainer.problems:
            net.solve(prob.input, target=prob.output, observer=observer)

        for problem in collected:
            res = net.solve(problem.input, target=problem.output)
            if self.trainer.emergent.consider(
                problem, net, res, cfg.emergent_min_acc, gen
            ):
                self.trainer._log(
                    f"New emergent champion [{problem.id}]: {net.name} "
                    f"acc={problem.best_acc:.3f}"
                )

    def _update_emergent_usage(self) -> None:
        registry = self.trainer.registry
        emergent = self.trainer.emergent
        if emergent is None or not len(emergent):
            return
        champion_nets = [
            Network.from_dict(mn.network)
            for mn in registry.champions.values()
        ] + [
            Network.from_dict(mn.network)
            for mn in registry.groups.values()
        ]
        counts: Counter[str] = Counter()
        for net in champion_nets:
            for el in walk_elements(net):
                if isinstance(el, ModelNode):
                    counts[el.problem_id] += 1
        emergent.update_usage(counts)
        if counts:
            top3 = counts.most_common(3)
            parts = " ".join(f"{pid}={n}" for pid, n in top3)
            self.trainer._log(f"emergent usage: {parts}")

    def _build_pool(self) -> NodePool:
        registry_nodes = self.trainer.registry.nodes
        emergent_nodes = self.trainer.emergent.nodes()
        weights = [1.0] * len(registry_nodes) + self.trainer.emergent.weights()
        return NodePool(registry_nodes + emergent_nodes, weights=weights)

    def _breed_next_gen(self, generation: int) -> list[Network]:
        from morphnet.breeding import breed_next_gen

        pool = self._build_pool()
        return breed_next_gen(
            self.trainer.registry, self.trainer.cfg, self.trainer.rng, generation, pool
        )

    def _update_groups(self, scored: list[ModelScore], gen: int) -> None:
        problem_ids = {p.id for p in self.trainer.problems}
        for members in self.trainer.registry.group_defs:
            if not all(m in problem_ids for m in members):
                continue
            best_ms: ModelScore | None = None
            best_agg = 0.0
            best_cost = 0
            for ms in scored:
                agg = sum(ms.per_problem.get(pid, 0.0) for pid in members) / len(members)
                total_cost = sum(ms.per_problem_cost.get(pid, 0) for pid in members)
                loops = max(ms.per_problem_iters.get(pid, 1) for pid in members)
                if best_ms is None:
                    best_ms = ms
                    best_agg = agg
                    best_cost = total_cost
                    continue
                if agg > best_agg + 1e-9:
                    best_ms = ms
                    best_agg = agg
                    best_cost = total_cost
                elif abs(agg - best_agg) <= 1e-9:
                    if total_cost < best_cost:
                        best_ms = ms
                        best_agg = agg
                        best_cost = total_cost
                    elif total_cost == best_cost and ms.elements < best_ms.elements:
                        best_ms = ms
                        best_agg = agg
                        best_cost = total_cost
            if best_ms is None:
                continue
            replaced = self.trainer.registry.consider_group(
                members,
                best_ms.model,
                best_agg,
                best_cost,
                max(best_ms.per_problem_iters.get(pid, 1) for pid in members),
                gen,
            )
            if replaced:
                from morphnet.registry import group_id

                gid = group_id(members)
                self.trainer._log(
                    f"New group champion [{gid}] n={len(members)} "
                    f"score={best_agg:.3f} model={best_ms.model.name}"
                )
