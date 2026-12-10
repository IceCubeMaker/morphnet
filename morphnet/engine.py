"""Training engine: evolution loop and run result."""
from __future__ import annotations

import datetime
import os
import random
import threading
import time
from pathlib import Path
from typing import Callable

from morphnet.emergent import EmergentRegistry
from morphnet.evolve import (
    Config,
    random_network,
)
from morphnet.generation import GenerationRunner
from morphnet.model import Network
from morphnet.problems import Problem, ProblemSet
from morphnet.registry import ChampionRegistry, plan_groups
from morphnet.stats import GenStats, RunResult, _snapshot
from morphnet.store import save_json, save_population
from morphnet.sync import GitSync
from morphnet.throttle import Throttle

__all__ = ["Trainer", "RunResult", "GenStats"]


def _iso_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class Trainer:
    """Deterministic evolutionary trainer."""

    def __init__(
        self,
        problems: ProblemSet | None,
        cfg: Config,
        out_dir: Path | str | None = None,
        registry: ChampionRegistry | None = None,
        resume: bool = True,
        throttle: Throttle | None = None,
        emergent: EmergentRegistry | None = None,
    ) -> None:
        self.cfg = cfg
        self._initial_cfg = Config(**cfg.to_dict())
        self.out_dir = Path(out_dir) if out_dir else Path(cfg.out_dir)
        self.champions_path = self.out_dir / "champions.json"
        self.emergent_path = self.out_dir / "emergent.json"
        self.meta_path = self.out_dir / "meta.json"
        self.problems_path = self.out_dir / "problems.json"
        self.config_path = self.out_dir / "config.json"
        self.rng = random.Random(cfg.seed)
        self.generation = 0
        self.start_generation = 0
        self.total_elapsed = 0.0
        self.created = _iso_now()
        self.start_time = 0.0
        self.log_buffer: list[str] = []
        self.paused = False
        self.throttle = throttle or Throttle(cfg.speed)
        self._sync_busy = False
        self._sync_thread: threading.Thread | None = None

        if problems is not None:
            self.problems = problems
        elif resume and self.problems_path.exists():
            self.problems = ProblemSet.load(self.problems_path)
            self._log(f"reusing {len(self.problems)} saved problems")
        else:
            self.problems = ProblemSet()
        self._initial_problems = ProblemSet(
            [Problem.from_dict(p.to_dict()) for p in self.problems]
        )

        if resume and self.champions_path.exists():
            if registry is not None:
                self._log("using run-dir champions instead of provided registry")
            self.registry = ChampionRegistry.load(self.champions_path)
            self._log(f"reusing {len(self.registry)} saved problem nodes")
        elif registry is not None:
            self.registry = registry
            self._log(f"loaded {len(self.registry)} champions from provided registry")
        else:
            self.registry = ChampionRegistry()

        if emergent is not None:
            self.emergent = emergent
        elif resume and self.emergent_path.exists():
            self.emergent = EmergentRegistry.load(self.emergent_path)
            self._log(f"reusing {len(self.emergent)} emergent problem nodes")
        else:
            self.emergent = EmergentRegistry()

        self.emergent.usage_weight = cfg.emergent_usage_weight

        if resume and self.meta_path.exists():
            self._load_meta()

        self.sync: GitSync | None = None
        if cfg.sync_repo:
            self.sync = GitSync(
                cfg.sync_repo,
                branch=cfg.sync_branch,
                log=self._log,
            )

        # Build generation-0 population immediately so callers can inspect it.
        self.population: list[Network] = self._init_population()

    def _load_meta(self) -> None:
        from morphnet.store import load_json

        try:
            meta = load_json(self.meta_path)
            if isinstance(meta, dict) and meta.get("version") == 1:
                self.start_generation = int(meta.get("generation", 0))
                self.total_elapsed = float(meta.get("total_elapsed", 0.0))
                self.created = str(meta.get("created", self.created))
        except (OSError, ValueError):
            pass

    def reset(self) -> None:
        """Restore trainer to its initial state.

        The champion registry is intentionally preserved so reusable model nodes
        survive a restart.
        """
        self.cfg = Config(**self._initial_cfg.to_dict())
        self.problems = ProblemSet(
            [Problem.from_dict(p.to_dict()) for p in self._initial_problems]
        )
        self.rng = random.Random(self.cfg.seed)
        self.generation = 0
        self.start_generation = 0
        self.total_elapsed = 0.0
        self.created = _iso_now()
        self.population = []
        self.start_time = 0.0
        self.log_buffer = []
        self.paused = False
        self.emergent.usage_weight = self.cfg.emergent_usage_weight

    def _plan_groups(self) -> None:
        """Plan group definitions once per run if not already persisted."""
        if self.registry.group_defs:
            return
        if len(self.problems) < 2 or self.cfg.group_count <= 0:
            return
        problem_ids = sorted(p.id for p in self.problems)
        groups = plan_groups(
            problem_ids,
            self.rng,
            self.cfg.group_count,
            self.cfg.group_min_size,
            self.cfg.group_max_size,
        )
        self.registry.set_group_defs(groups)

    def run(
        self,
        progress_cb: Callable[[GenStats], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        pause_event=None,
    ) -> RunResult:
        self.start_time = time.monotonic()
        if not self.population:
            self.population = self._init_population()
        self._plan_groups()
        generations: list[GenStats] = []
        runner = GenerationRunner(self)
        interrupted = False
        last_completed_gen = self.start_generation - 1

        try:
            for i in range(self.cfg.generations):
                gen = self.start_generation + i
                self.generation = gen
                if should_stop is not None and should_stop():
                    break
                if pause_event is not None:
                    while pause_event.is_set():
                        time.sleep(0.05)
                        if should_stop is not None and should_stop():
                            break

                gen_start = time.monotonic()
                stats = runner.run(gen, should_stop)
                gen_elapsed = time.monotonic() - gen_start
                generations.append(stats)
                if progress_cb is not None:
                    progress_cb(stats)
                last_completed_gen = gen
                self._save_state(gen + 1, done=False)
                self._maybe_sync(gen)
                self.throttle.pace(gen_elapsed, should_stop)
                if should_stop is not None and should_stop():
                    break
        except KeyboardInterrupt:
            interrupted = True
            self._log(f"interrupted at generation {self.generation}")
        finally:
            save_gen = self.generation if interrupted else last_completed_gen + 1
            self._save_state(save_gen, done=not interrupted, interrupted=interrupted)
            self._sync_push(f"final save (gen {last_completed_gen})", await_busy=True)
            self._join_sync()

        elapsed = time.monotonic() - self.start_time + self.total_elapsed

        # Final stats
        final_gen = self.generation if interrupted else last_completed_gen
        final_gen = max(self.start_generation, final_gen)
        final = _snapshot(
            self,
            final_gen,
            [],
            done=True,
            emergent_count=len(self.emergent),
        )
        if progress_cb is not None:
            progress_cb(final)

        return RunResult(
            generations=generations,
            registry=self.registry,
            champions={pid: Network.from_dict(mn.network) for pid, mn in self.registry.items()},
            groups={gid: Network.from_dict(mn.network) for gid, mn in self.registry.groups.items()},
            problem_stats=self.problems.best_acc_map(),
            config=self.cfg,
            elapsed=elapsed,
            emergent_problems=[p for p in self.emergent._problems.values()],
            emergent_champions=dict(self.emergent._champions),
            interrupted=interrupted,
            generation=final_gen,
        )

    def save_checkpoint(
        self, gen: int, done: bool = False, interrupted: bool = False
    ) -> None:
        """Atomically persist all run files; ``meta.json`` is written last."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        best_nets = [
            Network.from_dict(mn.network) for pid, mn in self.registry.items()
        ]

        current_cfg = self.cfg.to_dict()

        meta = {
            "version": 1,
            "run": self.out_dir.name,
            "generation": gen,
            "total_elapsed": time.monotonic() - self.start_time + self.total_elapsed,
            "created": self.created,
            "updated": _iso_now(),
            "problem_ids": [p.id for p in self.problems],
            "config": current_cfg,
        }
        if done:
            meta["done"] = True
        if interrupted:
            meta["interrupted"] = True

        # Write every file to a temporary path first, then replace in order.
        # meta.json is last so a crash can never advance it ahead of the data.
        pending: list[tuple[Path, Any]] = [
            (self.champions_path, self.registry.as_dict()),
            (self.emergent_path, self.emergent.as_dict()),
            (self.problems_path, self.problems.dump_list()),
            (self.out_dir / "best.json", [net.to_dict() for net in best_nets]),
            (self.config_path, current_cfg),
        ]
        pending.append((self.meta_path, meta))

        replacements: list[tuple[Path, Path]] = []
        for path, data in pending:
            tmp = path.with_suffix(path.suffix + ".tmp")
            save_json(tmp, data)
            replacements.append((tmp, path))
        for tmp, path in replacements:
            os.replace(tmp, path)

    def _save_state(self, gen: int, done: bool, interrupted: bool = False) -> None:
        """Backward-compatible alias for :meth:`save_checkpoint`."""
        self.save_checkpoint(gen, done=done, interrupted=interrupted)

    def _maybe_sync(self, gen: int) -> None:
        if self.sync is None or not self.sync.enabled:
            return
        if self.cfg.sync_every <= 0:
            return
        if gen % self.cfg.sync_every != 0:
            return
        self._sync_push(f"sync champions to {self.sync.repo} (gen {gen})")

    def _sync_push(self, message: str, *, await_busy: bool = False) -> None:
        if self.sync is None or not self.sync.enabled:
            return
        if self._sync_busy:
            if not await_busy:
                return
            deadline = time.monotonic() + 5.0
            while self._sync_busy and time.monotonic() < deadline:
                time.sleep(0.1)
            if self._sync_busy:
                # Force a synchronous push to guarantee the final checkpoint
                # reaches the remote even if the background thread is stuck.
                try:
                    ok = self.sync.push_run(self.out_dir, self.out_dir.name, message)
                    if ok:
                        self._log(f"synced {message}")
                except Exception as exc:
                    self._log(f"sync warning: {exc}")
                return

        self._sync_busy = True

        def push() -> None:
            try:
                ok = self.sync.push_run(self.out_dir, self.out_dir.name, message)
                if ok:
                    self._log(f"synced {message}")
            finally:
                self._sync_busy = False

        self._sync_thread = threading.Thread(target=push, daemon=True)
        self._sync_thread.start()

    def _join_sync(self, timeout: float = 60.0) -> None:
        if self._sync_thread is not None and self._sync_thread.is_alive():
            self._sync_thread.join(timeout)

    def _init_population(self) -> list[Network]:
        from morphnet.breeding import inject_node

        pop: list[Network] = []
        g = self.start_generation
        for i in range(self.cfg.population):
            net = random_network(self.rng, self.cfg)
            if self.registry and self.cfg.inject_prob > 0:
                if self.rng.random() < self.cfg.inject_prob:
                    for _ in range(self.cfg.injections_per_model):
                        net = inject_node(net, self.rng, self.registry.nodes, self.cfg)
            net.name = f"g{g}-m{i}-{self.rng.getrandbits(16):04x}"
            pop.append(net)
        return pop

    def _log(self, msg: str) -> None:
        self.log_buffer.append(msg)

    def bump_max_iters(self, delta: int) -> None:
        """Adjust max_iters for future networks."""
        self.cfg = Config(**{**self.cfg.to_dict(), "max_iters": max(0, self.cfg.max_iters + delta)})
