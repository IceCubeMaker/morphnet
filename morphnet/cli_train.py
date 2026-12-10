"""CLI train/resume command for MorphNet."""
from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

from morphnet.engine import Trainer
from morphnet.evolve import Config
from morphnet.generators import (
    RandomGenerator,
    dedupe,
    load_generator,
    save_problems,
)
from morphnet.problems import Problem, ProblemSet
from morphnet.registry import ChampionRegistry
from morphnet.store import load_json, load_population
from morphnet.sync import GitSync

__all__ = [
    "cmd_train",
    "_load_config",
    "_load_problems",
    "_is_tty",
]


def _load_config(path: Path | str | None, overrides: dict) -> Config:
    if path and Path(path).exists():
        data = load_json(path)
        data.update(overrides)
        return Config.from_dict(data)
    return Config.from_dict(overrides)


def _load_problems(path: Path | str | None, seed: int | None = None) -> ProblemSet:
    path = Path(path) if path else Path("examples/problems.jsonl")
    if path.suffix == ".py":
        seed_val = seed if seed is not None else 0
        return ProblemSet(dedupe(list(load_generator(path).build(seed_val))))
    return ProblemSet.load(path)


def _is_tty() -> bool:
    return sys.stdout.isatty()


def cmd_train(args: argparse.Namespace) -> int:
    from morphnet.cli_inspect import _print_champion_table, _print_group_table

    overrides = {}
    if args.population is not None:
        overrides["population"] = args.population
    if args.generations is not None:
        overrides["generations"] = args.generations
    if args.max_iters is not None:
        overrides["max_iters"] = args.max_iters
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.inject_prob is not None:
        overrides["inject_prob"] = args.inject_prob
    if args.mutation_rate is not None:
        overrides["mutation_rate"] = args.mutation_rate
    if args.mutants_per_elite is not None:
        overrides["mutants_per_elite"] = args.mutants_per_elite
    if args.speed_ref is not None:
        overrides["speed_ref"] = args.speed_ref
    if args.alphabet is not None:
        overrides["alphabet"] = args.alphabet
    if args.speed is not None:
        from morphnet.throttle import Throttle
        overrides["speed"] = max(Throttle.MIN_RATE, min(Throttle.MAX_RATE, args.speed))
    if args.emergent is not None:
        overrides["emergent_enabled"] = args.emergent
    if args.emergent_rate is not None:
        overrides["emergent_sample_rate"] = args.emergent_rate
    if args.emergent_usage_weight is not None:
        overrides["emergent_usage_weight"] = args.emergent_usage_weight
    if args.sync_repo is not None:
        overrides["sync_repo"] = args.sync_repo
    if args.sync_branch is not None:
        overrides["sync_branch"] = args.sync_branch
    if args.sync_every is not None:
        overrides["sync_every"] = args.sync_every
    if args.no_sync:
        overrides["sync_repo"] = ""

    resume_dir = Path(args.resume) if args.resume else None
    if resume_dir is not None:
        if args.out is None:
            args.out = str(resume_dir)
        if args.config is None and (resume_dir / "config.json").exists():
            args.config = str(resume_dir / "config.json")

    cfg = _load_config(args.config, overrides)

    if resume_dir is not None and args.problems is None and (resume_dir / "problems.json").exists():
        problems: ProblemSet | None = None
    else:
        problems = _load_problems(args.problems, args.seed)
        if not problems:
            print("No problems loaded.", file=sys.stderr)
            return 1

    if resume_dir is not None and (resume_dir / "meta.json").exists():
        meta = load_json(resume_dir / "meta.json")
        # Note: We don't block resuming "done" runs - training can always continue
        # to try to improve accuracy. The done flag is just informational.
        if problems is not None:
            saved_ids = set(meta.get("problem_ids", []))
            current_ids = {p.id for p in problems}
            if saved_ids != current_ids:
                only_saved = sorted(saved_ids - current_ids)
                only_current = sorted(current_ids - saved_ids)
                print(
                    f"Warning: problem set differs from saved run: removed={only_saved} added={only_current}",
                    file=sys.stderr,
                )
                if not args.force:
                    return 2

    out_dir = Path(args.out) if args.out else Path(cfg.out_dir) / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    resume = not args.no_resume
    registry = None
    if args.champions:
        champions_path = Path(args.champions)
        if champions_path.exists():
            if resume and (out_dir / "champions.json").exists():
                print(f"using run-dir champions; ignoring --champions {champions_path}")
            else:
                registry = ChampionRegistry.load(champions_path)
                print(f"loaded champions registry from {champions_path}")
        else:
            print(f"Warning: champions file not found: {champions_path}", file=sys.stderr)

    trainer = Trainer(
        problems,
        cfg,
        out_dir=out_dir,
        registry=registry,
        resume=resume,
    )

    if resume and trainer.start_generation > 0:
        print(f"resuming at generation {trainer.start_generation}")

    use_tui = _is_tty() and not args.plain and not args.no_tui
    if use_tui:
        try:
            from morphnet.tui import train_tui
            result = train_tui(trainer)
        except Exception as exc:
            print(f"TUI error: {exc}", file=sys.stderr)
            return 1
    else:
        from morphnet.plain import train_plain
        result = train_plain(trainer)

    print("\n=== Saved problem nodes ===")
    _print_champion_table(result.registry, trainer.problems)
    print("\n=== Group champions ===")
    _print_group_table(result.registry, trainer.problems)
    print(f"\nRun saved to {out_dir}")

    if result.interrupted:
        print(
            f"\ninterrupted at generation {result.generation} — saved to {out_dir}; "
            f"continue with: python3 -m morphnet train --resume {out_dir}"
        )
        return 130
    return 0
