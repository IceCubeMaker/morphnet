"""CLI inspect/demo commands for MorphNet."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from morphnet.elements import Merger, Node, Splitter
from morphnet.evolve import Config
from morphnet.model import Network
from morphnet.problems import Problem, ProblemSet
from morphnet.registry import ChampionRegistry
from morphnet.scoring import model_score, similarity
from morphnet.store import load_population

__all__ = [
    "cmd_demo",
    "cmd_eval",
    "cmd_champions",
    "cmd_emergent",
    "cmd_solve",
    "cmd_problems",
    "_demo_problems",
    "_print_champion_table",
    "_print_group_table",
]


def _demo_problems() -> ProblemSet:
    raw = [
        {"id": "greet", "input": "hello", "output": "hi"},
        {"id": "ab", "input": "ab", "output": "ba"},
        {"id": "zero", "input": "0", "output": "1"},
        {"id": "cat", "input": "cat", "output": "dog"},
        {"id": "abc", "input": "abc", "output": "cba"},
    ]
    return ProblemSet([Problem.from_dict(r) for r in raw])


def _print_champion_table(registry: ChampionRegistry, problems: ProblemSet | None = None, out=None) -> None:
    """Print champion table. If problems provided, show input→output instead of IDs."""
    if out is None:
        out = sys.stdout
    
    # Build lookup from problem ID to input/output
    problem_map = {}
    if problems:
        for p in problems:
            problem_map[p.id] = (p.input, p.output)
    
    rows = []
    for pid, mn in sorted(registry.items()):
        inner = Network.from_dict(mn.network)
        if pid in problem_map:
            inp, outp = problem_map[pid]
            # Format as "input→output" with truncation for long strings
            task = f"{inp!r} → {outp!r}"
            if len(task) > 30:
                task = task[:27] + "..."
        else:
            task = pid
        rows.append((task, inner.name, mn.accuracy, mn.cost, mn.loops, inner.element_count()))
    
    if not rows:
        print("No champions.", file=out)
        return
    
    print(f"{'task':>32} {'model':>20} {'acc':>6} {'cost':>5} {'loops':>5} {'elements':>8}", file=out)
    for task, name, acc, cost, loops, elts in rows:
        print(f"{task:>32} {name:>20} {acc:>6.3f} {cost:>5} {loops:>5} {elts:>8}", file=out)


def _print_group_table(registry: ChampionRegistry, problems: ProblemSet | None = None, out=None) -> None:
    """Print group champions table. Shows member count and first few member IDs."""
    if out is None:
        out = sys.stdout
    
    # Build lookup from problem ID to input/output
    problem_map = {}
    if problems:
        for p in problems:
            problem_map[p.id] = (p.input, p.output)
    
    rows = []
    for mn in sorted(registry.group_nodes, key=lambda n: n.problem_id):
        inner = Network.from_dict(mn.network)
        # Show first 3 member IDs, then "..." if more
        members = list(mn.members)
        if len(members) <= 3:
            members_str = ", ".join(members)
        else:
            members_str = ", ".join(members[:3]) + f"... (+{len(members)-3} more)"
        rows.append((mn.problem_id, len(mn.members), members_str, mn.accuracy, mn.cost, mn.loops, inner.element_count(), inner.name))
    
    if not rows:
        print("No group champions.", file=out)
        return
    
    print(f"{'group':>12} {'size':>5} {'members':>40} {'acc':>6} {'cost':>5} {'loops':>5} {'elements':>8} {'model':>20}", file=out)
    for gid, size, members_str, acc, cost, loops, elts, name in rows:
        print(f"{gid:>12} {size:>5} {members_str:>40} {acc:>6.3f} {cost:>5} {loops:>5} {elts:>8} {name:>20}", file=out)


def cmd_demo(args: argparse.Namespace) -> int:
    problems = _demo_problems()
    cfg = Config(
        population=40,
        generations=10,
        max_iters=3,
        seed=1,
        inject_prob=0.5,
        injections_per_model=2,
        mutation_rate=0.25,
        mutants_per_elite=8,
        speed_ref=80.0,
        size_ref=60.0,
        alphabet="abcdefghijklmnopqrstuvwxyz0123456789 ",
    )
    out_dir = Path("runs") / "demo"
    from morphnet.engine import Trainer
    from morphnet.plain import train_plain

    trainer = Trainer(problems, cfg, out_dir=out_dir)
    result = train_plain(trainer)
    print("\nDemo complete.")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    if not Path(args.model).exists():
        print(f"Model file not found: {args.model}", file=sys.stderr)
        return 1
    nets = load_population(args.model)
    if not nets:
        print("No networks in model file.", file=sys.stderr)
        return 1
    net = nets[0]
    problems = ProblemSet.load(args.problems)
    registry: ChampionRegistry | None = None
    if args.champions:
        registry = ChampionRegistry.load(args.champions)
    rows = []
    elements = net.element_count()
    for p in problems:
        result = net.solve(p.input, target=p.output)
        acc = similarity(result.output, p.output)
        score = model_score(
            result, p, elements=elements, speed_ref=80.0, size_ref=60.0
        )
        champ = ""
        if registry is not None and p.id in registry:
            champ = "*" if acc > registry.get(p.id).accuracy + 1e-9 else ""
        rows.append((p.id, acc, result.cost, score, result.output, champ))
    rows.sort(key=lambda r: r[3], reverse=True)
    if args.json:
        print(
            json.dumps(
                [
                    {"rank": i + 1, "id": r[0], "acc": r[1], "cost": r[2], "score": r[3], "output": r[4], "beats_champion": r[5]}
                    for i, r in enumerate(rows)
                ]
            )
        )
    else:
        print(f"{'rank':>4} {'id':>12} {'acc':>6} {'cost':>5} {'score':>7} {'beats':>5}")
        for i, (pid, acc, cost, score, _, beats) in enumerate(rows, 1):
            print(f"{i:>4} {pid:>12} {acc:>6.3f} {cost:>5} {score:>7.4f} {beats:>5}")
    return 0


def cmd_champions(args: argparse.Namespace) -> int:
    if args.file:
        path = Path(args.file)
        # If using --file, try to find problems.json in the same directory
        problems_path = path.parent / "problems.json"
    elif args.run:
        path = Path(args.run) / "champions.json"
        problems_path = Path(args.run) / "problems.json"
    else:
        print("Either --run or --file is required.", file=sys.stderr)
        return 1
    
    registry = ChampionRegistry.load(path)
    
    # Load problems if available
    problems = None
    if problems_path.exists():
        try:
            problems = ProblemSet.load(problems_path)
        except Exception:
            pass  # Fall back to showing IDs if problems can't be loaded
    
    if args.json:
        print(json.dumps(registry.as_dict(), ensure_ascii=False, indent=2))
        return 0
    
    print(f"Champions from {path}")
    _print_champion_table(registry, problems)
    print()
    print("Group champions")
    _print_group_table(registry, problems)
    return 0


def cmd_emergent(args: argparse.Namespace) -> int:
    if args.run:
        path = Path(args.run) / "emergent.json"
    elif args.file:
        path = Path(args.file)
    else:
        print("Either --run or --file is required.", file=sys.stderr)
        return 1
    from morphnet.emergent import EmergentRegistry

    registry = EmergentRegistry.load(path)
    if args.json:
        print(json.dumps(registry.as_dict(), ensure_ascii=False, indent=2))
        return 0
    if not registry:
        print("No emergent problems.")
        return 0
    print(f"{'id':>12s} {'input':>12s} {'output':>12s} {'model':>20s} {'acc':>6s} {'loops':>6s}")
    for problem, node in sorted(registry.items(), key=lambda x: x[0].id):
        name = ""
        acc = problem.best_acc
        loops = 0
        if node is not None:
            name = Network.from_dict(node.network).name
            acc = node.accuracy
            loops = node.loops
        print(
            f"{problem.id:12s} {problem.input!r:>12s} {problem.output!r:>12s} "
            f"{name:>20s} {acc:>6.3f} {loops:>6d}"
        )
    return 0


def cmd_solve(args: argparse.Namespace) -> int:
    if not Path(args.model).exists():
        print(f"Model file not found: {args.model}", file=sys.stderr)
        return 1
    nets = load_population(args.model)
    if not nets:
        print("No networks in model file.", file=sys.stderr)
        return 1
    net = nets[0]
    max_iters = args.max_iters if args.max_iters is not None else net.max_iters
    d = net.to_dict()
    d["max_iters"] = max_iters
    net = Network.from_dict(d)
    result = net.solve(args.input)
    if args.json:
        print(json.dumps({"output": result.output, "iterations": result.iterations, "cost": result.cost}))
    else:
        print(f"output: {result.output!r}")
        print(f"iterations: {result.iterations}")
        print(f"cost: {result.cost}")
    return 0


def cmd_problems(args: argparse.Namespace) -> int:
    """List, view, or remove problems from a dataset."""
    path = Path(args.file)
    
    if not path.exists():
        print(f"File not found: {args.file}", file=sys.stderr)
        return 1
    
    problems = ProblemSet.load(path)
    
    if args.action == "list":
        if args.json:
            print(json.dumps(problems.dump_list(), ensure_ascii=False, indent=2))
        else:
            if not problems:
                print(f"No problems in {args.file}")
                return 0
            print(f"Problems in {args.file} ({len(problems)} total):")
            print(f"{'#':>4} {'id':>12} {'input':>20} {'output':>20}")
            for i, p in enumerate(problems, 1):
                print(f"{i:>4} {p.id:>12} {p.input!r:>20} {p.output!r:>20}")
        return 0
    
    elif args.action == "remove":
        if args.id:
            # Remove by id
            if problems.remove(args.id):
                problems.save(path)
                print(f"Removed problem '{args.id}'")
                return 0
            else:
                print(f"Problem not found: {args.id}", file=sys.stderr)
                return 1
        
        elif args.interactive:
            # Interactive selection
            if not problems:
                print("No problems to remove.")
                return 0
            
            print(f"Problems in {args.file}:")
            print(f"{'#':>4} {'id':>12} {'input':>20} {'output':>20}")
            for i, p in enumerate(problems, 1):
                print(f"{i:>4} {p.id:>12} {p.input!r:>20} {p.output!r:>20}")
            
            print("\nEnter numbers to remove (e.g., '3' or '1,4,5'), or 'q' to quit:")
            try:
                selection = input("> ").strip()
                if selection.lower() == 'q':
                    return 0
                
                indices = []
                for part in selection.split(','):
                    part = part.strip()
                    if part.isdigit():
                        idx = int(part) - 1
                        if 0 <= idx < len(problems):
                            indices.append(idx)
                
                if not indices:
                    print("No valid selections.")
                    return 0
                
                # Remove in reverse order to maintain indices
                removed = 0
                for idx in sorted(indices, reverse=True):
                    pid = problems[idx].id
                    if problems.remove(pid):
                        removed += 1
                
                problems.save(path)
                print(f"Removed {removed} problem(s)")
                return 0
                
            except (EOFError, KeyboardInterrupt):
                print("\nCancelled.")
                return 0
        
        else:
            print("Either --id or --interactive is required for remove action.", file=sys.stderr)
            return 1
    
    return 0
