"""Command-line entry point and argument parser for MorphNet."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from morphnet.cli_chat import cmd_chat
from morphnet.cli_commands import (
    cmd_champions,
    cmd_demo,
    cmd_emergent,
    cmd_eval,
    cmd_gen,
    cmd_problems,
    cmd_pull,
    cmd_solve,
    cmd_sync,
    cmd_train,
)
from morphnet.throttle import Throttle
from morphnet.worker import Worker

__all__ = ["main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="morphnet", description="Evolve string-rewriting networks.")
    sub = parser.add_subparsers(dest="command", required=False)

    demo = sub.add_parser("demo", help="Run a small smoke-test evolution.")
    demo.set_defaults(func=cmd_demo)

    gen = sub.add_parser("gen", help="Generate a problem set.")
    src = gen.add_mutually_exclusive_group(required=True)
    src.add_argument("--module", default=None, help="Python generator module.")
    src.add_argument("--random", type=int, default=None, metavar="N", help="Generate N random pairs.")
    gen.add_argument("--out", default="problems.jsonl", help="Output JSONL path.")
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--count", type=int, default=None, help="Passed to the generator.")
    gen.add_argument("--append", action="store_true", help="Append to the output file.")
    gen.add_argument("--print", action="store_true", help="Echo JSONL to stdout.")
    gen.add_argument("--alphabet", default="abcdefghijklmnopqrstuvwxyz0123456789 ")
    gen.add_argument("--min-in", type=int, default=1)
    gen.add_argument("--max-in", type=int, default=5)
    gen.add_argument("--min-out", type=int, default=1)
    gen.add_argument("--max-out", type=int, default=5)
    gen.set_defaults(func=cmd_gen)

    train = sub.add_parser("train", help="Train on a problem set.")
    train.add_argument("--config", default=None, help="JSON config file.")
    train.add_argument("--problems", default=None, help="Problem set JSONL, JSON array, or .py generator (default: examples/problems.jsonl).")
    train.add_argument("--population", type=int, default=None)
    train.add_argument("--generations", type=int, default=None)
    train.add_argument("--max-iters", type=int, default=None)
    train.add_argument("--seed", type=int, default=None)
    train.add_argument("--out", default=None, help="Output directory.")
    train.add_argument("--resume", default=None, metavar="DIR", help="Resume a previous run from DIR (implies --out DIR).")
    train.add_argument("--plain", action="store_true", help="Force plain text output.")
    train.add_argument("--no-tui", action="store_true", help="Disable curses TUI.")
    train.add_argument("--no-resume", action="store_true", help="Do not load existing champions.")
    train.add_argument("--force", action="store_true", help="Resume even if the run is done or problems differ.")
    train.add_argument("--champions", default=None, help="Path to champions file (default: <out>/champions.json).")
    train.add_argument("--inject-prob", type=float, default=None)
    train.add_argument("--mutation-rate", type=float, default=None)
    train.add_argument("--mutants-per-elite", type=int, default=None)
    train.add_argument("--speed-ref", type=float, default=None)
    train.add_argument("--alphabet", default=None)
    train.add_argument(
        "--speed",
        type=float,
        default=None,
        help=f"Training speed ratio in [{Throttle.MIN_RATE}, {Throttle.MAX_RATE}].",
    )
    emergent_group = train.add_mutually_exclusive_group()
    emergent_group.add_argument(
        "--emergent",
        action="store_true",
        dest="emergent",
        default=None,
        help="Enable emergent-problem discovery.",
    )
    emergent_group.add_argument(
        "--no-emergent",
        action="store_false",
        dest="emergent",
        default=None,
        help="Disable emergent-problem discovery.",
    )
    train.add_argument("--emergent-rate", type=float, default=None, help="Emergent observation sample rate.")
    train.add_argument("--emergent-usage-weight", type=float, default=None, help="Weight for emergent-node usage scoring.")
    train.add_argument("--sync-repo", default=None, help="Git repo URL or path to mirror runs into.")
    train.add_argument("--sync-branch", default=None, help="Git branch for sync (default: main).")
    train.add_argument("--sync-every", type=int, default=None, help="Sync every N generations (0 to disable).")
    train.add_argument("--no-sync", action="store_true", help="Disable git sync even if configured.")
    train.set_defaults(func=cmd_train)

    eval_ = sub.add_parser("eval", help="Evaluate a saved model.")
    eval_.add_argument("--model", required=True)
    eval_.add_argument("--problems", required=True)
    eval_.add_argument("--champions", default=None, help="Optional champions file to compare against.")
    eval_.add_argument("--json", action="store_true")
    eval_.set_defaults(func=cmd_eval)

    champions = sub.add_parser("champions", help="Show saved champions.")
    src = champions.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", default=None, help="Run directory containing champions.json.")
    src.add_argument("--file", default=None, help="Direct path to champions.json.")
    champions.add_argument("--json", action="store_true", help="Output raw JSON.")
    champions.set_defaults(func=cmd_champions)

    emergent = sub.add_parser("emergent", help="Show emergent problems.")
    src = emergent.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", default=None, help="Run directory containing emergent.json.")
    src.add_argument("--file", default=None, help="Direct path to emergent.json.")
    emergent.add_argument("--json", action="store_true", help="Output raw JSON.")
    emergent.set_defaults(func=cmd_emergent)

    solve = sub.add_parser("solve", help="Run a saved model on one input.")
    solve.add_argument("--model", required=True)
    solve.add_argument("--input", required=True)
    solve.add_argument("--max-iters", type=int, default=None)
    solve.add_argument("--json", action="store_true")
    solve.set_defaults(func=cmd_solve)

    problems = sub.add_parser("problems", help="Manage problem datasets.")
    problems.add_argument("action", choices=["list", "remove"], help="Action to perform.")
    problems.add_argument("file", help="Problem dataset file (JSONL or JSON array).")
    problems.add_argument("--id", default=None, help="Problem ID to remove (for remove action).")
    problems.add_argument("--interactive", action="store_true", help="Interactive selection (for remove action).")
    problems.add_argument("--json", action="store_true", help="Output as JSON (for list action).")
    problems.set_defaults(func=cmd_problems)

    sync = sub.add_parser("sync", help="Push a run directory to a git remote.")
    sync.add_argument("--run", required=True, help="Run directory to push.")
    sync.add_argument("--repo", required=True, help="Git repo URL or local path.")
    sync.add_argument("--branch", default="main", help="Git branch.")
    sync.set_defaults(func=cmd_sync)

    pull = sub.add_parser("pull", help="Pull a run from a git remote.")
    pull.add_argument("--repo", required=True, help="Git repo URL or local path.")
    pull.add_argument("--run", required=True, help="Run name to pull.")
    pull.add_argument("--out", required=True, help="Destination directory.")
    pull.add_argument("--branch", default="main", help="Git branch.")
    pull.set_defaults(func=cmd_pull)

    worker = sub.add_parser("worker", help="Run a client training worker.")
    worker.add_argument("--server", required=True, help="Server URL.")
    worker.add_argument("--token", default=None, help="API token.")
    worker.add_argument("--workdir", default=str(Path.home() / ".cache" / "morphnet" / "worker"), help="Worker working directory.")
    worker.add_argument("--poll", type=float, default=5.0, help="Polling interval in seconds.")
    worker.add_argument("--once", action="store_true", help="Process one job then exit.")
    worker.set_defaults(func=cmd_worker)

    chat = sub.add_parser("chat", help="Chat with the best-overall model of a run.")
    chat.add_argument("--run", required=True, help="Run directory.")
    chat.add_argument("--max-iters", type=int, default=None, help="Override max feedback loops.")
    chat.add_argument("--json", action="store_true", help="Output one JSON object per line.")
    chat.add_argument("--no-trace", action="store_true", help="Do not print the step trace.")
    chat.set_defaults(func=cmd_chat)

    return parser


def cmd_worker(args: argparse.Namespace) -> int:
    w = Worker(server=args.server, token=args.token, workdir=Path(args.workdir), poll=args.poll, once=args.once)
    w.loop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code != 0 else 0

    # If no command, launch shell TUI
    if args.command is None:
        from morphnet.shell import launch_shell
        return launch_shell()

    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"File not found: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(
            "\ninterrupted — saved to DIR; continue with: "
            "python3 -m morphnet train --resume DIR",
            file=sys.stderr,
        )
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
