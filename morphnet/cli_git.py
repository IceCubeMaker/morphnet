"""CLI git sync commands for MorphNet."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from morphnet.sync import GitSync

__all__ = ["cmd_sync", "cmd_pull"]


def cmd_sync(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    if not run_dir.exists():
        print(f"Run directory not found: {run_dir}", file=sys.stderr)
        return 1
    sync = GitSync(args.repo, branch=args.branch)
    ok = sync.push_run(run_dir, run_dir.name, f"sync run {run_dir.name}")
    if ok:
        print(f"Synced {run_dir} to {args.repo}")
        return 0
    print(f"Failed to sync {run_dir} to {args.repo}", file=sys.stderr)
    return 1


def cmd_pull(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    sync = GitSync(args.repo, branch=args.branch)
    ok = sync.pull_run(out_dir, args.run)
    if ok:
        print(f"Pulled {args.run} into {out_dir}")
        print(f"continue with: python3 -m morphnet train --resume {out_dir}")
        return 0
    print(f"Failed to pull {args.run} from {args.repo}", file=sys.stderr)
    return 1
