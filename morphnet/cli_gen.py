"""CLI problem-generation command for MorphNet."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from morphnet.generators import (
    RandomGenerator,
    dedupe,
    load_generator,
    save_problems,
)

__all__ = ["cmd_gen"]


def cmd_gen(args: argparse.Namespace) -> int:
    try:
        if args.module:
            generator = load_generator(args.module)
        else:
            generator = RandomGenerator(
                count=args.random,
                alphabet=args.alphabet,
                min_in=args.min_in,
                max_in=args.max_in,
                min_out=args.min_out,
                max_out=args.max_out,
                prefix="r",
            )
        built = generator.build(args.seed, args.count)
        deduped = dedupe(built)
        written = save_problems(args.out, deduped, append=args.append)
        dropped = len(built) - len(deduped)
        if args.print:
            for p in deduped:
                print(json.dumps(p.to_dict(), ensure_ascii=False))
        print(f"wrote {written} problems to {args.out} ({dropped} duplicates dropped)")
        return 0
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
