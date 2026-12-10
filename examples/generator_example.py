"""Example MorphNet generator program.

Demonstrates the generator API: a custom ProblemGenerator subclass and a
module-level ``generate(rng, count=None)`` function that mixes deterministic
transforms with random pairs.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

# Allow running this script directly from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from morphnet.generators import (
    ProblemGenerator,
    TransformGenerator,
    dedupe,
    load_generator,
    make,
    random_pairs,
    save_problems,
)

ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def caesar(s: str, shift: int = 1) -> str:
    out = []
    for ch in s:
        if ch in ALPHABET:
            idx = ALPHABET.index(ch)
            out.append(ALPHABET[(idx + shift) % len(ALPHABET)])
        else:
            out.append(ch)
    return "".join(out)


class CaesarGenerator(ProblemGenerator):
    """Yield a few fixed Caesar-shift problems."""

    prefix = "caesar"

    def __init__(self, inputs: list[str] | None = None, shift: int = 1):
        self.inputs = inputs if inputs is not None else ["abc", "xyz", "hello"]
        self.shift = shift

    def generate(self, rng: random.Random, count: int | None = None):
        for inp in self.inputs:
            yield make(inp, caesar(inp, self.shift), prefix=self.prefix)


def reverse(s: str) -> str:
    return s[::-1]


def generate(rng: random.Random, count: int | None = None):
    """Mix reverse transforms with random pairs, totalling ``count`` items."""
    inputs = ["abc", "hello", "test"]
    deterministic = TransformGenerator(reverse, inputs, prefix="rev")
    base = list(deterministic.generate(rng))
    remaining = (count or 5) - len(base)
    if remaining > 0:
        rnd = random_pairs(rng, remaining, min_in=2, max_in=4, min_out=2, max_out=4)
        return base + list(rnd)
    return base


if __name__ == "__main__":
    problems = load_generator(__file__).build(seed=7)
    written = save_problems("examples/generated.jsonl", dedupe(list(problems)))
    print(f"wrote {written} problems to examples/generated.jsonl")
