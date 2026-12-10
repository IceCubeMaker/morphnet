"""Generator API for creating problem sets programmatically.

Usage example:

    from morphnet.generators import make, from_transform, ProblemGenerator, save_problems

    class ReverseGenerator(ProblemGenerator):
        def generate(self, rng, count=None):
            for s in ["abc", "hello", "test"]:
                yield make(s, s[::-1])

    save_problems("problems.jsonl", ReverseGenerator().build(seed=1))
"""
from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from morphnet.problems import Problem, ProblemSet, problem_id

__all__ = [
    "make",
    "from_pairs",
    "from_transform",
    "from_cartesian",
    "random_pairs",
    "ProblemGenerator",
    "PairsGenerator",
    "TransformGenerator",
    "RandomGenerator",
    "collect",
    "dedupe",
    "save_problems",
    "load_generator",
    "generate_from_file",
]


class ProblemGenerator:
    """Base class for problem generators."""

    prefix: str = "gen"

    def generate(self, rng: random.Random, count: int | None = None) -> Iterable[Problem]:
        raise NotImplementedError

    def build(self, seed: int = 0, count: int | None = None) -> ProblemSet:
        return ProblemSet(collect(self.generate(random.Random(seed), count)))


class PairsGenerator(ProblemGenerator):
    """Generate problems from fixed (input, output) pairs."""

    def __init__(self, pairs: Iterable[tuple[str, str]], *, prefix: str = "pairs"):
        self.pairs = list(pairs)
        self.prefix = prefix

    def generate(self, rng: random.Random, count: int | None = None) -> Iterable[Problem]:
        return from_pairs(self.pairs, prefix=self.prefix)


class TransformGenerator(ProblemGenerator):
    """Generate problems by applying a function to a list of inputs."""

    def __init__(
        self,
        fn: Callable[[str], str],
        inputs: Iterable[str],
        *,
        prefix: str = "trans",
    ):
        self.fn = fn
        self.inputs = list(inputs)
        self.prefix = prefix

    def generate(self, rng: random.Random, count: int | None = None) -> Iterable[Problem]:
        return from_transform(self.fn, self.inputs, prefix=self.prefix)


class RandomGenerator(ProblemGenerator):
    """Generate random input/output pairs."""

    def __init__(self, *, count: int = 0, prefix: str = "r", **kwargs):
        self.count = count
        self.prefix = prefix
        self.kwargs = kwargs

    def generate(self, rng: random.Random, count: int | None = None) -> Iterable[Problem]:
        n = count if count is not None else self.count
        return random_pairs(rng, n, prefix=self.prefix, **self.kwargs)


@dataclass
class _CallableGenerator(ProblemGenerator):
    """Adapter for a user-defined generate(rng, count) callable."""

    fn: Callable[[random.Random, int | None], Iterable]

    def generate(self, rng: random.Random, count: int | None = None) -> Iterable[Problem]:
        return collect(self.fn(rng, count))


@dataclass
class _IterableGenerator(ProblemGenerator):
    """Adapter for a user-defined PROBLEMS iterable."""

    items: Iterable

    def generate(self, rng: random.Random, count: int | None = None) -> Iterable[Problem]:
        return collect(self.items)


def make(input: str, output: str, *, id: str | None = None, prefix: str = "p") -> Problem:
    """Build a Problem with zeroed stats and an optional deterministic id."""
    input_s = str(input)
    output_s = str(output)
    if id is None:
        id = problem_id(input_s, output_s).replace("p-", f"{prefix}-", 1)
    return Problem(id=id, input=input_s, output=output_s)


def from_pairs(
    pairs: Iterable[tuple[str, str]], *, prefix: str = "p"
) -> list[Problem]:
    """Build Problems from length-2 tuples/lists."""
    result: list[Problem] = []
    for item in pairs:
        try:
            a, b = item
        except Exception as exc:
            raise ValueError(
                f"each pair must be a sequence of length 2, got {item!r}"
            ) from exc
        result.append(make(a, b, prefix=prefix))
    return result


def from_transform(
    fn: Callable[[str], str],
    inputs: Iterable[str],
    *,
    prefix: str = "t",
) -> list[Problem]:
    """Apply ``fn`` to each input to build Problems."""
    result: list[Problem] = []
    for inp in inputs:
        try:
            out = fn(inp)
        except Exception as exc:
            raise ValueError(f"transform failed on {inp!r}: {exc}") from exc
        result.append(make(inp, out, prefix=prefix))
    return result


def from_cartesian(
    inputs: Iterable[str],
    outputs: Iterable[str],
    *,
    prefix: str = "c",
) -> list[Problem]:
    """Build one Problem for every (input, output) combination."""
    result: list[Problem] = []
    for inp in inputs:
        for out in outputs:
            result.append(make(inp, out, prefix=prefix))
    return result


def random_pairs(
    rng: random.Random,
    count: int,
    *,
    alphabet: str = "abcdefghijklmnopqrstuvwxyz0123456789 ",
    min_in: int = 1,
    max_in: int = 5,
    min_out: int = 1,
    max_out: int = 5,
    unique_inputs: bool = True,
    prefix: str = "r",
) -> list[Problem]:
    """Generate random input/output string pairs."""
    if count <= 0:
        return []
    seen: set[str] = set()
    result: list[Problem] = []
    attempts = 0
    max_attempts = 50 * count
    unique = unique_inputs

    def _rand_str(length: int) -> str:
        return "".join(rng.choice(alphabet) for _ in range(length))

    while len(result) < count:
        in_len = rng.randint(min_in, max_in)
        out_len = rng.randint(min_out, max_out)
        inp = _rand_str(in_len)
        if unique and inp in seen:
            attempts += 1
            if attempts >= max_attempts:
                unique = False
            continue
        if unique:
            seen.add(inp)
            attempts = 0
        out = _rand_str(out_len)
        result.append(make(inp, out, prefix=prefix))
    return result


def collect(items: Iterable) -> list[Problem]:
    """Normalize a mixed stream of Problems, dicts, or 2-tuples."""
    result: list[Problem] = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, Problem):
            result.append(item)
        elif isinstance(item, dict):
            try:
                result.append(Problem.from_dict(item))
            except (KeyError, TypeError) as exc:
                key = exc.args[0] if exc.args else None
                raise ValueError(
                    f"invalid problem dict {item!r}: missing key {key!r}"
                ) from exc
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            result.append(make(item[0], item[1]))
        else:
            raise TypeError(f"cannot convert {item!r} to Problem")
    return result


def dedupe(problems: Iterable[Problem]) -> list[Problem]:
    """Drop duplicate (input, output) pairs and guarantee unique ids."""
    seen_pairs: set[tuple[str, str]] = set()
    seen_ids: set[str] = set()
    result: list[Problem] = []
    for p in collect(problems):
        key = (p.input, p.output)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        base_id = p.id
        new_id = base_id
        counter = 1
        while new_id in seen_ids:
            counter += 1
            new_id = f"{base_id}-{counter}"
        p.id = new_id
        seen_ids.add(new_id)
        result.append(p)
    return result


def save_problems(
    path: Path | str,
    problems: Iterable,
    *,
    append: bool = False,
) -> int:
    """Write problems to a JSONL file. Atomic when not appending."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    if append:
        with path.open("a", encoding="utf-8") as f:
            for p in collect(problems):
                f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
                written += 1
    else:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for p in collect(problems):
                f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
                written += 1
        os.replace(tmp, path)
    return written


def load_generator(path: Path | str) -> ProblemGenerator:
    """Import a user Python file and return a ProblemGenerator."""
    path = Path(path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"could not import generator {path}: spec not found")
    module = importlib.util.module_from_spec(spec)
    parent = str(path.resolve().parent)
    added = parent not in sys.path
    if added:
        sys.path.insert(0, parent)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise ValueError(f"could not import generator {path}: {exc}") from exc
    finally:
        if added:
            try:
                sys.path.remove(parent)
            except ValueError:
                pass

    if hasattr(module, "GENERATOR"):
        obj = module.GENERATOR
        if isinstance(obj, ProblemGenerator):
            return obj
        if callable(obj):
            return _CallableGenerator(obj)
    if hasattr(module, "generate") and callable(module.generate):
        return _CallableGenerator(module.generate)
    if hasattr(module, "PROBLEMS"):
        return _IterableGenerator(module.PROBLEMS)

    raise ValueError(
        f"generator {path} must define one of: "
        "GENERATOR (ProblemGenerator or callable), "
        "generate(rng, count=None) function, or "
        "PROBLEMS iterable"
    )


def generate_from_file(
    path: Path | str,
    out: Path | str,
    *,
    seed: int = 0,
    count: int | None = None,
    append: bool = False,
) -> int:
    """Load a generator, build a ProblemSet, dedupe, and save it."""
    generator = load_generator(path)
    built = generator.build(seed, count)
    deduped = dedupe(built)
    return save_problems(out, deduped, append=append)
