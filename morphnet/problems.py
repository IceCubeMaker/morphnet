"""Problem and ProblemSet definitions."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

__all__ = ["Problem", "ProblemSet", "problem_id"]


def problem_id(input: str, output: str) -> str:
    """Stable short id derived from an (input, output) pair."""
    digest = hashlib.sha1((input + "\0" + output).encode()).hexdigest()[:8]
    return f"p-{digest}"


@dataclass
class Problem:
    """One input/output task with tracking statistics."""

    id: str
    input: str
    output: str
    score: float = 0.0
    best_acc: float = 0.0
    evals: int = 0
    kind: str = "train"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "input": self.input,
            "output": self.output,
            "score": self.score,
            "best_acc": self.best_acc,
            "evals": self.evals,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Problem":
        input_s = str(d["input"])
        output_s = str(d["output"])
        id_ = d.get("id")
        if not id_:
            id_ = problem_id(input_s, output_s)
        return cls(
            id=str(id_),
            input=input_s,
            output=output_s,
            score=float(d.get("score", 0.0)),
            best_acc=float(d.get("best_acc", 0.0)),
            evals=int(d.get("evals", 0)),
            kind=str(d.get("kind", "train")),
        )


@dataclass
class ProblemSet:
    """A collection of problems that can be loaded/saved as JSONL.

    A problem's identity is its ``id``.  Duplicate inputs, duplicate outputs,
    or duplicate (input, output) pairs are all allowed by design; only the
    ``id`` must be unique within a set.  When ids collide during loading or
    ``add()``, the second and later problems are renamed with ``-2``, ``-3``,
    ... suffixes so no row is dropped.
    """

    problems: list[Problem] = field(default_factory=list)

    def __iter__(self) -> Iterable[Problem]:
        return iter(self.problems)

    def __len__(self) -> int:
        return len(self.problems)

    def __getitem__(self, idx: int) -> Problem:
        return self.problems[idx]

    @classmethod
    def load(cls, path: Path | str) -> "ProblemSet":
        path = Path(path)
        ps = cls()
        if not path.exists():
            return ps
        text = path.read_text(encoding="utf-8")
        stripped = text.lstrip()
        if stripped.startswith("["):
            # JSON array format.
            for obj in json.loads(text):
                ps.add(Problem.from_dict(obj))
            return ps
        # JSONL format.
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ps.add(Problem.from_dict(obj))
        return ps

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for p in self.problems:
                f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
        tmp.replace(path)

    def dump_list(self) -> list[dict]:
        """Return this problem set as a JSON-serializable list of dicts."""
        return [p.to_dict() for p in self.problems]

    def add(self, problem: Problem) -> Problem:
        """Add ``problem`` to the set, suffixing its id if necessary.

        Returns the problem (possibly with a new id).
        """
        base_id = problem.id
        new_id = base_id
        counter = 1
        existing = {p.id for p in self.problems}
        while new_id in existing:
            counter += 1
            new_id = f"{base_id}-{counter}"
        problem.id = new_id
        self.problems.append(problem)
        return problem

    def best_acc_map(self) -> dict[str, float]:
        return {p.id: p.best_acc for p in self.problems}

    def remove(self, problem_id: str) -> bool:
        """Remove a problem by id. Returns True if found and removed."""
        for i, p in enumerate(self.problems):
            if p.id == problem_id:
                self.problems.pop(i)
                return True
        return False

    def bump(self, problem: Problem, accuracy: float) -> None:
        """Update a problem's tracking stats after one evaluation."""
        problem.evals += 1
        if accuracy > problem.best_acc:
            problem.best_acc = accuracy
        threshold = 0.5
        if accuracy >= threshold:
            problem.score += accuracy ** 2
