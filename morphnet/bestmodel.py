"""Pick the best-overall model from a run directory."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from morphnet.model import Network
from morphnet.problems import ProblemSet
from morphnet.scoring import model_score, similarity
from morphnet.store import load_json

__all__ = ["BestModel", "best_overall"]


@dataclass(frozen=True)
class BestModel:
    network: Network
    name: str
    mean_score: float
    mean_acc: float
    per_problem: list[tuple[str, float, float, int]]
    elements: int


def _struct_hash(net: Network) -> str:
    payload = json.dumps(net.to_dict(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(payload.encode()).hexdigest()


def _load_networks(run_dir: Path) -> list[Network]:
    seen: set[str] = set()
    nets: list[Network] = []

    def add(raw: Any) -> None:
        if not isinstance(raw, dict):
            return
        net = Network.from_dict(raw)
        h = _struct_hash(net)
        if h not in seen:
            seen.add(h)
            nets.append(net)

    best_path = run_dir / "best.json"
    if best_path.exists():
        for item in load_json(best_path):
            add(item)

    champs_path = run_dir / "champions.json"
    if champs_path.exists():
        data = load_json(champs_path)
        if isinstance(data, dict):
            for node in data.get("champions", {}).values():
                add(node.get("network"))
            for node in data.get("groups", {}).values():
                add(node.get("network"))

    return nets


def best_overall(run_dir: Path | str) -> BestModel:
    run_dir = Path(run_dir)
    candidates = _load_networks(run_dir)
    if not candidates:
        raise FileNotFoundError(f"no models in {run_dir}")

    probs = ProblemSet.load(run_dir / "problems.json")
    train = [p for p in probs if p.kind == "train"]
    problems = train if train else list(probs)
    if not problems:
        # No problems to evaluate on: fall back to the first candidate.
        net = candidates[0]
        return BestModel(
            network=net,
            name=net.name,
            mean_score=0.0,
            mean_acc=0.0,
            per_problem=[],
            elements=net.element_count(),
        )

    cfg: dict[str, Any] = {}
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        loaded = load_json(cfg_path)
        if isinstance(loaded, dict):
            cfg = loaded
    speed_ref = float(cfg.get("speed_ref", 80.0))
    size_ref = float(cfg.get("size_ref", 60.0))

    best: BestModel | None = None
    for net in candidates:
        elements = net.element_count()
        per_problem: list[tuple[str, float, float, int]] = []
        total_score = 0.0
        total_acc = 0.0
        for p in problems:
            result = net.solve(p.input)
            acc = similarity(result.output, p.output)
            score = model_score(
                result, p, elements=elements, speed_ref=speed_ref, size_ref=size_ref
            )
            per_problem.append((p.id, acc, score, result.cost))
            total_score += score
            total_acc += acc
        mean_score = total_score / len(problems)
        mean_acc = total_acc / len(problems)
        candidate = BestModel(
            network=net,
            name=net.name,
            mean_score=mean_score,
            mean_acc=mean_acc,
            per_problem=per_problem,
            elements=elements,
        )
        if best is None:
            best = candidate
            continue
        if (mean_score, mean_acc, -elements) > (
            best.mean_score,
            best.mean_acc,
            -best.elements,
        ):
            best = candidate
    if best is None:
        raise FileNotFoundError(f"no models in {run_dir}")
    return best
