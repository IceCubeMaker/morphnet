"""Persistence helpers (JSON, JSONL, atomic writes)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from morphnet.model import Network

__all__ = [
    "save_json",
    "load_json",
    "save_population",
    "load_population",
    "save_champions",
    "save_run",
]


def save_json(path: Path | str, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def load_json(path: Path | str) -> Any:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_population(path: Path | str, nets: list[Network]) -> None:
    save_json(path, [net.to_dict() for net in nets])


def load_population(path: Path | str) -> list[Network]:
    data = load_json(path)
    return [Network.from_dict(d) for d in data]


def save_champions(path: Path | str, registry) -> None:
    """Persist a ChampionRegistry (or any object with ``as_dict``)."""
    save_json(path, registry.as_dict())


def save_run(
    run_dir: Path | str,
    meta: dict[str, Any],
    best_nets: list[Network],
    problems: list[dict] | None = None,
    registry: Any | None = None,
    emergent: Any | None = None,
    config: Any | None = None,
) -> None:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "meta.json", meta)
    save_population(run_dir / "best.json", best_nets)
    if problems is not None:
        save_json(run_dir / "problems.json", problems)
    if registry is not None:
        save_champions(run_dir / "champions.json", registry)
    if emergent is not None:
        save_champions(run_dir / "emergent.json", emergent)
    if config is not None:
        save_json(run_dir / "config.json", config)
