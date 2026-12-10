"""Scoring functions for model outputs."""
from __future__ import annotations

import difflib

from morphnet.model import SolveResult
from morphnet.problems import Problem

__all__ = [
    "similarity",
    "speed_score",
    "compactness_score",
    "problem_reward",
    "model_score",
]


def similarity(out: str, target: str) -> float:
    """SequenceMatcher-based similarity in [0, 1]."""
    if out == target:
        return 1.0
    ratio = difflib.SequenceMatcher(None, out, target).ratio()
    if ratio < 0.0:
        return 0.0
    if ratio > 1.0:
        return 1.0
    return ratio


def speed_score(cost: int | float, ref: float = 80.0) -> float:
    """Decreasing score in (0, 1] based on cost."""
    return 1.0 / (1.0 + cost / ref)


def compactness_score(elements: int | float, ref: float = 60.0) -> float:
    """Decreasing score in (0, 1] based on element count.

    1.0 at 0 elements, 0.5 at ``ref`` elements.
    """
    return 1.0 / (1.0 + max(elements, 0) / ref)


def problem_reward(acc: float, threshold: float = 0.5) -> float:
    """Reward added to Problem.score when accuracy is above threshold."""
    if acc >= threshold:
        return acc ** 2
    return 0.0


def model_score(
    result: SolveResult,
    problem: Problem,
    *,
    elements: int,
    speed_ref: float = 80.0,
    size_ref: float = 60.0,
) -> float:
    """Per-problem score of a model result: speed × compactness × accuracy."""
    acc = similarity(result.output, problem.output)
    return (
        speed_score(result.cost, speed_ref)
        * compactness_score(elements, size_ref)
        * acc
    )
