"""Retrieval metrics. `ranked` is a list of passage ids (best first); `gold` is a set of ids."""
from typing import List, Sequence, Set


def recall_at_k(ranked: Sequence[str], gold: Set[str], k: int) -> float:
    return 1.0 if gold & set(ranked[:k]) else 0.0


def reciprocal_rank(ranked: Sequence[str], gold: Set[str]) -> float:
    for i, pid in enumerate(ranked, 1):
        if pid in gold:
            return 1.0 / i
    return 0.0


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0
