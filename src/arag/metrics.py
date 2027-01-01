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


def summarize_generation(rows: List[dict]) -> dict:
    """Per-setting summary of run_generation.py rows.

    gold_alarm is computed on answerable questions only (those with a gold passage), the same
    ones for every setting. It is None when there are none.
    """
    n = len(rows)
    answerable = [r for r in rows if r["gold"]]
    labelled = [r["human_label"].strip() for r in rows if r["human_label"].strip()]
    return {
        "n": n,
        "abstain": 100 * sum(int(r["abstained"]) for r in rows) / n,
        "gold_n": len(answerable),
        "gold_alarm": 100 * sum(bool(r["numbers_not_in_gold"]) for r in answerable) / len(answerable)
        if answerable else None,
        "labelled": len(labelled),
        "correct": 100 * labelled.count("correct") / len(labelled) if labelled else None,
    }
