"""Tests for the weight choice rule in scripts/tune_hybrid.py (no network)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from tune_hybrid import choose


def result(recall, mrr):
    return {"recall@5": recall, "mrr@10": mrr}


def test_best_scores_win():
    assert choose({(1.0, 1.0): result(0.8, 0.9), (1.0, 0.5): result(0.9, 0.5)}) == (1.0, 0.5)


def test_tie_keeps_the_default():
    assert choose({(1.0, 0.5): result(1, 1), (1.0, 1.0): result(1, 1)}) == (1.0, 1.0)


def test_tie_without_default_takes_the_closest():
    results = {
        (1.0, 0.0): result(1, 1),
        (1.0, 0.5): result(1, 1),
        (1.0, 1.0): result(1, 0.8),
    }
    assert choose(results) == (1.0, 0.5)
