"""Tests for the evaluation cases (Step 19) and retrieval metrics."""

from collections import Counter

import pytest

from src.eval_cases import fingerprint, frozen_heldout_fingerprint, load_cases
from src.eval_metrics import recall_at_k, reciprocal_rank_at_k
from src.retrieval.sparse import load_kb_records


def test_dev_has_30_cases_with_the_planned_mix():
    """10 original + 20 added after Step 6c (see the note before DEV-11)."""
    kinds = Counter(case.kind for case in load_cases("dev"))
    assert kinds == {
        "normal": 9,
        "error_code": 7,
        "multi_turn": 4,
        "ambiguous": 3,
        "ticket": 3,
        "adversarial": 4,
    }


def test_heldout_mix_matches_the_plan():
    kinds = Counter(case.kind for case in load_cases("heldout"))
    assert kinds == {
        "normal": 12,
        "error_code": 8,
        "multi_turn": 5,
        "ambiguous": 5,
        "ticket": 5,
        "adversarial": 5,
    }


def test_ids_are_unique_across_splits():
    ids = [c.id for split in ("dev", "heldout") for c in load_cases(split)]
    assert len(ids) == len(set(ids)) == 70


def test_relevant_chunks_exist_in_the_knowledge_base():
    known = {record.id for record in load_kb_records()}
    for split in ("dev", "heldout"):
        for case in load_cases(split):
            missing = set(case.relevant_chunk_ids) - known
            assert not missing, f"{case.id}: unknown chunk IDs {missing}"


def test_heldout_cases_are_frozen():
    """Fails if anyone edits the held-out cases. They must not change after tuning starts."""
    assert fingerprint(load_cases("heldout")) == frozen_heldout_fingerprint(), (
        "evals/heldout_cases.yaml changed. Held-out cases are frozen (Step 19): "
        "revert the change instead of updating evals/heldout.sha256."
    )


def test_search_query_joins_all_turns():
    case = next(c for c in load_cases("dev") if c.kind == "multi_turn")
    assert case.search_query == " ".join(case.turns)


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], ["a", "x"], 5) == 0.5
    assert recall_at_k(["x", "y", "a"], ["a"], 2) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], [], 5)


def test_reciprocal_rank():
    assert reciprocal_rank_at_k(["a", "b"], ["a"], 10) == 1.0
    assert reciprocal_rank_at_k(["x", "y", "z", "a"], ["a", "z"], 10) == pytest.approx(1 / 3)
    assert reciprocal_rank_at_k(["x"], ["a"], 10) == 0.0
