"""An older document is given to the LLM together with the current policy. Real data/kb, no network."""

import pytest

from src.retrieval.policies import current_policies, with_current_policy
from src.tools.search_knowledge_base import search_knowledge_base_sparse


def hits_of(*doc_ids):
    return [
        search_knowledge_base_sparse("company password account vpn device", {"doc_id": d}, 1).hits[
            0
        ]
        for d in doc_ids
    ]


def test_policies_are_the_documents_that_replaced_something():
    ids = {policy["doc_id"] for policy in current_policies()}
    assert ids == {"KB-VPN-005", "KB-EMAIL-006", "KB-PWD-002", "KB-SW-006"}


def test_older_faq_brings_the_policy_with_the_right_number():
    hits = with_current_policy(hits_of("KB-PWD-005"))
    assert [hit.doc_id for hit in hits] == ["KB-PWD-005", "KB-PWD-002"]
    assert "15 minutes" in hits[0].text and "locked for **30 minutes**" in hits[1].text
    assert [hit.rank for hit in hits][1] == 2


@pytest.mark.parametrize(
    "doc_ids",
    [
        ["KB-VPN-002"],  # newer than the policy
        ["KB-PWD-005", "KB-PWD-002"],  # the policy is already there
        ["KB-WIFI-004"],  # no policy was replaced in this category
        [],
    ],
)
def test_nothing_is_added_when_not_needed(doc_ids):
    hits = hits_of(*doc_ids)
    assert with_current_policy(hits) == hits


def test_two_policies_fit_into_six_chunks():
    older = hits_of("KB-EMAIL-001", "KB-PWD-005", "KB-VPN-003")
    hits = [
        hit.model_copy(update={"rank": rank})
        for rank, hit in enumerate(older + hits_of("KB-WIFI-004", "KB-WIFI-003"), start=1)
    ]
    ids = [hit.doc_id for hit in with_current_policy(hits)]
    # The policies of the two best older documents; the last search result made room.
    assert ids == [h.doc_id for h in hits[:4]] + ["KB-EMAIL-006", "KB-PWD-002"]
