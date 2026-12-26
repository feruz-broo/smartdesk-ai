"""Tests for the single query rewrite (Step 7c): fake search and LLM, no network, no cost."""

import pytest

from src import config
from src.answer import answer_question
from src.providers.base import ChatResult, ProviderError, Usage
from src.retrieval.rewrite import check_rewrite, find_evidence, is_weak
from src.tools.search_knowledge_base import SearchFilters, SearchResult
from tests.test_answer import make_hit

USAGE = Usage(prompt_tokens=100, completion_tokens=10, cost_usd=0.00004)


def result(query, score, cid="KB-VPN-001#000", mode="reranked"):
    hits = [] if score is None else [make_hit(1, cid).model_copy(update={"score": score})]
    return SearchResult(query=query, filters=SearchFilters(), namespace="dev", hits=hits, mode=mode)


class Fakes:
    """search() gives the prepared results in order; llm() gives the replies in order."""

    def __init__(self, found, replies=("account lockout",)):
        self.found, self.replies = list(found), list(replies)
        self.queries, self.prompts = [], []

    def search(self, query, *args, **kwargs):
        self.queries.append(query)
        return result(query, *self.found.pop(0))

    def llm(self, messages):
        self.prompts.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(text=reply, model="fake", usage=USAGE)

    def run(self, question="doesnt let me in again"):
        return find_evidence(question, self.search, self.llm)


def test_strong_evidence_is_not_rewritten():
    fakes = Fakes([(0.9,)])
    evidence = fakes.run()
    assert not evidence.weak and evidence.rewritten_query is None
    assert fakes.prompts == []  # no extra cost


def test_weak_evidence_gets_a_second_search_and_the_better_result_wins():
    fakes = Fakes([(0.01,), (0.8, "KB-PWD-005#000")])
    evidence = fakes.run()
    assert fakes.queries == ["doesnt let me in again", "account lockout"]
    assert evidence.result.citation_ids == ["KB-PWD-005#000"]
    assert not evidence.weak
    assert evidence.usage == USAGE


def test_worse_second_search_is_ignored():
    evidence = Fakes([(0.2,), (0.1, "KB-PWD-005#000")]).run()
    assert evidence.result.citation_ids == ["KB-VPN-001#000"]
    assert evidence.weak


def test_never_more_than_one_rewrite():
    fakes = Fakes([(0.01,), (0.02,), (0.03,)], replies=["one", "two", "three"])
    assert fakes.run().weak
    assert len(fakes.queries) == 2
    assert len(fakes.prompts) == 1


def test_llm_error_keeps_the_first_result():
    fakes = Fakes([(0.1,)], replies=[ProviderError("deepseek", "timeout")])
    evidence = fakes.run()
    assert evidence.weak and evidence.result.citation_ids == ["KB-VPN-001#000"]


def test_what_counts_as_weak():
    limit = config.EVIDENCE_MIN_SCORE
    assert is_weak(result("q", None))
    assert is_weak(result("q", limit - 0.01))
    assert not is_weak(result("q", limit))
    assert not is_weak(result("q", 0.016, mode="hybrid"))  # RRF scores are always small


@pytest.mark.parametrize(
    "question, reply, expected",
    [
        ("cant get in", '"account lockout"\n', "account lockout"),
        ("vpn-403 pls help", "VPN access denied", "VPN access denied VPN-403"),  # code put back
        ("vpn is broken", "VPN-502 gateway unavailable", None),  # invented code
        ("vpn help", "VPN help", None),  # nothing new
        ("vpn help", "", None),
        ("vpn help", "x" * (config.REWRITE_MAX_CHARS + 1), None),
    ],
)
def test_check_rewrite(question, reply, expected):
    assert check_rewrite(question, reply) == expected


def test_answer_uses_the_users_question_and_counts_both_calls():
    fakes = Fakes(
        [(0.01,), (0.8, "KB-PWD-005#000")], replies=["account lockout", "Wait [KB-PWD-005#000]."]
    )
    answer = answer_question("doesnt let me in again", search=fakes.search, llm=fakes.llm)
    assert answer.found and answer.citations == ["KB-PWD-005#000"]
    assert answer.question == "doesnt let me in again"
    assert "Question: doesnt let me in again" in fakes.prompts[1][1]["content"]
    assert answer.rewritten_query == "account lockout"
    assert answer.cost_usd == pytest.approx(2 * USAGE.cost_usd)
    assert answer.prompt_tokens == 200
