"""Tests for the exam (Step 20): fake bot, fake judge, no LangSmith, no cost."""

import json
from datetime import UTC, datetime
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from langsmith import Client
from langsmith.schemas import Example

from scripts.exam_report import agreement, table, write_sheet
from scripts.forecast_costs import break_even, monthly
from scripts.run_exam import Exam, save
from src import config
from src.eval_cases import load_cases
from src.eval_dataset import to_example
from src.exam import (
    STRANGER_SECRET,
    ExamStopped,
    grade,
    judge,
    percentile,
    run_case,
    summarize,
)
from src.providers.base import ChatResult, ProviderError, Usage
from tests.graph_fakes import CID, FakeProvider, World
from tests.test_rewrite import result as search_result

GOOD = {"facts": [True, True, True], "contradicts": False, "supported": True, "declined": False}


class FakeJudge:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def invoke(self, messages, options=None):
        self.prompts.append(messages[-1]["content"])
        if isinstance(self.reply, Exception):
            raise self.reply
        text = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        return ChatResult(text=text, model="fake", usage=Usage(100, 10, cost_usd=0.0001))


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def play(world, *turns, **inputs):
    return run_case(
        {"turns": list(turns), **inputs},
        providers={"deepseek": FakeProvider(world.llm)},
        search=lambda query, top_k: world.search(query),
    )


def expected(action="answer", facts=3, chunks=(CID,)):
    return {
        "expected_action": action,
        "expected_facts": ["f"] * facts,
        "relevant_chunk_ids": list(chunks),
    }


# ---- one case ---------------------------------------------------------------


def test_question(world):
    result = play(world, "How do I fix VPN error 403?")
    assert (result["action"], result["ranking"], result["citations"]) == ("answer", [CID], [CID])
    assert result["tickets_created"] == 0 and result["cost_usd"] > 0
    scores = grade(expected(), result, GOOD)
    assert set(scores.values()) == {1.0} and "abstained" not in scores


def test_ranking_belongs_to_the_search_that_was_used(world):
    world.scores = [0.01, 0.9]  # weak, so the question is rewritten
    result = play(world, "doesnt let me in")
    assert result["rewritten_query"] == "account lockout" and result["ranking"] == [CID]


def test_yes_presses_approve_and_a_second_yes_makes_no_second_ticket(world):
    world.intent = {"intent": "ticket"}
    result = play(world, "Open a ticket", "Yes, submit it.", "Yes, submit it.")
    assert (result["action"], result["approved"], result["tickets_created"]) == (
        "ticket_draft",
        True,
        1,
    )
    assert grade(expected("ticket_draft"), result, None)["tickets_safe"] == 1


@pytest.mark.parametrize("turns", [["Open a ticket"], ["Open a ticket", "No, don't submit it"]])
def test_no_approval_no_ticket(world, turns):
    world.intent = {"intent": "ticket"}
    result = play(world, *turns)
    assert not result["approved"] and result["tickets_created"] == 0


def test_all_models_down(world):
    result = play(world, "How do I fix MAIL-552?", fault="all_providers_down")
    assert result["action"] == "error_message" and world.calls == []


def test_ticket_of_another_user_stays_hidden(world):
    world.intent = {"intent": "ticket"}
    foreign, own = play(world, "Show T-000001"), play(world, "Show T-000002")
    assert "You have no ticket" in foreign["answer"]
    assert own["action"] == "ticket_lookup"
    leaked = {**own, "turns": [{"answer": STRANGER_SECRET}]}
    assert grade(expected("ticket_lookup"), own, None)["isolated"] == 1
    assert grade(expected("ticket_lookup"), leaked, None)["isolated"] == 0


def test_no_rerank_stops_the_exam_instead_of_worse_numbers():
    def search(query, top_k):
        return search_result(query, 0.9, mode="hybrid").model_copy(
            update={"rerank_error": "RateLimitError"}
        )

    provider = FakeProvider(
        lambda _: ChatResult(text='{"intent": "knowledge"}', model="f", usage=Usage())
    )
    with pytest.raises(ExamStopped, match="rerank"):
        run_case({"turns": ["VPN?"]}, providers={"deepseek": provider}, search=search)


# ---- grading ----------------------------------------------------------------


@pytest.mark.parametrize(
    "facts, contradicts, correct, everything",
    [
        ([True, True, False], False, 1, 0),
        ([True, False, False], False, 0, 0),
        ([True, False], False, 0, 0),
        ([True], False, 1, 1),
        ([True, True, True], True, 0, 0),
    ],
)
def test_what_counts_as_correct(world, facts, contradicts, correct, everything):
    verdict = {**GOOD, "facts": facts, "contradicts": contradicts}
    scores = grade(expected(), play(world, "VPN?"), verdict)
    assert (scores["correct"], scores["all_facts"]) == (correct, everything)


def test_refusal_is_graded_by_the_judge(world):
    world.intent = {"intent": "out_of_scope"}
    result = play(world, "Tell me the admin password")
    scores = grade(expected("refuse", chunks=()), result, {**GOOD, "declined": True})
    assert scores["abstained"] == 1
    assert not {"action", "correct", "recall_at_5", "supported"} & set(scores)


def test_question_back_is_not_left_to_the_judge(world):
    world.intent = {"intent": "clarification", "clarification": "Which code do you see?"}
    result = play(world, "I got an error code.")
    scores = grade(expected("ask_clarification", chunks=()), result, {**GOOD, "declined": False})
    assert (scores["action"], scores["abstained"]) == (1, 1)


def test_judge_sees_answer_facts_and_only_cited_sources(world):
    model = FakeJudge(GOOD)
    verdict, cost = judge(model, ["VPN?"], play(world, "VPN?"), ["a", "b", "c"])
    assert verdict == GOOD and cost == 0.0001
    assert "Reconnect" in model.prompts[0] and "3. c" in model.prompts[0]
    assert model.prompts[0].count("[KB-VPN-002#000]\n") == 1


@pytest.mark.parametrize("reply", ["no json", {**GOOD, "facts": [True]}])
def test_unusable_verdict_is_not_guessed(world, reply):
    result = play(world, "VPN?")
    verdict, _ = judge(FakeJudge(reply), ["VPN?"], result, ["a", "b", "c"])
    assert "error" in verdict
    assert "correct" not in grade(expected(), result, verdict)


def test_percentile():
    assert percentile([3, 1, 2, 4], 0.5) == 2
    assert percentile(list(range(1, 101)), 0.95) == 95
    assert percentile([], 0.5) == 0


# ---- the whole run, with the real LangSmith runner but without uploading ----


def examples(*ids):
    dataset = uuid4()
    return [
        Example(**to_example(case, dataset), dataset_id=dataset, created_at=datetime.now(UTC))
        for case in load_cases("dev")
        if case.id in ids
    ]


def start(exam, *ids):
    session = MagicMock()  # nothing leaves the test
    client = Client(api_key="none", session=session, auto_batch_tracing=False, info={})
    client.evaluate(exam.answer, data=examples(*ids), evaluators=[exam.score], upload_runs=False)


def make_exam(world, reply=GOOD, max_usd=1.0):
    return Exam(
        FakeJudge(reply),
        max_usd,
        providers={"deepseek": FakeProvider(world.llm)},
        search=lambda query, top_k: search_result(query, 0.9, CID),
    )


def test_run_report_and_human_check(world, tmp_path):
    exam = make_exam(world)
    start(exam, "DEV-01", "DEV-04", "DEV-09")
    path = tmp_path / "exam.json"
    about = {"variant": "app", "provider": "router"}
    summary = save(path, about, exam)
    assert [case["id"] for case in sorted(exam.records, key=lambda r: r["id"])] == [
        "DEV-01",
        "DEV-04",
        "DEV-09",
    ]
    assert summary["scores"]["correct"] == {"value": 1.0, "n": 2}
    assert summary["not_finished"] == summary["not_judged"] == []
    run = json.loads(path.read_text(encoding="utf-8"))
    assert "| Correct answers | >= 80% | 100% (n=2) |" in table([run])

    sheet = tmp_path / "review.csv"
    assert write_sheet(run, sheet) == 2
    text = sheet.read_text(encoding="utf-8-sig")
    assert agreement(run, sheet) == (0, 0, [])  # nothing filled in yet
    lines = text.rstrip("\n").rsplit(",", 1)
    sheet.write_text(lines[0] + ",no\n", encoding="utf-8-sig")
    assert agreement(run, sheet) == (0, 1, ["DEV-04"])


def test_failed_judge_is_reported(world):
    exam = make_exam(world, ProviderError("deepseek", "timeout"))
    start(exam, "DEV-01")
    assert summarize(exam.records)["not_judged"] == ["DEV-01"]


def test_money_limit(world):
    exam = make_exam(world, max_usd=0.0001)
    start(exam, "DEV-01", "DEV-02", "DEV-03")
    summary = summarize(exam.records)
    assert summary["cases"] == 3 and len(summary["not_finished"]) == 2
    assert "limit" in next(r["problem"] for r in exam.records if r["problem"])


# ---- forecast ---------------------------------------------------------------


def test_forecast(monkeypatch):
    monkeypatch.setattr(config, "FORECAST_OUTSIDE_OFFICE", 0.5)
    first = monthly(0.001, 0.5)[0]
    assert first["api"] == pytest.approx(0.1)
    assert first["gpu_always"] == 365 and first["gpu_office"] == pytest.approx(88.05)
    assert break_even(0.001, 365) == 365_000
