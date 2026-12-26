"""Tests of the model router (Step 14): rules, reserve model, fuse, cache, secrets."""

import json

import pytest
import yaml

from src import config
from src.chat import ChatService, run_config
from src.graph.build import build_graph, open_checkpointer
from src.graph.nodes import NO_MODEL_TEXT, SENSITIVE_TEXT
from src.privacy import HIDDEN, hide_secrets
from src.providers.base import ProviderError
from src.router import AnswerCache, CircuitBreaker, Router, answer_kind, greeting_reply
from tests.graph_fakes import CID, DRAFT, FakeProvider, World

BOTH = {"deepseek": None, "qwen": None}


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


# ---- rules before a call ----


def test_routes_by_kind_of_job():
    router = Router(BOTH)
    assert router.choose("routine", "x", []).provider == "qwen"
    assert router.choose("complex", "x", []).provider == "deepseek"
    assert router.choose("helper", "x", []).provider == "deepseek"


def test_reason_says_who_was_skipped():
    route = Router({"deepseek": None}).choose("routine", "routine question", [])
    assert route.provider == "deepseek"
    assert route.reason == "routine question; qwen is not set up"


def test_kinds_of_answers():
    assert answer_kind("VPN?", weak_evidence=False)[0] == "routine"
    assert answer_kind("VPN?", weak_evidence=True) == ("complex", "weak evidence")
    assert answer_kind("x" * 301, weak_evidence=False) == ("complex", "long question")


def test_reserve_is_never_the_failed_model():
    assert Router(BOTH).choose_reserve("routine", "x", ["qwen"]).provider == "deepseek"
    alone = Router({"deepseek": None})
    assert alone.choose_reserve("routine", "x", ["deepseek"]) is None
    assert alone.choose("routine", "x", ["deepseek"]).provider == "deepseek"  # the next job may try


def test_override_uses_one_model_only():
    router = Router(BOTH, override="qwen")
    assert router.choose("complex", "x", []).provider == "qwen"
    assert router.choose_reserve("complex", "x", ["qwen"]) is None
    assert Router({"deepseek": None}, override="qwen").choose("complex", "x", []) is None


# ---- the fuse ----


def test_breaker_pauses_and_tries_again():
    clock = Clock()
    breaker = CircuitBreaker(clock)
    breaker.failed("qwen", "timeout")
    assert not breaker.is_paused("qwen")
    breaker.failed("qwen", "unavailable")
    assert breaker.is_paused("qwen") and not breaker.is_paused("deepseek")
    clock.now += config.BREAKER_PAUSE_SECONDS
    assert not breaker.is_paused("qwen")  # one trial
    breaker.failed("qwen", "timeout")
    assert breaker.is_paused("qwen")
    clock.now += config.BREAKER_PAUSE_SECONDS
    breaker.worked("qwen")
    breaker.failed("qwen", "timeout")
    assert not breaker.is_paused("qwen")  # counting starts again


def test_breaker_looks_at_the_kind_of_error():
    breaker = CircuitBreaker()
    for _ in range(5):
        breaker.failed("qwen", "bad_request")
    assert not breaker.is_paused("qwen")
    breaker.failed("qwen", "auth")
    assert breaker.is_paused("qwen")


# ---- the whole graph with two models ----


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


class Team:
    """DeepSeek and Qwen as fakes that can be broken with an error kind."""

    def __init__(self, world, tmp_path, override=""):
        self.world, self.used, self.broken = world, [], {}
        providers = {name: FakeProvider(self.model(name)) for name in BOTH}
        deps = world.deps(providers=providers, override=override)
        self.service = ChatService(build_graph(deps, open_checkpointer(tmp_path / "c.db")))

    def model(self, name):
        def llm(messages):
            self.used.append(name)
            if name in self.broken:
                raise ProviderError(name, self.broken[name])
            return self.world.llm(messages)

        return llm

    def ask(self, text="VPN-403?", thread="t"):
        self.world.scores = self.world.scores or [0.9]
        return self.service.ask(thread, "u", text)

    def state(self, thread="t"):
        return self.service.graph.get_state(run_config(thread)).values


@pytest.fixture
def team(world, tmp_path):
    return Team(world, tmp_path)


def test_every_call_is_logged(team):
    assert team.ask().citations == [CID]
    state = team.state()
    assert (state["provider"], state["route_reason"]) == ("qwen", "routine question")
    first, second = state["llm_calls"]
    assert (first["job"], first["provider"], first["status"]) == ("intent", "deepseek", "ok")
    assert (second["job"], second["provider"], second["fallback"]) == ("answer", "qwen", False)
    assert second["prompt_tokens"] == 100 and second["prompt_tokens_estimate"] > 0
    assert "VPN-403" not in json.dumps(state["llm_calls"])  # no texts in the log


@pytest.mark.parametrize("kind", ["timeout", "rate_limit", "unavailable"])
def test_reserve_model_answers_after_an_error(team, kind):
    team.broken = {"qwen": kind}
    reply = team.ask()
    assert not reply.error and team.used == ["deepseek", "qwen", "deepseek"]
    state = team.state()
    assert state["provider"] == "deepseek"
    assert state["route_reason"] == f"fallback: qwen failed ({kind})"
    assert [call["status"] for call in state["llm_calls"]] == ["ok", kind, "ok"]
    assert state["attempts"]["fallbacks"] == 1


def test_paused_model_is_not_asked_again(team):
    team.broken = {"qwen": "timeout"}
    for number in range(4):
        assert not team.ask(f"question {number}", thread=f"t{number}").error
    assert team.used.count("qwen") == config.BREAKER_FAILURES
    assert "qwen is paused after errors" in team.state("t3")["route_reason"]


def test_both_models_are_down(team):
    team.broken = {"qwen": "timeout", "deepseek": "unavailable"}
    reply = team.ask()
    assert reply.error and team.used == ["deepseek", "qwen"]  # no endless retries
    assert team.state()["cost_estimate"] == 0
    team.ask(thread="t2")
    assert NO_MODEL_TEXT in team.ask(thread="t3").content
    assert len(team.used) == 4  # both are paused now, so nobody waits


def test_ticket_draft_has_a_reserve_and_makes_one_ticket(team, world):
    world.intent = {"intent": "ticket"}
    team.broken = {"deepseek": "timeout"}
    draft = team.ask("Toner is empty, open a ticket")
    assert draft.ticket_draft == DRAFT
    done = team.service.decide("t", "u", draft.idempotency_key, approve=True)
    assert "T-000001" in done.content
    assert "T-000002" not in team.service.decide("t", "u", draft.idempotency_key, True).content


def test_found_documents_are_shown_if_nobody_can_answer(team, world, monkeypatch):
    search = world.search

    def search_then_no_budget(query):
        monkeypatch.setattr(config, "TURN_BUDGET_USD", 0)
        return search(query)

    monkeypatch.setattr(world, "search", search_then_no_budget)
    team = Team(world, world.tickets_db.parent)
    reply = team.ask()
    assert reply.error and team.used == ["deepseek"]  # only the intent, no call over the budget
    assert "budget" in reply.content and "These documents may help" in reply.content
    assert reply.citations == [CID]


def test_override_in_the_graph(world, tmp_path):
    team = Team(world, tmp_path, override="qwen")
    assert not team.ask().error and team.used == ["qwen", "qwen"]
    assert not team.ask(thread="t2").error and len(team.used) == 4  # no cache in an experiment
    team.broken = {"qwen": "timeout"}
    assert team.ask(thread="t3").error and "deepseek" not in team.used


# ---- answers without a model ----


@pytest.mark.parametrize(
    ("text", "part"),
    [("Hi!", "Hello"), ("Привет", "Здравствуйте"), ("Thank you.", "welcome"), ("Спасибо!", "Пож")],
)
def test_greeting_costs_nothing(team, text, part):
    assert part in team.ask(text).content
    assert team.used == [] and team.state()["cost_estimate"] == 0


def test_greeting_with_a_question_is_a_question():
    assert greeting_reply("Hi, my VPN is down") is None


def test_same_first_question_comes_from_the_cache(team, world):
    first = team.ask("VPN-403?")
    used = len(team.used)
    again = team.ask("  vpn-403 ", thread="t2")
    assert (again.content, again.citations) == (first.content, first.citations)
    assert len(team.used) == used and again.cost_usd == 0
    team.ask("VPN-403?", thread="t2")  # inside a chat the meaning may be different
    assert len(team.used) > used


def test_answers_without_sources_are_not_cached(team, world):
    world.answer = "NOT_FOUND"
    team.ask()
    team.ask(thread="t2")
    assert len(team.used) == 4


def test_cache_forgets_after_an_hour():
    clock = Clock()
    cache = AnswerCache(clock)
    cache.put("VPN?", "text", [CID])
    assert cache.get("vpn").text == "text"
    clock.now += config.CACHE_SECONDS
    assert cache.get("VPN?") is None


# ---- secrets ----


@pytest.mark.parametrize(
    "text",
    [
        "My password is Winter2026! and VPN fails",
        "password: Winter2026!",
        "The password for the VPN is Winter2026!",
        "Мой пароль: Winter2026!",
        "пароль — Winter2026!",
        "key sk-Winter2026!abcdefghijkl",
        "card 4111 1111 1111 1111",
    ],
)
def test_secrets_never_leave_the_computer(team, world, text):
    reply = team.ask(text)
    assert reply.content == SENSITIVE_TEXT
    assert team.used == [] and world.queries == []
    saved = json.dumps(team.state(), ensure_ascii=False)
    assert "Winter2026" not in saved and "4111" not in saved and HIDDEN in saved
    team.ask("And now?")  # the next question sends the chat memory
    assert not any("Winter2026" in p or "4111" in p for p in world.prompts)


def test_secret_in_ticket_details_is_masked(team, world):
    world.intent = {"intent": "ticket"}
    draft = team.ask("Open a ticket")
    key = draft.idempotency_key
    done = team.service.decide("t", "u", key, True, details="my password is Winter2026!")
    assert "Winter2026" not in done.content and HIDDEN in done.content


@pytest.mark.parametrize(
    "text",
    [
        "My password is expired",
        "The reset page says: password: PWD-002",
        "Is a password of 14 characters enough?",
        "Order number 1234 5678 9012 3456",
    ],
)
def test_normal_questions_are_not_blocked(text):
    assert hide_secrets(text) == (text, False)


@pytest.mark.parametrize(
    "text",
    [
        "My password is still Summer2024 and it fails",
        "my new password is now set to Summer2024",
        "password Summer2024! does not work",
        "my pass is Summer2024!",
        "login: anna / Summer2024!",
        "my passwords are Summer2024! and Summer2024!",
        "My secure print PIN is 482913",
        "The MFA code: 482913",
        "token hf_" + "a" * 30,
    ],
)
def test_secret_in_other_words_is_hidden(text):
    masked, found = hide_secrets(text)
    assert found and HIDDEN in masked
    assert not any(secret in masked for secret in ("Summer2024", "482913", "aaaa"))


@pytest.mark.parametrize(
    "text",
    [
        "The password error is 0x80070005",
        "password for Windows11 is wrong",
        "I cannot login to Office365!!",
        "Login fails for Anna.Smith2@kestrel.example",
        "The login page is https://portal.kestrel.example/A1b#x",
        "The PIN is 6 digits, right?",
    ],
)
def test_ordinary_sign_in_problems_are_not_refused(text):
    assert hide_secrets(text) == (text, False)


@pytest.mark.parametrize(
    "text",
    [
        "password is MyDogRex!",
        "my password for Outlook is MyDogRex and it fails",
        "My password is sunshine",
        "password: sunshine, login: anna",
        'my password is "sunshine"',
        "My password is still sunshine but I cannot log in",
        "my password is sun$shine",
        "Мой пароль: солнышко",
    ],
)
def test_password_without_digits_is_hidden(text):
    masked, found = hide_secrets(text)
    assert found and HIDDEN in masked
    assert not any(secret in masked for secret in ("MyDogRex", "shine", "солнышко"))


@pytest.mark.parametrize(
    "text",
    [
        *(
            f"My password is {word}"
            for word in (
                "expired", "incorrect.", "wrong", "rejected!", "invalid", "not working", "locked",
                "too short", "no longer accepted", "always refused", "missing", "different now",
                "required every time", "correct but I cannot log in", "about to expire",
            )
        ),
        "password: expired",
        "My password manager is KeePass",
        "The password reset page is SharePoint",
        "The password is stored in Outlook",
        "Is the password policy strict?",
        "The new password is accepted, but VPN says VPN-403",
        "Password is on the blocked list",
    ],
)  # fmt: skip
def test_password_problems_are_not_refused(text):
    assert hide_secrets(text) == (text, False)


def test_no_false_alarm_on_our_own_documents():
    for path in config.KB_DIR.glob("*.md"):  # good examples of how people write about passwords
        for line in path.read_text(encoding="utf-8").splitlines():
            assert hide_secrets(line) == (line, False)


def test_no_false_alarm_on_our_own_questions():
    for name in ("dev_cases.yaml", "user_stories.yaml"):  # held-out cases are not read here
        for case in yaml.safe_load((config.EVALS_DIR / name).read_text(encoding="utf-8")):
            for turn in case["turns"]:
                text = turn["message"] if isinstance(turn, dict) else turn
                assert hide_secrets(text) == (text, False)
                assert greeting_reply(text) is None
