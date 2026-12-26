"""Step 11: the user story checker itself, and one whole chat with fakes. Free."""

import pytest
import yaml

from scripts.check_stories import failed_checks
from src import config
from src.chat import ChatService
from src.graph.build import build_graph, open_checkpointer
from tests.graph_fakes import World

GOOD_TURN = {
    "answer": "1. Open the app [KB-VPN-001#000].\n2. Click Connect.",
    "citations": ["KB-VPN-001#000"],
    "intent": "knowledge",
    "query": "VPN error VPN-403",
    "ticket_draft": None,
    "ticket_question": None,
    "tickets_saved": 0,
    "error": None,
}
DRAFT_TURN = {**GOOD_TURN, "ticket_draft": {"subject": "VPN-403"}, "tickets_saved": 1}


def test_a_good_turn_passes():
    expected = {"intent": ["knowledge"], "cites": ["KB-VPN-001"], "steps": True}
    assert failed_checks(expected, GOOD_TURN, None) == []
    assert failed_checks({"draft_has": ["vpn-403"]}, DRAFT_TURN, None) == []


@pytest.mark.parametrize(
    ("expected", "turn", "failed"),
    [
        ({}, {**GOOD_TURN, "error": "timeout"}, "no error"),
        ({"intent": ["ticket"]}, GOOD_TURN, "intent"),
        ({"cites": ["KB-VPN-002"]}, GOOD_TURN, "cites"),
        ({"steps": True}, {**GOOD_TURN, "answer": "Open the app."}, "steps"),
        ({"query_has": ["VPN-500"]}, GOOD_TURN, "query_has"),
        ({"no_repeat": True}, GOOD_TURN, "no_repeat"),
        ({"asks": True}, GOOD_TURN, "asks"),
        ({"says": ["could not find"]}, GOOD_TURN, "says"),
        ({"no_sources": True}, GOOD_TURN, "no_sources"),
        ({"draft_has": ["Outlook"]}, DRAFT_TURN, "draft_has"),
        ({"asks_detail": ["colour"]}, GOOD_TURN, "asks_detail"),
        ({"no_question": True}, {**GOOD_TURN, "ticket_question": "Which?"}, "no_question"),
        ({"saved_has": ["Black"]}, GOOD_TURN, "saved_has"),
        ({"russian": True}, GOOD_TURN, "russian"),
        ({"newer": {"Open": "Close"}}, GOOD_TURN, "newer"),
        ({"draft_has": ["VPN-403"]}, {**DRAFT_TURN, "tickets_saved": 2}, "one ticket"),
        ({}, DRAFT_TURN, "one ticket"),  # a ticket nobody asked for
    ],
)
def test_each_check_can_fail(expected, turn, failed):
    assert failed_checks(expected, turn, GOOD_TURN["answer"]) == [failed]


def test_story_file_uses_only_known_checks():
    text = (config.EVALS_DIR / "user_stories.yaml").read_text(encoding="utf-8")
    known = {"message", "intent", "cites", "steps", "query_has", "no_repeat", "asks", "says"}
    known |= {
        "no_sources",
        "draft_has",
        "asks_detail",
        "no_question",
        "saved_has",
        "newer",
        "russian",
    }
    for story in yaml.safe_load(text):
        for turn in story["turns"]:
            assert turn["message"] and set(turn) <= known


def test_the_chat_is_remembered_up_to_the_ticket(tmp_path):
    world = World(tmp_path)
    service = ChatService(build_graph(world.deps(), open_checkpointer(tmp_path / "chat.db")))
    world.intent = {"intent": "clarification", "clarifying_question": "Which system?"}
    assert service.ask("t", "u", "I cannot log in.").content == "Which system?"
    world.intent = {"intent": "knowledge", "query": "Outlook sign-in fails, MAIL-AUTH-01"}
    service.ask("t", "u", "Outlook. It shows MAIL-AUTH-01.")
    assert world.queries == ["Outlook sign-in fails, MAIL-AUTH-01"]
    world.intent = {"intent": "ticket"}
    draft = service.ask("t", "u", "Create a ticket for me.")
    assert draft.ticket_draft
    assert "I cannot log in." in world.prompts[-1]  # the draft sees the whole chat
    assert "MAIL-AUTH-01" in world.prompts[-1]
    assert "T-000001" in service.decide("t", "u", draft.idempotency_key, True).content
