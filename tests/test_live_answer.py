"""Showing an answer while it is written: nothing unchecked may appear, not even for a moment."""

import json

import pytest

from src import config
from src.answer import ANY_ID_RE, UNGROUNDED_TEXT, check_citations, safe_part
from src.chat import LiveText
from src.providers.base import ProviderError
from tests.graph_fakes import CID, FakeProvider, World
from tests.test_graph import make_service

BAD = "KB-SW-999#000"
TRICKY = [
    f"Open the app [{CID}]. Then sign in [{BAD}]. Done [{CID}].",
    f"Wait [{CID}, {BAD}] and try again.\n\n1. First step\n2. Second step [{CID}]",
    f"See ({BAD}) , or {BAD} . Then [{CID}][{BAD}].",
    f"Press [Start  menu] and [go. Read [{CID}]\nEnd",
    "No source at all, only words.",
    f"Only an invented one [{BAD}].",
    f"NOT_FOUND but look at [{CID}] please",
]


def saved_answers() -> list[str]:
    """Real answers of the bot on the dev cases."""
    data = json.loads(
        (config.ROOT / "evals/results/exam_dev2_app.json").read_text(encoding="utf-8")
    )
    return [case["result"]["answer"] for case in data["cases"] if case["result"]]


def test_every_part_is_the_beginning_of_the_checked_answer():
    answers = [(text, [CID]) for text in TRICKY]
    for text in saved_answers():
        ids = list(dict.fromkeys(ANY_ID_RE.findall(text)))
        answers += [(text, ids), (text, ids[1:])]  # the second time one source is not allowed
    assert len(answers) > 60
    for text, allowed in answers:
        final, valid, _ = check_citations(text.strip(), allowed)
        final = final if valid and not text.startswith("NOT_FOUND") else ""
        parts = [safe_part(text[:end], allowed) for end in range(len(text) + 1)]
        assert all(final.startswith(part) for part in parts), text
        assert not any(set(ANY_ID_RE.findall(part)) - set(allowed) for part in parts)


def test_nothing_is_shown_before_the_first_source():
    assert safe_part("Restart the laptop and wait ", [CID]) == ""
    assert safe_part(f"Restart the laptop [{CID}", [CID]) == ""
    assert safe_part(f"Restart the laptop [{CID}]. Th", [CID]) == f"Restart the laptop [{CID}]."


def test_user_sees_the_answer_grow(tmp_path):
    world = World(tmp_path)
    world.answer = f"Restart it [{CID}]. Then open the app again [{BAD}]."
    shown = []
    reply = make_service(world, tmp_path).ask("t1", "ann", "VPN-403?", on_text=shown.append)
    assert len(shown) > 3 and shown[0] == f"Restart it [{CID}]."
    assert all(reply.content.startswith(text) for text in shown)
    assert BAD not in "".join(shown) + reply.content


def test_answer_without_sources_is_never_shown(tmp_path):
    world = World(tmp_path)
    world.answer = "Just delete all your files, trust me."
    shown = []
    reply = make_service(world, tmp_path).ask("t1", "ann", "VPN-403?", on_text=shown.append)
    assert shown == [] and reply.content == UNGROUNDED_TEXT


def test_model_that_fails_in_the_middle_is_replaced(tmp_path):
    class BreaksOff(FakeProvider):
        def invoke(self, messages, options=None, on_text=None):
            if on_text:
                on_text(f"Old text [{CID}] is ")
            raise ProviderError("qwen", "unavailable")

    world = World(tmp_path)
    providers = {"deepseek": FakeProvider(world.llm), "qwen": BreaksOff(None)}
    shown = []
    service = make_service(world, tmp_path, providers=providers)
    reply = service.ask("t1", "ann", "VPN-403?", on_text=shown.append)
    assert shown[:2] == [f"Old text [{CID}] is", ""]  # taken away before the second model starts
    assert reply.content == f"Reconnect [{CID}]."


def test_click_during_the_answer_does_not_lose_the_turn(tmp_path):
    class Rerun(BaseException):
        """Like RerunException of Streamlit."""

    def write(text):
        raise Rerun

    world = World(tmp_path)
    world.answer = f"One [{CID}]. Two three four."
    live = LiveText(write)
    reply = make_service(world, tmp_path).ask("t1", "ann", "VPN-403?", on_text=live.show)
    assert reply.content == world.answer and reply.cost_usd > 0
    with pytest.raises(Rerun):
        live.finish()
