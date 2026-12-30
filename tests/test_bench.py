"""The benchmark of Step 15 with a fake llama-server and a fake rental. Free, no network."""

import csv
import io
import json
import subprocess
import sys

import httpx
import pytest
from openai import OpenAI

from scripts import bench_qwen
from src import bench, config
from src.providers.base import ChatResult, Usage

GOOD_INTENT = '{"intent": "knowledge", "query": "q", "service": null, "clarifying_question": null}'


def event(**data) -> str:
    base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "qwen"}
    return f"data: {json.dumps({**base, **data})}\n\n"


class StreamingServer:
    """Answers in pieces, like llama-server; usage and timings come in the last piece."""

    def __init__(self, text="Do this [KB-VPN-001#000]."):
        self.text, self.requests = text, []

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        self.requests.append(json.loads(request.content))
        half = len(self.text) // 2
        body = "".join(
            event(choices=[{"index": 0, "delta": delta, "finish_reason": finish}])
            for delta, finish in (
                ({"role": "assistant", "content": None}, None),
                ({"content": self.text[:half]}, None),
                ({"content": self.text[half:]}, None),
                ({}, "stop"),
            )
        )
        body += event(
            choices=[],
            usage={"prompt_tokens": 1500, "completion_tokens": 40, "total_tokens": 1540},
            timings={"cache_n": 0, "prompt_ms": 210.0, "predicted_per_second": 98.5},
        )
        body += "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    def client(self, **kwargs) -> OpenAI:
        http = httpx.Client(transport=httpx.MockTransport(self.handle))
        return OpenAI(api_key="k", base_url="http://127.0.0.1:8080/v1", http_client=http)


def test_20_prompts_from_dev_cases_with_known_chunks():
    prompts, cases = bench.load_prompts(), bench.dev_cases()
    assert len(prompts) == 20 and len({p.id for p in prompts}) == 20
    assert [sum(p.job == job for p in prompts) for job in ("answer", "intent", "ticket")] == [
        12,
        5,
        3,
    ]
    for prompt in prompts:  # a wrong case or chunk ID fails here, not on the paid server
        messages = bench.messages_for(prompt, cases[prompt.case])
        assert cases[prompt.case].turns[-1] in messages[-1]["content"]
        if prompt.job == "intent":
            assert cases[prompt.case].expected_intent == prompt.expect
        if prompt.expect == "facts":
            relevant = set(cases[prompt.case].relevant_chunk_ids)
            assert relevant & set(prompt.chunks), prompt.id


def test_request_has_the_settings_of_the_bot_and_no_cache():
    server = StreamingServer()
    reply = bench.ask(server.client(), [{"role": "user", "content": "Hi"}])
    sent = server.requests[0]
    assert sent["cache_prompt"] is False
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert (sent["temperature"], sent["max_tokens"]) == (0.0, config.QWEN_MAX_TOKENS)
    assert reply["text"] == server.text and reply["finish"] == "stop"
    assert (reply["output_tokens"], reply["tokens_per_second"]) == (40, 98.5)
    assert 0 < reply["first_token_seconds"] <= reply["seconds"]


@pytest.mark.parametrize(
    ("number", "text", "expected"),
    [
        (13, GOOD_INTENT, {"json_ok": True, "right": True}),
        (14, GOOD_INTENT, {"json_ok": True, "right": False}),  # it is "clarification"
        (13, "This is a knowledge question.", {"json_ok": False, "right": False}),
        (12, "NOT_FOUND", {"right": True}),
        (12, "Press Win + P.", {"right": False}),
        (
            18,
            (
                '{"subject": "Toner", "description": "Empty", "category": "printers", '
                '"priority": "medium", "question": "Which colour?"}'
            ),
            {"json_ok": True, "right": True},
        ),
    ],
)
def test_checks_in_code(number, text, expected):
    assert bench.check(bench.load_prompts()[number - 1], text) == expected


def test_invented_citation_is_counted():
    found = bench.check(bench.load_prompts()[0], "A [KB-VPN-001#000]. B [KB-VPN-099#000].")
    assert found["citations"] == ["KB-VPN-001#000"]
    assert found["invalid_citations"] == ["KB-VPN-099#000"]


def test_cold_request_and_warm_up_are_not_in_the_averages():
    server = StreamingServer()
    records = bench.run_rounds(server.client(), rounds=2, say=lambda text: None)
    assert len(server.requests) == 1 + 1 + 40
    assert [r["round"] for r in records].count("cold") == 1
    summary = bench.summarize(records)
    assert summary["requests"] == 40 and summary["tokens_per_second"] == 98.5
    assert summary["json_ok"] == 0  # the fake never answers in JSON


@pytest.fixture
def rented(monkeypatch, tmp_path):
    """run_rented with a fake server, SSH and tunnel; the results go to a temporary folder."""
    server, started = StreamingServer(), []
    monkeypatch.setattr(bench_qwen, "RESULTS", tmp_path)
    monkeypatch.setattr(bench_qwen, "TABLE", tmp_path / "table.csv")
    monkeypatch.setattr(bench_qwen.vast, "start", lambda *args, warm_up: started.append(args))
    monkeypatch.setattr(
        bench_qwen.vast, "our_instance", lambda: {"id": 7, "ssh_port": 1, "ssh_host": "h"}
    )
    wait = [sys.executable, "-c", "import time; time.sleep(30)"]
    monkeypatch.setattr(bench_qwen.vast, "tunnel_command", lambda instance: wait)
    monkeypatch.setattr(bench_qwen, "wait_for_server", lambda: 0.2)
    monkeypatch.setattr(bench_qwen, "OpenAI", server.client)
    numbers = "import time\nfor n in (100, 25000, 90): print(n, flush=True)\ntime.sleep(30)"
    memory = bench_qwen.GpuMemory
    monkeypatch.setattr(
        bench_qwen, "GpuMemory", lambda command: memory([sys.executable, "-c", numbers])
    )
    run = bench.run_rounds

    def slow_enough(client, rounds):  # so that the memory reader has something to read
        import time

        time.sleep(1)
        return run(client, rounds)

    monkeypatch.setattr(bench_qwen, "run_rounds", slow_enough)
    facts = {"load_seconds": "41", "ram_peak_gb": "24.1", "gpu": "RTX, 550"}
    monkeypatch.setattr(bench_qwen, "read_facts", lambda instance: facts)
    return started


class Judge:
    name, calls = "deepseek", 0

    def invoke(self, messages, options=None, on_text=None):
        self.calls += 1
        count = messages[1]["content"].split("<expected_facts>\n")[1].split("\n</")[0].count("\n")
        verdict = {"facts": [True] * (count + 1), "contradicts": False}
        text = json.dumps({**verdict, "supported": True, "declined": False})
        return ChatResult(text, "judge", Usage(cost_usd=0.0004))


def test_from_rented_server_to_the_table(rented, tmp_path, capsys):
    bench_qwen.run_rented(["q4", "q4-cpu10"], rounds=1)
    assert rented == [("UD-Q4_K_M", False, 0), ("UD-Q4_K_M", False, 10)]
    data = json.loads((tmp_path / "bench_q4.json").read_text(encoding="utf-8"))
    assert data["about"]["vram_peak_mib"] == 25000 and data["about"]["load_seconds"] == "41"

    bench_qwen.run_rented(["q4"], rounds=1)  # finished setups are not paid for again
    assert len(rented) == 2 and "skipped" in capsys.readouterr().out

    judge, path = Judge(), tmp_path / "bench_q4.json"
    spent = bench_qwen.judge_file(path, judge, left_usd=0.002)
    assert spent == pytest.approx(0.002) and judge.calls == 5  # stops at the limit
    bench_qwen.judge_file(path, judge, left_usd=1)
    assert judge.calls == 11  # goes on, judges nothing twice

    assert bench_qwen.report() == 0
    table = list(csv.DictReader(io.StringIO((tmp_path / "table.csv").read_text("utf-8"))))
    assert [row["setup"] for row in table] == ["q4", "q4-cpu10"]
    assert (table[0]["judged"], table[0]["answers_right"]) == ("11", "1.0")
    assert table[1]["answers_right"] == ""  # not judged yet: empty, not zero
    assert table[0]["vram_peak_gib"] == "24.4"


def test_facts_script_is_valid_bash():
    from tests.test_deploy import BASH

    if not BASH:
        pytest.skip("no bash here")
    done = subprocess.run(
        [BASH, "-n"], input=bench_qwen.FACTS.encode(), capture_output=True, check=False
    )
    assert done.returncode == 0, done.stderr
