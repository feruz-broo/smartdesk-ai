"""A llama-server that exists only in memory: the real `openai` package talks to it.

It copies what we rely on, read in the llama.cpp server README and source
(2026-12-26): the key is checked first, a loading model answers 503, thoughts
come in reasoning_content, cached tokens in usage.prompt_tokens_details. With stream=true
the answer comes in small pieces and the usage in a last piece without choices.
"""

import json

import httpx
from openai import OpenAI

from src import config

KEY = "test-key"


class FakeLlamaServer:
    def __init__(self, answers=("Hi",)):
        self.answers = list(answers)  # texts, one per call; the last one repeats
        self.state = "ready"  # or "loading", "down", "slow"
        self.model = config.QWEN_MODEL
        self.requests = []  # bodies of the chat calls

    def client(self, key=KEY) -> OpenAI:
        http = httpx.Client(transport=httpx.MockTransport(self.handle))
        return OpenAI(api_key=key, base_url="https://qwen.test/v1", http_client=http, max_retries=0)

    def handle(self, request: httpx.Request) -> httpx.Response:
        if self.state == "down":
            raise httpx.ConnectError("connection refused", request=request)
        if self.state == "slow":
            raise httpx.ReadTimeout("too slow", request=request)
        if request.headers.get("Authorization") != f"Bearer {KEY}":
            return error(401, "Invalid API Key", "authentication_error")
        if self.state == "loading":
            return error(503, "Loading model", "unavailable_error")
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": self.model}]})
        return self.chat(json.loads(request.content))

    def chat(self, body: dict) -> httpx.Response:
        self.requests.append(body)
        text = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        message = {"role": "assistant", "content": text}
        finish = "stop"
        if body.get("chat_template_kwargs", {}).get("enable_thinking", True):
            # The trap of this model: thinking is on by default and uses up max_tokens.
            message = {"role": "assistant", "content": "", "reasoning_content": "Let me think"}
            finish = "length"
        usage = {
            "prompt_tokens": 900,
            "completion_tokens": 50,
            "total_tokens": 950,
            "prompt_tokens_details": {"cached_tokens": 400},
        }
        choice = {"index": 0, "message": message, "finish_reason": finish}
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": self.model}
        if body.get("stream"):
            deltas = [{"content": text[i : i + 5]} for i in range(0, len(text), 5)]
            pieces = [{"index": 0, "delta": delta, "finish_reason": None} for delta in deltas]
            pieces.append({"index": 0, "delta": {}, "finish_reason": finish})
            events = [{**reply, "choices": [piece]} for piece in pieces]
            events.append({**reply, "choices": [], "usage": usage})
            lines = [f"data: {json.dumps(event)}\n\n" for event in events]
            return httpx.Response(
                200,
                text="".join([*lines, "data: [DONE]\n\n"]),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json={**reply, "choices": [choice], "usage": usage})


def error(status: int, message: str, kind: str) -> httpx.Response:
    body = {"error": {"code": status, "message": message, "type": kind}}
    return httpx.Response(status, json=body)
