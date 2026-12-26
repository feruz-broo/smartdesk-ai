# Language model providers (Step 10)

The graph never talks to DeepSeek directly. It uses one interface, so Qwen (Step 13) can be added without changing the graph.

| Method | What it does | Cost |
|---|---|---|
| `invoke(messages, options)` | sends the messages, returns text, model and usage | paid |
| `health()` | asks `GET /models`: API reachable, key valid, our model offered; 5 s, no retry, never raises | free |

- Interface and errors: `src/providers/base.py`. DeepSeek: `src/providers/deepseek.py`. List of providers: `open_providers()`.
- **Options** of one call: `temperature`, `max_tokens`, `timeout_seconds`, `json_mode`. An empty option means the default from `src/config.py`.
- **Usage**: input, output and cached tokens, and `cost_usd`. Each provider computes its own price. For DeepSeek it is an upper bound (peak price).

## Errors

Every failure becomes a `ProviderError` with one of these kinds:

| Kind | When |
|---|---|
| `timeout` | no answer in time, HTTP 408, 504 |
| `unavailable` | no connection, HTTP 5xx, generation interrupted by the server |
| `rate_limit` | HTTP 429 |
| `auth` | key missing or wrong, HTTP 401, 403 |
| `no_balance` | HTTP 402 |
| `bad_request` | HTTP 400, 422 and other 4xx |
| `bad_response` | empty or unreadable reply, content filter |

The error text is our own. The provider's text is dropped because it may repeat the question or a part of the key.
When the answer call fails with a `ProviderError`, the graph tries the next provider once, if there is one.

Codes checked on 2026-12-26: [error codes](https://api-docs.deepseek.com/quick_start/error_codes), [list models](https://api-docs.deepseek.com/api/list-models), [JSON output](https://api-docs.deepseek.com/guides/json_mode).

## Known limits

- `health()` does not see an empty balance. The graph does not call it yet; the router will (Step 14).
- `json_mode` exists but the graph does not use it: intents and drafts are checked by Pydantic instead.
- Tokens of a failed call are not counted, because an error carries no usage.
- `invoke()` was tested with fakes only since this change; `health()` was run against the real API.
