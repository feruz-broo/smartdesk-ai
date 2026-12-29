# Language model providers (Step 10)

The graph never talks to DeepSeek directly. It uses one interface, so Qwen (Step 13) can be added without changing the graph.

| Method | What it does | Cost |
|---|---|---|
| `invoke(messages, options)` | sends the messages, returns text, model and usage | paid |
| `health()` | asks `GET /models`: API reachable, key valid, our model offered; 5 s, no retry, never raises | free |

- Interface and errors: `src/providers/base.py`. Common code for the OpenAI API format: `src/providers/openai_api.py`. DeepSeek: `src/providers/deepseek.py`. Qwen: `src/providers/qwen.py` (the app uses it when `QWEN_BASE_URL` is set). List of providers: `open_providers()`.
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

**The time limit is for the whole call** (`within()` in `src/providers/openai_api.py`), retry included. Before 2026-12-29 it was
only the limit of the `openai` package, which starts again after every byte. That day DeepSeek was overloaded and sent an empty line once a
minute ([its docs](https://api-docs.deepseek.com/quick_start/rate_limit) say it does this for up to 10 minutes), so the bot waited for
minutes and never tried the reserve model. A test plays such a server.

The error text is our own. The provider's text is dropped because it may repeat the question or a part of the key.
When a call fails with a `ProviderError`, the graph tries the other model once per question ([router.md](router.md)).

Codes checked on 2026-12-26: [error codes](https://api-docs.deepseek.com/quick_start/error_codes), [list models](https://api-docs.deepseek.com/api/list-models), [JSON output](https://api-docs.deepseek.com/guides/json_mode).

## DeepSeek facts

The values live in `src/config.py` (`DEEPSEEK_*`). Checked on 2026-12-26 in the docs and, for the model ID and token limits, with the real `GET /models`.

| Fact | Value |
|---|---|
| Model ID | `deepseek-flash` (an alias; DeepSeek-V4.1-Flash-1214 on the check date) |
| Input, per 1M tokens | $0.30 peak, $0.15 off-peak |
| Input from cache, per 1M tokens | $0.006 peak, $0.003 off-peak |
| Output, per 1M tokens | $1.20 peak, $0.60 off-peak |
| JSON output | yes |
| Tool calls | yes; not used, because the code picks the tool |
| Context / longest output | 1,048,576 / 393,216 tokens; we allow 800 output tokens |
| Rate limit | 2500 requests at the same time per account, then HTTP 429; no limit per minute is published |

Peak hours: 01:00–04:00 and 06:00–10:00 UTC, Monday to Friday, except Chinese public holidays.
Sources: [prices](https://api-docs.deepseek.com/quick_start/pricing), [rate limit](https://api-docs.deepseek.com/quick_start/rate_limit), [JSON output](https://api-docs.deepseek.com/guides/json_mode), [tool calls](https://api-docs.deepseek.com/guides/tool_calls).

## Qwen (prepared in Step 12, not run yet)

- How to rent, start and delete the server: [deployment.md](deployment.md).
- Settings `QWEN_*` in `src/config.py`; facts and reasons in [qwen_model_card.md](qwen_model_card.md).
- Address and key come from `.env` (`QWEN_BASE_URL`, `QWEN_API_KEY`). Only `https://` is accepted, except on this computer.
- Tokens are free, the GPU is paid by the hour: `cost_usd` = duration of the call × hourly price. Idle hours go to the cost ledger.
- `tests/fake_llama_server.py` plays the server: ready, loading, down, slow, wrong key.

## Known limits

- `health()` does not see an empty balance. The graph does not call it: the router learns from real calls and pauses a model after errors.
- `json_mode` exists but the graph does not use it: intents and drafts are checked by Pydantic instead.
- Tokens of a failed call are not counted, because an error carries no usage.
- DeepSeek `invoke()` ran for real in the Step 11 checks. After the common code was moved out in Step 12, only fakes and the free `health()`.
