# Model router (Step 14)

Decides which model gets each call: Qwen or DeepSeek. Simple rules, no extra model, so routing is free and every
decision has a reason. Code: `src/router.py` (rules), `src/privacy.py` (secrets), `src/graph/nodes.py` (`quick_reply`,
`router`, `ask_llm`). Settings: `src/config.py`.

Tried with a real Qwen server on 2026-12-29 (Step 13): routine answers went to Qwen, small jobs to DeepSeek; with the tunnel closed DeepSeek
answered instead (`evals/results/router_two_models.json`, `router_tunnel_closed.json`). Fakes: `tests/test_router.py`, `tests/test_qwen.py`.

Checked with the real DeepSeek on 2026-12-26 (`evals/results/router_qwen_down.json`): Qwen had an address where nothing
answers. DEV-02 was routed to Qwen, failed after 4.1 s, and DeepSeek gave the right answer in 1.0 s. DEV-26 (a ticket)
needs only small jobs, so Qwen was not asked at all. One real fallback is a proof that it works, not a measurement.

## Rules, in this order

| # | Situation | Decision |
|---|---|---|
| 1 | Password, key or card number in the message | nothing is sent anywhere; the user is asked to write again without it |
| 2 | The whole message is a greeting or thanks | fixed reply, no model |
| 3 | Same first question as in the last hour | saved answer, no model and no search |
| 4 | `PROVIDER_OVERRIDE` is set | only this model, no reserve, no saved answers (experiments) |
| 5 | A model failed twice in a row | it is paused for 60 seconds, the other one works |
| 6 | Weak evidence or a question over 300 characters ("complex") | DeepSeek first |
| 7 | Any other answer ("routine") | Qwen first |
| 8 | Small jobs: intent, query rewrite, ticket draft | DeepSeek first |
| 9 | Time or money of one question is used up | no new call; the found documents are listed |
| 10 | No model works | clear message, plus the found documents if there are any |

Rules 6–8 are a **first guess, not measured**: DeepSeek is the only model checked on our questions (Step 11), and the
Qwen server is paid by the hour whether it works or waits. Step 20 compares Qwen only, DeepSeek only and the router.

If `QWEN_BASE_URL` is empty, Qwen does not take part and DeepSeek does everything.

## Two different things

- **Routing** happens before a call: the `router` node picks a model and writes the reason.
- **Fallback** happens after a failed call: `ask_llm` gives the same job to the other model. At most once per question,
  for all jobs together, and never to the model that has just failed.

A repeated call cannot create a second ticket: the ticket is saved by code after Approve, with a unique key.

## Pause after errors (circuit breaker)

Works like a fuse. Two errors in a row (timeout, no connection, rate limit) pause a model for 60 seconds, so users do not
wait for a dead server. A wrong key or an empty balance pauses it at once. After the pause one more try is allowed.
A refused or unreadable request is not counted: that says nothing about the server.

The Qwen limits are short for the same reason: 5 s to connect, 30 s to answer, no repeats.

## Log

`llm_calls` in the graph state has one line per call: job, model, reason, fallback or not, status, seconds, estimated and
real tokens, cost. No texts. It is saved in the SQLite checkpoint and shown under "Details" in the chat.

## Why a message with a password is refused

The search (Pinecone) and DeepSeek both belong to other companies, so no allowed way is left. The masked text
(`[hidden]`) is what stays in the chat memory and the database.

## Known limits

- Secrets are found by simple patterns: the word after `password is ...` / `password: ...` (except ordinary words such as
  "expired"), a strong-looking word (`Abcd1234!`) in a message about signing in, `PIN is ...` / `MFA code: ...`, known key
  formats, card numbers. Not recognized: passwords made only of letters if they are shorter than 6 characters or several
  words long, and weak passwords without such words around them.
- The pause and the saved answers live in memory: a restart clears them.
- After an edit of the documents an old answer can be shown for up to one hour.
- Tokens of a failed call are unknown, so its cost is counted as 0.
- The limits 300 characters, 2 errors and 60 seconds are guesses.
