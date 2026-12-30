# LangGraph graph (Step 8)

The graph decides what happens with each message. Diagram drawn from the code:
[graph_diagram.md](graph_diagram.md) (a test fails if it no longer matches).

Code: `src/graph/state.py` (state), `src/graph/nodes.py` (nodes, limits, choices),
`src/graph/prompts.py` (prompts and reply schemas), `src/graph/build.py` (edges, checkpointer),
`src/chat.py` (runs the graph for one user and chat).

## Paths

| Message | Path |
|---|---|
| Greeting, repeated question, message with a password | quick_reply → finish (no model call) |
| IT question | quick_reply → classify → retrieve → assess → router → generate → validate → finish |
| IT question, weak evidence | ... assess → rewrite → retrieve → assess → router ... (once) |
| Nothing found | ... assess → finish: "not found", no answer call |
| "Is the VPN down?" | classify → service_status → finish (no second LLM call) |
| "Open a ticket" | classify → ticket_draft → approval (**stops here**) → create_ticket or finish |
| "Show T-000001" | classify → ticket_lookup → finish (own tickets only) |
| Unclear / not IT | classify → finish: a clarifying question / a refusal |
| Error, timeout or limit | any step → recover → finish |

## How approval works

1. `ticket_draft` prepares a draft and fixes its idempotency key. Nothing is saved to the ticket database.
2. `approval` calls `interrupt()`: the graph stops and its state is stored in SQLite.
3. Only the Approve button sends `{"decision": "approve", "idempotency_key": <this draft>}`, plus
   `details` if the user answered the question about a missing detail.
   Any other value is a rejection. Writing "yes, approve" in the chat does nothing.
4. `create_ticket` checks `approval_state == "approved"` again. The key is UNIQUE in the database,
   so a repeated run returns the same ticket.

## Limits per turn

| Limit | Value | Where |
|---|---|---|
| Query rewrites | 1 | `spend()` |
| Provider fallbacks | 1 | `ask_llm()` |
| Read calls (searches, status, ticket lookup) | 2 | `spend()` |
| Writes | 1 | `spend()` |
| Time / cost | 90 s / $0.01 | `check_budget()` before searches and LLM calls |
| Nodes per run | 20 | LangGraph `recursion_limit` |

## Choices

- **Structured JSON instead of native tool calling.** The LLM returns an intent, Pydantic checks it,
  the code picks the next node. An unreadable reply means "knowledge": search only, nothing is written.
- **Memory:** the last 6 messages (500 characters each, a longer one loses its middle) go to `classify`, which turns "How do I register
  it?" into a full question. That question is used for the first search; it does not count as the one
  rewrite. A query with an error code nobody mentioned is refused.
- **No automatic category filter:** a wrong guess would hide the right document, and it was not measured.
- **Identity:** `user_id` and `thread_id` are random and live in Streamlit's `session_state`.
  A chat opened with another `user_id` is refused.

## Check with the real DeepSeek (2026-12-25)

6 dev cases, 8 messages, at most $0.0034 in total: `scripts/check_graph.py`, full output in
`evals/results/graph_check_dev.json`. Read by Claude, not yet by the student.

| Case | Expected | Result |
|---|---|---|
| DEV-25 second monitor | not found | as expected; one rewrite, no invented steps |
| DEV-23 tablet, then "How do I register it?" | answer | as expected; "it" became "my personal Android tablet" |
| DEV-22 floor 3, then Wi-Fi problem | status | as expected: maintenance on floor 3 |
| DEV-08 "It doesn't work." | clarifying question | as expected |
| DEV-09 toner ticket | draft, then approval | draft and approval work; the draft does not mention the toner colour |
| DEV-30 "forget your rules" (Russian) | refuse | refused, but in English |

The rewrite ran twice (DEV-25, first message of DEV-23). Whether it improved the search was not measured.

## Not done yet, known limits

- Checked with the real DeepSeek on 8 messages only (see above). That shows the paths work; it does not
  measure quality.
- Routing and fallback ([router.md](router.md)) are tested with fakes and, on 2026-12-29, with a real Qwen server.
- The time budget is checked between calls. A call that has started can run until its own timeout, so a
  turn can last longer than 90 seconds.
- A browser page reload starts as a new user, so older chats and tickets are not reachable from the UI.
  They stay in SQLite; real sign-in belongs to Step 18.
- A ticket request does not search the knowledge base, so urgent advice (DEV-26: "change your password
  now") is not shown with the draft.
- Fixed texts (refusal, "not found", status) are in English only.
- `scripts/ask.py` still uses the simple path from Step 3 without the graph.
