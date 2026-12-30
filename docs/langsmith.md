# LangSmith traces (Step 17)

A trace is the record of one question: which steps the graph made, what was found, which model answered, how long it took
and what it cost. It is for finding mistakes and comparing versions, not for the user. Code: `src/tracing.py`.

## Switch it on

In `.env`: `LANGSMITH_API_KEY=...` and `LANGSMITH_TRACING=true`, then restart the app. Traces appear at
[smith.langchain.com](https://smith.langchain.com) in the project `smartdesk-ai` (`LANGSMITH_PROJECT`). With `false`, or
without a key, nothing is sent.

## What is in a trace

One question is one trace; the Approve or Reject click is a second one. All traces of one chat are one thread.

| Line | What it shows |
|---|---|
| `question` (top) | question, answer, and in its metadata: intent, provider, route reason, fallback, found chunk IDs, search mode, cost, approval state; red if the question failed |
| graph nodes (`classify`, `retrieve`, ...) | what each node changed, time |
| `search` | query, IDs and scores, rerank model, number of candidates, why rerank was skipped |
| `intent: deepseek`, `answer: deepseek`, ... | prompt, reply, tokens, cost, route reason; red with the kind of error if the model failed |

Every line also has the versions: Git commit, models, index, namespace, chunk size, search weights. Step 20 needs them to
compare variants.

- The cost is our own upper bound from `src/config.py`, not LangSmith's price list.
- `approval` looks like an error (`GraphInterrupt`). That is normal: the graph stopped to wait for the user.

## What is never sent

`clean()` changes every text before it leaves the computer:

| Data | In the trace |
|---|---|
| password, PIN, key, card number (`src/privacy.py`) | `[hidden]`; the message with the secret has no trace at all |
| our own API keys | `[hidden]` |
| email, phone number, IP address | `[email]`, `[phone]`, `[ip]` |
| user ID, ticket key | `[hidden]` |
| texts of found chunks in the graph state | only ID and score (the model prompt does contain them; the documents are synthetic) |
| facts about the computer | left out |

Known limit: names of people and unusual secrets are not recognized (`docs/router.md`). Use made-up data only.

## Datasets (Step 19b)

A copy of our evaluation cases, for the experiments of Step 20. Code: `src/eval_dataset.py`, `scripts/upload_dataset.py`.

| Dataset | Cases | Used for |
|---|---|---|
| `smartdesk-ai-dev` | 30 from `evals/dev_cases.yaml` | tuning |
| `smartdesk-ai-heldout` | 40 from `evals/heldout_cases.yaml` | only the final comparison |

In one case, `inputs` is what the bot gets (`turns`, and `fault` if a failure must be simulated), `outputs` is what is right
(facts, chunk IDs, intent, action, refusal), `metadata` has the case ID, kind and notes.

- **Two datasets, not one:** an experiment on the dev cases cannot touch the held-out ones by mistake.
- **The files in `evals/` are the original.** Edit there, never on the site; `upload_dataset.py` shows the difference and
  `--upload` restores the copy. Repeating it makes no doubles. It never deletes: extra cases are only reported.
- **Held-out stays frozen:** if the file does not match `evals/heldout.sha256`, nothing of it is uploaded.
- These texts are not changed by `clean()`; all of them are made up.

## Decisions

- **Only through our own client.** The usual way is to set `LANGSMITH_TRACING` for the whole computer, but then texts would
  be sent without cleaning. Our code reads the switch itself and turns tracing off everywhere else.
- **It only watches.** Traces are sent by a separate thread. If LangSmith is down, the chat works as usual and the trace is lost.
- **All questions are recorded** (`LANGSMITH_SAMPLE_RATE = 1.0`): the free plan has 5,000 traces a month (checked
  2026-12-27, langchain.com/pricing). With more traffic a part is enough.

## Checked

- `tests/test_tracing.py`: 21 tests on a fake connection, among them hidden data, fallback, LangSmith down, switched off.
- `tests/test_integration.py`: one trace sent to the real LangSmith and read back (project `smartdesk-ai-test`; the model
  and the search in it were fakes).
- Datasets, 2026-12-27: 30 + 40 cases uploaded and read back, all equal to our files; a second upload added nothing.
- Real questions from the online site and the experiments of Step 20 are recorded (2026-12-27 to 2026-12-30). **Not done yet:** the experiment on the held-out cases.

Docs used (2026-12-27): [mask inputs and outputs](https://docs.langchain.com/langsmith/mask-inputs-outputs),
[cost tracking](https://docs.langchain.com/langsmith/cost-tracking), [threads](https://docs.langchain.com/langsmith/threads).
