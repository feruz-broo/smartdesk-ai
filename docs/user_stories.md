# User stories check (Step 11)

Checked on 2026-12-26 in two rounds with the real DeepSeek and Pinecone. Stories and checks:
`evals/user_stories.yaml`. Answers: `evals/results/user_stories.json`.

Run again (PAID, 16 English messages, about $0.006; `--russian` adds 6; `--repeat 5` runs all five times):
`python scripts/check_stories.py --out evals/results/user_stories.json`

| Request | What the bot did | Languages |
|---|---|---|
| How do I connect to the VPN? | numbered steps with citations of KB-VPN-001 | EN, RU |
| I cannot log in | asked which system and which message; used the reply in the next search | EN, RU |
| VPN error VPN-403 | exact code kept in the query, hybrid search + rerank, KB-VPN-002 cited | EN |
| That did not work | used the chat, gave the next step and suggested a ticket | EN, RU |
| Create a ticket for me | draft, approval, ticket ID; a second click made no second ticket | EN, RU |
| What is our travel policy? | said it is outside IT help, invented nothing | EN, RU |

The seventh story of the assignment (Qwen endpoint unavailable) works since Step 14, but only with a
fake Qwen server (`tests/test_qwen.py`, `tests/test_router.py`). With a real server: Step 13.

These results are from before Step 14. With the router the stories were run once more: 18 of 18
(`evals/results/user_stories_router.json`, DeepSeek only, at most $0.006). Reading the answers showed a weak spot that
the checks did not catch: after "Не помогло" the bot repeated almost the same VPN-403 steps in other words.

**The check.** `no_repeat` used to look only for an identical answer. Now it fails if at least half of the steps share
most of their words with earlier steps ("ask your manager" and "create a ticket" may be repeated). On the saved answers
from before the fix, without new calls:

| Saved run | Old check | New check | Repeats |
|---|---|---|---|
| before Step 14, 5 runs | 90 of 90 | 86 of 90 | English 2 (MAIL-AUTH-01), Russian 2 |
| with the router, 1 run | 18 of 18 | 17 of 18 | Russian 1 |

So the 90 of 90 below was too optimistic. The check compares words, not meaning, and its limits were chosen on these
same answers and on one false alarm. Some repeats in other words still pass, so a person must read the answers.

**The bot.** The model that writes the answer never saw its own previous answer, so it could not know what it had already
advised. Now it gets that answer, marked as "not a source", and must give only new steps or say that nothing new is left
and offer a ticket (`src/answer.py`).

Two new stories (Wi-Fi, printer) were added to see it on other topics. They found another problem: to "My laptop shows
WIFI-102." the bot asked what WIFI-102 is. Now a message with an error code is always searched; this is decided in code
(`src/graph/nodes.py`).

**Result: 48 of 48** (16 English messages, 3 runs, `evals/results/user_stories_english.json`). Claude read all 12 answers
after "That did not work" and similar messages: no repeated steps. The fixes were made on these same stories, so this is
not an independent score. The Russian stories were not repeated: English is the language of the project.

## What the check found

1. **Ticket draft claimed too much.** After "That did not work" the draft listed
   every suggested step as done. The user never said that. The draft prompt now
   writes "The suggested steps did not help".
2. **"Create a ticket for me" sometimes led to one more question.** The first run
   passed, the second did not, so the classify step was repeated 12 times per
   prompt on the failed chat: the old prompt asked again 12 of 12 times, the new
   one chose "ticket" 12 of 12. With an empty chat both ask what the problem is,
   as they should (12 of 12).

Final run of the first round: 13 of 13 messages. The 8 dev messages of Step 8 still
take the expected paths. The prompts were fixed on these same stories, so this is
not an independent quality score; that is Step 20 with the held-out cases.

## Second round: three weak spots (2026-12-26)

1. **Missing ticket details.** The draft now comes with one question about a missing detail
   ("Which toner colour is empty?") and an optional field above Approve. The user's words are added to
   the description by code. The LLM does not see them, and Approve is still required.
2. **Outdated number inside a current document.** KB-PWD-005 says 15 minutes, the newer policy says 30.
   The documents stay as they are: this is an intentional conflict (`data/README.md`). Now, if a found
   document is older than the current policy of its category, the policy is given to the LLM too
   (`src/retrieval/policies.py`), at most 6 chunks in total. On the 24 dev cases with a known answer no
   relevant chunk was pushed out.
3. **Replies vary.** Temperature is 0 now, but texts still differ between runs. So
   `--repeat 5` runs every story five times.

Repeating showed problems that one run would hide. After each fix all stories were run 5 times:

| Run | Passed | What was wrong |
|---|---|---|
| 1 | 73 of 75 | the email policy took the only place of the password policy |
| 2 | 72 of 75 | no ticket offer after "That did not work" (2); one false alarm of the check itself |
| 3 | 75 of 75 | reading found an English answer to a Russian message, and "Yes" to the offer was not covered |
| 4 | 73 of 90 | the fix for "Yes" made "That did not work" open a draft too early |
| 5 | **90 of 90** | final: `evals/results/user_stories.json` |

90 of 90 does not mean the bot never fails. The prompts were fixed on these same stories. One of the
held-out cases covers the same lock-time conflict, so it is no longer a fully independent test of that
point; the held-out file was not changed and not run.

## Known limits

- The checks look at paths, citations and words. Meaning was read by Claude, not yet by the student.
- Only one detail is asked for, and the user may skip it.
- The policy rule needs `supersedes` in the metadata; it does not see other kinds of conflicts.
- Fixed texts (refusal, draft notice, ticket created) are in English even when the user writes in Russian.
