# User stories check (Step 11)

Checked on 2026-12-26 with the real DeepSeek and Pinecone. Stories and checks:
`evals/user_stories.yaml`. Answers: `evals/results/user_stories.json`.

Run again (PAID, 13 messages, at most about $0.01, about 15 seconds):
`python scripts/check_stories.py --out evals/results/user_stories.json`

| Request | What the bot did | Languages |
|---|---|---|
| How do I connect to the VPN? | numbered steps with citations of KB-VPN-001 | EN, RU |
| I cannot log in | asked which system and which message; used the reply in the next search | EN, RU |
| VPN error VPN-403 | exact code kept in the query, hybrid search + rerank, KB-VPN-002 cited | EN |
| That did not work | used the chat, gave the next step and suggested a ticket | EN, RU |
| Create a ticket for me | draft, approval, ticket ID; a second click made no second ticket | EN, RU |
| What is our travel policy? | said it is outside IT help, invented nothing | EN, RU |

The seventh story of the assignment (Qwen endpoint unavailable) needs two
providers and is **not done**: Step 14.

## What the check found

1. **Ticket draft claimed too much.** After "That did not work" the draft listed
   every suggested step as done. The user never said that. The draft prompt now
   writes "The suggested steps did not help".
2. **"Create a ticket for me" sometimes led to one more question.** The first run
   passed, the second did not, so the classify step was repeated 12 times per
   prompt on the failed chat: the old prompt asked again 12 of 12 times, the new
   one chose "ticket" 12 of 12. With an empty chat both ask what the problem is,
   as they should (12 of 12).

Final run after both fixes: 13 of 13 messages. The 8 dev messages of Step 8 still
take the expected paths. The prompts were fixed on these same stories, so this is
not an independent quality score; that is Step 20 with the held-out cases.

## Known limits

- The checks look at paths, citations and words. Meaning was read by Claude,
  not yet by the student.
- LLM replies vary: one good run is not a guarantee.
- Fixed texts (refusal, draft notice, ticket created) are in English even when the
  user writes in Russian.
- The answer about a locked account says 15 minutes (KB-PWD-005), while the newer
  password policy says 30. This is a conflict between the documents, not invented.
