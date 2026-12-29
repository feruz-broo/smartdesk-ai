# Online demo on Streamlit Community Cloud (Step 18)

**Status: online since 2026-12-27:** <https://smartdesk-ai-hfyaacpcue46qy4a2ynbwe.streamlit.app/> (the password is given privately).

## Put it online (once, free)

1. Merge the code into `main`: the site takes it from there.
2. Run `python scripts/cloud_secrets.py`. It copies the keys to the clipboard and shows the demo password. Write it down.
3. Open <https://share.streamlit.io>, sign in with GitHub, press **Create app**, then **Yup, I have an app**.
4. Repository `feruz-broo/smartdesk-ai`, branch `main`, main file `app.py`.
5. **Advanced settings**: Python **3.11**, click into **Secrets** and press Ctrl+V, then **Save**.
6. Press **Deploy** and wait a few minutes.

Then test: a wrong password, the right password, **Check services** in the sidebar, a question, a ticket.
Give the password to the instructor in a private message, never in the repository.

## Protection

The repository is public, so the app has a public address. Every question costs money, therefore:

| Protection | Value | Code |
|---|---|---|
| one demo password, at least 12 characters | without it the server stays closed | `src/access.py` |
| pause after a wrong password | 1 second | `app.py` |
| questions per minute | 6 per visitor, 20 for all | `src/limits.py` |
| questions per day, all visitors | 200 | `src/limits.py` |
| model cost per day, all visitors | $0.25 | `src/limits.py` |
| warning | from 80% of a daily limit: in the sidebar and in the log | `src/limits.py` |

- The numbers are in `src/config.py`. A visitor who reloads the page counts as a new one; the limits for all still hold.
- The counters are in memory: a restart sets them to zero. Questions that are already running can go a little over the
  money limit. The last barrier is the prepaid balance at DeepSeek.
- A ticket draft can still be approved after the limit: this calls no model.

## What is not kept

Tickets and chats are SQLite files on the server. We do not rely on that disk: after a restart or a new version they may be
gone. The page says so. The assignment allows a clearly labeled resettable demo. A page reload also starts a new chat.

## Good to know

- An app without visitors for 12 hours goes to sleep; opening it wakes it up. Open it before a demo.
- Every merge into `main` updates the app.
- Logs, restart and settings: **Manage app** in the lower right corner (only for the owner).
- Qwen: the site cannot use the SSH tunnel of our computer. It needs `start --public` ([deployment.md](deployment.md)) and
  `QWEN_BASE_URL`, `QWEN_API_KEY` in Secrets: `python scripts/cloud_secrets.py --qwen ADDRESS` copies both lines.
- A new demo password: change `APP_PASSWORD` in Secrets and reboot the app.

## Checked

- `tests/test_hosting.py`: password, limits (also 60 visitors at once), source cards, service check.
- Rehearsal on 2026-12-27: a clean copy without `.env`, with made-up keys in `secrets.toml`: closed without the password,
  open with it, clear message for wrong keys.
- Service check on the student's computer: Pinecone and DeepSeek answer, Qwen is switched off.
- The real site, 2026-12-27: the student put it online and signed in; without `APP_PASSWORD` it was closed, as planned. The
  address answers. LangSmith has the traces of a VPN-403 question (DeepSeek, reranked search, no error, <= $0.0005) and of
  a ticket draft. The student answered the question under the draft, pressed Approve and got ticket `T-000001`.
- The real site with Qwen, 2026-12-29: the student added the two lines. LangSmith shows 4 answers by Qwen in 2.8 to 6.9 s, small jobs by
  DeepSeek, one ticket rejected and one approved.
- After the server was deleted the site still had its address: Qwen failed after 0.3 s, DeepSeek answered the same question, 3.5 s in all.
- **Not done yet on the real site:** the limits.

Docs used (2026-12-27): [deploy](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy),
[secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management),
[limits and sleep](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app). How secrets become environment
variables was checked in the installed package (`streamlit/runtime/secrets.py`).
