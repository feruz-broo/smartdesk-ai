# Qwen server: rent, start, delete

Step 12c. **Used for a real rental on 2026-12-29** (Step 13): Quadro RTX 8000 48 GB, server 68697512, 40 minutes, $0.39 with the downloads.
The results are at the end.

The goal is a short rental: everything slow or easy to get wrong is prepared before the payment starts.

## Before renting (once, free except the deposit)

1. Create a Vast.ai account and add money.
2. Create an API key on Vast.ai and put it into `.env` as `VAST_API_KEY`.
3. Create an SSH key and add the **public** part (the `.pub` file) at <https://cloud.vast.ai/manage-keys/>.
   Do this before renting: a server gets only the keys that already exist.

   ```powershell
   ssh-keygen -t ed25519
   Get-Content "$HOME\.ssh\id_ed25519.pub"
   ```

   Leave the passphrase empty or load the key into `ssh-agent`: the script cannot type a passphrase.
4. Make a password for our Qwen server and put it into `.env` as `QWEN_API_KEY`:

   ```powershell
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```

## Every session

| # | Command | What happens | Paid |
|---|---|---|---|
| 1 | `python scripts/vast_offers.py --vram 48` | list of suitable cards with the real price | no |
| 2 | `python deploy/vast.py rent OFFER_ID` | shows the price, rents only after a typed `yes` | **starts** |
| 3 | `python deploy/vast.py start` | downloads the model, checks it, starts the server, checks the key, asks one question to warm up | runs |
| 4 | `python deploy/vast.py tunnel` | connects this computer to the server; keep the window open | runs |
| 5 | `python scripts/check_provider.py` | is Qwen reachable (second window) | runs |
| 6 | `python deploy/vast.py status` | hours and cost so far | runs |
| 7 | `python deploy/vast.py destroy` | deletes the server, checks that it is gone, prints a row for the cost ledger | **stops** |

Before step 5, put `QWEN_BASE_URL=http://localhost:8080/v1` into `.env`.

`start` can be repeated: finished files are not downloaded again. `start --variant UD-Q5_K_M` switches to the more accurate
variant (Step 15), `--cpu-moe N` keeps the experts of the first N layers in the normal memory. `start --public` also makes a temporary `https://` address through Cloudflare, needed when the app
itself is hosted (Step 18). The address changes on every start.


## What protects the money

- `rent` shows the price and does nothing without `yes`. It refuses a second server.
- The server is told to delete itself after 4 hours (`--hours` changes it). This is a safety net, not a replacement
  for `destroy`.
- `destroy` looks at the account afterwards and does not trust the reply. It deletes only servers with our label.
- A stopped server still pays for its disk, so there is no "stop" command, only "delete".

## What protects the server

- It listens only inside the rented machine; no port is opened. The way in is the SSH tunnel or the HTTPS address.
- It always needs `QWEN_API_KEY`. After the start the script tries without the key; if that works, it stops the server.
- The key travels through SSH input, so it is not in a command line or in a file that we create on the server.
- The owner of the rented machine could in theory see what runs on it. We send only synthetic data.
- Versions are fixed: the llama.cpp image by digest, the model by revision and SHA-256, cloudflared by SHA-256.

## The first rental, 2026-12-29 (Step 13)

| Fact | Value |
|---|---|
| Server | Vast.ai 68697512, Michigan, Quadro RTX 8000 48 GB, driver 615.71.10, Xeon Gold 6244, 100 GB disk |
| Price | $0.281 per hour; 0.66 h; $0.39 taken from the account, with 78 GB of downloads |
| From `rent` to the first `READY` | 11 minutes, with two errors on the way; the 35 GB of Q4 took about 6 minutes |
| Settings | those of `deploy/start_qwen.sh`: context 16,384, one request at a time, thinking off |
| GPU memory, `UD-Q4_K_M` | 22.0 GiB at the peak (we had calculated 25) |
| Without the key / with the key | 401 / 200, through the tunnel and through the HTTPS address |
| Teardown | `destroy`: the account has 0 servers |

**Checked with the bot:** 6 dev cases with Qwen only (`evals/results/graph_check_qwen_vast.json`; DEV-08 timed out there because the server was
cold, and passed when repeated), both models with the router (`router_two_models.json`), and the closed tunnel: DeepSeek answered
instead after about 4 s (`router_tunnel_closed.json`).

**Two mistakes that the fakes did not show, both fixed:**

1. `ssh` on Windows refuses a quoted path in `UserKnownHostsFile`.
2. In an SSH session `llama-server` does not find its libraries in `/app`; the script now adds the folder.

**Good to know:** a new HTTPS address may be unknown to the DNS of the home internet for some minutes. It worked from the server and with another
DNS (seen in both rentals). Streamlit Cloud reached it within minutes on 2026-12-29.

**Not seen:** the self-delete timer was running on the server, but we deleted the server earlier, so its work is not proven.

## The second rental, 2026-12-29 (Steps 18 and 20)

- **A broken machine first:** 68716975 in California could not load our image ("retries exceeded") and stayed at "loading". The script waited 15
  minutes; now it stops as soon as Vast.ai gives up. Deleted.
- **Then the server of the first rental again** (68719205, Michigan, RTX 8000, $0.281 per hour): `READY` in about 10 minutes, 0.42 h in all.
- The very first answer after loading took 72 s; `start` asks it itself, so no user waits for it.
- Both together took $0.22 from the account, read just after the deletion. 0 servers left.

## Sources (read 2026-12-26)

[Vast.ai documentation](https://docs.vast.ai/), [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/v1.2.0/tools/server),
[model repository](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), and [qwen_model_card.md](qwen_model_card.md).
