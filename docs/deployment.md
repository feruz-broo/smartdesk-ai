# Qwen server: rent, start, delete

Step 12c. **Not tried on a real server yet**: everything here was tested only on fakes (`tests/test_deploy.py`).
The first real run is Step 13.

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
| 3 | `python deploy/vast.py start` | downloads the model, checks it, starts the server, checks the key | runs |
| 4 | `python deploy/vast.py tunnel` | connects this computer to the server; keep the window open | runs |
| 5 | `python scripts/check_provider.py` | is Qwen reachable (second window) | runs |
| 6 | `python deploy/vast.py status` | hours and cost so far | runs |
| 7 | `python deploy/vast.py destroy` | deletes the server, checks that it is gone, prints a row for the cost ledger | **stops** |

Before step 5, put `QWEN_BASE_URL=http://localhost:8080/v1` into `.env`.

`start` can be repeated: finished files are not downloaded again. `start --variant UD-Q5_K_M` switches to the more accurate
variant (Step 15), `--cpu-moe N` keeps the experts of the first N layers in the normal memory. `start --public` also makes a temporary `https://` address through Cloudflare, needed when the app
itself is hosted (Step 18). The address changes on every start.

The app does not use Qwen yet: the router is Step 14.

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

## To check in Step 13

- Does Vast.ai accept an image given by digest?
- Does the self-delete timer work?
- Real GPU memory (`nvidia-smi`). The need of about 25 GiB for Q4_K_M is a calculation.
- Is thinking off, and how long do the download and the loading take?
- Does the HTTPS address work?

## Sources (read 2026-12-26)

[Vast.ai documentation](https://docs.vast.ai/), [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/v1.2.0/tools/server),
[model repository](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), and [qwen_model_card.md](qwen_model_card.md).
