#!/usr/bin/env bash
# Start Qwen on the rented server. Do not run it by hand: `python deploy/vast.py start`
# sends it over SSH together with the settings (QWEN_*), so the API key is never
# in a command line or in a file on the server.
#
# Safe to run again: finished files are not downloaded twice, a broken download goes on.
set -euo pipefail

HOME_DIR="${HOME_DIR:-/root}"
MODELS="$HOME_DIR/models"
LLAMA_SERVER="${LLAMA_SERVER:-/app/llama-server}"
LOG="$HOME_DIR/llama-server.log"
URL="http://127.0.0.1:8080"

say() { echo "[qwen] $*"; }
fail() { say "ERROR: $*"; exit 1; }

# The image may have no pkill, so we remember the process number in a file.
stop() { # name
  local file="$HOME_DIR/$1.pid"
  [ -f "$file" ] || return 0
  kill "$(cat "$file")" 2>/dev/null && sleep 3 || true
  rm -f "$file"
}

check_gpu() {
  local free
  # Our own old server may still hold the memory (restart with another variant).
  stop llama-server
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  say "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), free ${free} MiB"
  [ "$free" -ge "$QWEN_NEED_MIB" ] || fail "need ${QWEN_NEED_MIB} MiB of free GPU memory"
}

download() { # number of the file, its SHA-256
  local name="Qwen4-35B-A3B-${QWEN_VARIANT}-0000$1-of-00002.gguf"
  local file="$MODELS/$name"
  [ -f "$file.ok" ] && { say "$name: already here"; return; }
  say "$name: downloading"
  curl -fsSL --retry 5 --retry-all-errors -C - -o "$file" \
    "https://huggingface.co/$QWEN_REPO/resolve/$QWEN_REVISION/$QWEN_VARIANT/$name"
  if ! echo "$2  $file" | sha256sum --check --status; then
    rm -f "$file"
    fail "$name: wrong checksum, the file is deleted; start again"
  fi
  touch "$file.ok"
  say "$name: checksum is right"
}

download_all() {
  mkdir -p "$MODELS"
  download 1 "$QWEN_SHA_1" & local first=$!
  download 2 "$QWEN_SHA_2" & local second=$!
  wait "$first" && wait "$second" || fail "the download did not finish"
}

start_server() {
  # --host 127.0.0.1: nobody can reach the server from outside without a tunnel.
  # -ot ...=CPU and lazy mode: the n-gram table stays on the disk, not on the GPU.
  # -np 1: one request at a time (llama.cpp issue #34920).
  # QWEN_CPU_MOE > 0 (Step 15): the experts of the first N layers stay in the normal memory.
  local began=$SECONDS extra=()
  [ "$QWEN_CPU_MOE" -gt 0 ] && extra=(--n-cpu-moe "$QWEN_CPU_MOE")
  export LLAMA_API_KEY="$QWEN_API_KEY"
  # /app: the libraries of llama-server are next to it, and an SSH session does not know that.
  export LD_LIBRARY_PATH="$(dirname "$LLAMA_SERVER"):/usr/local/nvidia/lib64:/usr/local/nvidia/lib:${LD_LIBRARY_PATH:-}"
  nohup "$LLAMA_SERVER" \
    -m "$MODELS/Qwen4-35B-A3B-${QWEN_VARIANT}-00001-of-00002.gguf" \
    --alias "$QWEN_MODEL" --host 127.0.0.1 --port 8080 --no-ui \
    -ngl 999 -c "$QWEN_CONTEXT" -np 1 \
    --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
    --reasoning off "${extra[@]}" >"$LOG" 2>&1 &
  local pid=$!
  echo "$pid" >"$HOME_DIR/llama-server.pid"
  say "loading the model"
  for _ in $(seq "${WAIT_STEPS:-600}"); do
    if curl -fs -m 5 -o /dev/null "$URL/health"; then
      echo $((SECONDS - began)) >"$HOME_DIR/load_seconds"
      say "loaded in $((SECONDS - began)) s"
      return
    fi
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  tail -20 "$LOG"
  fail "the server did not start"
}

status_code() { curl -s -m 10 -o /dev/null -w '%{http_code}' "$@" "$URL/v1/models" || true; }

check_key() {
  # Never leave a server running that answers without the key.
  if [ "$(status_code)" != 401 ]; then
    stop llama-server
    fail "the server does not ask for the key, so it is stopped"
  fi
  [ "$(status_code -H @<(echo "Authorization: Bearer $QWEN_API_KEY"))" = 200 ] ||
    fail "the server does not accept our key"
  say "without the key: 401, with the key: 200"
}

warm_up() {
  # The first answers after a cold start took more than 30 s (first rental, 2026-12-29),
  # so the script asks the first question, not the user. The benchmark switches this off.
  local began=$SECONDS
  curl -fs -m 180 -o /dev/null -H @<(echo "Authorization: Bearer $QWEN_API_KEY") \
    -H "Content-Type: application/json" "$URL/v1/chat/completions" \
    -d "{\"model\":\"$QWEN_MODEL\",\"max_tokens\":50,\"messages\":[{\"role\":\"user\",\"content\":\"How do I connect to the VPN?\"}]}" ||
    fail "the server does not answer a question"
  say "first answer in $((SECONDS - began)) s"
}

open_public_address() {
  # A free Cloudflare tunnel: an https address without opening a port.
  local bin="$HOME_DIR/cloudflared" log="$HOME_DIR/cloudflared.log" address
  if [ ! -x "$bin" ]; then
    curl -fsSL --retry 3 -o "$bin.new" \
      "https://github.com/cloudflare/cloudflared/releases/download/2026.12.2/cloudflared-linux-amd64"
    echo "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2  $bin.new" |
      sha256sum --check --status || fail "cloudflared: wrong checksum"
    chmod +x "$bin.new" && mv "$bin.new" "$bin"
  fi
  stop cloudflared
  nohup env -u LLAMA_API_KEY "$bin" tunnel --no-autoupdate --url "$URL" >"$log" 2>&1 &
  echo $! >"$HOME_DIR/cloudflared.pid"
  for _ in $(seq 30); do
    address=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$log" | head -1) || true
    [ -n "$address" ] && { say "PUBLIC ADDRESS: $address/v1"; return; }
    sleep 1
  done
  fail "cloudflared gave no address"
}

main() {
  [ "${#QWEN_API_KEY}" -ge 32 ] || fail "QWEN_API_KEY is empty or too short"
  check_gpu
  download_all
  start_server
  check_key
  [ "$QWEN_WARM_UP" = 1 ] && warm_up
  [ "$QWEN_PUBLIC" = 1 ] && open_public_address
  say "GPU memory in use: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1)"
  say "READY"
}

main </dev/null # the script itself comes through stdin: nothing inside may read it
