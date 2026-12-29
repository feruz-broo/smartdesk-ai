"""Renting and starting Qwen, with a fake Vast.ai and a fake server. Free, no network."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from deploy import vast
from src import config
from tests.test_vast_offers import OFFER

KEY = "k" * 40


class FakeVast:
    """The account on Vast.ai: remembers the requests and the rented servers."""

    def __init__(self):
        self.instances, self.calls, self.stuck = [], [], False

    def request(self, method, url, json=None, headers=None, timeout=None):
        assert headers["Authorization"] == "Bearer vast-key" and timeout
        self.calls.append((method, url.removeprefix(config.VAST_API_URL), json))
        reply = {"success": True}
        if method == "GET":
            reply = {"instances": self.instances, "next_token": None}
        elif method == "PUT":
            self.instances = [server(actual_status="running")]
            reply["new_contract"] = 77
        elif method == "DELETE" and not self.stuck:
            self.instances = []
        return httpx.Response(200, json=reply, request=httpx.Request(method, url))

    def paid(self):
        return [call for call in self.calls if call[0] == "PUT"]


def server(**changes):
    base = {"id": 77, "label": vast.LABEL, "gpu_name": "RTX A6000", "dph_total": 0.4}
    return {**base, "ssh_host": "ssh1.vast.ai", "ssh_port": 1234, **changes}


@pytest.fixture
def account(monkeypatch, tmp_path):
    fake = FakeVast()
    secrets = config.Secrets(_env_file=None, vast_api_key="vast-key", qwen_api_key=KEY)
    monkeypatch.setattr(config, "get_secrets", lambda: secrets)
    monkeypatch.setattr(vast.httpx, "request", fake.request)
    monkeypatch.setattr(vast, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(vast.time, "sleep", lambda seconds: None)
    set_offer(monkeypatch)
    return fake


def set_offer(monkeypatch):
    monkeypatch.setattr(vast, "search", lambda vram, limit: [OFFER] if vram == 48 else [])


def say(monkeypatch, answer):
    monkeypatch.setattr("builtins.input", lambda question: answer)


# ---- renting ----


def test_rent_after_yes(account, monkeypatch, capsys):
    say(monkeypatch, "yes")
    vast.rent(1, hours=4)
    [(_, path, body)] = account.paid()
    assert path == "/v0/asks/1/"
    assert "@sha256:" in body["image"] and body["runtype"] == "ssh_proxy"
    assert "sleep 14400" in body["onstart"] and len(body["onstart"]) < 4048
    assert KEY not in json.dumps(body)  # Vast.ai never sees the Qwen key
    text = capsys.readouterr().out
    assert "per hour" in text and "PAYMENT IS RUNNING" in text


@pytest.mark.parametrize("answer", ["", "y", "no", "YES!"])
def test_nothing_is_rented_without_yes(account, monkeypatch, answer):
    say(monkeypatch, answer)
    with pytest.raises(vast.DeployError, match="nothing was rented"):
        vast.rent(1, hours=4)
    assert account.paid() == []


def test_bad_offers_are_refused_before_paying(account, monkeypatch):
    say(monkeypatch, "yes")
    with pytest.raises(vast.DeployError, match="is gone"):
        vast.rent(999, hours=4)
    account.instances = [server()]
    with pytest.raises(vast.DeployError, match="already rented"):
        vast.rent(1, hours=4)
    assert account.paid() == []


# ---- starting ----


def test_start_sends_the_key_only_through_stdin(account, monkeypatch):
    account.instances = [server(actual_status="running")]
    runs = []

    def run(command, input, check):
        runs.append((command, input))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(vast.subprocess, "run", run)
    vast.start("UD-Q4_K_M", public=False)
    [(command, sent)] = runs
    assert command[-1] == "bash -s" and "root@ssh1.vast.ai" in command
    assert KEY not in " ".join(command)
    assert f"QWEN_API_KEY={KEY}\n".encode() in sent and b"\r" not in sent


def test_start_problems(account, monkeypatch):
    account.instances = [server(actual_status="exited")]
    with pytest.raises(vast.DeployError, match="destroy"):
        vast.start("UD-Q4_K_M", public=False)
    # 2026-12-29: the machine could not load the image; the script waited 15 paid minutes
    account.instances = [server(actual_status="loading", intended_status="stopped")]
    with pytest.raises(vast.DeployError, match="destroy"):
        vast.start("UD-Q4_K_M", public=False)
    assert len(account.calls) <= 2
    account.instances = []
    with pytest.raises(vast.DeployError, match="no server"):
        vast.start("UD-Q4_K_M", public=False)
    secrets = config.Secrets(_env_file=None, vast_api_key="vast-key", qwen_api_key="short")
    monkeypatch.setattr(config, "get_secrets", lambda: secrets)
    with pytest.raises(vast.DeployError, match="too short"):
        vast.start("UD-Q4_K_M", public=False)


# ---- cost and deleting ----


def test_status_shows_the_cost(account, capsys):
    vast.status()
    assert "nothing is being paid" in capsys.readouterr().out
    account.instances = [server(start_date=vast.time.time() - 7200)]
    vast.status()
    assert "2.0 hours, about $0.80" in capsys.readouterr().out


def test_destroy_checks_that_the_server_is_gone(account, capsys):
    account.instances = [server(start_date=vast.time.time() - 3600)]
    vast.destroy()
    text = capsys.readouterr().out
    assert "1.00 h,see config,0.40" in text and "Payment has stopped" in text


def test_destroy_never_touches_other_servers(account):
    account.instances = [{"id": 5, "label": "other"}]
    vast.destroy()
    assert [call for call in account.calls if call[0] == "DELETE"] == []


def test_destroy_is_loud_if_the_server_stays(account):
    account.instances, account.stuck = [server()], True
    with pytest.raises(vast.DeployError, match="STILL THERE"):
        vast.destroy()


def test_api_errors_do_not_show_the_key(account, monkeypatch):
    def refuse(method, url, **kwargs):
        return httpx.Response(401, text="vast-key", request=httpx.Request(method, url))

    monkeypatch.setattr(vast.httpx, "request", refuse)
    with pytest.raises(vast.DeployError) as caught:
        vast.status()
    assert "401" in str(caught.value) and "vast-key" not in str(caught.value)


# ---- the script on the server, run in a real bash with fake programs ----

GIT_BASH = Path("C:/Program Files/Git/bin/bash.exe")  # plain "bash" on Windows may be WSL
BASH = str(GIT_BASH) if sys.platform == "win32" else shutil.which("bash")

PROGRAMS = {
    "nvidia-smi": """case "$*" in
      *memory.free*) echo "${FREE_MIB:-48000}";; *memory.used*) echo "25000 MiB";; *) echo "Fake GPU";;
    esac""",
    "sleep": "exit 0",
    # Downloads write the file name into the file; the server answers like llama-server.
    "curl": r"""args="$*"; out=""; auth=""
    while [ $# -gt 0 ]; do
      case "$1" in -o) out="$2"; shift;; -H) [ "${2#@}" != "$2" ] && auth=$(cat "${2#@}"); shift;; esac
      url="$1"; shift
    done
    case "$url" in
      https://huggingface.co/*) echo "$url" >>downloads.txt; printf '%s' "${url##*/}" >"$out";;
      */health) [ -f up ];;
      */v1/models)
        if [ -n "${OPEN_SERVER:-}" ] || [ "$auth" = "Authorization: Bearer $LLAMA_API_KEY" ]
        then printf 200; else printf 401; fi;;
    esac""",
}
LLAMA = 'printf "%s\\n" "$@" >args.txt; [ -n "${CRASH:-}" ] && { echo "out of memory"; exit 1; }; touch up'


@pytest.fixture
def machine(tmp_path, monkeypatch):
    if not BASH or not Path(BASH).exists():
        pytest.skip("no bash here")
    secrets = config.Secrets(_env_file=None, qwen_api_key=KEY)
    monkeypatch.setattr(config, "get_secrets", lambda: secrets)
    names = [f"Qwen4-35B-A3B-UD-Q4_K_M-0000{n}-of-00002.gguf" for n in (1, 2)]
    hashes = tuple(hashlib.sha256(name.encode()).hexdigest() for name in names)
    monkeypatch.setitem(config.QWEN_GGUF_SHA256, "UD-Q4_K_M", hashes)
    (tmp_path / "bin").mkdir()
    for name, body in {**PROGRAMS, "llama-server": LLAMA}.items():
        file = tmp_path / "bin" / name
        file.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8", newline="\n")
        file.chmod(0o755)

    def run(cpu_moe=0, **env):
        (tmp_path / "up").unlink(missing_ok=True)
        before = (
            'export PATH="$PWD/bin:$PATH" HOME_DIR=. LLAMA_SERVER=llama-server WAIT_STEPS=2000\n'
        )
        script = before + vast.start_input("UD-Q4_K_M", False, cpu_moe)
        return subprocess.run(
            [BASH, "-s"],
            input=script.encode(),
            cwd=tmp_path,
            env={**os.environ, **env},
            capture_output=True,
            timeout=60,
            check=False,
        )

    run.folder = tmp_path
    return run


def test_server_script_from_empty_machine_to_ready(machine):
    done = machine()
    text = done.stdout.decode()
    assert done.returncode == 0, text + done.stderr.decode()
    assert "without the key: 401, with the key: 200" in text and "READY" in text
    args = (machine.folder / "args.txt").read_text(encoding="utf-8").split("\n")
    assert args[args.index("--host") + 1] == "127.0.0.1"  # closed from outside
    assert "per_layer_token_embd=CPU" in args and config.QWEN_MODEL in args
    assert KEY not in args and KEY not in text
    assert "--n-cpu-moe" not in args and "loaded in" in text and "first answer in" in text
    downloads = (machine.folder / "downloads.txt").read_text(encoding="utf-8").splitlines()
    assert len(downloads) == 2 and all(config.QWEN_GGUF_REVISION in url for url in downloads)

    assert machine().returncode == 0  # a second start does not download again
    assert len((machine.folder / "downloads.txt").read_text().splitlines()) == 2


@pytest.mark.parametrize(
    ("env", "problem"),
    [
        ({"FREE_MIB": "20000"}, "of free GPU memory"),
        ({"OPEN_SERVER": "1"}, "does not ask for the key, so it is stopped"),
        ({"CRASH": "1"}, "the server did not start"),
    ],
)
def test_server_script_stops_on_problems(machine, env, problem):
    done = machine(**env)
    text = done.stdout.decode()
    assert done.returncode != 0 and problem in text and "READY" not in text


def test_experts_on_the_cpu_only_on_request(machine):
    assert machine(cpu_moe=10).returncode == 0
    args = (machine.folder / "args.txt").read_text(encoding="utf-8").split("\n")
    assert args[args.index("--n-cpu-moe") + 1] == "10"


def test_server_script_deletes_a_damaged_file(machine, monkeypatch):
    monkeypatch.setitem(config.QWEN_GGUF_SHA256, "UD-Q4_K_M", ("0" * 64, "0" * 64))
    done = machine()
    assert done.returncode != 0 and b"wrong checksum" in done.stdout
    assert list((machine.folder / "models").iterdir()) == []


def test_ssh_options_have_no_quotes():
    """ssh on Windows refuses a quoted path: 'invalid quotes' (first rental, 2026-12-29)."""
    command = vast.ssh_command({"ssh_port": 1, "ssh_host": "host"})
    assert not any('"' in part for part in command)


def test_server_finds_its_own_libraries():
    """They are next to llama-server; SSH does not have the path (first rental, 2026-12-29)."""
    script = vast.START_SCRIPT.read_text(encoding="utf-8")
    assert 'LD_LIBRARY_PATH="$(dirname "$LLAMA_SERVER"):' in script
