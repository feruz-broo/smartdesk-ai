"""Rent a GPU on Vast.ai, start Qwen there, delete the server (Step 12c, docs/deployment.md).

`rent` costs money and asks first. The other commands do not buy anything.
Run from the project root:
    python scripts/vast_offers.py --vram 48      find an offer (free)
    python deploy/vast.py rent 12345             PAID: rent it, asks for "yes"
    python deploy/vast.py start                  download the model and start the server
    python deploy/vast.py tunnel                 connect this computer to the server
    python deploy/vast.py status                 what is running and what it cost so far
    python deploy/vast.py destroy                delete the server, payment stops

Tested with a real rental on 2026-12-29 (Step 13).
"""

import argparse
import json
import shlex
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.vast_offers import search, summarize
from src import config

STATE_DIR = Path(__file__).resolve().parent / ".state"  # not in Git
START_SCRIPT = Path(__file__).resolve().parent / "start_qwen.sh"
LABEL = "smartdesk-qwen"
DEAD = ("exited", "unknown", "offline")  # Vast.ai docs: these never become "running"


class DeployError(RuntimeError):
    """A problem to show to the user as one line."""


# ---- Vast.ai API ----------------------------------------------------------


def api(method: str, path: str, body: dict | None = None) -> dict:
    key = config.get_secrets().vast_api_key.get_secret_value()
    if not key:
        raise DeployError("VAST_API_KEY is empty, put it in .env")
    try:
        response = httpx.request(
            method,
            f"{config.VAST_API_URL}{path}",
            json=body,
            headers={"Authorization": f"Bearer {key}"},
            timeout=config.VAST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as error:
        raise DeployError(f"Vast.ai refused: HTTP {error.response.status_code}") from None
    except (httpx.HTTPError, json.JSONDecodeError) as error:
        raise DeployError(f"Vast.ai did not answer ({type(error).__name__})") from None


def our_instances() -> list[dict]:
    """Every server on the account that this script created, also a forgotten one."""
    found, token = [], None
    while True:
        page = api("GET", "/v1/instances/" + (f"?after_token={token}" if token else ""))
        found += [i for i in page.get("instances") or [] if i.get("label") == LABEL]
        token = page.get("next_token")
        if not token:
            return found


def our_instance() -> dict:
    instances = our_instances()
    if not instances:
        raise DeployError("no server is rented")
    return instances[0]


# ---- commands -------------------------------------------------------------


def find_offer(offer_id: int) -> dict:
    """The offer with its real price. Refuse a machine on which Qwen cannot start."""
    offers = {offer["id"]: offer for vram in (32, 48) for offer in search(vram, 60)}
    if offer_id not in offers:
        raise DeployError(
            f"offer {offer_id} is gone or does not fit (32 or 48 GB, "
            f"CUDA {config.QWEN_MIN_CUDA} or newer); search again"
        )
    return offers[offer_id]


def self_destroy_script(hours: float) -> str:
    """Runs on the server: delete it after `hours`, even if we forget or lose the connection."""
    return (
        f"nohup sh -c 'sleep {round(hours * 3600)}; while true; do "
        'curl -s -m 30 -X DELETE -H "Authorization: Bearer $CONTAINER_API_KEY" '
        f'"{config.VAST_API_URL}/v0/instances/$CONTAINER_ID/"; sleep 60; done\' '
        ">/dev/null 2>&1 &"
    )


def rent(offer_id: int, hours: float) -> None:
    if our_instances():
        raise DeployError("a server is already rented; see: python deploy/vast.py status")
    row = summarize(find_offer(offer_id))
    price = row["price_real_h"]
    print(f"{row['gpu']}, {row['vram_gb']} GB, {row['location']}")
    print(f"${price:.3f} per hour, up to ${price * hours:.2f} for {hours:g} hours,")
    print(f"plus model download, up to ${row['download_usd']:.2f}")
    if input('Rent it and pay? Type "yes": ').strip() != "yes":
        raise DeployError("nothing was rented")

    reply = api(
        "PUT",
        f"/v0/asks/{offer_id}/",
        {
            "image": config.QWEN_SERVER_IMAGE,
            "label": LABEL,
            "disk": config.VAST_DISK_GB,
            "runtype": "ssh_proxy",  # opens no ports on the server
            "target_state": "running",
            "cancel_unavail": True,  # an error instead of a stopped server that costs money
            "onstart": self_destroy_script(hours),
        },
    )
    if not reply.get("success"):
        raise DeployError("Vast.ai did not create the server; check: python deploy/vast.py status")
    STATE_DIR.mkdir(exist_ok=True)
    (STATE_DIR / "known_hosts").unlink(missing_ok=True)  # a new server has a new identity
    rented = {"id": reply["new_contract"], "price_h": price, "hours": hours, "gpu": row["gpu"]}
    (STATE_DIR / "server.json").write_text(json.dumps(rented), encoding="utf-8")
    print(f"Rented: server {reply['new_contract']}. PAYMENT IS RUNNING.")
    print("Next: python deploy/vast.py start")


def wait_until_running() -> dict:
    deadline = time.monotonic() + config.VAST_START_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        instance = our_instance()
        status = instance.get("actual_status")
        if status == "running":
            return instance
        # Vast.ai stops a machine that could not load the image; it would say "loading" for ever.
        gave_up = instance.get("intended_status") == "stopped"
        if status in DEAD or gave_up:
            break
        print(f"Server is {status or 'being created'}, waiting...")
        time.sleep(15)
    raise DeployError("the server does not start; delete it: python deploy/vast.py destroy")


def ssh_command(instance: dict, *extra: str) -> list[str]:
    return [
        "ssh",
        *("-p", str(instance["ssh_port"])),
        *("-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30"),
        *("-o", "StrictHostKeyChecking=accept-new"),
        *("-o", f"UserKnownHostsFile={(STATE_DIR / 'known_hosts').as_posix()}"),
        *extra,
        f"root@{instance['ssh_host']}",
    ]


def start_input(variant: str, public: bool, cpu_moe: int = 0, warm_up: bool = True) -> str:
    """What the server's bash reads: the settings, then deploy/start_qwen.sh."""
    key = config.get_secrets().qwen_api_key.get_secret_value()
    if len(key) < 32:
        raise DeployError(
            "QWEN_API_KEY in .env is empty or too short. Make one:\n"
            '  python -c "import secrets; print(secrets.token_urlsafe(32))"'
        )
    need_gb = config.QWEN_GGUF_GPU_GB[variant] * 1e9 / 2**30 + config.QWEN_FREE_VRAM_GB
    settings = {
        "QWEN_API_KEY": key,
        "QWEN_REPO": config.QWEN_GGUF_REPO,
        "QWEN_REVISION": config.QWEN_GGUF_REVISION,
        "QWEN_VARIANT": variant,
        "QWEN_SHA_1": config.QWEN_GGUF_SHA256[variant][0],
        "QWEN_SHA_2": config.QWEN_GGUF_SHA256[variant][1],
        "QWEN_MODEL": config.QWEN_MODEL,
        "QWEN_CONTEXT": config.QWEN_CONTEXT_TOKENS,
        "QWEN_NEED_MIB": round(need_gb * 1024),
        "QWEN_PUBLIC": int(public),
        "QWEN_CPU_MOE": cpu_moe,
        "QWEN_WARM_UP": int(warm_up),
    }
    lines = [f"{name}={shlex.quote(str(value))}" for name, value in settings.items()]
    return "\n".join(lines) + "\n" + START_SCRIPT.read_text(encoding="utf-8")


def start(variant: str, public: bool, cpu_moe: int = 0, warm_up: bool = True) -> None:
    script = start_input(variant, public, cpu_moe, warm_up)  # check the key before waiting
    instance = wait_until_running()
    STATE_DIR.mkdir(exist_ok=True)
    print("Connecting. The first start downloads the model and takes several minutes.")
    # bytes, not text: Windows would turn \n into \r\n and bash would not understand it
    done = subprocess.run([*ssh_command(instance), "bash -s"], input=script.encode(), check=False)
    if done.returncode:
        raise DeployError(
            "start failed, see above. PAYMENT IS STILL RUNNING: start again or destroy"
        )
    if public:
        print("Put the PUBLIC ADDRESS above into .env as QWEN_BASE_URL.")
    else:
        print(f"Put into .env: QWEN_BASE_URL=http://localhost:{config.QWEN_LOCAL_PORT}/v1")
        print("Then keep this open in another terminal: python deploy/vast.py tunnel")


def tunnel_command(instance: dict) -> list[str]:
    forward = f"127.0.0.1:{config.QWEN_LOCAL_PORT}:127.0.0.1:8080"
    return ssh_command(instance, "-N", "-o", "ExitOnForwardFailure=yes", "-L", forward)


def tunnel() -> None:
    print("Tunnel is open while this runs. Ctrl+C closes it; the server keeps running and costing.")
    subprocess.run(tunnel_command(our_instance()), check=False)


def cost_so_far(instance: dict) -> tuple[float, float]:
    """Hours since the start and dollars for them, without the download traffic."""
    file = STATE_DIR / "server.json"
    rented = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    price = rented.get("price_h") if rented.get("id") == instance["id"] else None
    hours = max(0.0, time.time() - (instance.get("start_date") or time.time())) / 3600
    return hours, hours * (price or instance.get("dph_total") or 0)


def status() -> None:
    instances = our_instances()
    if not instances:
        print("No server is rented, nothing is being paid.")
    for instance in instances:
        hours, usd = cost_so_far(instance)
        print(
            f"Server {instance['id']}: {instance.get('actual_status')}, {instance.get('gpu_name')}"
        )
        print(f"{hours:.1f} hours, about ${usd:.2f} without download traffic. PAYMENT IS RUNNING.")


def destroy() -> None:
    instances = our_instances()
    if not instances:
        print("No server is rented, nothing to delete.")
        return
    for instance in instances:
        hours, usd = cost_so_far(instance)
        api("DELETE", f"/v0/instances/{instance['id']}/")
        today = datetime.now(UTC).date().isoformat()
        print("Row for docs/cost_ledger.csv (check the sum in the Vast.ai billing page):")
        print(
            f"{today},Vast.ai,{instance.get('gpu_name')},{hours:.2f} h,see config,{usd:.2f},"
            f"Qwen server,server {instance['id']}; without download traffic"
        )
    for _ in range(6):  # do not trust the reply: look at the account
        if not our_instances():
            print("Deleted. Payment has stopped.")
            return
        time.sleep(5)
    raise DeployError(
        "THE SERVER IS STILL THERE. Delete it by hand: https://cloud.vast.ai/instances/"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("rent", help="PAID: rent an offer")
    command.add_argument("offer_id", type=int)
    command.add_argument("--hours", type=float, default=config.VAST_MAX_HOURS)
    command = commands.add_parser("start", help="download the model and start the server")
    command.add_argument("--variant", choices=config.QWEN_GGUF_SHA256, default="UD-Q4_K_M")
    command.add_argument("--public", action="store_true", help="also make an https address")
    command.add_argument("--cpu-moe", type=int, default=0, help="layers with experts on the CPU")
    for name in ("tunnel", "status", "destroy"):
        commands.add_parser(name)
    args = vars(parser.parse_args())
    try:
        globals()[args.pop("command")](**args)
    except (DeployError, httpx.HTTPError) as error:
        sys.exit(f"Stopped: {error}")
    except KeyboardInterrupt:
        sys.exit("\nInterrupted. A rented server keeps costing: python deploy/vast.py status")


if __name__ == "__main__":
    main()
