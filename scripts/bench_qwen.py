"""Step 15: compare Qwen variants on the rented server (docs/benchmark.md).

It rents nothing. The server must be rented already: python deploy/vast.py rent OFFER_ID
    python scripts/bench_qwen.py run                     all setups, one after another (GPU time)
    python scripts/bench_qwen.py run --setups q4         only this one
    python scripts/bench_qwen.py run --local home        a server on this computer, a rehearsal
After `python deploy/vast.py destroy`:
    python scripts/bench_qwen.py judge --max-usd 0.05    PAID: DeepSeek checks the answers
    python scripts/bench_qwen.py report                  table and evals/quant_benchmark.csv
"""

import argparse
import csv
import json
import statistics
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from openai import OpenAI, OpenAIError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deploy import vast
from src import config
from src.bench import dev_cases, load_prompts, run_rounds, summarize
from src.exam import judge
from src.providers import open_providers
from src.providers.base import Provider, ProviderError
from src.tracing import commit

RESULTS = config.EVALS_DIR / "results"
TABLE = config.EVALS_DIR / "quant_benchmark.csv"
SERVER = f"http://127.0.0.1:{config.QWEN_LOCAL_PORT}"
GPU_MEMORY = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500"
# Facts about the machine and the server, one "name=value" per line.
FACTS = r"""
echo "load_seconds=$(cat /root/load_seconds)"
status=/proc/$(cat /root/llama-server.pid)/status
echo "ram_peak_gb=$(awk '/VmHWM/ {printf "%.1f", $2/1e6}' $status)"
echo "ram_own_gb=$(awk '/RssAnon/ {printf "%.1f", $2/1e6}' $status)"
echo "gpu=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
echo "cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(nproc) threads"
"""


def result_file(name: str) -> Path:
    return RESULTS / f"bench_{name}.json"


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


class GpuMemory:
    """The largest GPU memory seen while the block runs, in MiB, asked twice a second."""

    def __init__(self, command: list[str]):
        self.command, self.peak = command, 0

    def __enter__(self):
        self.process = subprocess.Popen(
            self.command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True
        )
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()
        return self

    def read(self) -> None:
        for line in self.process.stdout:
            if line.strip().isdigit():
                self.peak = max(self.peak, int(line))

    def __exit__(self, *error) -> None:
        self.process.terminate()
        self.reader.join(timeout=5)


def wait_for_server(seconds: float = 60) -> float:
    """Wait until the server answers; returns the time of one empty round trip."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            if httpx.get(f"{SERVER}/health", timeout=5).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if time.monotonic() > deadline:
            raise vast.DeployError("the server does not answer through the tunnel")
        time.sleep(1)
    times = []
    with httpx.Client(timeout=10) as client:
        for _ in range(6):
            started = time.perf_counter()
            client.get(f"{SERVER}/health")
            times.append(time.perf_counter() - started)
    return round(statistics.median(times[1:]), 3)  # the first one also opens the connection


def measure(name: str, gpu_command: list[str], rounds: int) -> dict:
    round_trip = wait_for_server()
    key = config.get_secrets().qwen_api_key.get_secret_value()
    client = OpenAI(api_key=key, base_url=f"{SERVER}/v1", max_retries=0)
    print(f"{name}: measuring, {rounds} rounds of {len(load_prompts())} prompts")
    with GpuMemory(gpu_command) as memory:
        records = run_rounds(client, rounds)
    about = {
        "setup": name,
        "date": datetime.now(UTC).isoformat(timespec="minutes"),
        "commit": commit(),
        "network_round_trip_s": round_trip,
        "vram_peak_mib": memory.peak,
        "rounds": rounds,
    }
    return {"about": about, "summary": summarize(records), "records": records}


def read_facts(instance: dict) -> dict:
    command = [*vast.ssh_command(instance), "bash -s"]
    done = subprocess.run(command, input=FACTS.encode(), capture_output=True, check=False)
    lines = done.stdout.decode(errors="replace").splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line)


def run_rented(names: list[str], rounds: int) -> None:
    for name in names:
        if result_file(name).exists():
            print(f"{name}: already measured, skipped ({result_file(name).name})")
            continue
        variant, cpu_moe = config.BENCH_SETUPS[name]
        # A new server process without a warm-up question: the first request is cold.
        vast.start(variant, False, cpu_moe, warm_up=False)
        instance = vast.our_instance()
        with subprocess.Popen(vast.tunnel_command(instance), stdin=subprocess.DEVNULL) as tunnel:
            try:
                data = measure(name, [*vast.ssh_command(instance), GPU_MEMORY], rounds)
                facts = read_facts(instance)
            finally:
                tunnel.terminate()
        data["about"].update(
            facts,
            variant=variant,
            cpu_moe=cpu_moe,
            context=config.QWEN_CONTEXT_TOKENS,
            image=config.QWEN_SERVER_IMAGE.split("@")[0],
            server=instance["id"],
            usd_per_hour=round(instance.get("dph_total") or 0, 3),
        )
        save(result_file(name), data)
        print(f"{name}: saved {result_file(name).name}")


def run_local(name: str, rounds: int) -> None:
    """A rehearsal at home. The file name keeps it out of the report."""
    data = measure(f"local-{name}", GPU_MEMORY.split(), rounds)
    save(RESULTS / f"local_{name}.json", data)
    print(json.dumps(data["summary"], indent=2))


def judge_file(path: Path, model: Provider, left_usd: float) -> float:
    """Judge the first-round answers that have no verdict yet. Returns what it cost."""
    data, spent = json.loads(path.read_text(encoding="utf-8")), 0.0
    prompts, cases = {prompt.id: prompt for prompt in load_prompts()}, dev_cases()
    for record in data["records"]:
        found = record.get("check") or {}
        if record["round"] != 1 or "citations" not in found or "verdict" in record:
            continue
        if spent >= left_usd:
            print("the money limit is reached; run judge again to go on")
            break
        case = cases[prompts[record["id"]].case]
        result = {"answer": found["answer"], "citations": found["citations"]}
        verdict, cost = judge(model, case.turns, result, case.expected_facts)
        spent += cost
        if "error" not in verdict:
            record["verdict"] = verdict
        data["about"]["judge_usd"] = round(data["about"].get("judge_usd", 0) + cost, 6)
        save(path, data)  # paid work is never lost
    return spent


def quality(data: dict) -> dict:
    """Right = at least 2/3 of the facts and nothing against them: the rule of the exam."""
    verdicts = [record["verdict"] for record in data["records"] if "verdict" in record]
    right = [
        sum(v["facts"]) >= len(v["facts"]) * config.EXAM_FACTS_SHARE and not v["contradicts"]
        for v in verdicts
    ]
    return {
        "judged": len(verdicts),
        "answers_right": round(sum(right) / len(right), 4) if right else "",
        "supported": round(sum(v["supported"] for v in verdicts) / len(right), 4) if right else "",
    }


def rows() -> list[dict]:
    found = []
    for name, (variant, cpu_moe) in config.BENCH_SETUPS.items():
        if not result_file(name).exists():
            continue
        data = json.loads(result_file(name).read_text(encoding="utf-8"))
        about = data["about"]
        found.append(
            {
                "setup": name,
                "variant": variant,
                "cpu_moe_layers": cpu_moe,
                "file_gb": config.QWEN_GGUF_SIZE_GB[variant],
                "gpu_file_gb": config.QWEN_GGUF_GPU_GB[variant],
                **{key: about.get(key, "") for key in ("gpu", "cpu", "usd_per_hour", "context")},
                "vram_peak_gib": round(about["vram_peak_mib"] / 1024, 1),
                **{key: about.get(key, "") for key in ("ram_peak_gb", "ram_own_gb")},
                "load_seconds": about.get("load_seconds", ""),
                "network_round_trip_s": about["network_round_trip_s"],
                **data["summary"],
                **quality(data),
            }
        )
    return found


def report() -> int:
    table = rows()
    if not table:
        print("nothing is measured yet")
        return 1
    with open(TABLE, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print("| | " + " | ".join(row["setup"] for row in table) + " |")
    print("|---" * (len(table) + 1) + "|")
    for key in list(table[0])[1:]:
        print(f"| {key} | " + " | ".join(str(row[key]) for row in table) + " |")
    print(f"\nWrote {TABLE}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("run", help="measure (needs a running or rented server)")
    command.add_argument("--setups", nargs="+", choices=config.BENCH_SETUPS)
    command.add_argument("--local", metavar="NAME", help="a server on this computer")
    command.add_argument("--rounds", type=int, default=config.BENCH_ROUNDS)
    command = commands.add_parser("judge", help="PAID: DeepSeek checks the answers")
    command.add_argument("--max-usd", type=float, required=True)
    commands.add_parser("report", help="table and CSV, free")
    args = parser.parse_args()

    if args.command == "report":
        return report()
    if args.command == "judge":
        spent, model = 0.0, open_providers()["deepseek"]
        for name in config.BENCH_SETUPS:
            if result_file(name).exists():
                spent += judge_file(result_file(name), model, args.max_usd - spent)
        print(f"Judge: ${spent:.5f}")
        return 0
    try:
        if args.local:
            run_local(args.local, args.rounds)
        else:
            run_rented(args.setups or list(config.BENCH_SETUPS), args.rounds)
    finally:
        if not args.local:
            print("PAYMENT IS STILL RUNNING. If the work is over: python deploy/vast.py destroy")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (vast.DeployError, ProviderError, OpenAIError, httpx.HTTPError) as problem:
        sys.exit(f"Stopped: {problem}")
