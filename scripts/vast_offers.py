"""Show live Vast.ai GPU offers with the real hourly price (GPU + our disk size).

Read-only and free: uses the public offer search, no API key, rents nothing.
Run from the project root:
    python scripts/vast_offers.py                 # 24, 32, 48 and 80 GB classes
    python scripts/vast_offers.py --vram 48 --limit 10
    python scripts/vast_offers.py --csv docs/gpu_offers_snapshot.csv

How the price is counted (Vast.ai docs, read 2026-12-25):
- GPU time is billed per second while the instance runs (dph_base, $/hour).
- Disk is billed while the instance exists, also when stopped: delete it to stop paying.
  The API gives storage_cost in $/GB per month (720 hours).
- Internet traffic is billed per byte, separately (inet_down_cost, $/GB).
"""

import argparse
import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

HOURS_PER_MONTH = 720
VRAM_CLASSES_GB = (24, 32, 48, 80)
DOWNLOAD_GB = config.QWEN_GGUF_SIZE_GB["UD-Q4_K_M"] + config.QWEN_GGUF_SIZE_GB["UD-Q5_K_M"]


def search(vram_gb: int, limit: int) -> list[dict]:
    """Cheapest verified, single-GPU, on-demand offers with this much VRAM."""
    query = {
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "num_gpus": {"eq": 1},
        "gpu_ram": {"gte": (vram_gb - 3) * 1024, "lte": (vram_gb + 2) * 1024},
        "reliability2": {"gte": config.VAST_MIN_RELIABILITY},
        "disk_space": {"gte": config.VAST_DISK_GB},
        "inet_down": {"gte": 300},
        "cpu_ram": {"gte": 30 * 1024},
        "cuda_max_good": {"gte": config.QWEN_MIN_CUDA},  # older drivers cannot run our image
        "type": "on-demand",
        "order": [["dph_total", "asc"]],
        "limit": limit,
    }
    response = httpx.get(
        config.VAST_SEARCH_URL,
        params={"q": json.dumps(query)},
        timeout=config.VAST_TIMEOUT_SECONDS,
        headers={"User-Agent": "smartdesk-gpu-check"},
    )
    response.raise_for_status()
    return response.json()["offers"]


def summarize(offer: dict) -> dict:
    disk_per_hour = config.VAST_DISK_GB * offer["storage_cost"] / HOURS_PER_MONTH
    return {
        "id": offer["id"],
        "gpu": offer["gpu_name"],
        "vram_gb": round(offer["gpu_ram"] / 1024),
        "cuda": offer.get("cuda_max_good"),
        "mem_bw_gbs": round(offer.get("gpu_mem_bw") or 0),
        "price_search_h": round(offer["dph_total"], 3),
        "price_real_h": round(offer["dph_base"] + disk_per_hour, 3),
        "download_usd": round(DOWNLOAD_GB * offer["inet_down_cost"], 2),
        "reliability": round(offer["reliability2"], 4),
        "disk_gb": round(offer["disk_space"]),
        "inet_down_mbps": round(offer["inet_down"]),
        "cpu_ram_gb": round(offer["cpu_ram"] / 1024),
        "max_days": round(offer.get("duration", 0) / 86400),
        "location": offer.get("geolocation") or "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vram", type=int, choices=VRAM_CLASSES_GB)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--csv", type=Path, help="also save the rows to this CSV file")
    args = parser.parse_args()

    fetched = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    print(f"Vast.ai offers fetched {fetched}; real price = GPU + {config.VAST_DISK_GB} GB disk")
    print(f"download_usd = traffic for {DOWNLOAD_GB:.0f} GB (Q4 + Q5 model files)\n")

    rows = []
    for vram in (args.vram,) if args.vram else VRAM_CLASSES_GB:
        try:
            offers = search(vram, args.limit)
        except httpx.HTTPError as error:
            sys.exit(f"Cannot read Vast.ai offers: {error}")
        print(f"== {vram} GB (sorted by real price)")
        class_rows = sorted((summarize(o) for o in offers), key=lambda r: r["price_real_h"])
        for row in class_rows:
            row["fetched"] = fetched
            rows.append(row)
            print(
                f"  {row['gpu']:15} ${row['price_real_h']:.3f}/h (search ${row['price_search_h']:.3f})"
                f"  download ${row['download_usd']:.2f}  rel {row['reliability']:.4f}"
                f"  {row['mem_bw_gbs']} GB/s  {row['inet_down_mbps']} Mb/s"
                f"  CUDA {row['cuda']}  RAM {row['cpu_ram_gb']} GB  max {row['max_days']} d  {row['location']}"
                f"  id {row['id']}"
            )
        print()

    if args.csv and rows:
        with args.csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
