"""Tests for scripts/vast_offers.py. No real Vast.ai calls."""

import importlib.util
import json
from pathlib import Path

import pytest

from src import config

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "vast_offers.py"
spec = importlib.util.spec_from_file_location("vast_offers", SCRIPT)
vast_offers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vast_offers)

OFFER = {
    "id": 1,
    "gpu_name": "RTX A6000",
    "gpu_ram": 49140,
    "gpu_mem_bw": 685.4,
    "dph_base": 0.40,
    "dph_total": 0.4044,
    "storage_cost": 0.36,  # $/GB per month
    "inet_down_cost": 0.01,  # $/GB
    "reliability2": 0.99851,
    "disk_space": 384.2,
    "inet_down": 8203.1,
    "cpu_ram": 48128,
    "duration": 24 * 86400,
    "geolocation": "Delaware, US",
}


def test_real_price_adds_our_disk_size():
    row = vast_offers.summarize(OFFER)
    disk_per_hour = config.VAST_DISK_GB * 0.36 / 720
    assert row["price_real_h"] == pytest.approx(0.40 + disk_per_hour, abs=0.001)
    assert row["price_search_h"] == 0.404
    assert row["vram_gb"] == 48
    assert row["max_days"] == 24


def test_download_cost_is_q4_plus_q5_files():
    row = vast_offers.summarize(OFFER)
    expected = (35.18 + 42.38) * 0.01
    assert row["download_usd"] == pytest.approx(expected, abs=0.01)


def test_search_sends_filters_and_timeout(monkeypatch):
    seen = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"offers": [OFFER]}

    def fake_get(url, params, timeout, headers):
        seen.update(url=url, query=json.loads(params["q"]), timeout=timeout)
        return Response()

    monkeypatch.setattr(vast_offers.httpx, "get", fake_get)
    assert vast_offers.search(48, limit=3) == [OFFER]
    query = seen["query"]
    assert seen["url"] == config.VAST_SEARCH_URL
    assert seen["timeout"] == config.VAST_TIMEOUT_SECONDS
    assert query["verified"] == {"eq": True}
    assert query["type"] == "on-demand"
    assert query["gpu_ram"] == {"gte": 45 * 1024, "lte": 50 * 1024}
    assert query["disk_space"] == {"gte": config.VAST_DISK_GB}
    assert query["cuda_max_good"] == {"gte": config.QWEN_MIN_CUDA}
    assert query["limit"] == 3
