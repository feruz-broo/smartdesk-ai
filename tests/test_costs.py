"""Step 21: the cost formulas (scripts/cost_report.py)."""

import csv

import pytest

from scripts.cost_report import LEDGER, break_even, by_service, monthly, monthly_table
from src import config


def test_month_prices():
    api, always, office = monthly(100, api=0.001, helper=0.0002, gpu=0.5, outside=0.5)
    assert api == pytest.approx(0.1)
    assert always == pytest.approx(365 + 0.02)
    assert office == pytest.approx(88 + 0.01 + 0.05)


def test_break_even():
    assert break_even(100, api_usd=0.003, helper_usd=0.001) == pytest.approx(50_000)
    assert break_even(100, api_usd=0.001, helper_usd=0.001) is None  # nothing is saved


def test_no_break_even_in_the_table(monkeypatch):
    monkeypatch.setattr(config, "COST_PER_QUESTION_WITH_QWEN_USD", 1.0)
    assert "never" in monthly_table()


def test_ledger_can_be_added_up():
    with open(LEDGER, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert all(None not in row and row["date"] and row["evidence"] for row in rows)
    assert sum(by_service(rows).values()) == pytest.approx(sum(float(r["subtotal"]) for r in rows))
