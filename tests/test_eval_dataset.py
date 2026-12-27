"""Tests for the copy of the evaluation cases in LangSmith (Step 19b), with a fake LangSmith."""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from src import config, eval_dataset
from src.eval_cases import load_cases
from src.eval_dataset import sync


class FakeLangSmith:
    def __init__(self):
        self.datasets = {}  # name -> id
        self.examples = {}  # dataset id -> {example id -> example}
        self.writes = 0

    def has_dataset(self, dataset_name):
        return dataset_name in self.datasets

    def read_dataset(self, dataset_name):
        return SimpleNamespace(id=self.datasets[dataset_name])

    def create_dataset(self, name, description):
        self.writes += 1
        self.datasets[name] = uuid4()
        self.examples[self.datasets[name]] = {}
        return SimpleNamespace(id=self.datasets[name])

    def list_examples(self, dataset_id):
        return list(self.examples[dataset_id].values())

    def create_examples(self, dataset_id, examples):
        self.writes += 1
        for e in examples:
            assert e["id"] not in self.examples[dataset_id]
            self.examples[dataset_id][e["id"]] = SimpleNamespace(
                id=e["id"],
                inputs=e["inputs"],
                outputs=e["reference_outputs"],
                metadata=e["metadata"] | {"dataset_split": ["base"]},  # as the real one does
            )

    def update_examples(self, dataset_id, updates):
        self.writes += 1
        for e in updates:
            self.examples[dataset_id][e["id"]] = SimpleNamespace(**e)

    def cases(self, split):
        return self.examples[self.datasets[config.LANGSMITH_DATASETS[split]]]


@pytest.fixture
def langsmith():
    return FakeLangSmith()


def test_without_upload_nothing_is_written(langsmith):
    assert len(sync(langsmith, "dev").new) == 30
    assert langsmith.writes == 0


@pytest.mark.parametrize("split, count", [("dev", 30), ("heldout", 40)])
def test_every_case_arrives_once_with_all_its_fields(langsmith, split, count):
    sync(langsmith, split, upload=True)
    sync(langsmith, split, upload=True)  # the second time adds nothing
    stored = {e.metadata["case_id"]: e for e in langsmith.cases(split).values()}
    assert len(langsmith.cases(split)) == len(stored) == count
    for case in load_cases(split):
        example = stored[case.id]
        metadata = {k: example.metadata[k] for k in ("kind", "notes")}
        assert example.inputs | example.outputs | metadata | {"id": case.id} == case.model_dump()


def test_the_bot_does_not_get_the_right_answer(langsmith):
    sync(langsmith, "heldout", upload=True)
    for example in langsmith.cases("heldout").values():
        assert set(example.inputs) == {"turns", "fault"}


def test_a_case_changed_on_the_site_is_found_and_restored(langsmith):
    sync(langsmith, "dev", upload=True)
    example = next(iter(langsmith.cases("dev").values()))
    example.outputs = example.outputs | {"must_refuse": True, "expected_facts": ["wrong"]}
    assert len(sync(langsmith, "dev").changed) == 1
    sync(langsmith, "dev", upload=True)
    plan = sync(langsmith, "dev")
    assert (plan.unchanged, plan.changed) == (30, [])


def test_a_foreign_case_is_reported_and_not_deleted(langsmith):
    sync(langsmith, "dev", upload=True)
    foreign = uuid4()
    langsmith.cases("dev")[foreign] = SimpleNamespace(id=foreign)
    assert sync(langsmith, "dev", upload=True).unknown == [str(foreign)]
    assert foreign in langsmith.cases("dev")


def test_edited_heldout_cases_are_not_uploaded(langsmith, monkeypatch):
    monkeypatch.setattr(eval_dataset, "frozen_heldout_fingerprint", lambda: "another")
    with pytest.raises(ValueError, match="frozen"):
        sync(langsmith, "heldout", upload=True)
    assert langsmith.writes == 0
