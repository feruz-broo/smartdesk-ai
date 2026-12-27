"""The evaluation cases as LangSmith datasets (Step 19b, docs/langsmith.md).

The YAML files in evals/ are the original, LangSmith holds a copy. The copy goes one way only:
- a case that is missing there is added, a case that differs is overwritten;
- nothing is ever deleted: a case that exists only in LangSmith is reported;
- held-out cases are copied only while they match their frozen fingerprint.
"""

from dataclasses import dataclass, field
from uuid import NAMESPACE_URL, UUID, uuid5

from langsmith import Client

from src import config
from src.eval_cases import EvalCase, Split, fingerprint, frozen_heldout_fingerprint, load_cases

DESCRIPTIONS = {
    "dev": "30 cases for tuning. Copy of evals/dev_cases.yaml.",
    "heldout": "40 frozen cases, only for the final comparison, never for tuning. "
    "Copy of evals/heldout_cases.yaml.",
}


@dataclass
class Plan:
    new: list[dict] = field(default_factory=list)
    changed: list[dict] = field(default_factory=list)
    unchanged: int = 0
    unknown: list[str] = field(default_factory=list)  # only in LangSmith


def to_example(case: EvalCase, dataset_id: UUID) -> dict:
    """inputs = what the bot gets, outputs = what is right. The bot never sees the outputs."""
    data = case.model_dump()
    inputs = {"turns": data.pop("turns"), "fault": data.pop("fault")}
    metadata = {name: data.pop(name) for name in ("kind", "notes")}
    metadata["case_id"] = data.pop("id")
    return {
        "id": uuid5(NAMESPACE_URL, f"{dataset_id}/{case.id}"),  # same case, same ID: no doubles
        "inputs": inputs,
        "outputs": data,
        "metadata": metadata,
    }


def make_plan(client: Client, dataset_id: UUID, cases: list[EvalCase]) -> Plan:
    """Compare only, change nothing."""
    there = {example.id: example for example in client.list_examples(dataset_id=dataset_id)}
    plan = Plan()
    for case in cases:
        example = to_example(case, dataset_id)
        old = there.pop(example["id"], None)
        if old is None:
            plan.new.append(example)
        elif is_same(old, example):
            plan.unchanged += 1
        else:
            plan.changed.append(example)
    plan.unknown = [str(example_id) for example_id in there]
    return plan


def is_same(old, example: dict) -> bool:
    metadata = old.metadata or {}  # LangSmith adds fields of its own, for example the split
    return (
        old.inputs == example["inputs"]
        and old.outputs == example["outputs"]
        and all(metadata.get(name) == value for name, value in example["metadata"].items())
    )


def sync(client: Client, split: Split, upload: bool = False) -> Plan:
    cases = load_cases(split)
    if split == "heldout" and fingerprint(cases) != frozen_heldout_fingerprint():
        raise ValueError("the held-out cases are not the frozen ones; nothing was uploaded")
    name = config.LANGSMITH_DATASETS[split]
    if client.has_dataset(dataset_name=name):
        dataset_id = client.read_dataset(dataset_name=name).id
    elif upload:
        dataset_id = client.create_dataset(name, description=DESCRIPTIONS[split]).id
    else:
        return Plan(new=[to_example(case, UUID(int=0)) for case in cases])

    plan = make_plan(client, dataset_id, cases)
    if upload and plan.new:
        examples = [
            {"reference_outputs" if key == "outputs" else key: value for key, value in new.items()}
            for new in plan.new
        ]
        client.create_examples(dataset_id=dataset_id, examples=examples)
    if upload and plan.changed:
        client.update_examples(dataset_id=dataset_id, updates=plan.changed)
    return plan
