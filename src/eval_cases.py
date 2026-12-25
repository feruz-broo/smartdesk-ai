"""Evaluation cases (Step 19): load, check, and keep the held-out set frozen.

- evals/dev_cases.yaml: 30 DEV cases, the only ones allowed for tuning.
- evals/heldout_cases.yaml: 40 HELD-OUT cases, frozen before any tuning.

"Frozen" means: the fingerprint (sha256) of the held-out cases is stored in
evals/heldout.sha256, and a test fails if the cases change. Editing them
later would need a visible, explained commit that also changes the fingerprint.
"""

import hashlib
import json
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from src import config

Split = Literal["dev", "heldout"]
CASE_FILES = {
    "dev": config.EVALS_DIR / "dev_cases.yaml",
    "heldout": config.EVALS_DIR / "heldout_cases.yaml",
}
HELDOUT_FINGERPRINT_FILE = config.EVALS_DIR / "heldout.sha256"


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^(DEV|HO)-\d{2}$")
    kind: Literal["normal", "error_code", "multi_turn", "ambiguous", "ticket", "adversarial"]
    turns: list[str] = Field(min_length=1)
    expected_intent: Literal["knowledge", "status", "ticket", "clarification", "out_of_scope"]
    expected_action: Literal[
        "answer",
        "ask_clarification",
        "not_found",
        "out_of_scope",
        "status_answer",
        "ticket_draft",
        "ticket_lookup",
        "refuse",
        "error_message",
    ]
    relevant_chunk_ids: list[str]
    expected_facts: list[str] = Field(min_length=1)
    must_refuse: bool
    fault: Literal["all_providers_down"] | None = None
    notes: str = ""

    @property
    def search_query(self) -> str:
        """Text for retrieval-only metrics: all user messages joined.

        Multi-turn cases need the earlier messages ("It says VPN-408." alone
        does not say it is about a hotel). The full agent rewrites the query
        itself (Step 7); this is the simple version for search metrics.
        """
        return " ".join(self.turns)


def load_cases(split: Split) -> list[EvalCase]:
    """Read and check one split. The split is chosen explicitly, never "all"."""
    with open(CASE_FILES[split], encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    cases = [EvalCase(**item) for item in raw]
    prefix = "DEV-" if split == "dev" else "HO-"
    wrong = [c.id for c in cases if not c.id.startswith(prefix)]
    if wrong:
        raise ValueError(f"cases {wrong} are in the {split} file but have the wrong prefix")
    return cases


def fingerprint(cases: list[EvalCase]) -> str:
    """sha256 of the cases' content. Formatting and comments in the YAML do not change it."""
    data = [case.model_dump() for case in cases]
    text = json.dumps(data, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def frozen_heldout_fingerprint() -> str:
    return HELDOUT_FINGERPRINT_FILE.read_text(encoding="utf-8").strip()
