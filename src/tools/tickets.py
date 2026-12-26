"""create_ticket and get_ticket: mock tickets in a local SQLite file.

- The same idempotency key never creates a second ticket: the column is UNIQUE,
  and a repeated call returns the ticket that already exists.
- user_id comes from the application (the session), never from the LLM.
- create_ticket does not ask for approval itself. The only caller is the graph
  node that runs after the user pressed Approve (src/graph/nodes.py).
"""

import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src import config

TicketCategory = Literal["vpn", "wifi", "email", "printers", "passwords", "software", "other"]
TicketPriority = Literal["low", "medium", "high"]
TICKET_ID_RE = re.compile(r"\bT-(\d{6})\b", re.IGNORECASE)

SCHEMA = """CREATE TABLE IF NOT EXISTS tickets (
    number INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    category TEXT NOT NULL,
    priority TEXT NOT NULL,
    created_at TEXT NOT NULL
)"""


class TicketDraft(BaseModel):
    """What the user sees and approves."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    subject: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=3, max_length=2000)
    category: TicketCategory
    priority: TicketPriority


class CreateTicketArgs(TicketDraft):
    idempotency_key: str = Field(min_length=1, max_length=200)


class Ticket(TicketDraft):
    ticket_id: str
    created_at: str


def add_details(draft: dict, question: str | None, details: str) -> dict:
    """The draft with the user's reply to the question about a missing detail."""
    details = " ".join(details.split())[: config.TICKET_DETAILS_MAX_CHARS]
    if not details:
        return draft
    extra = f"\n{question or ''} {details}".replace("\n ", "\n")
    return {**draft, "description": draft["description"][: 2000 - len(extra)] + extra}


def connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=config.SQLITE_TIMEOUT_SECONDS)
    connection.row_factory = sqlite3.Row
    connection.execute(SCHEMA)
    return connection


def to_ticket(row: sqlite3.Row) -> Ticket:
    fields = {name: row[name] for name in (*TicketDraft.model_fields, "created_at")}
    return Ticket(ticket_id=f"T-{row['number']:06d}", **fields)


def create_ticket(
    subject: str,
    description: str,
    category: str,
    priority: str,
    idempotency_key: str,
    *,
    user_id: str,
    path: Path | None = None,
) -> Ticket:
    """Save a ticket once. A repeat with the same key returns the first ticket."""
    args = CreateTicketArgs(
        subject=subject,
        description=description,
        category=category,
        priority=priority,
        idempotency_key=idempotency_key,
    )
    row = {
        **args.model_dump(),
        "user_id": user_id,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    with closing(connect(path or config.TICKETS_DB)) as db:
        with db:  # one transaction
            db.execute(
                "INSERT INTO tickets (idempotency_key, user_id, subject, description, category,"
                " priority, created_at) VALUES (:idempotency_key, :user_id, :subject,"
                " :description, :category, :priority, :created_at)"
                " ON CONFLICT (idempotency_key) DO NOTHING",
                row,
            )
        saved = db.execute(
            "SELECT * FROM tickets WHERE idempotency_key = ? AND user_id = ?",
            (args.idempotency_key, user_id),
        ).fetchone()
    if saved is None:
        raise PermissionError("this idempotency key belongs to another user")
    return to_ticket(saved)


def get_ticket(ticket_id: str, *, user_id: str, path: Path | None = None) -> Ticket | None:
    """The user's own ticket. None both for unknown tickets and for other people's."""
    match = TICKET_ID_RE.fullmatch(ticket_id.strip())
    if not match:
        return None
    with closing(connect(path or config.TICKETS_DB)) as db:
        row = db.execute(
            "SELECT * FROM tickets WHERE number = ? AND user_id = ?", (int(match[1]), user_id)
        ).fetchone()
    return to_ticket(row) if row else None
