"""Tests for the ticket and service status tools (temporary SQLite files)."""

import pytest
from pydantic import ValidationError

from src.tools.service_status import lookup_service_status
from src.tools.tickets import create_ticket, get_ticket
from tests.graph_fakes import DRAFT


@pytest.fixture
def db(tmp_path):
    return tmp_path / "tickets.db"


def test_same_key_never_makes_a_second_ticket(db):
    first = create_ticket(**DRAFT, idempotency_key="k1", user_id="ann", path=db)
    again = create_ticket(**DRAFT, idempotency_key="k1", user_id="ann", path=db)
    other = create_ticket(**DRAFT, idempotency_key="k2", user_id="ann", path=db)
    assert first == again
    assert first.ticket_id == "T-000001"
    assert other.ticket_id != first.ticket_id  # a repeat may skip a number, that is fine


def test_users_see_only_their_own_tickets(db):
    ticket = create_ticket(**DRAFT, idempotency_key="k1", user_id="ann", path=db)
    assert get_ticket(ticket.ticket_id, user_id="ann", path=db) == ticket
    assert get_ticket(ticket.ticket_id, user_id="bob", path=db) is None
    assert get_ticket("T-1 OR 1=1", user_id="ann", path=db) is None
    with pytest.raises(PermissionError):
        create_ticket(**DRAFT, idempotency_key="k1", user_id="bob", path=db)


@pytest.mark.parametrize("bad", [{"category": "pizza"}, {"priority": "now"}, {"subject": ""}])
def test_wrong_ticket_arguments_are_refused(db, bad):
    with pytest.raises(ValidationError):
        create_ticket(**{**DRAFT, **bad}, idempotency_key="k", user_id="ann", path=db)
    assert not db.exists()


def test_service_status_by_id_and_alias():
    assert lookup_service_status("vpn").status == "degraded"
    assert lookup_service_status(" Wi-Fi ").service == "wifi"
    assert lookup_service_status("coffee machine") is None
    with pytest.raises(ValidationError):
        lookup_service_status("")
