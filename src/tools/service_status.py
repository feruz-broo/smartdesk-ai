"""lookup_service_status(service) -> status from data/service_status.json.

The file is a made-up fixture: no real system is asked.
"""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src import config


class StatusArgs(BaseModel):
    """Arguments of the tool."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    service: str = Field(min_length=1, max_length=50)


class ServiceStatus(BaseModel):
    service: str
    name: str
    status: str  # operational | degraded | outage | maintenance
    summary: str
    affected: list[str]
    expected_resolution: str | None
    as_of: str


def service_ids(path: Path = config.SERVICE_STATUS_FILE) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [item["service"] for item in data["services"]]


def lookup_service_status(
    service: str, *, path: Path = config.SERVICE_STATUS_FILE
) -> ServiceStatus | None:
    """Find a service by its id, name or alias (any case). None = unknown service."""
    wanted = StatusArgs(service=service).service.lower()
    data = json.loads(path.read_text(encoding="utf-8"))
    for item in data["services"]:
        names = [item["service"], item["name"], *item["aliases"]]
        if wanted in [name.lower() for name in names]:
            return ServiceStatus(as_of=data["as_of"], **item)
    return None
