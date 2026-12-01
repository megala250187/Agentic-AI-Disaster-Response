"""Immutable audit event schema for telemetry, agent decisions, and HITL reviews."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class AuditEventType(StrEnum):
    """Standardized audit event classifications."""

    AUTH_LOGIN = "AUTH_LOGIN"
    TELEMETRY_INGESTED = "TELEMETRY_INGESTED"
    TELEMETRY_REJECTED = "TELEMETRY_REJECTED"
    INCIDENT_CREATED = "INCIDENT_CREATED"
    INCIDENT_UPDATED = "INCIDENT_UPDATED"
    AGENT_DECISION = "AGENT_DECISION"
    PROPOSAL_CREATED = "PROPOSAL_CREATED"
    PROPOSAL_REVIEWED = "PROPOSAL_REVIEWED"
    SYSTEM_EVENT = "SYSTEM_EVENT"


class AuditEvent(BaseModel):
    """Append-only record of security, positioning, agent, and operator actions."""

    audit_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    event_type: AuditEventType
    actor_id: str = Field(min_length=1, max_length=128)
    actor_role: str = Field(min_length=1, max_length=64)
    entity_type: str = Field(min_length=1, max_length=64)
    entity_id: str = Field(min_length=1, max_length=128)
    summary: str = Field(min_length=1, max_length=1000)
    metadata: dict[str, Any] = Field(default_factory=dict)
