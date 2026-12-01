"""Emergency resource, routing, CAP alert, and HITL dispatch proposal schemas."""

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field

from app.domain.incidents import AssessmentSource


class UnitType(StrEnum):
    """Emergency response unit classifications."""

    NDRF_BOAT_TEAM = "NDRF_BOAT_TEAM"
    FIRE_RESCUE = "FIRE_RESCUE"
    AMBULANCE = "AMBULANCE"
    PUMP_CREW = "PUMP_CREW"
    UAV_RECON = "UAV_RECON"
    RELIEF_TRUCK = "RELIEF_TRUCK"


class UnitStatus(StrEnum):
    """Operational readiness state of a response unit."""

    AVAILABLE = "AVAILABLE"
    RESERVED = "RESERVED"
    EN_ROUTE = "EN_ROUTE"
    ON_SCENE = "ON_SCENE"
    OFFLINE = "OFFLINE"


class ProposalStatus(StrEnum):
    """Human-in-the-Loop approval states for dispatch and alert proposals."""

    PENDING_APPROVAL = "PENDING_APPROVAL"
    APPROVED = "APPROVED"
    MODIFIED = "MODIFIED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class ResourceUnit(BaseModel):
    """Deployable emergency asset positioned via NavIC/field coordinates."""

    unit_id: str = Field(default_factory=lambda: str(uuid4()))
    callsign: str = Field(min_length=1, max_length=64)
    unit_type: UnitType
    status: UnitStatus = UnitStatus.AVAILABLE
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    capacity: int = Field(default=4, ge=1, le=500)
    station_name: str = Field(default="Chennai Central Command", min_length=1, max_length=128)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RouteSegmentSummary(BaseModel):
    """Deterministic OSM road-network route computed by NetworkX + OSMnx."""

    distance_m: float = Field(ge=0.0)
    duration_s: float = Field(ge=0.0)
    blocked_edges_avoided: int = Field(default=0, ge=0)
    geojson_coords: list[list[float]] = Field(default_factory=list)


class CapAlertDraft(BaseModel):
    """Common Alerting Protocol (CAP) advisory draft held pending HITL sign-off."""

    alert_id: str = Field(default_factory=lambda: str(uuid4()))
    headline: str = Field(min_length=1, max_length=200)
    urgency: str = Field(default="Immediate", min_length=1, max_length=32)
    severity: str = Field(default="Severe", min_length=1, max_length=32)
    certainty: str = Field(default="Observed", min_length=1, max_length=32)
    area_desc: str = Field(min_length=1, max_length=256)
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    radius_m: float = Field(default=500.0, gt=0.0)
    instruction: str = Field(min_length=1, max_length=2000)
    language: str = Field(default="en-IN", min_length=2, max_length=16)


class DispatchProposal(BaseModel):
    """Actionable response recommendation awaiting operator confirmation."""

    proposal_id: str = Field(default_factory=lambda: str(uuid4()))
    incident_id: str = Field(min_length=1)
    unit_id: str = Field(min_length=1)
    status: ProposalStatus = ProposalStatus.PENDING_APPROVAL
    rationale: str = Field(min_length=1, max_length=2000)
    assessment_source: AssessmentSource = AssessmentSource.RULE_FALLBACK
    route: RouteSegmentSummary | None = None
    cap_alert: CapAlertDraft | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    reviewed_by: str | None = Field(default=None, max_length=128)
    reviewed_at: datetime | None = None
    review_notes: str | None = Field(default=None, max_length=1000)
