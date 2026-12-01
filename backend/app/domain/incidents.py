"""Incident, citizen report, and assessment domain schemas."""

from datetime import UTC, datetime
from enum import IntEnum, StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field


class HazardType(StrEnum):
    """Disaster hazard categories focused on urban flood response and secondary risks."""

    URBAN_FLOOD = "URBAN_FLOOD"
    WATERLOGGING = "WATERLOGGING"
    INFRASTRUCTURE_DAMAGE = "INFRASTRUCTURE_DAMAGE"
    ROAD_BLOCKAGE = "ROAD_BLOCKAGE"
    STRANDED_CIVILIANS = "STRANDED_CIVILIANS"
    MEDICAL_EMERGENCY = "MEDICAL_EMERGENCY"
    OTHER = "OTHER"


class IncidentSeverity(IntEnum):
    """Standardized 1-5 operational severity scale."""

    LOW = 1
    MODERATE = 2
    HIGH = 3
    CRITICAL = 4
    CATASTROPHIC = 5


class IncidentStatus(StrEnum):
    """Lifecycle states of a tracked emergency incident."""

    REPORTED = "REPORTED"
    TRIAGED = "TRIAGED"
    PLANNING = "PLANNING"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    DISPATCHED = "DISPATCHED"
    RESOLVED = "RESOLVED"
    DISMISSED = "DISMISSED"


class AssessmentSource(StrEnum):
    """Origin of a triage or planning decision."""

    GEMINI_AI = "GEMINI_AI"
    RULE_FALLBACK = "RULE_FALLBACK"
    MANUAL_OPERATOR = "MANUAL_OPERATOR"


class CitizenReport(BaseModel):
    """Validated public or field-reporter incident submission."""

    report_id: str = Field(default_factory=lambda: str(uuid4()))
    reported_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    description: str = Field(min_length=3, max_length=2000)
    hazard_hint: HazardType | None = None
    water_depth_cm: float | None = Field(default=None, ge=0.0, le=2000.0)
    reporter_role: str = Field(default="citizen", min_length=1, max_length=64)
    media_ref: str | None = Field(default=None, max_length=256)


class Incident(BaseModel):
    """Unified emergency incident aggregated from reports and NavIC-georeferenced detections."""

    incident_id: str = Field(default_factory=lambda: str(uuid4()))
    region: str = Field(default="Chennai, Tamil Nadu, India", min_length=1, max_length=128)
    scenario: str = Field(default="urban_flood", min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=200)
    hazard_type: HazardType = HazardType.URBAN_FLOOD
    severity: IncidentSeverity = IncidentSeverity.MODERATE
    status: IncidentStatus = IncidentStatus.REPORTED
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    uncertainty_radius_m: float = Field(default=15.0, ge=0.0)
    affected_people_est: int = Field(default=0, ge=0)
    assessment_source: AssessmentSource = AssessmentSource.RULE_FALLBACK
    source_report_ids: list[str] = Field(default_factory=list)
    georef_object_ids: list[str] = Field(default_factory=list)
    summary: str = Field(default="", max_length=4000)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
