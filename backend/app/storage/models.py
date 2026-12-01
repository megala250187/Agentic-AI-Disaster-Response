"""SQLAlchemy ORM tables for users, NavIC telemetry, incidents, proposals, and audit."""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for all relational tables."""


class UserRow(Base):
    """Authenticated platform user with RBAC role."""

    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class NavicFixRow(Base):
    """Persisted NavIC-compatible GNSS fix from simulator or hardware adapter."""

    __tablename__ = "navic_fixes"

    fix_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    uav_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    timestamp_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, nullable=False
    )
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    altitude_msl_m: Mapped[float] = mapped_column(Float, nullable=False)
    altitude_agl_m: Mapped[float] = mapped_column(Float, nullable=False)
    hdop: Mapped[float] = mapped_column(Float, nullable=False)
    vdop: Mapped[float] = mapped_column(Float, nullable=False)
    satellites_used: Mapped[int] = mapped_column(Integer, nullable=False)
    constellation: Mapped[str] = mapped_column(String(32), nullable=False)
    fix_quality: Mapped[str] = mapped_column(String(32), nullable=False)
    integrity_status: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    ground_speed_mps: Mapped[float] = mapped_column(Float, nullable=False)
    heading_deg: Mapped[float] = mapped_column(Float, nullable=False)
    attitude_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    source_adapter: Mapped[str] = mapped_column(String(64), nullable=False)


class GeorefObjectRow(Base):
    """Ground-projected UAV detection linked to a NavIC fix."""

    __tablename__ = "georeferenced_objects"

    object_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    detection_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    fix_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("navic_fixes.fix_id", ondelete="RESTRICT"), nullable=False
    )
    uav_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    timestamp_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, nullable=False
    )
    label: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    utm_x: Mapped[float] = mapped_column(Float, nullable=False)
    utm_y: Mapped[float] = mapped_column(Float, nullable=False)
    utm_zone: Mapped[str] = mapped_column(String(32), nullable=False)
    uncertainty_radius_m: Mapped[float] = mapped_column(Float, nullable=False)
    integrity_status: Mapped[str] = mapped_column(String(32), nullable=False)


class IncidentRow(Base):
    """Tracked emergency incident in the active region/scenario."""

    __tablename__ = "incidents"

    incident_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    region: Mapped[str] = mapped_column(String(128), nullable=False)
    scenario: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    hazard_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    severity: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    uncertainty_radius_m: Mapped[float] = mapped_column(Float, nullable=False)
    affected_people_est: Mapped[int] = mapped_column(Integer, nullable=False)
    assessment_source: Mapped[str] = mapped_column(String(32), nullable=False)
    source_report_ids_json: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    georef_object_ids_json: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now
    )


class ResourceUnitRow(Base):
    """Deployable emergency response resource."""

    __tablename__ = "resource_units"

    unit_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    callsign: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    unit_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    capacity: Mapped[int] = mapped_column(Integer, nullable=False)
    station_name: Mapped[str] = mapped_column(String(128), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now
    )


class DispatchProposalRow(Base):
    """Agent-generated dispatch and CAP alert proposal awaiting HITL sign-off."""

    __tablename__ = "dispatch_proposals"

    proposal_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("incidents.incident_id", ondelete="CASCADE"), index=True
    )
    unit_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("resource_units.unit_id", ondelete="RESTRICT"), index=True
    )
    status: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    assessment_source: Mapped[str] = mapped_column(String(32), nullable=False)
    route_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    cap_alert_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    reviewed_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    review_notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class AuditEventRow(Base):
    """Append-only operational and security audit log."""

    __tablename__ = "audit_events"

    audit_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    timestamp_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, default=_utc_now
    )
    event_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    actor_id: Mapped[str] = mapped_column(String(128), nullable=False)
    actor_role: Mapped[str] = mapped_column(String(64), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    entity_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
