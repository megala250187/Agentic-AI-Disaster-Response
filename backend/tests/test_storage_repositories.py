"""Integration tests for SQLite WAL pragmas and repository persistence."""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.audit import AuditEvent, AuditEventType
from app.domain.dispatch import (
    CapAlertDraft,
    DispatchProposal,
    ProposalStatus,
    ResourceUnit,
    RouteSegmentSummary,
    UnitType,
)
from app.domain.incidents import (
    HazardType,
    Incident,
    IncidentSeverity,
    IncidentStatus,
)
from app.domain.telemetry import (
    GeoreferencedObject,
    IntegrityStatus,
    NavicFix,
)
from app.storage.repositories import (
    AuditRepository,
    DispatchRepository,
    IncidentRepository,
    TelemetryRepository,
)


async def test_sqlite_wal_and_foreign_keys_enabled(db_session: AsyncSession) -> None:
    journal_mode = (await db_session.execute(text("PRAGMA journal_mode"))).scalar_one()
    foreign_keys = (await db_session.execute(text("PRAGMA foreign_keys"))).scalar_one()
    assert str(journal_mode).lower() == "wal"
    assert int(foreign_keys) == 1


async def test_telemetry_incident_dispatch_and_audit_roundtrip(db_session: AsyncSession) -> None:
    telemetry_repo = TelemetryRepository(db_session)
    incident_repo = IncidentRepository(db_session)
    dispatch_repo = DispatchRepository(db_session)
    audit_repo = AuditRepository(db_session)

    fix = NavicFix(
        uav_id="uav-adyar-01",
        latitude=13.0012,
        longitude=80.2565,
        altitude_msl_m=75.0,
        integrity_status=IntegrityStatus.VERIFIED,
    )
    saved_fix = await telemetry_repo.save_fix(fix)
    assert (await telemetry_repo.get_fix(saved_fix.fix_id)) is not None

    georef = GeoreferencedObject(
        detection_id="det-001",
        fix_id=saved_fix.fix_id,
        uav_id=saved_fix.uav_id,
        label="flooded_bus",
        confidence=0.88,
        latitude=13.0015,
        longitude=80.2568,
        utm_x=419421.0,
        utm_y=1437432.0,
        uncertainty_radius_m=4.1,
    )
    await telemetry_repo.save_georef_object(georef)
    objs = await telemetry_repo.list_georef_objects()
    assert len(objs) == 1
    assert objs[0].fix_id == saved_fix.fix_id

    incident = Incident(
        title="Adyar Riverbank Overflow",
        hazard_type=HazardType.URBAN_FLOOD,
        severity=IncidentSeverity.HIGH,
        latitude=13.0015,
        longitude=80.2568,
        georef_object_ids=[georef.object_id],
        summary="Water overflowing along Adyar bridge approach.",
    )
    await incident_repo.create(incident)
    updated = await incident_repo.update_status(
        incident.incident_id, IncidentStatus.AWAITING_APPROVAL
    )
    assert updated is not None
    assert updated.status == IncidentStatus.AWAITING_APPROVAL

    unit = ResourceUnit(
        callsign="FIRE-ADYAR-01",
        unit_type=UnitType.FIRE_RESCUE,
        latitude=13.0090,
        longitude=80.2520,
        station_name="Adyar Fire & Rescue Station",
    )
    await dispatch_repo.upsert_unit(unit)

    proposal = DispatchProposal(
        incident_id=incident.incident_id,
        unit_id=unit.unit_id,
        rationale="Nearest rescue crew to Adyar overflow zone.",
        route=RouteSegmentSummary(
            distance_m=1450.0,
            duration_s=240.0,
            blocked_edges_avoided=1,
            geojson_coords=[[80.2520, 13.0090], [80.2568, 13.0015]],
        ),
        cap_alert=CapAlertDraft(
            headline="Adyar Flood Advisory",
            area_desc="Adyar Bridge & Kotturpuram, Chennai",
            latitude=13.0015,
            longitude=80.2568,
            instruction="Keep clear of riverbank access roads.",
        ),
    )
    await dispatch_repo.create_proposal(proposal)
    pending = await dispatch_repo.list_proposals(status=ProposalStatus.PENDING_APPROVAL)
    assert len(pending) == 1
    assert pending[0].route is not None
    assert pending[0].route.blocked_edges_avoided == 1

    await audit_repo.append(
        AuditEvent(
            event_type=AuditEventType.INCIDENT_CREATED,
            actor_id="system",
            actor_role="SYSTEM",
            entity_type="incident",
            entity_id=incident.incident_id,
            summary="Persisted Adyar overflow incident",
        )
    )
    recent = await audit_repo.list_recent()
    assert len(recent) == 1
    assert recent[0].entity_id == incident.incident_id
