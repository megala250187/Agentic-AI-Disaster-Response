"""Repository abstractions converting between ORM rows and domain schemas."""

from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.audit import AuditEvent, AuditEventType
from app.domain.dispatch import (
    CapAlertDraft,
    DispatchProposal,
    ProposalStatus,
    ResourceUnit,
    RouteSegmentSummary,
    UnitStatus,
    UnitType,
)
from app.domain.incidents import (
    AssessmentSource,
    HazardType,
    Incident,
    IncidentSeverity,
    IncidentStatus,
)
from app.domain.telemetry import (
    FixQuality,
    GeoreferencedObject,
    IntegrityStatus,
    NavicConstellation,
    NavicFix,
    UavAttitude,
)
from app.storage.models import (
    AuditEventRow,
    DispatchProposalRow,
    GeorefObjectRow,
    IncidentRow,
    NavicFixRow,
    ResourceUnitRow,
    UserRow,
)


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


class UserRepository:
    """Persistence operations for RBAC user accounts."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_user(
        self,
        *,
        user_id: str,
        username: str,
        password_hash: str,
        role: str,
        is_active: bool = True,
    ) -> UserRow:
        row = UserRow(
            user_id=user_id,
            username=username,
            password_hash=password_hash,
            role=role,
            is_active=is_active,
        )
        self._session.add(row)
        await self._session.commit()
        await self._session.refresh(row)
        return row

    async def get_by_username(self, username: str) -> UserRow | None:
        result = await self._session.execute(select(UserRow).where(UserRow.username == username))
        return result.scalar_one_or_none()

    async def get_by_id(self, user_id: str) -> UserRow | None:
        result = await self._session.execute(select(UserRow).where(UserRow.user_id == user_id))
        return result.scalar_one_or_none()


class TelemetryRepository:
    """Persistence operations for NavIC fixes and georeferenced detections."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save_fix(self, fix: NavicFix) -> NavicFix:
        row = NavicFixRow(
            fix_id=fix.fix_id,
            uav_id=fix.uav_id,
            timestamp_utc=_ensure_utc(fix.timestamp_utc),
            latitude=fix.latitude,
            longitude=fix.longitude,
            altitude_msl_m=fix.altitude_msl_m,
            altitude_agl_m=fix.altitude_agl_m,
            hdop=fix.hdop,
            vdop=fix.vdop,
            satellites_used=fix.satellites_used,
            constellation=fix.constellation.value,
            fix_quality=fix.fix_quality.value,
            integrity_status=fix.integrity_status.value,
            ground_speed_mps=fix.ground_speed_mps,
            heading_deg=fix.heading_deg,
            attitude_json=fix.attitude.model_dump(),
            source_adapter=fix.source_adapter,
        )
        self._session.add(row)
        await self._session.commit()
        return self._row_to_fix(row)

    async def get_fix(self, fix_id: str) -> NavicFix | None:
        row = await self._session.get(NavicFixRow, fix_id)
        return self._row_to_fix(row) if row else None

    async def list_fixes_for_uav(self, uav_id: str, limit: int = 50) -> list[NavicFix]:
        stmt = (
            select(NavicFixRow)
            .where(NavicFixRow.uav_id == uav_id)
            .order_by(NavicFixRow.timestamp_utc.desc())
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return [self._row_to_fix(r) for r in result.scalars().all()]

    async def save_georef_object(self, obj: GeoreferencedObject) -> GeoreferencedObject:
        row = GeorefObjectRow(
            object_id=obj.object_id,
            detection_id=obj.detection_id,
            fix_id=obj.fix_id,
            uav_id=obj.uav_id,
            timestamp_utc=_ensure_utc(obj.timestamp_utc),
            label=obj.label,
            confidence=obj.confidence,
            latitude=obj.latitude,
            longitude=obj.longitude,
            utm_x=obj.utm_x,
            utm_y=obj.utm_y,
            utm_zone=obj.utm_zone,
            uncertainty_radius_m=obj.uncertainty_radius_m,
            integrity_status=obj.integrity_status.value,
        )
        self._session.add(row)
        await self._session.commit()
        return self._row_to_georef(row)

    async def list_georef_objects(self, limit: int = 100) -> list[GeoreferencedObject]:
        stmt = select(GeorefObjectRow).order_by(GeorefObjectRow.timestamp_utc.desc()).limit(limit)
        result = await self._session.execute(stmt)
        return [self._row_to_georef(r) for r in result.scalars().all()]

    @staticmethod
    def _row_to_fix(row: NavicFixRow) -> NavicFix:
        return NavicFix(
            fix_id=row.fix_id,
            uav_id=row.uav_id,
            timestamp_utc=_ensure_utc(row.timestamp_utc) or datetime.now(UTC),
            latitude=row.latitude,
            longitude=row.longitude,
            altitude_msl_m=row.altitude_msl_m,
            altitude_agl_m=row.altitude_agl_m,
            hdop=row.hdop,
            vdop=row.vdop,
            satellites_used=row.satellites_used,
            constellation=NavicConstellation(row.constellation),
            fix_quality=FixQuality(row.fix_quality),
            integrity_status=IntegrityStatus(row.integrity_status),
            ground_speed_mps=row.ground_speed_mps,
            heading_deg=row.heading_deg,
            attitude=UavAttitude.model_validate(row.attitude_json),
            source_adapter=row.source_adapter,
        )

    @staticmethod
    def _row_to_georef(row: GeorefObjectRow) -> GeoreferencedObject:
        return GeoreferencedObject(
            object_id=row.object_id,
            detection_id=row.detection_id,
            fix_id=row.fix_id,
            uav_id=row.uav_id,
            timestamp_utc=_ensure_utc(row.timestamp_utc) or datetime.now(UTC),
            label=row.label,
            confidence=row.confidence,
            latitude=row.latitude,
            longitude=row.longitude,
            utm_x=row.utm_x,
            utm_y=row.utm_y,
            utm_zone=row.utm_zone,
            uncertainty_radius_m=row.uncertainty_radius_m,
            integrity_status=IntegrityStatus(row.integrity_status),
        )


class IncidentRepository:
    """Persistence operations for emergency incidents."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, incident: Incident) -> Incident:
        row = IncidentRow(
            incident_id=incident.incident_id,
            region=incident.region,
            scenario=incident.scenario,
            title=incident.title,
            hazard_type=incident.hazard_type.value,
            severity=int(incident.severity),
            status=incident.status.value,
            confidence=incident.confidence,
            latitude=incident.latitude,
            longitude=incident.longitude,
            uncertainty_radius_m=incident.uncertainty_radius_m,
            affected_people_est=incident.affected_people_est,
            assessment_source=incident.assessment_source.value,
            source_report_ids_json=incident.source_report_ids,
            georef_object_ids_json=incident.georef_object_ids,
            summary=incident.summary,
            created_at=_ensure_utc(incident.created_at),
            updated_at=_ensure_utc(incident.updated_at),
        )
        self._session.add(row)
        await self._session.commit()
        return self._row_to_incident(row)

    async def get(self, incident_id: str) -> Incident | None:
        row = await self._session.get(IncidentRow, incident_id)
        return self._row_to_incident(row) if row else None

    async def list_all(self, limit: int = 100) -> list[Incident]:
        stmt = select(IncidentRow).order_by(IncidentRow.severity.desc()).limit(limit)
        result = await self._session.execute(stmt)
        return [self._row_to_incident(r) for r in result.scalars().all()]

    async def update_status(self, incident_id: str, status: IncidentStatus) -> Incident | None:
        row = await self._session.get(IncidentRow, incident_id)
        if not row:
            return None
        row.status = status.value
        row.updated_at = datetime.now(UTC)
        await self._session.commit()
        await self._session.refresh(row)
        return self._row_to_incident(row)

    @staticmethod
    def _row_to_incident(row: IncidentRow) -> Incident:
        return Incident(
            incident_id=row.incident_id,
            region=row.region,
            scenario=row.scenario,
            title=row.title,
            hazard_type=HazardType(row.hazard_type),
            severity=IncidentSeverity(row.severity),
            status=IncidentStatus(row.status),
            confidence=row.confidence,
            latitude=row.latitude,
            longitude=row.longitude,
            uncertainty_radius_m=row.uncertainty_radius_m,
            affected_people_est=row.affected_people_est,
            assessment_source=AssessmentSource(row.assessment_source),
            source_report_ids=list(row.source_report_ids_json),
            georef_object_ids=list(row.georef_object_ids_json),
            summary=row.summary,
            created_at=_ensure_utc(row.created_at) or datetime.now(UTC),
            updated_at=_ensure_utc(row.updated_at) or datetime.now(UTC),
        )


class DispatchRepository:
    """Persistence operations for response units and HITL dispatch proposals."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert_unit(self, unit: ResourceUnit) -> ResourceUnit:
        existing = await self._session.get(ResourceUnitRow, unit.unit_id)
        if existing:
            existing.callsign = unit.callsign
            existing.unit_type = unit.unit_type.value
            existing.status = unit.status.value
            existing.latitude = unit.latitude
            existing.longitude = unit.longitude
            existing.capacity = unit.capacity
            existing.station_name = unit.station_name
            existing.updated_at = datetime.now(UTC)
            row = existing
        else:
            row = ResourceUnitRow(
                unit_id=unit.unit_id,
                callsign=unit.callsign,
                unit_type=unit.unit_type.value,
                status=unit.status.value,
                latitude=unit.latitude,
                longitude=unit.longitude,
                capacity=unit.capacity,
                station_name=unit.station_name,
                updated_at=_ensure_utc(unit.updated_at),
            )
            self._session.add(row)
        await self._session.commit()
        await self._session.refresh(row)
        return self._row_to_unit(row)

    async def list_units(self) -> list[ResourceUnit]:
        result = await self._session.execute(select(ResourceUnitRow))
        return [self._row_to_unit(r) for r in result.scalars().all()]

    async def create_proposal(self, proposal: DispatchProposal) -> DispatchProposal:
        row = DispatchProposalRow(
            proposal_id=proposal.proposal_id,
            incident_id=proposal.incident_id,
            unit_id=proposal.unit_id,
            status=proposal.status.value,
            rationale=proposal.rationale,
            assessment_source=proposal.assessment_source.value,
            route_json=proposal.route.model_dump() if proposal.route else None,
            cap_alert_json=proposal.cap_alert.model_dump() if proposal.cap_alert else None,
            created_at=_ensure_utc(proposal.created_at),
            reviewed_by=proposal.reviewed_by,
            reviewed_at=_ensure_utc(proposal.reviewed_at),
            review_notes=proposal.review_notes,
        )
        self._session.add(row)
        await self._session.commit()
        return self._row_to_proposal(row)

    async def get_proposal(self, proposal_id: str) -> DispatchProposal | None:
        row = await self._session.get(DispatchProposalRow, proposal_id)
        return self._row_to_proposal(row) if row else None

    async def list_proposals(self, status: ProposalStatus | None = None) -> list[DispatchProposal]:
        stmt = select(DispatchProposalRow).order_by(DispatchProposalRow.created_at.desc())
        if status is not None:
            stmt = stmt.where(DispatchProposalRow.status == status.value)
        result = await self._session.execute(stmt)
        return [self._row_to_proposal(r) for r in result.scalars().all()]

    async def review_proposal(
        self,
        proposal_id: str,
        *,
        decision: ProposalStatus,
        reviewed_by: str,
        review_notes: str | None = None,
    ) -> DispatchProposal | None:
        """Apply HITL operator decision and update linked unit/incident status on approval."""
        row = await self._session.get(DispatchProposalRow, proposal_id)
        if row is None:
            return None

        now = datetime.now(UTC)
        row.status = decision.value
        row.reviewed_by = reviewed_by
        row.reviewed_at = now
        row.review_notes = review_notes

        if decision in {ProposalStatus.APPROVED, ProposalStatus.MODIFIED}:
            unit_row = await self._session.get(ResourceUnitRow, row.unit_id)
            if unit_row is not None:
                unit_row.status = UnitStatus.EN_ROUTE.value
                unit_row.updated_at = now
            inc_row = await self._session.get(IncidentRow, row.incident_id)
            if inc_row is not None:
                inc_row.status = IncidentStatus.DISPATCHED.value
                inc_row.updated_at = now

        await self._session.commit()
        await self._session.refresh(row)
        return self._row_to_proposal(row)

    @staticmethod
    def _row_to_unit(row: ResourceUnitRow) -> ResourceUnit:
        return ResourceUnit(
            unit_id=row.unit_id,
            callsign=row.callsign,
            unit_type=UnitType(row.unit_type),
            status=UnitStatus(row.status),
            latitude=row.latitude,
            longitude=row.longitude,
            capacity=row.capacity,
            station_name=row.station_name,
            updated_at=_ensure_utc(row.updated_at) or datetime.now(UTC),
        )

    @staticmethod
    def _row_to_proposal(row: DispatchProposalRow) -> DispatchProposal:
        return DispatchProposal(
            proposal_id=row.proposal_id,
            incident_id=row.incident_id,
            unit_id=row.unit_id,
            status=ProposalStatus(row.status),
            rationale=row.rationale,
            assessment_source=AssessmentSource(row.assessment_source),
            route=RouteSegmentSummary.model_validate(row.route_json) if row.route_json else None,
            cap_alert=CapAlertDraft.model_validate(row.cap_alert_json)
            if row.cap_alert_json
            else None,
            created_at=_ensure_utc(row.created_at) or datetime.now(UTC),
            reviewed_by=row.reviewed_by,
            reviewed_at=_ensure_utc(row.reviewed_at),
            review_notes=row.review_notes,
        )


class AuditRepository:
    """Append-only persistence for security and operational audit trails."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def append(self, event: AuditEvent) -> AuditEvent:
        row = AuditEventRow(
            audit_id=event.audit_id,
            timestamp_utc=_ensure_utc(event.timestamp_utc),
            event_type=event.event_type.value,
            actor_id=event.actor_id,
            actor_role=event.actor_role,
            entity_type=event.entity_type,
            entity_id=event.entity_id,
            summary=event.summary,
            metadata_json=event.metadata,
        )
        self._session.add(row)
        await self._session.commit()
        return self._row_to_audit(row)

    async def list_recent(self, limit: int = 100) -> list[AuditEvent]:
        stmt = select(AuditEventRow).order_by(AuditEventRow.timestamp_utc.desc()).limit(limit)
        result = await self._session.execute(stmt)
        return [self._row_to_audit(r) for r in result.scalars().all()]

    @staticmethod
    def _row_to_audit(row: AuditEventRow) -> AuditEvent:
        return AuditEvent(
            audit_id=row.audit_id,
            timestamp_utc=_ensure_utc(row.timestamp_utc) or datetime.now(UTC),
            event_type=AuditEventType(row.event_type),
            actor_id=row.actor_id,
            actor_role=row.actor_role,
            entity_type=row.entity_type,
            entity_id=row.entity_id,
            summary=row.summary,
            metadata=dict(row.metadata_json),
        )
