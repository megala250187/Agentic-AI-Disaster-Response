"""NavIC telemetry simulation, HMAC/replay verification, and UAV georeferencing routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_app_settings, get_db_session
from app.config import Settings
from app.domain.audit import AuditEvent, AuditEventType
from app.domain.telemetry import DetectionEvent, GeoreferencedObject, IntegrityStatus, NavicFix
from app.georef.projector import georeference_detection
from app.georef.sync import match_or_interpolate_fix
from app.security.gnss_integrity import evaluate_gnss_integrity
from app.security.telemetry_auth import (
    SignedTelemetryEnvelope,
    TelemetryAuthError,
    verify_signed_telemetry,
)
from app.storage.repositories import AuditRepository, TelemetryRepository

router = APIRouter(prefix="/api/v1/telemetry", tags=["telemetry"])


class SimulatedStepResponse(BaseModel):
    """Result of generating, signing, verifying, and storing a simulated NavIC fix."""

    is_simulated: bool = True
    signature_verified: bool
    replay_protected: bool
    fix: NavicFix
    envelope_nonce: str


class GeorefRequest(BaseModel):
    """Detections from a UAV frame to project onto Chennai ground coordinates."""

    uav_id: str = "uav-chennai-sim-01"
    detections: list[DetectionEvent]


@router.post("/navic/simulate-step", response_model=SimulatedStepResponse)
async def simulate_navic_step(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> SimulatedStepResponse:
    """Emit a simulated signed JSON NavIC fix, verify HMAC + replay, and persist."""
    sim = request.app.state.navic_sim
    replay_protector = request.app.state.replay_protector
    envelope = sim.build_signed_envelope()

    verified_fix = verify_signed_telemetry(
        envelope,
        settings.navic_hmac_secret,
        replay_protector,
    )
    telemetry_repo = TelemetryRepository(session)
    recent = await telemetry_repo.list_fixes_for_uav(verified_fix.uav_id, limit=1)
    prev_fix = recent[0] if recent else None
    checked_fix = evaluate_gnss_integrity(
        verified_fix,
        prev_fix,
        min_lat=settings.region_min_lat - 0.2,
        max_lat=settings.region_max_lat + 0.2,
        min_lon=settings.region_min_lon - 0.2,
        max_lon=settings.region_max_lon + 0.2,
    )
    saved = await telemetry_repo.save_fix(checked_fix)

    audit_repo = AuditRepository(session)
    await audit_repo.append(
        AuditEvent(
            event_type=AuditEventType.TELEMETRY_INGESTED,
            actor_id=saved.uav_id,
            actor_role="UAV_SIMULATOR",
            entity_type="navic_fix",
            entity_id=saved.fix_id,
            summary=f"Simulated NavIC fix verified ({saved.integrity_status.value})",
            metadata={
                "is_simulated": True,
                "constellation": saved.constellation.value,
                "hdop": saved.hdop,
            },
        )
    )
    return SimulatedStepResponse(
        is_simulated=True,
        signature_verified=True,
        replay_protected=True,
        fix=saved,
        envelope_nonce=envelope.nonce,
    )


@router.post("/navic/ingest", response_model=NavicFix)
async def ingest_signed_navic_telemetry(
    envelope: SignedTelemetryEnvelope,
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> NavicFix:
    """Validate HMAC-SHA256 signature, replay protection, and GNSS plausibility."""
    replay_protector = request.app.state.replay_protector
    audit_repo = AuditRepository(session)

    try:
        fix = verify_signed_telemetry(envelope, settings.navic_hmac_secret, replay_protector)
    except TelemetryAuthError as exc:
        await audit_repo.append(
            AuditEvent(
                event_type=AuditEventType.TELEMETRY_REJECTED,
                actor_id="untrusted_telemetry",
                actor_role="UAV_NODE",
                entity_type="telemetry_envelope",
                entity_id=envelope.nonce,
                summary=f"Rejected telemetry packet: {exc}",
            )
        )
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc

    telemetry_repo = TelemetryRepository(session)
    recent = await telemetry_repo.list_fixes_for_uav(fix.uav_id, limit=1)
    checked = evaluate_gnss_integrity(fix, recent[0] if recent else None)
    if checked.integrity_status in {IntegrityStatus.REJECTED, IntegrityStatus.SUSPECT_SPOOF}:
        await audit_repo.append(
            AuditEvent(
                event_type=AuditEventType.TELEMETRY_REJECTED,
                actor_id=checked.uav_id,
                actor_role="UAV_NODE",
                entity_type="navic_fix",
                entity_id=checked.fix_id,
                summary=f"Flagged GNSS anomaly ({checked.integrity_status.value})",
            )
        )
    saved = await telemetry_repo.save_fix(checked)
    return saved


@router.post("/georef", response_model=list[GeoreferencedObject])
async def georeference_detections(
    body: GeorefRequest,
    settings: Annotated[Settings, Depends(get_app_settings)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> list[GeoreferencedObject]:
    """Project UAV detections onto Chennai UTM/WGS84 coordinates using recent NavIC fixes."""
    telemetry_repo = TelemetryRepository(session)
    fixes = await telemetry_repo.list_fixes_for_uav(body.uav_id, limit=25)
    if not fixes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"No NavIC fixes available for UAV '{body.uav_id}'. Run telemetry step first.",
        )

    projected: list[GeoreferencedObject] = []
    for det in body.detections:
        matched_fix = match_or_interpolate_fix(det.timestamp_utc, fixes, max_gap_seconds=3600.0)
        if matched_fix is None:
            matched_fix = fixes[0]
        obj = georeference_detection(det, matched_fix, utm_epsg=settings.region_utm_epsg)
        saved = await telemetry_repo.save_georef_object(obj)
        projected.append(saved)
    return projected


@router.get("/fixes", response_model=list[NavicFix])
async def list_navic_fixes(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    uav_id: str = "uav-chennai-sim-01",
    limit: int = 25,
) -> list[NavicFix]:
    """Return recent NavIC fixes for a UAV."""
    return await TelemetryRepository(session).list_fixes_for_uav(uav_id, limit=limit)


@router.get("/objects", response_model=list[GeoreferencedObject])
async def list_georeferenced_objects(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: int = 100,
) -> list[GeoreferencedObject]:
    """Return recent georeferenced detections."""
    return await TelemetryRepository(session).list_georef_objects(limit=limit)
