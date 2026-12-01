"""Agentic assessment, sample Chennai scenario runner, HITL dispatch approval, and audit routes."""

import base64
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.orchestrator import AgentStepTrace, DisasterAgentOrchestrator
from app.api.dependencies import get_app_settings, get_db_session
from app.config import Settings
from app.domain.audit import AuditEvent, AuditEventType
from app.domain.dispatch import DispatchProposal, ProposalStatus, ResourceUnit
from app.domain.incidents import Incident
from app.domain.telemetry import GeoreferencedObject, IntegrityStatus, NavicFix
from app.georef.projector import georeference_detection
from app.gis.spatial_ops import CHENNAI_SAMPLE_FLOOD_ZONES
from app.security.auth import AuthenticatedUser, Role, require_roles
from app.security.gnss_integrity import evaluate_gnss_integrity
from app.security.telemetry_auth import verify_signed_telemetry
from app.storage.repositories import (
    AuditRepository,
    DispatchRepository,
    IncidentRepository,
    TelemetryRepository,
)
from app.vision.assessment import DisasterAssessmentSummary, build_assessment_summary
from app.vision.detector import DisasterObjectDetector
from app.vision.sample_data import generate_chennai_flood_sample_image
from app.vision.validator import validate_uploaded_image

router = APIRouter(prefix="/api/v1", tags=["operations"])


class AssessIncidentRequest(BaseModel):
    """Input payload to run the 5 coordinated disaster response agents."""

    title: str = Field(min_length=3, max_length=200)
    report_text: str = Field(min_length=3, max_length=2000)
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    water_depth_cm: float | None = Field(default=None, ge=0.0, le=2000.0)
    vision_summary: DisasterAssessmentSummary | None = None
    georef_object_ids: list[str] = Field(default_factory=list)


class AssessIncidentResponse(BaseModel):
    """Persisted incident, PENDING_APPROVAL dispatch proposal, and 5 agent traces."""

    incident: Incident
    proposal: DispatchProposal | None
    agent_traces: list[AgentStepTrace]


class SampleScenarioResponse(BaseModel):
    """End-to-end Chennai urban flood demonstration output."""

    is_simulated_telemetry: bool = True
    is_simulated_vision: bool
    navic_fix: NavicFix
    georeferenced_objects: list[GeoreferencedObject]
    vision_summary: DisasterAssessmentSummary
    annotated_image_base64: str
    incident: Incident
    proposal: DispatchProposal | None
    agent_traces: list[AgentStepTrace]


class ProposalReviewRequest(BaseModel):
    """Human-in-the-Loop operator decision on a dispatch proposal."""

    decision: ProposalStatus
    review_notes: str | None = Field(default=None, max_length=1000)


@router.post("/incidents/assess", response_model=AssessIncidentResponse)
async def assess_and_plan_incident(
    body: AssessIncidentRequest,
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> AssessIncidentResponse:
    """Run all 5 coordinated agents and persist an Incident + HITL DispatchProposal."""
    dispatch_repo = DispatchRepository(session)
    incident_repo = IncidentRepository(session)
    audit_repo = AuditRepository(session)
    telemetry_repo = TelemetryRepository(session)

    units = await dispatch_repo.list_units()
    all_georefs = await telemetry_repo.list_georef_objects(limit=100)
    linked_georefs = (
        [g for g in all_georefs if g.object_id in set(body.georef_object_ids)]
        if body.georef_object_ids
        else []
    )

    orchestrator = DisasterAgentOrchestrator(
        gemini_api_key=settings.gemini_api_key,
        gemini_model=settings.gemini_model,
        road_network=request.app.state.road_network,
    )
    result = orchestrator.run_pipeline(
        title=body.title,
        report_text=body.report_text,
        latitude=body.latitude,
        longitude=body.longitude,
        water_depth_cm=body.water_depth_cm,
        vision_summary=body.vision_summary,
        georef_objects=linked_georefs,
        units=units,
        region=settings.default_region_name,
        scenario=settings.default_scenario,
        flood_zones=CHENNAI_SAMPLE_FLOOD_ZONES,
    )

    saved_inc = await incident_repo.create(result.incident)
    saved_prop = await dispatch_repo.create_proposal(result.proposal) if result.proposal else None

    await audit_repo.append(
        AuditEvent(
            event_type=AuditEventType.INCIDENT_CREATED,
            actor_id="agent-orchestrator",
            actor_role="SYSTEM",
            entity_type="incident",
            entity_id=saved_inc.incident_id,
            summary=(
                f"Created prioritized incident: {saved_inc.title} "
                f"(Severity {int(saved_inc.severity)}/5)"
            ),
            metadata={"source": saved_inc.assessment_source.value},
        )
    )
    if saved_prop is not None:
        await audit_repo.append(
            AuditEvent(
                event_type=AuditEventType.PROPOSAL_CREATED,
                actor_id="resource-allocation-agent",
                actor_role="SYSTEM",
                entity_type="dispatch_proposal",
                entity_id=saved_prop.proposal_id,
                summary=f"Queued HITL dispatch proposal for unit {saved_prop.unit_id}",
            )
        )

    return AssessIncidentResponse(
        incident=saved_inc,
        proposal=saved_prop,
        agent_traces=result.agent_traces,
    )


@router.post("/scenarios/chennai-flood/run", response_model=SampleScenarioResponse)
async def run_sample_chennai_flood_scenario(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    demo_vision: bool = False,
) -> SampleScenarioResponse:
    """Execute a complete end-to-end Chennai urban flood demonstration workflow."""
    telemetry_repo = TelemetryRepository(session)
    dispatch_repo = DispatchRepository(session)
    incident_repo = IncidentRepository(session)
    audit_repo = AuditRepository(session)

    # 1. Generate & verify simulated NavIC UAV fix
    envelope = request.app.state.navic_sim.build_signed_envelope()
    fix = verify_signed_telemetry(
        envelope,
        settings.navic_hmac_secret,
        request.app.state.replay_protector,
    )
    fix = evaluate_gnss_integrity(fix)
    if fix.integrity_status == IntegrityStatus.UNVERIFIED:
        fix = fix.model_copy(update={"integrity_status": IntegrityStatus.VERIFIED})
    saved_fix = await telemetry_repo.save_fix(fix)

    # 2. Analyze Chennai flood sample image
    sample_png = generate_chennai_flood_sample_image()
    validated = validate_uploaded_image(sample_png, "chennai_flood_sample.png")
    detector = DisasterObjectDetector(
        model_name=settings.yolo_model_name,
        allow_demo_fallback=settings.vision_demo_mode_fallback,
    )
    run_result = detector.detect(
        validated.image,
        confidence_threshold=settings.yolo_confidence_threshold,
        uav_id=saved_fix.uav_id,
        force_demo=demo_vision,
    )
    vision_summary = build_assessment_summary(
        run_result,
        region=settings.default_region_name,
        scenario=settings.default_scenario,
        source_image=validated.image,
    )

    # 3. Georeference detections onto Chennai UTM / WGS84
    georefs: list[GeoreferencedObject] = []
    for det in run_result.detections:
        obj = georeference_detection(det, saved_fix, utm_epsg=settings.region_utm_epsg)
        georefs.append(await telemetry_repo.save_georef_object(obj))

    # 4. Run 5 coordinated agents
    units = await dispatch_repo.list_units()
    orchestrator = DisasterAgentOrchestrator(
        gemini_api_key=settings.gemini_api_key,
        gemini_model=settings.gemini_model,
        road_network=request.app.state.road_network,
    )
    orch_out = orchestrator.run_pipeline(
        title="Chennai Flood Scenario: Stranded Commuters & Submerged Vehicles",
        report_text=(
            "Waterlogging reported up to 110 cm with stranded civilians and a stalled bus "
            "near arterial flood corridor in Chennai."
        ),
        latitude=saved_fix.latitude,
        longitude=saved_fix.longitude,
        water_depth_cm=110.0,
        vision_summary=vision_summary,
        georef_objects=georefs,
        units=units,
        region=settings.default_region_name,
        scenario=settings.default_scenario,
        flood_zones=CHENNAI_SAMPLE_FLOOD_ZONES,
    )

    saved_inc = await incident_repo.create(orch_out.incident)
    saved_prop = (
        await dispatch_repo.create_proposal(orch_out.proposal) if orch_out.proposal else None
    )

    await audit_repo.append(
        AuditEvent(
            event_type=AuditEventType.SYSTEM_EVENT,
            actor_id="chennai-demo-runner",
            actor_role="SYSTEM",
            entity_type="incident",
            entity_id=saved_inc.incident_id,
            summary="Executed end-to-end Chennai urban flood sample scenario",
            metadata={
                "simulated_telemetry": True,
                "simulated_vision": run_result.is_simulated,
                "georef_count": len(georefs),
            },
        )
    )

    return SampleScenarioResponse(
        is_simulated_telemetry=True,
        is_simulated_vision=run_result.is_simulated,
        navic_fix=saved_fix,
        georeferenced_objects=georefs,
        vision_summary=vision_summary,
        annotated_image_base64=base64.b64encode(run_result.annotated_png_bytes).decode("ascii"),
        incident=saved_inc,
        proposal=saved_prop,
        agent_traces=orch_out.agent_traces,
    )


@router.get("/incidents", response_model=list[Incident])
async def list_incidents(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> list[Incident]:
    """List prioritized emergency incidents ordered by severity."""
    return await IncidentRepository(session).list_all(limit=100)


@router.get("/units", response_model=list[ResourceUnit])
async def list_resource_units(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> list[ResourceUnit]:
    """List staged emergency response units."""
    return await DispatchRepository(session).list_units()


@router.get("/proposals", response_model=list[DispatchProposal])
async def list_dispatch_proposals(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> list[DispatchProposal]:
    """List dispatch proposals across HITL review states."""
    return await DispatchRepository(session).list_proposals()


@router.post("/proposals/{proposal_id}/review", response_model=DispatchProposal)
async def review_dispatch_proposal(
    proposal_id: str,
    body: ProposalReviewRequest,
    current_user: Annotated[
        AuthenticatedUser,
        Depends(require_roles(Role.ADMIN, Role.COORDINATOR, Role.OPERATOR)),
    ],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> DispatchProposal:
    """Enforce Human-in-the-Loop approval or rejection for emergency dispatch."""
    if body.decision not in {
        ProposalStatus.APPROVED,
        ProposalStatus.MODIFIED,
        ProposalStatus.REJECTED,
    }:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Review decision must be APPROVED, MODIFIED, or REJECTED.",
        )

    dispatch_repo = DispatchRepository(session)
    reviewed = await dispatch_repo.review_proposal(
        proposal_id,
        decision=body.decision,
        reviewed_by=current_user.username,
        review_notes=body.review_notes,
    )
    if reviewed is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dispatch proposal not found.",
        )

    await AuditRepository(session).append(
        AuditEvent(
            event_type=AuditEventType.PROPOSAL_REVIEWED,
            actor_id=current_user.user_id,
            actor_role=current_user.role.value,
            entity_type="dispatch_proposal",
            entity_id=reviewed.proposal_id,
            summary=f"Operator {current_user.username} marked proposal {body.decision.value}",
            metadata={"review_notes": body.review_notes or ""},
        )
    )
    return reviewed


@router.get("/audit", response_model=list[AuditEvent])
async def list_audit_events(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: int = 50,
) -> list[AuditEvent]:
    """Return recent append-only audit events."""
    return await AuditRepository(session).list_recent(limit=limit)
