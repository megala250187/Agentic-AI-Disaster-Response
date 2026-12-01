"""Unit tests for canonical Phase 0 domain models and Chennai defaults."""

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.domain.audit import AuditEvent, AuditEventType
from app.domain.dispatch import (
    CapAlertDraft,
    DispatchProposal,
    ProposalStatus,
    ResourceUnit,
    UnitType,
)
from app.domain.incidents import (
    AssessmentSource,
    CitizenReport,
    HazardType,
    Incident,
    IncidentSeverity,
    IncidentStatus,
)
from app.domain.telemetry import (
    BoundingBoxPx,
    DetectionEvent,
    FixQuality,
    GeoreferencedObject,
    IntegrityStatus,
    NavicConstellation,
    NavicFix,
)


def test_settings_chennai_urban_flood_defaults() -> None:
    settings = Settings()
    assert settings.default_region_name == "Chennai, Tamil Nadu, India"
    assert settings.default_scenario == "urban_flood"
    assert settings.region_utm_epsg == "EPSG:32644"
    assert settings.region_min_lat <= settings.region_center_lat <= settings.region_max_lat
    assert settings.region_min_lon <= settings.region_center_lon <= settings.region_max_lon


def test_settings_rejects_invalid_region_bounds() -> None:
    with pytest.raises(ValidationError):
        Settings(region_min_lat=14.0, region_max_lat=13.0)


def test_navic_fix_and_detection_models() -> None:
    fix = NavicFix(
        uav_id="uav-chennai-01",
        latitude=13.0382,
        longitude=80.2376,
        altitude_msl_m=82.5,
        altitude_agl_m=70.0,
        hdop=1.1,
        satellites_used=8,
        constellation=NavicConstellation.NAVIC_L5,
        fix_quality=FixQuality.SIMULATED,
        integrity_status=IntegrityStatus.VERIFIED,
    )
    assert fix.constellation == NavicConstellation.NAVIC_L5

    bbox = BoundingBoxPx(x_min=100, y_min=120, x_max=300, y_max=360)
    det = DetectionEvent(
        uav_id="uav-chennai-01",
        label="stranded_person",
        confidence=0.91,
        bbox=bbox,
    )
    assert det.label == "stranded_person"

    georef = GeoreferencedObject(
        detection_id=det.detection_id,
        fix_id=fix.fix_id,
        uav_id=fix.uav_id,
        label=det.label,
        confidence=det.confidence,
        latitude=13.0383,
        longitude=80.2377,
        utm_x=417340.5,
        utm_y=1441502.2,
        uncertainty_radius_m=3.4,
    )
    assert georef.utm_zone == "EPSG:32644"


def test_bounding_box_rejects_out_of_frame_or_inverted() -> None:
    with pytest.raises(ValidationError):
        BoundingBoxPx(x_min=400, y_min=100, x_max=200, y_max=300)

    with pytest.raises(ValidationError):
        BoundingBoxPx(
            x_min=100,
            y_min=100,
            x_max=2000,
            y_max=300,
            image_width=1920,
            image_height=1080,
        )


def test_incident_dispatch_and_audit_models() -> None:
    report = CitizenReport(
        latitude=12.9801,
        longitude=80.2184,
        description="Waterlogging up to waist level near Velachery MRTS approach road",
        hazard_hint=HazardType.URBAN_FLOOD,
        water_depth_cm=95.0,
    )
    incident = Incident(
        title="Velachery MRTS Flood Inundation",
        hazard_type=HazardType.URBAN_FLOOD,
        severity=IncidentSeverity.CRITICAL,
        status=IncidentStatus.AWAITING_APPROVAL,
        latitude=report.latitude,
        longitude=report.longitude,
        affected_people_est=14,
        assessment_source=AssessmentSource.RULE_FALLBACK,
        source_report_ids=[report.report_id],
        summary="Severe inundation blocking road access near Velachery station.",
    )
    unit = ResourceUnit(
        callsign="NDRF-CHN-BOAT-02",
        unit_type=UnitType.NDRF_BOAT_TEAM,
        latitude=13.0067,
        longitude=80.2206,
        station_name="Guindy Flood Staging Point",
    )
    alert = CapAlertDraft(
        headline="Severe Urban Flood Warning - Velachery",
        area_desc="Velachery MRTS & Vijayanagar Junction, Chennai",
        latitude=incident.latitude,
        longitude=incident.longitude,
        radius_m=800.0,
        instruction="Avoid submerged underpasses and move to upper floors or nearest shelter.",
    )
    proposal = DispatchProposal(
        incident_id=incident.incident_id,
        unit_id=unit.unit_id,
        rationale="Nearest available NDRF boat team within 3.2 km via non-flooded arterial.",
        cap_alert=alert,
    )
    audit = AuditEvent(
        event_type=AuditEventType.PROPOSAL_CREATED,
        actor_id="planner-agent",
        actor_role="SYSTEM",
        entity_type="dispatch_proposal",
        entity_id=proposal.proposal_id,
        summary="Created HITL dispatch proposal for Velachery flood incident",
        metadata={"unit_callsign": unit.callsign},
    )

    assert proposal.status == ProposalStatus.PENDING_APPROVAL
    assert audit.metadata["unit_callsign"] == "NDRF-CHN-BOAT-02"
