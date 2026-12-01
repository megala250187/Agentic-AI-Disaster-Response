"""Integration tests for video analysis, GIS routing, 5 agents, HITL, exports, and UI."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
from httpx import AsyncClient

from app.agents.orchestrator import DisasterAgentOrchestrator
from app.domain.dispatch import ResourceUnit, UnitType
from app.domain.incidents import AssessmentSource
from app.gis.road_network import ChennaiRoadNetwork
from app.gis.spatial_ops import CHENNAI_SAMPLE_FLOOD_ZONES, find_containing_flood_zones


def _create_sample_mp4_bytes() -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, 5.0, (320, 240))
        for i in range(6):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            frame[:, :] = (120, 90, 60)
            cv2.rectangle(frame, (40 + i * 10, 80), (120 + i * 10, 160), (40, 180, 220), -1)
            writer.write(frame)
        writer.release()
        return path.read_bytes()
    finally:
        path.unlink(missing_ok=True)


def test_gis_flood_containment_and_safe_routing() -> None:
    matched = find_containing_flood_zones(12.9801, 80.2184, CHENNAI_SAMPLE_FLOOD_ZONES)
    assert len(matched) == 1
    assert "Velachery" in matched[0].name

    road_net = ChennaiRoadNetwork(cache_path="data/osm_cache/nonexistent.graphml")
    res = road_net.compute_safe_route(
        origin_lat=13.0732,  # Egmore
        origin_lon=80.2609,
        dest_lat=13.0368,  # Mylapore
        dest_lon=80.2676,
        flood_zones=CHENNAI_SAMPLE_FLOOD_ZONES,
    )
    assert res.route.distance_m > 0
    assert len(res.route.geojson_coords) >= 3
    assert res.route.blocked_edges_avoided > 0


def test_five_coordinated_agents_deterministic_fallback() -> None:
    orch = DisasterAgentOrchestrator(gemini_api_key="")
    units = [
        ResourceUnit(
            callsign="NDRF-CHN-01",
            unit_type=UnitType.NDRF_BOAT_TEAM,
            latitude=13.0067,
            longitude=80.2206,
            station_name="Guindy",
        )
    ]
    out = orch.run_pipeline(
        title="Velachery Flood Stranded Citizens",
        report_text="Stuck on first floor with 110cm floodwater; call 9876543210.",
        latitude=12.9801,
        longitude=80.2184,
        water_depth_cm=110.0,
        units=units,
    )
    assert len(out.agent_traces) == 5
    assert [t.agent_name for t in out.agent_traces] == [
        "Image Assessment Agent",
        "Damage Analysis Agent",
        "GIS Context Agent",
        "Emergency Prioritisation Agent",
        "Resource Allocation Agent",
    ]
    assert out.incident.assessment_source == AssessmentSource.RULE_FALLBACK
    assert out.proposal is not None
    assert out.proposal.status.value == "PENDING_APPROVAL"


async def test_video_upload_endpoint(client: AsyncClient) -> None:
    video_bytes = _create_sample_mp4_bytes()
    resp = await client.post(
        "/api/v1/vision/detect-video",
        files={"file": ("uav_chennai.mp4", video_bytes, "video/mp4")},
        data={"confidence_threshold": "0.25", "demo_mode": "true"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["frames_analyzed"] >= 1
    assert data["is_simulated"] is True
    assert data["frames"][0]["timestamp_offset_s"] == 0.0


async def test_end_to_end_chennai_scenario_hitl_and_exports(client: AsyncClient) -> None:
    # 1. Run end-to-end sample scenario
    scen = await client.post("/api/v1/scenarios/chennai-flood/run?demo_vision=true")
    assert scen.status_code == 200
    sdata = scen.json()
    assert sdata["is_simulated_telemetry"] is True
    assert sdata["is_simulated_vision"] is True
    assert len(sdata["agent_traces"]) == 5
    proposal_id = sdata["proposal"]["proposal_id"]
    assert sdata["proposal"]["status"] == "PENDING_APPROVAL"

    # 2. HITL review requires authentication
    unauth = await client.post(
        f"/api/v1/proposals/{proposal_id}/review",
        json={"decision": "APPROVED"},
    )
    assert unauth.status_code == 401

    # 3. Sign in as Operator and approve dispatch
    login = await client.post(
        "/api/v1/auth/token",
        json={"username": "chennai_op", "password": "StrongOpPass!99"},
    )
    token = login.json()["access_token"]
    approved = await client.post(
        f"/api/v1/proposals/{proposal_id}/review",
        headers={"Authorization": f"Bearer {token}"},
        json={"decision": "APPROVED", "review_notes": "Confirmed NDRF dispatch"},
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "APPROVED"
    assert approved.json()["reviewed_by"] == "chennai_op"

    # 4. Verify GIS layers and GeoJSON / CSV exports
    layers = await client.get("/api/v1/gis/layers")
    assert layers.status_code == 200
    assert len(layers.json()["feature_collection"]["features"]) >= 5

    geojson_resp = await client.get("/api/v1/gis/export.geojson")
    assert geojson_resp.status_code == 200
    assert geojson_resp.json()["type"] == "FeatureCollection"

    csv_resp = await client.get("/api/v1/gis/export.csv")
    assert csv_resp.status_code == 200
    assert "record_type,id,label_or_title" in csv_resp.text

    # 5. Verify web dashboard HTML is served
    ui = await client.get("/")
    assert ui.status_code == 200
    assert "Leaflet" in ui.text or "leaflet" in ui.text
