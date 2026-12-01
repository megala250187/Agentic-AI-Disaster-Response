"""Tests for NavIC HMAC/replay protection, NMEA parser, GNSS integrity, and georeferencing."""

from datetime import UTC, datetime, timedelta

import pytest
from httpx import AsyncClient

from app.domain.telemetry import (
    BoundingBoxPx,
    DetectionEvent,
    IntegrityStatus,
    NavicConstellation,
    NavicFix,
    UavAttitude,
)
from app.georef.projector import georeference_detection
from app.georef.sync import match_or_interpolate_fix
from app.gis.crs import metric_distance_m
from app.navic.base import NavicHardwareNotConnectedError
from app.navic.nmea_adapter import NmeaNavicAdapter, NmeaParseError, parse_nmea_gga
from app.navic.simulator import SignedJsonNavicSimulator
from app.security.gnss_integrity import evaluate_gnss_integrity
from app.security.telemetry_auth import (
    ReplayProtector,
    TelemetryAuthError,
    sign_telemetry_payload,
    verify_signed_telemetry,
)


def test_hmac_verification_and_replay_protection() -> None:
    secret = "test-navic-hmac-secret-key"
    sim = SignedJsonNavicSimulator(secret)
    rp = ReplayProtector(window_seconds=120)
    env = sim.build_signed_envelope()

    fix = verify_signed_telemetry(env, secret, rp)
    assert fix.uav_id == "uav-chennai-sim-01"

    # Replaying the exact same nonce must fail
    with pytest.raises(TelemetryAuthError, match="Replay"):
        verify_signed_telemetry(env, secret, rp)

    # Tampered payload must fail HMAC verification
    tampered = env.model_copy(update={"payload": {**env.payload, "latitude": 9.999}})
    with pytest.raises(TelemetryAuthError, match="HMAC"):
        verify_signed_telemetry(tampered, secret, rp)

    # Stale timestamp outside replay window must fail
    stale_ts = datetime.now(UTC) - timedelta(minutes=15)
    stale_env = sign_telemetry_payload(fix.model_dump(mode="json"), secret, issued_at_utc=stale_ts)
    with pytest.raises(TelemetryAuthError, match="replay window"):
        verify_signed_telemetry(stale_env, secret, rp)


def test_gnss_integrity_and_nmea_parser() -> None:
    base = NavicFix(
        uav_id="uav-1",
        timestamp_utc=datetime.now(UTC),
        latitude=13.01,
        longitude=80.24,
        altitude_msl_m=80.0,
        hdop=1.1,
        satellites_used=7,
    )
    assert evaluate_gnss_integrity(base).integrity_status == IntegrityStatus.VERIFIED

    # Sudden teleport jump within 1 second -> SUSPECT_SPOOF
    jumped = base.model_copy(
        update={
            "timestamp_utc": base.timestamp_utc + timedelta(seconds=1),
            "latitude": 13.09,
        }
    )
    assert evaluate_gnss_integrity(jumped, base).integrity_status == IntegrityStatus.SUSPECT_SPOOF

    # Valid $GIGGA sentence (compute checksum dynamically)
    body = "GIGGA,063000.00,1304.9620,N,08016.2420,E,1,08,1.1,18.5,M,-85.0,M,,"
    csum = 0
    for ch in body:
        csum ^= ord(ch)
    nmea = f"${body}*{csum:02X}"
    parsed = parse_nmea_gga(nmea)
    assert parsed.constellation == NavicConstellation.NAVIC_L5
    assert parsed.satellites_used == 8
    assert parsed.latitude == pytest.approx(13.0827, abs=1e-3)

    with pytest.raises(NmeaParseError):
        parse_nmea_gga(f"${body}*FF")

    with pytest.raises(NavicHardwareNotConnectedError):
        NmeaNavicAdapter().read_fix()


def test_georeferencing_nadir_and_oblique_projection() -> None:
    t0 = datetime.now(UTC)
    fix_nadir = NavicFix(
        uav_id="uav-1",
        timestamp_utc=t0,
        latitude=13.0012,
        longitude=80.2565,
        altitude_msl_m=112.0,
        altitude_agl_m=100.0,
        hdop=1.0,
        integrity_status=IntegrityStatus.VERIFIED,
        attitude=UavAttitude(roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0, gimbal_pitch_deg=-90.0),
    )
    det_center = DetectionEvent(
        uav_id="uav-1",
        timestamp_utc=t0,
        label="bus",
        confidence=0.9,
        bbox=BoundingBoxPx(
            x_min=490, y_min=490, x_max=510, y_max=510, image_width=1000, image_height=1000
        ),
    )
    proj_nadir = georeference_detection(det_center, fix_nadir)
    assert (
        metric_distance_m(
            fix_nadir.latitude, fix_nadir.longitude, proj_nadir.latitude, proj_nadir.longitude
        )
        < 1.0
    )
    assert proj_nadir.uncertainty_radius_m >= 2.0

    # Looking 30 deg forward from nadir while facing North (yaw=0) shifts ground point North
    fix_north = fix_nadir.model_copy(
        update={
            "attitude": UavAttitude(
                roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0, gimbal_pitch_deg=-60.0
            )
        }
    )
    proj_north = georeference_detection(det_center, fix_north)
    assert proj_north.latitude > fix_nadir.latitude

    # Fix interpolation check
    fix_later = fix_nadir.model_copy(
        update={"timestamp_utc": t0 + timedelta(seconds=10), "latitude": 13.0022}
    )
    mid = match_or_interpolate_fix(t0 + timedelta(seconds=5), [fix_nadir, fix_later])
    assert mid is not None
    assert mid.latitude == pytest.approx(13.0017, abs=1e-5)


async def test_telemetry_and_georef_endpoints(client: AsyncClient) -> None:
    step_resp = await client.post("/api/v1/telemetry/navic/simulate-step")
    assert step_resp.status_code == 200
    step_data = step_resp.json()
    assert step_data["is_simulated"] is True
    assert step_data["signature_verified"] is True

    # Invalid HMAC envelope rejected with 401
    bad_ingest = await client.post(
        "/api/v1/telemetry/navic/ingest",
        json={
            "payload": step_data["fix"],
            "nonce": "manual-nonce-12345",
            "issued_at_utc": datetime.now(UTC).isoformat(),
            "signature_hmac_sha256": "0" * 64,
        },
    )
    assert bad_ingest.status_code == 401

    det = DetectionEvent(
        uav_id=step_data["fix"]["uav_id"],
        label="person",
        confidence=0.88,
        bbox=BoundingBoxPx(x_min=100, y_min=100, x_max=200, y_max=250),
    )
    georef_resp = await client.post(
        "/api/v1/telemetry/georef",
        json={"uav_id": step_data["fix"]["uav_id"], "detections": [det.model_dump(mode="json")]},
    )
    assert georef_resp.status_code == 200
    objs = georef_resp.json()
    assert len(objs) == 1
    assert objs[0]["utm_zone"] == "EPSG:32644"
