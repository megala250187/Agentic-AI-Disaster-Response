"""Signed JSON NavIC telemetry simulator for Chennai urban flood patrol tracks."""

from datetime import UTC, datetime

from app.domain.telemetry import (
    FixQuality,
    IntegrityStatus,
    NavicConstellation,
    NavicFix,
    UavAttitude,
)
from app.security.telemetry_auth import SignedTelemetryEnvelope, sign_telemetry_payload

# Realistic Chennai urban flood patrol waypoints (clearly labeled SIMULATED)
CHENNAI_PATROL_WAYPOINTS: tuple[tuple[str, float, float, float], ...] = (
    ("Velachery MRTS Flood Corridor", 12.9802, 80.2185, 65.0),
    ("Adyar Riverbank / Kotturpuram", 13.0124, 80.2428, 72.0),
    ("Saidapet Causeway Overflow", 13.0213, 80.2231, 68.0),
    ("T. Nagar North Usman Road", 13.0418, 80.2341, 75.0),
    ("Guindy Industrial Waterlogging", 13.0067, 80.2206, 70.0),
)


class SignedJsonNavicSimulator:
    """Emits HMAC-SHA256 signed NavIC-like UAV telemetry over Chennai flood zones."""

    def __init__(self, hmac_secret: str, *, uav_id: str = "uav-chennai-sim-01") -> None:
        self._secret = hmac_secret
        self._uav_id = uav_id
        self._step = 0

    @property
    def adapter_name(self) -> str:
        return "signed_json_sim"

    @property
    def is_simulated(self) -> bool:
        return True

    def next_fix(self, *, timestamp_utc: datetime | None = None) -> NavicFix:
        """Advance along the simulated Chennai patrol corridor and return a NavicFix."""
        _, lat, lon, agl = CHENNAI_PATROL_WAYPOINTS[self._step % len(CHENNAI_PATROL_WAYPOINTS)]
        heading = float((self._step * 45) % 360)
        self._step += 1
        return NavicFix(
            uav_id=self._uav_id,
            timestamp_utc=timestamp_utc or datetime.now(UTC),
            latitude=lat,
            longitude=lon,
            altitude_msl_m=agl + 12.0,
            altitude_agl_m=agl,
            hdop=1.15,
            vdop=1.65,
            satellites_used=7,
            constellation=NavicConstellation.NAVIC_L5,
            fix_quality=FixQuality.SIMULATED,
            integrity_status=IntegrityStatus.UNVERIFIED,
            ground_speed_mps=11.5,
            heading_deg=heading,
            attitude=UavAttitude(
                roll_deg=1.5,
                pitch_deg=-3.0,
                yaw_deg=heading,
                gimbal_pitch_deg=-65.0,
                gimbal_yaw_deg=0.0,
            ),
            source_adapter=self.adapter_name,
        )

    def read_fix(self) -> NavicFix:
        """Satisfy NavicProvider protocol."""
        return self.next_fix()

    def build_signed_envelope(self, fix: NavicFix | None = None) -> SignedTelemetryEnvelope:
        """Wrap a simulated NavicFix inside an HMAC-SHA256 signed telemetry envelope."""
        resolved = fix or self.next_fix()
        return sign_telemetry_payload(resolved.model_dump(mode="json"), self._secret)
