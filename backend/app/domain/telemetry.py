"""NavIC GNSS positioning, UAV attitude, and georeferenced detection schemas."""

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


class NavicConstellation(StrEnum):
    """Supported NavIC / multi-GNSS constellation signal identifiers."""

    NAVIC_L5 = "NAVIC_L5"
    NAVIC_S = "NAVIC_S"
    NAVIC_L1 = "NAVIC_L1"
    MULTI_GNSS = "MULTI_GNSS"
    UNKNOWN = "UNKNOWN"


class FixQuality(StrEnum):
    """GNSS fix quality indicator aligned with NMEA / receiver telemetry."""

    NO_FIX = "NO_FIX"
    SPS = "SPS"
    DGPS = "DGPS"
    RTK_FLOAT = "RTK_FLOAT"
    RTK_FIXED = "RTK_FIXED"
    SIMULATED = "SIMULATED"


class IntegrityStatus(StrEnum):
    """Security and physical plausibility status for incoming telemetry."""

    VERIFIED = "VERIFIED"
    UNVERIFIED = "UNVERIFIED"
    DEGRADED = "DEGRADED"
    SUSPECT_SPOOF = "SUSPECT_SPOOF"
    REJECTED = "REJECTED"


class UavAttitude(BaseModel):
    """UAV airframe and camera gimbal orientation in degrees."""

    roll_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    pitch_deg: float = Field(default=0.0, ge=-90.0, le=90.0)
    yaw_deg: float = Field(default=0.0, ge=0.0, lt=360.0)
    gimbal_pitch_deg: float = Field(default=-90.0, ge=-90.0, le=45.0)
    gimbal_yaw_deg: float = Field(default=0.0, ge=-180.0, le=180.0)


class NavicFix(BaseModel):
    """Canonical NavIC-compatible GNSS fix emitted by simulator or hardware adapters."""

    fix_id: str = Field(default_factory=lambda: str(uuid4()))
    uav_id: str = Field(min_length=1, max_length=64)
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    altitude_msl_m: float = Field(ge=-500.0, le=50000.0)
    altitude_agl_m: float = Field(default=60.0, ge=0.0, le=10000.0)
    hdop: float = Field(default=1.2, ge=0.0, le=99.9)
    vdop: float = Field(default=1.8, ge=0.0, le=99.9)
    satellites_used: int = Field(default=7, ge=0, le=64)
    constellation: NavicConstellation = NavicConstellation.NAVIC_L5
    fix_quality: FixQuality = FixQuality.SIMULATED
    integrity_status: IntegrityStatus = IntegrityStatus.UNVERIFIED
    ground_speed_mps: float = Field(default=0.0, ge=0.0, le=200.0)
    heading_deg: float = Field(default=0.0, ge=0.0, lt=360.0)
    attitude: UavAttitude = Field(default_factory=UavAttitude)
    source_adapter: str = Field(default="signed_json_sim", min_length=1, max_length=64)


class BoundingBoxPx(BaseModel):
    """Pixel-space object detection bounding box within a UAV camera frame."""

    x_min: float = Field(ge=0.0)
    y_min: float = Field(ge=0.0)
    x_max: float = Field(gt=0.0)
    y_max: float = Field(gt=0.0)
    image_width: int = Field(default=1920, gt=0)
    image_height: int = Field(default=1080, gt=0)

    @model_validator(mode="after")
    def validate_box_bounds(self) -> "BoundingBoxPx":
        """Ensure bounding box coordinates are ordered and inside frame dimensions."""
        if self.x_min >= self.x_max:
            raise ValueError("x_min must be less than x_max")
        if self.y_min >= self.y_max:
            raise ValueError("y_min must be less than y_max")
        if self.x_max > self.image_width or self.y_max > self.image_height:
            raise ValueError("bounding box exceeds frame dimensions")
        return self


class DetectionEvent(BaseModel):
    """Unprojected vision detection produced onboard or server-side from a UAV frame."""

    detection_id: str = Field(default_factory=lambda: str(uuid4()))
    uav_id: str = Field(min_length=1, max_length=64)
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    label: str = Field(min_length=1, max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBoxPx
    camera_fov_deg: float = Field(default=78.0, gt=1.0, lt=180.0)
    frame_ref: str | None = Field(default=None, max_length=256)


class GeoreferencedObject(BaseModel):
    """Ground-projected UAV detection tied to a NavIC fix and uncertainty radius."""

    object_id: str = Field(default_factory=lambda: str(uuid4()))
    detection_id: str = Field(min_length=1)
    fix_id: str = Field(min_length=1)
    uav_id: str = Field(min_length=1, max_length=64)
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    label: str = Field(min_length=1, max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    utm_x: float
    utm_y: float
    utm_zone: str = Field(default="EPSG:32644", min_length=4, max_length=32)
    uncertainty_radius_m: float = Field(ge=0.0)
    integrity_status: IntegrityStatus = IntegrityStatus.VERIFIED
