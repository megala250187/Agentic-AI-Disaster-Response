"""Estimated ground-plane georeferencing from NavIC 3D pose and camera intrinsics."""

import math

import numpy as np
from pyproj import Transformer

from app.domain.telemetry import DetectionEvent, GeoreferencedObject, NavicFix


def _rotation_enu(roll_deg: float, pitch_from_nadir_deg: float, yaw_deg: float) -> np.ndarray:
    """Build ENU rotation matrix: roll (Y), pitch forward (X), heading CW from North (Z)."""
    r, p, y = map(math.radians, (roll_deg, pitch_from_nadir_deg, -yaw_deg))
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)

    rx_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    ry_roll = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]])
    rz_yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz_yaw @ rx_pitch @ ry_roll


def georeference_detection(
    detection: DetectionEvent,
    fix: NavicFix,
    *,
    utm_epsg: str = "EPSG:32644",
) -> GeoreferencedObject:
    """Project a pixel bounding-box center onto ground coordinates (estimated)."""
    to_utm = Transformer.from_crs("EPSG:4326", utm_epsg, always_xy=True)
    to_wgs = Transformer.from_crs(utm_epsg, "EPSG:4326", always_xy=True)

    uav_e, uav_n = to_utm.transform(fix.longitude, fix.latitude)
    agl = max(5.0, float(fix.altitude_agl_m))

    bbox = detection.bbox
    cx = (bbox.x_min + bbox.x_max) / 2.0
    cy = (bbox.y_min + bbox.y_max) / 2.0
    w = float(bbox.image_width)
    h = float(bbox.image_height)

    # Camera intrinsics from horizontal FOV and pixel center
    hfov_rad = math.radians(detection.camera_fov_deg)
    fx = (w / 2.0) / math.tan(hfov_rad / 2.0)
    fy = fx
    nx = (cx - w / 2.0) / fx
    ny = (cy - h / 2.0) / fy

    # Camera frame: +Z optical axis, +X right, +Y down -> map to NED-like ray before gimbal/yaw.
    # At nadir (gimbal_pitch = -90 deg), optical axis points straight down (-Z in ENU).
    ray_cam = np.array([nx, -ny, 1.0], dtype=float)
    ray_cam /= np.linalg.norm(ray_cam)

    # Rotate from camera optical frame (nadir when gimbal_pitch == -90) to local ENU
    # Gimbal pitch: -90 = straight down, 0 = horizon forward (+North before yaw)
    pitch_from_nadir = 90.0 + fix.attitude.gimbal_pitch_deg + fix.attitude.pitch_deg
    effective_yaw = (fix.attitude.yaw_deg + fix.attitude.gimbal_yaw_deg) % 360.0

    # Local camera-down base vector in ENU: optical +Z -> (0, 0, -1), +X -> East, +Y(up) -> North
    ray_nadir_enu = np.array([ray_cam[0], ray_cam[1], -ray_cam[2]], dtype=float)

    # Tilt forward (+North) by pitch_from_nadir, roll around North, then rotate CW by heading
    rot = _rotation_enu(
        roll_deg=fix.attitude.roll_deg,
        pitch_from_nadir_deg=pitch_from_nadir,
        yaw_deg=effective_yaw,
    )
    ray_world = rot @ ray_nadir_enu

    # Intersect z = 0 ground plane from z = +agl; clamp shallow rays to prevent extreme projection
    dz = ray_world[2]
    if dz >= -0.15:
        dz = -0.15
    t = -agl / dz
    ground_e = float(uav_e + t * ray_world[0])
    ground_n = float(uav_n + t * ray_world[1])

    lon, lat = to_wgs.transform(ground_e, ground_n)

    # Estimated positional uncertainty combining NavIC HDOP, altitude AGL, and oblique angle
    oblique_factor = max(0.0, abs(90.0 + fix.attitude.gimbal_pitch_deg) / 45.0)
    uncertainty_m = round(max(1.5, fix.hdop * 2.5 + agl * 0.04 * (1.0 + oblique_factor)), 2)

    return GeoreferencedObject(
        detection_id=detection.detection_id,
        fix_id=fix.fix_id,
        uav_id=fix.uav_id,
        timestamp_utc=detection.timestamp_utc,
        label=detection.label,
        confidence=detection.confidence,
        latitude=round(float(lat), 7),
        longitude=round(float(lon), 7),
        utm_x=round(ground_e, 2),
        utm_y=round(ground_n, 2),
        utm_zone=utm_epsg,
        uncertainty_radius_m=uncertainty_m,
        integrity_status=fix.integrity_status,
    )
