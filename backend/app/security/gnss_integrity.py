"""Physical plausibility and GNSS spoofing/degradation checks for NavIC fixes."""

import math

from app.domain.telemetry import FixQuality, IntegrityStatus, NavicFix


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def evaluate_gnss_integrity(
    fix: NavicFix,
    previous_fix: NavicFix | None = None,
    *,
    min_lat: float = 12.6,
    max_lat: float = 13.5,
    min_lon: float = 79.8,
    max_lon: float = 80.5,
    max_plausible_speed_mps: float = 120.0,
) -> NavicFix:
    """Assess NavIC fix quality, geofence bounds, and kinematic jump plausibility."""
    if fix.fix_quality == FixQuality.NO_FIX:
        return fix.model_copy(update={"integrity_status": IntegrityStatus.REJECTED})

    if not (min_lat <= fix.latitude <= max_lat and min_lon <= fix.longitude <= max_lon):
        return fix.model_copy(update={"integrity_status": IntegrityStatus.SUSPECT_SPOOF})

    if previous_fix is not None and previous_fix.uav_id == fix.uav_id:
        dt = abs((fix.timestamp_utc - previous_fix.timestamp_utc).total_seconds())
        if dt > 0.05:
            dist_m = _haversine_m(
                previous_fix.latitude, previous_fix.longitude, fix.latitude, fix.longitude
            )
            implied_speed = dist_m / dt
            if implied_speed > max_plausible_speed_mps:
                return fix.model_copy(update={"integrity_status": IntegrityStatus.SUSPECT_SPOOF})

    if fix.hdop > 5.0 or fix.satellites_used < 4:
        return fix.model_copy(update={"integrity_status": IntegrityStatus.DEGRADED})

    return fix.model_copy(update={"integrity_status": IntegrityStatus.VERIFIED})
