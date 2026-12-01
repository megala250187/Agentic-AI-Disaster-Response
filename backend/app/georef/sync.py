"""Timestamp alignment and linear interpolation across NavIC UAV fixes."""

from datetime import datetime

from app.domain.telemetry import NavicFix


def match_or_interpolate_fix(
    target_ts: datetime,
    fixes: list[NavicFix],
    *,
    max_gap_seconds: float = 30.0,
) -> NavicFix | None:
    """Return the closest or linearly interpolated NavicFix for a detection timestamp."""
    if not fixes:
        return None

    ordered = sorted(fixes, key=lambda f: f.timestamp_utc)
    if target_ts <= ordered[0].timestamp_utc:
        gap = (ordered[0].timestamp_utc - target_ts).total_seconds()
        return ordered[0] if gap <= max_gap_seconds else None
    if target_ts >= ordered[-1].timestamp_utc:
        gap = (target_ts - ordered[-1].timestamp_utc).total_seconds()
        return ordered[-1] if gap <= max_gap_seconds else None

    for before, after in zip(ordered, ordered[1:], strict=False):
        if before.timestamp_utc <= target_ts <= after.timestamp_utc:
            span = (after.timestamp_utc - before.timestamp_utc).total_seconds()
            if span <= 1e-6:
                return before
            if span > max_gap_seconds:
                return None
            ratio = (target_ts - before.timestamp_utc).total_seconds() / span
            return before.model_copy(
                update={
                    "timestamp_utc": target_ts,
                    "latitude": round(
                        before.latitude + ratio * (after.latitude - before.latitude), 7
                    ),
                    "longitude": round(
                        before.longitude + ratio * (after.longitude - before.longitude), 7
                    ),
                    "altitude_msl_m": round(
                        before.altitude_msl_m
                        + ratio * (after.altitude_msl_m - before.altitude_msl_m),
                        2,
                    ),
                    "altitude_agl_m": round(
                        before.altitude_agl_m
                        + ratio * (after.altitude_agl_m - before.altitude_agl_m),
                        2,
                    ),
                }
            )
    return None
