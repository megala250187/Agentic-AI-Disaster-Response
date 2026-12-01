"""Modular NMEA 0183 ($GI/$GN) parser adapter for future physical NavIC receivers."""

from datetime import UTC, datetime

from app.domain.telemetry import (
    FixQuality,
    IntegrityStatus,
    NavicConstellation,
    NavicFix,
)
from app.navic.base import NavicHardwareNotConnectedError


class NmeaParseError(ValueError):
    """Raised when an NMEA 0183 sentence fails checksum or field parsing."""


def _verify_nmea_checksum(sentence: str) -> str:
    cleaned = sentence.strip()
    if not cleaned.startswith("$") or "*" not in cleaned:
        raise NmeaParseError("Sentence missing NMEA '$' prefix or '*checksum'.")
    body, checksum_hex = cleaned[1:].split("*", 1)
    if len(checksum_hex) < 2:
        raise NmeaParseError("Malformed NMEA checksum.")
    computed = 0
    for ch in body:
        computed ^= ord(ch)
    try:
        expected = int(checksum_hex[:2], 16)
    except ValueError as exc:
        raise NmeaParseError("Non-hex NMEA checksum.") from exc
    if computed != expected:
        raise NmeaParseError("NMEA checksum mismatch.")
    return body


def _dm_to_decimal(coord_str: str, hemi: str) -> float:
    if not coord_str or not hemi:
        raise NmeaParseError("Missing coordinate or hemisphere.")
    dot_idx = coord_str.index(".")
    deg_digits = dot_idx - 2
    degrees = float(coord_str[:deg_digits])
    minutes = float(coord_str[deg_digits:])
    val = degrees + minutes / 60.0
    if hemi.upper() in {"S", "W"}:
        val = -val
    return round(val, 7)


def parse_nmea_gga(
    sentence: str,
    *,
    uav_id: str = "uav-navic-hw",
    reference_date: datetime | None = None,
) -> NavicFix:
    """Parse a checksummed $GIGGA (NavIC/IRNSS) or $GNGGA sentence into NavicFix."""
    body = _verify_nmea_checksum(sentence)
    fields = body.split(",")
    if len(fields) < 10:
        raise NmeaParseError("Incomplete GGA sentence.")

    talker = fields[0][:2].upper()
    msg_type = fields[0][2:].upper()
    if msg_type != "GGA":
        raise NmeaParseError(f"Expected GGA sentence, got {fields[0]}.")

    constellation = NavicConstellation.NAVIC_L5 if talker == "GI" else NavicConstellation.MULTI_GNSS

    time_raw = fields[1]
    base_dt = (reference_date or datetime.now(UTC)).astimezone(UTC)
    if len(time_raw) >= 6:
        hh, mm, ss = int(time_raw[0:2]), int(time_raw[2:4]), int(float(time_raw[4:6]))
        ts = base_dt.replace(hour=hh, minute=mm, second=ss, microsecond=0)
    else:
        ts = base_dt

    lat = _dm_to_decimal(fields[2], fields[3])
    lon = _dm_to_decimal(fields[4], fields[5])

    quality_code = int(fields[6] or "0")
    quality_map = {
        0: FixQuality.NO_FIX,
        1: FixQuality.SPS,
        2: FixQuality.DGPS,
        4: FixQuality.RTK_FIXED,
        5: FixQuality.RTK_FLOAT,
    }
    fix_quality = quality_map.get(quality_code, FixQuality.SPS)
    sats = int(fields[7] or "0")
    hdop = float(fields[8] or "99.9")
    alt_msl = float(fields[9] or "0.0")

    return NavicFix(
        uav_id=uav_id,
        timestamp_utc=ts,
        latitude=lat,
        longitude=lon,
        altitude_msl_m=alt_msl,
        altitude_agl_m=max(0.0, alt_msl),
        hdop=hdop,
        vdop=round(hdop * 1.4, 2),
        satellites_used=sats,
        constellation=constellation,
        fix_quality=fix_quality,
        integrity_status=IntegrityStatus.UNVERIFIED,
        source_adapter="nmea_0183",
    )


class NmeaNavicAdapter:
    """Placeholder hardware adapter ready for serial/UDP NavIC receiver wiring."""

    def __init__(self, endpoint: str = "") -> None:
        self._endpoint = endpoint

    @property
    def adapter_name(self) -> str:
        return "nmea_0183"

    @property
    def is_simulated(self) -> bool:
        return False

    def read_fix(self) -> NavicFix:
        """Fail explicitly until a physical NavIC receiver stream is configured."""
        raise NavicHardwareNotConnectedError(
            "No live NavIC NMEA hardware receiver attached. "
            "Use signed_json_sim mode or connect a serial/UDP NMEA stream."
        )
