"""Coordinate Reference System (CRS) helpers for WGS84 <-> Indian UTM Zone 44N."""

import math
from functools import lru_cache

from pyproj import Transformer


@lru_cache(maxsize=4)
def _get_transformers(utm_epsg: str) -> tuple[Transformer, Transformer]:
    to_utm = Transformer.from_crs("EPSG:4326", utm_epsg, always_xy=True)
    to_wgs = Transformer.from_crs(utm_epsg, "EPSG:4326", always_xy=True)
    return to_utm, to_wgs


def wgs84_to_utm(lat: float, lon: float, *, utm_epsg: str = "EPSG:32644") -> tuple[float, float]:
    """Convert WGS84 latitude/longitude to metric UTM easting/northing."""
    to_utm, _ = _get_transformers(utm_epsg)
    x, y = to_utm.transform(lon, lat)
    return float(x), float(y)


def utm_to_wgs84(x: float, y: float, *, utm_epsg: str = "EPSG:32644") -> tuple[float, float]:
    """Convert metric UTM easting/northing back to WGS84 (latitude, longitude)."""
    _, to_wgs = _get_transformers(utm_epsg)
    lon, lat = to_wgs.transform(x, y)
    return float(lat), float(lon)


def metric_distance_m(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    *,
    utm_epsg: str = "EPSG:32644",
) -> float:
    """Compute planar Euclidean distance in meters inside the local UTM projection."""
    x1, y1 = wgs84_to_utm(lat1, lon1, utm_epsg=utm_epsg)
    x2, y2 = wgs84_to_utm(lat2, lon2, utm_epsg=utm_epsg)
    return math.hypot(x2 - x1, y2 - y1)
