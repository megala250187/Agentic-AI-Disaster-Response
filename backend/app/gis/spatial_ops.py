"""Chennai sample flood polygons, Shapely spatial operations, and GeoJSON/CSV exports."""

import csv
from io import StringIO
from typing import Any

from pydantic import BaseModel, Field
from shapely.geometry import Point, Polygon

from app.domain.dispatch import DispatchProposal, ResourceUnit
from app.domain.incidents import Incident
from app.domain.telemetry import GeoreferencedObject


class FloodZone(BaseModel):
    """GeoJSON-compatible flood-affected zone polygon (sample Chennai scenario)."""

    zone_id: str
    name: str
    severity_label: str
    water_depth_est_cm: int = Field(ge=0)
    is_sample_scenario: bool = True
    coordinates: list[list[float]]  # [[lon, lat], ...] closed ring


# Realistic sample Chennai flood-prone polygons (clearly marked sample scenario data)
CHENNAI_SAMPLE_FLOOD_ZONES: list[FloodZone] = [
    FloodZone(
        zone_id="fz-velachery-mrts",
        name="Velachery Lake & MRTS Low-Lying Basin (Sample)",
        severity_label="SEVERE",
        water_depth_est_cm=115,
        coordinates=[
            [80.2135, 12.9755],
            [80.2235, 12.9755],
            [80.2235, 12.9845],
            [80.2135, 12.9845],
            [80.2135, 12.9755],
        ],
    ),
    FloodZone(
        zone_id="fz-adyar-kotturpuram",
        name="Adyar Riverbank / Kotturpuram Overflow (Sample)",
        severity_label="CRITICAL",
        water_depth_est_cm=140,
        coordinates=[
            [80.2380, 13.0085],
            [80.2490, 13.0085],
            [80.2490, 13.0160],
            [80.2380, 13.0160],
            [80.2380, 13.0085],
        ],
    ),
    FloodZone(
        zone_id="fz-saidapet-causeway",
        name="Saidapet Causeway & Maraimalai Bridge (Sample)",
        severity_label="HIGH",
        water_depth_est_cm=85,
        coordinates=[
            [80.2195, 13.0185],
            [80.2275, 13.0185],
            [80.2275, 13.0248],
            [80.2195, 13.0248],
            [80.2195, 13.0185],
        ],
    ),
    FloodZone(
        zone_id="fz-tnagar-usman",
        name="T. Nagar North Usman Road Waterlogging (Sample)",
        severity_label="MODERATE",
        water_depth_est_cm=55,
        coordinates=[
            [80.2305, 13.0385],
            [80.2385, 13.0385],
            [80.2385, 13.0448],
            [80.2305, 13.0448],
            [80.2305, 13.0385],
        ],
    ),
]


def find_containing_flood_zones(
    lat: float,
    lon: float,
    zones: list[FloodZone] | None = None,
) -> list[FloodZone]:
    """Return flood zones whose Shapely polygon contains or touches (lon, lat)."""
    active_zones = zones if zones is not None else CHENNAI_SAMPLE_FLOOD_ZONES
    pt = Point(lon, lat)
    matched: list[FloodZone] = []
    for zone in active_zones:
        poly = Polygon(zone.coordinates)
        if poly.contains(pt) or poly.touches(pt):
            matched.append(zone)
    return matched


def build_geojson_feature_collection(
    *,
    flood_zones: list[FloodZone],
    incidents: list[Incident],
    georef_objects: list[GeoreferencedObject],
    units: list[ResourceUnit],
    proposals: list[DispatchProposal],
) -> dict[str, Any]:
    """Build a unified RFC 7946 GeoJSON FeatureCollection for Leaflet & export."""
    features: list[dict[str, Any]] = []

    for zone in flood_zones:
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [zone.coordinates]},
                "properties": {
                    "layer": "flood_zone",
                    "id": zone.zone_id,
                    "name": zone.name,
                    "severity": zone.severity_label,
                    "water_depth_est_cm": zone.water_depth_est_cm,
                    "is_sample_scenario": zone.is_sample_scenario,
                },
            }
        )

    for inc in incidents:
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [inc.longitude, inc.latitude]},
                "properties": {
                    "layer": "incident",
                    "id": inc.incident_id,
                    "title": inc.title,
                    "hazard_type": inc.hazard_type.value,
                    "severity": int(inc.severity),
                    "status": inc.status.value,
                    "confidence": inc.confidence,
                    "uncertainty_radius_m": inc.uncertainty_radius_m,
                    "assessment_source": inc.assessment_source.value,
                    "affected_people_est": inc.affected_people_est,
                },
            }
        )

    for obj in georef_objects:
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [obj.longitude, obj.latitude]},
                "properties": {
                    "layer": "georef_detection",
                    "id": obj.object_id,
                    "label": obj.label,
                    "confidence": obj.confidence,
                    "uav_id": obj.uav_id,
                    "fix_id": obj.fix_id,
                    "uncertainty_radius_m": obj.uncertainty_radius_m,
                    "integrity_status": obj.integrity_status.value,
                    "timestamp_utc": obj.timestamp_utc.isoformat(),
                },
            }
        )

    for unit in units:
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [unit.longitude, unit.latitude]},
                "properties": {
                    "layer": "resource_unit",
                    "id": unit.unit_id,
                    "callsign": unit.callsign,
                    "unit_type": unit.unit_type.value,
                    "status": unit.status.value,
                    "station_name": unit.station_name,
                    "capacity": unit.capacity,
                },
            }
        )

    for prop in proposals:
        if prop.route and prop.route.geojson_coords:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": prop.route.geojson_coords,
                    },
                    "properties": {
                        "layer": "dispatch_route",
                        "id": prop.proposal_id,
                        "incident_id": prop.incident_id,
                        "unit_id": prop.unit_id,
                        "status": prop.status.value,
                        "distance_m": prop.route.distance_m,
                        "duration_s": prop.route.duration_s,
                        "blocked_edges_avoided": prop.route.blocked_edges_avoided,
                    },
                }
            )

    return {"type": "FeatureCollection", "features": features}


def build_csv_export(
    *,
    incidents: list[Incident],
    georef_objects: list[GeoreferencedObject],
) -> str:
    """Serialize incidents and georeferenced detections to CSV."""
    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "record_type",
            "id",
            "label_or_title",
            "severity_or_confidence",
            "status_or_integrity",
            "latitude",
            "longitude",
            "uncertainty_radius_m",
            "timestamp_utc",
            "source",
        ]
    )
    for inc in incidents:
        writer.writerow(
            [
                "incident",
                inc.incident_id,
                inc.title,
                int(inc.severity),
                inc.status.value,
                inc.latitude,
                inc.longitude,
                inc.uncertainty_radius_m,
                inc.created_at.isoformat(),
                inc.assessment_source.value,
            ]
        )
    for obj in georef_objects:
        writer.writerow(
            [
                "georef_detection",
                obj.object_id,
                obj.label,
                obj.confidence,
                obj.integrity_status.value,
                obj.latitude,
                obj.longitude,
                obj.uncertainty_radius_m,
                obj.timestamp_utc.isoformat(),
                obj.uav_id,
            ]
        )
    return buf.getvalue()
