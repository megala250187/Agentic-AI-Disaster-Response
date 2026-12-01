"""GIS layer endpoints, NetworkX/OSMnx safe routing, and GeoJSON/CSV exports."""

import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_db_session
from app.gis.spatial_ops import (
    CHENNAI_SAMPLE_FLOOD_ZONES,
    build_csv_export,
    build_geojson_feature_collection,
)
from app.storage.repositories import (
    DispatchRepository,
    IncidentRepository,
    TelemetryRepository,
)

router = APIRouter(prefix="/api/v1/gis", tags=["gis"])


class RouteQueryRequest(BaseModel):
    """Origin/destination coordinates for flood-aware route calculation."""

    origin_lat: float = Field(ge=-90.0, le=90.0)
    origin_lon: float = Field(ge=-180.0, le=180.0)
    dest_lat: float = Field(ge=-90.0, le=90.0)
    dest_lon: float = Field(ge=-180.0, le=180.0)


@router.get("/layers")
async def get_gis_layers(
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> dict[str, Any]:
    """Return GeoJSON layers for Leaflet map rendering and road graph diagnostics."""
    _, graph_source = request.app.state.road_network.ensure_loaded()
    incidents = await IncidentRepository(session).list_all(limit=100)
    georefs = await TelemetryRepository(session).list_georef_objects(limit=100)
    dispatch_repo = DispatchRepository(session)
    units = await dispatch_repo.list_units()
    proposals = await dispatch_repo.list_proposals()

    fc = build_geojson_feature_collection(
        flood_zones=CHENNAI_SAMPLE_FLOOD_ZONES,
        incidents=incidents,
        georef_objects=georefs,
        units=units,
        proposals=proposals,
    )
    return {
        "region": "Chennai, Tamil Nadu, India",
        "graph_source": graph_source,
        "feature_collection": fc,
    }


@router.post("/route")
async def compute_flood_aware_route(
    body: RouteQueryRequest,
    request: Request,
) -> dict[str, Any]:
    """Compute an accessible route avoiding Chennai sample flood zones."""
    result = request.app.state.road_network.compute_safe_route(
        body.origin_lat,
        body.origin_lon,
        body.dest_lat,
        body.dest_lon,
        flood_zones=CHENNAI_SAMPLE_FLOOD_ZONES,
    )
    return {
        "accessible": result.accessible,
        "graph_source": result.graph_source,
        "advisory": result.advisory,
        "route": result.route.model_dump(),
    }


@router.get("/export.geojson")
async def export_geojson(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> Response:
    """Download current flood zones, incidents, detections, units, and routes as GeoJSON."""
    incidents = await IncidentRepository(session).list_all(limit=500)
    georefs = await TelemetryRepository(session).list_georef_objects(limit=500)
    dispatch_repo = DispatchRepository(session)
    units = await dispatch_repo.list_units()
    proposals = await dispatch_repo.list_proposals()

    fc = build_geojson_feature_collection(
        flood_zones=CHENNAI_SAMPLE_FLOOD_ZONES,
        incidents=incidents,
        georef_objects=georefs,
        units=units,
        proposals=proposals,
    )
    return Response(
        content=json.dumps(fc, indent=2),
        media_type="application/geo+json",
        headers={"Content-Disposition": 'attachment; filename="chennai_disaster_export.geojson"'},
    )


@router.get("/export.csv")
async def export_csv(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> Response:
    """Download current incidents and georeferenced detections as CSV."""
    incidents = await IncidentRepository(session).list_all(limit=500)
    georefs = await TelemetryRepository(session).list_georef_objects(limit=500)
    csv_text = build_csv_export(incidents=incidents, georef_objects=georefs)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="chennai_disaster_export.csv"'},
    )
