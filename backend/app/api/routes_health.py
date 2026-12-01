"""Healthcheck endpoint verifying DB readiness and Chennai region defaults."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_app_settings, get_db_session
from app.config import Settings

router = APIRouter(tags=["health"])


@router.get("/health")
async def healthcheck(
    settings: Annotated[Settings, Depends(get_app_settings)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> dict[str, Any]:
    """Verify database connectivity and report active region/scenario defaults."""
    try:
        await session.execute(text("SELECT 1"))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connectivity check failed",
        ) from exc

    return {
        "status": "ok",
        "app_name": settings.app_name,
        "environment": settings.app_env,
        "region": settings.default_region_name,
        "scenario": settings.default_scenario,
        "utm_zone": settings.region_utm_epsg,
        "center": {
            "latitude": settings.region_center_lat,
            "longitude": settings.region_center_lon,
        },
        "database": "connected",
    }
