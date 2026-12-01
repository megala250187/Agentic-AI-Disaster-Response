"""FastAPI application factory and lifespan initialization."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes_auth import router as auth_router
from app.api.routes_gis import router as gis_router
from app.api.routes_health import router as health_router
from app.api.routes_operations import router as operations_router
from app.api.routes_telemetry import router as telemetry_router
from app.api.routes_vision import router as vision_router
from app.config import Settings, get_settings
from app.gis.road_network import ChennaiRoadNetwork
from app.navic.simulator import SignedJsonNavicSimulator
from app.security.telemetry_auth import ReplayProtector
from app.storage.db import create_db_engine, create_session_factory, init_db
from app.storage.seed import seed_initial_chennai_state

_WEB_DIR = Path(__file__).resolve().parents[2] / "frontend" / "web"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_db_engine(resolved_settings.database_url, echo=resolved_settings.debug)
        await init_db(engine)
        session_factory = create_session_factory(engine)

        async with session_factory() as seed_session:
            await seed_initial_chennai_state(seed_session, resolved_settings)

        app.state.settings = resolved_settings
        app.state.engine = engine
        app.state.session_factory = session_factory
        app.state.replay_protector = ReplayProtector(
            window_seconds=resolved_settings.navic_replay_window_seconds
        )
        app.state.navic_sim = SignedJsonNavicSimulator(
            hmac_secret=resolved_settings.navic_hmac_secret
        )
        app.state.road_network = ChennaiRoadNetwork(cache_path=resolved_settings.osm_cache_path)
        try:
            yield
        finally:
            await engine.dispose()

    app = FastAPI(
        title=resolved_settings.app_name,
        version="0.2.0",
        description=(
            "Agentic AI Disaster Assessment & Emergency Response MVP (Chennai Urban Flood Scenario)"
        ),
        lifespan=lifespan,
    )
    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(vision_router)
    app.include_router(telemetry_router)
    app.include_router(gis_router)
    app.include_router(operations_router)

    if _WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_WEB_DIR)), name="web-static")

        @app.get("/", include_in_schema=False)
        async def serve_dashboard() -> FileResponse:
            return FileResponse(_WEB_DIR / "index.html")

    return app


app = create_app()
