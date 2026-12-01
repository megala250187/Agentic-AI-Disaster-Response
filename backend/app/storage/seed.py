"""Idempotent initial seeding for Chennai flood units and development demo accounts."""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.domain.dispatch import ResourceUnit, UnitStatus, UnitType
from app.security.auth import Role, hash_password
from app.storage.models import UserRow
from app.storage.repositories import DispatchRepository, UserRepository

CHENNAI_INITIAL_UNITS: tuple[ResourceUnit, ...] = (
    ResourceUnit(
        unit_id="unit-ndrf-guindy-01",
        callsign="NDRF-CHN-BOAT-01",
        unit_type=UnitType.NDRF_BOAT_TEAM,
        status=UnitStatus.AVAILABLE,
        latitude=13.0067,
        longitude=80.2206,
        capacity=12,
        station_name="Guindy Flood Staging Point",
    ),
    ResourceUnit(
        unit_id="unit-fire-adyar-01",
        callsign="FIRE-ADYAR-01",
        unit_type=UnitType.FIRE_RESCUE,
        status=UnitStatus.AVAILABLE,
        latitude=13.0012,
        longitude=80.2565,
        capacity=8,
        station_name="Adyar Fire & Rescue Station",
    ),
    ResourceUnit(
        unit_id="unit-amb-tnagar-01",
        callsign="EMRI-108-TNAGAR",
        unit_type=UnitType.AMBULANCE,
        status=UnitStatus.AVAILABLE,
        latitude=13.0345,
        longitude=80.2337,
        capacity=4,
        station_name="T. Nagar Emergency Hub",
    ),
    ResourceUnit(
        unit_id="unit-pump-mylapore-01",
        callsign="GCC-PUMP-MYLAPORE",
        unit_type=UnitType.PUMP_CREW,
        status=UnitStatus.AVAILABLE,
        latitude=13.0368,
        longitude=80.2676,
        capacity=6,
        station_name="Mylapore Stormwater Depot",
    ),
    ResourceUnit(
        unit_id="unit-uav-egmore-01",
        callsign="UAV-RECON-EGMORE",
        unit_type=UnitType.UAV_RECON,
        status=UnitStatus.AVAILABLE,
        latitude=13.0732,
        longitude=80.2609,
        capacity=2,
        station_name="Egmore State EOC",
    ),
)


async def seed_initial_chennai_state(session: AsyncSession, settings: Settings) -> None:
    """Seed Chennai emergency units and dev-only demo accounts when tables are empty."""
    dispatch_repo = DispatchRepository(session)
    existing_units = await dispatch_repo.list_units()
    if not existing_units:
        for unit in CHENNAI_INITIAL_UNITS:
            await dispatch_repo.upsert_unit(unit)

    if settings.app_env == "development":
        stmt = select(UserRow.user_id).limit(1)
        existing_user = (await session.execute(stmt)).scalar_one_or_none()
        if existing_user is None:
            user_repo = UserRepository(session)
            await user_repo.create_user(
                user_id="demo-operator-01",
                username="operator",
                password_hash=hash_password("ChennaiOp!2026"),  # noqa: S106
                role=Role.OPERATOR.value,
            )
            await user_repo.create_user(
                user_id="demo-coordinator-01",
                username="coordinator",
                password_hash=hash_password("ChennaiCoord!2026"),  # noqa: S106
                role=Role.COORDINATOR.value,
            )
