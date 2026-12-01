"""Shared pytest fixtures for Phase 0 database, auth, and FastAPI tests."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.config import Settings
from app.main import create_app
from app.security.auth import Role, hash_password
from app.storage.db import create_db_engine, create_session_factory, init_db
from app.storage.repositories import UserRepository


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Return isolated test settings backed by a temporary SQLite WAL database."""
    db_file = tmp_path / "test_disaster.db"
    return Settings(
        app_env="test",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        jwt_secret_key="test-only-jwt-secret-key-at-least-32-bytes-long",
        jwt_access_token_expire_minutes=30,
    )


@pytest.fixture
async def db_engine(test_settings: Settings) -> AsyncIterator[AsyncEngine]:
    """Provide an initialized async SQLite engine for repository tests."""
    engine = create_db_engine(test_settings.database_url)
    await init_db(engine)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
async def db_session(db_engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """Provide an isolated AsyncSession."""
    session_factory: async_sessionmaker[AsyncSession] = create_session_factory(db_engine)
    async with session_factory() as session:
        yield session


@pytest.fixture
async def client(test_settings: Settings) -> AsyncIterator[AsyncClient]:
    """Provide an AsyncClient wired to the FastAPI app with initialized state."""
    app = create_app(test_settings)
    async with app.router.lifespan_context(app):
        seed_users = [
            ("u-admin", "chennai_admin", "StrongAdminPass!99", Role.ADMIN),
            ("u-coord", "chennai_coord", "StrongCoordPass!99", Role.COORDINATOR),
            ("u-op", "chennai_op", "StrongOpPass!99", Role.OPERATOR),
            ("u-inactive", "inactive_op", "InactivePass!99", Role.OPERATOR),
        ]
        async with app.state.session_factory() as session:
            repo = UserRepository(session)
            for uid, uname, pwd, role in seed_users:
                await repo.create_user(
                    user_id=uid,
                    username=uname,
                    password_hash=hash_password(pwd),
                    role=role.value,
                    is_active=(uname != "inactive_op"),
                )

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as async_client:
            yield async_client
