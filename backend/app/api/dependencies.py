"""Shared FastAPI dependencies for settings and async database sessions."""

from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings


def get_app_settings(request: Request) -> Settings:
    """Return the Settings instance attached to FastAPI application state."""
    return request.app.state.settings


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield an async database session from the application session factory."""
    session_factory = request.app.state.session_factory
    async with session_factory() as session:
        yield session
