"""Authentication and RBAC verification endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_app_settings, get_db_session
from app.config import Settings
from app.domain.audit import AuditEvent, AuditEventType
from app.security.auth import (
    AuthenticatedUser,
    Role,
    create_access_token,
    get_current_user,
    require_roles,
    verify_password,
)
from app.storage.repositories import AuditRepository, UserRepository

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


class LoginRequest(BaseModel):
    """Username and password credentials for token issuance."""

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class TokenResponse(BaseModel):
    """JWT bearer token response."""

    access_token: str
    token_type: str = "bearer"  # noqa: S105
    expires_in_minutes: int
    role: Role


@router.post("/token", response_model=TokenResponse)
async def login_for_access_token(
    body: LoginRequest,
    settings: Annotated[Settings, Depends(get_app_settings)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> TokenResponse:
    """Authenticate a user against stored credentials and issue a JWT token."""
    user_repo = UserRepository(session)
    user_row = await user_repo.get_by_username(body.username)
    if user_row is None or not user_row.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not verify_password(body.password, user_row.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    auth_user = AuthenticatedUser(
        user_id=user_row.user_id,
        username=user_row.username,
        role=Role(user_row.role),
    )
    token = create_access_token(auth_user, settings)

    audit_repo = AuditRepository(session)
    await audit_repo.append(
        AuditEvent(
            event_type=AuditEventType.AUTH_LOGIN,
            actor_id=auth_user.user_id,
            actor_role=auth_user.role.value,
            entity_type="user",
            entity_id=auth_user.user_id,
            summary=f"Issued JWT access token for {auth_user.username}",
        )
    )

    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.jwt_access_token_expire_minutes,
        role=auth_user.role,
    )


@router.get("/me", response_model=AuthenticatedUser)
async def read_current_user(
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> AuthenticatedUser:
    """Return the authenticated caller's identity and role."""
    return current_user


@router.get("/rbac-check")
async def rbac_coordinator_or_admin_check(
    current_user: Annotated[
        AuthenticatedUser,
        Depends(require_roles(Role.ADMIN, Role.COORDINATOR)),
    ],
) -> dict[str, str]:
    """Endpoint restricted to Coordinator and Admin roles for RBAC verification."""
    return {
        "status": "authorized",
        "username": current_user.username,
        "role": current_user.role.value,
    }
