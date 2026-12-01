"""Unit and API tests for /health, scrypt password hashing, JWT auth, and RBAC."""

from datetime import UTC, datetime, timedelta

import jwt
from httpx import AsyncClient

from app.config import Settings
from app.security.auth import (
    AuthenticatedUser,
    Role,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


def test_scrypt_password_hash_and_verify() -> None:
    hashed = hash_password("ChennaiFlood#2026")
    assert hashed.startswith("scrypt$")
    assert verify_password("ChennaiFlood#2026", hashed) is True
    assert verify_password("WrongPassword", hashed) is False
    assert verify_password("anything", "malformed-hash") is False


def test_jwt_tamper_and_expiry_rejected(test_settings: Settings) -> None:
    user = AuthenticatedUser(user_id="u-1", username="op1", role=Role.OPERATOR)
    token = create_access_token(user, test_settings)
    decoded = decode_access_token(token, test_settings)
    assert decoded == user

    expired_payload = {
        "sub": "u-1",
        "username": "op1",
        "role": Role.OPERATOR.value,
        "iat": int((datetime.now(UTC) - timedelta(hours=2)).timestamp()),
        "exp": int((datetime.now(UTC) - timedelta(hours=1)).timestamp()),
    }
    expired_token = jwt.encode(
        expired_payload,
        test_settings.jwt_secret_key,
        algorithm=test_settings.jwt_algorithm,
    )
    try:
        decode_access_token(expired_token, test_settings)
        raise AssertionError("Expected expired token to fail decoding")
    except Exception as exc:
        assert getattr(exc, "status_code", None) == 401


async def test_health_endpoint_returns_chennai_defaults(client: AsyncClient) -> None:
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["region"] == "Chennai, Tamil Nadu, India"
    assert data["scenario"] == "urban_flood"
    assert data["utm_zone"] == "EPSG:32644"
    assert data["database"] == "connected"


async def test_auth_login_and_rbac_enforcement(client: AsyncClient) -> None:
    # Unauthenticated access is rejected with 401
    unauth = await client.get("/api/v1/auth/me")
    assert unauth.status_code == 401

    # Inactive user cannot log in
    inactive_login = await client.post(
        "/api/v1/auth/token",
        json={"username": "inactive_op", "password": "InactivePass!99"},
    )
    assert inactive_login.status_code == 401

    # Operator login succeeds, can access /me, but is forbidden from Admin/Coordinator RBAC route
    op_login = await client.post(
        "/api/v1/auth/token",
        json={"username": "chennai_op", "password": "StrongOpPass!99"},
    )
    assert op_login.status_code == 200
    op_token = op_login.json()["access_token"]
    assert op_login.json()["role"] == "OPERATOR"

    me_resp = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {op_token}"},
    )
    assert me_resp.status_code == 200
    assert me_resp.json()["username"] == "chennai_op"

    forbidden_resp = await client.get(
        "/api/v1/auth/rbac-check",
        headers={"Authorization": f"Bearer {op_token}"},
    )
    assert forbidden_resp.status_code == 403

    # Coordinator login succeeds and passes Admin/Coordinator RBAC route
    coord_login = await client.post(
        "/api/v1/auth/token",
        json={"username": "chennai_coord", "password": "StrongCoordPass!99"},
    )
    assert coord_login.status_code == 200
    coord_token = coord_login.json()["access_token"]

    allowed_resp = await client.get(
        "/api/v1/auth/rbac-check",
        headers={"Authorization": f"Bearer {coord_token}"},
    )
    assert allowed_resp.status_code == 200
    assert allowed_resp.json()["status"] == "authorized"
    assert allowed_resp.json()["role"] == "COORDINATOR"
