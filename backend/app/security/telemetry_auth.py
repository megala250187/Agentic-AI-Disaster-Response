"""HMAC-SHA256 telemetry signing, verification, and nonce/timestamp replay protection."""

import hashlib
import hmac
import json
from collections import OrderedDict
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from app.domain.telemetry import NavicFix


class TelemetryAuthError(ValueError):
    """Raised when telemetry HMAC signature or replay protection fails."""


class SignedTelemetryEnvelope(BaseModel):
    """Signed UAV telemetry wrapper validated before accepting NavIC fixes."""

    payload: dict[str, Any]
    nonce: str = Field(default_factory=lambda: str(uuid4()), min_length=8, max_length=128)
    issued_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    signature_hmac_sha256: str = Field(min_length=64, max_length=64)


def _canonical_message(
    payload: dict[str, Any],
    nonce: str,
    issued_at_utc: datetime,
) -> bytes:
    """Serialize envelope body deterministically for HMAC computation."""
    normalized_ts = (
        issued_at_utc.replace(tzinfo=UTC)
        if issued_at_utc.tzinfo is None
        else issued_at_utc.astimezone(UTC)
    )
    body = {
        "issued_at_utc": normalized_ts.isoformat(),
        "nonce": nonce,
        "payload": payload,
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def sign_telemetry_payload(
    payload: dict[str, Any],
    secret: str,
    *,
    nonce: str | None = None,
    issued_at_utc: datetime | None = None,
) -> SignedTelemetryEnvelope:
    """Create an HMAC-SHA256 signed telemetry envelope."""
    resolved_nonce = nonce or str(uuid4())
    resolved_ts = issued_at_utc or datetime.now(UTC)
    msg = _canonical_message(payload, resolved_nonce, resolved_ts)
    digest = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return SignedTelemetryEnvelope(
        payload=payload,
        nonce=resolved_nonce,
        issued_at_utc=resolved_ts,
        signature_hmac_sha256=digest,
    )


class ReplayProtector:
    """Bounded in-memory nonce + timestamp freshness tracker preventing packet replay."""

    def __init__(self, *, window_seconds: int = 300, max_nonces: int = 5000) -> None:
        self._window = timedelta(seconds=window_seconds)
        self._max_nonces = max_nonces
        self._seen: OrderedDict[str, datetime] = OrderedDict()

    def check_and_record(
        self, nonce: str, issued_at_utc: datetime, *, now: datetime | None = None
    ) -> None:
        """Reject stale, future-skewed, or previously seen nonces."""
        ref_now = now or datetime.now(UTC)
        ts = (
            issued_at_utc.replace(tzinfo=UTC)
            if issued_at_utc.tzinfo is None
            else issued_at_utc.astimezone(UTC)
        )
        if abs(ref_now - ts) > self._window:
            raise TelemetryAuthError(
                "Telemetry packet timestamp is outside the allowed replay window."
            )

        cutoff = ref_now - self._window
        while self._seen:
            oldest_nonce, oldest_ts = next(iter(self._seen.items()))
            if oldest_ts < cutoff:
                self._seen.pop(oldest_nonce)
            else:
                break

        if nonce in self._seen:
            raise TelemetryAuthError("Replay detected: telemetry nonce already consumed.")

        self._seen[nonce] = ts
        if len(self._seen) > self._max_nonces:
            self._seen.popitem(last=False)


def verify_signed_telemetry(
    envelope: SignedTelemetryEnvelope,
    secret: str,
    replay_protector: ReplayProtector,
    *,
    now: datetime | None = None,
) -> NavicFix:
    """Verify HMAC-SHA256 signature and replay freshness, returning a NavicFix."""
    expected_msg = _canonical_message(envelope.payload, envelope.nonce, envelope.issued_at_utc)
    expected_sig = hmac.new(secret.encode("utf-8"), expected_msg, hashlib.sha256).hexdigest()

    if not hmac.compare_digest(expected_sig, envelope.signature_hmac_sha256.lower()):
        raise TelemetryAuthError("Invalid telemetry HMAC-SHA256 signature.")

    replay_protector.check_and_record(envelope.nonce, envelope.issued_at_utc, now=now)

    try:
        return NavicFix.model_validate(envelope.payload)
    except Exception as exc:
        raise TelemetryAuthError(f"Malformed NavIC telemetry payload: {exc}") from exc
