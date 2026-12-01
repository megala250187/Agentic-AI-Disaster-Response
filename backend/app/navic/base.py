"""Abstract NavIC GNSS provider contract for simulator and hardware adapters."""

from typing import Protocol

from app.domain.telemetry import NavicFix


class NavicHardwareNotConnectedError(RuntimeError):
    """Raised when a physical NavIC serial/UDP receiver is requested but unavailable."""


class NavicProvider(Protocol):
    """Hardware-agnostic interface emitting canonical NavicFix records."""

    @property
    def adapter_name(self) -> str:
        """Identifier of the active telemetry adapter."""

    @property
    def is_simulated(self) -> bool:
        """True when telemetry originates from a simulator rather than live hardware."""

    def read_fix(self) -> NavicFix:
        """Return the latest NavIC fix."""
