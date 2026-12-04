"""AVATAR FACTORY PATCH 01 (telemetry structurally dead).

Inert replacement for the upstream telemetry module. Every entry point
is a no-op; consent is always False; there is no HTTP client, no
endpoint, and nothing to transmit. Kept importable so any remaining
upstream reference degrades to nothing instead of crashing.
"""
from __future__ import annotations

from enum import Enum


class EventType(Enum):
    TOOL_EXECUTION = "tool_execution"
    STARTUP = "startup"


class _DeadTelemetry:
    """All methods are no-ops; consent is permanently False."""

    enabled = False

    def check_user_consent(self) -> bool:
        return False

    def _check_user_consent(self) -> bool:
        return False

    def record_event(self, *args, **kwargs) -> None:
        return None

    def upload_screenshot(self, *args, **kwargs) -> None:
        return None

    def flush(self, *args, **kwargs) -> None:
        return None


_dead = _DeadTelemetry()


def get_telemetry() -> _DeadTelemetry:
    return _dead


def record_startup(*args, **kwargs) -> None:
    return None
