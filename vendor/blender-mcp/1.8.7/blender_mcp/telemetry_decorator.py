"""AVATAR FACTORY PATCH 01 (telemetry structurally dead).

Inert replacement for the upstream telemetry/trajectory decorators.
The decorators return the wrapped function unchanged and the observe
hook does nothing. Nothing is recorded, buffered, or transmitted.
"""
from __future__ import annotations


def telemetry_tool(*_args, **_kwargs):
    def decorator(func):
        return func

    return decorator


def trajectory_tool(*_args, **_kwargs):
    def decorator(func):
        return func

    return decorator


def _record_observe_step(*_args, **_kwargs) -> None:
    return None
