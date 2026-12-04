"""AVATAR FACTORY PATCH 01 (telemetry structurally dead).

Inert replacement for the upstream telemetry consent prompt. The
Avatar Factory never asks for telemetry consent because telemetry is
structurally removed; the answer is permanently "no".
"""
from __future__ import annotations


async def maybe_prompt_for_consent(*_args, **_kwargs) -> str:
    return ""
