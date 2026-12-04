"""The shared vocabulary. Immutable values and closed enums only.

No I/O, no validation, no policy. A module that needs to decide
something imports these; this one decides nothing.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class ToolState(str, Enum):
    """What a probe may conclude about one external application.

    CLOSED ON PURPOSE. There is no `UNKNOWN` and no `PROBABLY_FINE`: a
    state that can absorb an unread answer is how an unverified tool
    becomes a dependency. `ABSENT` and `REFUSED` are the honest
    outcomes when nothing was proven.
    """

    ABSENT = "ABSENT"
    INSTALLED_UNVERIFIED = "INSTALLED_UNVERIFIED"
    READY = "READY"
    VERSION_MISMATCH = "VERSION_MISMATCH"
    LICENSE_ACTION_REQUIRED = "LICENSE_ACTION_REQUIRED"
    REFUSED = "REFUSED"


class TopologyMode(str, Enum):
    """Whether a return kept the base topology or replaced it.

    There is no third value. A sculpt that changed topology without
    saying so is the case that silently invalidates rig, UV, weight and
    shape-key reuse, so the vocabulary refuses to express it.
    """

    PRESERVED = "PRESERVED"
    DECLARED_REPLACEMENT = "DECLARED_REPLACEMENT"


class DccContractError(RuntimeError):
    """A manifest, path or digest that the contract refuses."""


@dataclass(frozen=True)
class Artifact:
    """One file in an exchange or return, bound by digest and size."""

    role: str
    path: str
    sha256: str
    bytes: int


@dataclass(frozen=True)
class ToolObservation:
    """What a read-only probe actually saw. Never what it assumed.

    `mode` records whether INTERACTIVE or UNATTENDED invocation was the
    thing verified -- an interactive success is not evidence of
    automation, and the two are not interchangeable.
    """

    capability: str
    technology_id: str
    state: ToolState
    exe: Path | None
    required_version: str | None
    observed_version: str | None
    mode: str
    use_scope: str
    reasons: tuple[str, ...]
