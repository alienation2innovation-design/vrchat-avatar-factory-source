"""AFGEN FROZEN CONTRACT — the provider-neutral generation vocabulary.

This module is the seam between the Avatar Factory and *any* neural
image-to-3D model. It is frozen before the provider packages are
written so that a generator can be swapped for a different one at the
cost of registering a different name, and nothing else.

The rules this module enforces, rather than merely documents:

  1. NO GENERATOR NAME LEAKS. Nothing outside
     ``factory/generation/providers/<name>/`` may mention a specific
     model, vendor or setting. Generator settings travel inside
     ``params["<name>"]`` and reach the rest of the factory only as
     ``generator_params_digest``. A unit test greps for this.
  2. NEURAL OUTPUT IS NOT DETERMINISTIC. ``deterministic`` defaults to
     ``False`` and cannot be set True without recorded evidence. A
     candidate is pinned by *artifact hash + seed + weight digests*,
     exactly the way a non-reproducible ``.blend`` is pinned by a
     structural fingerprint.
  3. REFUSAL IS NOT FAILURE. ``GenerationRefusal`` is deliberately NOT
     a subclass of ``GenerationError``, so ``except GenerationError``
     can never quietly demote a refusal into a crash — or promote one.
  4. ALL ERRORS AT ONCE. Validation follows ``factory/validate.py``:
     every violation in the input is reported in one pass. Nothing is
     clamped, defaulted or repaired.
  5. RIGHTS ARE FAIL-CLOSED AND TWO-GATED. Authorisation to run a
     generator over our own source art (``reconstruction_authorized``)
     says nothing about whether the produced character may be sold
     (``commercial_use_cleared``). Both are recorded, never inferred
     from each other, and never invented.
  6. ABSENCE OF EVIDENCE IS NOT SUCCESS. Anything unmeasured is
     ``None`` — UNKNOWN — and never a plausible-looking zero.

One canonicalisation: digests here come from
``factory.rc1.contracts.canonical_json``/``digest``, the project's
single canonical serialisation, so a digest computed in this stage is
the same digest computed in the measurement stage. That import is a
one-way dependency on frozen, committed vocabulary; nothing in
``factory.rc1`` imports this module.

Versioning: ``CONTRACT_VERSION`` covers this vocabulary only. Changing
an enum member, a required field or the canonicalisation is a breaking
change and must bump it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from factory.rc1.contracts import canonical_json, digest, file_digest, short

CONTRACT_VERSION = "afgen-contract-0.1.0"
MANIFEST_VERSION = "afgen-generation-manifest-0.1.0"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,62}$")

__all__ = [
    "CONTRACT_VERSION",
    "MANIFEST_VERSION",
    "GenerationError",
    "GenerationRefusal",
    "GenerationTimeout",
    "GenerationCancelled",
    "GenerationMode",
    "Subject",
    "RefusalCode",
    "Budget",
    "ReferencePackRef",
    "GenerationRequest",
    "CandidateArtifact",
    "RefusalRecord",
    "GenerationResult",
    "RunEnvironment",
    "GenerationManifest",
    "canonical_json",
    "digest",
    "file_digest",
    "short",
    "utc_now",
    "is_sha256",
]


# ---------------------------------------------------------------------
# Errors — refusal is a first-class outcome, NOT a failure
# ---------------------------------------------------------------------


class GenerationError(RuntimeError):
    """Something went wrong: a crash, a timeout, a broken artifact.

    A job that raises this ends ``FAILED``.
    """


class GenerationTimeout(GenerationError):
    """A job exceeded the hard wall-clock ceiling from its ``Budget``."""


class GenerationCancelled(GenerationError):
    """A job observed a cancellation request and unwound cooperatively."""


class GenerationRefusal(Exception):
    """The generator *will not* run, and says why — all reasons at once.

    Deliberately NOT a subclass of :class:`GenerationError`. A refusal
    is a considered decision (budget cannot be honoured, licence not
    cleared, an excluded reference was detected), not a malfunction,
    and a job that raises it ends ``REFUSED`` rather than ``FAILED``.
    Making it a subclass would let one ``except GenerationError`` erase
    that distinction everywhere.
    """

    def __init__(self, reasons: Iterable[str] | str,
                 code: "RefusalCode | str" = "refused") -> None:
        if isinstance(reasons, str):
            reasons = [reasons]
        self.reasons: tuple[str, ...] = tuple(str(r) for r in reasons)
        if not self.reasons:
            raise ValueError("a refusal must carry at least one reason")
        self.code: str = (code.value if isinstance(code, Enum) else str(code))
        super().__init__(f"[{self.code}] " + "; ".join(self.reasons))

    def as_record(self, *, stage: str = "unknown") -> "RefusalRecord":
        return RefusalRecord(code=self.code, reasons=self.reasons, stage=stage)


# ---------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------


class GenerationMode(str, Enum):
    """How the subject is described to the generator."""

    SINGLE_IMAGE = "single_image"
    MULTI_VIEW = "multi_view"
    TEXT = "text"


class Subject(str, Enum):
    """What is being generated. A head-only candidate is aligned on the
    neck-interface plane; a full figure is aligned feet-at-zero; a hand
    is aligned on the wrist-interface plane, the same idea as the neck.

    A PART IS NOT A FIGURE, and that is why this enum exists rather
    than a free string: a hand generated from hand views and a hand
    that arrived on a full figure are different samples, and the ledger
    has to be able to say which one it is holding."""

    FULL_FIGURE = "full_figure"
    HEAD = "head"
    HAND = "hand"
    #: Shoulder/deltoid through wrist, one side. Aligned on the
    #: wrist-interface plane at the approved hand attachment, the same
    #: idea as the neck and the wrist. A side is its own subject: the
    #: left and right arms are generated independently and never
    #: mirrored, so the ledger must be able to say which one it holds.
    ARM = "arm"
    #: A wrist cuff garment, ONE SIDE per call, aligned on the wrist joint.
    #: Left and right are separate subjects and never mirrored. Recorded as its
    #: own subject so a cuff sample is never compared with an arm sample.
    CUFF = "cuff"


class RefusalCode(str, Enum):
    """Why a generator declined. Extending this is a contract change."""

    INVALID_REQUEST = "invalid_request"
    BUDGET_UNHONOURABLE = "budget_unhonourable"
    CAPABILITY_UNSUPPORTED = "capability_unsupported"
    RIGHTS_NOT_CLEARED = "rights_not_cleared"
    EXCLUDED_REFERENCE = "excluded_reference"
    RESOURCE_UNAVAILABLE = "resource_unavailable"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    OPERATOR_REQUESTED = "operator_requested"


# ---------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------


def utc_now() -> str:
    """The single UTC timestamp format used by this stage."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


def _enum_value(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


def _coerce_enum(raw: Any, enum_cls: type[Enum], path: str,
                 errors: list[str]) -> Any:
    if isinstance(raw, enum_cls):
        return raw
    allowed = ", ".join(m.value for m in enum_cls)
    if not isinstance(raw, str):
        errors.append(f"{path}: must be one of ({allowed}); got "
                      f"{type(raw).__name__}")
        return None
    try:
        return enum_cls(raw)
    except ValueError:
        errors.append(f"{path}: {raw!r} is not one of ({allowed})")
        return None


def _finite_positive(raw: Any, path: str, errors: list[str],
                     *, allow_zero: bool = False) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        errors.append(f"{path}: must be a number; got {type(raw).__name__}")
        return None
    value = float(raw)
    if value != value or value in (float("inf"), float("-inf")):
        errors.append(f"{path}: must be finite; got {raw!r}")
        return None
    if value < 0 or (value == 0 and not allow_zero):
        bound = ">= 0" if allow_zero else "> 0"
        errors.append(f"{path}: must be {bound}; got {raw!r}")
        return None
    return value


def _str_tuple(raw: Any, path: str, errors: list[str]) -> tuple[str, ...]:
    if isinstance(raw, str) or not isinstance(raw, Sequence):
        errors.append(f"{path}: must be a sequence of strings; got "
                      f"{type(raw).__name__}")
        return ()
    out: list[str] = []
    for index, item in enumerate(raw):
        if not isinstance(item, str):
            errors.append(f"{path}[{index}]: must be a string; got "
                          f"{type(item).__name__}")
            continue
        out.append(item)
    return tuple(out)


# ---------------------------------------------------------------------
# Budget — not advice
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class Budget:
    """A hard ceiling. A generator that cannot honour it REFUSES.

    It never truncates, downsamples silently, or returns fewer
    candidates while pretending the ceiling was met.
    """

    max_seconds: float
    max_vram_gb: float
    max_candidates: int

    def __post_init__(self) -> None:
        errors = self.check()
        if errors:
            raise GenerationRefusal(errors, RefusalCode.INVALID_REQUEST)

    def check(self) -> list[str]:
        errors: list[str] = []
        _finite_positive(self.max_seconds, "budget.max_seconds", errors)
        _finite_positive(self.max_vram_gb, "budget.max_vram_gb", errors,
                         allow_zero=True)
        if isinstance(self.max_candidates, bool) or \
                not isinstance(self.max_candidates, int):
            errors.append("budget.max_candidates: must be an integer; got "
                          f"{type(self.max_candidates).__name__}")
        elif self.max_candidates < 1:
            errors.append("budget.max_candidates: must be >= 1; got "
                          f"{self.max_candidates!r}")
        return errors

    def violations(self, *, estimated_seconds: float | None = None,
                   required_vram_gb: float | None = None,
                   candidates: int | None = None) -> list[str]:
        """Every way the given demand exceeds this budget, in one pass.

        An unknown demand (``None``) is NOT a violation and is NOT
        evidence of fitting — it is simply not checked. The caller that
        cannot measure VRAM must say so elsewhere; it must not pass 0.
        """
        out: list[str] = []
        if estimated_seconds is not None and estimated_seconds > self.max_seconds:
            out.append(
                f"budget.max_seconds={self.max_seconds}s cannot be honoured: "
                f"the run needs {estimated_seconds}s")
        if required_vram_gb is not None and required_vram_gb > self.max_vram_gb:
            out.append(
                f"budget.max_vram_gb={self.max_vram_gb} cannot be honoured: "
                f"the run needs {required_vram_gb} GB")
        if candidates is not None and candidates > self.max_candidates:
            out.append(
                f"budget.max_candidates={self.max_candidates} cannot be "
                f"honoured: {candidates} candidates were requested")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_seconds": float(self.max_seconds),
            "max_vram_gb": float(self.max_vram_gb),
            "max_candidates": int(self.max_candidates),
        }

    @classmethod
    def from_mapping(cls, payload: Any, *, path: str = "budget",
                     errors: list[str] | None = None) -> "Budget | None":
        collected: list[str] = [] if errors is None else errors
        if not isinstance(payload, Mapping):
            collected.append(f"{path}: must be an object; got "
                             f"{type(payload).__name__}")
            if errors is None:
                raise GenerationRefusal(collected, RefusalCode.INVALID_REQUEST)
            return None
        unknown = sorted(set(payload) - {"max_seconds", "max_vram_gb",
                                         "max_candidates"})
        for key in unknown:
            collected.append(f"{path}.{key}: unknown field")
        missing = [k for k in ("max_seconds", "max_vram_gb", "max_candidates")
                   if k not in payload]
        for key in missing:
            collected.append(f"{path}.{key}: required field is missing")
        if missing or unknown:
            if errors is None:
                raise GenerationRefusal(collected, RefusalCode.INVALID_REQUEST)
            return None
        candidate = object.__new__(cls)
        object.__setattr__(candidate, "max_seconds", payload["max_seconds"])
        object.__setattr__(candidate, "max_vram_gb", payload["max_vram_gb"])
        object.__setattr__(candidate, "max_candidates",
                           payload["max_candidates"])
        field_errors = candidate.check()
        collected.extend(field_errors)
        if field_errors:
            if errors is None:
                raise GenerationRefusal(collected, RefusalCode.INVALID_REQUEST)
            return None
        return candidate


# ---------------------------------------------------------------------
# The reference seam
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class ReferencePackRef:
    """A hash-bound handle on a normalized reference package.

    This is deliberately a *handle*, not the package itself. The
    package is built elsewhere (``factory.generation.reference``, which
    this module must never import — importing a sibling's file at
    module scope turns independent lanes into a chain). Anything that
    generates from references needs exactly these facts, and a
    reference builder can satisfy them with :meth:`from_mapping`.

    ``excluded_view_digests`` is the *proof-by-hash* obligation: images
    that a rights decision put out of scope are listed by digest, and
    construction refuses if any of them is also an input view. An empty
    tuple therefore means NO exclusion was proven — it is UNKNOWN, not
    a clean bill of health.
    """

    pack_id: str
    pack_digest: str
    view_ids: tuple[str, ...]
    view_digests: Mapping[str, str]
    excluded_view_digests: tuple[str, ...] = ()
    rights_mode: str = "UNKNOWN"
    exact_reproduction: bool = False
    reconstruction_authorized: bool = False

    def __post_init__(self) -> None:
        errors = self.check()
        if errors:
            raise GenerationRefusal(errors, RefusalCode.INVALID_REQUEST)
        object.__setattr__(self, "view_ids", tuple(self.view_ids))
        object.__setattr__(self, "excluded_view_digests",
                           tuple(self.excluded_view_digests))
        object.__setattr__(self, "view_digests",
                           dict(sorted(self.view_digests.items())))

    def check(self) -> list[str]:
        errors: list[str] = []
        if not isinstance(self.pack_id, str) or not self.pack_id:
            errors.append("reference_pack.pack_id: required non-empty string")
        if not is_sha256(self.pack_digest):
            errors.append("reference_pack.pack_digest: must be a 64-char "
                          f"lowercase sha256; got {self.pack_digest!r}")
        views = _str_tuple(self.view_ids, "reference_pack.view_ids", errors)
        if not views:
            errors.append("reference_pack.view_ids: at least one view is "
                          "required; a generation with no reference is not a "
                          "reference-conditioned generation")
        if len(set(views)) != len(views):
            errors.append("reference_pack.view_ids: view ids must be unique")
        if not isinstance(self.view_digests, Mapping):
            errors.append("reference_pack.view_digests: must be an object "
                          f"of view_id -> sha256; got "
                          f"{type(self.view_digests).__name__}")
            return errors
        for view_id in views:
            if view_id not in self.view_digests:
                errors.append(f"reference_pack.view_digests[{view_id!r}]: "
                              "every declared view must be hash-bound")
        for key, value in sorted(self.view_digests.items()):
            if not is_sha256(value):
                errors.append(f"reference_pack.view_digests[{key!r}]: must be "
                              f"a 64-char lowercase sha256; got {value!r}")
        excluded = _str_tuple(self.excluded_view_digests,
                              "reference_pack.excluded_view_digests", errors)
        for index, value in enumerate(excluded):
            if not is_sha256(value):
                errors.append(
                    f"reference_pack.excluded_view_digests[{index}]: must be "
                    f"a 64-char lowercase sha256; got {value!r}")
        leaked = sorted(set(excluded) & set(self.view_digests.values()))
        for value in leaked:
            errors.append(
                f"reference_pack: excluded image {short(value)} is present as "
                "an input view; an excluded reference may not reach a "
                "generator on any code path")
        if not isinstance(self.exact_reproduction, bool):
            errors.append("reference_pack.exact_reproduction: must be a bool")
        elif self.exact_reproduction:
            errors.append("reference_pack.exact_reproduction: exact "
                          "reproduction is not authorised for this stage")
        if not isinstance(self.reconstruction_authorized, bool):
            errors.append("reference_pack.reconstruction_authorized: must be "
                          "a bool")
        if not isinstance(self.rights_mode, str) or not self.rights_mode:
            errors.append("reference_pack.rights_mode: required non-empty "
                          "string; use 'UNKNOWN' rather than omitting it")
        return errors

    @property
    def exclusion_proven(self) -> bool:
        """True only when at least one exclusion was checked by hash."""
        return bool(self.excluded_view_digests)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pack_id": self.pack_id,
            "pack_digest": self.pack_digest,
            "view_ids": list(self.view_ids),
            "view_digests": dict(sorted(self.view_digests.items())),
            "excluded_view_digests": list(self.excluded_view_digests),
            "rights_mode": self.rights_mode,
            "exact_reproduction": bool(self.exact_reproduction),
            "reconstruction_authorized": bool(self.reconstruction_authorized),
        }

    @classmethod
    def from_mapping(cls, payload: Any, *, path: str = "reference_pack",
                     errors: list[str] | None = None
                     ) -> "ReferencePackRef | None":
        """Adapt any reference builder's output to this handle.

        Accepts a mapping or any object exposing the same attribute
        names, so the reference lane can hand over its own richer type
        without either module importing the other.
        """
        collected: list[str] = [] if errors is None else errors
        if isinstance(payload, cls):
            return payload
        if isinstance(payload, Mapping):
            source: Mapping[str, Any] = payload
        else:
            names = [f.name for f in fields(cls)]
            if not any(hasattr(payload, n) for n in names):
                collected.append(f"{path}: must be an object with "
                                 f"{', '.join(names)}; got "
                                 f"{type(payload).__name__}")
                if errors is None:
                    raise GenerationRefusal(collected,
                                            RefusalCode.INVALID_REQUEST)
                return None
            source = {n: getattr(payload, n) for n in names
                      if hasattr(payload, n)}
        required = ("pack_id", "pack_digest", "view_ids", "view_digests")
        missing = [k for k in required if k not in source]
        for key in missing:
            collected.append(f"{path}.{key}: required field is missing")
        if missing:
            if errors is None:
                raise GenerationRefusal(collected, RefusalCode.INVALID_REQUEST)
            return None
        candidate = object.__new__(cls)
        defaults = {
            "excluded_view_digests": (),
            "rights_mode": "UNKNOWN",
            "exact_reproduction": False,
            "reconstruction_authorized": False,
        }
        for f in fields(cls):
            object.__setattr__(candidate, f.name,
                               source.get(f.name, defaults.get(f.name)))
        field_errors = candidate.check()
        collected.extend(field_errors)
        if field_errors:
            if errors is None:
                raise GenerationRefusal(collected, RefusalCode.INVALID_REQUEST)
            return None
        object.__setattr__(candidate, "view_ids", tuple(candidate.view_ids))
        object.__setattr__(candidate, "excluded_view_digests",
                           tuple(candidate.excluded_view_digests))
        object.__setattr__(candidate, "view_digests",
                           dict(sorted(candidate.view_digests.items())))
        return candidate


# ---------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationRequest:
    """One generation ask. Immutable once built, and hash-bound.

    ``params`` is generator-namespaced: ``{"<provider-name>": {...}}``.
    Nothing outside a provider package ever reads inside a namespace;
    the rest of the factory sees only :meth:`params_digest`. A
    top-level scalar in ``params`` is a leak and is refused.
    """

    request_id: str
    reference_pack: ReferencePackRef
    mode: GenerationMode
    subject: Subject
    seed: int
    params: Mapping[str, Mapping[str, Any]]
    budget: Budget

    REQUIRED_FIELDS = ("request_id", "reference_pack", "mode", "subject",
                       "seed", "params", "budget")

    def __post_init__(self) -> None:
        errors = self.check()
        if errors:
            raise GenerationRefusal(errors, RefusalCode.INVALID_REQUEST)
        object.__setattr__(self, "params",
                           {str(k): dict(v) for k, v in
                            sorted(self.params.items())})

    def check(self) -> list[str]:
        errors: list[str] = []
        if not isinstance(self.request_id, str) or \
                not _ID_RE.match(self.request_id or ""):
            errors.append(f"request_id: must match {_ID_RE.pattern}; got "
                          f"{self.request_id!r}")
        if not isinstance(self.reference_pack, ReferencePackRef):
            errors.append("reference_pack: must be a ReferencePackRef; got "
                          f"{type(self.reference_pack).__name__}")
        if not isinstance(self.mode, GenerationMode):
            errors.append("mode: must be a GenerationMode; got "
                          f"{self.mode!r}")
        if not isinstance(self.subject, Subject):
            errors.append(f"subject: must be a Subject; got {self.subject!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            errors.append(f"seed: must be an integer; got "
                          f"{type(self.seed).__name__}")
        elif not 0 <= self.seed < 2 ** 32:
            errors.append(f"seed: must be in [0, 2**32); got {self.seed!r}")
        if not isinstance(self.budget, Budget):
            errors.append("budget: must be a Budget; got "
                          f"{type(self.budget).__name__}")
        if not isinstance(self.params, Mapping):
            errors.append(f"params: must be an object of "
                          f"<provider-name> -> settings; got "
                          f"{type(self.params).__name__}")
        else:
            for key, value in sorted(self.params.items(),
                                     key=lambda kv: str(kv[0])):
                if not isinstance(key, str) or not _ID_RE.match(key):
                    errors.append(f"params[{key!r}]: a params key must be a "
                                  f"provider name matching {_ID_RE.pattern}")
                    continue
                if not isinstance(value, Mapping):
                    errors.append(
                        f"params[{key!r}]: generator settings must be nested "
                        f"inside their provider's namespace, not a top-level "
                        f"{type(value).__name__}")
        if isinstance(self.mode, GenerationMode) and \
                isinstance(self.reference_pack, ReferencePackRef):
            if self.mode is GenerationMode.SINGLE_IMAGE and \
                    len(self.reference_pack.view_ids) != 1:
                errors.append(
                    f"mode=single_image needs exactly one reference view; the "
                    f"pack declares {len(self.reference_pack.view_ids)}")
            if self.mode is GenerationMode.MULTI_VIEW and \
                    len(self.reference_pack.view_ids) < 2:
                errors.append(
                    f"mode=multi_view needs at least two reference views; the "
                    f"pack declares {len(self.reference_pack.view_ids)}")
        return errors

    def params_for(self, provider_name: str) -> Mapping[str, Any]:
        """The settings namespaced to one provider. Empty when absent."""
        return dict(self.params.get(provider_name, {}))

    def params_digest(self) -> str:
        """The ONLY way generator settings reach the rest of the factory."""
        return digest(self.params)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "reference_pack": self.reference_pack.to_dict(),
            "mode": _enum_value(self.mode),
            "subject": _enum_value(self.subject),
            "seed": int(self.seed),
            "params_digest": self.params_digest(),
            "budget": self.budget.to_dict(),
        }

    def digest(self) -> str:
        return digest(self.to_dict())

    @classmethod
    def check_mapping(cls, payload: Any) -> list[str]:
        """Every violation in one pass; never raises for bad input."""
        errors: list[str] = []
        if not isinstance(payload, Mapping):
            return [f"$: request must be an object; got "
                    f"{type(payload).__name__}"]
        known = set(cls.REQUIRED_FIELDS)
        for key in sorted(set(payload) - known):
            errors.append(f"{key}: unknown field")
        missing = [k for k in cls.REQUIRED_FIELDS if k not in payload]
        for key in missing:
            errors.append(f"{key}: required field is missing")
        pack = None
        if "reference_pack" in payload:
            pack = ReferencePackRef.from_mapping(payload["reference_pack"],
                                                 errors=errors)
        budget = None
        if "budget" in payload:
            budget = Budget.from_mapping(payload["budget"], errors=errors)
        mode = (_coerce_enum(payload["mode"], GenerationMode, "mode", errors)
                if "mode" in payload else None)
        subject = (_coerce_enum(payload["subject"], Subject, "subject", errors)
                   if "subject" in payload else None)
        if (missing or pack is None or budget is None or mode is None
                or subject is None):
            # Something the whole-request cross-checks need is absent or
            # unbuildable, so those checks cannot run. Still report every
            # scalar-field violation that CAN be judged, so the caller
            # fixes all of them in one edit rather than one per run.
            errors.extend(e for e in _partial_request_errors(payload)
                          if e not in errors)
            return errors
        candidate = object.__new__(cls)
        object.__setattr__(candidate, "request_id", payload["request_id"])
        object.__setattr__(candidate, "reference_pack", pack)
        object.__setattr__(candidate, "mode", mode)
        object.__setattr__(candidate, "subject", subject)
        object.__setattr__(candidate, "seed", payload["seed"])
        object.__setattr__(candidate, "params", payload["params"])
        object.__setattr__(candidate, "budget", budget)
        errors.extend(e for e in candidate.check() if e not in errors)
        return errors

    @classmethod
    def from_mapping(cls, payload: Any) -> "GenerationRequest":
        """Build a request, refusing with EVERY violation at once."""
        errors = cls.check_mapping(payload)
        if errors:
            raise GenerationRefusal(errors, RefusalCode.INVALID_REQUEST)
        pack = ReferencePackRef.from_mapping(payload["reference_pack"])
        budget = Budget.from_mapping(payload["budget"])
        return cls(
            request_id=payload["request_id"],
            reference_pack=pack,
            mode=GenerationMode(_enum_value(payload["mode"])),
            subject=Subject(_enum_value(payload["subject"])),
            seed=payload["seed"],
            params=payload["params"],
            budget=budget,
        )


def _partial_request_errors(payload: Mapping[str, Any]) -> list[str]:
    """Field checks that do not need the composite objects to exist."""
    errors: list[str] = []
    request_id = payload.get("request_id")
    if "request_id" in payload and (
            not isinstance(request_id, str) or
            not _ID_RE.match(request_id or "")):
        errors.append(f"request_id: must match {_ID_RE.pattern}; got "
                      f"{request_id!r}")
    seed = payload.get("seed")
    if "seed" in payload:
        if isinstance(seed, bool) or not isinstance(seed, int):
            errors.append(f"seed: must be an integer; got "
                          f"{type(seed).__name__}")
        elif not 0 <= seed < 2 ** 32:
            errors.append(f"seed: must be in [0, 2**32); got {seed!r}")
    params = payload.get("params")
    if "params" in payload:
        if not isinstance(params, Mapping):
            errors.append(f"params: must be an object of <provider-name> -> "
                          f"settings; got {type(params).__name__}")
        else:
            for key, value in sorted(params.items(), key=lambda kv: str(kv[0])):
                if not isinstance(key, str) or not _ID_RE.match(key):
                    errors.append(f"params[{key!r}]: a params key must be a "
                                  f"provider name matching {_ID_RE.pattern}")
                elif not isinstance(value, Mapping):
                    errors.append(
                        f"params[{key!r}]: generator settings must be nested "
                        f"inside their provider's namespace, not a top-level "
                        f"{type(value).__name__}")
    return errors


# ---------------------------------------------------------------------
# The candidate
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateArtifact:
    """One produced mesh plus everything that cannot be backfilled.

    The fields that are easy to omit and impossible to reconstruct
    afterwards are ``weights_digests``, ``seed``,
    ``generator_params_digest``, ``reference_pack_digest``,
    ``excluded_views_proven_absent``, ``licence_key``,
    ``commercial_use_cleared`` and ``usable_as_training_data``. None of
    them has a default; a provider that forgets one does not construct.

    ``deterministic`` defaults to ``False`` and cannot be set True
    without ``determinism_evidence`` — neural output is not
    reproducible, and describing it as such would be a lie that a
    downstream comparison would then trust.

    UNKNOWN is spelled ``None``: ``bbox_m`` before normalization,
    ``peak_vram_gb`` when nothing measured it, ``is_watertight`` and
    ``component_count`` when no mesh analyser ran.
    """

    candidate_id: str
    mesh_path: Path
    mesh_sha256: str
    vert_count: int
    face_count: int
    provider: str
    provider_version: str
    model_ids: tuple[str, ...]
    weights_digests: Mapping[str, str]
    seed: int
    generator_params_digest: str
    reference_pack_digest: str
    reference_views_used: tuple[str, ...]
    excluded_views_proven_absent: tuple[str, ...]
    licence_key: str
    commercial_use_cleared: bool
    usable_as_training_data: bool
    generated_utc: str
    wall_seconds: float
    is_watertight: bool | None = None
    component_count: int | None = None
    has_uv: bool | None = None
    has_pbr: bool | None = None
    bbox_m: tuple[tuple[float, float, float],
                  tuple[float, float, float]] | None = None
    peak_vram_gb: float | None = None
    unusable_reasons: tuple[str, ...] = ()
    deterministic: bool = False
    determinism_evidence: str | None = None

    def __post_init__(self) -> None:
        errors = self.check()
        if errors:
            raise GenerationError("; ".join(errors))
        object.__setattr__(self, "model_ids", tuple(self.model_ids))
        object.__setattr__(self, "reference_views_used",
                           tuple(self.reference_views_used))
        object.__setattr__(self, "excluded_views_proven_absent",
                           tuple(self.excluded_views_proven_absent))
        object.__setattr__(self, "unusable_reasons",
                           tuple(self.unusable_reasons))
        object.__setattr__(self, "weights_digests",
                           dict(sorted(self.weights_digests.items())))
        object.__setattr__(self, "mesh_path", Path(self.mesh_path))

    def check(self) -> list[str]:
        errors: list[str] = []
        if not isinstance(self.candidate_id, str) or \
                not _ID_RE.match(self.candidate_id or ""):
            errors.append(f"candidate_id: must match {_ID_RE.pattern}; got "
                          f"{self.candidate_id!r}")
        if not isinstance(self.mesh_path, (str, Path)):
            errors.append("mesh_path: required path")
        if not is_sha256(self.mesh_sha256):
            errors.append("mesh_sha256: must be a 64-char lowercase sha256; "
                          f"got {self.mesh_sha256!r}")
        for name in ("vert_count", "face_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                errors.append(f"{name}: must be an integer; got "
                              f"{type(value).__name__}")
            elif value < 0:
                errors.append(f"{name}: must be >= 0; got {value!r}")
        if isinstance(self.component_count, bool) or \
                not isinstance(self.component_count, (int, type(None))):
            errors.append("component_count: must be an integer or None "
                          "(UNKNOWN)")
        for name in ("is_watertight", "has_uv", "has_pbr"):
            value = getattr(self, name)
            if not isinstance(value, (bool, type(None))):
                errors.append(f"{name}: must be a bool or None (UNKNOWN)")
        for name in ("provider", "provider_version", "licence_key"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                errors.append(f"{name}: required non-empty string")
        if not isinstance(self.model_ids, Sequence) or \
                isinstance(self.model_ids, str) or not self.model_ids:
            errors.append("model_ids: at least one model id is required")
        if not isinstance(self.weights_digests, Mapping):
            errors.append("weights_digests: must be an object of "
                          "file -> sha256")
        else:
            for key, value in sorted(self.weights_digests.items()):
                if not is_sha256(value):
                    errors.append(f"weights_digests[{key!r}]: must be a "
                                  f"64-char lowercase sha256; got {value!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            errors.append("seed: must be an integer")
        for name in ("generator_params_digest", "reference_pack_digest"):
            if not is_sha256(getattr(self, name)):
                errors.append(f"{name}: must be a 64-char lowercase sha256; "
                              f"got {getattr(self, name)!r}")
        _str_tuple(self.reference_views_used, "reference_views_used", errors)
        excluded = _str_tuple(self.excluded_views_proven_absent,
                              "excluded_views_proven_absent", errors)
        for index, value in enumerate(excluded):
            if not is_sha256(value):
                errors.append(f"excluded_views_proven_absent[{index}]: must "
                              f"be a 64-char lowercase sha256; got {value!r}")
        for name in ("commercial_use_cleared", "usable_as_training_data",
                     "deterministic"):
            if not isinstance(getattr(self, name), bool):
                errors.append(f"{name}: must be a bool, recorded at "
                              f"generation time; it cannot be reconstructed "
                              f"later")
        if not isinstance(self.generated_utc, str) or not self.generated_utc:
            errors.append("generated_utc: required timestamp")
        if isinstance(self.wall_seconds, bool) or \
                not isinstance(self.wall_seconds, (int, float)):
            errors.append("wall_seconds: must be a number")
        elif self.wall_seconds < 0:
            errors.append("wall_seconds: must be >= 0")
        if self.peak_vram_gb is not None:
            if isinstance(self.peak_vram_gb, bool) or \
                    not isinstance(self.peak_vram_gb, (int, float)):
                errors.append("peak_vram_gb: must be a number or None "
                              "(UNKNOWN); never a placeholder 0")
        if self.bbox_m is not None:
            ok = (isinstance(self.bbox_m, Sequence) and len(self.bbox_m) == 2
                  and all(isinstance(c, Sequence) and len(c) == 3
                          for c in self.bbox_m))
            if not ok:
                errors.append("bbox_m: must be ((minx,miny,minz),"
                              "(maxx,maxy,maxz)) AFTER normalization, or None")
        if self.deterministic is True and not self.determinism_evidence:
            errors.append(
                "deterministic: may only be True with recorded "
                "determinism_evidence. Neural output is not deterministic; a "
                "candidate is pinned by artifact hash + seed + weight "
                "digests, not by a claim of reproducibility")
        return errors

    @property
    def exclusion_proven(self) -> bool:
        """True only when an exclusion was actually checked by hash.

        An empty tuple is UNKNOWN — no image was proven absent — and is
        never evidence that nothing was excluded.
        """
        return bool(self.excluded_views_proven_absent)

    @property
    def unusable(self) -> bool:
        return bool(self.unusable_reasons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "mesh_path": self.mesh_path.as_posix(),
            "mesh_sha256": self.mesh_sha256,
            "vert_count": int(self.vert_count),
            "face_count": int(self.face_count),
            "is_watertight": self.is_watertight,
            "component_count": self.component_count,
            "has_uv": self.has_uv,
            "has_pbr": self.has_pbr,
            "bbox_m": ([list(self.bbox_m[0]), list(self.bbox_m[1])]
                       if self.bbox_m is not None else None),
            "provider": self.provider,
            "provider_version": self.provider_version,
            "model_ids": list(self.model_ids),
            "weights_digests": dict(sorted(self.weights_digests.items())),
            "seed": int(self.seed),
            "generator_params_digest": self.generator_params_digest,
            "reference_pack_digest": self.reference_pack_digest,
            "reference_views_used": list(self.reference_views_used),
            "excluded_views_proven_absent":
                list(self.excluded_views_proven_absent),
            "exclusion_proven": self.exclusion_proven,
            "licence_key": self.licence_key,
            "commercial_use_cleared": bool(self.commercial_use_cleared),
            "usable_as_training_data": bool(self.usable_as_training_data),
            "generated_utc": self.generated_utc,
            "wall_seconds": float(self.wall_seconds),
            "peak_vram_gb": (None if self.peak_vram_gb is None
                             else float(self.peak_vram_gb)),
            "unusable": self.unusable,
            "unusable_reasons": list(self.unusable_reasons),
            "deterministic": bool(self.deterministic),
            "determinism_evidence": self.determinism_evidence,
        }

    def digest(self) -> str:
        return digest(self.to_dict())

    def with_reasons(self, *reasons: str) -> "CandidateArtifact":
        """Record why a candidate is unusable WITHOUT deleting it.

        Bad output is evidence. It is kept and marked, never discarded.
        """
        return replace(self,
                       unusable_reasons=self.unusable_reasons + tuple(reasons))


# ---------------------------------------------------------------------
# Results and manifests
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class RefusalRecord:
    """A refusal, as evidence rather than as an exception."""

    code: str
    reasons: tuple[str, ...]
    stage: str = "unknown"
    at_utc: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if not self.reasons:
            raise GenerationError("a refusal record must carry reasons")
        object.__setattr__(self, "reasons", tuple(self.reasons))

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "reasons": list(self.reasons),
                "stage": self.stage, "at_utc": self.at_utc}


@dataclass(frozen=True)
class GenerationResult:
    """What one generation produced: candidates, refusals and timings.

    There is NO aggregate score here and there is no PASS. Ranking is
    the caller's job, through a weighting the caller names and owns.
    """

    request_id: str
    provider: str
    candidates: tuple[CandidateArtifact, ...] = ()
    refusals: tuple[RefusalRecord, ...] = ()
    timings: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(self, "refusals", tuple(self.refusals))
        object.__setattr__(self, "timings",
                           {str(k): float(v)
                            for k, v in sorted(self.timings.items())})
        ids = [c.candidate_id for c in self.candidates]
        if len(set(ids)) != len(ids):
            raise GenerationError(f"duplicate candidate_id in result: {ids}")

    @property
    def refused(self) -> bool:
        return not self.candidates and bool(self.refusals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "provider": self.provider,
            "candidates": [c.to_dict() for c in self.candidates],
            "refusals": [r.to_dict() for r in self.refusals],
            "timings": dict(sorted(self.timings.items())),
        }

    def digest(self) -> str:
        return digest(self.to_dict())


@dataclass(frozen=True)
class RunEnvironment:
    """The machine that produced a candidate. Unknown fields stay None.

    Field names are generic on purpose — a future accelerator stack
    fills the same slots without a schema change, and no vendor name
    appears here.
    """

    python_version: str
    platform: str
    tensor_runtime: str | None = None
    tensor_runtime_version: str | None = None
    accelerator_api_version: str | None = None
    driver_version: str | None = None
    device_name: str | None = None
    device_memory_gb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "python_version": self.python_version,
            "platform": self.platform,
            "tensor_runtime": self.tensor_runtime,
            "tensor_runtime_version": self.tensor_runtime_version,
            "accelerator_api_version": self.accelerator_api_version,
            "driver_version": self.driver_version,
            "device_name": self.device_name,
            "device_memory_gb": (None if self.device_memory_gb is None
                                 else float(self.device_memory_gb)),
        }


@dataclass(frozen=True)
class GenerationManifest:
    """The request + every candidate + the run environment + refusals.

    Written next to the candidates, digested, and consumed by the
    broker's ``required_outputs`` check exactly like ``result.json``.
    """

    request: GenerationRequest
    result: GenerationResult
    run_environment: RunEnvironment
    generated_utc: str = field(default_factory=utc_now)
    manifest_version: str = MANIFEST_VERSION
    contract_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        body = {
            "manifest_version": self.manifest_version,
            "contract_version": self.contract_version,
            "generated_utc": self.generated_utc,
            "request": self.request.to_dict(),
            "request_digest": self.request.digest(),
            "result": self.result.to_dict(),
            "run_environment": self.run_environment.to_dict(),
            "approves": "NOTHING. A candidate is a candidate; Gary is the "
                        "visual gate.",
        }
        body["manifest_digest"] = digest(body)
        return body

    def digest(self) -> str:
        body = dict(self.to_dict())
        body.pop("manifest_digest", None)
        return digest(body)

    def write(self, path: Path) -> str:
        """Write the manifest and return its digest."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        path.write_text(canonical_json(payload) + "\n", encoding="utf-8")
        return payload["manifest_digest"]
