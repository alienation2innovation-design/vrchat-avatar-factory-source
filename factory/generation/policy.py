"""AF-C1 — named, versioned, digested generation policies.

A policy is *what we asked the generator to do*, held as one immutable,
digestible object so that a candidate on disk can be traced back to the
exact request that produced it.

This module is **provider-neutral in the strong sense**: it authors no
policy's values, knows no vendor's field names, and reads no key inside
:attr:`GenerationPolicy.parameters`. That is not squeamishness — it is
the property that makes the digest trustworthy:

    **You must be able to digest a policy you cannot interpret.**

A module that understood the parameters would be tempted to normalise
them, and a normaliser is a place where two different requests can
quietly acquire the same digest. So the parameters are carried through
verbatim (deep-frozen, JSON-native, nothing else) and hashed with the
one canonical serialiser the rest of the factory already uses.

WHY OVERRIDES ARE PART OF THE DIGEST
------------------------------------
An overridden run must never be mistakable for a stock one. The obvious
implementation — digest only the effective parameters — fails that in
two ways worth spelling out, because both are silent:

  1. A stock policy whose parameters happen to equal an overridden
     policy's effective parameters would share its digest, and the
     provenance record would then claim a stock run where an operator
     had in fact intervened.
  2. A *no-op* override — the operator explicitly set a field to the
     value it already had — would leave no trace at all, and "we never
     touched it" and "we checked and pinned it" are different sentences
     about how a candidate came to exist.

So :meth:`GenerationPolicy.digest` covers the effective parameters
**and** the ordered record of every override applied, including the
ones that changed nothing. The consequence is deliberate: applying any
override always moves the digest.

WHAT MAY NOT ENTER A POLICY
---------------------------
Policies are recorded in provenance and in the ledger, so a policy is a
file that outlives the run. ``Secret`` and ``RedactedUrl`` values are
refused by construction rather than redacted at write time — redaction
is a step somebody eventually forgets, and a refusal is not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from factory.generation.remote_contract import RedactedUrl, Secret
from factory.rc1.contracts import canonical_json, digest

#: Bump when the digest body below changes shape. A policy digest is
#: meaningless without knowing which recipe produced it.
POLICY_SCHEMA_VERSION = "afgen-generation-policy-0.1.0"

#: Matches ``CandidateSlot``'s rule for ``policy_id``, so a policy that
#: digests here can always be named in a slot.
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,62}$")

__all__ = [
    "POLICY_SCHEMA_VERSION",
    "PolicyError",
    "UnknownPolicy",
    "PolicyOverride",
    "GenerationPolicy",
    "PolicyRegistry",
    "REGISTRY",
    "resolve",
    "digest_of",
    "override_summary",
    "unknown_policies",
    "freeze",
    "plain",
]


class PolicyError(ValueError):
    """A policy could not be built, merged or digested as asked."""


class UnknownPolicy(PolicyError):
    """No policy is registered under that id (and version)."""


# ---------------------------------------------------------------------
# JSON-native, deep-frozen parameter trees
# ---------------------------------------------------------------------


def freeze(value: Any, *, _path: tuple[str, ...] = ()) -> Any:
    """Deep-freeze *value* into an immutable JSON-native structure.

    Mappings become :class:`~types.MappingProxyType`, sequences become
    tuples, and anything that is not JSON-native is refused with the
    path that reached it. A frozen tree is what makes a policy's digest
    a property of the policy rather than of whoever still holds a
    reference to the dict it was built from.
    """
    where = ".".join(_path) or "<root>"
    if isinstance(value, (Secret, RedactedUrl)):
        raise PolicyError(
            f"policy parameter {where}: a {type(value).__name__} may never "
            f"enter a policy. Policies are written to the ledger and to "
            f"provenance, which outlive the credential")
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        frozen = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise PolicyError(
                    f"policy parameter {where}: keys must be strings; got "
                    f"{type(key).__name__}")
            frozen[key] = freeze(item, _path=_path + (key,))
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item, _path=_path + (f"[{i}]",))
                     for i, item in enumerate(value))
    raise PolicyError(
        f"policy parameter {where}: {type(value).__name__} is not "
        f"JSON-native; a policy must survive a round trip through a file")


def plain(value: Any) -> Any:
    """The inverse of :func:`freeze`: plain ``dict``/``list`` again.

    Used wherever a policy has to become JSON on disk — a
    ``MappingProxyType`` digests fine but does not serialise.
    """
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


# ---------------------------------------------------------------------
# One recorded intervention
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyOverride:
    """One operator intervention, recorded whether or not it changed
    anything.

    ``kind`` distinguishes the three cases an audit actually asks
    about: a field that did not exist before (``added``), one that held
    a different value (``changed``), and one that already held exactly
    this value (``unchanged``). The third is recorded rather than
    dropped because an operator who pinned a field deliberately has
    done something a later reader needs to see.
    """

    path: tuple[str, ...]
    kind: str                      # added | changed | unchanged
    from_value: Any = None
    to_value: Any = None
    source: str = "unspecified"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": list(self.path),
            "kind": self.kind,
            "from_value": plain(self.from_value),
            "to_value": plain(self.to_value),
            "source": self.source,
        }


def _merge(base: Mapping[str, Any], override: Mapping[str, Any],
           *, source: str, prefix: tuple[str, ...] = ()
           ) -> tuple[dict[str, Any], list[PolicyOverride]]:
    """Recursive merge, recording every leaf the override touched.

    Mappings merge key by key. Everything else — including lists —
    REPLACES wholesale, because a list in a generation payload is
    almost always ordered and positional (a view order, a size triple),
    and element-wise merging one would silently invent a request nobody
    wrote.
    """
    merged: dict[str, Any] = dict(base)
    records: list[PolicyOverride] = []
    for key, new in override.items():
        if not isinstance(key, str):
            raise PolicyError(
                f"policy override keys must be strings; got "
                f"{type(key).__name__}")
        path = prefix + (key,)
        old = base.get(key, _MISSING)
        if isinstance(new, Mapping) and isinstance(old, Mapping):
            sub, sub_records = _merge(old, new, source=source, prefix=path)
            merged[key] = MappingProxyType(sub)
            records.extend(sub_records)
            continue
        frozen_new = freeze(new, _path=path)
        if old is _MISSING:
            kind, from_value = "added", None
        elif plain(old) == plain(frozen_new):
            kind, from_value = "unchanged", old
        else:
            kind, from_value = "changed", old
        merged[key] = frozen_new
        records.append(PolicyOverride(path=path, kind=kind,
                                      from_value=from_value,
                                      to_value=frozen_new, source=source))
    return merged, records


class _Missing:
    def __repr__(self) -> str:          # pragma: no cover - debug only
        return "<missing>"


_MISSING = _Missing()


# ---------------------------------------------------------------------
# The policy
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationPolicy:
    """A named, versioned, digestible generation request template.

    ``parameters`` is opaque and provider-namespaced. Nothing in this
    module reads a key inside it, and nothing may start to.
    """

    policy_id: str
    version: str
    provider: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""
    #: Ordered, oldest first. Empty means this policy is stock.
    overrides: tuple[PolicyOverride, ...] = ()
    #: The digest of the stock policy this one descends from, preserved
    #: across chained overrides so provenance can always name the
    #: original.
    base_policy_digest: str | None = None

    def __post_init__(self) -> None:
        errors: list[str] = []
        if not isinstance(self.policy_id, str) or \
                not _ID_RE.match(self.policy_id or ""):
            errors.append(f"policy.policy_id: must match {_ID_RE.pattern}; "
                          f"got {self.policy_id!r}")
        if not isinstance(self.provider, str) or \
                not _ID_RE.match(self.provider or ""):
            errors.append(f"policy.provider: must match {_ID_RE.pattern}; "
                          f"got {self.provider!r}")
        if not isinstance(self.version, str) or not self.version:
            errors.append("policy.version: required non-empty string")
        if not isinstance(self.description, str):
            errors.append("policy.description: must be a string")
        if errors:
            raise PolicyError("; ".join(errors))
        if not isinstance(self.parameters, Mapping):
            raise PolicyError(
                f"policy.parameters: must be a mapping; got "
                f"{type(self.parameters).__name__}")
        object.__setattr__(self, "parameters", freeze(self.parameters))
        object.__setattr__(self, "overrides", tuple(self.overrides))

    # -- identity ------------------------------------------------------

    @property
    def is_stock(self) -> bool:
        """True when no override has ever been applied to this policy."""
        return not self.overrides

    def digest_body(self) -> dict[str, Any]:
        """Exactly what the digest covers, exposed so it can be read.

        A digest whose recipe is private is a digest nobody can check.
        """
        return {
            "policy_schema_version": POLICY_SCHEMA_VERSION,
            "policy_id": self.policy_id,
            "version": self.version,
            "provider": self.provider,
            "parameters": plain(self.parameters),
            "overrides": [o.to_dict() for o in self.overrides],
            "base_policy_digest": self.base_policy_digest,
        }

    def digest(self) -> str:
        """The stable identity of this policy, overrides included.

        Deterministic across processes and interpreters: it is
        ``sha256`` of :func:`factory.rc1.contracts.canonical_json`,
        which sorts keys and fixes float formatting, so nothing about
        dict insertion order or hash randomisation can reach it.
        """
        return digest(self.digest_body())

    def canonical_json(self) -> str:
        """The exact bytes the digest is taken over."""
        return canonical_json(self.digest_body())

    # -- overriding ----------------------------------------------------

    def with_overrides(self, overrides: Mapping[str, Any], *,
                       source: str = "unspecified") -> "GenerationPolicy":
        """A new policy with *overrides* merged in and recorded.

        Never mutates ``self``. The returned policy's digest always
        differs from ``self``'s — see the module docstring for why a
        no-op override still moves it.
        """
        if not isinstance(overrides, Mapping):
            raise PolicyError(
                f"policy overrides must be a mapping; got "
                f"{type(overrides).__name__}")
        if not overrides:
            return self
        if not isinstance(source, str) or not source:
            raise PolicyError(
                "a policy override must name its source; an intervention "
                "nobody signed cannot be audited")
        merged, records = _merge(self.parameters, overrides, source=source)
        base = self.base_policy_digest
        if base is None and self.is_stock:
            base = self.digest()
        return replace(
            self,
            parameters=MappingProxyType(merged),
            overrides=self.overrides + tuple(records),
            base_policy_digest=base,
        )

    # -- recording -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """The recordable projection, digest included."""
        body = self.digest_body()
        body["description"] = self.description
        body["is_stock"] = self.is_stock
        body["policy_digest"] = self.digest()
        return body

    def provenance_policy(self, *, request_fingerprint: str,
                          payload_digest: str, seed: int | None = None,
                          subject: str | None = None,
                          mode: str | None = None) -> dict[str, Any]:
        """The ``policy`` block of a generation-provenance record.

        Shaped for ``schema/generation-provenance-0.1.0``; the caller
        supplies the two digests this module cannot know, because one
        belongs to the slot and one to the provider's payload.
        """
        block: dict[str, Any] = {
            "policy_id": self.policy_id,
            "policy_version": self.version,
            "policy_digest": self.digest(),
            "request_fingerprint": request_fingerprint,
            "payload_digest": payload_digest,
            "parameters": plain(self.parameters),
        }
        if seed is not None:
            block["seed"] = int(seed)
        if subject is not None:
            block["subject"] = subject
        if mode is not None:
            block["mode"] = mode
        return block


# ---------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------


class PolicyRegistry:
    """Where a provider package hangs the policies it authors.

    This module holds no policy values of its own and never will. A
    provider registers what it knows how to send; neutral machinery
    looks a policy up by name and digests it without understanding a
    single field.
    """

    def __init__(self) -> None:
        self._by_key: dict[tuple[str, str], GenerationPolicy] = {}

    def register(self, policy: GenerationPolicy, *,
                 replace_existing: bool = False) -> GenerationPolicy:
        if not isinstance(policy, GenerationPolicy):
            raise PolicyError(
                f"only a GenerationPolicy may be registered; got "
                f"{type(policy).__name__}")
        if not policy.is_stock:
            raise PolicyError(
                f"policy {policy.policy_id!r} carries "
                f"{len(policy.overrides)} override(s); only a stock policy "
                f"may be registered, so that an override is always visible "
                f"as a deviation from something named")
        key = (policy.policy_id, policy.version)
        existing = self._by_key.get(key)
        if existing is not None and not replace_existing:
            if existing.digest() == policy.digest():
                return existing
            raise PolicyError(
                f"policy {policy.policy_id!r} version {policy.version!r} is "
                f"already registered with a different digest "
                f"({existing.digest()[:8]} vs {policy.digest()[:8]}); a "
                f"version that changed its values is a new version")
        self._by_key[key] = policy
        return policy

    def get(self, policy_id: str, version: str | None = None
            ) -> GenerationPolicy:
        """Look one up. Without a version, the only one — never "the
        latest", because picking a version for the caller is how a run
        silently changes what it asked for."""
        matches = [p for (pid, _v), p in sorted(self._by_key.items())
                   if pid == policy_id
                   and (version is None or _v == version)]
        if not matches:
            known = ", ".join(sorted(f"{pid}@{v}"
                                     for pid, v in self._by_key)) or "(none)"
            raise UnknownPolicy(
                f"no policy {policy_id!r}"
                + (f" version {version!r}" if version else "")
                + f" is registered; known: {known}")
        if len(matches) > 1:
            versions = ", ".join(sorted(p.version for p in matches))
            raise UnknownPolicy(
                f"policy {policy_id!r} has several registered versions "
                f"({versions}); name the one you mean rather than letting "
                f"this pick")
        return matches[0]

    def known(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(self._by_key))

    def digests(self) -> dict[str, str]:
        return {f"{pid}@{version}": policy.digest()
                for (pid, version), policy in sorted(self._by_key.items())}


#: The process-wide registry a provider package registers into.
REGISTRY = PolicyRegistry()


def resolve(policy_id: str, version: str | None = None, *,
            overrides: Mapping[str, Any] | None = None,
            source: str = "unspecified",
            registry: PolicyRegistry | None = None) -> GenerationPolicy:
    """Look up a registered policy and apply *overrides* to a copy."""
    policy = (registry or REGISTRY).get(policy_id, version)
    if overrides:
        policy = policy.with_overrides(overrides, source=source)
    return policy


def digest_of(policy: GenerationPolicy | Mapping[str, Any]) -> str:
    """Digest a policy object, or a policy-shaped mapping from a file.

    A mapping is accepted so that a record read back from disk can be
    re-digested without reconstructing the object that wrote it.
    """
    if isinstance(policy, GenerationPolicy):
        return policy.digest()
    if isinstance(policy, Mapping):
        return digest(plain(policy))
    raise PolicyError(f"cannot digest a {type(policy).__name__}")


def override_summary(policy: GenerationPolicy) -> list[str]:
    """Human-readable one-liners, for a report or a refusal message."""
    lines: list[str] = []
    for entry in policy.overrides:
        where = ".".join(entry.path)
        if entry.kind == "added":
            lines.append(f"{where} added = {plain(entry.to_value)!r} "
                         f"[{entry.source}]")
        elif entry.kind == "unchanged":
            lines.append(f"{where} pinned at {plain(entry.to_value)!r} "
                         f"(already its value) [{entry.source}]")
        else:
            lines.append(f"{where} {plain(entry.from_value)!r} -> "
                         f"{plain(entry.to_value)!r} [{entry.source}]")
    return lines


def unknown_policies(ids: Iterable[str],
                     registry: PolicyRegistry | None = None) -> list[str]:
    """Which of *ids* are not registered. Every miss at once."""
    known = {pid for pid, _ in (registry or REGISTRY).known()}
    return [name for name in ids if name not in known]
