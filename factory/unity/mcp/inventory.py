"""Inventory identity: what a negotiated tool list IS, and what it is not.

NOT ONE GLOBAL HASH. Gary's rule, 2026-09-19, after the third pilot
refused because the retained hash came from a different transport: an
inventory is identified by

    exact upstream commit
  + transport
  + enabled tool-group configuration
  + complete negotiated tool names AND normalised input schemas

and a digest over names alone is not an identity. The two facts that
forced this, both read at the pinned commit:

  * `_should_filter_tool_listing()` returns
    `transport == "http" and PluginHub.is_configured()`. In HTTP the
    listing is filtered to DEFAULT_ENABLED_GROUPS = {"core"} and 29
    tools appear; in stdio the filter is NEVER APPLIED and all 47
    registered tools appear -- execute_code among them, from group
    `scripting_ext`. A tool absent from one transport's listing is not
    absent.
  * a tool can keep its name and change its arguments. `read_console`
    admitting `get` and not `clear` is only meaningful if the schema
    that carries `action` is the schema that was reviewed.

WHAT IS NORMALISED AWAY, AND WHY. `description` and `title` are prose:
they carry no reachable behaviour and drift with every docs commit.
Everything structural stays -- type, properties, required, enum,
items, default, additionalProperties, anyOf/oneOf/allOf -- because a
new optional argument is a new reachable behaviour. The normalisation
is deterministic (sorted keys, no whitespace) so the digest is
reproducible from the recorded inventory alone.

HTTP AND STDIO ARE TWO RECORDS. The HTTP evidence from pilot 2 is
preserved as it was captured -- names only, because that client kept
only names -- and is marked so. It is never rewritten to look like
more than it is, and it can never satisfy a stdio operation.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from factory.unity.mcp.policy import PINNED_COMMIT, UnityMcpRefused

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_DIR = REPO_ROOT / "contracts" / "unity"

#: Prose fields dropped before hashing. Structural fields are kept.
PROSE_KEYS = ("description", "title")

TRANSPORTS = ("http", "stdio")


@dataclass(frozen=True)
class InventoryIdentity:
    commit: str
    transport: str
    tool_groups_declared_default: tuple
    listing_filter_applied: bool
    tool_count: int
    digest: str
    digest_covers: str          # "names+schemas" or "names_only"
    source: str


# ------------------------------------------------------ normalisation


def normalize_schema(schema):
    """Structural schema only, deterministically ordered."""
    if isinstance(schema, dict):
        return {key: normalize_schema(value)
                for key, value in sorted(schema.items())
                if key not in PROSE_KEYS}
    if isinstance(schema, list):
        return [normalize_schema(item) for item in schema]
    return schema


def canonical(tools) -> str:
    """The exact bytes the digest covers. Sorted by name; each entry is
    the name and its normalised inputSchema; nothing else."""
    rows = []
    for tool in tools:
        name = tool["name"] if isinstance(tool, dict) else str(tool)
        schema = tool.get("inputSchema") if isinstance(tool, dict) else None
        rows.append([name, normalize_schema(schema or {})])
    rows.sort(key=lambda row: row[0])
    return json.dumps(rows, separators=(",", ":"), sort_keys=True,
                      ensure_ascii=False)


def inventory_digest(tools) -> str:
    return hashlib.sha256(canonical(tools).encode("utf-8")).hexdigest()


def names_only_digest(names) -> str:
    """The pilot-1/2 digest: sorted names, nothing else. Kept so the
    preserved HTTP record can be re-verified against what it claims."""
    return hashlib.sha256(json.dumps(sorted(names), separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


# ------------------------------------------------------- the records


def inventory_path(transport: str) -> Path:
    return CONTRACT_DIR / f"unity-mcp-inventory-{transport}-{PINNED_COMMIT[:8]}.json"


def load_expected(transport: str) -> dict:
    if transport not in TRANSPORTS:
        raise UnityMcpRefused([
            f"transport {transport!r} is not one of {TRANSPORTS}; an unknown "
            f"transport has no inventory identity and refuses"])
    path = inventory_path(transport)
    if not path.is_file():
        raise UnityMcpRefused([
            f"no expected inventory is recorded for transport {transport!r} "
            f"at commit {PINNED_COMMIT[:8]} ({path.name}); an operation on a "
            f"transport with no recorded identity refuses rather than "
            f"negotiating against nothing"])
    document = json.loads(path.read_text(encoding="utf-8"))
    identity = document["identity"]
    if identity["commit"] != PINNED_COMMIT:
        raise UnityMcpRefused([
            f"{path.name} records commit {identity['commit']} and the pin "
            f"is {PINNED_COMMIT}"])
    if identity["transport"] != transport:
        raise UnityMcpRefused([
            f"{path.name} records transport {identity['transport']!r}, "
            f"not {transport!r}; the file and its name disagree"])
    return document


def expected_identity(transport: str) -> InventoryIdentity:
    document = load_expected(transport)
    return InventoryIdentity(**document["identity"])


# ----------------------------------------------------- verification


def verify_negotiated(*, commit: str, transport: str, tools) -> dict:
    """Compare a live tools/list against the recorded identity.

    Every difference is NAMED: added tools, removed tools, and tools
    whose name survived while their schema changed. Any of the three
    refuses. An HTTP record can never satisfy a stdio operation, because
    the transport is part of the identity and is compared first.
    """
    refusals = []
    if commit != PINNED_COMMIT:
        refusals.append(f"the operation names commit {commit}, not the pinned "
                        f"{PINNED_COMMIT}")
    document = load_expected(transport)
    expected = document["identity"]
    if expected["transport"] != transport:
        refusals.append(f"the recorded inventory is for transport "
                        f"{expected['transport']!r} and this operation is "
                        f"{transport!r}; an inventory identity is bound to "
                        f"its transport")

    live = {(t["name"] if isinstance(t, dict) else str(t)):
            normalize_schema((t.get("inputSchema") if isinstance(t, dict)
                              else None) or {}) for t in tools}
    recorded = {t["name"]: normalize_schema(t.get("inputSchema") or {})
                for t in document["tools"]}

    added = sorted(set(live) - set(recorded))
    removed = sorted(set(recorded) - set(live))
    changed = sorted(name for name in set(live) & set(recorded)
                     if live[name] != recorded[name])

    if added:
        refusals.append(f"{len(added)} tool(s) advertised that the recorded "
                        f"{transport} inventory does not carry: {added}")
    if removed:
        refusals.append(f"{len(removed)} recorded tool(s) not advertised: "
                        f"{removed}")
    if changed:
        refusals.append(f"{len(changed)} tool(s) kept their name and changed "
                        f"their input schema: {changed}. A name that survives "
                        f"a schema change is a different tool wearing it")

    live_digest = inventory_digest(tools)
    if live_digest != expected["digest"] and not (added or removed or changed):
        refusals.append(  # pragma: no cover -- would mean the digest lies
            f"digest {live_digest} differs from recorded {expected['digest']} "
            f"with no named difference; the recorded digest is stale")
    if expected.get("digest_covers") == "names_only":
        refusals.append(
            f"the recorded {transport} inventory carries names only; a "
            f"names-only record cannot verify schemas and cannot admit a "
            f"live operation")
    if refusals:
        raise UnityMcpRefused(refusals)

    return {
        "verdict": "INVENTORY_IDENTITY_MATCHES",
        "commit": commit, "transport": transport,
        "tool_count": len(live), "digest": live_digest,
        "digest_covers": "names+schemas",
        "what_this_does_not_say": (
            "that any tool is safe. It says the live listing is the reviewed "
            "listing, byte for byte in what matters. Whether a tool may be "
            "called is the policy's question, and the facade's"),
    }


def record_inventory(*, transport: str, tools, source: str,
                     listing_filter_applied: bool,
                     tool_groups_declared_default=("core",),
                     digest_covers="names+schemas") -> Path:
    """Write the expected inventory for one transport. Mode `x`."""
    rows = sorted(({"name": t["name"],
                    "inputSchema": t.get("inputSchema") or {},
                    "group_note": t.get("group_note")}
                   if isinstance(t, dict) else {"name": str(t)}
                   for t in tools), key=lambda r: r["name"])
    digest = (inventory_digest(rows) if digest_covers == "names+schemas"
              else names_only_digest([r["name"] for r in rows]))
    identity = InventoryIdentity(
        commit=PINNED_COMMIT, transport=transport,
        tool_groups_declared_default=tuple(tool_groups_declared_default),
        listing_filter_applied=bool(listing_filter_applied),
        tool_count=len(rows), digest=digest, digest_covers=digest_covers,
        source=source)
    path = inventory_path(transport)
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        json.dump({"schema": "af-unity-mcp-inventory/1",
                   "identity": identity.__dict__,
                   "normalisation": {
                       "prose_dropped": list(PROSE_KEYS),
                       "structural_kept": "everything else, keys sorted",
                       "canonical_form": "sorted [[name, normalized_schema], ...]"},
                   "tools": rows},
                  handle, indent=1, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    return path
