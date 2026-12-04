"""AF-C1 — the generation provenance record, redacted BY CONSTRUCTION.

One produced candidate, described in the only file that will still be
readable years after the signed URLs expired, the task was deleted from
the vendor's dashboard and the person who ran it forgot which plan they
were on. It is written **once**, at ``VAULTED``, beside the artifacts it
describes, and it conforms to
``schema/generation-provenance-0.1.0.schema.json``.

WHY THIS MODULE ALLOW-LISTS INSTEAD OF SCRUBBING
------------------------------------------------

The tempting implementation is: build the whole dict from whatever the
caller has lying around, then delete the dangerous keys before writing.
That is a **scrubber**, and a scrubber fails in one specific, silent,
unrecoverable way: somebody adds a field upstream, the scrubber has
never heard of it, and a credential is written into a file that is
committed, copied, archived and read by an auditor.

So every block here is built by copying **only** the keys named in an
explicit allow-list. A field nobody has heard of is not written. The
failure direction is "we recorded less than we could have", which is
loud and fixable, instead of "we recorded a key", which is neither.

Because dropping silently is its own defect, the drop is *reported*:
:func:`build_provenance` returns a :class:`ProvenanceRecord` carrying
both the payload and the keys it refused, and :func:`write_provenance`
will not write a record that dropped something unless the caller says
so in as many words.

THE THREE THINGS A MACHINE MAY NOT WRITE HERE
---------------------------------------------

1. ``review.visual_pass`` — authored as ``"PENDING"``, full stop. There
   is no parameter for it. A caller that passes one has it dropped and
   reported. Only Gary writes ``APPROVED``, and he does not do it by
   calling a function.
2. ``rights.commercial_use_cleared = true`` — refused. Holding a paid
   plan authorises *running* a generator; it says nothing about whether
   the produced character may be sold. Two gates, and code may not
   compress them into one.
3. Anything credential-shaped, anywhere in the payload —
   :class:`~factory.generation.remote_contract.Secret` instances, raw
   ``RedactedUrl`` instances, ``Authorization`` values, and **any string
   containing a URL with a query string**, which is what a signed asset
   URL looks like no matter which vendor minted it. That last rule is
   the belt to the allow-list's braces: ``policy.parameters`` is a
   free-form object by schema, so it is the one place a credential could
   still arrive, and it is scanned.

This module names no vendor, knows no endpoint, and imports nothing
from any provider package.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from factory.generation.remote_contract import (
    PROVENANCE_VERSION,
    REMOTE_CONTRACT_VERSION,
    RedactedUrl,
    Secret,
)

PROVENANCE_MODULE_VERSION = "afgen-provenance-0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]

PROVENANCE_SCHEMA_RELATIVE = "schema/generation-provenance-0.1.0.schema.json"

#: The one legal value of ``approves``. Restated here rather than read
#: from the schema so that a schema edit cannot quietly change what the
#: writer claims.
APPROVES = "NOTHING. A candidate is a candidate; Gary is the visual gate."

#: The one value a machine may author into ``review.visual_pass``.
MACHINE_VISUAL_PASS = "PENDING"

#: The file name provenance is always written under, beside the
#: artifacts it describes.
PROVENANCE_FILENAME = "provenance.json"

__all__ = [
    "PROVENANCE_MODULE_VERSION",
    "APPROVES",
    "MACHINE_VISUAL_PASS",
    "PROVENANCE_FILENAME",
    "ProvenanceError",
    "ProvenanceRefused",
    "ProvenanceRecord",
    "ALLOWED_TOP",
    "ALLOWED_POLICY",
    "ALLOWED_REFERENCE",
    "ALLOWED_ARTIFACTS",
    "ALLOWED_FILE",
    "ALLOWED_SOURCE_URL",
    "ALLOWED_RIGHTS",
    "ALLOWED_TIMING",
    "ALLOWED_COST",
    "ALLOWED_REVIEW",
    "build_provenance",
    "write_provenance",
    "load_provenance_schema",
    "validate_provenance",
    "credential_shaped",
    "scan_tree_for_needles",
]


class ProvenanceError(RuntimeError):
    """Something about a provenance record does not hold."""


class ProvenanceRefused(ProvenanceError):
    """A record was refused. Carries every reason at once."""

    def __init__(self, reasons: Iterable[str] | str) -> None:
        if isinstance(reasons, str):
            reasons = [reasons]
        self.reasons: tuple[str, ...] = tuple(str(r) for r in reasons)
        if not self.reasons:
            raise ValueError("a provenance refusal must carry a reason")
        super().__init__("; ".join(self.reasons))


# ---------------------------------------------------------------------
# 1. The allow-lists. These ARE the redaction.
# ---------------------------------------------------------------------
#
# Every one of these mirrors a block in
# `generation-provenance-0.1.0.schema.json`, which declares
# `additionalProperties: false` throughout. The schema is the second
# lock: a key that slipped past an allow-list would still be refused at
# validation. Neither lock is trusted alone.

ALLOWED_TOP = frozenset({
    "generated_utc", "campaign_id", "slot_id", "candidate_id",
    "provider", "provider_version", "model_ids", "model_alias_requested",
    "endpoint", "api_base_host", "remote_task_id",
    "factory_commit", "docs_version",
})

ALLOWED_POLICY = frozenset({
    "policy_id", "policy_version", "policy_digest", "request_fingerprint",
    "payload_digest", "seed", "subject", "mode", "parameters",
    "capability_probes",
})

ALLOWED_REFERENCE = frozenset({
    "pack_id", "pack_digest", "ordered_view_ids", "ordered_view_digests",
    "view_dimensions", "source_hashes", "excluded_view_digests",
    "exclusion_proven",
})

ALLOWED_ARTIFACTS = frozenset({
    "vault_dir", "files", "mesh_sha256", "mesh_bytes", "mesh_vertices",
    "mesh_faces", "mesh_validated", "mesh_validation_notes",
})

ALLOWED_FILE = frozenset({"name", "kind", "sha256", "bytes", "source_url"})

ALLOWED_SOURCE_URL = frozenset({"host", "path_sha256", "query_present"})

ALLOWED_RIGHTS = frozenset({
    "licence_key", "licence_url", "rights_mode", "exact_reproduction",
    "reconstruction_authorized", "commercial_use_cleared",
    "usable_as_training_data", "plan_context", "plan_context_source",
    "plan_declared_utc", "plan_declared_by", "api_key_fingerprint",
    "verbatim_clauses",
})

ALLOWED_TIMING = frozenset({
    "submitted_utc", "remote_created_ms", "remote_started_ms",
    "remote_finished_ms", "remote_expires_ms", "vaulted_utc",
    "generation_wall_seconds",
})

ALLOWED_COST = frozenset({
    "consumed_credits", "projected_credits", "balance_before",
    "balance_after",
})

#: NOTE what is absent: ``visual_pass``. It is not a parameter, it is
#: not copied, and it cannot be reached from outside. The writer injects
#: :data:`MACHINE_VISUAL_PASS` and nothing else.
ALLOWED_REVIEW = frozenset({
    "review_dir", "boards", "contact_sheet", "technical_pass",
    "visual_gate_record",
})

#: Keys whose NAME alone is enough to refuse them, wherever they appear
#: in the payload — including inside the free-form ``policy.parameters``
#: object the schema deliberately leaves open.
_FORBIDDEN_KEY_RE = re.compile(
    r"(authorization|api[_-]?key|apikey|access[_-]?token|bearer|"
    r"credential|password|secret|signed[_-]?url|presigned)",
    re.IGNORECASE)

#: The one key whose name matches the pattern above and is nonetheless
#: legal, because it is by construction a one-way function of the key.
_FORBIDDEN_KEY_EXEMPT = frozenset({"api_key_fingerprint"})

#: A signed asset URL is a credential with an expiry. Its recognisable
#: shape, vendor-independently, is a URL carrying a query string.
_URL_WITH_QUERY_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s]*\?")

#: ``Authorization: Bearer …`` in any casing, in any string value. The
#: TOKEN SHAPE is required, not merely the word: ``verbatim_clauses``
#: quotes vendor prose, and prose says "bearer token" all the time.
_BEARER_RE = re.compile(r"\bbearer\s+[A-Za-z0-9._\-]{16,}", re.IGNORECASE)

#: An inline image payload. The schema records reference images as
#: digests under ``reference``; a base64 data URI reaching provenance
#: means somebody pasted a request body into the record.
_DATA_URI_RE = re.compile(r"\bdata:[a-z]+/[a-z0-9.+-]+;base64,",
                          re.IGNORECASE)


def credential_shaped(value: Any) -> str | None:
    """Why *value* looks like a credential, or ``None``.

    Deliberately shape-based, not vendor-based: a rule that recognised
    one vendor's key prefix would pass the next vendor's key straight
    through.
    """
    if isinstance(value, Secret):
        return ("a Secret instance reached the record; a secret is never "
                "serialised, only its fingerprint()")
    if isinstance(value, RedactedUrl):
        return ("a RedactedUrl instance reached the record; call "
                "to_dict() so only host + path digest are written")
    if isinstance(value, str):
        if _URL_WITH_QUERY_RE.search(value):
            return ("the string carries a URL with a query string, which "
                    "is the shape of a signed, expiring asset URL")
        if _BEARER_RE.search(value):
            return "the string carries a bearer credential"
        if _DATA_URI_RE.search(value):
            return ("the string carries a base64 data URI; reference "
                    "images are recorded as digests, never inline")
    return None


def _refuse_credentials(payload: Any, *, path: str = "$") -> list[str]:
    """Every credential-shaped value in *payload*, with its JSON path."""
    reasons: list[str] = []
    if isinstance(payload, Mapping):
        for key in payload:
            here = f"{path}.{key}"
            if isinstance(key, str) and key not in _FORBIDDEN_KEY_EXEMPT \
                    and _FORBIDDEN_KEY_RE.search(key):
                reasons.append(
                    f"{here}: a key named {key!r} may not appear in "
                    f"provenance; the record describes what was produced, "
                    f"never what authorised it")
            reasons.extend(_refuse_credentials(payload[key], path=here))
    elif isinstance(payload, (list, tuple)):
        for index, item in enumerate(payload):
            reasons.extend(_refuse_credentials(item, path=f"{path}[{index}]"))
    else:
        why = credential_shaped(payload)
        if why is not None:
            reasons.append(f"{path}: {why}")
    return reasons


def _jsonable(payload: Any, *, path: str, reasons: list[str]) -> Any:
    """Convert to plain JSON types, refusing anything unexpected.

    A type this does not recognise is refused rather than coerced with
    ``str()``: coercion is exactly how a repr containing a credential
    ends up in a file.
    """
    if payload is None or isinstance(payload, (str, int, float, bool)):
        return payload
    if isinstance(payload, Mapping):
        out = {}
        for key in payload:
            if not isinstance(key, str):
                reasons.append(f"{path}: object keys must be strings; got "
                               f"{type(key).__name__}")
                continue
            out[key] = _jsonable(payload[key], path=f"{path}.{key}",
                                 reasons=reasons)
        return out
    if isinstance(payload, (list, tuple)):
        return [_jsonable(item, path=f"{path}[{i}]", reasons=reasons)
                for i, item in enumerate(payload)]
    # A Secret and a RedactedUrl are both non-JSON types, so they would
    # otherwise be reported with the generic message. They get their own
    # reason because the fix is different: convert them, do not remove
    # them.
    why = credential_shaped(payload)
    reasons.append(
        f"{path}: {why}" if why is not None else
        f"{path}: {type(payload).__name__} is not a JSON type and will not "
        f"be coerced; convert it explicitly at the call site")
    return None


# ---------------------------------------------------------------------
# 2. The picker
# ---------------------------------------------------------------------


def _pick(source: Any, allowed: frozenset[str], *, block: str,
          dropped: dict[str, list[str]], reasons: list[str]) -> dict:
    """Copy ONLY the keys in *allowed*. Report every key not copied.

    This is the whole redaction mechanism. It never sees a key it was
    not told about, so it can never fail to remove one.
    """
    if source is None:
        return {}
    if not isinstance(source, Mapping):
        reasons.append(f"{block}: must be a mapping; got "
                       f"{type(source).__name__}")
        return {}
    out: dict[str, Any] = {}
    refused: list[str] = []
    for key in source:
        if isinstance(key, str) and key in allowed:
            out[key] = source[key]
        else:
            refused.append(str(key))
    if refused:
        dropped.setdefault(block, []).extend(sorted(refused))
    return out


# ---------------------------------------------------------------------
# 3. The record
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class ProvenanceRecord:
    """A built payload plus an honest account of what was not written."""

    payload: dict
    dropped: dict = field(default_factory=dict)

    @property
    def dropped_any(self) -> bool:
        return bool(self.dropped)

    def dropped_summary(self) -> str:
        return "; ".join(f"{block}: {', '.join(keys)}"
                         for block, keys in sorted(self.dropped.items()))


def _source_url_dict(value: Any, *, path: str, dropped: dict,
                     reasons: list[str]) -> dict | None:
    if value is None:
        return None
    if isinstance(value, RedactedUrl):
        value = value.to_dict()
    picked = _pick(value, ALLOWED_SOURCE_URL, block=path, dropped=dropped,
                   reasons=reasons)
    return picked or None


def _files(value: Any, *, dropped: dict, reasons: list[str]) -> list[dict]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        reasons.append("artifacts.files: must be a sequence of file entries")
        return []
    out: list[dict] = []
    for index, entry in enumerate(value):
        block = f"artifacts.files[{index}]"
        picked = _pick(entry, ALLOWED_FILE, block=block, dropped=dropped,
                       reasons=reasons)
        if "source_url" in picked:
            url = _source_url_dict(picked["source_url"],
                                   path=f"{block}.source_url",
                                   dropped=dropped, reasons=reasons)
            if url is None:
                picked.pop("source_url")
            else:
                picked["source_url"] = url
        out.append(picked)
    return out


def build_provenance(
    *,
    generated_utc: str,
    provider: str,
    provider_version: str,
    model_ids: Sequence[str],
    endpoint: str,
    remote_task_id: str,
    policy: Mapping[str, Any],
    reference: Mapping[str, Any],
    artifacts: Mapping[str, Any],
    rights: Mapping[str, Any],
    factory_commit: str,
    docs_version: str,
    campaign_id: str | None = None,
    slot_id: str | None = None,
    candidate_id: str | None = None,
    model_alias_requested: str | None = None,
    api_base_host: str | None = None,
    timing: Mapping[str, Any] | None = None,
    cost: Mapping[str, Any] | None = None,
    review: Mapping[str, Any] | None = None,
    run_environment: Mapping[str, Any] | None = None,
) -> ProvenanceRecord:
    """Build one provenance payload from explicitly named inputs.

    Every parameter is named. There is no ``**kwargs``, so a field added
    to some upstream record six months from now cannot arrive here by
    accident — somebody has to type it, and typing it means reading the
    schema.

    Raises :class:`ProvenanceRefused` for the things a machine may not
    write: a cleared commercial gate, a credential-shaped value, a
    non-JSON type.
    """
    dropped: dict[str, list[str]] = {}
    reasons: list[str] = []

    payload: dict[str, Any] = {
        "provenance_version": PROVENANCE_VERSION,
        "contract_version": REMOTE_CONTRACT_VERSION,
        "approves": APPROVES,
    }

    top_source = {
        "generated_utc": generated_utc,
        "provider": provider,
        "provider_version": provider_version,
        "model_ids": list(model_ids) if model_ids is not None else None,
        "endpoint": endpoint,
        "remote_task_id": remote_task_id,
        "factory_commit": factory_commit,
        "docs_version": docs_version,
    }
    for key, value in (("campaign_id", campaign_id), ("slot_id", slot_id),
                       ("candidate_id", candidate_id),
                       ("model_alias_requested", model_alias_requested),
                       ("api_base_host", api_base_host)):
        if value is not None:
            top_source[key] = value
    payload.update(_pick(top_source, ALLOWED_TOP, block="$", dropped=dropped,
                         reasons=reasons))

    payload["policy"] = _pick(policy, ALLOWED_POLICY, block="policy",
                              dropped=dropped, reasons=reasons)
    payload["reference"] = _pick(reference, ALLOWED_REFERENCE,
                                 block="reference", dropped=dropped,
                                 reasons=reasons)

    artifact_block = _pick(artifacts, ALLOWED_ARTIFACTS, block="artifacts",
                           dropped=dropped, reasons=reasons)
    if "files" in artifact_block:
        artifact_block["files"] = _files(artifact_block["files"],
                                         dropped=dropped, reasons=reasons)
    payload["artifacts"] = artifact_block

    rights_block = _pick(rights, ALLOWED_RIGHTS, block="rights",
                         dropped=dropped, reasons=reasons)
    fingerprint = rights_block.get("api_key_fingerprint")
    if isinstance(fingerprint, Secret):
        rights_block["api_key_fingerprint"] = fingerprint.fingerprint()
    if rights_block.get("commercial_use_cleared") is True:
        reasons.append(
            "rights.commercial_use_cleared: a machine may not clear "
            "commercial use. Holding a paid provider plan authorises "
            "RUNNING the generator over our own art; whether the produced "
            "character may be sold is a separate decision that is not "
            "made by writing a field")
    payload["rights"] = rights_block

    if timing is not None:
        payload["timing"] = _pick(timing, ALLOWED_TIMING, block="timing",
                                  dropped=dropped, reasons=reasons)
    if cost is not None:
        payload["cost"] = _pick(cost, ALLOWED_COST, block="cost",
                                dropped=dropped, reasons=reasons)

    review_block = _pick(review, ALLOWED_REVIEW, block="review",
                         dropped=dropped, reasons=reasons)
    # Authored, never copied. There is no code path that writes anything
    # else here, which is the point.
    review_block["visual_pass"] = MACHINE_VISUAL_PASS
    payload["review"] = review_block

    if run_environment is not None:
        # `run_environment` is `additionalProperties: true` by schema, so
        # it is the one block with no key allow-list. It is therefore
        # scanned like everything else below, and a credential-shaped
        # value in it refuses the whole record.
        payload["run_environment"] = run_environment

    payload = _jsonable(payload, path="$", reasons=reasons)
    reasons.extend(_refuse_credentials(payload))

    if reasons:
        raise ProvenanceRefused(reasons)
    return ProvenanceRecord(payload=payload,
                            dropped={k: tuple(v) for k, v in dropped.items()})


# ---------------------------------------------------------------------
# 4. Validation and writing
# ---------------------------------------------------------------------


def load_provenance_schema(repo_root: Path | str | None = None) -> dict:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    path = root / PROVENANCE_SCHEMA_RELATIVE
    return json.loads(path.read_text(encoding="utf-8"))


def validate_provenance(payload: Mapping[str, Any], *,
                        repo_root: Path | str | None = None) -> list[str]:
    """Every schema violation at once, as ``path: message`` strings."""
    import jsonschema

    schema = load_provenance_schema(repo_root)
    validator = jsonschema.Draft202012Validator(schema)
    errors = []
    for error in validator.iter_errors(payload):
        where = "$" + "".join(
            f"[{part!r}]" if isinstance(part, str) else f"[{part}]"
            for part in error.absolute_path)
        errors.append(f"{where}: {error.message}")
    return sorted(errors)


def write_provenance(record: ProvenanceRecord, path: Path | str, *,
                     repo_root: Path | str | None = None,
                     allow_dropped: bool = False) -> str:
    """Validate, then write, then return the file's sha256.

    Written LAST in the vault sequence and exactly once. The order
    matters: a provenance file beside a half-downloaded mesh would be a
    record of something that never happened.
    """
    import hashlib

    if not isinstance(record, ProvenanceRecord):
        raise ProvenanceRefused(
            f"write_provenance takes a ProvenanceRecord, not "
            f"{type(record).__name__}; build it with build_provenance so the "
            f"allow-lists are the only way in")
    if record.dropped_any and not allow_dropped:
        raise ProvenanceRefused(
            f"the record dropped fields that are not in any allow-list "
            f"({record.dropped_summary()}). Refusing to write silently: "
            f"either the caller meant to record them and the schema needs "
            f"them, or the caller is passing a record shape provenance "
            f"does not describe. Pass allow_dropped=True once you have "
            f"decided which")
    if record.payload.get("review", {}).get("visual_pass") != \
            MACHINE_VISUAL_PASS:
        raise ProvenanceRefused(
            "review.visual_pass is not PENDING. Only Gary writes a visual "
            "verdict, and not by calling this function")

    errors = validate_provenance(record.payload, repo_root=repo_root)
    if errors:
        raise ProvenanceRefused(
            [f"provenance does not validate against "
             f"{PROVENANCE_SCHEMA_RELATIVE}:"] + errors)

    text = json.dumps(record.payload, indent=2, sort_keys=True,
                      ensure_ascii=False) + "\n"
    raw = text.encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Bytes, not write_text: text mode on Windows would translate "\n"
    # into CRLF and the recorded digest would depend on the platform.
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------
# 5. The proof: a needle appears in ZERO bytes of a tree
# ---------------------------------------------------------------------


def _needle_forms(needle: str) -> dict[str, bytes]:
    """The encodings a needle could survive into a file as.

    A record is JSON, so a raw string and its JSON-escaped form are
    different byte sequences; percent-encoding is how a URL survives
    being embedded in another URL. Checking one form and declaring the
    tree clean would be a scanner that proves nothing.
    """
    from urllib.parse import quote

    candidates = (("raw", needle.encode("utf-8")),
                  ("json_escaped", json.dumps(needle)[1:-1].encode("utf-8")),
                  ("percent_encoded", quote(needle, safe="").encode("utf-8")))
    # Deduplicated by BYTES, not by name: for a plain alphanumeric key
    # all three encodings are the same string, and reporting one hit
    # three times would make a single leak look like three.
    forms: dict[str, bytes] = {}
    seen: set[bytes] = set()
    for name, value in candidates:
        if value and value not in seen:
            forms[name] = value
            seen.add(value)
    return forms


def scan_tree_for_needles(root: Path | str,
                          needles: Mapping[str, str]) -> dict:
    """Prove, by reading every byte, that no needle is in *root*.

    Returns evidence rather than a boolean: files scanned, bytes
    scanned, forms checked and every hit. A scanner that silently walked
    nothing would report zero hits and zero bytes, and the zero bytes is
    what gives it away — so the count is part of the artifact.
    """
    root = Path(root)
    forms = {label: _needle_forms(value) for label, value in needles.items()}
    hits: list[dict] = []
    scanned_files = 0
    scanned_bytes = 0
    unreadable: list[str] = []

    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        try:
            raw = path.read_bytes()
        except OSError as exc:                       # pragma: no cover
            unreadable.append(f"{path}: {exc}")
            continue
        scanned_files += 1
        scanned_bytes += len(raw)
        lowered = raw.lower()
        for label, encodings in forms.items():
            for form_name, encoded in encodings.items():
                if encoded in raw or encoded.lower() in lowered:
                    hits.append({
                        "needle": label,
                        "form": form_name,
                        "path": str(path.relative_to(root)).replace("\\", "/"),
                    })
    return {
        "what": "whether any injected needle survives into the produced "
                "tree, in any encoding a JSON record could carry it in",
        "root": str(root),
        "needles": sorted(needles),
        "forms_checked": sorted({f for e in forms.values() for f in e}),
        "scanned_files": scanned_files,
        "scanned_bytes": scanned_bytes,
        "unreadable": unreadable,
        "hits": hits,
        "clean": not hits and scanned_files > 0,
        "clean_note": "clean requires scanned_files > 0: a scanner that "
                      "walked nothing reports no hits and proves nothing.",
        "approves": "NOTHING.",
    }
