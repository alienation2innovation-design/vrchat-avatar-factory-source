"""Per-key DISPOSITIONS of a threshold class (Phase 4, Codex ruling on eef38ef9: close the optimized_carrier OPEN keys by MECHANISM, never by deletion or by inventing a number).  Pure.

A class may carry the hashed block `key_dispositions` (face_fidelity.EXTRA_CLASS_BLOCKS, so it is in threshold_class_sha; source_copy_integrity REFUSES it and keeps the hash it always had):

    {key: {"status": "DIAGNOSTIC", "covers": str, "replaced_by": [keys], "coverage": {negative_control_id: [replacement keys that flag it]}}}

Keys are namespaced exactly as in tools.relay_fidelity_carrier_control: view / geometry / appearance / local keys plain, channel keys prefixed "ch.".  A DIAGNOSTIC key is still MEASURED and
must be present as a finite number in the evidence (the readers keep that a problem); only its JUDGEMENT is replaced by the named replacement keys, every one of which carries a frozen
NUMERIC limit (or the zero-emission source fact / the structural zero-missing-samples limit) in the same class.  A null limit WITHOUT a valid disposition stays OPEN and fails closed
exactly as before.  `classify_open_keys` is the derivation-side classifier: it turns a null limit into OPEN / DIAGNOSTIC / STRUCTURAL with a per-negative coverage proof and never into
a number."""
from __future__ import annotations

import math

BLOCK = "key_dispositions"
DIAGNOSTIC = "DIAGNOSTIC"
STATUSES = (DIAGNOSTIC,)
CHANNEL_PREFIX = "ch."
STRUCTURAL_ZERO_MISSING = "STRUCTURAL:zero_missing_samples"     # the only structural channel limit: miss_fraction must be EXACTLY 0.0 (face_fidelity.channel_evidence_problems)
STRUCTURAL_KEYS = {"miss_fraction": STRUCTURAL_ZERO_MISSING}    # channel key (unprefixed) -> its only admissible structural limit
FACT_LIMIT = "SOURCE_FACT:zero_emission"                         # == face_fidelity.CHANNEL_FACT_LIMIT (duplicated literal: this module imports nothing from the readers)
# the two scalar geometry continuity limits are indexed (so they may be named as REPLACEMENTS) under the control tool's names, but they cannot themselves be DIAGNOSTIC: their reader
# (face_records) judges them as a pair and has no measured-only path
CONTINUITY_KEYS = {"normal_continuity_p99_deg": "normal_p99_deg_max", "material_continuity_mismatch": "material_mismatch_max"}
FIELDS = ("status", "covers", "replaced_by", "coverage")


def _isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_limit(v):
    """A frozen limit a REPLACEMENT may rest on: a finite number, the zero-emission source fact or the structural zero-missing-samples limit.  Never null."""
    return _isnum(v) or v in (FACT_LIMIT, STRUCTURAL_ZERO_MISSING)


def limit_index(block) -> dict:
    """{namespaced key: [limit value, ...]} over every verdict-bearing block of a class (or of a class-selected contract, which carries the same blocks at top level)."""
    out = {}

    def put(k, v):
        out.setdefault(k, []).append(v)
    block = block if isinstance(block, dict) else {}
    th = block.get("thresholds") if isinstance(block.get("thresholds"), dict) else {}
    for k, v in (th.get("matched_view_max") or {}).items():
        put(k, v)
    for k, lk in CONTINUITY_KEYS.items():
        if lk in th:
            put(k, th[lk])
    app = block.get("appearance_thresholds") if isinstance(block.get("appearance_thresholds"), dict) else {}
    for s in ("matched_view_max", "matched_view_min", "global_max"):
        for k, v in (app.get(s) or {}).items():
            put(k, v)
    loc = block.get("local_defect_thresholds") if isinstance(block.get("local_defect_thresholds"), dict) else {}
    for s in ("max", "min"):
        for k, v in (loc.get(s) or {}).items():
            put(k, v)
    ch = block.get("channel_thresholds") if isinstance(block.get("channel_thresholds"), dict) else {}
    for k, v in (ch.get("max") or {}).items():
        put(CHANNEL_PREFIX + k, v)
    return out


def _na_covered(block, key) -> bool:
    app = block.get("appearance_thresholds") if isinstance(block.get("appearance_thresholds"), dict) else {}
    if key in (app.get("not_applicable") or {}):
        return True
    return key == "emissive_loss_fraction" and "zero_emission" in (app.get("source_facts") or {})


def disposition_problems(class_block) -> list:
    """Structural refusals for `key_dispositions` (absent block = no problem).  Every message is a reason the class is malformed (select_threshold_class -> UNMEASURED)."""
    if not isinstance(class_block, dict) or BLOCK not in class_block:
        return []
    kd = class_block[BLOCK]
    if not isinstance(kd, dict) or not kd:
        return [f"{BLOCK} must be a non-empty object {{key: disposition}} (omit the block when no key is dispositioned)"]
    idx = limit_index(class_block)
    out = []
    for key, d in kd.items():
        p = f"{BLOCK}.{key}"
        if not isinstance(d, dict):
            out.append(f"{p} must be an object")
            continue
        if d.get("status") not in STATUSES:
            out.append(f"{p}.status {d.get('status')!r} is unknown (only {list(STATUSES)})")
            continue
        if set(d) - set(FIELDS):
            out.append(f"{p} carries unknown field(s) {sorted(set(d) - set(FIELDS))}")
        if _na_covered(class_block, key):
            out.append(f"{p} is already covered by a NOT_APPLICABLE declaration or a source fact; it cannot also be DIAGNOSTIC")
            continue
        if key not in idx:
            out.append(f"{p} names a key that exists in no block of the class")
            continue
        if key in CONTINUITY_KEYS:
            out.append(f"{p}: the continuity limit {CONTINUITY_KEYS[key]} cannot be DIAGNOSTIC")
        if any(v is not None for v in idx[key]):
            out.append(f"{p} has a frozen limit {idx[key]!r}: a key cannot be both limited and DIAGNOSTIC (a DIAGNOSTIC key's limit must be null)")
        if not (isinstance(d.get("covers"), str) and d["covers"].strip()):
            out.append(f"{p}.covers must name what the key covered (non-empty string)")
        rb = d.get("replaced_by")
        if not (isinstance(rb, list) and rb and all(isinstance(r, str) for r in rb)):
            out.append(f"{p}.replaced_by must be a non-empty list of keys")
            rb = []
        if len(set(rb)) != len(rb):
            out.append(f"{p}.replaced_by repeats a key")
        for r in rb:
            if r == key:
                out.append(f"{p} replaces itself")
            elif r in kd:
                out.append(f"{p} is replaced by {r!r}, which is itself dispositioned (no chains or cycles)")
            elif r not in idx:
                out.append(f"{p} is replaced by {r!r}, which exists in no block of the class")
            elif not all(_is_limit(v) for v in idx[r]):
                out.append(f"{p} is replaced by {r!r}, which has no numeric frozen limit ({idx[r]!r})")
        cov = d.get("coverage")
        if not (isinstance(cov, dict) and cov):
            out.append(f"{p}.coverage must name at least one declaring negative and the replacement keys that flag it")
            continue
        for neg, keys in cov.items():
            if not (isinstance(neg, str) and neg):
                out.append(f"{p}.coverage has an empty negative id")
            if not (isinstance(keys, list) and keys and all(isinstance(r, str) for r in keys)):
                out.append(f"{p}.coverage.{neg} must list at least one flagging replacement key")
                continue
            stray = [r for r in keys if r not in rb]
            if stray:
                out.append(f"{p}.coverage.{neg} lists {stray}, which are not in replaced_by")
    return out


def diagnostic_keys(contract_or_class) -> frozenset:
    """The namespaced keys the class declares DIAGNOSTIC.  Fails closed: a malformed `key_dispositions` block yields NO diagnostic key (every null limit then stays a failure)."""
    if not isinstance(contract_or_class, dict) or disposition_problems(contract_or_class):
        return frozenset()
    return frozenset(k for k, d in (contract_or_class.get(BLOCK) or {}).items() if d.get("status") == DIAGNOSTIC)


def channel_part(keys) -> frozenset:
    """The channel keys of a namespaced key set, without the 'ch.' prefix."""
    return frozenset(k[len(CHANNEL_PREFIX):] for k in keys if k.startswith(CHANNEL_PREFIX))


# ================================================================== derivation-side classifier
def _flags(value, limit, direction) -> bool:
    if limit == STRUCTURAL_ZERO_MISSING:
        return _isnum(value) and value > 0.0
    if not (_isnum(value) and _isnum(limit)):
        return False
    return value < limit if direction == "min" else value > limit


def classify_open_keys(limits_by_key, declaring_negatives, measured_rows, declaration, directions=None) -> dict:
    """Classify every key whose limit is None as exactly one of OPEN / DIAGNOSTIC / STRUCTURAL.  Never deletes a key; never turns a null into a number.

    limits_by_key: key -> number | None (| STRUCTURAL_ZERO_MISSING / FACT_LIMIT); declaring_negatives: key -> [negative ids]; measured_rows: control id -> {key: value};
    declaration: tools.relay_fidelity_phase4.declaration()-shaped ({diagnostic_replacements, required_keys, structural_keys}); directions: key -> "max" | "min" (default "max").
    A negative is FLAGGED by a replacement when that replacement has a numeric limit and the negative's measured value exceeds it (is below it for a "min" key).
    Returns {key: {"class": ..., "reason": str, ...}}; DIAGNOSTIC entries carry "disposition" in the exact `key_dispositions` shape (with the per-negative coverage proof)."""
    directions = directions or {}
    dr = declaration.get("diagnostic_replacements") or {}
    req = declaration.get("required_keys") or {}
    st = declaration.get("structural_keys") or {}
    out = {}
    for key in sorted(k for k, v in limits_by_key.items() if v is None):
        if key in st:
            ctl = (st[key] or {}).get("control")
            v = (measured_rows.get(ctl) or {}).get(key) if ctl else None
            if not _isnum(v):
                out[key] = {"class": "OPEN", "reason": f"structural key: its named negative {ctl!r} has no measurement of {key}"}
            elif not v > 0.0:
                out[key] = {"class": "OPEN", "reason": f"structural key: its named negative {ctl!r} measures {key} = {v}, which the zero rule would PASS"}
            else:
                out[key] = {"class": "STRUCTURAL", "rule": (st[key] or {}).get("rule"), "control": ctl, "control_value": v,
                            "reason": "exact zero rule; the named negative fails it (every positive passing is the derivation's check, not this classifier's)"}
            continue
        if key in req:
            out[key] = {"class": "OPEN", "reason": f"REQUIRED key (control {req[key]!r}) has no numeric limit: not separated"}
            continue
        if key not in dr:
            out[key] = {"class": "OPEN", "reason": "no declared replacement, structural rule or requirement"}
            continue
        rb = list((dr[key] or {}).get("replaced_by") or [])
        unlimited = [r for r in rb if not (_isnum(limits_by_key.get(r)) or limits_by_key.get(r) == STRUCTURAL_ZERO_MISSING)]
        negs = list(declaring_negatives.get(key) or [])
        if not rb or unlimited:
            out[key] = {"class": "OPEN", "reason": f"replacement(s) without a numeric frozen limit: {unlimited or 'none declared'}"}
            continue
        if not negs:
            out[key] = {"class": "OPEN", "reason": "no declaring negative: coverage cannot be proven"}
            continue
        cov, uncovered = {}, []
        for n in negs:
            row = measured_rows.get(n) or {}
            hit = [r for r in rb if _flags(row.get(r), limits_by_key[r], directions.get(r, "max"))]
            if hit:
                cov[n] = hit
            else:
                uncovered.append(n)
        if uncovered:
            out[key] = {"class": "OPEN", "reason": f"declared negative(s) not flagged by any replacement: {uncovered}", "uncovered": uncovered, "coverage": cov}
        else:
            out[key] = {"class": "DIAGNOSTIC", "reason": "every declaring negative is flagged by at least one limited replacement",
                        "disposition": {"status": DIAGNOSTIC, "covers": (dr[key] or {}).get("covers") or key, "replaced_by": rb, "coverage": cov}}
    return out
