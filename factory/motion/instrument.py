"""The Measurement Instrument Certificate.

    INSTRUMENT CERTIFIED -- for ONE measure at ONE implementation:

      * every control the contract declares was exercised and held;
      * no control is in either fault bucket;
      * a CRITICAL instrument carries positive, sensitivity AND
        discrimination, and demonstrated all three;
      * the implementation files hash to the digests the contract
        pins, so an instrument edited after certification is refused
        by comparison rather than by trust.

    GENERATED EVIDENCE IS NOT VALIDATED EVIDENCE.

WHY THIS EXISTS. `factory/motion/certificate.py` is about ONE ARTIFACT
at one generation: it refuses stale evidence, refuses UNMEASURED as
PASS, and refuses a gate that stopped failing its own negative
control. All three protect the RULES. None of them says anything about
the MEASURE the rules read, and `arm_range_sweep` is what happens
then -- it reported `measured: true` for seven muscle groups, five of
which returned exactly 35.538 degrees, which is
`neutral_offset_from_rest_deg`, the gap between Unity's relaxed pose
and the T-pose. It was deterministic. It mirrored to a gap of exactly
0. It ran cleanly. It was worthless, and this repository had no way at
all to refuse it.

THE THREE VERDICTS, and there is no fourth:

  INSTRUMENT_CERTIFIED        the measure demonstrated what it
                              declares, and its facts may be read.
  INSTRUMENT_REFUSED          a control it declares FAILED. Something
                              is wrong with the measure or with the
                              evidence, and the refusal says which.
  INSTRUMENT_UNDEMONSTRATED   nobody showed the measure works. This is
                              NOT a pass. A CRITICAL instrument
                              without positive + sensitivity +
                              discrimination can be nothing else, and
                              its facts enter a motion certificate as
                              UNMEASURED.

UNDEMONSTRATED IS NEVER PASS, exactly as UNMEASURED is never PASS one
layer up. `admissibility()` is the function that says so, and F2 is
what wires it to a gate; nothing here points an existing gate at an
instrument, and nothing here changes an existing verdict.

STORAGE IS `factory/motion/store.py`, UNCHANGED. It is already
content-addressed, never-mutated, with a `current` pointer and an
append-only history, and a second store would be a second thing to
keep honest. Its key is (avatar_id, artifact, generation); an
instrument belongs to no avatar, so `INSTRUMENT_SCOPE` stands where an
avatar id would, the instrument id is the artifact, and the
IMPLEMENTATION DIGEST is the generation -- which makes "a certificate
issued against bytes that have since changed" the same refusal, by the
same comparison, as "evidence measured on the previous generation".

PURE HOST-SIDE PYTHON. No `bpy`, no network, no new dependency: the
observations arrive as dicts, so every branch is exercisable in the
unit suite without launching anything.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from factory.motion import controls as controls_mod
from factory.motion import store as store_mod
from factory.motion.contracts import (
    ContractError, canonical_json, digest, loaded_structurally,
    validate_against,
)
from factory.motion.gates import UNMEASURED

SCHEMA = "af-instrument-certificate/1"
CONTRACT_SCHEMA = "af-instrument-contract-1.schema.json"
CONTRACT_KIND = "af-instrument-contract/1"

#: Where authored instrument contracts live. Committed and reviewed,
#: never generated: an instrument that certifies itself from its own
#: output is the failure this whole file is about.
INSTRUMENT_DIR = Path("contracts") / "instruments"

CERTIFIED = "INSTRUMENT_CERTIFIED"
REFUSED = "INSTRUMENT_REFUSED"
UNDEMONSTRATED = "INSTRUMENT_UNDEMONSTRATED"

#: The three kinds a CRITICAL instrument must carry. Not a style
#: preference: `positive` is the only one that shows the measure reads
#: RIGHT rather than merely reads, `sensitivity` is the only one that
#: shows it responds to its input at all, and `discrimination` is the
#: one that five muscle groups reporting one constant fails by
#: construction. Wave 0 had none of the three.
CRITICAL_KINDS = ("positive", "sensitivity", "discrimination")

#: `store.write` is keyed by (avatar_id, artifact, generation). An
#: instrument belongs to no avatar, so this scope name stands where an
#: avatar id would and certificates land under
#: `builds/_avatar/_instruments/motion/`. Reusing the store UNCHANGED
#: is the point; a second content-addressed store would be a second
#: thing to keep honest.
INSTRUMENT_SCOPE = "_instruments"


class InstrumentError(ContractError):
    """An instrument contract that cannot be trusted. Carries
    `problems` so every violation is reported at once."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# =====================================================================
# 1. Loading a contract -- schema, then the rules a schema cannot say
# =====================================================================


def contract_path(repo_root, instrument_id: str) -> Path:
    return Path(repo_root) / INSTRUMENT_DIR / f"{instrument_id}.json"


def load_contract(instrument_id, repo_root, path=None) -> dict:
    """Read, validate and return one instrument contract.

    EVERY VIOLATION AT ONCE, never the first. Schema validation runs
    through `factory.motion.contracts.validate_against`, which is
    reused rather than re-written -- so this loader inherits its
    STRUCTURAL FALLBACK for free: an interpreter without `jsonschema`
    (Blender ships one) still gets required-key and unknown-key
    checking, and `loaded_structurally()` tells a caller that is all
    it got. A document that cannot be checked at all is worse than one
    checked for shape, but it has to say which it got.
    """
    repo_root = Path(repo_root)
    path = Path(path) if path else contract_path(repo_root,
                                                 instrument_id)
    if not path.is_file():
        raise InstrumentError(
            f"no instrument contract at {path}. A measure without a "
            f"declared contract cannot be certified: there would be "
            f"nothing to say what it must demonstrate, which is "
            f"exactly the state `arm_range_sweep` shipped in.", path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise InstrumentError(f"cannot read {path}: {exc}",
                              path) from exc
    except ValueError as exc:
        raise InstrumentError(f"{path} is not JSON: {exc}",
                              path) from exc
    try:
        validate_against(data, CONTRACT_SCHEMA, repo_root, path)
    except ContractError as exc:
        raise InstrumentError(str(exc), path, exc.problems) from exc
    problems = check_semantics(data)
    if instrument_id and data.get("instrument_id") != instrument_id:
        problems.append(
            f"this file declares instrument_id "
            f"{data.get('instrument_id')!r} but was loaded as "
            f"{instrument_id!r}")
    if problems:
        raise InstrumentError(
            f"{path} is schema-valid but not coherent", path, problems)
    return data


def check_semantics(contract: dict) -> list:
    """The rules a JSON schema cannot state, all of them at once.

    THE ONE THAT CARRIES THE WEIGHT is the last: an `invariance`
    control that declares `law: equal` on a rotational quantity is
    refused outright. A rotation is a pseudo-vector -- reflecting R
    across a plane with matrix M gives M R M, a rotation about the
    axis M.a by MINUS the angle -- so the mirror of "+45 degrees about
    local Z" is "-45 degrees about local Z". A check that demands the
    two sides be EQUAL passes exactly when both sides are being driven
    the same wrong way. `factory/motion/sweep.py` argues this at
    length after 862mm of phantom asymmetry, and
    `contracts/anatomy/lord-zyvrax.json` records left -Z against right
    +Z for the same reason. Wave 0's `worst_mirror_gap_deg` was
    exactly 0 on garbage.
    """
    problems = []
    if contract.get("schema") != CONTRACT_KIND:
        problems.append(
            f"schema must be {CONTRACT_KIND!r}, not "
            f"{contract.get('schema')!r}")

    seen = set()
    for index, control in enumerate(contract.get("controls") or []):
        control_id = control.get("control_id")
        where = control_id or f"controls[{index}]"
        if control_id in seen:
            problems.append(
                f"control_id {control_id!r} is declared twice; a "
                f"control nobody can name uniquely cannot be "
                f"reported against")
        seen.add(control_id)

        kind = control.get("kind")
        if kind not in controls_mod.KINDS:
            problems.append(
                f"{where}: unknown control kind {kind!r}; known: "
                f"{list(controls_mod.KINDS)}")
            continue

        expect = control.get("expect") or {}
        for field in controls_mod.REQUIRED_EXPECT.get(kind, ()):
            if expect.get(field) is None:
                problems.append(
                    f"{where}: a {kind!r} control must declare "
                    f"expect.{field}. It is the number that says what "
                    f"counts as demonstrating this control, and a "
                    f"lane that supplies it for the contract is "
                    f"inventing a tolerance nobody wrote.")

        if kind == "invariance":
            law = expect.get("law")
            if law is not None and law not in \
                    controls_mod.INVARIANCE_LAWS:
                problems.append(
                    f"{where}: {law!r} is not an invariance law "
                    f"({list(controls_mod.INVARIANCE_LAWS)}). "
                    f"`moves_at_least` and `all_distinct` are what "
                    f"`sensitivity` and `discrimination` assert, and "
                    f"an invariance control declaring one would be "
                    f"asserting a different kind under the wrong "
                    f"name.")
            if law == "equal" and expect.get(
                    "quantity_is_rotational") is True:
                problems.append(
                    f"{where}: `law: equal` is REFUSED on a rotational "
                    f"quantity. A rotation is a pseudo-vector: its "
                    f"mirror is about the mirrored axis by the "
                    f"OPPOSITE angle, so demanding the two sides be "
                    f"equal passes exactly when both are driven the "
                    f"same wrong way. Wave 0's worst_mirror_gap_deg "
                    f"was exactly 0 on garbage. Declare "
                    f"`mirror_axis_negate_angle` or `negate`.")
            if law == "scale_linear" and expect.get("value") is None:
                problems.append(
                    f"{where}: `scale_linear` declares no `value` to "
                    f"scale by, so there is no law to obey")

        if kind == "negative" and control.get("fails_on") is None:
            # NOT a refusal, and deliberately so: `no_webbing` names
            # no control build because no build in this lineage is
            # webbed, and recording one would claim a build fails that
            # does not. An empty `fails_on` reports UNDEMONSTRATED at
            # evaluation instead.
            pass

    files = ((contract.get("implementation") or {}).get("files")
             or [])
    paths = [row.get("path") for row in files]
    for path in sorted({p for p in paths if paths.count(p) > 1}):
        problems.append(
            f"implementation file {path!r} is listed twice; two "
            f"digests for one path cannot both be checked")
    return problems


# =====================================================================
# 2. WHICH BYTES this contract describes
# =====================================================================


def _file_digest(path: Path):
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def verify_implementation(contract: dict, repo_root=None) -> dict:
    """Do the implementation files hash to what the contract pins?

    An instrument edited after certification is refused BY COMPARISON
    rather than by trust -- the same discipline the motion certificate
    applies to a contract's own sha256.

    A file whose `sha256` is null is reported as UNPINNED, not as a
    mismatch. It is a real weakness and it is said out loud; whether a
    CRITICAL instrument may leave one unpinned is a policy decision
    this module does not get to make.
    """
    files = ((contract.get("implementation") or {}).get("files")
             or [])
    rows = []
    for entry in files:
        path = entry.get("path")
        declared = entry.get("sha256")
        measured = None
        if repo_root is not None and path:
            measured = _file_digest(Path(repo_root) / path)
        rows.append({"path": path, "role": entry.get("role"),
                     "declared_sha256": declared,
                     "measured_sha256": measured})
    mismatched = [row for row in rows
                  if row["declared_sha256"] and row["measured_sha256"]
                  and row["declared_sha256"] != row["measured_sha256"]]
    missing = [row for row in rows
               if repo_root is not None and row["measured_sha256"] is None]
    unpinned = [row for row in rows if not row["declared_sha256"]]
    return {
        "files": rows,
        "checked": repo_root is not None,
        "mismatched": mismatched,
        "missing_from_disk": missing,
        "unpinned": unpinned,
        "digest": _implementation_digest(rows),
        "all_pinned_files_match": not mismatched and not missing,
    }


def _implementation_digest(rows) -> str:
    """One digest over the resolved per-file digests.

    This is the instrument's GENERATION. Two certificates for the same
    instrument id at different implementation digests are two
    certificates, the older one is kept exactly as issued, and
    `store.current(..., generation=...)` returns None for the one that
    does not match -- which is the same refusal, by the same
    comparison, that stops stale evidence satisfying a newer master.
    """
    resolved = [{"path": row["path"],
                 "sha256": row["declared_sha256"]
                           or row["measured_sha256"]}
                for row in rows]
    resolved.sort(key=lambda row: str(row["path"]))
    return hashlib.sha256(
        canonical_json(resolved).encode("utf-8")).hexdigest()


def implementation_digest(contract: dict, repo_root=None) -> str:
    return verify_implementation(contract, repo_root)["digest"]


# =====================================================================
# 3. The certificate
# =====================================================================


def evaluate(contract: dict, observations=None, repo_root=None,
             at_utc=None) -> dict:
    """Produce an Instrument Certificate, or a refusal that says why.

    NEVER RAISES ON BAD EVIDENCE. A refusal IS the product when the
    evidence does not support a certificate, and it carries every
    reason at once or it costs an operator one round trip per fault.
    """
    declared = list(contract.get("controls") or [])
    report = controls_mod.check_controls(declared, observations)
    implementation = verify_implementation(contract, repo_root)
    criticality = contract.get("criticality")
    instrument_id = contract.get("instrument_id")

    kinds_declared = sorted({control.get("kind")
                             for control in declared} - {None})
    kinds_demonstrated = set(report["kinds_demonstrated"])
    missing_kinds = [kind for kind in CRITICAL_KINDS
                     if kind not in kinds_declared]
    undemonstrated_kinds = [kind for kind in CRITICAL_KINDS
                            if kind in kinds_declared
                            and kind not in kinds_demonstrated]

    refusals = []
    for name in report["controls_that_stopped_firing"]:
        row = report["rows"][name]
        reasons = [str(entry.get("why")) for entry in
                   row["stopped_firing"] if entry.get("why")]
        refusals.append(
            f"control {name!r} ({row['kind']}) FAILED: "
            + (" ".join(reasons) or
               "the measure did not do what this control declares"))
    for name in report["controls_whose_value_disagrees"]:
        row = report["rows"][name]
        refusals.append(
            f"control {name!r} ({row['kind']}) and the evidence "
            f"disagree about what was measured: "
            f"{row['control_value_disagrees']}. A human resolves "
            f"which is wrong, and neither number may be edited to "
            f"make the other fit.")
    if report["observations_for_undeclared_controls"]:
        refusals.append(
            f"observations were supplied for controls this contract "
            f"does not declare: "
            f"{report['observations_for_undeclared_controls']}. "
            f"Evidence with no control behind it is exactly the "
            f"'generated evidence' this contract exists to refuse.")
    if implementation["mismatched"]:
        refusals.append(
            f"the implementation no longer hashes to what this "
            f"contract pins: "
            f"{[row['path'] for row in implementation['mismatched']]}."
            f" A certificate binds to BYTES, so an instrument edited "
            f"after certification is refused by comparison rather "
            f"than by trust.")
    if implementation["missing_from_disk"]:
        refusals.append(
            f"the contract names implementation files that are not "
            f"there: "
            f"{[row['path'] for row in implementation['missing_from_disk']]}")

    # RULE 1. A CRITICAL instrument without all three of positive,
    # sensitivity and discrimination can be nothing better than
    # UNDEMONSTRATED, however cleanly it ran. Wave 0 carried none of
    # the three and reported `measured: true`.
    undemonstrated_because = []
    if criticality == "CRITICAL":
        if missing_kinds:
            undemonstrated_because.append(
                f"a CRITICAL instrument must carry "
                f"{list(CRITICAL_KINDS)} controls and this one "
                f"declares no {missing_kinds}. Nothing here shows it "
                f"reads right, responds to its input, or can tell two "
                f"inputs apart.")
        if undemonstrated_kinds:
            undemonstrated_because.append(
                f"these required kinds were declared but never "
                f"demonstrated in this run: {undemonstrated_kinds}")
    if report["undemonstrated"] and not undemonstrated_because:
        # EVERY instrument is held to whatever it declares. A
        # SUPPORTING one simply has no kinds added on top: a control
        # it wrote down and did not exercise still stops a
        # certificate, because a declared control nobody ran is the
        # same absence of evidence as one that was never written.
        undemonstrated_because.append(
            f"these declared controls were not exercised in this "
            f"run: {report['undemonstrated']}")

    if refusals:
        result = REFUSED
    elif undemonstrated_because:
        result = UNDEMONSTRATED
    else:
        result = CERTIFIED

    body = {
        "schema": SCHEMA,
        "avatar_id": INSTRUMENT_SCOPE,
        "why_avatar_id": (
            "an instrument belongs to no avatar. `store.py` is keyed "
            "by (avatar_id, artifact, generation) and is reused "
            "unchanged, so this scope name stands where an avatar id "
            "would, the instrument id is the artifact, and the "
            "implementation digest is the generation."),
        "instrument_id": instrument_id,
        "artifact": instrument_id,
        "version": contract.get("version"),
        "title": contract.get("title"),
        "criticality": criticality,
        "generation": implementation["digest"],
        "contract_sha256": digest(contract),
        # A PROCESS-WIDE FACT, and named as one. `loaded_structurally`
        # records which documents were read without `jsonschema`;
        # asked with no path it answers for the whole interpreter, so
        # a true here means "some contract in this run was checked for
        # shape only", not necessarily this one.
        "some_contract_read_structurally_only": loaded_structurally(),
        "at_utc": at_utc or utc_now(),
        "implementation": implementation,
        "produces": contract.get("produces") or {},
        "known_limitations": contract.get("known_limitations") or [],
        "controls": report,
        "kinds_declared": kinds_declared,
        "kinds_demonstrated": sorted(kinds_demonstrated),
        "critical_kinds_required": list(CRITICAL_KINDS),
        "critical_kinds_missing": missing_kinds,
        "critical_kinds_undemonstrated": undemonstrated_kinds,
        "result": result,
        "refusals": refusals,
        "undemonstrated_because": undemonstrated_because,
        "satisfied": result == CERTIFIED,
        "controls_that_stopped_firing":
            report["controls_that_stopped_firing"],
        "controls_whose_value_disagrees":
            report["controls_whose_value_disagrees"],
        "undemonstrated_controls": report["undemonstrated"],
    }
    body["certificate_sha256"] = digest(body)
    body["certificate_id"] = (
        f"{instrument_id}@{contract.get('version')}:"
        f"{implementation['digest'][:12]}:"
        f"{body['certificate_sha256'][:12]}")
    return body


# =====================================================================
# 4. What a gate is allowed to do with this
# =====================================================================


def admissibility(certificate: dict) -> dict:
    """What status this instrument's facts may enter a certificate
    with.

    RULE 1, made callable. An instrument that is not CERTIFIED
    contributes UNMEASURED -- never PASS, and never a quiet
    NOT_APPLICABLE either, because "we did not look" and "it does not
    apply here" are different statements and only one of them is an
    argument.

    NOTHING HERE WIRES A GATE. This function is the interface F2
    consumes; no existing gate reads it, and no existing verdict on
    existing evidence changes because this file exists.
    """
    admitted = certificate.get("result") == CERTIFIED
    produces = certificate.get("produces") or {}
    fact_keys = list(produces.get("fact_keys") or [])
    sweeps = list(produces.get("sweeps") or [])
    return {
        "instrument_id": certificate.get("instrument_id"),
        "generation": certificate.get("generation"),
        "result": certificate.get("result"),
        "admits_facts": admitted,
        "forced_status": None if admitted else UNMEASURED,
        "fact_keys": fact_keys,
        "sweeps": sweeps,
        "forced": {} if admitted else {
            key: UNMEASURED for key in fact_keys},
        "why": (None if admitted else
                f"this instrument is {certificate.get('result')}, so "
                f"every fact it produces enters a certificate as "
                f"{UNMEASURED}. UNDEMONSTRATED is never PASS."),
    }


# =====================================================================
# 5. Storage -- store.py, unchanged
# =====================================================================


def write(repo_root, certificate: dict) -> dict:
    """Write an instrument certificate through the existing store."""
    return store_mod.write(repo_root, certificate)


def current(repo_root, instrument_id: str, generation=None):
    """The certificate current for one instrument, or None.

    Passing `generation` -- the implementation digest -- is how a
    caller says which bytes it needs certified. Getting None back is
    the honest answer: a certificate issued against an earlier
    implementation never satisfies a later one.
    """
    return store_mod.current(repo_root, INSTRUMENT_SCOPE,
                             artifact=instrument_id,
                             generation=generation)


def history(repo_root) -> list:
    return store_mod.history(repo_root, INSTRUMENT_SCOPE)


# =====================================================================
# 6. What an operator reads
# =====================================================================


def summarise(certificate: dict) -> dict:
    """The small shape a caller consumes to decide one thing."""
    return {
        "certificate_id": certificate.get("certificate_id"),
        "certificate_sha256": certificate.get("certificate_sha256"),
        "instrument_id": certificate.get("instrument_id"),
        "version": certificate.get("version"),
        "generation": certificate.get("generation"),
        "criticality": certificate.get("criticality"),
        "result": certificate.get("result"),
        "satisfied": bool(certificate.get("satisfied")),
        "refusals": list(certificate.get("refusals") or []),
        "undemonstrated_because": list(
            certificate.get("undemonstrated_because") or []),
        "kinds_demonstrated": list(
            certificate.get("kinds_demonstrated") or []),
    }


def human(certificate: dict) -> list:
    """Every line is measured."""
    out = ["", f"  INSTRUMENT CERTIFICATE = {certificate['result']}",
           ""]
    out.append(f"    instrument    {certificate['instrument_id']}"
               f"@{certificate.get('version')}")
    out.append(f"    criticality   {certificate.get('criticality')}")
    out.append(f"    implementation"
               f"{(certificate.get('generation') or '-')[:16]:>17}")
    out.append(f"    contract      "
               f"{(certificate.get('contract_sha256') or '-')[:16]}")

    rows = (certificate.get("controls") or {}).get("rows") or {}
    for name in sorted(rows):
        row = rows[name]
        if row.get("demonstrated"):
            mark = "demonstrated"
        elif row.get("stopped_firing"):
            mark = "FAILED"
        elif row.get("control_value_disagrees"):
            mark = "DISAGREES"
        else:
            mark = "not exercised"
        out.append(f"      {str(row.get('kind')):<17}{name:<44}"
                   f"{mark}")

    for key, title in (("refusals", "REFUSED BECAUSE"),
                       ("undemonstrated_because",
                        "UNDEMONSTRATED BECAUSE")):
        if certificate.get(key):
            out += ["", f"    {title}"]
            for line in certificate[key]:
                out.append(f"      {line}")
    out.append("")
    return out
