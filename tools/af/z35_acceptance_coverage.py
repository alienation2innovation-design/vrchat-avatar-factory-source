"""Coverage refusal AT ACCEPTANCE -- where the production verdict is decided.

WHY THIS FILE IS NOT z33_coverage_gate.py AGAIN.

z31 built a coverage safeguard. z33 measured that nothing called it, and
built a gate in front of the real acceptance entrypoint
`factory.motion.pinchfeasibility.evaluate_side`. z33 then said so itself:
"nothing in production is gated until hunks 3 and 4 land -- `enforce()`
binds for one process and nothing calls it."

This lane measured what happens when hunk 4 DOES land, exactly as z33
wrote it, and the answer ends the chain differently than expected:

    the production verdict does not move.

`tools/af/z25_evaluated_feasibility.py::make_evidence` -- the only
production caller -- does NOT read `evaluate_side`'s `status`. It
recomputes a side verdict from components:

    sampled_components = [evaluated["pinch"]["status"],
                          collision["status"],
                          *(row["verdict"] for row in signed_conditions)]

and builds `side_records[side]` by explicit field copy, so every key
`guard_result` adds -- `coverage_certificate`, `coverage_status`, and
the added `stop_reasons` -- is dropped on the floor. `evaluated["status"]`
survives only as `combined_advisory_status`, which decides nothing.

MEASURED, twice, against the committed z25 manifest (33 s per run):

    ungated                      status DELIVERED_ROUTE_C, Left/Right STOP
    z33 hunk 4 (downgrade only)  status DELIVERED_ROUTE_C, Left/Right STOP
                                 coverage keys surviving into evidence: 0

So a status downgrade is NOT propagation at this acceptance path. Two
things follow, and this module is both of them:

  1. A refusal has to survive a caller that ignores the field it was
     written into. The only route through an UNMODIFIED `make_evidence`
     is to RAISE -- there is no `except` between `evaluate_side` and the
     CLI's exit code (measured: 4 `try` blocks in the file, all in
     numeric helpers). `install(..., fail_closed=True)` raises
     `AcceptanceRefused`, carrying the whole certificate, because a
     refusal that will not say WHICH vertices and faces left is a claim.

  2. The durable repair belongs in `make_evidence` itself, and is
     proposed as an exact hunk in `docs/r14/Z35-COVERAGE-ACCEPTANCE.md`.
     `guard_evidence_document` is that hunk in executable form, so the
     Lead can see the verdict it produces before landing it.

AND A CLAIM IS CORRECTED. z33 reported a hard block: "face coverage
cannot be established from any committed document." That is WRONG, and
this module measures it wrong rather than asserting it:
`builds/_lead/z25/posed-hand.json` carries per-side FACE arrays -- Left
1729, Right 1742, each equal to its own `face_count` -- and is bound by
`coarse_probe_sha256` in the COMMITTED
`docs/r14/evidence/z25-evaluated-refinement/continuity-certificate.json`.
Its bytes are not committed; its identity is. `bind_historical_probe`
verifies the hash before reading a single face, and refuses when it does
not match.

WHAT THAT ESTABLISHES, AND WHAT IT DOES NOT.

  HISTORICAL-SUBJECT COVERAGE -- established here, today, with no
  re-probe. The base probe of `f2-tight.blend` (6071c3ee...) supplies a
  per-side face census in ORIGINAL vertex ids, exogenous to the z29
  candidate that descends from it.

  A COMPLETE NEW PRODUCER CENSUS -- NOT established, and not attempted.
  Every future candidate still needs a probe that emits
  `mesh_vertex_total`, `expected_vertex_ids`, `unlabelled_vertices` and
  per-side dropped face keys. z31's probe hunk has not landed; measured
  here, `audit_probe_side` on the real z25 probe side reports
  `census_fields_present: []`, so the installed gate refuses
  ABSENT_CENSUS_EVIDENCE. That refusal is correct and it is a
  forward-looking gap, not something this module closes.

Nothing here re-implements the labelling rule, the 0.5 dominant-influence
floor, the 0.35 cut, `ring_k`, the 5 mm requirement or O4, and nothing
here adjusts a subject to make it pass. Measurement stays
`pinchfeasibility`'s; this module only decides whether an unestablished
coverage may reach a verdict.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import json
import pathlib

from tools.af import z31_coverage as z31
from tools.af import z33_coverage_gate as gate

SCHEMA = "af-z35-acceptance-coverage/1"
LANE = "z35-coverage-at-acceptance"

REPO = pathlib.Path(__file__).resolve().parents[2]

#: The production acceptance path, named exactly. `evaluate_side` is
#: where the SIDE status is computed; `make_evidence` is where the
#: verdict a human reads is decided, and they are not the same place.
ACCEPTANCE_ENTRYPOINT = "tools/af/z25_evaluated_feasibility.py::make_evidence"
SIDE_ENTRYPOINT = "factory.motion.pinchfeasibility::evaluate_side"

#: The historical subject, and the COMMITTED field that binds it.
HISTORICAL_PROBE = pathlib.Path(
    "C:/Projects/vrchat-avatar-factory/builds/_lead/z25/posed-hand.json")
CONTINUITY_CERTIFICATE = (
    REPO / "docs" / "r14" / "evidence" / "z25-evaluated-refinement" /
    "continuity-certificate.json")
BINDING_FIELD = "coarse_probe_sha256"

Z25_MANIFEST = (REPO / "docs" / "r14" / "evidence" /
                "z25-evaluated-refinement" / "manifest.json")

# Refusal reasons this module adds. Everything else is z31's or z33's.
NOT_HASH_BOUND_ARTIFACT = "ARTIFACT_DOES_NOT_MATCH_ITS_COMMITTED_HASH"
NO_COMMITTED_BINDING = "NO_COMMITTED_HASH_BINDS_THIS_ARTIFACT"
FACE_SCOPE_INCONSISTENT = "FACE_EXPECTATION_LEAVES_THE_VERTEX_SCOPE"
NOT_PROPAGATED = "A_COVERAGE_REFUSAL_DID_NOT_REACH_THE_VERDICT"
UNKNOWN_CANDIDATE = "NO_LINEAGE_EXPECTATION_FOR_THIS_CANDIDATE"

PASS = gate.PASS
STOP = gate.STOP
FAIL = gate.FAIL

#: `make_evidence` reports one of these. Ordered worst-first for `_worse`.
VERDICT_SEVERITY = {
    "PASS": 0,
    "DELIVERED_ROUTE_C": 0,
    "PARTIAL": 1,
    "REFUSED": 2,
    "FAIL": 3,
}


class AcceptanceRefused(z31.CoverageRefused):
    """A coverage refusal raised THROUGH the production entrypoint.

    Raising is not elegance, it is the only mechanism measured to
    survive `make_evidence`. `guard_result` downgrades `status`;
    `make_evidence` never reads `status`. Carries both the certificate
    and the guarded result, so a caller that catches this still has the
    itemised loss and does not have to re-derive it.
    """

    def __init__(self, certificate, guarded=None):
        super().__init__(certificate)
        self.guarded = guarded


def _digest(payload):
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")).hexdigest()


def _sha256_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


# =====================================================================
# A -- HISTORICAL-SUBJECT COVERAGE: hash-bound, not hash-trusted
# =====================================================================

def bind_historical_probe(probe_path=None, certificate_path=None,
                          binding_field=BINDING_FIELD):
    """Resolve the historical probe THROUGH its committed hash.

    "Not committed as bytes" is not "cannot be established" -- but the
    distance between them is exactly this function. The artifact lives
    under gitignored `builds/`, so it is only evidence while its sha256
    still equals the digest a COMMITTED document declares. Reading the
    file first and checking afterwards would be the same mistake as
    trusting a build directory: the check comes first, and a mismatch
    returns `bound: False` with the reason rather than the content.
    """
    probe_path = pathlib.Path(probe_path or HISTORICAL_PROBE)
    certificate_path = pathlib.Path(certificate_path or
                                    CONTINUITY_CERTIFICATE)
    record = {
        "schema": SCHEMA,
        "bound": False,
        "artifact": probe_path.as_posix(),
        "committed_binding": {
            "document": _repo_relative(certificate_path),
            "field": binding_field,
        },
        "reasons": [],
    }

    if not certificate_path.is_file():
        record["reasons"].append({
            "reason": NO_COMMITTED_BINDING,
            "what": (f"{_repo_relative(certificate_path)} does not exist, so "
                     f"no committed document binds the artifact")})
        return record

    certificate_bytes = certificate_path.read_bytes()
    certificate = json.loads(certificate_bytes.decode("utf-8"))
    record["committed_binding"]["document_sha256"] = _sha256_bytes(
        certificate_bytes)
    declared = str(certificate.get(binding_field) or "")
    record["committed_binding"]["declared_sha256"] = declared or None

    if not gate._SHA256_RE.fullmatch(declared):
        record["reasons"].append({
            "reason": NO_COMMITTED_BINDING,
            "what": (f"{binding_field} in "
                     f"{_repo_relative(certificate_path)} is not a full "
                     f"lowercase SHA-256")})
        return record

    if not probe_path.is_file():
        record["reasons"].append({
            "reason": NOT_HASH_BOUND_ARTIFACT,
            "what": (f"the artifact is absent from this checkout; it is "
                     f"bound by {binding_field}={declared} but the bytes "
                     f"live under gitignored builds/ and are not here")})
        return record

    payload = probe_path.read_bytes()
    measured = _sha256_bytes(payload)
    record["measured_sha256"] = measured
    record["bytes"] = len(payload)

    if measured != declared:
        record["reasons"].append({
            "reason": NOT_HASH_BOUND_ARTIFACT,
            "what": (f"the artifact hashes to {measured} but the committed "
                     f"{binding_field} is {declared}; the file on disk is "
                     f"not the file the certificate bound")})
        return record

    record["bound"] = True
    record["document"] = json.loads(payload.decode("utf-8"))
    record["why"] = (
        "the artifact's bytes are not committed and its IDENTITY is: a "
        "committed certificate declares this exact digest, so reading it "
        "is a replay of bound evidence, not a trip into builds/")
    return record


def _repo_relative(path):
    path = pathlib.Path(path)
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return path.as_posix()


def per_side_face_census(probe):
    """The per-side face census, in ORIGINAL vertex ids.

    `posed_hand_probe` emits faces as indices into the per-side
    `vertex_ids` order -- z31's standing lesson is that an index-wise
    comparison is meaningless once a subject shrinks -- so every face is
    normalized through `vertex_ids` here, exactly once, and the
    normalization is checked against the document's own `face_count`.
    """
    census = {}
    for side, row in sorted((probe.get("sides") or {}).items()):
        vertex_ids = [int(value) for value in row.get("vertex_ids") or []]
        raw_faces = row.get("faces") or []
        faces = []
        out_of_range = 0
        for face in raw_faces:
            try:
                key = tuple(sorted(vertex_ids[int(index)] for index in face))
            except (IndexError, TypeError, ValueError):
                out_of_range += 1
                continue
            faces.append(key)
        declared = row.get("face_count")
        census[side] = {
            "vertex_ids": vertex_ids,
            "vertex_count": len(vertex_ids),
            "faces": faces,
            "face_count_measured": len(faces),
            "face_count_declared": (int(declared)
                                    if declared is not None else None),
            "face_count_agrees": (declared is not None and
                                  int(declared) == len(faces)),
            "faces_index_into": row.get("faces_index_into"),
            "faces_out_of_range": out_of_range,
            "face_key_digest": _digest([list(key) for key in faces]),
        }
    return census


def faces_within(domain_vertex_ids, side_census):
    """The census faces whose EVERY corner lies inside a vertex domain.

    Scope consistency is not pedantry here: `z31._coverage_of` raises
    "reference carries a face naming vertices outside vertex_ids", so an
    expectation whose faces reach past its own vertex scope is
    UNUSABLE_REFERENCE rather than a stricter gate.
    """
    domain = {int(value) for value in domain_vertex_ids or []}
    return [list(key) for key in side_census["faces"]
            if set(key) <= domain]


# =====================================================================
# B -- the corrected expectation
# =====================================================================

def establish_faces(expectation, census, *, source_binding,
                    established_because):
    """Fill the FACE half of a lineage expectation from bound history.

    Adds faces and NOTHING else: the vertex scope, the lineage, the
    `derived_from` and `established_by` blocks are copied through
    unchanged, so this cannot widen what the expectation covers. The
    digest is recomputed at the end, which is what makes the addition
    visible -- an editor who then widens `establishes` breaks it again.

    Refuses, rather than emitting, when a face would leave the side's
    declared vertex scope.
    """
    document = copy.deepcopy(expectation)
    report = {"schema": SCHEMA, "sides": {}, "reasons": []}
    establishes = document.get("establishes") or {}

    for side in sorted(establishes):
        side_block = establishes[side]
        domain = [int(value) for value in side_block.get("vertex_ids") or []]
        side_census = census.get(side)
        if side_census is None:
            report["reasons"].append({
                "reason": gate.UNESTABLISHED_FACES,
                "what": f"the bound history carries no {side} side"})
            continue
        faces = faces_within(domain, side_census)
        outside = [face for face in faces
                   if not set(face) <= set(domain)]
        if outside:
            report["reasons"].append({
                "reason": FACE_SCOPE_INCONSISTENT,
                "what": (f"{side}: {len(outside)} faces name vertices "
                         f"outside the expectation's own vertex_ids")})
            continue
        side_block["faces"] = faces
        side_block.pop("faces_unestablished_because", None)
        side_block["faces_established_because"] = established_because
        report["sides"][side] = {
            "vertex_scope": len(domain),
            "faces_established": len(faces),
            "faces_available_in_history": side_census["face_count_measured"],
            "face_key_digest": _digest(faces),
        }

    document["face_source"] = copy.deepcopy(source_binding)
    document["lane"] = LANE
    document["expectation_sha256"] = gate.expectation_digest(document)
    report["expectation_sha256"] = document["expectation_sha256"]
    report["established"] = not report["reasons"]
    return document, report


# =====================================================================
# C -- the resolver: which subject gets which expectation, declared once
# =====================================================================

class ManifestResolver:
    """Which subject is the CANDIDATE, and which are declared controls.

    z33 shipped `is_synthetic_control` for this and warned that a
    blanket bind breaks `_control_results`. MEASURED HERE: that
    predicate does not match the production controls at all. The four
    control subjects `_control_results` builds carry
    `producer = "tests/fixtures/motion/zyvrax-thumb-pinch-feasibility-1.json"`
    and `candidate_sha256` of `2222...` / `3333...`, so
    `is_synthetic_control` returns False for every one of them -- it
    matches `pinchfeasibility.synthetic_control()` fixtures, which the
    production path never builds.

    So the discriminator is taken from the MANIFEST instead: the
    candidate is the subject whose `candidate_sha256` equals the
    manifest's own `files.candidate` digest. That cannot accidentally
    exempt a real candidate, and the exemption is data on this object --
    `declared_exemptions` -- rather than a hole inside the gate.
    """

    def __init__(self, candidate_sha256, expectations, *,
                 probe_sides=None, manifest_path=None):
        self.candidate_sha256 = str(candidate_sha256)
        self.expectations = dict(expectations or {})
        self.probe_sides = dict(probe_sides or {})
        self.manifest_path = (str(manifest_path) if manifest_path else None)
        self.declared_exemptions = []
        self.gated = []

    def is_the_candidate(self, subject):
        return (str((subject or {}).get("candidate_sha256") or "")
                == self.candidate_sha256)

    def expectation_for(self, subject):
        """The lineage expectation for this subject, or None.

        None is NOT permissive anywhere downstream: `read_expectation`
        refuses NO_LINEAGE_EXPECTATION on it. It is returned rather than
        substituted because a default reference is how a safeguard
        becomes decorative.
        """
        return self.expectations.get(
            str((subject or {}).get("candidate_sha256") or ""))

    def probe_side_for(self, subject):
        return self.probe_sides.get((subject or {}).get("side"))

    def record_exemption(self, subject, why):
        self.declared_exemptions.append({
            "side": (subject or {}).get("side"),
            "candidate_sha256": (subject or {}).get("candidate_sha256"),
            "producer": (subject or {}).get("producer"),
            "why": why,
            "is_synthetic_control_says": gate.is_synthetic_control(subject),
        })


def resolver_from_manifest(manifest_path=None, expectations=None,
                           probe_sides=None):
    """Build a resolver from the committed manifest, hashing the candidate."""
    manifest_path = pathlib.Path(manifest_path or Z25_MANIFEST)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    candidate = pathlib.Path((manifest.get("files") or {}).get("candidate"))
    if not candidate.is_absolute():
        candidate = manifest_path.parent / candidate
    digest = _sha256_bytes(candidate.read_bytes())
    return ManifestResolver(digest, expectations or {},
                            probe_sides=probe_sides,
                            manifest_path=manifest_path)


# =====================================================================
# C2 -- the production bind
# =====================================================================

_ORIGINALS = {}


def install(resolver, *, module=None, fail_closed=True, require_census=True):
    """Bind the coverage refusal into the live acceptance module.

    `fail_closed=True` RAISES `AcceptanceRefused` on a refusal. That is
    the measured difference between this and z33's `enforce`: a
    downgraded `status` is discarded by `make_evidence`, and a raise is
    not. `fail_closed=False` reproduces z33's exact semantics and exists
    so the test suite can demonstrate that they change no verdict --
    a gate whose ineffectiveness is asserted rather than demonstrated is
    the defect this lane closes.

    A subject the resolver does not recognise as the candidate is passed
    through UNGATED and the exemption is recorded on the resolver. The
    gate itself exempts nothing; the caller declares it, in one place, in
    data.
    """
    module = module or importlib.import_module(
        "factory.motion.pinchfeasibility")
    key = module.__name__
    if (key, "evaluate_side") in _ORIGINALS:
        raise RuntimeError(f"{key} is already installed; call release()")
    if gate.is_enforced(module):
        raise RuntimeError(
            "z33_coverage_gate.enforce is bound on this module; two guards "
            "stacked on one seam make the refusal's origin unreadable")

    original = module.evaluate_side
    _ORIGINALS[(key, "evaluate_side")] = original

    def evaluate_side(subject):
        if not resolver.is_the_candidate(subject):
            resolver.record_exemption(
                subject,
                "not the manifest's candidate; a declared control or "
                "fixture subject, gated by its own expected status")
            return original(subject)
        certificate = gate.certify_subject(
            subject, resolver.expectation_for(subject),
            probe_side_doc=resolver.probe_side_for(subject),
            require_census=require_census)
        guarded = gate.guard_result(original(subject), certificate)
        resolver.gated.append({
            "side": subject.get("side"),
            "coverage_status": certificate.get("status"),
            "reasons": [row.get("reason")
                        for row in certificate.get("reasons") or []],
            "certificate_sha256": certificate.get("certificate_sha256"),
        })
        if certificate.get("status") != gate.CERTIFIED and fail_closed:
            raise AcceptanceRefused(certificate, guarded)
        return guarded

    evaluate_side.__doc__ = original.__doc__
    evaluate_side.__name__ = original.__name__
    evaluate_side.z35_installed = True
    evaluate_side.z35_fail_closed = bool(fail_closed)
    module.evaluate_side = evaluate_side
    return module


def release(module=None):
    """Restore the unguarded entrypoint. Idempotent."""
    module = module or importlib.import_module(
        "factory.motion.pinchfeasibility")
    original = _ORIGINALS.pop((module.__name__, "evaluate_side"), None)
    if original is not None:
        module.evaluate_side = original
    return module


def is_installed(module=None):
    module = module or importlib.import_module(
        "factory.motion.pinchfeasibility")
    return getattr(module.evaluate_side, "z35_installed", False)


# =====================================================================
# C3 -- propagation into the document a human reads
# =====================================================================

def _worse_verdict(left, right):
    """Worst wins. A guard may never move a verdict UP this ordering."""
    if VERDICT_SEVERITY.get(right, 2) > VERDICT_SEVERITY.get(left, 2):
        return right
    return left


def guard_evidence_document(document, gated_rows):
    """The hunk `make_evidence` needs, in executable form.

    `make_evidence` builds `side_records` by explicit field copy and
    recomputes the side verdict from components, so a guarded
    `evaluate_side` result reaches the document with its coverage keys
    stripped and its status ignored. This restores both, at the document
    level, without touching a measurement: `status` and every
    `sides[*].status` can only move DOWN, no threshold is consulted, and
    no measured number is rewritten.
    """
    guarded = copy.deepcopy(document or {})
    rows = {row.get("side"): row for row in gated_rows or []}
    refused = []

    sides = guarded.get("sides") or {}
    for side in sorted(sides):
        row = rows.get(side)
        if row is None:
            continue
        sides[side]["coverage_status"] = row.get("coverage_status")
        sides[side]["coverage_reasons"] = list(row.get("reasons") or [])
        sides[side]["coverage_certificate_sha256"] = row.get(
            "certificate_sha256")
        if row.get("coverage_status") != gate.CERTIFIED:
            sides[side]["status"] = gate._worse(
                sides[side].get("status", STOP), STOP)
            sides[side]["gate_eligible"] = False
            refused.append(side)

    if refused:
        guarded["status"] = _worse_verdict(guarded.get("status", "PASS"),
                                           "REFUSED")
        guarded["gate_eligible"] = False
    guarded["coverage"] = {
        "schema": SCHEMA,
        "guarded_by": ACCEPTANCE_ENTRYPOINT,
        "sides_refused": refused,
        "rows": copy.deepcopy(gated_rows or []),
        "why": ("the side verdict is recomputed from components and the "
                "side record is an explicit field copy, so a refusal "
                "written into evaluate_side's result never arrives here "
                "on its own"),
    }
    return guarded


def propagation_report(baseline, guarded):
    """Did a refusal actually move the verdict a human reads?

    This is the whole lane in one function. A guard that leaves
    `status` and every `sides[*].status` identical did not gate
    anything, whatever its own result dict says.
    """
    baseline = baseline or {}
    guarded = guarded or {}
    sides = sorted(set(baseline.get("sides") or {}) |
                   set(guarded.get("sides") or {}))
    side_rows = {
        side: {
            "before": (baseline.get("sides") or {}).get(side, {}).get(
                "status"),
            "after": (guarded.get("sides") or {}).get(side, {}).get("status"),
        }
        for side in sides
    }
    coverage_keys = sorted(
        key for side in sides
        for key in (guarded.get("sides") or {}).get(side, {})
        if "coverage" in key)
    verdict_moved = baseline.get("status") != guarded.get("status")
    sides_moved = any(row["before"] != row["after"]
                      for row in side_rows.values())
    report = {
        "schema": SCHEMA,
        "verdict": {"before": baseline.get("status"),
                    "after": guarded.get("status")},
        "sides": side_rows,
        "coverage_keys_reaching_the_document": coverage_keys,
        "propagated": bool(verdict_moved or sides_moved or coverage_keys),
    }
    if not report["propagated"]:
        report["reasons"] = [{
            "reason": NOT_PROPAGATED,
            "what": ("the verdict, every side status and every coverage key "
                     "are unchanged, so the refusal reached nothing a "
                     "reader of this document can see")}]
    return report


def certified_make_evidence(manifest_path=None, *, resolver,
                            fail_closed=True, require_census=True,
                            module=None):
    """Drive the REAL production entrypoint with the refusal installed.

    Calls `tools/af/z25_evaluated_feasibility.make_evidence_from_manifest`
    unchanged. On a fail-closed refusal it returns a REFUSAL DOCUMENT
    rather than letting the exception be the only record: refusing
    without saying which vertices and faces left is how the 20 per hand
    stayed anonymous.
    """
    z25 = importlib.import_module("tools.af.z25_evaluated_feasibility")
    manifest_path = pathlib.Path(manifest_path or Z25_MANIFEST)
    install(resolver, module=module, fail_closed=fail_closed,
            require_census=require_census)
    try:
        document = z25.make_evidence_from_manifest(manifest_path)
    except AcceptanceRefused as refusal:
        return {
            "schema": SCHEMA,
            "status": "REFUSED",
            "entrypoint": ACCEPTANCE_ENTRYPOINT,
            "manifest": manifest_path.as_posix(),
            "refused_at": SIDE_ENTRYPOINT,
            "certificate": copy.deepcopy(refusal.certificate),
            "guarded_side_result": {
                "status": (refusal.guarded or {}).get("status"),
                "stop_reasons": (refusal.guarded or {}).get("stop_reasons"),
                "coverage_status": (refusal.guarded or {}).get(
                    "coverage_status"),
            },
            "gated": copy.deepcopy(resolver.gated),
            "declared_exemptions": copy.deepcopy(
                resolver.declared_exemptions),
            "why": ("no evidence document was produced: coverage was not "
                    "established for the candidate, and a verdict computed "
                    "over an unestablished subject is not a verdict"),
        }
    finally:
        release(module)
    return guard_evidence_document(document, resolver.gated)


def verdict_is_honest(refusal_document, reported):
    """Did a caller report a verdict the refusal supports?

    A caller may catch `AcceptanceRefused`; it may not then publish
    DELIVERED_ROUTE_C. This names that specific lie so a swallowed
    refusal is detectable in the record, not only at the moment it was
    ignored.
    """
    actual = (refusal_document or {}).get("status", "REFUSED")
    if VERDICT_SEVERITY.get(reported, 0) < VERDICT_SEVERITY.get(actual, 0):
        return {
            "honest": False,
            "reason": gate.SWALLOWED,
            "what": (f"the caller reported {reported!r} over a refusal whose "
                     f"status is {actual!r}"),
            "refusal_status": actual,
            "reported": reported,
        }
    return {"honest": True, "refusal_status": actual, "reported": reported}


# =====================================================================
# D -- what a fail-closed default would stop, by name
# =====================================================================

def evaluate_side_callers(repo_root=None, *, include_tests=False):
    """Every call site of the acceptance entrypoints, by AST.

    Never a substring scan: the standing lesson `blend_writer_census` is
    that a substring scan counts docstrings as call sites, and this
    module's own docstring names `evaluate_side` five times. The AST
    still misses DELEGATION -- the lesson
    `a-scan-for-a-literal-call-misses-delegation` -- so the result is
    reported as call sites found, never as "all callers".
    """
    repo_root = pathlib.Path(repo_root or REPO)
    found = []
    for path in sorted(repo_root.rglob("*.py")):
        relative = path.relative_to(repo_root).as_posix()
        if relative.startswith((".git/", "builds/", "worktrees/", "vendor/")):
            continue
        if not include_tests and relative.startswith("tests/"):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = (func.attr if isinstance(func, ast.Attribute)
                    else func.id if isinstance(func, ast.Name) else None)
            if name in ("evaluate_side", "evaluate_bilateral"):
                found.append({"file": relative, "line": node.lineno,
                              "call": name})
    return {
        "schema": SCHEMA,
        "call_sites": found,
        "method": "ast.walk over ast.Call, never a substring scan",
        "known_blind_spot": (
            "delegation. A caller that reaches the entrypoint through a "
            "helper is not a Call node naming it, so this is a floor on "
            "the caller count and never a ceiling"),
    }


# =====================================================================
# E -- the producer
# =====================================================================

EVIDENCE_DIR = REPO / "docs" / "r14" / "evidence" / "z35-coverage-acc"

FACES_ESTABLISHED_BECAUSE = (
    "The per-side FACE arrays come from the z25 coarse probe of the BASE "
    "mesh f2-tight.blend (6071c3ee...), whose sha256 is declared as "
    "coarse_probe_sha256 by the COMMITTED continuity-certificate.json. The "
    "probe emits faces as indices into the per-side vertex_ids order, so "
    "each key is normalized to ORIGINAL vertex ids exactly once and checked "
    "against the document's own face_count (Left 1729, Right 1742: both "
    "agree). Only the faces whose EVERY corner lies inside this "
    "expectation's already-declared 30-vertex domain are taken, so the "
    "scored scope does not move and z31._coverage_of accepts the reference. "
    "It is exogenous to the candidate under test: the expectation descends "
    "from the base, the candidate is z29's re-weighted 6c5655c4..., and no "
    "region label is carried across -- the reference supplies COVERAGE ONLY."
)


def _write_json(path, document):
    """Bytes, with an explicit newline. `write_text` emits CRLF here."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(document, indent=2, sort_keys=True) + "\n"
    path.write_bytes(payload.encode("utf-8"))
    return _sha256_bytes(path.read_bytes())


def build_face_expectation(base_expectation_path=None):
    """The corrected expectation: z33's document with its FACE half filled."""
    base_expectation_path = pathlib.Path(
        base_expectation_path or
        REPO / "docs" / "r14" / "evidence" / "z33-coverage-prod" /
        "lineage-expectation.json")
    binding = bind_historical_probe()
    if not binding["bound"]:
        return None, {"schema": SCHEMA, "established": False,
                      "reasons": binding["reasons"]}
    census = per_side_face_census(binding["document"])
    base = json.loads(base_expectation_path.read_text(encoding="utf-8"))
    document, report = establish_faces(
        base, census,
        source_binding={
            "artifact": binding["artifact"],
            "sha256": binding["measured_sha256"],
            "bytes": binding["bytes"],
            "bound_by": binding["committed_binding"],
            "content_is_committed": False,
            "identity_is_committed": True,
        },
        established_because=FACES_ESTABLISHED_BECAUSE)
    report["base_expectation"] = {
        "path": _repo_relative(base_expectation_path),
        "sha256": _sha256_bytes(base_expectation_path.read_bytes()),
        "expectation_sha256_before": base.get("expectation_sha256"),
    }
    report["binding"] = {
        key: value for key, value in binding.items() if key != "document"}
    report["census"] = {
        side: {"vertex_count": row["vertex_count"],
               "face_count_declared": row["face_count_declared"],
               "face_count_measured": row["face_count_measured"],
               "face_count_agrees": row["face_count_agrees"],
               "faces_index_into": row["faces_index_into"],
               "face_key_digest": row["face_key_digest"]}
        for side, row in census.items()}
    return document, report


def replay_recorded_loss(document, recorded_path=None):
    """Replay z31's recorded loss against the corrected expectation.

    A REPLAY of committed records: no Blender ran, no probe was taken,
    no candidate was touched. It answers one question -- with the face
    half established, does the campaign's own recorded loss now itemise
    the faces it lost?
    """
    recorded_path = pathlib.Path(
        recorded_path or
        REPO / "docs" / "r14" / "evidence" / "z31-coverage" / "coverage.json")
    recorded = json.loads(recorded_path.read_text(encoding="utf-8"))
    rows = {}
    for side in ("Left", "Right"):
        expected = document["establishes"][side]["vertex_ids"]
        vanished = recorded["the_loss_z29_measured"][side][
            "vertices_that_vanished_from_the_reprobe"]
        survivors = sorted(set(expected) - set(vanished))
        subject = {
            "side": side,
            "candidate_sha256": document["subject_under_test"][
                "candidate_sha256"],
            "evidence_digest": "d" * 64,
            "producer": "factory.motion.pinchfeasibility.from_probe_documents",
            "vertex_ids": survivors,
            "faces": [],
            "vertex_region": {vertex: "thumb_body" for vertex in survivors},
        }
        certificate = gate.certify_subject(subject, document)
        delta = certificate["delta"]
        faces = delta["faces"]
        if faces.get("UNESTABLISHED"):
            # z33 overwrites the whole face block when no face
            # expectation exists, precisely so an unmeasured half cannot
            # read as clean. Carry that through rather than inventing
            # zeros for it.
            face_row = {"UNESTABLISHED": True, "why": faces.get("why")}
        else:
            face_row = {
                "expected": faces["reference"],
                "lost_by_vertex_absence": len(
                    faces["lost_by_vertex_absence"]),
                "lost_by_topology": len(faces["lost_by_topology"]),
                "keys_lost": [list(key) for key in
                              faces["lost_by_vertex_absence"]],
            }
        rows[side] = {
            "status": certificate["status"],
            "reasons": [row.get("reason")
                        for row in certificate["reasons"]],
            "vertices": {
                "expected": len(expected),
                "dropped": len(delta["vertices"]["dropped"]),
                "retained": delta["vertices"]["retained"],
            },
            "faces": face_row,
            "certificate_sha256": certificate["certificate_sha256"],
        }
    return {
        "schema": SCHEMA,
        "what": ("z31's recorded loss, replayed against the corrected "
                 "expectation; committed records only, no live probe"),
        "recorded": {"path": _repo_relative(recorded_path),
                     "sha256": _sha256_bytes(recorded_path.read_bytes())},
        "sides": rows,
        "what_changed": (
            "z33's expectation refused with NO_LINEAGE_FACE_EXPECTATION and "
            "reported the face block as UNESTABLISHED. With the face half "
            "established the same loss now names the faces that left with "
            "the vertices, which was previously invisible."),
    }


def measure_propagation(manifest_path=None, expectation=None):
    """Drive the REAL production entrypoint three ways and record it.

    1. UNGATED -- what production reports today.
    2. z33 hunk 4 verbatim -- guard_result at the candidate path, status
       downgraded, nothing raised.
    3. z35 fail-closed -- the same certificate, raised.

    Run 2 is the measurement this lane exists for. If its verdict equals
    run 1's, DELIVERED was never PROTECTED.
    """
    z25 = importlib.import_module("tools.af.z25_evaluated_feasibility")
    manifest_path = pathlib.Path(manifest_path or Z25_MANIFEST)
    binding = bind_historical_probe()
    probe_sides = ((binding.get("document") or {}).get("sides") or {})

    baseline = z25.make_evidence_from_manifest(manifest_path)

    downgrade_resolver = resolver_from_manifest(
        manifest_path, expectations={}, probe_sides=probe_sides)
    install(downgrade_resolver, fail_closed=False)
    try:
        downgraded = z25.make_evidence_from_manifest(manifest_path)
    finally:
        release()
    hunk4 = propagation_report(baseline, downgraded)

    closed_resolver = resolver_from_manifest(
        manifest_path, expectations={}, probe_sides=probe_sides)
    refusal = certified_make_evidence(manifest_path, resolver=closed_resolver,
                                      fail_closed=True)

    return {
        "schema": SCHEMA,
        "entrypoint": ACCEPTANCE_ENTRYPOINT,
        "manifest": {"path": _repo_relative(manifest_path),
                     "sha256": _sha256_bytes(manifest_path.read_bytes())},
        "candidate_sha256": closed_resolver.candidate_sha256,
        "ungated": {
            "status": baseline["status"],
            "sides": {side: baseline["sides"][side]["status"]
                      for side in sorted(baseline["sides"])},
        },
        "z33_hunk_4_verbatim": {
            "status": downgraded["status"],
            "sides": {side: downgraded["sides"][side]["status"]
                      for side in sorted(downgraded["sides"])},
            "propagation": hunk4,
            "gated_sides": copy.deepcopy(downgrade_resolver.gated),
            "verdict_moved": hunk4["propagated"],
        },
        "z35_fail_closed": {
            "status": refusal["status"],
            "reasons": [row.get("reason") for row in
                        (refusal.get("certificate") or {}).get("reasons")
                        or []],
            "refused_at": refusal.get("refused_at"),
            "gated": copy.deepcopy(refusal.get("gated")),
            "declared_exemptions": copy.deepcopy(
                refusal.get("declared_exemptions")),
        },
        "callers": evaluate_side_callers(),
        "why_a_downgrade_is_not_propagation": (
            "make_evidence recomputes the side verdict from "
            "evaluated['pinch']['status'], the compacted collision status "
            "and the five signed condition verdicts, and builds "
            "side_records by explicit field copy. evaluate_side's own "
            "status lands only in combined_advisory_status, which decides "
            "nothing, and every key guard_result adds is discarded."),
    }


def produce(out_dir=None, manifest_path=None):
    """Write this lane's committed evidence. Returns the written digests."""
    out_dir = pathlib.Path(out_dir or EVIDENCE_DIR)
    document, report = build_face_expectation()
    if document is None:
        raise SystemExit(json.dumps({"status": "REFUSED", "report": report}))
    written = {
        "lineage-expectation-faces.json": _write_json(
            out_dir / "lineage-expectation-faces.json", document),
        "historical-face-coverage.json": _write_json(
            out_dir / "historical-face-coverage.json", report),
        "recorded-loss-replay.json": _write_json(
            out_dir / "recorded-loss-replay.json",
            replay_recorded_loss(document)),
        "acceptance-propagation.json": _write_json(
            out_dir / "acceptance-propagation.json",
            measure_propagation(manifest_path, document)),
    }
    return written


def main(argv=None):
    written = produce()
    print(json.dumps({"schema": SCHEMA, "lane": LANE, "written": written},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
