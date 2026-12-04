"""AC-5 (generalization freeze): why the paid garment batch must NOT fire yet, as a machine check.

The standing authorisation (contracts/spend.json batch-after-trousers-green, Gary seq 450) fires the batch "when the trousers pass green (empty deviation list)".  The Sculpt Master's order of 2026-10-22 makes the condition
STRICTER (never wider): the batch opens only when ALL of

  1  trousers AND sash are green on the instruments as repaired under AC-2 (their detector records carry the new gates T7-T9 / R8-R10 and every gate passes)
  2  the AC-1 whole-avatar allocation exists, fits the dated limits (plan_ok), and holds a row for every requested piece
  3  the AC-2 instrument fixtures (Astra P1-P4, the layered-shell and 23.5 mm cases, the refusing render path) pass
  4  ONE garment has passed end-to-end through materials, deformation poses, toggles, assembly budget and Unity parity (docs/r14/evidence/ac5/end-to-end.json): no recipe is called reusable before that
  5  SR-13 is closed: the no-maxfail full-suite run and the attribution table exist (docs/r14/evidence/ac5/sr13-status.json)
  6  the SR-16 queue is OPEN (reference comparison with an empty deviation list, evidence resolving, the candidate's piece inventory complete)

    python -m tools.phase.batch_gate            # prints the reasons; exit 1 while any holds
    tools/s6_meshy_garments.py `run` calls require_open() before any piece beyond the three already generated.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from tools.phase import evidence_binding as EB

REPO = Path(__file__).resolve().parents[2]
GENERATED = ("trousers", "sash", "panel")                       # already paid for (ledger), never gated here
TROUSERS_FINAL_BYTES_GATES = ("T6_waistband_placement", "T10_silhouette_excess", "T10b_sample_excess", "T11_profile_slope", "T12_crotch_profile", "T13_sash_overlap", "T14_billow_sheet_profile", "T15_transition_defects", "T16_tail_opening", "T17_trim_coverage", "visual_review")      # 2026-10-24 (T16 = tail opening vs the source, T17 = trim coverage, visual_review = looked at on the images; T15 = shelf/pinch/ledge of the outline over the whole transition, visual_defects.py) (round 2: T12 re-aimed at the B2 sheet crotch, T14 = billow zones against the sheet profile, Sculpt Master rulings 2-3): Gary's "bulges out the sides" / "so far down the waist" passed 9 of 10 gates; tools/phase/trousers_instruments.py
NEW_GATES = {"trousers": ("T7_fitted_standoff", "T8_outer_envelope", "T9_cumulative_displacement") + TROUSERS_FINAL_BYTES_GATES, "sash": ("R8_fitted_standoff", "R9_outer_envelope", "R10_cumulative_displacement")}
E2E = "docs/r14/evidence/ac5/end-to-end.json"
E2E_STAGES = ("materials", "deformation_poses", "toggles", "assembly_budget", "unity_parity")
FIXTURES = ["tests/unit/pipeline/test_pack_fidelity.py", "tests/unit/pipeline/test_surface_distance_exact.py", "tests/unit/pipeline/test_s6_detectors.py", "tests/unit/pipeline/test_s6_envelope_displacement.py",
            "tests/unit/pipeline/test_render_identity.py", "tests/unit/pipeline/test_budget_ledger.py"]


class BatchHeld(RuntimeError):
    pass


HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_GATES = {
    "trousers": ("T1_rim_census", "T2_cuff_rings", "T3_tail_rim", "T3_exposure", "clearance_map", "T4_push_cap", "T5_fidelity", "T7_fitted_standoff", "T8_outer_envelope", "T9_cumulative_displacement") + TROUSERS_FINAL_BYTES_GATES,
    "sash": ("R1_rim_census", "R2_body_clearance", "R3_layer_clearance", "R4_tail_rim", "R5_push_cap", "R6_fidelity", "R7_budget", "R8_fitted_standoff", "R9_outer_envelope", "R10_cumulative_displacement"),
}


def _sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def registered_candidates(repo=REPO):
    """piece -> the npz sha256 the project registered for it (avatar-projects/lord-z/garment-sources.json, fitted block)."""
    p = Path(repo) / "avatar-projects/lord-z/garment-sources.json"
    if not p.is_file():
        return {}
    g = json.loads(p.read_text(encoding="utf-8")).get("garments", {})
    return {k: (v.get("fitted") or {}).get("npz_sha256") for k, v in g.items()}


def _resolve(repo, rel):
    if not rel or not isinstance(rel, str):
        return None
    q = Path(rel)
    q = q if q.is_absolute() else Path(repo) / q
    return q if q.is_file() and q.stat().st_size > 0 else None


def green_problems(repo=REPO):
    """A detector record is green only when it NAMES the candidate it measured (sha256 equal to the registered fitted candidate and, when the file is on disk, to its bytes), carries EVERY required gate, and every
    gate is exactly True.  A record with the new gates but no candidate identity, or with a gate missing, is refused (Codex follow-up: these were accepted)."""
    out = []
    reg = registered_candidates(repo)
    for piece, req in REQUIRED_GATES.items():
        p = Path(repo) / "docs/r14/evidence/s6" / piece / "detectors.json"
        if not p.is_file():
            out.append("%s: no committed detector record (%s)" % (piece, p.relative_to(repo).as_posix()))
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        cand = rec.get("candidate") or {}
        sha = cand.get("npz_sha256")
        if not sha or not HEX64.match(str(sha)):
            out.append("%s: the detector record names no candidate (candidate.npz_sha256): it is not bound to anything that was measured" % piece)
        else:
            if reg.get(piece) and sha != reg[piece]:
                out.append("%s: the record's candidate %s... is not the registered fitted candidate %s..." % (piece, sha[:12], str(reg[piece])[:12]))
            f = _resolve(repo, cand.get("npz_path"))
            if f is not None and _sha256(f) != sha:
                out.append("%s: candidate.npz_sha256 does not match the file at candidate.npz_path" % piece)
        g = rec.get("gates")
        if not isinstance(g, dict):
            out.append("%s: the record has no gates object" % piece)
            continue
        missing = [k for k in req if k not in g]
        if missing:
            out.append("%s: required gates missing from the record: %s" % (piece, ", ".join(missing)))
        failing = [k for k in req if k in g and g[k] is not True]
        if failing:
            out.append("%s: failing or non-boolean gates %s" % (piece, ", ".join(failing)))
        if rec.get("green") is not True:
            out.append("%s: record is not green" % piece)
        if piece == "trousers":
            out += zone_problems(rec)
    return out


ZONE_LIMITED = ("T7_fitted_standoff", "T8_outer_envelope", "T10_silhouette_excess", "T10b_sample_excess")


def zone_problems(rec):
    """Sculpt Master ruling 3: the source-distance / standoff caps apply only inside the declared fitted-waistband zone, so a trousers record is refused unless it RECORDS that split, derived from the receipt's hybrid law (never
    an explicit/typed zone), with its derivation, and every zone-limited gate names the zone it was measured over."""
    out = []
    z = rec.get("declared_zones")
    fw = (z or {}).get("fitted_waistband") if isinstance(z, dict) else None
    if not isinstance(fw, dict) or not isinstance(fw.get("z_lo"), (int, float)) or not fw.get("derivation"):
        return ["trousers: the record carries no declared zone split (declared_zones.fitted_waistband.z_lo + derivation): the zone-limited caps are meaningless without it"]
    if (rec.get("intent_binding") or {}).get("status") != "BOUND":
        out.append("trousers: the record's intent_binding is %r: a green trousers record must be built from, and measured against, the SAME approved intent (receipt echo verified by the detectors)" % (rec.get("intent_binding") or {}).get("status"))
    if z.get("source") == "intent":
        pass
    elif z.get("source") != "receipt":
        out.append("trousers: the declared zone split is not derived from the receipt's hybrid law or an approved intent (source=%r)" % z.get("source"))
    elif (rec.get("intent_binding") or {}).get("status") not in ("UNBOUND", None):
        out.append("trousers: a receipt-derived zone on a record whose intent_binding is %r" % (rec.get("intent_binding") or {}).get("status"))
    for k in ZONE_LIMITED:
        dz = (rec.get(k) or {}).get("declared_zone")
        if not isinstance(dz, dict) or dz.get("z_lo") != fw["z_lo"]:
            out.append("trousers: %s does not name the declared zone it was measured over" % k)
    return out


def allocation_problems(repo=REPO, pieces=None):
    from tools.phase import budget_ledger as BL
    out = []
    try:
        r = BL.reconcile(repo)
    except Exception as e:                                       # a missing/invalid allocation is itself the answer
        return ["no usable allocation: %s" % e]
    if not r["plan_ok"]:
        out += ["allocation: " + x for x in r["plan_problems"]]
    for pc in pieces or []:
        row = BL.allocation_for(pc, repo)
        if row is None or row["delivery_tris"] <= 0:
            out.append("allocation: piece %r has no delivery allocation" % pc)
    return out


def fixture_problems(repo=REPO, run=True):
    miss = [f for f in FIXTURES if not (Path(repo) / f).is_file()]
    if miss:
        return ["instrument fixtures missing: " + ", ".join(miss)]
    if not run:
        return []
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", *FIXTURES], cwd=str(repo), capture_output=True, text=True)
    return [] if r.returncode == 0 else ["instrument fixtures FAIL: " + (r.stdout.strip().splitlines() or ["pytest failed"])[-1]]


def end_to_end_problems(repo=REPO):
    """ONE garment end to end: the record names a candidate (sha256, hex, equal to a REGISTERED fitted candidate), and every stage is PASS with evidence that RESOLVES to a non-empty file whose recorded sha256 matches its bytes.
    Invalid hashes and nonexistent evidence are refused (Codex follow-up: they were accepted)."""
    p = Path(repo) / E2E
    if not p.is_file():
        return ["no garment has passed end-to-end (%s absent): materials, deformation poses, toggles, assembly budget and Unity parity are all still unproven" % E2E]
    rec = json.loads(p.read_text(encoding="utf-8"))
    out = []
    cs = rec.get("candidate_sha256")
    if not cs or not HEX64.match(str(cs)):
        out.append("end-to-end record: candidate_sha256 is missing or not a sha256")
    elif cs not in {v for v in registered_candidates(repo).values() if v}:
        out.append("end-to-end record: candidate_sha256 is not a registered fitted candidate")
    for st in E2E_STAGES:
        s = (rec.get("stages") or {}).get(st)
        if not s or s.get("verdict") != "PASS":
            out.append("end-to-end stage %r: %s" % (st, "missing" if not s else "verdict %r" % s.get("verdict")))
            continue
        if EB.is_hex(cs):
            out += ["end-to-end " + x for x in EB.bind(repo, s.get("evidence"), s.get("evidence_sha256"), st, cs, label="stage %r" % st)]
    return out


def sr13_problems(repo=REPO):
    """SR-13 stays OPEN until the no-maxfail full-suite run and the attribution table exist (resolving files with matching hashes); a queue cannot open on a build that SR-13 has not verified."""
    p = Path(repo) / "docs/r14/evidence/ac5/sr13-status.json"
    if not p.is_file():
        return ["SR-13: no status record (open)"]
    rec = json.loads(p.read_text(encoding="utf-8"))
    if rec.get("status") != "CLOSED":
        return ["SR-13: OPEN (%s)" % "; ".join(rec.get("not_done") or ["full suite and attribution table not complete"])]
    out = []
    for k in ("full_suite_log", "attribution_table"):
        e = rec.get(k) or {}
        f = _resolve(repo, e.get("path"))
        if f is None or not e.get("sha256") or _sha256(f) != e["sha256"]:
            out.append("SR-13: closed without a resolving, hash-matching %s" % k)
    return out


def queue_problems(repo=REPO):
    from tools.phase import pack_fidelity as PF
    p = Path(repo) / "docs/r14/evidence/s6/trousers/reference-comparison.json"
    if not p.is_file():
        return ["SR-16: no reference comparison record"]
    rec = json.loads(p.read_text(encoding="utf-8"))
    return ["SR-16: " + x for x in PF.queue_problems(rec, repo, expected_pieces=list(GENERATED), candidate_sha256=None)]


def delivery_problems(repo=REPO):
    from tools.phase import delivery_acceptance as DA
    return DA.acceptance_problems(repo)


def visual_review_problems(repo=REPO):
    """The registered trousers candidate must have been LOOKED AT (a view_review with an image for front, side, back and three-quarter) and carry no open SERIOUS visual observation; the lineage must not be stalled.  Numbers
    never substitute: no record is UNVERIFIED and holds the batch (tools/phase/visual_review.py)."""
    from tools.phase import visual_review as VR
    out = []
    reg = registered_candidates(repo)
    sha = reg.get("trousers")
    if not sha:
        return ["visual review: no registered trousers candidate to review"]
    for prob in VR.advancement_problems(sha, "lord-z/trousers/f-series", repo, purpose="appearance"):
        out.append("visual review (trousers %s): %s" % (sha[:8], prob))
    return out


def batch_problems(repo=REPO, pieces=None, run_fixtures=True):
    return visual_review_problems(repo) + green_problems(repo) + allocation_problems(repo, pieces) + fixture_problems(repo, run_fixtures) + end_to_end_problems(repo) + delivery_problems(repo) + sr13_problems(repo) + queue_problems(repo)


def require_open(pieces, repo=REPO):
    new = [p for p in pieces if p not in GENERATED]
    if not new:
        return
    probs = batch_problems(repo, new)
    if probs:
        raise BatchHeld("the paid batch is HELD (AC-5; %d reasons): " % len(probs) + " | ".join(probs))


def main(argv=None):
    probs = batch_problems(REPO, ["collar", "armband", "cuff", "hoop", "forehead", "rear-panel", "side-flap"])
    print(json.dumps({"batch": "HELD" if probs else "OPEN", "problems": probs}, indent=1))
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
