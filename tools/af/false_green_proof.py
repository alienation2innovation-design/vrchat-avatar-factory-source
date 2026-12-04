"""Proof run for the Relay false-green repair (Lead): the REPAIRED checks, run on the REAL rejected 9f03d8ed artifacts and the REAL committed rulings.

Host-only. Writes nothing under builds/, opens no application, publishes nothing (the preview publish call is replaced by a recorder, so a failure to refuse is
visible as `published: true`). Reports what refuses and, honestly, what does not and why.

VERDICT. The proof judges itself: every required assertion is evaluated by `evaluate()` and the process exit code follows the verdict -- 0 only for PASS, 1 when any required
assertion fails, 2 when required evidence is missing (UNMEASURED, for example the rejected artifact is not on this host). It can never finish green while reporting a failed check.
A stage refusal is recorded as a refusal whichever guard fired (`guard` says which); the rejected-hash ruling is confirmed separately through the live ruling join, never inferred
from whichever guard happened to fire first.

Usage:  python -m tools.af.false_green_proof [--out FILE]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FIX = json.loads((REPO / "tests/fixtures/relay/eye_must_fail_9f03d8ed.json").read_text("utf-8"))
V6_SHA = "1975405668a17c3fb728d964b37653c1b8190f92c7e2c75285a0f7ce0d3f1a56"
V5_SHA = "ac972d4e8739faa4342a5380772bf7d4cf64925d7f021762899de4ab54cb8a1a"
EXPECTED_REGION_EDGES = [("FOCUSED_DIAGNOSTIC_PASS", "REGION_REVIEW_REQUIRED"), ("REGION_REVIEW_REQUIRED", "REGION_ACCEPTED")]
EXPECTED_ASSEMBLY_EDGES = [("REGION_ACCEPTED", "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"), ("COMPLETE_ASSEMBLY_REVIEW_REQUIRED", "VERIFIED_COMPLETE_BASELINE")]


def _find(rel):
    for base in (REPO, *REPO.parents):
        p = base / rel
        if p.exists():
            return p
    return None


# ------------------------------------------------------------------ pieces (pure enough to test on their own)

def classify_stage_refusal(message: str) -> str:
    """Which guard produced a stage refusal. Recorded for the reader; NEVER used to decide whether the stage refused."""
    m = str(message)
    if "REGION_ONLY" in m:
        return "region_only_guard"
    if "preview candidate" in m and "production input" in m:
        return "preview_record_guard"
    if "not an eligible production input" in m or "REJECTED" in m:
        return "ruling_join"
    return "other"


def check_downstream_stages(repo_root, product, sha256, stages) -> dict:
    """Run the real stage authority gate for each downstream stage against a job naming this hash. ANY SystemExit is a refusal; the guard is recorded separately."""
    from tools import lb_qa
    job = {"product": product, "inputs": {"candidate_sha256": sha256}}
    out = {}
    for stage in sorted(stages):
        try:
            lb_qa.require_product_authority(stage, [], repo_root, product, job=job)
            out[stage] = {"refused": False, "guard": None, "message": None}
        except SystemExit as exc:
            msg = str(exc)
            out[stage] = {"refused": True, "guard": classify_stage_refusal(msg), "message": msg[:240]}
    return out


def ruling_join_confirms(repo_root, product, sha256) -> dict:
    """The rejected-hash ruling, read directly through the live ruling join (the same function the stage gates call), independent of which guard fired first."""
    from factory.qa import packet_guard as PG
    reasons = PG.sha_ruling_refusals(repo_root, product, sha256)
    return {"confirmed": any(r.startswith("REJECTED") for r in reasons), "reasons": [r[:200] for r in reasons]}


def preview_ledger_records(repo_root, product, sha256) -> bool:
    """Environment fact worth recording: whether a preview ledger already holds these bytes (it does in the main checkout), which makes the older preview-record guard fire first."""
    try:
        from factory.avatar import livepreview as lp
        return any(str((r.get("identity") or {}).get("candidate_sha256", "")).lower() == sha256.lower() for r in lp.previews(repo_root, product))
    except Exception:
        return False


# ------------------------------------------------------------------ the proof document


def _write_complete_glb(path) -> str:
    """A minimal valid GLB whose node inventory is Relay_Body + Relay_LeftEye + Relay_RightEye (no REGION_ONLY marker). Returns its sha256."""
    import struct
    names = ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"]
    doc = {"asset": {"version": "2.0", "generator": "false_green_proof control"}, "scene": 0, "scenes": [{"nodes": [0, 1, 2]}], "nodes": [{"name": n} for n in names]}
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    data = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js)) + struct.pack("<I4s", len(js), b"JSON") + js
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def build_proof(repo_root=REPO) -> dict:
    sys.path.insert(0, str(REPO))
    from factory.avatar import livepreview as lp
    from factory.iterate import guard as G
    from factory.qa import eye_author as Q, face_assembly as FA, operations as OPS, packet_guard as PG
    proof = {"schema": "af-false-green-proof/2", "candidate_sha256": FIX["candidate_sha256"], "checks": {}}
    glb = _find(FIX["candidate_path_local"])
    run_dir = glb.parent if glb else None
    proof["real_artifact_present"] = bool(glb)
    proof["environment"] = {"repo_root": str(repo_root), "preview_ledger_records_the_candidate": preview_ledger_records(repo_root, "relay", FIX["candidate_sha256"])}

    if glb:
        proof["real_sha256_matches_fixture"] = hashlib.sha256(glb.read_bytes()).hexdigest() == FIX["candidate_sha256"]
        names = FA.glb_node_names(glb)
        problems = FA.assembly_problems(names, baseline=None, operation="BASELINE_CONSTRUCTION")
        proof["checks"]["missing_left_eye"] = {"nodes": names, "problems": problems, "refused": "Relay_LeftEye" in " ".join(problems)}
        proof["checks"]["eligibility_of_the_real_bytes"] = PG.candidate_eligibility(repo_root, "relay", glb)
        proof["checks"]["marker_on_the_original"] = {"read_marker": PG.read_marker(glb),
                                                     "note": "the original 9f03d8ed predates the packet type and carries NO marker; it is refused by the live rulings join, not by a marker"}
        try:
            G.assert_certifiable(str(glb), what="certification input")
            proof["checks"]["certification_guard_on_the_original_path"] = {"refused": False}
        except G.FastLoopRefused as exc:
            proof["checks"]["certification_guard_on_the_original_path"] = {"refused": True, "why": str(exc)[:200]}
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "renamed" / "candidate.glb"
            copy.parent.mkdir()
            copy.write_bytes(glb.read_bytes())
            try:
                G.assert_certifiable(str(copy), what="certification input")
                guard_copy = {"refused": False, "note": "the generic path/marker guard alone cannot see an unmarked copy; the manifest-based consumers (certify, attest, release, generation, human-test, test master), designation, the Unity bridge and every downstream stage join the rulings BY HASH and do"}
            except G.FastLoopRefused as exc:
                guard_copy = {"refused": True, "why": str(exc)[:200]}
            proof["checks"]["copy_outside_builds_dev"] = {"generic_guard": guard_copy, "eligibility": PG.candidate_eligibility(repo_root, "relay", copy)}
        # the preview publisher on the REAL run directory, with publish replaced by a recorder
        from tools import relay_eye_author_preview as pub
        calls = []
        real_publish = pub.lp.publish
        pub.lp.publish = lambda r, ident: calls.append(ident) or {"preview_id": "recorded-not-published", "state": "NOT_PUBLISHED"}
        try:
            pub.main([str(run_dir), "--glb", glb.name])
            proof["checks"]["whole_face_preview_of_the_real_run"] = {"refused": False, "published": bool(calls)}
        except lp.PreviewRefused as exc:
            proof["checks"]["whole_face_preview_of_the_real_run"] = {"refused": True, "published": bool(calls), "why": str(exc)[:240]}
        except Exception as exc:  # any other failure is NOT a refusal
            proof["checks"]["whole_face_preview_of_the_real_run"] = {"refused": False, "error": f"{type(exc).__name__}: {exc}"[:240], "published": bool(calls)}
        finally:
            pub.lp.publish = real_publish
        report = json.loads((run_dir / "eye-author.json").read_text("utf-8"))
        kind = Q.derive_result_kind(report.get("status"), ("right",))
        proof["checks"]["selected_side_success"] = {"report_status_then": report.get("status"), "evaluated_sides": ["right"], "result_kind_now": kind,
                                                    "line_now": Q.overall_line(kind), "is_avatar_readiness": Q.is_avatar_readiness(kind)}

    # independent of the artifact: stage gates, the live ruling join, the rulings table
    proof["checks"]["downstream_stage_gates_by_hash"] = check_downstream_stages(repo_root, "relay", FIX["candidate_sha256"], lp.DOWNSTREAM_STAGES)
    proof["checks"]["ruling_join_confirms_the_rejection"] = ruling_join_confirms(repo_root, "relay", FIX["candidate_sha256"])
    rulings = {}
    for name in ("9b97fde0", "610ff75a", "e243db57", "cceb8b65", "9f03d8ed"):
        sha = json.loads((REPO / f"tests/fixtures/relay/eye_must_fail_{name}.json").read_text("utf-8"))["candidate_sha256"]
        rulings[name] = bool([r for r in PG.sha_ruling_refusals(repo_root, "relay", sha) if r.startswith("REJECTED")])
    rulings["face v5"] = bool(PG.sha_ruling_refusals(repo_root, "relay", V5_SHA))
    rulings["face v6"] = bool(PG.sha_ruling_refusals(repo_root, "relay", V6_SHA))
    proof["checks"]["rejected_hashes_refused_by_live_rulings"] = rulings

    # the bootstrap path: SYNTHETIC control, not Relay evidence
    complete = ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"]
    evidence = {k: True for k in FA.BASELINE_PRECONDITIONS}
    elig = lambda sha: not PG.sha_ruling_refusals(repo_root, "relay", sha)
    ok = FA.baseline_construction_report(complete, evidence=evidence, synthetic_control=True, eligibility=elig, candidate_sha256="b" * 64)
    refused = {}
    for label, sha in (("face v6", V6_SHA), ("9f03d8ed", FIX["candidate_sha256"])):
        r = FA.baseline_construction_report(complete, evidence=evidence, synthetic_control=True, eligibility=elig, candidate_sha256=sha)
        refused[label] = {"ok": r["ok"], "problems": r["problems"][:2]}
    proof["checks"]["synthetic_bootstrap_control"] = {
        "label": "SYNTHETIC CONTROL -- not Relay evidence; creates no Relay baseline; cannot satisfy source fidelity or visual review",
        "reaches": ok.get("state"), "ok": ok["ok"], "satisfies_source_fidelity": ok["satisfies_source_fidelity"], "satisfies_visual_review": ok["satisfies_visual_review"],
        "authority": ok["authority"], "rejected_predecessors_refused": refused}
    proof["checks"]["state_machines"] = {
        "region_allowed": [(a, b) for a in FA.REGION_STATES for b in FA.REGION_STATES if FA.transition_allowed("region", a, b)],
        "assembly_allowed": [(a, b) for a in FA.ASSEMBLY_STATES for b in FA.ASSEMBLY_STATES if FA.transition_allowed("assembly", a, b)]}
    # round 2 (Codex review of 5b8c9d99): the fail-closed gate, run for real (not monkeypatched), and the operations that do not exist
    from tools import relay_eye_author_preview as _pub
    # a READABLE complete-looking candidate (Body + both eyes, no marker) that no live record qualifies: the gate must refuse for want of authority, not because a file is missing
    with tempfile.TemporaryDirectory() as _td:
        cand = Path(_td) / "complete-candidate.glb"
        cand_sha = _write_complete_glb(cand)
        readable = cand.is_file() and hashlib.sha256(cand.read_bytes()).hexdigest() == cand_sha
        try:
            _pub.require_complete_assembly_gate({"kind": "COMPLETE"}, cand)
            gate = {"refused": False, "candidate_readable": readable}
        except lp.PreviewRefused as exc:
            msg = str(exc)
            gate = {"refused": True, "candidate_readable": readable, "refused_for_authority": "not currently a COMPLETE_ASSEMBLY_REVIEW_REQUIRED" in msg and "cannot read" not in msg,
                    "why": msg[:300]}
    real_claim = FA.baseline_construction_report(complete, evidence=evidence, synthetic_control=False, candidate_sha256="b" * 64)
    proof["checks"]["complete_preview_gate_is_fail_closed"] = gate
    proof["checks"]["non_synthetic_completion_claim"] = {"ok": real_claim["ok"], "state": real_claim.get("state"), "producer_available": real_claim["producer_available"],
                                                        "problems": real_claim["problems"][-1:]}
    proof["unavailable_operations"] = OPS.describe()
    from factory.qa import face_records as FR
    try:                                          # derived live from the real chronicle, never asserted
        live = FR.current_baseline(REPO, "relay")
        proof["real_relay_verified_baseline"] = live["sha256"] if live else "NONE"
    except Exception as exc:
        proof["real_relay_verified_baseline"] = f"UNRESOLVED: {exc}"
    return proof


# ------------------------------------------------------------------ the verdict

#: (id, needs the real rejected artifact on this host, predicate over the proof document, description)
ASSERTIONS = [
    ("real_bytes_match_the_fixture", True, lambda p: p.get("real_sha256_matches_fixture") is True, "the artifact on this host IS the rejected candidate"),
    ("missing_left_eye_refused", True, lambda p: p["checks"]["missing_left_eye"]["refused"] is True, "the assembly inventory refuses the missing Relay_LeftEye"),
    ("real_bytes_ineligible", True, lambda p: p["checks"]["eligibility_of_the_real_bytes"]["eligible"] is False, "the real bytes are ineligible through the live rulings"),
    ("certification_guard_refuses_the_original_path", True, lambda p: p["checks"]["certification_guard_on_the_original_path"]["refused"] is True, "the certification guard refuses the original path"),
    ("an_unmarked_copy_is_ineligible", True, lambda p: p["checks"]["copy_outside_builds_dev"]["eligibility"]["eligible"] is False, "identical bytes copied elsewhere stay ineligible"),
    ("whole_face_preview_refused_and_not_published", True,
     lambda p: p["checks"]["whole_face_preview_of_the_real_run"]["refused"] is True and p["checks"]["whole_face_preview_of_the_real_run"]["published"] is False,
     "the real run directory is refused as a whole face and nothing is published"),
    ("selected_side_success_is_focused_not_readiness", True,
     lambda p: str(p["checks"]["selected_side_success"]["result_kind_now"]).startswith("FOCUSED_DIAGNOSTIC") and p["checks"]["selected_side_success"]["is_avatar_readiness"] is False,
     "a one-sided PASS is a focused diagnostic and never avatar readiness"),
    ("every_downstream_stage_refuses_the_rejected_hash", False,
     lambda p: bool(p["checks"]["downstream_stage_gates_by_hash"]) and all(s["refused"] is True for s in p["checks"]["downstream_stage_gates_by_hash"].values()),
     "every downstream stage refuses the rejected hash (any guard)"),
    ("ruling_join_independently_confirms_the_rejection", False, lambda p: p["checks"]["ruling_join_confirms_the_rejection"]["confirmed"] is True,
     "the live ruling join rejects the hash by itself, whichever stage guard fired first"),
    ("every_rejected_hash_is_ruled", False, lambda p: bool(p["checks"]["rejected_hashes_refused_by_live_rulings"]) and all(p["checks"]["rejected_hashes_refused_by_live_rulings"].values()),
     "all five rejected eye candidates and face v5/v6 are refused by hash"),
    ("synthetic_control_reaches_review_state_without_authority", False,
     lambda p: p["checks"]["synthetic_bootstrap_control"]["reaches"] == "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"
     and p["checks"]["synthetic_bootstrap_control"]["authority"] == {"current": False, "certified": False, "promoted": False}
     and p["checks"]["synthetic_bootstrap_control"]["satisfies_source_fidelity"] is False and p["checks"]["synthetic_bootstrap_control"]["satisfies_visual_review"] is False,
     "the labelled synthetic control reaches the review state with no authority and satisfies neither fidelity nor visual review"),
    ("rejected_predecessors_refused_by_the_bootstrap", False,
     lambda p: all(v["ok"] is False for v in p["checks"]["synthetic_bootstrap_control"]["rejected_predecessors_refused"].values()) and bool(p["checks"]["synthetic_bootstrap_control"]["rejected_predecessors_refused"]),
     "face v6 and 9f03d8ed are refused as bootstrap inputs"),
    ("state_machines_have_exactly_the_approved_edges", False,
     lambda p: [tuple(e) for e in p["checks"]["state_machines"]["region_allowed"]] == EXPECTED_REGION_EDGES
     and [tuple(e) for e in p["checks"]["state_machines"]["assembly_allowed"]] == EXPECTED_ASSEMBLY_EDGES, "only the approved region and assembly edges exist"),
    ("complete_preview_gate_is_fail_closed", False,
     lambda p: p["checks"]["complete_preview_gate_is_fail_closed"]["refused"] is True and p["checks"]["complete_preview_gate_is_fail_closed"].get("candidate_readable") is True
     and p["checks"]["complete_preview_gate_is_fail_closed"].get("refused_for_authority") is True,
     "the real complete-preview gate refuses a READABLE complete candidate because no live record gives it authority (not because a file is missing)"),
    ("non_synthetic_completion_claim_is_refused", False,
     lambda p: p["checks"]["non_synthetic_completion_claim"]["ok"] is False and p["checks"]["non_synthetic_completion_claim"]["producer_available"] is False,
     "no producer exists, so a non-synthetic completion claim is refused"),
    ("no_real_verified_baseline_exists", False, lambda p: p.get("real_relay_verified_baseline") == "NONE", "the real Relay verified baseline is NONE"),
]


def evaluate(proof: dict) -> dict:
    """The proof's own verdict. PASS only if every required assertion holds. FAIL if any assertion that could be evaluated fails. UNMEASURED if an assertion needs evidence
    the proof does not have (never PASS by omission). A missing key counts as a failed assertion, not a skipped one."""
    present = bool(proof.get("real_artifact_present"))
    rows, failed, unmeasured = [], [], []
    for aid, needs_artifact, pred, desc in ASSERTIONS:
        if needs_artifact and not present:
            rows.append({"id": aid, "ok": None, "detail": "UNMEASURED: the rejected artifact is not on this host"})
            unmeasured.append(aid)
            continue
        try:
            ok = bool(pred(proof))
            detail = desc
        except (KeyError, TypeError, IndexError, AttributeError) as exc:
            ok, detail = False, f"{desc} -- evidence missing or malformed ({type(exc).__name__}: {exc})"
        rows.append({"id": aid, "ok": ok, "detail": detail})
        if not ok:
            failed.append(aid)
    verdict = "FAIL" if failed else ("UNMEASURED" if unmeasured else "PASS")
    return {"verdict": verdict, "failed": failed, "unmeasured": unmeasured, "assertions": rows}


EXIT_CODES = {"PASS": 0, "FAIL": 1, "UNMEASURED": 2}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    proof = build_proof()
    proof["verdict"] = evaluate(proof)
    text = json.dumps(proof, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    v = proof["verdict"]
    print(f"PROOF VERDICT: {v['verdict']} ({len(v['assertions'])} assertions, failed: {v['failed'] or 'none'}, unmeasured: {v['unmeasured'] or 'none'})", file=sys.stderr)
    return EXIT_CODES[v["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
