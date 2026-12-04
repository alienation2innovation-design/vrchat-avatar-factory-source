"""The 9f03d8ed false green as must-fail regressions (Lead, A1 -- written BEFORE any repair; see docs/afgen/relay-false-green/interfaces.md).

9f03d8ed printed OVERALL PASS and exported a whole-face GLB with no Relay_LeftEye; the preview showed it as a face; the viewer compared a
.blend hash with the candidate .glb hash; no appearance gate refused the faceted face, the oversized liner or the broad Blink-100 field.
Exact evidence: tests/fixtures/relay/eye_must_fail_9f03d8ed.json and docs/afgen/relay-eye-reject-9f03d8ed/.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from tests.unit.chronicle.region_glb import NODES_9F03D8ED, NODES_COMPLETE, REGION_MARKER, make_glb

REPO = Path(__file__).resolve().parents[3]
FIX = json.loads((REPO / "tests/fixtures/relay/eye_must_fail_9f03d8ed.json").read_text("utf-8"))
REPORT = REPO / "docs/afgen/relay-eye-reject-9f03d8ed/eye-author.json"


# ------------------------------------------------------------------ the evidence itself (guards the fixture, passes today)

def test_fixture_binds_the_rejected_candidate_and_every_defect_class():
    assert len(FIX["candidate_sha256"]) == 64 and FIX["candidate_sha256"].startswith("9f03d8ed")
    assert FIX["disposition"] == "REJECTED_FALSE_GREEN"
    assert {m["class"] for m in FIX["must_fail"]} >= {
        "missing_relay_lefteye", "selected_side_success_as_overall_pass", "incomplete_artifact_opened_as_whole_face",
        "faceted_broken_face_vs_source", "oversized_irregular_upper_liner_band", "broad_black_blink100_field",
        "invalid_blend_vs_glb_identity_comparison", "stale_on_changed_candidate_bytes"}
    assert FIX["glb_nodes_observed"] == NODES_9F03D8ED
    assert (REPO / FIX["evidence"]).is_file() and REPORT.is_file()


def test_the_unrepaired_report_really_says_pass_for_a_one_sided_run():
    """What the pipeline reported for 9f03d8ed: status PASS with the left eye NOT_EVALUATED -- the false green this change removes."""
    rep = json.loads(REPORT.read_text("utf-8"))
    assert rep["status"] == "PASS" and rep["eyes"]["left"]["status"] == "NOT_EVALUATED"


# ------------------------------------------------------------------ 1. missing Relay_LeftEye is detected

def test_missing_left_eye_is_detected_from_the_glb(tmp_path):
    from factory.qa import face_assembly as FA
    p = tmp_path / "relay-eye-author.glb"
    make_glb(p, NODES_9F03D8ED)
    names = FA.glb_node_names(p)
    assert names == NODES_9F03D8ED
    problems = FA.assembly_problems(names, baseline=None, operation="BASELINE_CONSTRUCTION")
    assert any("Relay_LeftEye" in x for x in problems)


def test_a_complete_node_set_has_no_inventory_problem_in_baseline_construction(tmp_path):
    from factory.qa import face_assembly as FA
    assert not [x for x in FA.assembly_problems(NODES_COMPLETE, baseline=None, operation="BASELINE_CONSTRUCTION")
                if "Relay_" in x]


def test_normal_assembly_without_a_verified_baseline_is_refused():
    from factory.qa import face_assembly as FA
    problems = FA.assembly_problems(NODES_COMPLETE, baseline=None, operation="NORMAL_COMPLETE_ASSEMBLY")
    assert any("baseline" in x for x in problems)


def test_the_real_9f03d8ed_glb_when_present_has_no_left_eye():
    """Evidence on the actual bytes when this host holds them (builds/ is local state)."""
    from factory.qa import face_assembly as FA
    import hashlib
    cand = None
    for base in (REPO, *REPO.parents):
        p = base / FIX["candidate_path_local"]
        if p.is_file():
            cand = p
            break
    if cand is None:
        pytest.skip("rejected candidate not on this host (builds/ is local)")
    assert hashlib.sha256(cand.read_bytes()).hexdigest() == FIX["candidate_sha256"]
    assert "Relay_LeftEye" not in FA.glb_node_names(cand)


# ------------------------------------------------------------------ 2/3. one evaluated side is not overall PASS

def test_a_selected_side_success_is_a_focused_diagnostic_not_pass():
    from factory.qa import eye_author as Q
    assert Q.derive_run_status({"right": "PASS", "left": "NOT_EVALUATED"}, ("right",), [], ()) == "PASS"  # full-run semantics are unchanged
    assert Q.derive_result_kind("PASS", ("right",)) == "FOCUSED_DIAGNOSTIC_PASS"
    assert Q.derive_result_kind("FAIL", ("right",)) == "FOCUSED_DIAGNOSTIC_FAIL"
    assert Q.derive_result_kind("PASS", ("left", "right")) == "PASS"
    assert Q.derive_result_kind("PASS", ("left",)) == "FOCUSED_DIAGNOSTIC_PASS"


def test_a_focused_result_never_prints_overall_pass():
    from factory.qa import eye_author as Q
    for kind in ("FOCUSED_DIAGNOSTIC_PASS", "FOCUSED_DIAGNOSTIC_FAIL"):
        line = Q.overall_line(kind)
        assert "OVERALL PASS" not in line and "REGION_ONLY" in line
    assert Q.overall_line("PASS").startswith("OVERALL PASS")


def test_a_focused_result_is_never_avatar_readiness():
    from factory.qa import eye_author as Q
    assert Q.is_avatar_readiness("PASS") is True
    assert not any(Q.is_avatar_readiness(k) for k in ("FOCUSED_DIAGNOSTIC_PASS", "FOCUSED_DIAGNOSTIC_FAIL", "FAIL"))


def test_the_cli_prints_the_typed_result_not_the_raw_status():
    src = (REPO / "tools/relay_eye_author.py").read_text("utf-8")
    assert not re.search(r'print\(\s*"OVERALL"\s*,\s*report\["status"\]', src), \
        "tools/relay_eye_author.py still prints the raw report status as OVERALL"
    assert "overall_line" in src


# ------------------------------------------------------------------ 4. an incomplete artifact cannot open as a whole face

def _eye_author_dir(tmp_path, nodes, marker=None, monkeypatch=None):
    """A run directory, plus a stand-in Meshy source so `identity()` cannot refuse for a missing source file (builds/ is local state)."""
    out = tmp_path / "eye-author-run"
    out.mkdir()
    glb = out / "relay-eye-author.glb"
    make_glb(glb, nodes, marker=marker)
    eye = lambda s: {"pivot": [s * .03, .82, .03], "forward": [0, 0, 1], "up": [0, 1, 0],
                     "opening_centre": [s * .036, .82, .045], "axis": [s * 1.0, 0, 0],
                     "look_limits_deg": {"up": 15, "down": 10, "inward": 20, "outward": 20}}
    (out / "eye-author-views.json").write_text(json.dumps({"eyes": {"left": eye(1), "right": eye(-1)}}), encoding="utf-8")
    repo = tmp_path / "repo"
    reg = repo / ".local/relay-normal-surface-20261004T020643Z"
    reg.mkdir(parents=True)
    ident = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    (reg / "body-point.json").write_text(json.dumps({"acceptance": {"normal_surface": {"target_to_source_gltf": ident}}}), encoding="utf-8")
    if monkeypatch is not None:
        from tools import relay_eye_author_preview as pub
        src = tmp_path / "meshy-source.glb"
        monkeypatch.setattr(pub, "SOURCE", src)
        monkeypatch.setattr(pub, "SOURCE_SHA", make_glb(src, ["Meshy_Source"]))
    return out, repo


def test_an_incomplete_assembly_is_refused_before_it_is_published_as_a_face(tmp_path, monkeypatch):
    from factory.avatar import livepreview as lp
    from tools import relay_eye_author_preview as pub
    out, repo = _eye_author_dir(tmp_path, NODES_9F03D8ED, monkeypatch=monkeypatch)
    calls = []
    monkeypatch.setattr(pub, "REPO", repo)
    monkeypatch.setattr(pub.lp, "publish", lambda r, ident: calls.append(ident) or {"preview_id": "pv-test", "state": "CURRENT"})
    with pytest.raises(lp.PreviewRefused):
        pub.main([str(out), "--glb", "relay-eye-author.glb"])
    assert calls == [], "an incomplete assembly was published (9f03d8ed)"


def test_a_region_packet_never_opens_a_complete_face_region(tmp_path, monkeypatch):
    """A REGION_ONLY packet may open, but only as a labelled focused diagnostic with no 'Authored face' region."""
    from tools import relay_eye_author_preview as pub
    out, repo = _eye_author_dir(tmp_path, ["Relay_RightEye"], marker=REGION_MARKER, monkeypatch=monkeypatch)
    calls = []
    monkeypatch.setattr(pub, "REPO", repo)
    monkeypatch.setattr(pub.lp, "publish", lambda r, ident: calls.append(ident) or {"preview_id": "pv-test", "state": "CURRENT"})
    assert pub.main([str(out), "--glb", "relay-eye-author.glb", "--only-side", "right"]) == 0
    ident = calls[0]
    assert not any(r["name"] == "Authored face" for r in ident["region"])
    assert ident.get("incomplete_assembly")


# ------------------------------------------------------------------ 5. appearance: faceted face, oversized liner, broad Blink-100 field

def _sphere_normals(n=2000, seed=3):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_faceted_shading_against_the_source_is_rejected_and_smooth_shading_passes():
    from factory.qa import face_fidelity as FF
    src = _sphere_normals()
    smooth = src + np.random.default_rng(4).normal(scale=0.01, size=src.shape)
    smooth /= np.linalg.norm(smooth, axis=1, keepdims=True)
    q = np.round(src * 2.0) / 2.0  # flat-shaded: coarse quantised facet normals
    q[np.linalg.norm(q, axis=1) == 0] = (1.0, 0.0, 0.0)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    assert FF.shading_continuity(smooth, src, max_p99_deg=8.0)["ok"] is True
    bad = FF.shading_continuity(q, src, max_p99_deg=8.0)
    assert bad["ok"] is False and bad["p99_deg"] > 8.0


def test_a_draft_contract_refuses_operational_use(tmp_path):
    from factory.qa import face_fidelity as FF
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"schema": "af-visual-identity/1", "status": "DRAFT_UNMEASURED", "operational_use": "REFUSED"}), encoding="utf-8")
    assert FF.load_contract(p)["status"] == "DRAFT_UNMEASURED"
    with pytest.raises(FF.ContractDraftRefused):
        FF.load_contract(p, operational=True)


def _disc(h=64, w=96, rx=40, ry=10, jag=0, seed=0, cy=32):
    yy, xx = np.mgrid[0:h, 0:w]
    r = ((xx - w / 2) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
    if jag:
        rng = np.random.default_rng(seed)
        r = r ^ (rng.random((h, w)) < jag) & (np.roll(r, 1, 0) | np.roll(r, -1, 0))
    return r


def test_contour_comparison_rejects_an_oversized_irregular_band_and_accepts_a_matching_one():
    from factory.qa import face_fidelity as FF
    src = _disc()
    same = FF.contour_comparison(_disc(), src)
    assert same["iou"] > 0.99 and abs(same["area_ratio"] - 1.0) < 0.02
    big = FF.contour_comparison(_disc(rx=44, ry=18), src)
    assert big["area_ratio"] > 1.4 and big["iou"] < 0.75
    ragged = FF.contour_comparison(_disc(jag=0.5, seed=1), src)
    assert ragged["boundary_roughness"] > same["boundary_roughness"] * 3


def test_the_9f03d8ed_report_alone_cannot_pass_the_eye_region_verdict():
    """The aggregate scalar rows all passed in 9f03d8ed; without full-mask evidence the verdict is UNMEASURED, never PASS."""
    from factory.qa import face_fidelity as FF
    rep = json.loads(REPORT.read_text("utf-8"))
    out = FF.eye_region_verdict(rep["eyes"]["right"], {"status": "DRAFT_UNMEASURED"})
    assert out["verdict"] == "UNMEASURED"
    assert {"upper_band_mask", "blink100_mask"} <= set(out["missing"])


# ------------------------------------------------------------------ 6. the invalid .blend-versus-.glb identity comparison

def test_the_viewer_does_not_compare_blend_bytes_with_the_glb_hash():
    src = (REPO / "blender_scripts/qa/live_preview_view.py").read_text("utf-8")
    assert not re.search(r'_sha\(bpy\.data\.filepath\)\s*==\s*IDENT\.get\("candidate_sha256"\)', src), \
        "viewer still compares the saved .blend hash with the candidate .glb hash"
    assert "imported_matches_bound_candidate" in src and "candidate_file_sha256_at_import" in src


# ------------------------------------------------------------------ 7. changed candidate bytes make the preview stale (existing behaviour kept)

def test_changed_candidate_bytes_make_a_current_preview_stale_not_current(tmp_path):
    from factory.avatar import livepreview as lp
    cand = tmp_path / "relay-eye-author.glb"
    sha = make_glb(cand, NODES_9F03D8ED)
    rec = {"identity": {"candidate_path": str(cand), "candidate_sha256": sha, "kind": "DIAGNOSTIC"}, "events": []}
    assert lp.candidate_drift(rec) is False
    make_glb(cand, NODES_COMPLETE)  # the bytes change under the bound sha
    assert lp.candidate_drift(rec) is True


# ------------------------------------------------------------------ the two state machines (exact edges)

REGION_EDGES = {("FOCUSED_DIAGNOSTIC_PASS", "REGION_REVIEW_REQUIRED"), ("REGION_REVIEW_REQUIRED", "REGION_ACCEPTED")}
ASSEMBLY_EDGES = {("REGION_ACCEPTED", "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"),
                  ("COMPLETE_ASSEMBLY_REVIEW_REQUIRED", "VERIFIED_COMPLETE_BASELINE")}


@pytest.mark.parametrize("machine,edges", [("region", REGION_EDGES), ("assembly", ASSEMBLY_EDGES)])
def test_only_the_approved_transitions_exist(machine, edges):
    from factory.qa import face_assembly as FA
    states = sorted(FA.REGION_STATES if machine == "region" else FA.ASSEMBLY_STATES)
    for a in states:
        for b in states:
            assert FA.transition_allowed(machine, a, b) is ((a, b) in edges), (machine, a, b)


def test_a_technical_diagnostic_pass_can_never_jump_to_region_accepted():
    from factory.qa import face_assembly as FA
    assert FA.transition_allowed("region", "FOCUSED_DIAGNOSTIC_PASS", "REGION_ACCEPTED") is False
    assert FA.transition_allowed("region", "FOCUSED_DIAGNOSTIC_FAIL", "REGION_REVIEW_REQUIRED") is False
    assert FA.transition_allowed("assembly", "COMPLETE_ASSEMBLY_REVIEW_REQUIRED", "REGION_ACCEPTED") is False
