"""geom3 hand-geometry candidates: static contract of the scripts, and (when the local
candidate reports exist) their freeze proofs.

The scripts need Blender and write into builds/ (gitignored), so this module never runs
them.  It pins what can be checked from the files alone:

  * every geom3 candidate script writes its stage report on the line after the save, marks
    the candidate UNAPPROVED, and refuses to save when the freeze proof fails;
  * the freeze proof compares bones bit-for-bit and vertices/weights/shape keys/UVs outside
    the touched set;
  * a present report never claims a violation, a moved bone, a changed weight outside the
    touched set, or an approval.
"""
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
HAND = REPO / "blender_scripts" / "authoring" / "hand"
LANES = REPO / "builds" / "_work" / "arm-v4-lanes" / "hand-geom"
CANDIDATE_SCRIPTS = ("geom3_a_smooth.py", "geom3_b_hypothenar.py", "geom3_c_middleknuckle.py")
REPORTS = {
    "A": LANES / "g3a-smooth" / "run3" / "report.json",
    "B": LANES / "g3b-hypothenar" / "run7" / "report.json",
    "C": LANES / "g3c-middleknuckle" / "run18" / "report.json",
}


@pytest.mark.parametrize("name", CANDIDATE_SCRIPTS)
def test_candidate_scripts_commit_through_the_frozen_set_proof(name):
    text = (HAND / name).read_text(encoding="utf-8")
    assert "G.commit_candidate(" in text
    assert "sys.exit(3)" in text            # a failed proof is a failed run
    assert "git " not in text.lower().replace("digit", "")  # the lead commits, never a lane


def test_commit_candidate_orders_proof_before_save_and_report_after_save():
    lib = (HAND / "geom3_lib.py").read_text(encoding="utf-8")
    body = lib[lib.index("def commit_candidate("):lib.index("def measure_summary(")]
    assert body.index("freeze_proof(") < body.index("save_as_mainfile(") < body.index("write_stage_report(")
    assert "if bad:\n        return report, bad" in body      # nothing saved when the proof fails
    assert '"approval": "UNAPPROVED_DIAGNOSTIC_CANDIDATE"' in body
    assert '"kind": "hand_geometry_candidate"' in body
    assert "shift_all_keys" in lib and "set_coords" in lib     # shape keys travel with their vertices


def test_freeze_proof_checks_every_frozen_field():
    lib = (HAND / "geom3_lib.py").read_text(encoding="utf-8")
    proof = lib[lib.index("def freeze_proof("):lib.index("def shift_all_keys(")]
    for needle in ('"coords_moved_outside_touched"', '"shape_keys_all_ok"', '"weights_changed_outside_touched"',
                   '"uv_identical"', "bones not bit-identical", '"poly_material"', '"topology"', '"vertex_groups"'):
        assert needle in proof, needle


def test_geom3_files_are_lf_only():
    for p in list(HAND.glob("geom3_*.py")):
        assert b"\r\n" not in p.read_bytes(), p.name


@pytest.mark.parametrize("key", sorted(REPORTS))
def test_present_candidate_report_is_clean_and_unapproved(key):
    path = REPORTS[key]
    if not path.is_file():
        pytest.skip("local candidate report not present: %s" % path)
    r = json.loads(path.read_text(encoding="utf-8"))
    assert r["violations"] == []
    proof = r["freeze_proof"]
    assert proof["objects_added"] == [] and proof["objects_removed"] == []
    body = proof["per_object"]["Beeruz_Body"]
    assert body["coords_moved_outside_touched"] == 0 and body["coords_outside_hash_identical"] is True
    assert body["weights_changed_outside_touched"] == 0
    assert body["shape_keys_all_ok"] is True and body["basis_matches_coordinates_mm"] == 0.0
    assert all(body["uv_identical"].values())
    arm = proof["per_object"]["Beeruz_Armature"]
    assert arm["bones_not_identical"] == [] and arm["bones_bit_identical"] == arm["bones_total"]
    assert arm["max_head_tail_diff_m"] == 0.0 and arm["max_matrix_local_diff"] == 0.0
    for obj, rec in proof["per_object"].items():
        if obj not in ("Beeruz_Body", "Beeruz_Armature"):
            assert rec.get("coords_moved_total", 0) == 0, obj
    stage = Path(r["stage_report"])
    sr = json.loads(stage.read_text(encoding="utf-8"))
    assert sr["approval"] == "UNAPPROVED_DIAGNOSTIC_CANDIDATE" and sr["kind"] == "hand_geometry_candidate"
    assert re.fullmatch(r"[0-9a-f]{64}", sr["output"]["sha256"])
    assert sr["output"]["sha256"] == r["output_sha256"]


def test_present_reports_state_no_new_crossing_in_the_battery():
    for key in ("A", "C"):
        path = REPORTS[key]
        if not path.is_file():
            pytest.skip("local candidate report not present")
        r = json.loads(path.read_text(encoding="utf-8"))
        for pose, after in r["after"]["battery"].items():
            before = r["before"]["battery"][pose]
            assert after["pairs"] <= before["pairs"], (key, pose)


def test_refined_candidates_respect_their_edge_bounds():
    for key, (lo, hi) in (("B", (0.85, 1.25)), ("C", (0.85, 1.15))):
        path = REPORTS[key]
        if not path.is_file():
            pytest.skip("local candidate report not present")
        r = json.loads(path.read_text(encoding="utf-8"))
        rng = r["params"]["edge_ratio_range_touched"]
        assert rng[0] >= lo - 1e-3 and rng[1] <= hi + 1e-3, (key, rng)
        assert r["params"]["edge_bound"] == [lo, hi]


def test_c_touches_only_the_middle_proximal_segment_and_does_not_worsen_middle90_area():
    path = REPORTS["C"]
    if not path.is_file():
        pytest.skip("local candidate report not present")
    r = json.loads(path.read_text(encoding="utf-8"))
    seg = r["params"]["touched_by_segment"]
    assert seg["Intermediate"] == 0 and seg["Distal"] == 0 and seg["Proximal"] == r["touched_vertices"]
    assert r["after"]["battery"]["middle90"]["min_area_ratio"] >= r["before"]["battery"]["middle90"]["min_area_ratio"]
    assert r["params"]["middle_pairs_after"] < r["params"]["middle_pairs_before"]
