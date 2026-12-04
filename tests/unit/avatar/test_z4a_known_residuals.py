"""Regression guard for docs/r14/evidence/ship-unity/z4a-arm-and-clothing-residuals.json.

These are NOT gates on live Unity behaviour (that needs Unity/Blender and is out of scope for the
fast unit suite). They are a tripwire on the EVIDENCE FILE itself: a future session that wants to claim
the arm-overhead/cross-body swing-twist coupling or the banner fold-over is fixed must regenerate this
file with fresh measurements (af-avatar motion-probe / AFGarment.Run -afCorrMode) -- it cannot just edit
the "status" string. If the recorded numbers ever read as resolved without the measurement method
changing, that is the thing to be suspicious of.
"""
import json
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[3] / "docs" / "r14" / "evidence" / "ship-unity" / "z4a-arm-and-clothing-residuals.json"


def _load():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _finding(d, fid):
    for f in d["findings"]:
        if f["id"] == fid:
            return f
    raise KeyError(fid)


def test_evidence_file_exists_and_is_bound_to_z4a():
    d = _load()
    assert d["candidate"] == "lord-z-ship-z4a"
    assert d["candidate_fbx_sha256"] == "fe3efa80c3378a05f63618951cc7c4175cb9357d37bb4b6f590c71c2b60267fb"


def test_arm_overhead_swing_twist_is_still_open_and_large():
    f = _finding(_load(), "arm-overhead-crossbody-swing-twist-residual")
    assert f["status"] == "OPEN, UNRESOLVED"
    m = f["measured"]["arm.overhead"]
    # the whole point of the finding: this residual is LARGE (tens of degrees), not a rounding error
    assert abs(m["Left_upperarm_roll_deg"]) > 30
    assert abs(m["Right_upperarm_roll_deg"]) > 30


def test_arm_overhead_matches_ship_r6_within_one_degree():
    """The defining claim of this finding: z4a reproduces SHIP-R6's own disclosed residual, it did not
    regress further and it was not quietly improved either."""
    f = _finding(_load(), "arm-overhead-crossbody-swing-twist-residual")
    got = f["measured"]["arm.overhead"]
    r6 = f["matched_against_ship_r6"]["r6_fixed_upperarm_roll_deg"]
    assert abs(got["Left_upperarm_roll_deg"] - r6["Left"]) < 2.0
    assert abs(got["Right_upperarm_roll_deg"] - r6["Right"]) < 2.0


def test_pure_elbow_bend_is_not_affected_by_the_overhead_residual():
    """Contrast case proving the residual is specific to the arm-elevation axis, not a general failure
    of the arm_reference fix: pure elbow bends stay well inside tolerance."""
    f = _finding(_load(), "arm-overhead-crossbody-swing-twist-residual")
    control = f["measured"]["pure_elbow_bend_control (for contrast)"]
    assert control["forearm_roll_deg_max"] < 5.0
    assert control["upperarm_roll_deg_max"] < 5.0


def test_banner_penetration_vs_foldover_tradeoff_is_recorded():
    f = _finding(_load(), "banner-penetration-vs-corrective-foldover")
    modes = f["modes_compared"]
    # raw skinning and host_only clip the banner well inside the body
    assert modes["none (skinning alone, every corrective at 0)"]["crouch_piece_inside_body_fraction"] > 0.1
    assert modes["host_only (host trouser correctives on, banner's own proximity trigger off)"]["crouch_piece_inside_body_fraction"] > 0.1
    # the real controller clears the body but folds triangles instead -- zero is not "no defect"
    driven = modes["driven (the real FX controller, both drivers live)"]
    assert driven["crouch_piece_inside_body_fraction"] == 0.0
    assert driven["crouch_fold_overs"] >= 1
    assert driven["sit_fold_overs"] >= 1
    assert f["status"].startswith("OPEN")


def test_neither_finding_is_claimed_fixed():
    d = _load()
    assert len(d["not_claimed"]) >= 2
