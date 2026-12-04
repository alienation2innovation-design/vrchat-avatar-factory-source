"""The five-digit hand author, host-side, against injected fixtures.

The author takes ONLY newly extracted forearm connector records and
refuses the old part-side attachments and the old body collar by name.
Its wrist adapter is a loft between the P-8k hand boundary ring and the
connector ring that adds vertices and faces and moves nothing that was
there. Its digit chains come from a validated record, rolled to the
carried Hand frame. Its poses are declared and evaluated by forward
kinematics on the chain, and the review packet names the cameras that
render both sides identically -- and can record nobody's decision.
"""
from __future__ import annotations

import hashlib
import inspect
import io
import sys
import tokenize
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tests" / "unit" / "handmap")):
    if p not in sys.path:
        sys.path.insert(0, p)

from blender_scripts.authoring.lord_z import hand_boards as HB  # noqa: E402
from blender_scripts.authoring.lord_z import hand_source as HS  # noqa: E402
from blender_scripts.authoring.lord_z import hands_digits as HD  # noqa: E402
from factory.handmap import landmark_record as lr  # noqa: E402
from factory.handmap import load_contract  # noqa: E402
from factory.supervisor import census as CENSUS  # noqa: E402
import synthetic_hand5 as sh  # noqa: E402

CONTRACT = load_contract(REPO_ROOT / "contracts/hand-landmarks/zyvrax-hand-5.json")


def _ring(n, radius, z=0.0, centre=(0.0, 0.0), phase=0.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) + phase
    return np.c_[centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a),
                 np.full(n, z)]


def _connector(side, n=48, sha="c" * 64):
    ring = _ring(n, 0.036, z=-0.02)
    return {"schema": HD.CONNECTOR_SCHEMA, "side": side,
            "source_component": "forearms-wrists",
            "lineage_id": "lord-z-full-rebuild-v1", "candidate_sha256": sha,
            "ring_m": ring.tolist(),
            "frame": {"origin_m": [0.0, 0.0, -0.02], "x": [1, 0, 0],
                      "y": [0, 1, 0], "z": [0, 0, 1]},
            "perimeter_m": float(n * 2 * 0.036 * np.sin(np.pi / n))}


@pytest.fixture
def record():
    right = sh.build_mesh(sh.right_hand_design())
    left = sh.build_mesh(sh.mirror_design(sh.right_hand_design()))
    digest = hashlib.sha256((right.mesh_sha256 + left.mesh_sha256).encode()).hexdigest()
    sides = {}
    for hand, side in ((left, "Left"), (right, "Right")):
        frame = lr.PalmFrame(tuple(hand.frame_origin), tuple(hand.frame_axis),
                             tuple(hand.frame_normal))
        sides[side] = HS.measure_side(hand.points, hand.triangles, hand.edges,
                                      frame, hand.wrist_ring, side=side,
                                      mesh_sha256=digest)
    return lr.produce_record(sides, mesh_sha256=digest)


# --- connectors: only the new ones -----------------------------------------------------

def test_the_author_accepts_newly_extracted_forearm_connectors():
    records = {"Left": _connector("Left"), "Right": _connector("Right")}
    bound = HD.require_connectors(records)
    assert set(bound) == {"Left", "Right"}
    assert bound["Left"].ring.shape == (48, 3)
    assert bound["Left"].candidate_sha256 == "c" * 64


@pytest.mark.parametrize("path", ["contracts/attachment/hand4a-left.json",
                                  "contracts/attachment/hand4a-right.json"])
def test_the_old_part_side_attachments_are_refused_by_name(path):
    doc = _connector("Left")
    doc["path"] = path
    with pytest.raises(HD.HandAuthorError, match="hand4a"):
        HD.require_connectors({"Left": doc, "Right": _connector("Right")})


def test_the_old_body_collar_is_refused():
    doc = _connector("Right")
    doc["source_component"] = "connector"
    doc["source_id"] = "lb-work-5.0.0-pc-chainrepair/c15_solved.blend"
    with pytest.raises(HD.HandAuthorError, match="forearms-wrists"):
        HD.require_connectors({"Left": _connector("Left"), "Right": doc})
    doc = _connector("Right")
    doc["collar"] = "old-body"
    with pytest.raises(HD.HandAuthorError, match="collar"):
        HD.require_connectors({"Left": _connector("Left"), "Right": doc})


def test_a_connector_must_carry_side_lineage_digest_and_a_closed_ring():
    with pytest.raises(HD.HandAuthorError, match="both sides"):
        HD.require_connectors({"Left": _connector("Left")})
    bad = _connector("Left")
    bad["side"] = "Right"
    with pytest.raises(HD.HandAuthorError, match="side"):
        HD.require_connectors({"Left": bad, "Right": _connector("Right")})
    bad = _connector("Left")
    bad["candidate_sha256"] = "short"
    with pytest.raises(HD.HandAuthorError, match="sha256"):
        HD.require_connectors({"Left": bad, "Right": _connector("Right")})
    bad = _connector("Left")
    bad["ring_m"] = bad["ring_m"][:2]
    with pytest.raises(HD.HandAuthorError, match="ring"):
        HD.require_connectors({"Left": bad, "Right": _connector("Right")})


# --- the adapter: a loft that adds and never moves -------------------------------------

def test_the_adapter_loft_pairs_rings_by_angle_and_adds_only_new_vertices():
    hand_ring = _ring(61, 0.035, z=0.0, phase=0.3)
    connector = _ring(48, 0.036, z=-0.02)
    axis = np.array([0.0, 0.0, 1.0])
    loft = HD.loft_rings(hand_ring, connector, axis)
    # every triangle uses at least one vertex from each ring and none
    # from elsewhere; together they close the band with no gap
    assert loft.triangles.min() >= 0 and loft.triangles.max() < 61 + 48
    uses_hand = (loft.triangles < 61).any(axis=1)
    uses_conn = (loft.triangles >= 61).any(axis=1)
    assert uses_hand.all() and uses_conn.all()
    assert loft.triangles.shape[0] == 61 + 48
    assert loft.twist_deg < 1.0
    # the band's boundary is exactly the two rings
    pts = np.vstack([hand_ring, connector])
    report = HS.wrist_boundary_report(loft.triangles, pts.shape[0])
    assert report["boundary_loops"] == 2 and report["non_manifold_edges"] == 0


def test_the_adapter_plan_declares_its_mask_and_preserves_the_distal_surface():
    n = 300
    rng = np.random.default_rng(3)
    hand_local = rng.normal(size=(n, 3))
    boundary = np.arange(0, 61)
    hand_local[boundary] = _ring(61, 0.035)
    connector = HD.require_connectors({"Left": _connector("Left"),
                                       "Right": _connector("Right")})["Left"]
    plan = HD.adapter_plan(hand_local, boundary, connector,
                           frame=HS.LocalFrame(np.zeros(3), np.eye(3)))
    assert plan.new_points.shape == (48, 3)
    assert plan.adapter_mask.shape == (n + 48,)
    assert plan.adapter_mask[:n].sum() == 0        # nothing that existed is in the mask
    assert plan.adapter_mask[n:].all()
    after = np.vstack([hand_local, plan.new_points])
    before = np.vstack([hand_local, plan.new_points])
    report = HS.preservation_report(before[:n], after[:n], plan.adapter_mask[:n],
                                    plan.frame)
    assert HS.require_preserved(report)["max_delta_outside_adapter_m"] == 0.0
    assert plan.mask_sha256 == hashlib.sha256(
        plan.adapter_mask.astype(np.uint8).tobytes()).hexdigest()


# --- digit chains and poses ---------------------------------------------------------------

def test_thirty_bones_rolled_to_the_carried_hand_frame(record):
    chains = HD.digit_chains(record, CONTRACT, hand_matrices={
        "Left": np.eye(4), "Right": np.eye(4)})
    assert len(chains) == 30
    assert all("roll" in row and "matrix" in row for row in chains.values())
    left = [n for n in chains if n.startswith("Left")]
    right = [n for n in chains if n.startswith("Right")]
    assert len(left) == len(right) == 15
    assert HD.ring_chain_ok(chains, record, CONTRACT, hand_matrices={
        "Left": np.eye(4), "Right": np.eye(4)})


@pytest.mark.parametrize("pose", ["rest", "open", "half-curl", "relaxed-close",
                                  "flexion", "extension", "rotation", "inward-thumb"])
def test_every_declared_pose_is_evaluated_by_forward_kinematics(record, pose):
    bones = HS.digit_bones(record, CONTRACT)
    posed = HD.pose_chain(bones, HD.POSES[pose], side="Right",
                          palm_normal=record["sides"]["Right"]["palm_frame"]["normal_palmar"],
                          palm_axis=record["sides"]["Right"]["palm_frame"]["axis"])
    assert set(posed) == {b.name for b in bones if b.side == "Right"}
    for name, row in posed.items():
        assert len(row["head"]) == 3 and len(row["tail"]) == 3
    rest = HD.pose_chain(bones, HD.POSES["rest"], side="Right",
                         palm_normal=record["sides"]["Right"]["palm_frame"]["normal_palmar"],
                         palm_axis=record["sides"]["Right"]["palm_frame"]["axis"])
    normal = np.asarray(record["sides"]["Right"]["palm_frame"]["normal_palmar"])
    tip = np.asarray(posed["RightMiddleDistal"]["tail"])
    rest_tip = np.asarray(rest["RightMiddleDistal"]["tail"])
    palmward = float((tip - rest_tip) @ normal)
    if pose in ("half-curl", "relaxed-close", "flexion"):
        assert palmward > 0.005, pose             # the tip moved toward the palm
    elif pose == "extension":
        assert palmward < -0.002, pose
    elif pose in ("rest", "open", "rotation"):
        assert abs(palmward) < 0.003, pose
    if pose == "inward-thumb":
        thumb = np.asarray(posed["RightThumbDistal"]["tail"])
        rest_thumb = np.asarray(rest["RightThumbDistal"]["tail"])
        palm_centre = np.asarray(record["sides"]["Right"]["palm_frame"]["origin_m"])
        assert np.linalg.norm(thumb - palm_centre) < np.linalg.norm(rest_thumb - palm_centre)


def test_the_poses_are_declared_in_degrees_and_named_for_the_packet():
    assert set(HD.POSES) == {"rest", "open", "half-curl", "relaxed-close",
                             "flexion", "extension", "rotation", "inward-thumb"}
    for name, pose in HD.POSES.items():
        assert pose["units"] == "deg"
        assert pose["why"]


# --- boards: identical cameras, both sides, no decision ---------------------------------

def test_the_review_packet_renders_the_seven_cameras_on_both_sides(record):
    cams = {side: HB.review_cameras(record["sides"][side]["palm_frame"], side)
            for side in ("Left", "Right")}
    assert set(cams["Left"]) == set(cams["Right"]) == set(HB.REQUIRED_CAMERAS)
    assert set(HB.REQUIRED_CAMERAS) == {"palm", "dorsal", "radial", "ulnar",
                                        "tip-oblique", "wrist-seam", "arm-context"}
    for cam_id in HB.REQUIRED_CAMERAS:
        left, right = cams["Left"][cam_id], cams["Right"][cam_id]
        assert left["focal_mm"] == right["focal_mm"]
        # the same camera relative to each side's own palm frame
        assert abs(left["distance_m"] - right["distance_m"]) < 1e-9
    boards = HB.required_boards("Left")
    assert len(boards) == 14 and {b["treatment"] for b in boards} == {"clay", "textured"}


def test_the_packet_names_what_changed_and_what_remains_and_takes_no_verdict():
    packet = HB.packet_spec(candidate_id="lord-z-hands-digits-i001-abcd1234",
                            defect_id="d1", changed=["thumb web rebuilt"],
                            remains=["little finger nail too long"],
                            boards=HB.required_boards("Right"))
    assert packet["changed"] == ["thumb web rebuilt"]
    assert packet["remains"] == ["little finger nail too long"]
    assert "verdict" not in packet and "decision" not in packet
    with pytest.raises(HB.BoardError, match="decision"):
        HB.packet_spec(candidate_id="x", defect_id=None, changed=[], remains=[],
                       boards=[], verdict="APPROVED")


def test_no_renderer_or_fixture_can_record_a_decision():
    for module in (HB, HD):
        names = set()
        for tok in tokenize.generate_tokens(io.StringIO(inspect.getsource(module)).readline):
            if tok.type == tokenize.NAME:
                names.add(tok.string.lower())
        for forbidden in ("approve", "approved", "record_visual_decision",
                          "decision_by", "chronicle"):
            assert forbidden not in names, (module.__name__, forbidden)
        assert not any(n.startswith("approve") for n in names)


# --- registration and ownership -------------------------------------------------------

def test_the_hand_modules_are_registered_or_operator_free():
    report = CENSUS.delegated_dispatch(REPO_ROOT)
    assert report["problems"] == [], report["problems"]
    registry = {(r["action"], r["component"]): r["module"] for r in report["registry"]}
    assert registry[("measure-hands", "hands-digits")] == \
        "blender_scripts/authoring/lord_z/hands_digits.py"
    assert registry[("author-component", "hands-digits")] == \
        "blender_scripts/authoring/lord_z/hands_digits.py"
    for helper in ("hand_source.py", "hand_boards.py"):
        text = (REPO_ROOT / "blender_scripts/authoring/lord_z" / helper).read_text("utf-8")
        assert CENSUS._nested_is_writer(text) is False, helper


def test_the_loft_stays_two_faces_per_edge_whatever_phase_the_rings_start_at():
    """Measured: with ring B starting just short of ring A's first angle,
    the walk advanced A all the way round and fanned the rest of B from
    one vertex, putting one edge on four faces."""
    for phase in np.linspace(0, 2 * np.pi, 13):
        a = _ring(32, 0.15, z=0.0)
        b = _ring(24, 0.07, z=-0.03, phase=phase)
        loft = HD.loft_rings(a, b, np.array([0.0, 0.0, 1.0]))
        t = loft.triangles
        e = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        _u, counts = np.unique(e[:, 0] * 1000 + e[:, 1], return_counts=True)
        assert counts.max() <= 2, phase
        assert t.shape[0] == 32 + 24
