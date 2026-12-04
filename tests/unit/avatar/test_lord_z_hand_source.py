"""The Lord Z hand sources: exact bindings, the recorded reflection, and
the measurements every side makes on its OWN mesh.

hand4-a is bound as the RIGHT source by digest; the left derivative is
its reflection about the source's own x-centre with face winding
reversed, and it grants nothing anatomically -- a reflected mesh is
measured, never assumed. P-8k left/right are the topology candidates,
bound to the two census digests; each carries exactly 7,999 hand
triangles before any adapter. Outside the declared adapter mask the
P-8k distal surface moves by exactly zero in the local frame. A cuff is
removable: what it leaves behind is a welded manifold wrist.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tests" / "unit" / "handmap")):
    if p not in sys.path:
        sys.path.insert(0, p)

from blender_scripts.authoring.lord_z import hand_source as HS  # noqa: E402
from factory.components import sourceimport as SI  # noqa: E402
from factory.handmap import landmark_record as lr  # noqa: E402
from factory.handmap import load_contract  # noqa: E402
import synthetic_hand5 as sh  # noqa: E402

HAND4A_SHA256 = "4dfb9985181c00bc8fd10c04b56407b0a777f6167ad9fd283d261e9765805aa0"
CONTRACT = load_contract(REPO_ROOT / "contracts/hand-landmarks/zyvrax-hand-5.json")


def translation(tx):
    m = np.eye(4)
    m[0, 3] = tx
    return m


def diag(*v):
    return np.diag(np.asarray(v, dtype=np.float64))


@pytest.fixture
def source_mesh():
    hand = sh.build_mesh(sh.right_hand_design())
    return HS.HandSourceMesh(
        source_id="meshy-hand4a-right/model.glb", sha256=HAND4A_SHA256,
        side="Right", derivation="SOURCE", points=hand.points + np.array([0.3, 0, 0]),
        triangles=hand.triangles)


# --- Step 1: the frozen reflection ---------------------------------------------------

def test_left_derivative_uses_the_recorded_reflection(source_mesh):
    result = HS.reflect_right_source_to_left(source_mesh)
    expected = translation(source_mesh.center_x) @ diag(-1, 1, 1, 1) @ translation(-source_mesh.center_x)
    assert np.array_equal(result.matrix, expected)
    assert result.face_winding_reversed is True
    assert result.source_sha256 == HAND4A_SHA256
    # applied: x is mirrored about the centre, y and z untouched
    pts = result.mesh.points
    assert np.allclose(pts[:, 0], 2 * source_mesh.center_x - source_mesh.points[:, 0])
    assert np.array_equal(pts[:, 1:], source_mesh.points[:, 1:])
    assert np.array_equal(result.mesh.triangles[:, [0, 2, 1]], source_mesh.triangles)
    assert result.mesh.side == "Left" and result.mesh.derivation == "REFLECTED"


def test_reflection_does_not_grant_left_anatomy(source_mesh):
    result = HS.reflect_right_source_to_left(source_mesh)
    assert result.left_anatomy_status == "UNMEASURED"
    assert result.mesh.anatomy_status == "UNMEASURED"


def test_reflecting_anything_but_the_right_source_refuses(source_mesh):
    left = HS.reflect_right_source_to_left(source_mesh).mesh
    with pytest.raises(HS.HandSourceError, match="Right"):
        HS.reflect_right_source_to_left(left)
    wrong = HS.HandSourceMesh("x/model.glb", "a" * 64, "Right", "SOURCE",
                              source_mesh.points, source_mesh.triangles)
    with pytest.raises(HS.HandSourceError, match="hand4-a"):
        HS.reflect_right_source_to_left(wrong)


# --- bindings ---------------------------------------------------------------------------

def test_hand4a_is_bound_as_right_source():
    binding = HS.RIGHT_SOURCE
    assert binding.source_id == "meshy-hand4a-right/model.glb"
    assert binding.sha256 == HAND4A_SHA256 == HS.HAND4A_SHA256
    assert binding.side == "Right"
    assert SI.REQUIRED_SOURCES[binding.source_id] == binding.sha256


def test_selected_p8_sources_match_d2b008_and_7f17bd():
    assert HS.P8K_SOURCES["Left"].sha256.startswith("7f17bd")
    assert HS.P8K_SOURCES["Right"].sha256.startswith("d2b008")
    for side, binding in HS.P8K_SOURCES.items():
        assert binding.side == side
        assert SI.REQUIRED_SOURCES[binding.source_id] == binding.sha256


def test_a_snapshot_row_binds_only_at_the_exact_digest():
    row = {"source_id": "meshy-hand4a-right/model.glb", "sha256": HAND4A_SHA256}
    assert HS.bind_snapshot(row) is HS.RIGHT_SOURCE
    with pytest.raises(HS.HandSourceError, match="digest"):
        HS.bind_snapshot({"source_id": row["source_id"], "sha256": "0" * 64})
    with pytest.raises(HS.HandSourceError, match="not a hand source"):
        HS.bind_snapshot({"source_id": "meshy-full-body/model.glb", "sha256": "0" * 64})


# --- measurement on the side's own mesh -------------------------------------------------

def test_left_geometry_is_reflected_before_measurement(source_mesh):
    """A mesh labelled Left that was never reflected is refused; the
    reflected derivative is measured on its own reflected surface."""
    unreflected = HS.HandSourceMesh(source_mesh.source_id, source_mesh.sha256,
                                    "Left", "SOURCE", source_mesh.points,
                                    source_mesh.triangles)
    with pytest.raises(HS.HandSourceError, match="reflected"):
        HS.require_measurable(unreflected)
    left = HS.reflect_right_source_to_left(source_mesh).mesh
    assert HS.require_measurable(left) is left
    assert HS.require_measurable(source_mesh) is source_mesh


def _side_block(design, side):
    hand = sh.build_mesh(design)
    frame = lr.PalmFrame(tuple(hand.frame_origin), tuple(hand.frame_axis),
                         tuple(hand.frame_normal))
    return hand, HS.measure_side(hand.points, hand.triangles, hand.edges, frame,
                                 hand.wrist_ring, side=side,
                                 mesh_sha256=hand.mesh_sha256)


def test_each_side_landmarks_are_measured_on_its_own_mesh():
    right_hand, right = _side_block(sh.right_hand_design(), "Right")
    left_hand, left = _side_block(sh.mirror_design(sh.right_hand_design()), "Left")
    assert right["side"] == "Right" and left["side"] == "Left"
    for block, hand in ((right, right_hand), (left, left_hand)):
        cited = {row["source_mesh_sha256"] for row in block["landmarks"]
                 if row["provenance"] == "MEASURED"}
        assert cited == {hand.mesh_sha256}
    # a side block from the other mesh's digest cannot join the record
    with pytest.raises(lr.SubjectDigestError):
        lr.produce_record({"Right": right, "Left": left},
                          mesh_sha256=right_hand.mesh_sha256)


def test_measure_side_has_no_mirror_borrow_or_fraction_path():
    """Code tokens only: the docstring is allowed to name what the code
    never does (the adopted producer test scans the same way)."""
    import inspect
    import io
    import tokenize
    names = set()
    numbers = set()
    for tok in tokenize.generate_tokens(io.StringIO(inspect.getsource(HS)).readline):
        if tok.type == tokenize.NAME:
            names.add(tok.string.lower())
        elif tok.type == tokenize.NUMBER:
            numbers.add(tok.string)
    for token in ("mirror", "mirrored", "substitute", "substituted", "fallback",
                  "borrow", "borrowed", "fraction"):
        assert token not in names, token
    assert "0.42" not in numbers
    sig = inspect.signature(HS.measure_side)
    assert "mirror" not in sig.parameters and "fraction" not in sig.parameters


def test_thirty_digit_bones_come_only_from_the_valid_record():
    right_hand, right = _side_block(sh.right_hand_design(), "Right")
    left_hand, left = _side_block(sh.mirror_design(sh.right_hand_design()), "Left")
    digest = hashlib.sha256((right_hand.mesh_sha256 + left_hand.mesh_sha256).encode()).hexdigest()
    sides = {}
    for hand, side, design in ((right_hand, "Right", sh.right_hand_design()),
                               (left_hand, "Left", sh.mirror_design(sh.right_hand_design()))):
        frame = lr.PalmFrame(tuple(hand.frame_origin), tuple(hand.frame_axis),
                             tuple(hand.frame_normal))
        sides[side] = HS.measure_side(hand.points, hand.triangles, hand.edges, frame,
                                      hand.wrist_ring, side=side, mesh_sha256=digest)
    record = lr.produce_record(sides, mesh_sha256=digest)
    bones = HS.digit_bones(record, CONTRACT)
    assert len(bones) == 30
    assert sorted({b.side for b in bones}) == ["Left", "Right"]
    assert len({b.name for b in bones}) == 30
    assert all(b.name.startswith(b.side) for b in bones)
    from copy import deepcopy
    bad = deepcopy(record)
    bad["sides"]["Left"]["landmarks"][0]["provenance"] = "SUBSTITUTED"
    with pytest.raises(Exception):
        HS.digit_bones(bad, CONTRACT)
    assert HS.digit_bones.__doc__ and "record" in HS.digit_bones.__doc__


# --- P-8k topology --------------------------------------------------------------------------

def test_each_side_contains_7999_hand_triangles_before_collar():
    assert HS.P8K_HAND_TRIANGLES == 7999
    mask = np.zeros(10, dtype=bool)
    mask[:6] = True
    tris = np.array([[0, 1, 2], [1, 2, 3], [3, 4, 5], [5, 6, 7], [7, 8, 9]])
    assert HS.hand_triangle_count(tris, mask) == 3
    with pytest.raises(HS.HandSourceError, match="7999"):
        HS.require_hand_triangles(3, side="Left")
    assert HS.require_hand_triangles(7999, side="Left") == 7999


def test_hand_region_is_the_dominant_weight_region_with_one_boundary_loop():
    """The hand is every vertex whose dominant weight is a hand-side bone
    (the foundation's rule), and its boundary is one closed loop."""
    hand = sh.build_mesh(sh.right_hand_design())
    n = hand.points.shape[0]
    names = ["RightHand", "RightForeArm"]
    weights = np.zeros((n, 2))
    is_hand = np.ones(n, dtype=bool)
    is_hand[hand.wrist_ring] = False           # the ring row belongs to the arm
    weights[is_hand, 0] = 1.0
    weights[~is_hand, 1] = 1.0
    region = HS.hand_region(weights, names, side="Right", edges=hand.edges)
    assert region.vertices.sum() == is_hand.sum()
    assert region.boundary.size > 0
    assert set(region.boundary.tolist()) <= set(np.where(is_hand)[0].tolist())
    # fully hand-weighted here, so the PART is the region; a collar row
    # that blends Hand with the arm is in the region and not the part
    assert np.array_equal(region.part, region.vertices)
    assert np.array_equal(region.part_boundary, region.boundary)
    blended = weights.copy()
    collar = np.where(is_hand)[0][:5]
    blended[collar] = [0.6, 0.4]                # Hand dominates, arm shares
    region = HS.hand_region(blended, names, side="Right", edges=hand.edges)
    assert region.vertices[collar].all() and not region.part[collar].any()
    assert region.part.sum() == is_hand.sum() - 5


def test_p8_distal_surface_moves_zero_outside_adapter_in_local_frame():
    rng = np.random.default_rng(7)
    before = rng.normal(size=(200, 3))
    adapter = np.zeros(200, dtype=bool)
    adapter[:20] = True
    after = before.copy()
    after[:20] += 0.01
    frame = HS.LocalFrame(origin=np.array([1.0, 2.0, 3.0]),
                          axes=np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float))
    # the author edits LOCAL coordinates and places the part once; the
    # placement is rigid and is not a surface move
    report = HS.preservation_report(before, after, adapter, frame)
    assert report["max_delta_outside_adapter_m"] == 0.0
    assert report["vertices_outside_adapter"] == 180
    assert report["max_delta_inside_adapter_m"] > 0.0
    assert report["frame"]["origin_m"] == [1.0, 2.0, 3.0]
    placed = HS.place(after, frame)
    assert np.allclose(HS.to_local(placed, frame), after, atol=1e-12)
    assert np.allclose(placed[0], frame.origin + after[0] @ frame.axes)
    after[100] += 1e-6
    report = HS.preservation_report(before, after, adapter, frame)
    assert report["max_delta_outside_adapter_m"] > 0.0
    with pytest.raises(HS.HandSourceError, match="outside the adapter"):
        HS.require_preserved(report)


# --- the cuff -------------------------------------------------------------------------------

def _capped_tube(k=24, stations=6):
    """A manifold tube open at the wrist (station 0) and capped at the
    far end: the wrist ring is its only boundary loop."""
    ring = np.arange(k)
    tris = []
    for s in range(stations - 1):
        for i in range(k):
            a, b = s * k + i, s * k + (i + 1) % k
            c, d = (s + 1) * k + i, (s + 1) * k + (i + 1) % k
            tris += [[a, b, c], [b, d, c]]
    apex = stations * k
    top = (stations - 1) * k
    for i in range(k):
        tris.append([top + i, top + (i + 1) % k, apex])
    return ring, np.asarray(tris, dtype=np.int64), apex + 1


def test_cuff_removed_still_leaves_a_welded_manifold_wrist():
    ring, tris, n = _capped_tube()
    # a cuff: a closed band of faces around the wrist ring, sharing its
    # vertices, appended as its own labelled face set
    k = ring.size
    outer = np.arange(n, n + k)
    cuff = []
    for i in range(k):
        a, b = ring[i], ring[(i + 1) % k]
        c, d = outer[i], outer[(i + 1) % k]
        cuff += [[a, b, c], [b, d, c]]
    cuff = np.asarray(cuff)
    all_tris = np.vstack([tris, cuff])
    cuff_mask = np.zeros(all_tris.shape[0], dtype=bool)
    cuff_mask[tris.shape[0]:] = True
    remaining = HS.remove_cuff(all_tris, cuff_mask)
    assert remaining.shape == tris.shape
    report = HS.wrist_boundary_report(remaining, n)
    assert report["boundary_loops"] == 1
    assert report["boundary_vertices"] == k
    assert report["non_manifold_edges"] == 0
    assert set(report["loop"]) == set(ring.tolist())
    # a cuff face left behind changes the wrist loop: no longer the ring
    partial = np.vstack([tris, cuff[:1]])
    report = HS.wrist_boundary_report(partial, n + k)
    assert set(report["loop"]) != set(ring.tolist())
    with pytest.raises(HS.HandSourceError, match="wrist"):
        HS.require_welded_wrist(report, expected_ring=ring)
    assert HS.require_welded_wrist(HS.wrist_boundary_report(remaining, n),
                                   expected_ring=ring)["boundary_loops"] == 1


def test_the_cuff_is_declared_removable_garment_not_wrist():
    assert HS.CUFF_ROLE == "REMOVABLE_GARMENT"
    assert HS.cuff_is_part_of_wrist() is False
