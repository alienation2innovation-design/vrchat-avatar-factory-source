"""The Lord Z head, face and ear pipeline, host-side against fixtures.

The component ports the SHIPPED head's METHODS -- interior rims, the
geodesic falloff, the jaw mask, rigid companion parts, lid closing, the
viseme and expression recipes -- from the lineage LB-VR1 -> LB-PC1 ->
LB-RIG1 -> LB-FACE1, and nothing from LB-2 / feline_head, which never
shipped. It binds the full-body master and the identity sheet by
digest. It carries no stale geometry: no old vertex ids, no world-space
constants, no old candidate hashes, no copied visual-pass claim. Every
landmark and mask is re-measured on the new source.
"""
from __future__ import annotations

import inspect
import io
import re
import sys
import tokenize
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from blender_scripts.authoring.lb_face import shapelib  # noqa: E402
from blender_scripts.authoring.lord_z import head_boards as HB  # noqa: E402
from blender_scripts.authoring.lord_z import head_face_ears as HF  # noqa: E402
from blender_scripts.authoring.lord_z import review_packet  # noqa: E402
from lordz_synthetic_head import SyntheticHead  # noqa: E402
from factory.components import sourcecensus as SC  # noqa: E402
from factory.components import catalog  # noqa: E402
from factory.supervisor import census as CENSUS  # noqa: E402

FULL_BODY = "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037"
SHEET = "a3fe17f08a18e0435b25213ff3daea7a81093d00acb8f43e66d8055406add27d"
SOURCE = inspect.getsource(HF)


# --- Step 1: the shipped lineage, not LB-2 ---------------------------------------------

def test_donor_provenance_is_the_shipped_head_lineage():
    assert HF.DONOR_LINEAGE == ("LB-VR1", "LB-PC1", "LB-RIG1", "LB-FACE1")
    assert HF.EXCLUDED_LINEAGE == ("LB-2", "LB-2R1")
    assert set(HF.METHOD_DONORS) == {
        "blender_scripts/authoring/lb_retopo/faceparts.py",
        "blender_scripts/authoring/lb_face/faceops.py",
        "blender_scripts/authoring/lb_face/shapelib.py",
        "blender_scripts/authoring/lb_rig/g2_weights.py",
    }
    for rel in HF.METHOD_DONORS:
        assert (REPO_ROOT / rel).is_file(), rel


def test_no_code_or_geometry_is_selected_from_lb2():
    """Code, not prose: the docstring may NAME what is excluded; no
    import, attribute or identifier may reach it."""
    import ast
    tree = ast.parse(SOURCE)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(f"{node.module}.{a.name}" for a in node.names)
    for name in imported:
        for forbidden in ("feline_head", "builder.v2", "qa_lb2", "lb2r1", "v2."):
            assert forbidden not in name, name
    names, _numbers, strings = _code_tokens()
    for forbidden in ("feline_head", "qa_lb2", "lb2r1", "feline"):
        assert not any(forbidden in n.lower() for n in names), forbidden
    triple = ('"' * 3, "'" * 3)
    code_strings = [s for s in strings if not s.startswith(triple)]
    assert not any("feline" in s.lower() or "lb-2r1/" in s.lower() for s in code_strings)
    assert "feline_head" not in HF.__dict__


def test_the_component_binds_the_master_and_the_identity_sheet_by_digest():
    assert HF.SOURCES["full_body"].sha256 == FULL_BODY
    assert HF.SOURCES["identity_sheet"].sha256 == SHEET
    anchors = {f"{m.package_id}/{m.path}": m.sha256 for m in SC.MANDATORY_MEMBERS}
    for binding in HF.SOURCES.values():
        assert anchors[binding.source_id] == binding.sha256
    plan_sources = catalog.SOURCE_IDS["head-face-ears"]
    assert {b.source_id for b in HF.SOURCES.values()} == set(plan_sources)
    assert HF.COMPONENT_ID == "head-face-ears"


# --- Step 2: methods, not stale constants -----------------------------------------

def _code_tokens():
    names, numbers, strings = set(), [], []
    for tok in tokenize.generate_tokens(io.StringIO(SOURCE).readline):
        if tok.type == tokenize.NAME:
            names.add(tok.string)
        elif tok.type == tokenize.NUMBER:
            numbers.append(tok.string)
        elif tok.type == tokenize.STRING:
            strings.append(tok.string)
    return names, numbers, strings


def test_no_stale_vertex_ids_world_constants_hashes_or_pass_claims():
    names, numbers, strings = _code_tokens()
    # world-space constants: a float with four or more decimals is a
    # measured coordinate pasted in, not a method parameter
    stale = [n for n in numbers if re.fullmatch(r"\d+\.\d{4,}", n)]
    assert stale == [], stale
    # vertex ids: no literal list of more than three integers
    assert not re.search(r"\[\s*\d+\s*(,\s*\d+\s*){3,}\]", SOURCE)
    # candidate hashes: only the two bound source digests may appear
    hashes = set(re.findall(r"[0-9a-f]{40,64}", SOURCE))
    assert hashes <= {FULL_BODY, SHEET}, hashes - {FULL_BODY, SHEET}
    # copied claims
    for claim in ("VISUAL_PASS", "visual_pass", "GATE-LB-VR1-VISUAL",
                  "GATE-LB-PC1-VISUAL", "GATE-LB-FACE1-VISUAL"):
        assert claim not in SOURCE, claim
    assert not any(n.lower().startswith("approve") for n in names)


def test_the_methods_are_imported_from_the_donors_not_copied():
    assert HF.faceops.__name__ == "blender_scripts.authoring.lb_face.faceops"
    assert HF.shapelib.__name__ == "blender_scripts.authoring.lb_face.shapelib"
    assert HF.jaw_mask is HF.JAW_MASK_METHOD
    assert "def geodesic(" not in SOURCE and "def lid_close(" not in SOURCE


def test_the_ported_jaw_mask_is_the_donors_body_verbatim():
    """g2_weights imports bpy at import time, so its jaw mask is ported;
    the port's executable body must equal the donor's, line for line."""
    import ast
    donor_src = (REPO_ROOT / "blender_scripts/authoring/lb_rig/g2_weights.py").read_text("utf-8")

    def body_lines(src, name):
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        lines = src.splitlines()[fn.body[0].lineno - 1:fn.end_lineno]
        # drop the docstring statement
        if isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Constant):
            lines = src.splitlines()[fn.body[1].lineno - 1:fn.end_lineno]
        return [ln.strip() for ln in lines if ln.strip()]
    assert body_lines(SOURCE, "jaw_mask") == body_lines(donor_src, "jaw_mask")


# --- Step 3: the fixture loop ----------------------------------------------------------------

def _synthetic_head():
    """A head-sized closed surface with a mouth slit, two eye rims and
    two ear cones, from a sphere: enough to exercise every method."""
    return SyntheticHead.build(radius=0.11, ear_height=0.06)


@pytest.fixture(scope="module")
def head():
    return _synthetic_head()


def test_resting_lips_are_closed_and_not_interpenetrating(head):
    gap = HF.resting_lip_gap(head.points, head.upper_lip, head.lower_lip, head.up)
    assert 0.0 < gap["gap_m"] <= 0.003
    assert gap["interpenetrating"] is False


def test_jaw_opens_independently_of_the_upper_lip(head):
    mask = HF.jaw_mask(head.points, head.jaw_hinge, head.chin)
    assert mask[head.lower_lip].all() and not mask[head.upper_lip].any()
    delta = HF.jaw_open_delta(head.points, mask, head.jaw_hinge, head.side,
                              angle_deg=22.0)
    assert np.all(delta[head.upper_lip] == 0.0)
    moved = np.linalg.norm(delta[head.lower_lip], axis=1)
    assert moved.min() > 0.005
    after = head.points + delta
    gap = HF.resting_lip_gap(after, head.upper_lip, head.lower_lip, head.up)
    assert gap["gap_m"] > 0.02


def test_teeth_and_tongue_follow_the_jaw_rigidly(head):
    lower = HF.rigid_follow(head.lower_teeth, head.jaw_hinge, head.side, angle_deg=22.0)
    upper = HF.rigid_follow(head.upper_teeth, head.jaw_hinge, head.side, angle_deg=0.0)
    assert np.allclose(upper, head.upper_teeth)
    # rigid: every pairwise distance preserved
    d0 = np.linalg.norm(head.lower_teeth[:, None] - head.lower_teeth[None], axis=2)
    d1 = np.linalg.norm(lower[:, None] - lower[None], axis=2)
    assert np.allclose(d0, d1, atol=1e-9)
    assert HF.RIGID_PARTS == ("eyes", "teeth_upper", "teeth_lower", "tongue")
    tongue = HF.rigid_follow(head.tongue, head.jaw_hinge, head.side, angle_deg=22.0)
    assert not np.allclose(tongue, head.tongue)


def test_eye_aim_keeps_every_vertex_on_the_eyeball(head):
    aimed = HF.aim_eye(head.eyeball_left, head.eye_centre_left, yaw_deg=15.0,
                       pitch_deg=-10.0, up=head.up, side=head.side)
    r0 = np.linalg.norm(head.eyeball_left - head.eye_centre_left, axis=1)
    r1 = np.linalg.norm(aimed - head.eye_centre_left, axis=1)
    assert np.allclose(r0, r1)
    assert not np.allclose(aimed, head.eyeball_left)


def test_blink_seats_the_upper_lid_on_the_lower_without_sinking(head):
    delta, travel = HF.blink_delta(head.points, head.upper_lid_left, head.lower_lid_left,
                                   head.eye_centre_left, head.side, head.forward)
    after = head.points + delta
    assert travel > 10.0
    upper = after[head.upper_lid_left]
    lower = after[head.lower_lid_left]
    assert abs(upper[:, 2].mean() - lower[:, 2].mean()) < 0.004
    radius = np.linalg.norm(upper - head.eye_centre_left, axis=1)
    assert radius.min() >= head.eye_radius - 1e-6         # never inside the ball
    assert np.all(delta[head.lower_lid_left] == 0.0)
    assert set(HF.look_shapes()) == {"Blink", "LookUp", "LookDown"}


def test_the_fifteen_visemes_are_baked_from_known_atomics():
    plan = HF.viseme_plan()
    assert [row["name"] for row in plan] == [f"vrc.v_{n}" for n in shapelib.VISEME_ORDER]
    assert len(plan) == 15
    atomics = HF.atomic_names()
    for row in plan:
        assert set(row["recipe"]) <= atomics, row["name"]
    assert plan[0]["recipe"]["MouthPress"] > 0.0          # SIL is not a zero delta
    assert len(HF.expression_plan()) == 12


def test_ear_roots_are_found_where_the_two_lobes_meet_the_head(head):
    roots = HF.ear_roots(head.points, head.edges, head.up, head.side,
                         floor_z=head.neck_z)
    assert set(roots) == {"left", "right"}
    for side in ("left", "right"):
        assert abs(roots[side]["root_z_m"] - head.ear_root_z) < 0.012
        assert roots[side]["tip_z_m"] > roots[side]["root_z_m"] + 0.03
    assert roots["left"]["centroid"][0] > 0 > roots["right"]["centroid"][0]


def test_neck_transition_is_enforced_below_the_seam(head):
    before = head.points
    after = before.copy()
    band = 0.025
    neck_z = head.neck_z
    after[after[:, 2] > neck_z + band + 0.01] += np.array([0.0, 0.001, 0.0])
    report = HF.require_neck_transition(before, after, neck_z=neck_z, band_m=band)
    assert report["max_delta_in_band_m"] == 0.0
    after[np.argmin(np.abs(after[:, 2] - neck_z))] += np.array([0.0, 0.0002, 0.0])
    with pytest.raises(HF.HeadAuthorError, match="neck"):
        HF.require_neck_transition(before, after, neck_z=neck_z, band_m=band)


def test_iteration_zero_captures_are_declared():
    assert set(HB.REQUIRED_CAMERAS) == {"face-front", "profile-left", "profile-right",
                                        "three-quarter", "mouth", "eyes", "ears",
                                        "silhouette"}
    frame = {"origin_m": [0, 0, 0.75], "up": [0, 0, 1], "forward": [0, -1, 0],
             "side": [1, 0, 0], "height_m": 0.4}
    cams = HB.review_cameras(frame)
    assert set(cams) == set(HB.REQUIRED_CAMERAS)
    boards = HB.required_boards()
    assert len(boards) == 16
    packet = HB.packet_spec(candidate_id="c", defect_id=None, changed=[], remains=[],
                            boards=boards)
    assert packet["schema"] == HB.PACKET_SCHEMA and "verdict" not in packet
    with pytest.raises(review_packet.PacketError, match="decision"):
        HB.packet_spec(candidate_id="c", defect_id=None, changed=[], remains=[],
                       boards=[], approved=True)


# --- registration --------------------------------------------------------------------------

def test_the_head_modules_are_registered_or_operator_free():
    report = CENSUS.delegated_dispatch(REPO_ROOT)
    assert report["problems"] == [], report["problems"]
    registry = {(r["action"], r["component"]): r["module"] for r in report["registry"]}
    assert registry[("measure-head", "head-face-ears")] == \
        "blender_scripts/authoring/lord_z/head_face_ears.py"
    for helper in ("head_boards.py", "review_packet.py"):
        text = (REPO_ROOT / "blender_scripts/authoring/lord_z" / helper).read_text("utf-8")
        assert CENSUS._nested_is_writer(text) is False, helper
