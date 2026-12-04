"""G-ASSEMBLE - what it actually takes for a spec to ask for Gumbo's snout.

`gator-head-1.0.0` exists, is welded, is measured and is green. NOTHING
BUILDS IT: `specs/gumbo-gator/blockout.json` still produces the humanoid
proxy that was flagged to Gary as not expressing Gumbo.

This file pins the two halves of that sentence so neither can rot:

  1. THE HEAD MODULE IS ALREADY DROP-IN. `gator_head` satisfies the one
     head-selection seam this repository has --
     `beeruz_assembly.build_beeruz_avatar(head_module=...)` -- with no
     change to the seam, to `gator_head`, or to the two feline heads
     that came through it first. A third head IS a module, not a
     pipeline.

  2. THE SPEC-DRIVEN BUILD PATH HAS NO SEAM TO WIRE IT TO. `entry.py`'s
     `build_v2` never consults a head module, the 0.2.0 schema admits no
     head selector, and -- the part no amount of name-wiring fixes --
     the spec-driven body presents a 24-VERTEX neck boundary where every
     head module welds at 54.

The tests below are the evidence behind `docs/r7/GUMBO-ASSEMBLY.md`.
Several of them assert that something is ABSENT or REFUSED. That is
deliberate: those are the tests that fail the moment someone half-wires
this, and the refusal test is what proves the weld gate is real rather
than merely never exercised.

NO GATE IS TUNED HERE and no numeric palette is introduced - neither
Gumbo reference states a hex value. Pure math; no bpy, no Blender.
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:          # for `factory.validate`
    sys.path.insert(0, str(REPO_ROOT))

from builder.v2 import (                    # noqa: E402
    beeruz_assembly,
    body_mesh,
    cage,
    feline_head2,
    gator_head,
    kairo_head,
    mesh_checks,
    skeleton2,
)

GUMBO_BLOCKOUT = REPO_ROOT / "specs" / "gumbo-gator" / "blockout.json"

#: The frozen neck-interface width every head module lofts row 0 on.
#: A MESH ring width - nothing to do with the 48-bone core skeleton.
WELD_MERIDIANS = 54

#: What the spec-driven v2 body offers instead. Measured, not taken
#: from the cage comment: 6 cage vertices, two Catmull-Clark levels,
#: 24 vertices of open boundary once the proxy head is removed.
SPEC_PATH_NECK_BOUNDARY = 24


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _spec() -> dict:
    return json.loads(GUMBO_BLOCKOUT.read_text(encoding="utf-8"))


def _geometry_digest(avatar: dict) -> str:
    payload = json.dumps(
        {"v": [list(v) for v in avatar["verts"]],
         "f": [list(f) for f in avatar["faces"]]},
        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _boundary_vertices(faces, dropped: set) -> set:
    """Vertices on the open boundary left by removing `dropped` faces."""
    edges: collections.Counter = collections.Counter()
    for index, face in enumerate(faces):
        if index in dropped:
            continue
        for corner in range(len(face)):
            a = face[corner]
            b = face[(corner + 1) % len(face)]
            edges[(min(a, b), max(a, b))] += 1
    return {v for edge, n in edges.items() if n == 1 for v in edge}


def _canonical_interface() -> dict:
    from builder.v2 import (base_data, body_landmarks,
                            body_morphology as bm, body_presets)

    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    body_doc = body_landmarks.load_body_landmarks()
    ctx = bm.build_context(base, landmarks, body_doc, sym)
    body, _report = bm.morph(base, landmarks, body_doc, sym,
                             body_presets.resolve_approved_body(), ctx=ctx)
    return bm.derived_neck_interface(body_doc, body, ctx)


@pytest.fixture(scope="module")
def gator_avatar() -> dict:
    return beeruz_assembly.build_beeruz_avatar(head_module=gator_head)


@pytest.fixture(scope="module")
def feline_avatar() -> dict:
    return beeruz_assembly.build_beeruz_avatar(
        head_module=feline_head2, with_weights=False)


@pytest.fixture(scope="module")
def proxy_body() -> dict:
    return body_mesh.build_body_mesh(_spec()["body"])


# ---------------------------------------------------------------------------
# 1. The head module is already drop-in on the one seam that exists
# ---------------------------------------------------------------------------

def test_every_head_module_welds_at_the_same_frozen_width():
    """A third head is a MODULE: it shares the interface, so the seam
    that took two feline heads takes this one unchanged."""
    widths = {
        "gator_head": gator_head.MERIDIANS,
        "feline_head2": feline_head2.MERIDIANS,
        "kairo_head": kairo_head.MERIDIANS,
    }
    assert set(widths.values()) == {WELD_MERIDIANS}, widths


def test_gator_head_exposes_the_seams_whole_call_contract():
    """`beeruz_assembly` calls exactly these off whichever module it is
    handed. A module missing one does not 'mostly work'; it raises."""
    for module in (gator_head, feline_head2, kairo_head):
        for attribute in ("build_head", "k_to_j", "MERIDIANS",
                          "_smoothstep"):
            assert hasattr(module, attribute), (module.__name__, attribute)


def test_gator_head_is_dropin_on_the_existing_selection_seam(gator_avatar):
    """The ONLY head-selection mechanism in this repository is the
    `head_module=` parameter of `build_beeruz_avatar`. It takes the
    gator head with no edit to the seam and no edit to the head."""
    assert gator_avatar["version"] == beeruz_assembly.ASSEMBLY_VERSION
    assert len(gator_avatar["verts"]) > 0
    assert len(gator_avatar["weld_k_to_j"]) == WELD_MERIDIANS


def test_the_welded_gumbo_head_is_a_single_closed_manifold(gator_avatar):
    """Everything the topology battery asserts, except the dihedral
    advisory, which is a standing head-weld condition (see below) and
    is NOT relaxed here."""
    checks = {c["name"]: c for c in mesh_checks.validate_body_mesh(
        gator_avatar["verts"], gator_avatar["faces"],
        expected_boundary_edges=0)}
    failed = sorted(name for name, c in checks.items()
                    if not c["ok"] and name != "max_dihedral_within_bound")
    assert failed == [], {name: checks[name] for name in failed}
    for name in ("single_connected_component", "manifold_edges",
                 "consistent_winding", "no_duplicate_vertices",
                 "positive_signed_volume"):
        assert checks[name]["ok"], checks[name]


def test_the_weld_shares_vertices_rather_than_stitching_them(gator_avatar):
    """Row 0 of the head IS the body's ring. Were the weld a stitch, 54
    pairs of vertices would sit exactly on top of each other."""
    positions: dict = {}
    for index, vert in enumerate(gator_avatar["verts"]):
        positions.setdefault(tuple(vert), []).append(index)
    coincident = [group for group in positions.values() if len(group) > 1]
    assert coincident == [], len(coincident)


def test_gator_head_row0_is_the_interface_ring_itself():
    """Exact by construction, not by fitting: every one of the 54 row-0
    vertices equals the interface position it was built on."""
    interface = _canonical_interface()
    head = gator_head.build_head(interface)
    assert len(head["interface_slots"]) == WELD_MERIDIANS
    row0 = head["grid_rows"][0]
    assert len(row0) == WELD_MERIDIANS
    for k in range(WELD_MERIDIANS):
        built = tuple(round(c, 6) for c in head["verts"][row0[k]])
        wanted = tuple(
            round(c, 6)
            for c in interface["positions"][gator_head.k_to_j(k)])
        assert built == wanted, (k, built, wanted)


def test_the_assembled_gumbo_head_is_deterministic():
    first = beeruz_assembly.build_beeruz_avatar(
        head_module=gator_head, with_weights=False)
    second = beeruz_assembly.build_beeruz_avatar(
        head_module=gator_head, with_weights=False)
    assert _geometry_digest(first) == _geometry_digest(second)


def test_choosing_the_head_module_actually_changes_the_avatar(feline_avatar):
    """A selection mechanism that selects nothing would pass every
    structural check above and still ship the wrong character."""
    gator = beeruz_assembly.build_beeruz_avatar(
        head_module=gator_head, with_weights=False)
    assert _geometry_digest(gator) != _geometry_digest(feline_avatar)
    assert len(gator["verts"]) != len(feline_avatar["verts"])


# ---------------------------------------------------------------------------
# 2. The spec-driven build path has no seam to wire it to
# ---------------------------------------------------------------------------

def test_the_spec_driven_body_publishes_no_neck_interface_frame(proxy_body):
    """`body_mesh` does advertise a `neck_interface`, but it is a PLANE
    INDEX AND A NOTE - not the ring frame a head module consumes. This
    is the gap; when it closes, this is the test to update."""
    frame = proxy_body["neck_interface"]
    assert isinstance(frame, dict)
    assert sorted(frame) == ["neck_interface_note", "neck_interface_plane"]
    for required in ("ring_ordered", "positions", "centroid", "normal"):
        assert required not in frame, required


def test_the_spec_driven_neck_ring_is_24_wide_not_54(proxy_body):
    """Measured the way the canonical route measures its own weld: drop
    the head component and count the open boundary it leaves."""
    dropped = {index for index, part
               in enumerate(proxy_body["face_parts"]) if part == "head"}
    assert dropped, "the proxy body has no head faces to drop"
    boundary = _boundary_vertices(proxy_body["faces"], dropped)
    assert len(boundary) == SPEC_PATH_NECK_BOUNDARY
    assert len(boundary) != WELD_MERIDIANS


def test_the_cage_neck_ring_is_six_vertices():
    """Upstream of subdivision, the source of the 24: a 6-vertex ring."""
    built = cage.build_cage(_spec()["body"])
    plane = built["tags"]["neck_interface_plane"]
    ring = [index for index, grid in enumerate(built["grid_verts"])
            if grid[2] == plane]
    assert len(ring) == 6
    assert (len(ring) * (2 ** body_mesh.SUBDIVISION_LEVELS)
            == SPEC_PATH_NECK_BOUNDARY)


def test_gator_head_refuses_a_neck_interface_of_the_wrong_width():
    """The weld gate is REAL, not merely unexercised. Feeding it the
    width the spec path actually offers is a refusal, not a silent
    resample - so 'wire the name in' cannot quietly half-work."""
    with pytest.raises(Exception) as excinfo:
        gator_head.build_head({
            "ring_ordered": list(range(SPEC_PATH_NECK_BOUNDARY)),
            "centroid": [0.0, 0.0, 0.0],
            "positions": [],
        })
    assert type(excinfo.value).__name__ == "GatorHeadError"
    message = str(excinfo.value)
    assert str(SPEC_PATH_NECK_BOUNDARY) in message
    assert str(WELD_MERIDIANS) in message


def test_entry_build_v2_never_consults_a_head_module():
    """Source evidence rather than prose: the v2 build stage list has
    no head stage, and nothing in entry.py names a head module."""
    source = (REPO_ROOT / "blender_scripts" / "entry.py").read_text(
        encoding="utf-8")
    for module in ("gator_head", "kairo_head", "feline_head",
                   "beeruz_assembly", "head_presets"):
        assert module not in source, module


# ---------------------------------------------------------------------------
# 3. What the identity spec delta may and may not say
# ---------------------------------------------------------------------------

def test_a_head_may_be_selected_only_at_the_top_level_and_only_by_name():
    """INVERTED, because the Lead landed the schema field this waited for.

    This read "the 0.2.0 schema admits no head selector ANYWHERE", and
    its own docstring said why: "A spec CANNOT ask for a head by name
    UNTIL the Lead lands a schema field." That field exists now, so the
    premise is spent -- but the property underneath it is not, and it
    got STRONGER rather than weaker.

    `$` no longer refuses a head by `additionalProperties`. It refuses
    an UNKNOWN head by enum, which is a better refusal: it names the
    set a spec may choose from instead of forbidding the question. And
    the two nested spellings are still refused outright, so a head
    cannot be smuggled in beside the body or the avatar block where
    nothing would be checking the name at all.
    """
    from factory.validate import validate_spec_data

    assert validate_spec_data(_spec()) == [], "control must validate clean"

    # Top level: the question is allowed, the ANSWER is checked.
    spec = _spec()
    spec.update({"head": {"module": "gator-head-1.0.0"}})
    errors = validate_spec_data(spec)
    assert errors, "an unknown head module must not validate"
    assert any(error["path"] == "$.head.module"
               and "is not one of" in error["message"]
               for error in errors), errors

    # Nested: still not a place a head may be named at all.
    for mutate, where in (
        (lambda s: s["body"].update({"head_module": "gator-head-1.0.0"}),
         "$.body"),
        (lambda s: s["avatar"].update({"head_module": "gator-head-1.0.0"}),
         "$.avatar"),
    ):
        spec = _spec()
        mutate(spec)
        errors = validate_spec_data(spec)
        assert errors, where
        assert any(
            error["path"] == where
            and "Additional properties are not allowed" in error["message"]
            for error in errors), errors


def test_the_gumbo_blockout_already_carries_the_stated_identity_numbers():
    """2.2 m and `broad` are ALREADY in the committed spec. The delta
    this lane exists for is the head module and nothing else."""
    body = _spec()["body"]
    assert body["height_m"] == 2.2
    assert body["build"] == "broad"


def test_the_gumbo_blockout_introduces_no_palette():
    """Neither Gumbo reference states a hex value. The spec keeps
    exactly the one neutral blockout material it already has, and every
    part points at it."""
    spec = _spec()
    assert len(spec["materials"]) == 1
    material = spec["materials"][0]
    assert material["name"] == "blockout-grey"
    assert material["base_color"] == [0.5, 0.5, 0.5, 1.0]
    assert set(spec["parts"].values()) == {"blockout-grey"}
    assert spec["features"] == []


def test_the_canonical_derived_route_cannot_express_gumbos_height():
    """Route (c) - build Gumbo the way Beeruz is built - is not merely
    inconvenient: the approved body vector has no height field at all,
    and the assembly lands at 1.69 m against a stated 2.2 m."""
    from builder.v2 import body_presets

    vector = body_presets.resolve_approved_body()
    assert not any("height" in field for field in vector), sorted(vector)

    avatar = beeruz_assembly.build_beeruz_avatar(
        head_module=gator_head, with_weights=False)
    zs = [vert[2] for vert in avatar["verts"]]
    height = max(zs) - min(zs)
    assert height == pytest.approx(1.6928, abs=5e-4)
    assert abs(height - _spec()["body"]["height_m"]) > 0.5


# ---------------------------------------------------------------------------
# 4. Standing conditions - recorded so nobody "fixes" them by tuning
# ---------------------------------------------------------------------------

def test_the_core_skeleton_is_48_bones():
    assert len(skeleton2.BONE_NAMES_V2) == 48
    assert len(set(skeleton2.BONE_NAMES_V2)) == 48


def test_the_dihedral_advisory_is_a_standing_head_weld_condition(
        gator_avatar, feline_avatar, proxy_body):
    """`max_dihedral_within_bound` fails for EVERY welded head, and has
    since the first one. It is not a gator regression and it is not
    this lane's to relax - `body_mesh` already exempts it by name for
    the cage. Recorded, with the numbers, so the next lane does not
    'discover' it and widen the bound."""
    def dihedral(verts, faces):
        for check in mesh_checks.validate_body_mesh(
                verts, faces, expected_boundary_edges=0):
            if check["name"] == "max_dihedral_within_bound":
                return check
        raise AssertionError("max_dihedral_within_bound absent")

    gator = dihedral(gator_avatar["verts"], gator_avatar["faces"])
    feline = dihedral(feline_avatar["verts"], feline_avatar["faces"])
    proxy = dihedral(proxy_body["verts"], proxy_body["faces"])

    assert not gator["ok"] and not feline["ok"], (gator, feline)
    assert proxy["ok"], proxy
    assert gator["actual"] > 85.0 and feline["actual"] > 85.0
    assert proxy["actual"] < 85.0
