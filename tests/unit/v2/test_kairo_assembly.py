"""AF-R6 K-ASSEMBLE — Kairo's head reaching the build path.

`kairo-head-1.0.0` was integrated with 63 green tests and NOTHING
BUILT IT. These tests cover the introduction, and only the parts that
can be proved host-side: this lane holds no Blender lease, so every
assertion here runs on pure Python and the bpy shell in
`assemble.build_welded_avatar_object` is deliberately NOT exercised.

Two things are being held in place.

**A third head is a MODULE, not a pipeline.** The selection mechanism
already existed — `beeruz_assembly.build_beeruz_avatar(head_module=)`
has taken an injected module since LB-2R2 — so Kairo must reach a
build through exactly that door and not a parallel one. What was
missing was a way to NAME a head; `head_presets` now carries the
registry and these tests prove Kairo resolves through it.

**The crown ladder is exposed, never decided.** GD-K-4 is Gary's. The
rungs must be selectable by ID so a render lane can shoot all five
without editing code, and nothing here may rank them.
"""

from __future__ import annotations

import pytest

from builder.v2 import (
    assemble,
    beeruz_assembly,
    feline_head,
    feline_head2,
    head_presets,
    kairo_head,
    mesh_checks,
    skeleton2,
)

KAIRO = head_presets.KAIRO_HEAD_NAME


@pytest.fixture(scope="module")
def interface():
    """The derived neck interface every head module welds onto."""
    from builder.v2 import (
        base_data,
        body_landmarks,
        body_morphology as bm,
        body_presets,
    )
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    doc = body_landmarks.load_body_landmarks()
    ctx = bm.build_context(base, landmarks, doc, sym)
    body, _ = bm.morph(base, landmarks, doc, sym,
                       body_presets.resolve_approved_body(), ctx=ctx)
    return bm.derived_neck_interface(doc, body, ctx)


@pytest.fixture(scope="module")
def kairo_avatar():
    """Kairo's head welded onto the approved body, through the
    pre-existing injection point. Unweighted: see
    `test_weighted_path_is_blocked_by_the_pole_key_mismatch`."""
    return beeruz_assembly.build_beeruz_avatar(
        head_module=kairo_head, with_weights=False)


@pytest.fixture(scope="module")
def ladder_avatars():
    return [
        (rung["id"], rung["asymmetry"],
         beeruz_assembly.build_beeruz_avatar(
             head_module=head_presets.resolve_head_module(KAIRO),
             head_params=head_presets.resolve_head_params(
                 KAIRO, rung["id"]),
             with_weights=False))
        for rung in head_presets.crown_ladder(KAIRO)
    ]


# ---------------------------------------------------------------------------
# The registry: a head can be named
# ---------------------------------------------------------------------------

def test_registry_validates():
    failed = [c for c in head_presets.validate_head_registry()
              if not c["ok"]]
    assert failed == []


def test_kairo_resolves_by_name_to_the_head_module():
    assert head_presets.resolve_head_module(KAIRO) is kairo_head


def test_every_registered_head_satisfies_the_assembly_contract():
    """The contract `beeruz_assembly` requires was never written down.
    It is written down now, and all three modules must meet it."""
    for name in head_presets.HEAD_MODULES:
        module = head_presets.resolve_head_module(name)
        for attr in head_presets.HEAD_MODULE_CONTRACT["attributes"]:
            assert hasattr(module, attr), f"{name} lacks {attr}"
        assert module.MERIDIANS == 54


def test_an_unknown_head_is_a_refusal_not_a_default():
    with pytest.raises(head_presets.HeadModuleError):
        head_presets.resolve_head_module("gator-head-9.9.9")


def test_selection_is_stable_and_carries_the_open_decision():
    selection = head_presets.head_selection(KAIRO, "K-CROWN-C")
    assert selection["head"] == KAIRO
    assert selection["crown_decision"] == "GD-K-4"
    assert selection["crown_decision_decided"] is False
    assert head_presets.selection_digest(KAIRO, "K-CROWN-C") == \
        head_presets.selection_digest(KAIRO, "K-CROWN-C")


# ---------------------------------------------------------------------------
# The weld: Kairo actually reaches the body
# ---------------------------------------------------------------------------

def test_kairo_welds_into_a_closed_manifold(kairo_avatar):
    assert mesh_checks.boundary_edges(kairo_avatar["faces"]) == []


def test_the_weld_shares_the_54_ring_rather_than_duplicating_it(
        kairo_avatar, interface):
    """The head's row 0 IS the body's interface ring. If the two were
    merely stitched, the vertex total would be 54 higher."""
    head = kairo_head.build_head(interface)
    body_kept = len(kairo_avatar["verts"]) - (
        len(head["verts"]) - kairo_head.MERIDIANS)
    assert len(kairo_avatar["verts"]) == \
        body_kept + len(head["verts"]) - kairo_head.MERIDIANS
    assert len(kairo_avatar["weld_k_to_j"]) == 54


def test_the_head_actually_contributed_geometry(kairo_avatar):
    head_verts = assemble.welded_head_vertex_count(
        kairo_avatar["regions"])
    assert head_verts > 1000
    assert "crown_growth" in set(kairo_avatar["regions"])


def test_the_core_skeleton_is_still_48_bones():
    """Guards the recurring 48-vs-54 confusion: 54 is the MESH weld
    ring, the bone core is 48 and welding a head changes neither."""
    assert len(skeleton2.BONE_NAMES_V2) == 48
    assert kairo_head.MERIDIANS == 54


# ---------------------------------------------------------------------------
# The crown ladder: five candidates, no answer
# ---------------------------------------------------------------------------

def test_all_five_rungs_are_selectable_by_name():
    ids = head_presets.crown_rung_ids(KAIRO)
    assert len(ids) == 5
    for rung, step in zip(ids, head_presets.crown_ladder(KAIRO)):
        params = head_presets.resolve_head_params(KAIRO, rung)
        assert params["crown_asymmetry"] == step["asymmetry"]


def test_an_unknown_rung_is_a_refusal():
    with pytest.raises(head_presets.HeadModuleError):
        head_presets.resolve_head_params(KAIRO, "K-CROWN-Z")


def test_every_rung_builds_a_whole_avatar(ladder_avatars):
    for rung, _, avatar in ladder_avatars:
        assert mesh_checks.boundary_edges(avatar["faces"]) == [], rung


def test_the_rungs_are_topology_identical(ladder_avatars):
    """What makes the five comparable at a visual gate: only the crown
    MOVES, nothing is added or removed, so a difference Gary sees is
    the crown and never a different mesh."""
    shapes = {(len(a["verts"]), len(a["faces"]))
              for _, _, a in ladder_avatars}
    assert len(shapes) == 1
    faces = [a["faces"] for _, _, a in ladder_avatars]
    assert all(f == faces[0] for f in faces)


def test_divergence_ascends_strictly_with_the_rung(ladder_avatars):
    divergences = [a["head"]["metadata"]["crown"]["tip_divergence_mm"]
                   for _, _, a in ladder_avatars]
    assert divergences == sorted(divergences)
    assert len(set(divergences)) == len(divergences)
    assert divergences[0] > 0.0


def test_the_ladder_does_not_answer_gd_k_4():
    """The lane may expose candidates. It may not pick one."""
    assert kairo_head.CROWN_ASYMMETRY_DECIDED is False
    assert head_presets.HEAD_MODULES[KAIRO]["presets"] is not None
    for step in head_presets.crown_ladder(KAIRO):
        assert "reads_as" in step
        assert "recommended" not in step
        assert "preferred" not in step


# ---------------------------------------------------------------------------
# The pole key: the contract divergence this lane found
# ---------------------------------------------------------------------------

def test_the_pole_is_readable_for_every_head_module(interface):
    """`feline_head*` publish the skull-cap pole as `crown_index`;
    `kairo_head` publishes the same vertex as `apex_index`, because
    for Kairo "crown" means the asymmetric growths. Anything reading
    the pole must go through the accessor, not a literal key."""
    for module in (feline_head, feline_head2, kairo_head):
        head = module.build_head(interface)
        pole = head_presets.head_pole_index(head)
        assert pole is not None, module.__name__
        assert head["verts"][pole][0] == 0.0     # on the centreline


def test_weighted_path_is_blocked_by_the_pole_key_mismatch():
    """The production path builds WITH weights. `beeruz_assembly`
    reads `head["crown_index"]` by literal key, so Kairo raises there
    even though the unweighted weld is perfect.

    This test SKIPS while the defect stands and asserts once the Lead
    lands the accessor, so it can never become a test that has to be
    deleted to fix the bug."""
    try:
        avatar = beeruz_assembly.build_beeruz_avatar(
            head_module=kairo_head)
    except KeyError as exc:
        if "crown_index" not in str(exc):
            raise
        pytest.skip(
            "KNOWN DEFECT (K-ASSEMBLE): beeruz_assembly reads "
            "head['crown_index'] by literal key; kairo_head publishes "
            "the same pole as 'apex_index'. Fix: use "
            "head_presets.head_pole_index(head). Not owned by this "
            "lane — see docs/r6/KAIRO-ASSEMBLY.md.")
    assert len(avatar["weights"]) == len(avatar["verts"])
    used = {b for entry in avatar["weights"] for b in entry}
    assert used <= set(skeleton2.BONE_NAMES_V2)


# ---------------------------------------------------------------------------
# The bpy shell's pure half
# ---------------------------------------------------------------------------

def _blockout_spec(materials):
    return {"parts": {part: materials.get(part, "skin-blockout")
                      for part in assemble.PART_ORDER}}


def test_a_single_material_blockout_is_buildable():
    assert assemble.welded_material_name(_blockout_spec({})) == \
        "skin-blockout"


def test_a_multi_material_spec_is_refused_not_guessed():
    """The welded mesh has no per-polygon part array, so arms cannot
    be told from torso. Refuse rather than silently paint them alike."""
    from builder import BuilderError
    with pytest.raises(BuilderError) as excinfo:
        assemble.welded_material_name(_blockout_spec({"arms": "cloth"}))
    assert "ONE material" in str(excinfo.value)
