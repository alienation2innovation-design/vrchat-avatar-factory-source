"""The recipes themselves: the rights gate, the measurements the wave
rests on, and the equivalences that must not drift.

These build the real recipes from the real tracked assets, once, at
module scope. That costs a few seconds and is worth it: a recipe test
against a synthetic image would prove nothing about the thing that
actually conditions the model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from factory.generation import conditioning as C
from factory.generation import reference as GREF
from factory.rc1g import silhouettes as SIL
from factory.rc1g.contracts import MaskKind, ViewId

REPO_ROOT = Path(__file__).resolve().parents[3]

#: The digest N1's fallback pack recorded for the AF-RC1 reference
#: package. It is reproducible ONLY at the repo root it was computed at
#: -- see `test_package_digest_is_a_function_of_where_it_was_built`.
N1_PACKAGE_DIGEST = ("2e739ce2a309e0671fee7aba4d1f50207f811d52d62a887"
                     "df639abc39de86d39")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("recipes")
    pack_dir = out / "pack"
    pack = GREF.build_pack(pack_dir, repo_root=REPO_ROOT)
    document = C.build_recipes(out / "recipes", repo_root=REPO_ROOT,
                               pack=pack, pack_root=pack_dir)
    return {"document": document, "root": out / "recipes", "pack": pack}


# ---------------------------------------------------------------------
# The one door, and the image that may never come through it
# ---------------------------------------------------------------------


def test_every_recipe_proves_the_excluded_image_was_not_an_input():
    opened = C.open_package(repo_root=REPO_ROOT, campaign="test")
    assert C.EXCLUDED_SHA256 in set(opened["excluded_hashes"])
    target_hashes = {entry["sha256"] for entry in opened["targets"]}
    assert C.EXCLUDED_SHA256 not in target_hashes


def test_design_targets_are_primary_only():
    opened = C.open_package(repo_root=REPO_ROOT, campaign="test")
    assert opened["targets"]
    assert all(entry["classification"] == "PRIMARY"
               for entry in opened["targets"])


def test_secondary_entry_refuses_the_excluded_image():
    """The accessor that reaches a SECONDARY entry must not be a hole in
    the exclusion gate."""
    opened = C.open_package(repo_root=REPO_ROOT, campaign="test")
    with pytest.raises(C.ConditioningError):
        C.secondary_entry(opened, C.EXCLUDED_SHA256)


def test_secondary_entry_refuses_a_primary_entry():
    """It exists for one authorised experiment and must not launder an
    entry of another class into that authority."""
    opened = C.open_package(repo_root=REPO_ROOT, campaign="test")
    primary = opened["targets"][0]["sha256"]
    with pytest.raises(C.ConditioningError):
        C.secondary_entry(opened, primary)


def test_secondary_entry_returns_the_hash_bound_portrait():
    opened = C.open_package(repo_root=REPO_ROOT, campaign="test")
    entry, path = C.secondary_entry(opened)
    assert entry["classification"] == "SECONDARY"
    assert entry["sha256"] == C.SECONDARY_PORTRAIT_SHA256
    assert (entry["width"], entry["height"]) == (1254, 1254)
    assert path.exists()


def test_package_digest_is_a_function_of_where_it_was_built():
    """N1's recorded package digest is reproducible, but only from the
    root it was computed at.

    `rc1.reference.build_package_from_manifest` stores `root` as an
    ABSOLUTE path, so `package_digest` moves with the worktree while
    every hash-bound field inside it stays identical. This is written
    down as a test so nobody later reads that mismatch as damage, and
    so the day it stops being the explanation, this fails.
    """
    from factory.rc1 import reference as REF

    def digest_at(root: Path) -> str:
        registry = json.loads(
            (root / "assets" / "REGISTRY.json").read_text("utf-8"))
        rights = REF.derive_rights_from_registry(
            registry, "lord-beeruz-references",
            ["assets/REGISTRY.json",
             "assets/reference/lord-beeruz/MANIFEST.json"])
        package = REF.build_package_from_manifest(
            root / "assets" / "reference" / "lord-beeruz" / "MANIFEST.json",
            rights, campaign="beeruz-neural-n1")
        return REF.package_digest(package)

    here = digest_at(REPO_ROOT)
    main_repo = Path("C:/Projects/vrchat-avatar-factory")
    if REPO_ROOT == main_repo or not (main_repo / "assets").is_dir():
        pytest.skip("this checkout IS the root the digest was recorded at, "
                    "or the recorded root is not present on this machine")
    assert here != N1_PACKAGE_DIGEST
    assert digest_at(main_repo) == N1_PACKAGE_DIGEST


# ---------------------------------------------------------------------
# The accessory measurement the wave's third question rests on
# ---------------------------------------------------------------------


@pytest.mark.parametrize("view", [ViewId.SHEET_FRONT, ViewId.SHEET_CLOSEUP,
                                  ViewId.SHEET_PROFILE,
                                  ViewId.SHEET_THREE_QUARTER])
def test_committed_occluders_are_disjoint_from_the_subject(view):
    """The measurement R3-clean's whole meaning depends on.

    The wave design assumed the gold ear hoops were INSIDE the
    conditioning alpha and therefore removable. They are not: the
    committed `occluders` diagnostic layer and the committed `subject`
    layer do not share a pixel, in any view, before or after interior
    holes are refilled. If that ever changes, R3-clean stops being
    equivalent to R2-hires-mv and this test is where it shows.
    """
    loaded = SIL.load_masks(view)
    subject = loaded["masks"][MaskKind.SUBJECT.value]
    occluders = loaded["diagnostics"]["occluders"]
    assert occluders.sum() > 0
    assert int((occluders & subject).sum()) == 0
    assert int((occluders & GREF.fill_holes(subject)).sum()) == 0


def test_accessory_matte_removes_nothing_and_says_so():
    opened = C.open_package(repo_root=REPO_ROOT, campaign="test")
    record = C.frozen_view(opened, ViewId.SHEET_CLOSEUP, refill_holes=True)
    result = C.accessory_matte(record)
    measurement = result["measurement"]
    assert result["changed"] is False
    assert measurement["removed_px"] == 0
    assert measurement["occluder_layer_px"] > 0
    assert measurement["occluder_px_inside_alpha"] == 0
    assert "DISJOINT" in measurement["finding"]
    # and it did not quietly widen the alpha either
    assert measurement["alpha_px_after"] == measurement["alpha_px_before"]


def _hanging_component(alpha):
    """An occluder that BREACHES the subject outline: partly inside the
    alpha, partly outside it. That is what a hoop hanging off an ear
    looks like, and it is what the matte must remove."""
    ys, xs = np.nonzero(alpha)
    row = int((ys.min() + ys.max()) * 0.55)
    edge = np.nonzero(alpha[row])[0]
    planted = np.zeros(alpha.shape, dtype=bool)
    # straddle the left edge of that row: half in, half out
    planted[row - 4:row + 4, int(edge.min()) - 6:int(edge.min()) + 6] = True
    return planted


def _enclosed_component(alpha):
    """An occluder ENTIRELY surrounded by subject — a motif worn on the
    head, which the matte must keep."""
    from factory.generation.reference import erode

    inner = erode(alpha, 6.0)
    ys, xs = np.nonzero(inner)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    planted = np.zeros(alpha.shape, dtype=bool)
    planted[cy - 3:cy + 3, cx - 3:cx + 3] = True
    return planted


def test_accessory_matte_removes_a_component_that_breaches_the_outline():
    """The matte is a no-op on the tracked masks because of the DATA,
    not because the code cannot cut."""
    opened = C.open_package(repo_root=REPO_ROOT, campaign="test")
    record = C.frozen_view(opened, ViewId.SHEET_CLOSEUP, refill_holes=True)
    alpha = record["alpha"]
    planted = _hanging_component(alpha)
    assert (planted & alpha).sum() > 0
    assert (planted & ~alpha).sum() > 0
    result = C.accessory_matte({**record, "occluder_layer": planted})
    assert result["measurement"]["removed_px"] == int((planted & alpha).sum())
    assert not (result["alpha"] & planted).any()


def test_an_enclosed_component_is_kept():
    """The tiara rule, expressed the only way it can be checked: a
    component the subject surrounds on every side is worn ON the head,
    and removing identity to fix geometry would trade the thing we are
    building for the thing we are fixing."""
    opened = C.open_package(repo_root=REPO_ROOT, campaign="test")
    record = C.frozen_view(opened, ViewId.SHEET_CLOSEUP, refill_holes=True)
    alpha = record["alpha"]
    planted = _enclosed_component(alpha)
    assert C.is_enclosed(planted, alpha)
    result = C.accessory_matte({**record, "occluder_layer": planted})
    assert result["measurement"]["removed_px"] == 0
    assert (result["alpha"] & planted).sum() == planted.sum()
    kept = [c for c in result["measurement"]["components"]
            if c["enclosed_by_subject"]]
    assert kept


def test_the_keep_rule_uses_no_coordinate_and_no_hue():
    """A rectangle of the bounding box would be a guess dressed as an
    anatomy statement: measured, the upper 40% of the frontal subject
    bbox is TWO runs -- the two ears -- with the crown gap between them,
    so a 'forehead region' of that bbox contains no subject pixel at
    all. This pins the topological rule that replaced it."""
    assert "enclosed" in C.KEEP_RULE.lower()
    assert "hue" in C.KEEP_RULE
    assert not hasattr(C, "TIARA_KEEP_REGION")


# ---------------------------------------------------------------------
# The recipes as built
# ---------------------------------------------------------------------


def test_all_five_recipes_are_emitted(built):
    assert sorted(built["document"]["recipes"]) == sorted(C.RECIPE_IDS)
    for recipe in built["document"]["recipes"].values():
        assert recipe["images"]
        for image in recipe["images"].values():
            assert (built["root"] / image["path"]).exists()
            assert len(image["sha256"]) == 64
            assert image["channels"] == 4


def test_r0_control_emits_the_committed_subject_mask_unchanged(built):
    """The control row's alpha must BE the committed evidence, not a
    fresh extraction that happens to look like it."""
    from factory.rc1.pngio import read_png

    recipe = built["document"]["recipes"]["R0-n1-control"]
    for slot, view in (("front", ViewId.SHEET_FRONT),
                       ("left", ViewId.SHEET_PROFILE)):
        rgba = read_png(built["root"] / recipe["images"][slot]["path"])
        alpha = rgba[:, :, 3] > 127
        committed = SIL.load_masks(view)["masks"][MaskKind.SUBJECT.value]
        assert alpha.shape == committed.shape
        assert np.array_equal(alpha, committed)


def test_r0_and_r1_are_at_the_native_crop_size(built):
    """R1 vs R0 must isolate the PACK. If the canvas moved at the same
    time, the row would measure two things at once."""
    for recipe_id in ("R0-n1-control", "R1-pack-mv"):
        recipe = built["document"]["recipes"][recipe_id]
        assert recipe["canvas"] is None
        for image in recipe["images"].values():
            assert image["size"] == [170, 182]


def test_r1_differs_from_r0_only_by_the_refilled_holes(built):
    """The measured difference between the real pack and the fallback,
    pinned. Anything larger means the pack changed."""
    from factory.rc1.pngio import read_png

    document = built["document"]
    for slot in ("front", "left"):
        r0 = read_png(built["root"] / document["recipes"][
            "R0-n1-control"]["images"][slot]["path"])
        r1 = read_png(built["root"] / document["recipes"][
            "R1-pack-mv"]["images"][slot]["path"])
        assert np.array_equal(r0[:, :, :3], r1[:, :, :3])
        differing = int(((r0[:, :, 3] > 127) != (r1[:, :, 3] > 127)).sum())
        assert 0 < differing <= 32, (
            f"{slot}: {differing} alpha pixels differ; the pack refills "
            f"interior holes and that is expected to be single-digit")


def test_r3_clean_is_byte_identical_to_r2_hires(built):
    """Not a claim -- the emitted files' own hashes.

    R3-clean asks for an accessory matte that the tracked masks make a
    no-op, so its conditioning IS R2's. Recording that as an equivalence
    is what stops N2-D being read as an independent conditioning row.
    """
    recipes = built["document"]["recipes"]
    r2, r3 = recipes["R2-hires-mv"], recipes["R3-clean"]
    assert r3["equivalent_to_recipe"] == "R2-hires-mv"
    for slot in r2["images"]:
        assert r2["images"][slot]["sha256"] == r3["images"][slot]["sha256"]


def test_r2_front_slot_carries_the_high_resolution_view(built):
    """The whole point of the row: the close-up, not the turnaround
    frontal, fills `front`."""
    slots = built["document"]["recipes"]["R2-hires-mv"]["slots"]
    assert slots["front"]["source_view"] == ViewId.SHEET_CLOSEUP.value
    assert slots["front"]["native_size"] == [425, 460]
    assert slots["left"]["source_view"] == ViewId.SHEET_PROFILE.value
    assert slots["front"]["resized"]["stretched"] is False


def test_absent_slots_all_carry_a_reason(built):
    """An absent back view is the difference between a modelled back and
    an invented one."""
    for recipe in built["document"]["recipes"].values():
        absent = recipe["slots_absent"]
        assert set(absent) == set(C.SLOTS) - set(recipe["images"])
        assert all(reason for reason in absent.values())


def test_recipe_digests_are_stable_and_distinct(built, tmp_path):
    again = C.build_recipes(tmp_path / "again", repo_root=REPO_ROOT,
                            pack=built["pack"],
                            pack_root=built["root"].parent / "pack")
    for recipe_id in C.RECIPE_IDS:
        assert (again["recipes"][recipe_id]["recipe_digest"]
                == built["document"]["recipes"][recipe_id]["recipe_digest"])
    digests = {r["recipe_digest"]
               for r in built["document"]["recipes"].values()}
    # R3 shows the same images as R2 but is a different DECLARATION.
    assert len(digests) == len(C.RECIPE_IDS)


# ---------------------------------------------------------------------
# Reference authority
# ---------------------------------------------------------------------


def test_only_the_portrait_row_is_secondary(built):
    recipes = built["document"]["recipes"]
    for recipe_id, recipe in recipes.items():
        expected = (C.SECONDARY_EXPERIMENT if recipe_id == "R4-portrait"
                    else C.PRIMARY)
        assert recipe["reference_authority"] == expected
        assert recipe["may_auto_promote"] is False


def test_the_portrait_row_is_refused_with_its_numbers(built):
    """Fail-closed. The recipe is still EMITTED -- seeing the refused
    matte costs no GPU time -- but it is not generated from, and the
    refusal carries the measurement rather than an opinion."""
    recipe = built["document"]["recipes"]["R4-portrait"]
    assert recipe["refused"] is True
    assert recipe["alpha_cut"] is False
    assert recipe["generate"] is False
    evidence = recipe["slots"]["front"]["alpha_evidence"]
    assert evidence["failures"]
    assert evidence["stability_floors"]["iou_at_t_lo"] > 0
    assert evidence["iou_at_t_lo"] < evidence["stability_floors"][
        "iou_at_t_lo"]


def test_rights_are_two_separate_gates(built):
    rights = built["document"]["rights"]
    assert rights["mode"] == "OWNED_ORIGINAL"
    assert rights["exact_reproduction"] is False
    assert rights["commercial_use_cleared"] is False
    assert rights["originality_constraint"]
    assert "never overrides" in built["document"]["rights_note"]


def test_the_recipe_sheet_shows_every_recipe_including_refused_ones(built,
                                                                    tmp_path):
    from factory.rc1.pngio import read_png_info

    path = C.recipe_sheet(built["document"], built["root"],
                          tmp_path / "sheet.png")
    info = read_png_info(path)
    assert info["width"] > 0 and info["height"] > 0
    # one row per recipe, refused ones included
    assert info["height"] > len(C.RECIPE_IDS) * 300
