"""Two contracts, and the split is the whole design.

A single contract demanding UV occupancy before any surface exists is
unsatisfiable, and the only way to make it pass is to write numbers
nobody measured. So the pre-authoring geometry contract gates T4-T6, the
post-authoring surface contract gates T7, and neither can be satisfied
with the other's evidence.

Negative fixtures throughout: each is a contract that WOULD have let the
head, the hands and the body invent their own seams, refused before any
geometry exists to carry the mistake.
"""
from __future__ import annotations

import copy
import math

import pytest

from factory.components import interfacecontract as I
from factory.qa import measuredfacts


def _env(receipt="r1"):
    return {
        "schema": measuredfacts.ENVELOPE_SCHEMA,
        "receipt_path": f"docs/r14/evidence/phase-2/facts/{receipt}.json",
        "receipt_sha256": ("a" * 63) + receipt[-1],
        "candidate_path": "builds/_work/x/rigged.blend",
        "candidate_sha256": "c" * 64,
        "input_geometry_path": "builds/_vault/model.glb",
        "input_geometry_sha256": "d" * 64,
        "instrument": "whole_character_interfaces",
        "instrument_version": "1",
        "operation_id": "op-1",
    }


def _circle(n, radius, z, *, phase=0.0):
    return [[round(radius * math.cos(phase + 2 * math.pi * i / n), 9),
             round(radius * math.sin(phase + 2 * math.pi * i / n), 9),
             float(z)] for i in range(n)]


def _loop(points, *, source="approved_glb"):
    return {
        "ordered_points_m": points,
        "vertex_count": len(points),
        "centroid_m": [0.0, 0.0, points[0][2]],
        "normal": [0.0, 0.0, 1.0],
        "perimeter_mm": 1234.5,
        "planarity_error_mm": 0.0001,
        "source_triangles": [11, 12, 13],
        "digest": I.loop_digest(points),
        "closed": True,
        "self_intersecting": False,
        "shape_source": source,
    }


def _seam(points, regions, receipt, **over):
    loop = _loop(points)
    loop.update(over.pop("loop", {}))
    return {
        "measurement": _env(receipt),
        "loop": loop,
        "consumed_by": {r: {"digest": loop["digest"],
                            "vertex_count": loop["vertex_count"]}
                        for r in regions},
        **over,
    }


TARGETS = {"head-face-ears": 18300, "hands-digits": 11000,
           "torso-back-pelvis": 6058, "thighs-knees": 8122,
           "lower-legs-ankles-feet": 6981, "upper-arms-elbows": 5400,
           "forearms-wrists": 5509, "neck-shoulders": 3484, "tail": 3641}


@pytest.fixture
def pre():
    return {
        "schema": I.PRE_SCHEMA,
        "interfaces": {
            "frame": {"measurement": _env("r6"),
                      "candidate_to_master_offset_m":
                          [0.000426, 0.134623, 0.950155]},
            "neck": _seam(_circle(32, 0.0929, 1.4748),
                          ("head-face-ears", "neck-shoulders"), "r1"),
            "wrist-left": _seam(_circle(24, 0.0379, 0.9375),
                                ("forearms-wrists", "hands-digits"), "r2"),
            "wrist-right": _seam(_circle(24, 0.0376, 0.9375, phase=0.1),
                                 ("forearms-wrists", "hands-digits"), "r3"),
            "eye-recess": {"measurement": _env("r4"),
                           "eyes": {"LeftEye": {"radius_m": 0.0115}}},
            "oral-cavity": {"measurement": _env("r5"),
                            "mouth_aperture_in_appearance_authority": False},
            "region-ownership": {
                "loops": ["neck_ring", "wrist_left_ring", "wrist_right_ring"],
                "regions": {"head-face-ears": ["neck_ring"],
                            "hands-digits": ["wrist_left_ring",
                                             "wrist_right_ring"]}},
            "triangle-targets": {"regions": dict(TARGETS),
                                 "reserve": I.RESERVE},
        },
    }


@pytest.fixture
def post():
    def row(receipt, **extra):
        return {"measurement": _env(receipt),
                "measured_from": "authored_surface", **extra}
    return {
        "schema": I.POST_SCHEMA,
        "interfaces": {
            "uv-zones": row("p1", zones={
                "head": {"page": 0, "rect": [0.0, 0.0, 0.5, 0.5]},
                "hands": {"page": 0, "rect": [0.5, 0.0, 1.0, 0.5]},
                "body": {"page": 0, "rect": [0.0, 0.5, 1.0, 1.0]}}),
            "texel-density": row("p2", px_per_m={"head-face-ears": 1400.0,
                                                 "hands-digits": 1200.0,
                                                 "torso-back-pelvis": 900.0}),
            "material-zones": row("p3", zones={"skin": ["head-face-ears"],
                                               "cloth": ["torso-back-pelvis"],
                                               "metal": ["tail"],
                                               "eyes": ["head-face-ears"]}),
            "island-placement": row("p4", islands=[
                {"id": "head", "margin_px": 8},
                {"id": "hand-left", "margin_px": 8}]),
            "bake-interfaces": row("p5", cages={
                "head-face-ears": {"starts_outside_source": True},
                "hands-digits": {"starts_outside_source": True}}),
        },
    }


# --- the split ------------------------------------------------------------

def test_the_two_contracts_carry_disjoint_interfaces():
    assert not (set(I.PRE_AUTHORING_INTERFACES)
                & set(I.POST_AUTHORING_INTERFACES))


def test_the_pre_authoring_contract_never_asks_for_uv_or_texel_data():
    """THE POINT OF THE SPLIT. A UV zone is the area of an atlas an
    AUTHORED surface occupies; demanding one before T4 would force a
    self-reported number."""
    for forbidden in ("uv-zones", "texel-density", "material-zones",
                      "island-placement", "bake-interfaces"):
        assert forbidden not in I.PRE_AUTHORING_INTERFACES


def test_a_complete_pre_authoring_contract_passes(pre):
    assert I.pre_authoring_refusals(pre) == []


def test_a_complete_post_authoring_contract_passes(post):
    assert I.post_authoring_refusals(post) == []


def test_neither_contract_accepts_the_others_document(pre, post):
    assert I.post_authoring_refusals(pre)
    assert I.pre_authoring_refusals(post)


@pytest.mark.parametrize("name", I.PRE_AUTHORING_INTERFACES)
def test_a_pre_contract_missing_any_interface_is_refused(pre, name):
    c = copy.deepcopy(pre)
    del c["interfaces"][name]
    assert any(name in p for p in I.pre_authoring_refusals(c))


@pytest.mark.parametrize("name", I.POST_AUTHORING_INTERFACES)
def test_a_post_contract_missing_any_interface_is_refused(post, name):
    c = copy.deepcopy(post)
    del c["interfaces"][name]
    assert any(name in p for p in I.post_authoring_refusals(c))


# --- a loop is an ordered closed curve, not a band ------------------------

def test_a_band_of_vertices_is_not_a_loop(pre):
    """The refused T3 diagnostic, replayed: 247 vertices near a plane,
    with no order, no closure and no digest."""
    c = copy.deepcopy(pre)
    c["interfaces"]["wrist-left"] = {
        "measurement": _env("r2"),
        "ring": {"centre_m": [0.58, 0.0, 0.94], "radius_m": 0.0379,
                 "vertex_count": 247, "radius_spread_mm": 13.576},
    }
    problems = I.pre_authoring_refusals(c)
    assert any("not a slab of vertices" in p for p in problems)


def test_an_open_curve_is_refused(pre):
    c = copy.deepcopy(pre)
    c["interfaces"]["neck"]["loop"]["closed"] = False
    assert any("not closed" in p for p in I.pre_authoring_refusals(c))


def test_a_self_intersecting_curve_is_refused(pre):
    c = copy.deepcopy(pre)
    c["interfaces"]["neck"]["loop"]["self_intersecting"] = True
    assert any("self-intersect" in p for p in I.pre_authoring_refusals(c))


def test_a_non_planar_plane_section_is_refused(pre):
    c = copy.deepcopy(pre)
    c["interfaces"]["neck"]["loop"]["planarity_error_mm"] = 4.0
    assert any("planarity" in p for p in I.pre_authoring_refusals(c))


def test_a_loop_with_no_source_triangle_lineage_is_refused(pre):
    c = copy.deepcopy(pre)
    c["interfaces"]["neck"]["loop"]["source_triangles"] = []
    assert any("lineage" in p for p in I.pre_authoring_refusals(c))


def test_a_digest_that_is_not_the_digest_of_the_points_is_refused(pre):
    c = copy.deepcopy(pre)
    c["interfaces"]["neck"]["loop"]["digest"] = "f" * 64
    assert any("is not the digest" in p for p in I.pre_authoring_refusals(c))


def test_reversing_the_winding_changes_the_digest(pre):
    points = pre["interfaces"]["neck"]["loop"]["ordered_points_m"]
    assert I.loop_digest(points) != I.loop_digest(list(reversed(points)))


def test_a_loop_too_short_to_be_a_seam_is_refused(pre):
    c = copy.deepcopy(pre)
    c["interfaces"]["neck"]["loop"] = _loop(_circle(4, 0.09, 1.47))
    assert any("is not a loop" in p for p in I.pre_authoring_refusals(c))


# --- both sides consume the identical loop --------------------------------

def test_a_seam_only_one_region_consumes_is_refused(pre):
    c = copy.deepcopy(pre)
    c["interfaces"]["neck"]["consumed_by"] = {
        "head-face-ears": c["interfaces"]["neck"]["consumed_by"][
            "head-face-ears"]}
    problems = I.pre_authoring_refusals(c)
    assert any("a seam with one side" in p for p in problems)


def test_two_regions_consuming_different_digests_are_refused(pre):
    c = copy.deepcopy(pre)
    c["interfaces"]["neck"]["consumed_by"]["neck-shoulders"]["digest"] = \
        "e" * 64
    problems = I.pre_authoring_refusals(c)
    assert any("stitching to different curves" in p for p in problems)


def test_two_regions_consuming_different_vertex_counts_are_refused(pre):
    c = copy.deepcopy(pre)
    c["interfaces"]["neck"]["consumed_by"]["neck-shoulders"][
        "vertex_count"] = 31
    assert any("31 vertices" in p for p in I.pre_authoring_refusals(c))


# --- the GLB owns the cross-sectional shape -------------------------------

def test_a_loop_shaped_by_the_rejected_candidate_surface_is_refused(pre):
    """The old candidate supplies bone anchors and functional
    measurements. Its refused wrist surface may not become the new shape
    authority by the back door of a seam."""
    c = copy.deepcopy(pre)
    c["interfaces"]["wrist-left"]["loop"]["shape_source"] = "candidate"
    problems = I.pre_authoring_refusals(c)
    assert any("owns visible cross-section" in p for p in problems)


# --- the two wrists are two seams -----------------------------------------

def test_the_two_wrists_may_not_be_one_loop(pre):
    c = copy.deepcopy(pre)
    c["interfaces"]["wrist-right"] = copy.deepcopy(
        c["interfaces"]["wrist-left"])
    problems = I.pre_authoring_refusals(c)
    assert any("not a mirror pair" in p for p in problems)


def test_two_wrists_citing_one_receipt_are_refused(pre):
    c = copy.deepcopy(pre)
    c["interfaces"]["wrist-right"]["measurement"]["receipt_sha256"] = \
        c["interfaces"]["wrist-left"]["measurement"]["receipt_sha256"]
    assert any("not a second measurement" in p
               for p in I.pre_authoring_refusals(c))


# --- ownership, targets, reserve ------------------------------------------

def test_a_loop_owned_by_two_regions_is_refused(pre):
    c = copy.deepcopy(pre)
    c["interfaces"]["region-ownership"]["regions"]["hands-digits"].append(
        "neck_ring")
    assert any("owned twice" in p for p in I.pre_authoring_refusals(c))


def test_a_loop_owned_by_nobody_is_refused(pre):
    c = copy.deepcopy(pre)
    c["interfaces"]["region-ownership"]["loops"].append("tail_root")
    assert any("unowned" in p for p in I.pre_authoring_refusals(c))


def test_targets_that_spend_the_reserve_are_refused(pre):
    c = copy.deepcopy(pre)
    c["interfaces"]["triangle-targets"]["regions"]["head-face-ears"] += \
        I.RESERVE
    assert any("reserve" in p for p in I.pre_authoring_refusals(c))


def test_the_targets_and_the_reserve_fit_under_the_ratified_ceiling():
    assert I.REGIONAL_TOTAL + I.RESERVE == I.CEILING == 70000


# --- post-authoring numbers are measurements, never plans -----------------

def test_a_planned_uv_layout_is_refused_as_a_measurement(post):
    c = copy.deepcopy(post)
    c["interfaces"]["uv-zones"]["measured_from"] = "plan"
    problems = I.post_authoring_refusals(c)
    assert any("a plan is not a measurement" in p for p in problems)


def test_overlapping_uv_zones_are_refused(post):
    c = copy.deepcopy(post)
    c["interfaces"]["uv-zones"]["zones"]["hands"] = \
        dict(c["interfaces"]["uv-zones"]["zones"]["head"])
    assert any("overlap" in p for p in I.post_authoring_refusals(c))


def test_zones_on_different_pages_never_overlap(post):
    c = copy.deepcopy(post)
    c["interfaces"]["uv-zones"]["zones"]["hands"] = {
        "page": 1, "rect": [0.0, 0.0, 0.5, 0.5]}
    assert I.post_authoring_refusals(c) == []


def test_wildly_different_texel_density_is_refused(post):
    c = copy.deepcopy(post)
    c["interfaces"]["texel-density"]["px_per_m"]["hands-digits"] = 120.0
    assert any("texel density" in p for p in I.post_authoring_refusals(c))


def test_more_than_four_material_zones_is_refused(post):
    c = copy.deepcopy(post)
    c["interfaces"]["material-zones"]["zones"]["extra"] = ["tail"]
    assert any("material zones" in p for p in I.post_authoring_refusals(c))


def test_an_island_with_no_margin_is_refused(post):
    c = copy.deepcopy(post)
    c["interfaces"]["island-placement"]["islands"][0]["margin_px"] = 0
    assert any("no margin" in p for p in I.post_authoring_refusals(c))


def test_a_bake_cage_that_starts_inside_the_source_is_refused(post):
    c = copy.deepcopy(post)
    c["interfaces"]["bake-interfaces"]["cages"]["head-face-ears"][
        "starts_outside_source"] = False
    assert any("outside the source" in p for p in I.post_authoring_refusals(c))


# --- raising ---------------------------------------------------------------

def test_require_pre_authoring_raises_on_a_contract_that_does_not_bind(pre):
    c = copy.deepcopy(pre)
    del c["interfaces"]["neck"]
    with pytest.raises(I.InterfaceError):
        I.require_pre_authoring(c)


def test_require_post_authoring_raises(post):
    c = copy.deepcopy(post)
    del c["interfaces"]["uv-zones"]
    with pytest.raises(I.InterfaceError):
        I.require_post_authoring(c)
