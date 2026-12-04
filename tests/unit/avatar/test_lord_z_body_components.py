"""The seven body component authors, host-side against a synthetic figure.

Every body author owns exactly its contract region: the vertices its
region rule selects from the master by the foundation's MEASURED
stations and, where a station is UNMEASURED, by a DECISION the rule
records with its reason. Outside that mask nothing moves; an author's
receipt counts unexplained vertices outside the mask and the count is
zero. The seven authors are registered in the closed dispatcher, save
through the writer census's own rules, and render the fixed close-up
and whole-body context cameras clay and textured.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from blender_scripts.authoring.lord_z import body_boards as BB  # noqa: E402
from blender_scripts.authoring.lord_z import body_core as BC  # noqa: E402
from factory.components import catalog  # noqa: E402
from factory.supervisor import census as CENSUS  # noqa: E402
import lordz_synthetic_figure as SF  # noqa: E402

BODY_COMPONENT_IDS = ("torso-back-pelvis", "neck-shoulders", "upper-arms-elbows",
                      "forearms-wrists", "thighs-knees", "lower-legs-ankles-feet",
                      "tail")
FOUNDATION_SHA256 = "f" * 64


@pytest.fixture(scope="module")
def figure():
    return SF.build()


@pytest.fixture(scope="module")
def foundation(figure):
    return SF.foundation_doc(figure)


@pytest.fixture(scope="module")
def regions(figure, foundation):
    return BC.region_masks(figure.points, figure.edges, foundation)


# --- Step 1: every author owns only its contract mask --------------------------------

@pytest.mark.parametrize("component_id", BODY_COMPONENT_IDS)
def test_body_author_owns_only_its_contract_mask(component_id, figure, foundation):
    receipt = BC.run_author(component_id, figure.points, figure.edges, foundation,
                            foundation_sha256=FOUNDATION_SHA256,
                            author=lambda pts, mask: pts + np.where(mask[:, None], 0.001, 0.0))
    assert receipt.unexplained_vertices_outside_mask == 0
    assert receipt.foundation_sha256 == FOUNDATION_SHA256
    assert receipt.component_id == component_id
    assert receipt.vertices_in_mask > 0


@pytest.mark.parametrize("component_id", BODY_COMPONENT_IDS)
def test_an_author_that_moves_outside_its_mask_is_refused(component_id, figure, foundation):
    def rogue(pts, mask):
        out = pts.copy()
        out[~mask] += 0.001
        return out
    with pytest.raises(BC.BodyAuthorError, match="outside"):
        BC.run_author(component_id, figure.points, figure.edges, foundation,
                      foundation_sha256=FOUNDATION_SHA256, author=rogue)


# --- the region rules on the figure ---------------------------------------------------

def _labels_in(figure, mask):
    return set(figure.labels[mask].tolist())


def test_regions_are_disjoint_and_cover_the_anatomy(regions, figure):
    masks = [regions[cid].mask for cid in BODY_COMPONENT_IDS]
    stacked = np.stack(masks)
    assert (stacked.sum(axis=0) <= 1).all(), "two components own one vertex"
    covered = stacked.any(axis=0)
    anatomy = ~np.isin(figure.labels, ["head", "hand-left", "hand-right"])
    assert covered[anatomy].mean() > 0.97


def test_torso_takes_the_trunk_and_nothing_of_arms_tail_or_legs(regions, figure):
    mask = regions["torso-back-pelvis"].mask
    labels = _labels_in(figure, mask)
    assert "torso" in labels and "trousers" in labels
    assert not labels & {"upper-arm-left", "upper-arm-right", "forearm-right",
                         "shin-left", "head", "neck", "hand-left"}
    # the tail above its root station is the pelvis's; below it, the tail's
    tail_in_torso = figure.points[mask & (figure.labels == "tail")][:, 2]
    assert tail_in_torso.size == 0 or tail_in_torso.min() > figure.stations["tail_root"] - 0.006


def test_neck_shoulders_is_the_band_between_the_two_neck_stations(regions, figure):
    labels = _labels_in(figure, regions["neck-shoulders"].mask)
    assert "neck" in labels and "head" not in labels
    z = figure.points[regions["neck-shoulders"].mask][:, 2]
    assert z.min() >= figure.stations["shoulder"] - 1e-9
    assert z.max() <= figure.stations["neck_top"] + 1e-9


@pytest.mark.parametrize("component_id,label", [
    ("upper-arms-elbows", "upper-arm"), ("forearms-wrists", "forearm"),
    ("thighs-knees", "thigh"), ("lower-legs-ankles-feet", "shin")])
def test_bilateral_regions_take_both_sides_separately(component_id, label, regions, figure):
    region = regions[component_id]
    labels = _labels_in(figure, region.mask)
    assert f"{label}-left" in labels and f"{label}-right" in labels
    assert set(region.sides) == {"Left", "Right"}
    assert figure.points[region.sides["Left"]][:, 0].mean() > 0
    assert figure.points[region.sides["Right"]][:, 0].mean() < 0
    assert np.intersect1d(region.sides["Left"], region.sides["Right"]).size == 0


def test_arm_segments_split_at_the_measured_elbow_plane(regions, figure):
    """The plane through the measured elbow centroid: a ring at the very
    joint straddles it, so each segment holds nearly all of its own."""
    upper, fore = regions["upper-arms-elbows"].mask, regions["forearms-wrists"].mask
    for side in ("left", "right"):
        u_lab = figure.labels == f"upper-arm-{side}"
        f_lab = figure.labels == f"forearm-{side}"
        assert (upper & u_lab).sum() >= 0.9 * u_lab.sum()
        assert (fore & f_lab).sum() >= 0.9 * f_lab.sum()
        # the wrist is a DECISION (0.72 of elbow -> arm end); it may clip the
        # wrist end of the hand but never take the hand
        hand = figure.labels == f"hand-{side}"
        assert (fore & hand).sum() < 0.25 * hand.sum()


def test_the_tail_is_the_separate_contour_behind_the_pelvis(regions, figure):
    labels = _labels_in(figure, regions["tail"].mask)
    assert labels == {"tail"}
    assert regions["tail"].mask.sum() >= 0.9 * (figure.labels == "tail").sum()


def test_unmeasured_stations_are_recorded_decisions_with_reasons(regions):
    for cid in ("forearms-wrists", "torso-back-pelvis", "thighs-knees",
                "lower-legs-ankles-feet"):
        decisions = regions[cid].decisions
        assert decisions, cid
        for row in decisions.values():
            assert row["kind"] == "DECISION" and row["why"]
            assert isinstance(row["value"], float)
    assert "wrist" in regions["forearms-wrists"].decisions
    assert "hip" in regions["torso-back-pelvis"].decisions
    assert "knee" in regions["thighs-knees"].decisions
    assert regions["neck-shoulders"].decisions.get("deltoid_plane")
    for cid in BODY_COMPONENT_IDS:
        assert regions[cid].rule


def test_every_region_reports_its_interface_rings(regions, figure):
    torso = regions["torso-back-pelvis"]
    assert set(torso.rings) >= {"neck-torso", "hip-left", "hip-right", "tail-root"}
    for iid in ("neck-torso", "hip-left", "hip-right", "tail-root"):
        assert torso.rings[iid].size > 0, iid
    arms = regions["upper-arms-elbows"].rings
    assert set(arms) >= {"shoulder-left", "elbow-left", "shoulder-right", "elbow-right"}
    for iid in ("elbow-left", "elbow-right", "shoulder-left", "shoulder-right"):
        assert arms[iid].size > 0, iid


# --- refusals of the old defects ---------------------------------------------------------

def test_the_old_elbow_fraction_and_fused_feet_are_refused_by_name():
    with pytest.raises(BC.BodyAuthorError, match="0.43"):
        BC.require_not_old_elbow(0.43)
    assert BC.require_not_old_elbow(0.525) == 0.525
    with pytest.raises(BC.BodyAuthorError, match="fused"):
        BC.require_separate_feet({"left": 1, "right": 1, "components": 1})
    assert BC.require_separate_feet({"left": 1, "right": 1, "components": 2})["components"] == 2
    with pytest.raises(BC.BodyAuthorError, match="overlap"):
        BC.require_tail_attached({"attached_by": "overlap"})


# --- budgets and boards ----------------------------------------------------------------

def test_budget_shares_sum_inside_the_pc_triangle_budget():
    total = sum(BC.TRIANGLE_SHARES.values())
    assert total <= 70_000
    assert set(BC.TRIANGLE_SHARES) == set(catalog.COMPONENT_IDS)
    assert BC.TRIANGLE_SHARES["hands-digits"] == 2 * 7_999
    assert BC.TRIANGLE_SHARES["torso-back-pelvis"] == 12_000     # the exposed chest, abdomen and back


def test_body_boards_are_close_ups_plus_whole_body_context():
    frame = {"origin_m": [0, 0, 0], "up": [0, 0, 1], "forward": [0, -1, 0],
             "side": [1, 0, 0], "extent_m": [0.3, 0.2, 0.5]}
    cams = BB.review_cameras("torso-back-pelvis", frame, body_extent_m=1.9)
    assert set(cams) == set(BB.REQUIRED_CAMERAS)
    assert {"front", "back", "profile-left", "profile-right", "three-quarter",
            "context-front", "context-profile", "context-three-quarter",
            "context-back"} <= set(BB.REQUIRED_CAMERAS)
    boards = BB.required_boards("torso-back-pelvis")
    assert len(boards) == 2 * len(BB.REQUIRED_CAMERAS)
    with pytest.raises(Exception, match="decision"):
        BB.packet_spec(candidate_id="c", defect_id=None, changed=[], remains=[],
                       boards=[], verdict="x")


# --- registration and ownership -------------------------------------------------------

def test_the_seven_authors_are_registered_and_the_core_drives_no_operator():
    report = CENSUS.delegated_dispatch(REPO_ROOT)
    assert report["problems"] == [], report["problems"]
    registry = {(r["action"], r["component"]): r["module"] for r in report["registry"]}
    for cid in BODY_COMPONENT_IDS:
        module = "blender_scripts/authoring/lord_z/" + cid.replace("-", "_") + ".py"
        assert registry[("author-component", cid)] == module, cid
    for helper in ("body_core.py", "body_boards.py"):
        text = (REPO_ROOT / "blender_scripts/authoring/lord_z" / helper).read_text("utf-8")
        assert CENSUS._nested_is_writer(text) is False, helper


# --- the hidden body under the garments -----------------------------------------------

def _clothed_torso(rings=30, segs=48, radius=0.15, z0=-0.4, z1=0.5):
    """A torso cylinder with a garment bulge: on the front (y < 0) between
    z = -0.1 and 0.2 the surface stands 0.03 m proud (the vest), and
    those texels are dark green; everything else is purple skin."""
    pts, rgb = [], []
    for i in range(rings):
        z = z0 + (z1 - z0) * i / (rings - 1)
        for j in range(segs):
            a = 2 * np.pi * j / segs
            garment = (-0.1 < z < 0.2) and (np.sin(a) < -0.3)
            r = radius + (0.03 if garment else 0.0)
            pts.append([r * np.cos(a), r * np.sin(a), z])
            rgb.append([0.1, 0.3, 0.1] if garment else [0.35, 0.25, 0.37])
    return np.asarray(pts), np.asarray(rgb)


def test_skin_is_classified_by_the_masters_purple_and_nothing_else():
    rgb = np.array([[0.35, 0.25, 0.37], [0.1, 0.3, 0.1], [0.8, 0.7, 0.2],
                    [0.02, 0.02, 0.02], [0.34, 0.25, 0.35]])
    skin = BC.skin_mask_by_colour(rgb)
    assert skin.tolist() == [True, False, False, False, True]
    assert BC.SKIN_RULE["why"]


def test_hidden_body_contours_keep_skin_and_inset_the_garment():
    pts, rgb = _clothed_torso()
    skin = BC.skin_mask_by_colour(rgb)
    mask = np.ones(pts.shape[0], dtype=bool)
    body = BC.hidden_body_contours(pts, skin, mask, z_from=-0.4, z_to=0.5,
                                   slices=20, bins=48, garment_inset_m=0.02)
    assert body.radii.shape == (20, 48)
    # skin slices read the measured radius; garment slices come inside it
    top = body.radii[-1]
    assert np.allclose(top, 0.15, atol=0.01)
    mid = body.radii[10]                        # z ~ 0.07: the vest band
    front = mid[body.angles_rad_sin_negative]
    assert front.max() < 0.15 + 0.03 - 0.01     # inset below the cloth
    assert front.min() > 0.12                   # never collapsed
    assert body.garment_fraction > 0.1
    assert body.rule and body.inset_m == 0.02


def test_the_swept_surface_is_one_sheet_with_two_clean_rings():
    pts, rgb = _clothed_torso()
    skin = BC.skin_mask_by_colour(rgb)
    body = BC.hidden_body_contours(pts, skin, np.ones(pts.shape[0], bool),
                                   z_from=-0.4, z_to=0.5, slices=20, bins=48,
                                   garment_inset_m=0.02)
    verts, tris, rings = BC.sweep_surface(body)
    assert verts.shape == (20 * 48, 3) and tris.shape == (19 * 48 * 2, 3)
    loops = BC.boundary_loops(tris, verts.shape[0])
    assert len(loops) == 2 and all(len(l) == 48 for l in loops)
    assert set(rings) == {"bottom", "top"}
    assert abs(verts[rings["top"]][:, 2].mean() - 0.5) < 1e-9
    report = BC.require_manifold_sheet(tris, verts.shape[0], expected_loops=2)
    assert report["non_manifold_edges"] == 0 and report["boundary_loops"] == 2


def test_the_body_axis_ignores_where_the_master_is_dense():
    """The master's point density changes slice to slice (a medallion
    here, a bare chest there). i002's first run took each slice's point
    MEAN as its centre and the rings zig-zagged 33 mm front to back while
    every radius was smooth. The axis must come from the silhouette,
    smoothed along the body, not from where the points happen to be."""
    pts, rgb = _clothed_torso(rings=40, segs=48)
    extra_p, extra_c = [], []
    for i in range(0, 40, 2):                     # every other slice: a dense front patch
        z = -0.4 + 0.9 * i / 39
        for _ in range(30):
            for a in np.linspace(-1.9, -1.2, 12):
                extra_p.append([0.15 * np.cos(a), 0.15 * np.sin(a), z])
                extra_c.append([0.35, 0.25, 0.37])
    pts = np.vstack([pts, np.asarray(extra_p)])
    rgb = np.vstack([rgb, np.asarray(extra_c)])
    skin = BC.skin_mask_by_colour(rgb)
    body = BC.hidden_body_contours(pts, skin, np.ones(pts.shape[0], bool),
                                   z_from=-0.4, z_to=0.5, slices=40, bins=48,
                                   garment_inset_m=0.02, axis_sigma_slices=2.0)
    verts, _tris, _rings = BC.sweep_surface(body)
    rings = verts.reshape(40, 48, 3)
    centres = rings[:, :, :2].mean(axis=1)
    assert np.abs(np.diff(centres, axis=0)).max() < 0.002      # the true axis is straight
    assert np.abs(np.diff(rings, n=2, axis=0)).max() < 0.004    # and the rings do not zig-zag
    assert "axis" in body.rule


def test_skin_outside_the_cloth_that_covers_the_slice_is_not_body():
    """The master's tail root is skin-coloured and stands 60 mm proud of
    the trousers at the lower back; i002's second run measured it as
    body and the back carried a 30 mm lump. Body skin is never OUTSIDE
    the cloth of the same slice and bin: such skin is dropped and the
    bin reads as garment-only."""
    pts, rgb = _clothed_torso(rings=40, segs=48)
    tail_p, tail_c = [], []
    for z in np.linspace(-0.3, -0.15, 8):          # inside the vest band? no: below it
        for a in np.linspace(np.pi / 2 - 0.25, np.pi / 2 + 0.25, 6):
            for r in (0.19, 0.21, 0.23):
                tail_p.append([r * np.cos(a), r * np.sin(a), z])
                tail_c.append([0.35, 0.25, 0.37])
    # trousers over the whole lower band: dark cloth 0.02 proud of the skin
    trouser_p, trouser_c = [], []
    for z in np.linspace(-0.4, -0.12, 14):
        for a in np.linspace(0, 2 * np.pi, 48, endpoint=False):
            trouser_p.append([0.17 * np.cos(a), 0.17 * np.sin(a), z])
            trouser_c.append([0.02, 0.02, 0.02])
    keep = ~((pts[:, 2] < -0.12) & (rgb[:, 0] > 0.3))       # the skin under the trousers is hidden
    pts = np.vstack([pts[keep], np.asarray(trouser_p), np.asarray(tail_p)])
    rgb = np.vstack([rgb[keep], np.asarray(trouser_c), np.asarray(tail_c)])
    skin = BC.skin_mask_by_colour(rgb)
    kw = dict(z_from=-0.4, z_to=0.5, slices=40, bins=48, garment_inset_m=0.02,
              axis_sigma_slices=2.0)
    naive = BC.hidden_body_contours(pts, skin, np.ones(pts.shape[0], bool), **kw)
    body = BC.hidden_body_contours(pts, skin, np.ones(pts.shape[0], bool),
                                   drop_skin_outside_cloth_m=0.005, **kw)
    back = int(round(48 / 4))                                   # +y
    band = (naive.z > -0.3) & (naive.z < -0.15)
    assert naive.radii[band, back].max() > 0.17                 # the naive read carries the tail
    assert body.radii[band, back].max() <= 0.17 - 0.02 + 0.003  # the body sits under the cloth
    assert np.isnan(body.skin_radii[band, back]).all()
    assert "outside the cloth" in body.rule


def test_a_leg_is_swept_about_its_own_smoothed_axis_and_never_widens_below_its_root():
    """Harem cloth flares below the crotch and its points are dense where
    the leaf print is; the thigh under it tapers about a straight axis."""
    pts, rgb = [], []
    for k, z in enumerate(np.linspace(-0.6, -0.5, 12)):
        flare = 0.09 + 0.03 * (-0.5 - z) / 0.1                 # wider going DOWN
        for a in np.linspace(0, 2 * np.pi, 40, endpoint=False):
            pts.append([0.1 + flare * np.cos(a), flare * np.sin(a), z])
            rgb.append([0.02, 0.02, 0.02])
        if k % 2:
            for _ in range(20):
                for a in np.linspace(-1.8, -1.3, 8):
                    pts.append([0.1 + flare * np.cos(a), flare * np.sin(a), z])
                    rgb.append([0.02, 0.02, 0.02])
    pts, rgb = np.asarray(pts), np.asarray(rgb)
    leg = BC.leg_contours(pts, np.ones(pts.shape[0], bool), z_from=-0.6, z_to=-0.505,
                          slices=6, bins=32, garment_inset_m=0.025, side_sign=1.0,
                          axis_sigma_slices=1.5, taper=True)
    assert np.abs(np.diff(leg.centres, axis=0)).max() < 0.002
    per_slice = leg.radii.max(axis=1)                           # z ascending: root first
    assert np.all(np.diff(per_slice) >= -1e-9)                  # never wider lower down
    assert per_slice[0] <= per_slice[-1] + 1e-9
    assert "taper" in leg.rule and "axis" in leg.rule


def test_the_thigh_envelope_is_the_farthest_ring_hit_along_each_trunk_ray():
    """Rays from the trunk centre through two thigh rings: the envelope
    the pelvis must flow into. A ray between the legs hits nothing and
    is filled from its neighbours."""
    a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    left = np.c_[0.09 + 0.05 * np.cos(a), 0.05 * np.sin(a)]
    right = np.c_[-0.09 + 0.05 * np.cos(a), 0.05 * np.sin(a)]
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    env = BC.ring_envelope(np.array([0.0, 0.0]), angles, [left, right])
    assert env.shape == (16,)
    assert abs(env[0] - 0.14) < 0.003 and abs(env[8] - 0.14) < 0.003   # +x, -x: the outer thigh
    assert not np.isnan(env).any()                                     # the midline is filled
    assert abs(env[4] - 0.05) < 0.003 and abs(env[12] - 0.05) < 0.003  # bridged, not the V
    hull = BC.convex_hull_xy(np.vstack([left, right]))
    assert hull.shape[0] >= 4 and abs(hull[:, 0]).max() < 0.14 + 1e-9


# --- authored anatomy: a smooth displacement field ------------------------------------

def test_the_anatomy_field_is_smooth_mirrored_and_made_of_recorded_forms():
    """Every form is a DECISION with a reason; the field is an exact
    mirror about the front-back plane; a blob peaks at its centre and a
    groove is negative; and it is smooth at the body's resolution."""
    u = np.linspace(0, 1, 129)
    theta = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    field = BC.anatomy_field(u, theta)                      # (129, 180) millimetres
    assert field.shape == (129, 180)
    for form in BC.ANATOMY_FORMS:
        assert form["kind"] == "DECISION" and form["why"] and form["name"], form
    # mirror: theta -> pi - theta
    mirrored = BC.anatomy_field(u, np.pi - theta)
    assert np.allclose(field, mirrored, atol=1e-9)
    front = int(np.argmin(np.abs(theta - 3 * np.pi / 2)))
    back = int(np.argmin(np.abs(theta - np.pi / 2)))
    k79 = int(np.argmin(np.abs(u - 0.79)))
    pec = int(np.argmin(np.abs(np.degrees(theta) - (360 - 68))))
    assert field[k79, pec] > field[k79, front] + 4            # a pectoral beside the sternum
    k13 = int(np.argmin(np.abs(u - 0.13)))
    glute = int(np.argmin(np.abs(np.degrees(theta) - 62)))
    assert field[k13, glute] > field[k13, back] + 8            # a glute beside the cleft
    assert field[k13, back] < 0                                # the cleft is a groove
    du = np.abs(np.diff(field, n=2, axis=0)).max()             # per (1/128) of the body
    assert du < 0.7                                            # < 2.8 mm per 16 mm slice^2
    assert np.abs(field).max() <= 12.0


def test_mirror_symmetric_contours_average_left_and_right():
    pts, rgb = _clothed_torso(rings=30, segs=48)
    pts[:, 0] = np.where(pts[:, 0] > 0, pts[:, 0] * 1.1, pts[:, 0])   # a lopsided master
    skin = BC.skin_mask_by_colour(rgb)
    body = BC.hidden_body_contours(pts, skin, np.ones(pts.shape[0], bool),
                                   z_from=-0.4, z_to=0.5, slices=20, bins=48,
                                   garment_inset_m=0.02, axis_sigma_slices=2.0)
    sym = BC.mirror_symmetric(body)
    bins = sym.radii.shape[1]
    for i in range(bins):
        j = (bins // 2 - i) % bins
        assert np.allclose(sym.radii[:, i], sym.radii[:, j])
    assert np.abs(sym.centres[:, 0]).max() < 1e-12
    assert np.allclose(sym.centres[:, 1], body.centres[:, 1])
    assert "mirror" in sym.rule
    with pytest.raises(BC.BodyAuthorError):
        BC.mirror_symmetric(BC.HiddenBody(body.z, np.linspace(0, 2 * np.pi, 47, endpoint=False),
                                          body.centres, body.radii[:, :47], body.skin_radii[:, :47],
                                          body.garment_radii[:, :47], 1.0, 0.02, "odd"))


def test_a_leg_is_mirrored_and_moved_to_the_gap():
    pts, rgb = [], []
    for z in np.linspace(-0.6, -0.5, 8):
        for a in np.linspace(0, 2 * np.pi, 40, endpoint=False):
            pts.append([0.15 + 0.10 * np.cos(a), 0.02 + 0.12 * np.sin(a), z])
            rgb.append([0.02, 0.02, 0.02])
    pts = np.asarray(pts)
    left = BC.leg_contours(pts, np.ones(pts.shape[0], bool), z_from=-0.6, z_to=-0.505,
                           slices=6, bins=32, garment_inset_m=0.025, side_sign=1.0,
                           axis_sigma_slices=1.5, taper=True)
    moved = BC.place_leg(left, inner_gap_m=0.02, side_sign=1.0)
    ring = moved.centres[-1] + moved.radii[-1][:, None] * np.c_[np.cos(moved.angles),
                                                                 np.sin(moved.angles)]
    assert abs(ring[:, 0].min() - 0.01) < 1e-9                 # the inner side sits at half the gap
    assert np.allclose(moved.radii, left.radii)                # the shape is untouched
    # pressed against its neighbour the thigh root is D-shaped: the
    # inner face is FLAT at half the gap over a chord, not a tangent point
    flat = BC.place_leg(left, inner_gap_m=0.02, side_sign=1.0, inner_flat_m=0.03)
    for k in range(flat.radii.shape[0]):
        r = flat.centres[k] + flat.radii[k][:, None] * np.c_[np.cos(flat.angles),
                                                              np.sin(flat.angles)]
        assert abs(r[:, 0].min() - 0.01) < 1e-9
        assert (np.abs(r[:, 0] - 0.01) < 1e-9).sum() >= 5      # a flat face
        assert (r[:, 0] >= 0.01 - 1e-9).all()
    assert "flat" in flat.rule
    right = BC.mirror_leg(moved)
    ring_r = right.centres[-1] + right.radii[-1][:, None] * np.c_[np.cos(right.angles),
                                                                   np.sin(right.angles)]
    assert np.allclose(np.sort(ring_r[:, 0]), np.sort(-ring[:, 0]))
    assert np.allclose(np.sort(ring_r[:, 1]), np.sort(ring[:, 1]))
    assert "mirror" in right.rule


# --- the source bound: rays onto the master's own surface --------------------------------

def _tube_mesh(radius_fn, z0, z1, rings=40, segs=64, colour=None):
    pts, faces, rgb = [], [], []
    for z in np.linspace(z0, z1, rings):
        for j in range(segs):
            a = 2 * np.pi * j / segs
            r = radius_fn(np.degrees(a), z)
            pts.append([r * np.cos(a), r * np.sin(a), z])
            rgb.append(colour(np.degrees(a), z) if colour else [0.35, 0.25, 0.37])
    for k in range(rings - 1):
        for j in range(segs):
            a, b = k * segs + j, k * segs + (j + 1) % segs
            c, d = (k + 1) * segs + j, (k + 1) * segs + (j + 1) % segs
            faces += [[a, b, c], [b, d, c]]
    return np.asarray(pts), np.asarray(faces, dtype=np.int64), np.asarray(rgb)


def test_rays_from_the_axis_sample_the_source_surface_and_its_colour_class():
    """The sampled radius is the SURFACE at that angle and height, not a
    bin median; an outer garment shell over the skin is the farthest
    hit and reads as garment."""
    def r_skin(deg, z):
        return 0.15 + 0.01 * np.cos(np.radians(3 * deg)) + 0.02 * z
    pts, faces, rgb = _tube_mesh(r_skin, -0.5, 0.5)
    # a garment shell over the front between z 0 and 0.2, 30 mm proud
    g_pts, g_faces, g_rgb = _tube_mesh(lambda d, z: r_skin(d, z) + 0.03, 0.0, 0.2, rings=8,
                                      colour=lambda d, z: [0.1, 0.3, 0.1])
    front = np.sin(np.radians(np.degrees(np.arctan2(g_pts[:, 1], g_pts[:, 0])))) < -0.3
    keep_faces = g_faces[front[g_faces].all(axis=1)]
    P = np.vstack([pts, g_pts]); F = np.vstack([faces, keep_faces + pts.shape[0]])
    C = np.vstack([rgb, g_rgb])
    skin = BC.skin_mask_by_colour(C)
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    zs = np.array([-0.3, 0.1, 0.4])
    sample = BC.ray_sample_rings(P, F, skin, np.zeros((3, 2)), angles, zs, band_m=0.03)
    assert sample.radii.shape == (3, 48) and np.isfinite(sample.radii).all()
    expect = np.array([[r_skin(np.degrees(a), z) for a in angles] for z in zs])
    bare = np.ones_like(expect, dtype=bool)
    bare[1] = np.sin(angles) >= -0.3
    assert np.abs(sample.radii - expect)[bare].max() < 0.0005
    assert sample.skin[bare].all()
    assert (~sample.skin[1][~bare[1]]).all()
    assert np.abs(sample.radii[1][~bare[1]] - (expect[1][~bare[1]] + 0.03)).max() < 0.0005
    # with prefer_skin the skin the ray also met, behind the shell, is the surface
    behind = BC.ray_sample_rings(P, F, skin, np.zeros((3, 2)), angles, zs, band_m=0.03,
                                 prefer_skin=True)
    assert np.abs(behind.radii - expect).max() < 0.0005 and behind.skin.all()


def test_the_authored_angular_grid_is_dense_front_and_back_and_a_mirror_of_itself():
    deg = np.degrees(BC.authored_angles(front_step_deg=3.0, flank_step_deg=8.0))
    assert np.all(np.diff(deg) > 0) and deg[0] >= 0 and deg[-1] < 360
    reflected = np.sort((180.0 - deg) % 360.0)
    assert np.allclose(reflected, deg, atol=1e-9)
    step = np.diff(np.concatenate([deg, [deg[0] + 360.0]]))
    front = (deg > 240) & (deg < 300)
    flank = (deg > 330) | (deg < 30)
    assert step[front].max() <= 3.0 + 1e-9 and step[flank].min() >= 8.0 - 1e-9
    assert len(deg) % 2 == 0


def test_mirror_symmetric_accepts_a_non_uniform_grid_that_reflects_onto_itself():
    angles = BC.authored_angles(front_step_deg=3.0, flank_step_deg=8.0)
    bins = len(angles)
    z = np.linspace(0, 1, 5)
    radii = np.tile(0.1 + 0.01 * np.cos(angles - 0.4), (5, 1))
    body = BC.HiddenBody(z, angles, np.zeros((5, 2)), radii, np.full_like(radii, np.nan),
                         np.full_like(radii, np.nan), 1.0, 0.0, "t")
    sym = BC.mirror_symmetric(body)
    j = BC.reflection_index(angles)
    assert np.allclose(sym.radii, sym.radii[:, j])
    assert bins == len(j)


def test_occluded_cells_borrow_their_exposed_mirror_then_join_the_skin_continuously():
    angles = BC.authored_angles(front_step_deg=3.0, flank_step_deg=8.0)
    B = len(angles)
    S = 12
    zs = np.linspace(0.0, 0.11, S)
    skin_r = np.full((S, B), 0.15)
    garment_r = skin_r + 0.03
    exposed = np.ones((S, B), dtype=bool)
    deg = np.degrees(angles)
    d = (deg + 90.0 + 180.0) % 360.0 - 180.0
    # the right lapel covers 20..46 deg from the front midline on ALL rows;
    # the left lapel covers -46..-20 only on the upper half
    exposed[:, (d > 20) & (d < 46)] = False
    exposed[S // 2:, (d < -20) & (d > -46)] = False
    # the trousers cover everything below row 3 (both sides)
    exposed[:3, :] = False
    radii = np.where(exposed, skin_r, garment_r)
    out = BC.reconstruct_occluded(radii, exposed, zs, angles, nominal_inset_m=0.015,
                                  reach_m=0.08)
    j = BC.reflection_index(angles)
    right = (d > 20) & (d < 46)
    lower = (np.arange(S) < S // 2) & (np.arange(S) >= 3)     # above the trousers
    # the right lapel's lower cells borrow the left side's skin
    assert np.allclose(out.radii[lower][:, right], 0.15, atol=1e-9)
    assert out.mirrored_cells == int((lower[:, None] & right[None, :] & (np.arange(S)[:, None] >= 3)).sum())
    # the trousers rows: the skin continued, inside the cloth, no step
    assert (out.radii[:3] <= 0.18 - 0.015 + 1e-9).all()
    assert (out.radii[:3] >= 0.15 - 1e-6).all()
    assert abs(out.radii[2, 0] - out.radii[3, 0]) < 0.003
    assert "mirror" in out.rule and "continu" in out.rule


def test_the_harmonic_fill_bridges_a_hole_between_shown_skin_and_extends_an_open_edge():
    S, B = 10, 24
    v = np.full((S, B), 0.15)
    v[:, 6:12] = 0.13                                        # a dent in the skin
    known = np.ones((S, B), dtype=bool)
    known[3:7, 4:14] = False                                 # a hole across the dent's edge
    known[:2, :] = False                                     # an open edge below
    filled = BC.harmonic_fill(v, known)
    assert np.allclose(filled[known], v[known])
    assert filled[5, 9] < 0.145 and filled[5, 9] > 0.128   # the dent is continued, not flattened
    assert np.abs(filled[1] - filled[2]).max() < 0.01        # the open edge extends its neighbour, smoothly
    assert np.all(np.isfinite(filled))


def test_lateral_clamp_makes_flat_shoulder_interfaces():
    pts, rgb = _clothed_torso(radius=0.30)
    skin = BC.skin_mask_by_colour(rgb)
    body = BC.hidden_body_contours(pts, skin, np.ones(pts.shape[0], bool),
                                   z_from=-0.4, z_to=0.5, slices=10, bins=48,
                                   garment_inset_m=0.02, clamp_x_above_z=0.0,
                                   clamp_x_m=0.2)
    verts, _tris, _rings = BC.sweep_surface(body)
    upper = verts[verts[:, 2] > 0.05]
    assert np.abs(upper[:, 0]).max() <= 0.2 + 1e-9
    lower = verts[verts[:, 2] < -0.05]
    assert np.abs(lower[:, 0]).max() > 0.28


# --- corrections run only through the closed iterations table ----------------------

def test_a_later_iteration_without_a_wired_correction_is_refused():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "lord_z_component_stage",
        REPO_ROOT / "blender_scripts/authoring/lord_z_component_stage.py")
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    assert isinstance(stage.ITERATIONS, dict)
    with pytest.raises(SystemExit, match="no correction is wired"):
        stage.dispatch({"action": "author-component", "component": "torso-back-pelvis",
                        "sequence": 99})
    for key, fn in stage.ITERATIONS.items():
        assert isinstance(key, tuple) and len(key) == 2 and callable(fn)
    with pytest.raises(BC.BodyAuthorError, match="no correction is wired"):
        BC.run_component({"sequence": 99, "defect_id": "d"}, "torso-back-pelvis",
                         ops=None, staging=".")
    with pytest.raises(BC.BodyAuthorError, match="defect"):
        BC.run_component({"sequence": 99, "_correction": lambda *a, **k: {}},
                         "torso-back-pelvis", ops=None, staging=".")


# --- what the first hidden body showed on the real master ---------------------------------

def test_a_garment_only_band_between_skin_bands_follows_the_skin_not_the_ornament():
    """i001 on the master: at the neck base the collar ornament stands
    ~4 cm off the neck, so `garment - inset` made a lip wider than the
    neck between the exposed neck above and the exposed chest below. A
    garment-only bin bracketed by skin above and below is bounded by the
    skin interpolated along z."""
    pts, rgb = [], []
    for i in range(40):
        z = -0.4 + 0.9 * i / 39
        for j in range(48):
            a = 2 * np.pi * j / 48
            collar = 0.20 < z < 0.30                     # an ornament all the way round
            r = (0.12 if z > 0.30 else 0.15) + (0.05 if collar else 0.0)
            pts.append([r * np.cos(a), r * np.sin(a), z])
            rgb.append([0.8, 0.7, 0.2] if collar else [0.35, 0.25, 0.37])
    pts, rgb = np.asarray(pts), np.asarray(rgb)
    skin = BC.skin_mask_by_colour(rgb)
    body = BC.hidden_body_contours(pts, skin, np.ones(pts.shape[0], bool),
                                   z_from=-0.4, z_to=0.5, slices=40, bins=48,
                                   garment_inset_m=0.015)
    collar_rows = body.radii[(body.z > 0.20) & (body.z < 0.30)]
    assert collar_rows.max() <= 0.15 + 0.005      # no lip wider than the chest below
    assert collar_rows.min() >= 0.12 - 0.005      # no narrower than the neck above


def test_the_skin_material_colour_is_the_texels_colour_in_linear_space():
    assert np.allclose(BC.srgb_to_linear([0.0, 1.0, 0.04045]), [0.0, 1.0, 0.04045 / 12.92])
    lin = BC.srgb_to_linear([0.349, 0.251, 0.349])
    assert 0.09 < lin[0] < 0.11 and 0.045 < lin[1] < 0.06


# --- authored anatomy: template, smoothing, branching sweep --------------------------

def test_anatomy_bumps_sit_where_their_decisions_say():
    theta = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    back = np.argmin(np.abs(theta - np.pi / 2))
    front = np.argmin(np.abs(theta - 3 * np.pi / 2))
    side = 0
    m = BC.anatomy_multiplier(0.12, theta)               # the glutes' peak
    assert m[back] > 1.05 and abs(m[front] - 1.0) < 1e-6
    m = BC.anatomy_multiplier(0.45, theta)               # lumbar
    assert m[back] < 0.97 and abs(m[front] - 1.0) < 1e-6
    m = BC.anatomy_multiplier(0.76, theta)               # pectorals
    assert m[front] > 1.02
    m = BC.anatomy_multiplier(0.14, theta)               # pelvis width, both sides
    assert m[side] > 1.03 and m[180] > 1.03
    m = BC.anatomy_multiplier(0.0, theta)                # groin tuck
    assert m[front] < 0.96
    assert np.allclose(BC.anatomy_multiplier(0.6, theta), 1.0, atol=0.02)
    for spec in BC.ANATOMY_DECISIONS.values():
        assert spec["kind"] == "DECISION" and spec["why"]


def test_gaussian_smoothing_removes_a_terrace_without_moving_a_plateau():
    v = np.zeros((40, 4))
    v[20:, :] = 0.02                                     # a step of 2 cm
    s = BC.gaussian_smooth_along(v, sigma=3.0)
    assert np.abs(np.diff(s, n=2, axis=0)).max() < 0.002
    assert abs(s[0, 0]) < 1e-6 and abs(s[-1, 0] - 0.02) < 1e-6
    ring = np.zeros((1, 36)); ring[0, 0] = 1.0
    r = BC.circular_gaussian_smooth(ring, 1.0)
    assert abs(r.sum() - 1.0) < 1e-9 and r[0, 35] > 0 and r[0, 1] > 0


def _trunk_and_legs():
    crotch = -0.5
    pts, rgb = [], []
    for z in np.linspace(crotch, 0.5, 60):
        for j in range(48):
            a = 2 * np.pi * j / 48
            pts.append([0.15 * np.cos(a), 0.15 * np.sin(a), z]); rgb.append([0.35, 0.25, 0.37])
    for z in np.linspace(crotch - 0.1, crotch - 0.005, 10):
        for sx in (1.0, -1.0):
            for j in range(24):
                a = 2 * np.pi * j / 24
                pts.append([sx * 0.08 + 0.07 * np.cos(a), 0.07 * np.sin(a), z]); rgb.append([0.1, 0.3, 0.1])
    return np.asarray(pts), np.asarray(rgb), crotch


def test_the_branching_sweep_is_one_sheet_with_three_loops_and_consistent_winding():
    pts, rgb, crotch = _trunk_and_legs()
    skin = BC.skin_mask_by_colour(rgb)
    trunk_mask = pts[:, 2] >= crotch
    trunk = BC.hidden_body_contours(pts, skin, trunk_mask, z_from=crotch + 0.01, z_to=0.5,
                                    slices=30, bins=48, garment_inset_m=0.015)
    legs = {side: BC.leg_contours(pts, pts[:, 2] < crotch, z_from=crotch - 0.08,
                                  z_to=crotch - 0.01, slices=6, bins=24,
                                  garment_inset_m=0.01, side_sign=sign)
            for side, sign in (("Left", 1.0), ("Right", -1.0))}
    verts, tris, rings = BC.branching_sweep(trunk, legs)
    report = BC.require_manifold_sheet(tris, verts.shape[0], expected_loops=3)
    assert report["boundary_loops"] == 3
    assert set(rings) == {"neck-torso", "hip-left", "hip-right"}
    assert verts[rings["hip-left"]][:, 0].min() > 0 > verts[rings["hip-right"]][:, 0].max()
    assert np.intersect1d(rings["hip-left"], rings["hip-right"]).size == 0
    # every interior edge is traversed in both directions exactly once
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    keys = e[:, 0] * verts.shape[0] + e[:, 1]
    _u, counts = np.unique(keys, return_counts=True)
    assert counts.max() == 1, "a directed edge appears twice: inconsistent winding"
    # outward: face normals point away from the centroid on average
    normals = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    outward = np.einsum("ij,ij->i", normals, verts[tris].mean(axis=1) - verts.mean(axis=0))
    assert (outward > 0).mean() > 0.9


def test_the_junction_loft_survives_a_notched_ring():
    """The real pelvis front is notched at the groin; an angular loft
    skipped its edges and left holes. The arc-length loft closes it."""
    ang = np.linspace(-np.pi / 2, np.pi / 2, 40)
    r = 0.15 - 0.04 * np.exp(-((ang + np.pi / 2) / 0.25) ** 2)   # a notch at the front end
    arc = np.c_[r * np.cos(ang), r * np.sin(ang), np.zeros(40)]
    seam = np.array([[0.0, y, -0.01] for y in np.linspace(0.15, -0.11, 9)[1:-1]])
    ring_a = np.vstack([arc, seam])
    ring_b = np.array([[0.08 + 0.07 * np.cos(a), 0.07 * np.sin(a), -0.03]
                       for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)])
    tris = BC.loft_by_arclength(ring_a, ring_b, np.array([0.0, 0.0, 1.0]))
    pts = np.vstack([ring_a, ring_b])
    report = BC.require_manifold_sheet(tris, pts.shape[0], expected_loops=2)
    assert sorted(report["boundary_vertices"]) == [24, ring_a.shape[0]]
    assert tris.shape[0] == ring_a.shape[0] + 24
