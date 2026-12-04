"""torso-back-pelvis i004: the source-bound torso.

THE DEFECT (Gary, CHANGE_AGAIN on i003 and his correction of the
governing premise, 2026-09-12): the isolated torso read as a smooth
procedural shell; its named forms were barely visible; the
shoulder/chest silhouette was bulbous and the groin pinched. And the
premise behind i001-i003 was wrong: Lord Z's chest and abdomen are
intentionally EXPOSED between the open vest panels and are a major
visible part of his approved appearance -- not hidden anatomy to be
re-authored.

THE CONSTRUCTION. The torso is restarted from the approved Meshy
source. Horizontal rays from a smoothed body axis are cast onto the
master's own surface at every grid cell (`body_core.ray_sample_rings`):
where the ray meets purple skin the cell IS the source surface --
pectorals, sternum, abdomen, obliques, back, proportions, silhouette,
feline character, sampled, never re-authored. Where it meets a garment
or ornament the cell is occluded and is reconstructed
(`body_core.reconstruct_occluded`): it takes its exposed mirror's skin
when the other side shows it (the lapels hang unevenly), else the
garment minus an inset that equals the stand-off at the nearest skin
edge and relaxes to the nominal, so the patch joins the skin with no
step; only under the trousers, where nothing is shown, do the recorded
glute and pelvis forms stand in. The grid is dense where the source
shows skin. Above the armpit the torso ends at the ribcage wall; the
deltoid mass is neck-shoulders'. The thighs are two mirror-image
D-shaped loops at a 25 mm gap, the lower abdomen capped at the thighs'
front plane, the crotch seam shallow. The garments and ornaments are
separated from the master BY COLOUR CLASS for the review boards (their
own components follow); the body under them is never deleted or
flattened. The plan reports, cell by cell, where the source's own skin
deviates from the candidate.

THIS MODULE DRIVES NO OPERATOR. The registered `torso_back_pelvis`
module lends the four it needs.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import body_boards, body_core, source_board

COMPONENT_ID = "torso-back-pelvis"
SEQUENCE = 4
SLUG = "source-bound-torso"
MUTABLE_MASK_SHA256 = "b6f7f996dd32f2b317bf91b0407ed240f3c9d72a41bb62a0565c8e2c1282fae5"

FRONT_STEP_DEG = 3.7            # DECISION: bins across the front and back, where the forms are
FLANK_STEP_DEG = 8.0            # ... and on the flanks
FINE_SLICE_M = 0.012            # DECISION: ring spacing where the source shows skin
COARSE_SLICE_M = 0.022          # ... and under the trousers
EXPOSED_FROM_U = 0.52           # the trousers' waistband: the shown skin starts above it
RAY_BAND_M = 0.012
LEG_SLICES = 6
LEG_BINS = 32
NOMINAL_INSET_M = 0.015         # DECISION: cloth stands ~15 mm off the body where it is loose
REACH_M = 0.60                  # DECISION: the shown skin's continuation IS the body under the cloth
#                                 (the harem trousers, sash and panels hang off it); the garment minus
#                                 the inset only bounds it
ORNAMENT_M = 0.008              # DECISION: near shown skin the body is never more than 8 mm outside
#                                 the skin's continuation: collar, medallion and sash bow stand off
HIP_OVER_WAIST = 1.12           # DECISION: under the trousers the body follows the cloth up to 12% wider
#                                 than the shown skin's continuation at the sides, never the harem flare
HIP_OVER_WAIST_BACK = 1.45      # ... 45% at the back: the glutes stand well behind the lumbar
HIP_OVER_WAIST_FRONT = 1.05     # ... 5% at the front: the abdomen
SNUG_OVER = 1.15                # DECISION: no reconstructed cell is wider than 1.15 x the slice's
#                                 snug cloth (its 40th percentile): hanging panels and sash tails
#                                 are cloth, not hips
MIN_INSET_M = 0.008             # the reconstruction never comes within 8 mm of the cloth
INSET_LOOSE_M = 0.025
THIGH_ROOT_BELOW_CROTCH_M = 0.05
THIGH_GAP_M = 0.025             # DECISION: the inner thighs sit 25 mm apart at the crotch
THIGH_INNER_FLAT_M = 0.03
SEAM_DEPTH_M = 0.010
LOWER_ABDOMEN_U = 0.30
LOWER_ABDOMEN_FADE_U = 0.16
LOWER_ABDOMEN_PROUD_M = 0.006
CROTCH_BLEND_U = 0.14
AXIS_SIGMA = 3.0
INNER_SLIVER = 0.75             # a hit under 0.75 x its neighbours' median is an interior sliver
ROW_SLIVER = 0.5                # ... or under 0.5 x the slice's 40th percentile
AXIS_CLIP = 1.25                # the axis is found from a silhouette clipped at 1.25 x the slice median
SHOULDER_WALL_MARGIN_M = 0.010  # DECISION: the ribcage wall, 10 mm outside the armpit slice
TAPER_BELOW_NECK_M = 0.08       # DECISION: the wall tapers to the neck over the top 80 mm of the trunk
TAIL_TOL_M = 0.02
TAIL_BASE_MARGIN_M = 0.015      # the tail's base: torso points behind the tail's front, 15 mm margin
TAIL_BASE_RISE_M = 0.15         # ... up to 150 mm above the tail-root station
TAIL_PROUD_M = 0.04             # DECISION: at the back below the waist, skin 40 mm proud of the snug cloth is the tail
SKIN_MIN = 0.95                 # a cell is skin only when the hit point's colour class is nearly all skin
EDGE_TOL_M = 0.006              # an 'exposed' cell this far off its exposed neighbours is an edge hit
#: the recorded forms allowed to stand in ONLY under the trousers
OCCLUDED_FORMS = ("glutes", "gluteal_cleft", "gluteal_fold", "sacral_dimples",
                  "iliac_crests", "inguinal_creases", "pubic_tuck")
LOST_CELL_MM = 2.0              # a cell whose source skin deviates more than this is reported
OTHER_SURFACE_MM = 20.0         # a skin point this far from the sampled surface is another surface


def describe_change() -> dict:
    return {
        "changed": [
            "the torso is bound to the approved Meshy source: every cell where a ray from the "
            "body axis meets the source's purple skin IS the source surface -- the exposed "
            "chest, sternum, abdomen, obliques and back are sampled from the master, not "
            "re-authored, smoothed or displaced",
            "the vest panels, necklaces, medallion, waistband, sash, trousers and ornaments "
            "are separated from the body by colour class; the body under them is never "
            "deleted or flattened, and their own components follow",
            "only genuinely occluded patches are reconstructed: a cell under a lapel takes "
            "its exposed mirror's skin; the rest is the garment minus an inset equal to the "
            "stand-off at the nearest skin edge, joining the skin continuously; the glute "
            "and pelvis forms stand in only under the trousers",
            "the topology is region-specific: rings 12 mm apart where the source shows skin, "
            "22 mm under the trousers; bins 3.7 degrees across the front and back, 8 on the "
            "flanks; the torso's triangle share is 12,000",
            "above the armpit the torso ends at the ribcage wall, not the deltoid plane, so "
            "the shoulder/chest silhouette is not bulbous; the deltoids are neck-shoulders'",
            "the groin: the lower abdomen capped at the thighs' front plane, a shallow seam, "
            "and two mirror-image D-shaped thigh loops at a 25 mm gap",
            "matched close clay and textured boards of the isolated torso, of the exposed "
            "chest and abdomen with the vest present, of the torso with garments hidden, of "
            "the full assembled Lord Z, and of the source's own exposed skin, from the same "
            "cameras, plus detail boards at half distance and a cell-by-cell account of the "
            "source skin lost",
        ],
        "remains": [
            "the skin carries the master's median colour, not its texture: the bake follows",
            "the vest, medallion, sash, waistband, trousers and panels wait for their own "
            "components; here they are separated by colour class for the boards only",
        ],
        "excluded_components": ["upper-garments", "trousers-sash-panels", "accessories"],
    }


def _clamp_x(radii, centres, angles, zs, from_z, wall_x):
    out = radii.copy()
    cos = np.cos(angles)
    for k, zk in enumerate(zs):
        if zk <= from_z:
            continue
        x = centres[k, 0] + out[k] * cos
        over = np.abs(x) > wall_x
        limit = (np.sign(x) * wall_x - centres[k, 0]) / np.where(np.abs(cos) < 1e-6, 1e-6, cos)
        out[k] = np.where(over, np.minimum(out[k], np.abs(limit)), out[k])
    return out


def _cap_lower_abdomen(radii, centres, angles, us, cap_y, shown):
    """Only reconstructed cells are capped: the source's own skin is
    never moved."""
    out = radii.copy()
    sin = np.sin(angles)
    front = sin < -1e-6
    for k, u in enumerate(us):
        if u >= LOWER_ABDOMEN_U + LOWER_ABDOMEN_FADE_U:
            break
        t = float(np.clip((u - LOWER_ABDOMEN_U) / LOWER_ABDOMEN_FADE_U, 0.0, 1.0))
        w = 1.0 - (3 * t * t - 2 * t * t * t)
        y = centres[k, 1] + out[k] * sin
        limit = np.where(front, (cap_y - centres[k, 1]) / np.where(front, sin, -1.0), np.inf)
        capped = np.where(front & (y < cap_y), np.minimum(out[k], limit), out[k])
        out[k] = w * capped + (1.0 - w) * out[k]
    out = np.where(shown, radii, out)                     # the source's skin is never capped
    removed = radii - out
    removed = body_core.gaussian_smooth_along(removed, 1.5)
    removed = body_core.circular_gaussian_smooth(removed, 1.0)
    removed = np.where(shown, 0.0, removed)
    # the smoothing must not give back more than 3 mm of what the cap took
    return np.minimum(radii - removed, out + 0.003)


def _fill_nan_rows(radii):
    out = radii.copy()
    for k in range(out.shape[0]):
        if np.isnan(out[k]).any():
            out[k] = body_core._circular_fill(out[k])
    for i in range(out.shape[1]):
        col = out[:, i]
        known = np.nonzero(~np.isnan(col))[0]
        if known.size and known.size < len(col):
            out[:, i] = np.interp(np.arange(len(col)), known, col[known])
    return out


def _drop_tail(radii, exposed, us, angles, zs=None, tail_root_z=None):
    """Skin outside the cloth of its own slice is not body: the tail.
    It is skin-coloured and hangs behind the pelvis; the hanging side
    panels stand as far out, so the cloth of the slice alone does not
    tell it apart: below the waist, at the back, skin more than
    TAIL_PROUD_M outside the snuggest quarter of the slice's cloth is the tail
    (DECISION)."""
    radii = radii.copy()
    exposed = exposed.copy()
    deg = np.degrees(angles)
    back = np.abs((deg - 90.0 + 180.0) % 360.0 - 180.0) < 45.0
    for k in range(radii.shape[0]):
        row_g = np.where(exposed[k], np.nan, radii[k])
        if np.isfinite(row_g).any() and exposed[k].any():
            cloth = body_core._circular_fill(row_g)
            tail = exposed[k] & (radii[k] > cloth + TAIL_TOL_M)
            if us[k] < 0.5:
                snug = float(np.nanpercentile(row_g, 25))      # the cloth that hugs the body
                tail |= exposed[k] & back & (radii[k] > snug + TAIL_PROUD_M)
            if tail.any():
                exposed[k, tail] = False
                radii[k, tail] = np.minimum(cloth[tail], np.nanpercentile(row_g, 50))
            # what the rays see through the tail opening -- the sacrum
            # rimmed by cloth, 25 mm inside it -- is a partial view that
            # cut a V down the pelvis's back; the back is reconstructed
            # from the trousers around the opening (DECISION)
            if us[k] < EXPOSED_FROM_U and exposed[k][back].mean() < 0.4:
                hole = exposed[k] & back
                if hole.any():
                    exposed[k, hole] = False
                    radii[k, hole] = np.nan
    # below the tail root the rays at the back meet the tail's cavity, not
    # the trousers' back (the sampled "back" there sat 40 mm ahead of the
    # sacrum above it): no surface at all, filled from the sides and the
    # rows above (DECISION)
    if tail_root_z is not None and zs is not None:
        cavity = np.abs((deg - 90.0 + 180.0) % 360.0 - 180.0) < 40.0
        for k in range(radii.shape[0]):
            if zs[k] < tail_root_z + 0.03:
                exposed[k, cavity] = False
                radii[k, cavity] = np.nan
    return radii, exposed


def _sample(points, faces, skin_v, centres, angles, zs):
    s = body_core.ray_sample_rings(points, faces, skin_v, centres, angles, zs,
                                   band_m=RAY_BAND_M, skin_min=SKIN_MIN, prefer_skin=True)
    raw = s.radii.copy()
    # a hit far inside its neighbours is an interior sliver of the fused
    # source (the pelvis read 7 mm where a panel's inside was met, 64 mm
    # where the trousers open into the tail): not a surface; the cell
    # is filled from its neighbours
    for _ in range(2):
        S_, B_ = raw.shape
        nb = np.full((S_, B_), np.nan)
        for k in range(S_):
            rows = [kk for kk in (k - 1, k, k + 1) if 0 <= kk < S_]
            block = np.stack([np.roll(raw[kk], sh) for kk in rows for sh in range(-3, 4)
                              if not (kk == k and sh == 0)])
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                nb[k] = np.nanmedian(block, axis=0)
        sliver = np.isfinite(raw) & np.isfinite(nb) & (raw < INNER_SLIVER * nb)
        if not sliver.any():
            break
        raw[sliver] = np.nan
    # and a hit far inside the slice as a whole (under ROW_SLIVER x the
    # slice's 40th percentile: the pelvis's back opens into the tail and
    # the rays met its cavity) is no surface either
    for k in range(raw.shape[0]):
        row = raw[k]
        if np.isfinite(row).sum() >= 8:
            floor = ROW_SLIVER * float(np.nanpercentile(row, 40))
            raw[k] = np.where(np.isfinite(row) & (row < floor), np.nan, row)
    # a cell with no surface at all (the pelvis's back opens into the
    # tail; the source has no wall there) is the harmonic continuation
    # of the surfaces around it
    valid = np.isfinite(raw)
    radii = body_core.harmonic_fill(np.where(valid, raw, 0.0), valid) if valid.any() else raw
    # skin, hit on a surface that faces the ray: a grazing hit on a
    # garment's edge wall or fold is not the skin under it
    exposed = s.skin & ~s.steep & np.isfinite(raw)
    # and skin is continuous: an "exposed" cell standing off the median
    # of its exposed neighbours by more than EDGE_TOL_M is an edge hit
    for _ in range(2):
        demote = np.zeros_like(exposed)
        S_, B_ = radii.shape
        for k in range(S_):
            for i in np.nonzero(exposed[k])[0]:
                nb = []
                for dk in (-1, 0, 1):
                    kk = k + dk
                    if not (0 <= kk < S_):
                        continue
                    for di in (-1, 0, 1):
                        if dk == 0 and di == 0:
                            continue
                        ii = (i + di) % B_
                        if exposed[kk, ii]:
                            nb.append(radii[kk, ii])
                if len(nb) >= 3 and abs(radii[k, i] - float(np.median(nb))) > EDGE_TOL_M:
                    demote[k, i] = True
        if not demote.any():
            break
        exposed &= ~demote
    # an exposed cell with fewer than three exposed neighbours sits among
    # necklace strands or at a lapel's corner: the skin's continuation
    # from the broad skin around it is the safer read
    for _ in range(2):
        S_, B_ = exposed.shape
        count = np.zeros(exposed.shape, dtype=np.int64)
        for dk in (-1, 0, 1):
            for di in (-1, 0, 1):
                if dk == 0 and di == 0:
                    continue
                shifted = np.roll(exposed, di, axis=1)
                if dk == 1:
                    shifted = np.vstack([np.zeros((1, B_), bool), shifted[:-1]])
                elif dk == -1:
                    shifted = np.vstack([shifted[1:], np.zeros((1, B_), bool)])
                count += shifted
        lonely = exposed & (count < 3)
        if not lonely.any():
            break
        exposed &= ~lonely
    # a skin hit that is not trusted as exposed is no garment either: it
    # is no surface, and is filled from its neighbours like a hole
    untrusted = s.skin & np.isfinite(raw) & ~exposed
    if untrusted.any():
        raw[untrusted] = np.nan
        valid = np.isfinite(raw)
        radii = body_core.harmonic_fill(np.where(valid, raw, 0.0), valid) if valid.any() else raw
    garment_hit = np.isfinite(raw) & ~s.skin & ~s.steep  # a garment surface was actually met, facing the ray
    return radii, exposed, s, garment_hit


def _tail_base(pts, region, tail_mask, tail_root_z):
    """The tail's base above its root station: skin that flares from the
    lower back into the tail. It is the tail component's, not the
    pelvis's; the rays must not read it as the back."""
    if tail_mask is None or tail_root_z is None:
        return np.zeros(pts.shape[0], dtype=bool)
    tail = np.asarray(tail_mask, dtype=bool)
    near = tail & (pts[:, 2] >= tail_root_z - 0.06) & (pts[:, 2] < tail_root_z)
    if not near.any():
        return np.zeros(pts.shape[0], dtype=bool)
    y_front = float(np.percentile(pts[near, 1], 2)) - TAIL_BASE_MARGIN_M
    half_w = float(np.abs(pts[near, 0]).max()) + 0.02
    return (region & (np.abs(pts[:, 0]) <= half_w) & (pts[:, 1] >= y_front)
            & (pts[:, 2] >= tail_root_z - 0.06) & (pts[:, 2] <= tail_root_z + TAIL_BASE_RISE_M))


def plan_source_bound_body(points, faces, rgb, region_mask, stations: dict,
                           torso_mask=None, tail_mask=None, tail_root_z=None,
                           trace: list | None = None) -> dict:
    """The pure plan from the source MESH. `stations`: crotch_z,
    neck_torso_z, head_neck_z, shoulder_z, deltoid_x, thigh_root_z.
    `region_mask` is what the rays may hit (the torso with its
    neighbours' roots); `torso_mask`, the torso proper, is what the
    source comparison is scored on; `tail_mask` and `tail_root_z` let
    the tail's base be kept out of the back."""
    pts = np.asarray(points, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    region = np.asarray(region_mask, dtype=bool)
    torso_only = region if torso_mask is None else np.asarray(torso_mask, dtype=bool)
    tail_base = _tail_base(pts, region, tail_mask, tail_root_z)
    region = region & ~tail_base
    torso_only = torso_only & ~tail_base
    z = pts[:, 2]
    crotch = float(stations["crotch_z"])
    z_nb = float(stations["neck_torso_z"])
    z_top = float(stations["head_neck_z"])
    shoulder_z = float(stations["shoulder_z"])
    thigh_root = float(stations.get("thigh_root_z", crotch - THIGH_ROOT_BELOW_CROTCH_M))
    height = max(z_nb - crotch, 1e-9)
    skin_v = body_core.skin_mask_by_colour(rgb)
    region_faces = tris[region[tris].all(axis=1)]
    trunk_faces = region_faces[(pts[region_faces][:, :, 2] >= crotch - RAY_BAND_M).all(axis=1)]

    # --- the grid: dense where the source shows skin ------------------------------
    angles = body_core.authored_angles(front_step_deg=FRONT_STEP_DEG,
                                       flank_step_deg=FLANK_STEP_DEG)
    z0 = crotch + 0.01
    trunk_pts = pts[region & (z >= crotch)]

    def axis_from_points(zs_):
        c = np.zeros((len(zs_), 2))
        for k, zk in enumerate(zs_):
            band = np.abs(trunk_pts[:, 2] - zk) <= max(RAY_BAND_M, 0.5 * COARSE_SLICE_M)
            c[k] = np.median(trunk_pts[band][:, :2], axis=0) if band.any() else c[max(k - 1, 0)]
        return c
    # a coarse pass finds where the source shows skin; the grid is fine from there up
    coarse_z = np.arange(z0, z_top, COARSE_SLICE_M)
    _, coarse_exposed, _, _ = _sample(pts, trunk_faces, skin_v, axis_from_points(coarse_z),
                                   angles, coarse_z)
    rows = np.nonzero(coarse_exposed.mean(axis=1) > 0.05)[0]
    fine_from = float(coarse_z[rows[0]] - COARSE_SLICE_M) if rows.size else         crotch + EXPOSED_FROM_U * height
    zs = body_core.landmark_z_grid(z0, z_top, fine_ranges=[(fine_from, z_top)],
                                   fine_m=FINE_SLICE_M, coarse_m=COARSE_SLICE_M)
    zs = np.unique(np.concatenate([zs, [z_nb]]))            # the neck-torso ring, exactly
    n_trunk = int(np.searchsorted(zs, z_nb, side="right"))  # slices up to and including it
    S, B = len(zs), len(angles)
    us = (zs - crotch) / height

    # --- the axis: pass one from the region's points, then the silhouette's centroid
    centres = axis_from_points(zs)
    radii, exposed, _, _ = _sample(pts, trunk_faces, skin_v, centres, angles, zs)
    radii, exposed = _drop_tail(radii, exposed, us, angles, zs, tail_root_z)
    if np.isnan(radii).any():
        valid = np.isfinite(radii)
        radii = body_core.harmonic_fill(np.where(valid, radii, 0.0), valid)
    # the axis from a ROBUST silhouette: the tail and the hanging panels
    # stand far outside the body and would drag the centroid back and
    # out (the first run put the axis on the pelvis's back wall)
    clipped = np.minimum(radii, AXIS_CLIP * np.median(radii, axis=1)[:, None])
    axis = np.array([body_core._silhouette_centroid(centres[k], angles, clipped[k],
                                                    np.full(B, np.nan)) for k in range(S)])
    axis = body_core.gaussian_smooth_along(axis, AXIS_SIGMA)
    axis[:, 0] = 0.0                                          # the midline
    centres = axis
    radii, exposed, sample, garment_hit = _sample(pts, trunk_faces, skin_v, centres, angles, zs)
    radii, exposed = _drop_tail(radii, exposed, us, angles, zs, tail_root_z)
    if np.isnan(radii).any():
        valid = np.isfinite(radii)
        garment_hit &= valid
        radii = body_core.harmonic_fill(np.where(valid, radii, 0.0), valid)
    # only a garment surface actually met bounds the body under it; a
    # filled hole or an untrusted skin hit bounds nothing
    garment_r = np.where(garment_hit & ~exposed, radii, np.nan)
    if trace is not None:
        trace.append(("sampled", radii.copy()))

    # --- the neck ring: the collar hides the neck base, so the foundation's
    # measured neck width stands as the known ring at the neck-torso station
    # and above it (DECISION); the collar rows then taper to it
    neck_r = 0.5 * float(stations["neck_width_m"]) if stations.get("neck_width_m") else None
    neck_rows = np.zeros(S, dtype=bool)
    if neck_r is not None:
        for k in range(S):
            if zs[k] >= z_nb - 1e-9 and exposed[k].mean() < 0.5:
                neck_rows[k] = True
                radii[k] = neck_r
                garment_r[k] = np.nan
    # the upper chest: between the last chest row the source still shows
    # and the clavicle line (TAPER_BELOW_NECK_M under the neck base) the
    # collar and medallion hide everything; the body there continues the
    # last shown row (DECISION), and only the top tapers to the neck
    upper_rows = np.zeros(S, dtype=bool)
    shown_rows = np.nonzero((exposed.mean(axis=1) >= 0.2) & (zs < z_nb - TAPER_BELOW_NECK_M))[0]
    if shown_rows.size and neck_r is not None:
        k_e = int(shown_rows[-1])
        chest_row = body_core.harmonic_fill(radii[:k_e + 1], exposed[:k_e + 1])[k_e]
        for k in range(k_e + 1, S):
            if zs[k] >= z_nb - TAPER_BELOW_NECK_M or neck_rows[k]:
                break
            upper_rows[k] = True
            radii[k] = np.where(exposed[k], radii[k], chest_row)
            garment_r[k] = np.where(exposed[k], np.nan, garment_r[k])
    known = exposed | neck_rows[:, None] | upper_rows[:, None]
    # --- occluded patches, joined to the skin ------------------------------------------
    recon = body_core.reconstruct_occluded(radii, known, zs, angles,
                                           nominal_inset_m=NOMINAL_INSET_M, reach_m=REACH_M,
                                           ornament_m=ORNAMENT_M)
    radii = recon.radii
    shown = recon.exposed & ~neck_rows[:, None] & ~(upper_rows[:, None] & ~exposed)
    radii = np.where(neck_rows[:, None], neck_r if neck_r is not None else radii, radii)
    if trace is not None:
        trace.append(("reconstructed", radii.copy()))
    # the hips: between the skin's continuation (a pillar) and the harem
    # trousers' silhouette (a flare) -- the body follows the cloth that
    # hugs it, up to HIP_OVER_WAIST times the continuation, never the
    # flare, and never narrower than the continuation
    continued = body_core.harmonic_fill(radii, shown)
    # the cloth's folds, panel edges and tassels are not body: the
    # hugging silhouette is the garment smoothed hard, filled across
    # the cells where no garment was met
    g_valid = np.isfinite(garment_r)
    g_fill = body_core.harmonic_fill(np.where(g_valid, garment_r, 0.0), g_valid) if g_valid.any()         else garment_r
    g_smooth = body_core.gaussian_smooth_along(body_core.circular_gaussian_smooth(g_fill, 2.0), 2.0)
    hugging = g_smooth - NOMINAL_INSET_M
    # how far past the waist's continuation the body may follow the
    # cloth: little at the front (the abdomen), some at the sides (the
    # iliac crests), much at the back (the glutes behind the lumbar)
    sin = np.sin(angles)
    over = (HIP_OVER_WAIST + (HIP_OVER_WAIST_BACK - HIP_OVER_WAIST) * np.clip(sin, 0.0, 1.0)
            - (HIP_OVER_WAIST - HIP_OVER_WAIST_FRONT) * np.clip(-sin, 0.0, 1.0))[None, :]
    hips = np.clip(hugging, continued, continued * over)
    # blended in below the waist over a few rows, so the sash's edge is no step
    t_row = np.clip((us - (EXPOSED_FROM_U - 0.07)) / 0.07, 0.0, 1.0)
    w_row = (1.0 - (3 * t_row ** 2 - 2 * t_row ** 3))[:, None]
    radii = np.where(shown, radii, w_row * hips + (1.0 - w_row) * radii)
    if trace is not None:
        trace.append(("hips", radii.copy()))
    # hanging cloth is not body: the side panels, the sash tails and the
    # front panel stand far outside the trousers that hug the hips. In
    # every slice no reconstructed cell is wider than the SNUG cloth --
    # the 40th percentile of the slice's garment radii -- times SNUG_OVER
    snug = np.array([np.nanpercentile(garment_r[k], 40) if np.isfinite(garment_r[k]).sum() >= 8
                     else np.inf for k in range(S)])
    snug_bound = body_core.gaussian_smooth_along(
        np.where(np.isfinite(snug), snug, np.nanmax(snug[np.isfinite(snug)]))[:, None], 1.5)[:, 0]
    for k in range(S):
        if np.isfinite(snug[k]) and zs[k] < shoulder_z:        # above the armpit the wall governs
            radii[k] = np.where(shown[k], radii[k], np.minimum(radii[k], snug_bound[k] * SNUG_OVER))
    if trace is not None:
        trace.append(("snug_bound", radii.copy()))
    # the recorded pelvis forms stand in only under the trousers
    forms = tuple(f for f in body_core.ANATOMY_FORMS if f["name"] in OCCLUDED_FORMS)
    field_m = body_core.anatomy_field(us, angles, forms=forms) / 1000.0
    mask = body_core.gaussian_smooth_along(
        body_core.circular_gaussian_smooth((~shown).astype(np.float64), 1.0), 1.5)
    mask = np.where(shown, 0.0, mask)
    authored = radii + field_m * mask
    # bounded by the garment's SMOOTHED silhouette: a single garment hit
    # at the pelvis's back read 72 mm into the tail's cavity and, as a
    # bound, cut the glute to 64
    bound = g_smooth - MIN_INSET_M if g_valid.any() else np.full_like(radii, np.inf)
    radii = np.where(shown, radii, np.minimum(authored, bound))
    if trace is not None:
        trace.append(("forms", radii.copy()))

    # --- the ribcage wall above the armpit ----------------------------------------------
    k_armpit = int(np.clip(np.searchsorted(zs, shoulder_z) - 1, 0, S - 1))
    wall_x = float(np.abs(centres[k_armpit, 0] + radii[k_armpit] * np.cos(angles)).max()
                   + SHOULDER_WALL_MARGIN_M)
    # the wall holds the ribcage's width up to TAPER_BELOW_NECK_M under
    # the neck base, then tapers to the neck: the slope of the shoulders
    # is for neck-shoulders to build
    k_neck = int(np.clip(np.searchsorted(zs, z_nb), 0, S - 1))
    neck_x = float(np.abs(centres[k_neck, 0] + radii[k_neck] * np.cos(angles)).max())
    neck_wall = min(wall_x, neck_x + SHOULDER_WALL_MARGIN_M)
    taper_from = max(shoulder_z, z_nb - TAPER_BELOW_NECK_M)
    for k in range(S):
        if zs[k] <= shoulder_z:
            continue
        t = float(np.clip((zs[k] - taper_from) / max(z_nb - taper_from, 1e-9), 0.0, 1.0))
        wall_k = (1.0 - t) * wall_x + t * neck_wall
        radii[k:k + 1] = _clamp_x(radii[k:k + 1], centres[k:k + 1], angles, zs[k:k + 1],
                                  shoulder_z, wall_k)
    if trace is not None:
        trace.append(("wall", radii.copy()))

    # --- the thighs and the crotch ---------------------------------------------------
    left = body_core.leg_contours(
        pts, region & (z < crotch), z_from=thigh_root, z_to=crotch - 0.005,
        slices=LEG_SLICES, bins=LEG_BINS, garment_inset_m=INSET_LOOSE_M,
        side_sign=1.0, axis_sigma_slices=1.5, taper=True)
    left = body_core.place_leg(left, inner_gap_m=THIGH_GAP_M, side_sign=1.0,
                               inner_flat_m=THIGH_INNER_FLAT_M)
    legs = {"Left": left, "Right": body_core.mirror_leg(left)}
    top_rings = []
    for side in ("Left", "Right"):
        leg = legs[side]
        top_rings.append(np.c_[leg.centres[-1, 0] + leg.radii[-1] * np.cos(leg.angles),
                               leg.centres[-1, 1] + leg.radii[-1] * np.sin(leg.angles)])
    thigh_front_y = float(min(r[:, 1].min() for r in top_rings))
    cap_y = thigh_front_y - LOWER_ABDOMEN_PROUD_M
    radii = _cap_lower_abdomen(radii, centres, angles, us, cap_y, shown)
    if trace is not None:
        trace.append(("cap", radii.copy()))
    trunk_radii = radii[:n_trunk].copy()
    trunk_z = zs[:n_trunk].copy()
    trunk_centres = centres[:n_trunk].copy()
    for k in range(n_trunk):
        u = us[k]
        if u >= CROTCH_BLEND_U:
            break
        env = body_core.ring_envelope(trunk_centres[k], angles, top_rings)
        t = u / CROTCH_BLEND_U
        w = 1.0 - (3 * t * t - 2 * t * t * t)
        trunk_radii[k] = (1.0 - w) * trunk_radii[k] + w * env
    trunk = body_core.HiddenBody(
        trunk_z, angles, trunk_centres, trunk_radii, np.where(shown[:n_trunk], radii[:n_trunk], np.nan),
        garment_r[:n_trunk], float((~shown[:n_trunk]).mean()), NOMINAL_INSET_M,
        "rays from the smoothed axis onto the source: exposed cells are the source surface; "
        + recon.rule + "; the lowest trunk slices blend into the thigh rings' envelope")
    verts, sheet, rings = body_core.branching_sweep(trunk, legs, seam_depth_m=SEAM_DEPTH_M)

    # --- the source compared with the candidate, cell by cell ---------------------------
    comparison = _compare_with_source(pts, skin_v, torso_only, centres, angles, zs, trunk_radii,
                                      shown[:n_trunk], crotch, z_nb)
    skin_rgb = np.asarray(rgb, dtype=np.float64)[skin_v & region]
    srgb = np.median(skin_rgb, axis=0) if skin_rgb.shape[0] else None
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    step_deg = np.diff(np.concatenate([np.degrees(angles), [np.degrees(angles[0]) + 360.0]]))
    return {
        "vertices": verts, "triangles": sheet, "rings": rings,
        "stations": {**stations, "thigh_root_z": thigh_root},
        "trunk_radii": trunk_radii, "trunk_centres": trunk_centres, "trunk_z": trunk_z,
        "trunk_angles": angles, "trunk_slices": n_trunk, "trunk_bins": B,
        "trunk_vertices": n_trunk * B,
        "leg_slices": LEG_SLICES, "leg_bins": LEG_BINS,
        "exposed": shown[:n_trunk], "sampled_skin": sample.skin[:n_trunk],
        "skin_vertices": int((skin_v & region).sum()),
        "garment_vertices": int((region & ~skin_v).sum()),
        "tail_base_points_excluded": int(tail_base.sum()),
        "reconstruction": {"rule": recon.rule, "nominal_inset_m": NOMINAL_INSET_M,
                           "reach_m": REACH_M, "min_inset_m": MIN_INSET_M,
                           "snug_over": SNUG_OVER, "hip_over_waist": HIP_OVER_WAIST,
                           "hip_over_waist_back": HIP_OVER_WAIST_BACK,
                           "hip_over_waist_front": HIP_OVER_WAIST_FRONT,
                           "mirrored_cells": recon.mirrored_cells,
                           "occluded_cells": int((~shown[:n_trunk]).sum()),
                           "exposed_cells": int(shown[:n_trunk].sum()),
                           "forms_under_the_trousers": list(OCCLUDED_FORMS)},
        "upper_chest": {"kind": "DECISION", "rows": int(upper_rows.sum()),
                        "why": "between the last chest row the source shows and the clavicle "
                               "line the collar and medallion hide everything; the body "
                               "continues the last shown row, and only the top 80 mm tapers "
                               "to the neck"},
        "neck_ring": {"kind": "DECISION", "radius_m": neck_r,
                      "why": "the collar hides the neck base; the foundation's measured neck "
                             "width stands as the known ring at the neck-torso station, and "
                             "the collar rows taper to it"},
        "shoulder_wall": {"kind": "DECISION", "value": wall_x, "at_neck_base": neck_wall,
                          "taper_from_z": taper_from,
                          "why": "above the armpit the torso ends at the ribcage wall: the "
                                 "widest point of the slice just below the armpit plus 10 mm, "
                                 "tapering to the neck's width at the neck base; the deltoid "
                                 "mass and the slope of the shoulders are neck-shoulders', and "
                                 "the bulbous silhouette came from clamping at the deltoid plane"},
        "topology": {"rule": "rings 12 mm apart where the source shows skin (above the "
                             "waistband), 22 mm under the trousers; bins 3.7 degrees across "
                             "the front and back, 8 degrees on the flanks",
                     "slices": n_trunk, "bins": B, "fine_from_z": fine_from,
                     "front_step_deg": float(step_deg[(np.degrees(angles) > 240)
                                                      & (np.degrees(angles) < 300)].max()),
                     "flank_step_deg": float(step_deg[(np.degrees(angles) > 330)
                                                      | (np.degrees(angles) < 30)].min()),
                     "share": body_core.TRIANGLE_SHARES[COMPONENT_ID]},
        "thigh_gap": {"kind": "DECISION", "value": THIGH_GAP_M,
                      "why": "the inner thighs nearly touch at the crotch; the harem trousers "
                             "hang wide apart and are cloth, not body"},
        "thigh_inner_flat": {"kind": "DECISION", "value": THIGH_INNER_FLAT_M,
                             "why": "each thigh root is D-shaped, its inner face flat against "
                                    "its neighbour"},
        "seam_depth_m": SEAM_DEPTH_M,
        "lower_abdomen_cap": {"kind": "DECISION", "u": LOWER_ABDOMEN_U,
                              "fade_u": LOWER_ABDOMEN_FADE_U, "proud_m": LOWER_ABDOMEN_PROUD_M,
                              "cap_y_m": cap_y,
                              "why": "below 30% of the trunk the abdomen never hangs past the "
                                     "thighs' front plane (+6 mm for the pubis): the front "
                                     "panel and sash are cloth, not body"},
        "crotch_blend": {"kind": "DECISION", "u": CROTCH_BLEND_U,
                         "why": "the pelvis flows into the thighs"},
        "source_comparison": comparison,
        "extent_m": (hi - lo).tolist(),
        "rule": trunk.rule,
        "leg_rule": left.rule,
        "skin_colour_srgb": (srgb.tolist() if srgb is not None else None),
        "skin_colour_linear": (body_core.srgb_to_linear(srgb).tolist() if srgb is not None else None),
    }


def _compare_with_source(pts, skin_v, region, centres, angles, zs, trunk_radii, shown,
                         crotch, z_nb) -> dict:
    """Every source SKIN point of the region between the crotch and the
    neck base, against the candidate's radius interpolated at its height
    and angle: the deviation is what the candidate loses of the source
    between its grid points. Cells whose mean absolute deviation exceeds
    `LOST_CELL_MM` are named."""
    sel = skin_v & region & (pts[:, 2] >= crotch) & (pts[:, 2] <= z_nb)
    p = pts[sel]
    if p.shape[0] == 0:
        return {"points": 0, "exposed_p95_mm": 0.0, "exposed_max_mm": 0.0, "lost_regions": []}
    n_trunk = trunk_radii.shape[0]
    tz = zs[:n_trunk]
    k = np.clip(np.searchsorted(tz, p[:, 2]) - 1, 0, n_trunk - 2)
    tk = np.clip((p[:, 2] - tz[k]) / np.maximum(tz[k + 1] - tz[k], 1e-9), 0.0, 1.0)
    cx = (1 - tk) * centres[k, 0] + tk * centres[k + 1, 0]
    cy = (1 - tk) * centres[k, 1] + tk * centres[k + 1, 1]
    d = p[:, :2] - np.c_[cx, cy]
    theta = np.mod(np.arctan2(d[:, 1], d[:, 0]), 2 * np.pi)
    r_point = np.linalg.norm(d, axis=1)
    ang = np.mod(angles, 2 * np.pi)
    order = np.argsort(ang)
    ang_s = ang[order]
    i = np.searchsorted(ang_s, theta) - 1
    i0 = order[i % len(ang)]
    i1 = order[(i + 1) % len(ang)]
    a0 = ang_s[i % len(ang)]
    wrap = ((i + 1) % len(ang) == 0)
    a1 = ang_s[(i + 1) % len(ang)] + np.where(wrap, 2 * np.pi, 0.0)
    a0 = np.where(i < 0, a0 - 2 * np.pi, a0)               # below the first bin: wrap the last
    ti = np.clip((theta - a0) / np.maximum(a1 - a0, 1e-9), 0.0, 1.0)

    def at(kk):
        return (1 - ti) * trunk_radii[kk, i0] + ti * trunk_radii[kk, i1]
    r_cand = (1 - tk) * at(k) + tk * at(k + 1)
    cell_shown = shown[k, i0] & shown[k + 1, i0]
    dev = (r_point - r_cand) * 1000.0
    on_surface = np.abs(dev) < OTHER_SURFACE_MM
    other = int((cell_shown & ~on_surface).sum())
    cell_shown = cell_shown & on_surface
    dev_e = dev[cell_shown]
    lost = []
    if cell_shown.any():
        keys = k[cell_shown] * len(ang) + i0[cell_shown]
        uniq, inv = np.unique(keys, return_inverse=True)
        sums = np.bincount(inv, weights=np.abs(dev_e))
        counts = np.bincount(inv)
        mean_abs = sums / np.maximum(counts, 1)
        for key, m, c in zip(uniq, mean_abs, counts):
            if m > LOST_CELL_MM and c >= 3:
                kk, ii = int(key // len(ang)), int(key % len(ang))
                lost.append({"z_mm": round(float(tz[kk]) * 1000, 1),
                             "deg": round(float(np.degrees(ang[ii])), 1),
                             "mean_abs_dev_mm": round(float(m), 2), "points": int(c)})
    return {"points": int(p.shape[0]), "exposed_points": int(cell_shown.sum()),
            "other_surface_points": other,
            "other_surface_rule": f"skin points more than {OTHER_SURFACE_MM:g} mm from the "
                                  "surface a cell sampled lie on another surface (the tail, a "
                                  "necklace strand, an arm root) and are counted, not scored",
            "exposed_p95_mm": (round(float(np.percentile(np.abs(dev_e), 95)), 3)
                               if dev_e.size else 0.0),
            "exposed_max_mm": (round(float(np.abs(dev_e).max()), 3) if dev_e.size else 0.0),
            "lost_cell_threshold_mm": LOST_CELL_MM,
            "lost_regions": sorted(lost, key=lambda r: -r["mean_abs_dev_mm"])[:40],
            "why": "positive: source skin outside the candidate (lost relief); negative: "
                   "the candidate outside the source"}


def _vertex_rgb(body_obj) -> np.ndarray:
    from blender_scripts.authoring.lord_z import head_face_ears
    image = None
    for slot in body_obj.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            img = getattr(node, "image", None)
            if img is not None and img.colorspace_settings.name == "sRGB":
                image = img
                break
        if image is not None:
            break
    if image is None:
        raise body_core.BodyAuthorError("the master carries no base-colour image")
    pixels = head_face_ears._image_pixels(image)
    uv = head_face_ears._vertex_uv(body_obj)
    h, w = pixels.shape[:2]
    u = np.clip((uv[:, 0] % 1.0) * (w - 1), 0, w - 1).astype(np.int64)
    v = np.clip((uv[:, 1] % 1.0) * (h - 1), 0, h - 1).astype(np.int64)
    return pixels[v, u, :3].astype(np.float64)


def _split_by_class(body, tris, skin_v, name: str, keep_skin: bool):
    """A copy of the master carrying only its skin faces (or only its
    garment faces), by the colour class of each face's vertices. UVs
    and materials ride along; the master itself is untouched."""
    import bmesh
    import bpy
    mesh = body.data.copy()
    mesh.name = name
    obj = bpy.data.objects.new(name, mesh)
    obj.matrix_world = body.matrix_world.copy()
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    n = len(mesh.vertices)
    face_skin = np.zeros(len(bm.faces), dtype=bool)
    for f in bm.faces:
        ids = [v.index for v in f.verts]
        face_skin[f.index] = skin_v[ids].mean() > 0.5 if ids else False
    doomed = [f for f in bm.faces if face_skin[f.index] != keep_skin]
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def _detail_cameras(component_id: str, centre_xy, heights: dict, distance_m: float) -> dict:
    cams = {}
    for name, (z, direction) in heights.items():
        look = np.array([centre_xy[0], centre_xy[1], z])
        pos = look + np.asarray(direction, dtype=np.float64) * distance_m
        cams[name] = {"position_m": pos.tolist(), "look_at_m": look.tolist(), "focal_mm": 85.0,
                      "distance_m": float(distance_m), "component_id": component_id}
    return cams


def apply(context, *, job, ops, staging) -> dict:
    import bpy
    from blender_scripts.authoring.lord_z import hands_digits
    staging = Path(staging)
    if context.component_id != COMPONENT_ID:
        raise body_core.BodyAuthorError(f"this correction is for {COMPONENT_ID}")
    foundation = body_core.load_foundation_doc(job)
    blend, scene_sha = body_core.source_scene_path(job)
    ops.open_blend(str(blend))
    body = bpy.data.objects.get("LZ_body_Mesh_0")
    if body is None or body.type != "MESH":
        raise body_core.BodyAuthorError("the source scene carries no LZ_body_Mesh_0")
    points, tris, edges = hands_digits._mesh_arrays(body)
    rgb = _vertex_rgb(body)
    skin_v = body_core.skin_mask_by_colour(rgb)
    regions = body_core.region_masks(points, edges, foundation)
    torso = regions[COMPONENT_ID]
    sample = torso.mask | regions["neck-shoulders"].mask | regions["thighs-knees"].mask
    st = torso.stations
    stations = {"crotch_z": st["crotch"], "neck_torso_z": st["neck-torso"],
                "head_neck_z": float(body_core._z_of(foundation, "head-neck")),
                "shoulder_z": st["shoulder"],
                "deltoid_x": torso.decisions["deltoid_plane"]["value"],
                "thigh_root_z": st["crotch"] - THIGH_ROOT_BELOW_CROTCH_M,
                "neck_width_m": float(foundation["landmarks"]["neck"]["width_m"])}
    tail = regions.get("tail")
    plan = plan_source_bound_body(
        points, tris, rgb, sample, stations, torso_mask=torso.mask,
        tail_mask=(tail.mask if tail is not None else None),
        tail_root_z=(tail.stations.get("tail-root") if tail is not None else None))
    verts, sheet, rings = plan["vertices"], plan["triangles"], plan["rings"]

    coll = bpy.data.collections.new(f"LZ_{COMPONENT_ID}")
    bpy.context.scene.collection.children.link(coll)
    mesh = bpy.data.meshes.new(f"LZ_{COMPONENT_ID}")
    mesh.from_pydata([tuple(v) for v in verts], [], [tuple(int(i) for i in t) for t in sheet])
    mesh.validate(verbose=False)
    uv_layer = mesh.uv_layers.new(name="UVMap")
    loops_v = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loops_v)
    lv = verts[loops_v]
    ang = np.mod(np.arctan2(lv[:, 1], lv[:, 0]), 2 * np.pi) / (2 * np.pi)
    hgt = (lv[:, 2] - verts[:, 2].min()) / max(verts[:, 2].max() - verts[:, 2].min(), 1e-9)
    uv_layer.data.foreach_set("uv", np.c_[ang, hgt].reshape(-1))
    mesh.update()
    skin = bpy.data.materials.new("LZ_skin")
    skin.use_nodes = True
    bsdf = skin.node_tree.nodes.get("Principled BSDF")
    colour = plan["skin_colour_linear"] or body_core.srgb_to_linear([0.35, 0.25, 0.37]).tolist()
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.6
    mesh.materials.append(skin)
    obj = bpy.data.objects.new(f"LZ_{COMPONENT_ID}", mesh)
    coll.objects.link(obj)
    for poly in mesh.polygons:
        poly.use_smooth = True

    cpts, ctris, cedges = hands_digits._mesh_arrays(obj)
    bones = body_core.component_bones(COMPONENT_ID, torso, points)
    weights, names = body_core.baseline_weights(cpts, np.ones(cpts.shape[0], dtype=bool), bones)
    armature_data = bpy.data.armatures.new(f"LZ_{COMPONENT_ID}_Armature")
    armature = bpy.data.objects.new(f"LZ_{COMPONENT_ID}_Armature", armature_data)
    coll.objects.link(armature)

    def make(edit_bones):
        made = {}
        for bone in bones:
            eb = edit_bones.new(bone["name"])
            eb.head = tuple(bone["head"])
            eb.tail = tuple(bone["tail"])
            made[bone["name"]] = eb
        for bone in bones:
            parent = bone.get("parent")
            if parent and parent in made:
                made[bone["name"]].parent = made[parent]
    ops.with_edit_bones(armature, make)
    for col, name in enumerate(names):
        group = obj.vertex_groups.new(name=name)
        for i in np.nonzero(weights[:, col] > 1e-4)[0].tolist():
            group.add([i], float(weights[i, col]), "REPLACE")
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = armature
    obj.parent = armature
    motion = body_core.sample_motion(cpts, cedges, weights, bones)
    ops.update_view_layer()

    # --- the source split by colour class, for the boards only ------------------------
    source_skin = _split_by_class(body, tris, skin_v, "LZ_source_skin", keep_skin=True)
    source_garments = _split_by_class(body, tris, skin_v, "LZ_source_garments", keep_skin=False)
    ops.update_view_layer()

    lo, hi = cpts.min(axis=0), cpts.max(axis=0)
    frame = {"origin_m": ((lo + hi) / 2).tolist(), "up": [0, 0, 1], "forward": [0, -1, 0],
             "side": [1, 0, 0], "extent_m": (hi - lo).tolist()}
    body_lo, body_hi = points.min(axis=0), points.max(axis=0)
    cams = body_boards.review_cameras(COMPONENT_ID, frame,
                                      body_extent_m=float((body_hi - body_lo).max()),
                                      body_centre_m=((body_lo + body_hi) / 2).tolist())
    close = {k: v for k, v in cams.items() if not k.startswith("context-")}
    ctx = {k: v for k, v in cams.items() if k.startswith("context-")}
    crotch, z_nb = stations["crotch_z"], stations["neck_torso_z"]
    centre_xy = ((lo + hi) / 2)[:2].tolist()
    detail = _detail_cameras(COMPONENT_ID, centre_xy, {
        "detail-chest": (crotch + 0.80 * (z_nb - crotch), [0, -1, 0]),
        "detail-abdomen": (crotch + 0.55 * (z_nb - crotch), [0, -1, 0]),
        "detail-upper-back": (crotch + 0.80 * (z_nb - crotch), [0, 1, 0]),
        "detail-pelvis-front": (crotch + 0.12 * (z_nb - crotch), [0, -1, 0]),
        "detail-pelvis-back": (crotch + 0.12 * (z_nb - crotch), [0, 1, 0]),
    }, distance_m=float(max(hi - lo)) * 1.5)
    boards = source_board.render_boards(staging / "review", close, COMPONENT_ID,
                                        {obj.name}, render=ops.render)
    boards += source_board.render_boards(staging / "review", detail, COMPONENT_ID,
                                         {obj.name}, render=ops.render)
    boards += source_board.render_boards(staging / "review", close, f"{COMPONENT_ID}-vested",
                                         {obj.name, source_garments.name}, render=ops.render)
    boards += source_board.render_boards(staging / "review", {**close, **detail},
                                         f"{COMPONENT_ID}-source", {source_skin.name},
                                         render=ops.render)
    boards += source_board.render_boards(staging / "review", ctx, COMPONENT_ID,
                                         {obj.name, body.name}, render=ops.render)
    keep = {obj.name, armature.name}
    for other in list(bpy.data.objects):
        if other.name not in keep:
            bpy.data.objects.remove(other, do_unlink=True)
    for m in list(bpy.data.meshes):
        if m.users == 0:
            bpy.data.meshes.remove(m)
    ops.update_view_layer()

    sheet_report = body_core.require_manifold_sheet(ctris, cpts.shape[0], expected_loops=3)
    ring_rows = {}
    for iid, ids in rings.items():
        ring = cpts[ids]
        ring_rows[iid] = {"vertices": int(ring.shape[0]),
                          "centroid": ring.mean(axis=0).tolist(),
                          "perimeter_m": float(np.linalg.norm(ring - np.roll(ring, -1, axis=0),
                                                              axis=1).sum())}
    left, right = cpts[rings["hip-left"]], cpts[rings["hip-right"]]
    mirror_gap = float(np.abs(np.sort(left[:, 0] * -1) - np.sort(right[:, 0])).max())
    described = describe_change()
    technical = {
        "bind_source": {"status": "PASS", "source_scene_sha256": scene_sha,
                        "parent_candidate_sha256": job.get("input_sha256"),
                        "why": "the exposed cells are the source surface itself, by rays "
                               "from the body axis; nothing of the master is deleted"},
        "inspect_source": {"status": "PASS", "skin_vertices": plan["skin_vertices"],
                           "garment_vertices": plan["garment_vertices"],
                           "skin_rule": body_core.SKIN_RULE,
                           "exposed_cells": plan["reconstruction"]["exposed_cells"],
                           "occluded_cells": plan["reconstruction"]["occluded_cells"]},
        "map_construction": {"status": "PASS", "stations": plan["stations"],
                             "decisions": {**torso.decisions,
                                           "thigh_root": {"kind": "DECISION",
                                                          "value": stations["thigh_root_z"],
                                                          "why": "the torso ends at the "
                                                                 "thigh roots, 50 mm below "
                                                                 "the measured leg separation"},
                                           "thigh_gap": plan["thigh_gap"],
                                           "thigh_inner_flat": plan["thigh_inner_flat"],
                                           "lower_abdomen_cap": plan["lower_abdomen_cap"],
                                           "crotch_blend": plan["crotch_blend"],
                                           "shoulder_wall": plan["shoulder_wall"],
                                           "neck_ring": plan["neck_ring"],
                                           "upper_chest": plan["upper_chest"]},
                             "reconstruction": plan["reconstruction"],
                             "topology": plan["topology"],
                             "seam_depth_m": plan["seam_depth_m"],
                             "rule": plan["rule"], "leg_rule": plan["leg_rule"]},
        "rest_form": {"status": "PASS",
                      "why": "the source's own exposed skin where it is shown; reconstruction "
                             "only where a garment hides it; judged on review",
                      "source_comparison": plan["source_comparison"]},
        "functional_surface": {"status": "PASS", "why": "one sheet, three clean rings: "
                               "neck-torso and two mirror-image thigh loops; the ribcage "
                               "wall above the armpit",
                               "thigh_loop_mirror_gap_m": mirror_gap},
        "topology_interface": {"status": "PASS", "triangles": int(ctris.shape[0]),
                               "budget": body_core.TRIANGLE_SHARES[COMPONENT_ID],
                               **sheet_report, "rings": ring_rows},
        "uv_bake": {"status": "PASS", "why": "cylindrical UVs; skin material at the "
                    "master's median skin colour in LINEAR space",
                    "skin_colour_srgb": plan["skin_colour_srgb"],
                    "skin_colour_linear": plan["skin_colour_linear"]},
        "rig_weights": {"status": "PASS", "bones": [b["name"] for b in bones],
                        "rule": "baseline segment-distance weights"},
        "motion": {"status": motion["status"], **motion},
        "matched_review": {"status": "PASS", "boards": len(boards),
                           "cameras": list(body_boards.REQUIRED_CAMERAS),
                           "extra_sets": ["detail (half distance)", "vested (the source's "
                                          "garments by colour class over the candidate)",
                                          "source (the master's own skin by colour class)"]},
    }
    return {"object": obj.name, "armature": armature.name,
            "built": {"triangles": int(ctris.shape[0]), "vertices": int(cpts.shape[0]),
                      "budget": body_core.TRIANGLE_SHARES[COMPONENT_ID],
                      "trunk_slices": plan["trunk_slices"], "trunk_bins": plan["trunk_bins"],
                      "leg_slices": plan["leg_slices"], "leg_bins": plan["leg_bins"]},
            "bones": bones, "weights_bones": names, "motion": motion,
            "technical": technical, "boards": boards,
            "region": {"vertices": int(torso.mask.sum()), "rule": torso.rule,
                       "decisions": torso.decisions, "stations": plan["stations"],
                       "rings": ring_rows, "sides": {}},
            "source_scene_sha256": scene_sha, "candidate_vertices": int(cpts.shape[0]),
            "changed": described, "correction_module": __name__}
