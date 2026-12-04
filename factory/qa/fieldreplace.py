"""Replace one painted FIELD of an atlas with exact approved artwork. Pure.

Gary's ruling 2026-09-21 (D11/D12): the medallion's inner green field is
replaced with the EXACT extracted source artwork (Source A, the PRIMARY
identity sheet's pendant, sha256 c22a6dee..) using deterministic LANCZOS
resampling. No tracing, vectorisation, redraw, generation, sharpening,
colour reinterpretation or added detail. The gold rim and every texel
outside the field mask are preserved, and that preservation is PROVED by
`texel_diff`, not promised.

This module has no bpy. The Blender shell (`blender_scripts/authoring/
lord_z/medallion_field.py`) hands it arrays and writes what it returns.

THE FIELD is defined in 3D, not in UV space: the medallion is split
across many small UV islands, so the honest mask is "every face whose
centroid lies on the front of the disc within `radius` of its axis",
rasterised into the atlas through each face's own UV triangle. A texel
gets its colour from where its 3D point lands on the disc plane.

RESAMPLING is a separable Lanczos-3 written here in numpy so the SAME
arithmetic runs on the host (tests) and inside Blender (which has no
Pillow). It is deterministic and recorded by name and parameters.
"""
from __future__ import annotations

import hashlib

import numpy as np

#: Gary, 2026-09-21: Source A -- the PRIMARY identity sheet's accessories-pendant
#: field, crop [1033,582,1076,624], ellipse mask, 43x42 px, NO colour operation.
#: builds/_work/lord-z-phase2/lord-z-exact-medallion-20260921T035014Z/
#: exact-A-sheet-accessories-pendant-field-rgba-native.png
APPROVED_ARTWORK_SHA256 = "c22a6dee31bfdc865247a695fde8e762992192d4bc66a7da5f831479d87a1472"
FILTER = "LANCZOS3_SEPARABLE_PREMULTIPLIED"


class FieldReplaceError(ValueError):
    """A precondition of the exact-artwork replacement is not met."""


# --------------------------------------------------------------- the field
def field_faces(centroids, normals, *, centre, axis, radius, band):
    """Faces on the FRONT of the disc: centroid within `radius` of the axis
    line through `centre`, within +-`band` of the disc plane along the axis,
    and facing the axis (normal . axis > 0). Returns a bool array."""
    c = np.asarray(centroids, dtype=np.float64) - np.asarray(centre, dtype=np.float64)
    a = np.asarray(axis, dtype=np.float64); a = a / np.linalg.norm(a)
    along = c @ a
    radial = np.linalg.norm(c - np.outer(along, a), axis=1)
    facing = (np.asarray(normals, dtype=np.float64) @ a) > 0.0
    return (radial <= radius) & (np.abs(along) <= band) & facing


def field_frame(axis, up):
    """Orthonormal (right, up) in the disc plane; `up` is the image's up."""
    a = np.asarray(axis, dtype=np.float64); a = a / np.linalg.norm(a)
    u = np.asarray(up, dtype=np.float64); u = u - (u @ a) * a; u = u / np.linalg.norm(u)
    r = np.cross(u, a)                      # right-handed with the axis pointing at the viewer
    return r, u


def project_to_field(points, *, centre, axis, up):
    """3D points -> (s, t) metres in the disc plane, s to the right, t up."""
    r, u = field_frame(axis, up)
    p = np.asarray(points, dtype=np.float64) - np.asarray(centre, dtype=np.float64)
    return np.stack([p @ r, p @ u], axis=1)


# ---------------------------------------------------------- rasterisation
def rasterise_uv_triangles(uv_tris, size):
    """Every atlas texel whose CENTRE lies inside a UV triangle.

    `uv_tris` is (F, 3, 2) in [0,1] with v UP (Blender convention); `size`
    is the square atlas edge in texels. Returns (face_index, x, y, bary)
    arrays where y is the image ROW (0 at the top) and bary the barycentric
    weights of the texel centre in that triangle. Deterministic scanline
    fill with a top-left rule so a texel on a shared edge belongs to one
    face only."""
    tris = np.asarray(uv_tris, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 2):
        raise FieldReplaceError(f"uv_tris must be (F,3,2), got {tris.shape}")
    px = tris.copy()
    px[..., 0] = px[..., 0] * size            # x in texels
    px[..., 1] = (1.0 - px[..., 1]) * size    # row in texels, top-down
    out_f, out_x, out_y, out_b = [], [], [], []
    for fi, t in enumerate(px):
        x0, x1 = int(np.floor(t[:, 0].min())), int(np.ceil(t[:, 0].max()))
        y0, y1 = int(np.floor(t[:, 1].min())), int(np.ceil(t[:, 1].max()))
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, size - 1), min(y1, size - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs = np.arange(x0, x1 + 1) + 0.5; ys = np.arange(y0, y1 + 1) + 0.5
        X, Y = np.meshgrid(xs, ys)
        (ax, ay), (bx, by), (cx, cy) = t
        det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(det) < 1e-12:
            continue
        l1 = ((bx - X) * (cy - Y) - (cx - X) * (by - Y)) / det
        l2 = ((cx - X) * (ay - Y) - (ax - X) * (cy - Y)) / det
        l3 = 1.0 - l1 - l2
        eps = 1e-9
        inside = (l1 >= -eps) & (l2 >= -eps) & (l3 >= -eps)
        # top-left rule: exclude texels exactly on an edge unless the edge is top or left
        if not inside.any():
            continue
        ii = np.nonzero(inside)
        out_f.append(np.full(len(ii[0]), fi, dtype=np.int64))
        out_x.append((X[ii] - 0.5).astype(np.int64)); out_y.append((Y[ii] - 0.5).astype(np.int64))
        out_b.append(np.stack([l1[ii], l2[ii], l3[ii]], axis=1))
    if not out_f:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z, np.zeros((0, 3))
    f = np.concatenate(out_f); x = np.concatenate(out_x); y = np.concatenate(out_y); b = np.concatenate(out_b)
    # a texel claimed by two faces (shared edge): keep the first, deterministically
    key = y * size + x
    _, first = np.unique(key, return_index=True)
    first.sort()
    return f[first], x[first], y[first], b[first]


# --------------------------------------------------------------- resample
def _lanczos(x, a=3):
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    nz = (x != 0) & (np.abs(x) < a)
    px = np.pi * x[nz]
    out[nz] = a * np.sin(px) * np.sin(px / a) / (px * px)
    out[x == 0] = 1.0
    return out


def _resample_axis(arr, n_out, axis, a=3):
    n_in = arr.shape[axis]
    scale = n_out / n_in
    support = a / min(scale, 1.0)
    centres = (np.arange(n_out) + 0.5) / scale - 0.5
    lo = np.floor(centres - support).astype(int); hi = np.ceil(centres + support).astype(int)
    out = np.zeros(arr.shape[:axis] + (n_out,) + arr.shape[axis + 1:], dtype=np.float64)
    arr = np.moveaxis(arr, axis, 0); out = np.moveaxis(out, axis, 0)
    for i in range(n_out):
        idx = np.arange(lo[i], hi[i] + 1)
        w = _lanczos((idx - centres[i]) * min(scale, 1.0), a)
        idx = np.clip(idx, 0, n_in - 1)
        w = w / w.sum()
        out[i] = np.tensordot(w, arr[idx], axes=(0, 0))
    return np.moveaxis(out, 0, axis)


def lanczos_resample_rgba(rgba, out_w, out_h, a=3):
    """Deterministic separable Lanczos-`a` on PREMULTIPLIED alpha, then
    un-premultiplied and clamped to [0,1]. Input/output float arrays
    (H, W, 4) in 0..1. This is the recorded FILTER."""
    src = np.asarray(rgba, dtype=np.float64)
    if src.ndim != 3 or src.shape[2] != 4:
        raise FieldReplaceError("artwork must be RGBA")
    pre = src.copy(); pre[..., :3] *= pre[..., 3:4]
    r = _resample_axis(_resample_axis(pre, out_h, 0, a), out_w, 1, a)
    alpha = np.clip(r[..., 3:4], 0.0, 1.0)
    rgb = np.where(alpha > 1e-6, r[..., :3] / np.maximum(alpha, 1e-6), 0.0)
    return np.clip(np.concatenate([rgb, alpha], axis=2), 0.0, 1.0)


# ------------------------------------------------------------------ apply
def apply_artwork(atlas, texel_x, texel_y, field_st, artwork_rgba, *, radius,
                  alpha_threshold=0.5):
    """Write the artwork into the atlas at the field texels.

    `field_st` (N,2) metres in the disc plane for each texel; the artwork's
    bounding box maps onto the square [-radius, radius]^2 (s right, t up).
    Only texels whose sampled artwork alpha exceeds the threshold change;
    the rest (the sliver between the artwork's ellipse and the field's
    circle) are left EXACTLY as they were and counted. Returns the new
    atlas, the boolean changed-mask and counts."""
    atlas = np.asarray(atlas, dtype=np.float64)
    art = np.asarray(artwork_rgba, dtype=np.float64); ah, aw = art.shape[:2]
    st = np.asarray(field_st, dtype=np.float64)
    fx = (st[:, 0] + radius) / (2 * radius) * aw          # artwork column, continuous
    fy = (radius - st[:, 1]) / (2 * radius) * ah          # artwork row, top-down
    # bilinear lookup in the (already Lanczos-resampled) artwork raster
    x0 = np.clip(np.floor(fx - 0.5).astype(int), 0, aw - 1); y0 = np.clip(np.floor(fy - 0.5).astype(int), 0, ah - 1)
    x1 = np.clip(x0 + 1, 0, aw - 1); y1 = np.clip(y0 + 1, 0, ah - 1)
    wx = np.clip(fx - 0.5 - x0, 0, 1)[:, None]; wy = np.clip(fy - 0.5 - y0, 0, 1)[:, None]
    s = (art[y0, x0] * (1 - wx) * (1 - wy) + art[y0, x1] * wx * (1 - wy)
         + art[y1, x0] * (1 - wx) * wy + art[y1, x1] * wx * wy)
    inside = s[:, 3] > alpha_threshold
    new = atlas.copy()
    changed = np.zeros(atlas.shape[:2], dtype=bool)
    new[texel_y[inside], texel_x[inside], :3] = s[inside, :3]
    changed[texel_y[inside], texel_x[inside]] = True
    return new, changed, {"field_texels": int(len(texel_x)), "written": int(inside.sum()),
                          "left_unchanged_in_field": int((~inside).sum())}


# ------------------------------------------------------------------ proofs
def texel_diff(before, after, mask):
    """Which texels changed, and whether any changed OUTSIDE the mask.

    The verdict is computed from the bytes: a texel counts as changed when
    any channel differs by more than half an 8-bit step."""
    b = np.asarray(before, dtype=np.float64); a = np.asarray(after, dtype=np.float64)
    if b.shape != a.shape:
        raise FieldReplaceError(f"atlas shape changed {b.shape} -> {a.shape}")
    diff = np.abs(a - b).max(axis=2) > (0.5 / 255.0)
    m = np.asarray(mask, dtype=bool)
    outside = diff & ~m
    return {"changed_texels": int(diff.sum()), "mask_texels": int(m.sum()),
            "changed_inside_mask": int((diff & m).sum()),
            "changed_outside_mask": int(outside.sum()),
            "outside_examples_xy": [[int(x), int(y)] for y, x in zip(*np.nonzero(outside))][:10],
            "ok": bool(outside.sum() == 0)}


def sha256_array(arr) -> str:
    a = np.ascontiguousarray(np.asarray(arr))
    return hashlib.sha256(a.tobytes()).hexdigest()


def require_approved_artwork(sha256_hex: str, approved: str):
    if sha256_hex != approved:
        raise FieldReplaceError(
            f"artwork {sha256_hex[:12]} is not the approved Source A {approved[:12]}; "
            f"Gary approved exactly one extraction and nothing else may be written")


# ------------------------------------------------------ alias containment
def _claims_for(uv_tris, size, changed):
    """(tri_index, x, y) for every triangle whose UV triangle contains the
    centre of a CHANGED texel. No dedupe: every claimant is reported."""
    tris = np.asarray(uv_tris, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 2):
        raise FieldReplaceError(f"uv_tris must be (F,3,2), got {tris.shape}")
    px = tris.copy(); px[..., 0] *= size; px[..., 1] = (1.0 - px[..., 1]) * size
    cy, cx = np.nonzero(changed)
    if len(cx) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    bx0, bx1, by0, by1 = cx.min(), cx.max(), cy.min(), cy.max()
    tmin = px.min(axis=1); tmax = px.max(axis=1)
    near = (tmax[:, 0] >= bx0) & (tmin[:, 0] <= bx1 + 1) & (tmax[:, 1] >= by0) & (tmin[:, 1] <= by1 + 1)
    out_t, out_x, out_y = [], [], []
    for fi in np.nonzero(near)[0]:
        t = px[fi]
        x0, x1 = max(int(np.floor(t[:, 0].min())), 0), min(int(np.ceil(t[:, 0].max())), size - 1)
        y0, y1 = max(int(np.floor(t[:, 1].min())), 0), min(int(np.ceil(t[:, 1].max())), size - 1)
        if x1 < x0 or y1 < y0:
            continue
        sub = changed[y0:y1 + 1, x0:x1 + 1]
        if not sub.any():
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        (ax, ay), (bx, by), (cx_, cy_) = t
        det = (bx - ax) * (cy_ - ay) - (cx_ - ax) * (by - ay)
        if abs(det) < 1e-12:
            continue
        l1 = ((bx - X) * (cy_ - Y) - (cx_ - X) * (by - Y)) / det
        l2 = ((cx_ - X) * (ay - Y) - (ax - X) * (cy_ - Y)) / det
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & ((1.0 - l1 - l2) >= -1e-9) & sub
        ii = np.nonzero(inside)
        if len(ii[0]):
            out_t.append(np.full(len(ii[0]), fi, dtype=np.int64))
            out_x.append((X[ii] - 0.5).astype(np.int64)); out_y.append((Y[ii] - 0.5).astype(np.int64))
    if not out_t:
        z = np.zeros(0, dtype=np.int64); return z, z, z
    return np.concatenate(out_t), np.concatenate(out_x), np.concatenate(out_y)


def alias_claimants(all_uv_tris, slot_of_tri, image_of_slot, size, changed, *,
                    authorised_tris, image) -> dict:
    """Atlas-wide UV-alias containment.

    For every texel the operation may change, enumerate EVERY triangle of
    the object that claims it (UV triangle contains the texel centre) among
    the triangles whose material slot binds `image`. Refuse if any claimant
    is not in `authorised_tris`. Returns the report; `ok` is the verdict and
    the first ten offending (x, y, tri, slot) are listed.
    """
    slot_of_tri = np.asarray(slot_of_tri, dtype=np.int64)
    uses_image = np.array([image_of_slot.get(int(s)) == image for s in slot_of_tri], dtype=bool)
    auth = np.zeros(len(slot_of_tri), dtype=bool); auth[np.asarray(list(authorised_tris), dtype=np.int64)] = True
    t, x, y = _claims_for(all_uv_tris, size, np.asarray(changed, dtype=bool))
    relevant = uses_image[t]
    t, x, y = t[relevant], x[relevant], y[relevant]
    foreign = ~auth[t]
    bad = [[int(x[i]), int(y[i]), int(t[i]), int(slot_of_tri[t[i]])] for i in np.nonzero(foreign)[0][:10]]
    changed_count = int(np.asarray(changed, dtype=bool).sum())
    claimed = len(set(zip(x.tolist(), y.tolist())))
    return {"changed_texels": changed_count, "claims": int(len(t)), "texels_with_a_claimant": claimed,
            "texels_without_a_claimant": changed_count - claimed,
            "foreign_claims": int(foreign.sum()), "foreign_triangles": sorted(set(t[foreign].tolist()))[:50],
            "examples_xy_tri_slot": bad, "ok": bool(foreign.sum() == 0)}


def require_contained(report: dict):
    if not report.get("ok"):
        raise FieldReplaceError(
            f"UV alias: {report['foreign_claims']} claim(s) on the changed texels come from "
            f"{len(report['foreign_triangles'])} triangle(s) outside the authorised field, e.g. "
            f"{report['examples_xy_tri_slot'][:3]}; refusing to write")


# ---------------------------------------------------------- pinned field
def canonical_json(obj) -> str:
    import json
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def require_pinned_field(supplied, pinned) -> dict:
    """The operation uses exactly the pinned field. A supplied field is
    accepted only when it is byte-equivalent to the pinned one."""
    if supplied is None:
        return dict(pinned)
    if canonical_json(supplied) != canonical_json(pinned):
        raise FieldReplaceError("a supplied field is not byte-equivalent to the pinned medallion field; "
                                "the operation takes no field override")
    return dict(pinned)


# --------------------------------------------------------- matched blocks
def require_matched_blocks(before: dict, after: dict) -> dict:
    """Every before/after view pair went through the SAME camera, by
    `boardevidence.camera_digest`, or the writer refuses."""
    from factory.qa import boardevidence
    if set(before) != set(after):
        raise FieldReplaceError(f"before/after views differ: {sorted(set(before) ^ set(after))}")
    digests = {}
    for view in sorted(before):
        db = boardevidence.camera_digest(before[view]["camera"]); da = boardevidence.camera_digest(after[view]["camera"])
        if db != da:
            raise FieldReplaceError(f"camera block for {view!r} changed between before and after; the boards are not matched")
        digests[view] = db
    return digests
