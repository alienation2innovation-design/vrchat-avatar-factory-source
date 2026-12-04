"""CLI: classify the budget eye's defective layers and REPAIR them from the verified ORIGINAL surface.

    python -m tools.relay_eye_topology [--out-root builds/_work/relay-v1]

Writes a FRESH `eye-topology-<UTC>/` (never reuses one):
    eye-topology.json       predeclared rules, defect classification before/after, region/ring/patch numbers, stitching,
                            correspondence (same tolerances as 73122918), iris/pupil ellipses, arch margins, Blink plan, views
    eye-overlay3.json       af-relay-eye-overlay/3 with top-level "destination" {path, sha256} = the repaired working mesh
    repaired-working-mesh.glb / .npz   DERIVED WORKING MESH (not a production candidate), positions in the budget model frame
    eye-<side>-layers-before.png / -after.png, -class-masks.png, -lid-transfer-coverage.png
Exit 0 only if every gate of BOTH eyes passes.  Host-side only: no Blender, no Meshy, no writers.
"""
from __future__ import annotations

import argparse
import cv2
import datetime as dt
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factory.dcc import relay_eye_boundary as E  # noqa: E402
from factory.dcc import relay_eye_flip as RF  # noqa: E402
from factory.dcc import relay_eye_observability as RO  # noqa: E402
from factory.qa import eye_observability as QO  # noqa: E402
from factory.dcc import relay_eye_semantics as S  # noqa: E402
from factory.dcc import relay_eye_shell as SH  # noqa: E402
from factory.dcc import relay_eye_topology as TP  # noqa: E402
from factory.dcc import relay_eye_topology_dest as DW  # noqa: E402
from factory.qa import eye_boundary as QB  # noqa: E402
from factory.qa import eye_semantics as QS  # noqa: E402
from factory.qa import eye_topology as QT  # noqa: E402
from tools import relay_eye_boundary as T  # noqa: E402
from tools import relay_eye_semantics as TS  # noqa: E402

SIDES = ("left", "right")
FROZEN = ROOT / "contracts/eye/relay-eye-topology-frozen-v6.json"


def apply_frozen(path):
    """Load the frozen parameters, hash them, make them THE live rules, and verify the code's own constants equal them."""
    frozen, sha = QO.load_frozen(path)
    applied = {}
    for k, v in frozen["rules"].items():
        applied[k] = v
        TP.RULES[k] = tuple(v) if isinstance(v, list) else v
    pt = frozen["patch"]
    assert (QT.PATCH["fine_mean_edge_mm"], QT.PATCH["fine_p95_edge_mm"], QT.PATCH["max_triangles"]) == (pt["fine_mean_edge_mm"], pt["fine_p95_edge_mm"], pt["max_triangles"]), "QT.PATCH differs from the frozen file"
    ct = frozen["correspondence_tolerances"]
    assert QT.TOLERANCES_CORRESPONDENCE["residual_mm"] == ct["residual_mm"] and QT.TOLERANCES_CORRESPONDENCE["layer_gap_mm"] == ct["layer_gap_mm"], "tolerances differ from the frozen file"
    assert abs(np.degrees(np.arccos(QT.TOLERANCES_CORRESPONDENCE["normal_cos_min"])) - ct["normal_degrees"]) < 1e-6
    assert abs(np.degrees(np.arccos(QT.TOLERANCES_CORRESPONDENCE["normal_cos_face_min"])) - ct["facet_normal_degrees"]) < 1e-6
    ap_ = frozen.get("appearance")
    if ap_ is not None:
        QT.APPEARANCE["delta_e_bound"] = ap_["delta_e_bound"]
        QT.APPEARANCE["black_lightness_max"] = ap_["black_lightness_max"]
        QT.APPEARANCE["original_lightness_min"] = ap_["original_lightness_min"]
    op = frozen.get("opening")
    if op is not None:
        assert (QT.OPENING["offset_mm"], QT.OPENING["vertex_tolerance_mm"], QT.OPENING["area_relative_tolerance"], QT.OPENING["on_boundary_tolerance_mm"], QT.OPENING["on_loop_tolerance_mm"]) == \
            (op["offset_mm"], op["vertex_tolerance_mm"], op["area_relative_tolerance"], op["on_boundary_tolerance_mm"], op["on_loop_tolerance_mm"]), "QT.OPENING differs from the frozen file"
        assert abs(op["on_boundary_tolerance_mm"] - ct["residual_mm"]) < 1e-9, "the on-boundary tolerance IS the unchanged correspondence residual tolerance"
        assert tuple(QT.OPENING_INTERIOR_CLASSES) == tuple(op["interior_classes"]), "opening interior classes differ from the frozen file"
    return frozen, sha, applied


def _jd(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def ndi_erode(m, it=2):
    from scipy import ndimage as _nd
    return _nd.binary_erosion(m, iterations=it)


def ndi_dilate(m, it=2):
    from scipy import ndimage as _nd
    return _nd.binary_dilation(m, iterations=it)


def _r(a, nd=7):
    return np.round(np.asarray(a, float), nd).tolist()


def _repo_path(p):
    """Repo-relative POSIX path when inside the repository, absolute otherwise."""
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(Path(p).resolve())


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# --------------------------------------------------------------------- images

def _arr_sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def flip_surface_report(world, orig, P, old_tris, new_tris, rows, grid=9):
    """Neutral surface deviation of the flipped quads: the changed rows before / after, sampled on a barycentric grid, against the verified ORIGINAL
    surface (source frame, mm), against each other (old surface vs new surface, both directions) and the triangle normals against the original's."""
    pts_b = np.array([(i / (grid - 1), j / (grid - 1)) for i in range(grid) for j in range(grid - i)])
    w = np.column_stack([1 - pts_b.sum(1), pts_b])

    def samples(tris):
        q = P[tris]
        return (q[:, None, 0, :] * w[None, :, 0:1] + q[:, None, 1, :] * w[None, :, 1:2] + q[:, None, 2, :] * w[None, :, 2:3]).reshape(-1, 3)

    def to_src(p):
        return (world["M"] @ np.vstack([p.T, np.ones(len(p))]))[:3].T
    rows = np.asarray(sorted(rows))
    o, n = old_tris[rows], new_tris[rows]
    so, sn = samples(o), samples(n)
    d_old = orig.distance_mm(to_src(so))
    d_new = orig.distance_mm(to_src(sn))

    def to_tris(pts, tris):
        best = np.full(len(pts), np.inf)
        for t_ in tris:
            a_, b_, c_ = (np.broadcast_to(P[v], pts.shape) for v in t_)
            pt, _ = E._closest_on_triangles(pts, a_, b_, c_)
            best = np.minimum(best, np.linalg.norm(pt - pts, axis=1))
        return best
    sc = world["scale"] * 1000.0
    new_to_old = to_tris(sn, o) * sc
    old_to_new = to_tris(so, n) * sc

    def normals(tris):
        q = P[tris]
        nn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        return nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-30)
    def orig_normals(tris):
        c = P[tris].mean(1)
        tri, _, _, _ = orig.closest(to_src(c))
        f = orig.F[tri]
        nn = np.cross(orig.P[f[:, 1]] - orig.P[f[:, 0]], orig.P[f[:, 2]] - orig.P[f[:, 0]])
        nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-30)
        return (np.asarray(world["M"])[:3, :3] @ nn.T).T
    def ang(a, b):
        return np.degrees(np.arccos(np.clip((a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30), -1, 1)))
    on, nn_ = normals(o), normals(n)
    ono = orig_normals(o)
    ono2 = orig_normals(n)
    a_oo, a_no = ang(on, ono), ang(nn_, ono2)
    a_on = ang(on, nn_)
    return dict(rows=[int(r) for r in rows], samples_per_triangle=int(len(w)),
                max_distance_to_original_mm=dict(before=float(d_old.max()), after=float(d_new.max())),
                p99_distance_to_original_mm=dict(before=float(np.percentile(d_old, 99)), after=float(np.percentile(d_new, 99))),
                max_new_surface_to_old_surface_mm=float(new_to_old.max()), max_old_surface_to_new_surface_mm=float(old_to_new.max()),
                max_triangle_normal_angle_to_original_deg=dict(before=float(a_oo.max()), after=float(a_no.max())),
                max_angle_between_old_and_new_triangle_normals_deg=float(a_on.max()),
                tolerances=dict(residual_mm=QT.TOLERANCES_CORRESPONDENCE["residual_mm"], normal_degrees=float(np.degrees(np.arccos(QT.TOLERANCES_CORRESPONDENCE["normal_cos_min"]))),
                                facet_normal_degrees=float(np.degrees(np.arccos(QT.TOLERANCES_CORRESPONDENCE["normal_cos_face_min"])))))


def layer_map(eye, cls, R, side, out, tag, merged=None, patch_side=None, pre=None):
    from PIL import Image, ImageDraw
    Z, half_mm = 10, 46
    im = Image.new("RGB", (2 * half_mm * Z, 2 * half_mm * Z), (24, 24, 24))
    d = ImageDraw.Draw(im)

    def P(xy):
        return [((x * 1000 + half_mm) * Z, (half_mm - y * 1000) * Z) for x, y in xy]
    fr = eye.fr
    rgb = np.clip(eye.ch["rgb"], 0, 255).astype(np.uint8)[::-1]
    base = Image.fromarray(rgb).resize((int(2 * eye.half * 1000 * Z), int(2 * eye.half * 1000 * Z)))
    off = int((half_mm - eye.half * 1000) * Z)
    dark = Image.blend(Image.new("RGB", base.size, (24, 24, 24)), base, 0.35)
    im.paste(dark, (off, off))
    F, L = eye.F, eye.L
    near = np.flatnonzero((np.hypot(*L[F].mean(1)[:, :2].T) < 0.044) & (np.abs(L[F].mean(1)[:, 2]) < 0.06))
    layer = dict(zip(cls["tri"], cls["layer"]))
    defect = set(int(t) for t, df in zip(cls["tri"], cls["defective"]) if df)
    if tag == "before":
        for t in near:
            lay = layer.get(int(t))
            if lay is None:
                continue
            col = {"facial": (120, 200, 120), "other_shell": (80, 140, 255), "behind": (70, 70, 70)}[lay]
            if int(t) in defect:
                d.polygon(P(L[F[t], :2]), fill=(160, 0, 0), outline=(255, 60, 60))
            elif R[t]:
                d.polygon(P(L[F[t], :2]), outline=(255, 220, 0))
            else:
                d.polygon(P(L[F[t], :2]), outline=col)
        d.text((8, 6), "BEFORE (budget). red = DEFECTIVE facial triangles, yellow = removal region, green = facial, blue = other shell (horn/hair), grey = behind", fill=(255, 255, 255))
    else:
        for t in near:
            lay = layer.get(int(t))
            col = {"facial": (120, 200, 120), "other_shell": (80, 140, 255), "behind": (70, 70, 70)}.get(lay, (70, 70, 70))
            d.polygon(P(L[F[t], :2]), outline=col)
        d.text((8, 6), "AFTER (repaired). green = retained budget facial, blue = other shell untouched, bright green fill = NEW patch from the original", fill=(255, 255, 255))
        for t in patch_side:
            d.polygon(P(L[F[t], :2]), outline=(0, 255, 160))
    p = out / f"eye-{side}-layers-{tag}.png"
    im.save(p)
    return p.name


# --------------------------------------------------------------------- overlay

def overlay_block(r2, tag):
    a = r2["a"]
    fr = a["frames"]
    rev = E.inner_to_outer(fr)
    key = "bud" if tag == "eyes" else "src"
    C, B = (fr["center_t"], fr["B_t"]) if tag == "eyes" else (fr["center_s"], fr["B_s"])

    def arr(name):
        P = np.asarray(r2["curves_mapped"][name][key]["pos"])
        return _r(P[::-1] if rev else P)
    cur = r2["curves"]
    n_ap = len(cur["upper"])
    idx = np.flatnonzero(cur["bridged_idx"])
    spans = []
    if len(idx):
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            spans.append([int(n_ap - 1 - run[-1]), int(n_ap - 1 - run[0])] if rev else [int(run[0]), int(run[-1])])
    spans.sort()
    ik, ok_ = (1, 0) if rev else (0, 1)
    return dict(regions={k: [_r(i[key]["pos"]) for i in r2["mapped"][k]] for k in r2["mapped"]},
                curves=dict(aperture=arr("aperture"), lid_upper_boundary=arr("lid_upper_boundary"), lower_lid=arr("lower_lid")),
                inner_canthus=_r(r2["curves_mapped"]["canthi"][key]["pos"][ik]), outer_canthus=_r(r2["curves_mapped"]["canthi"][key]["pos"][ok_]),
                bridged_spans=spans, center=_r(C), forward=_r(B[2]), up=_r(B[1]))


def view_directions(fr):
    """Matched front / bilateral-oblique camera axes (unit vectors) in the budget and the original frame."""
    out = {}
    for tag, B in (("destination", fr["B_t"]), ("source", fr["B_s"])):
        ax, up, fw = B
        def rot(deg):
            a = np.radians(deg)
            return _r(np.cos(a) * fw + np.sin(a) * ax, 6)
        out[tag] = dict(front=_r(fw, 6), oblique_inner=rot(+35 if fr["inner_sign"] > 0 else -35), oblique_outer=rot(-35 if fr["inner_sign"] > 0 else +35),
                        up=_r(up, 6), axis=_r(ax, 6))
    return out




def appearance_report(world, merged, shell_rep, family, atlas, orig, ctx):
    """APPEARANCE-FIDELITY gate: colour of every NEW / CHANGED triangle through its destination UV and material vs the ORIGINAL's colour at the
    corresponding original surface point.  Groups: the patch, the split shell triangles, the cap triangles; plus the reference population of the
    untouched budget triangles in the eye zones (the budget bake's own fidelity)."""
    Bw = np.array(QT.APPEARANCE["bary"])
    P1 = merged["positions"].astype(np.float64)
    src = world["src"]
    M = world["M"]

    def colours(tris, uv_arr, img):
        q = P1[tris]
        pts = np.einsum("sk,tkj->tsj", Bw, q)
        uv = np.einsum("sk,tkj->tsj", Bw, uv_arr[tris].astype(np.float64))
        dest = E._bilinear(img, uv.reshape(-1, 2)).reshape(len(tris), len(Bw), 3)
        ps = (M @ np.vstack([pts.reshape(-1, 3).T, np.ones(pts.shape[0] * pts.shape[1])]))[:3].T
        t_, b_, _, _ = orig.closest(ps)
        uvo = np.einsum("mk,mkj->mj", b_, src["uv"].astype(np.float64)[src["indices"][t_]])
        oc = E._bilinear(world["src_img"], uvo).reshape(len(tris), len(Bw), 3)
        return dest, oc
    bound = QT.APPEARANCE["delta_e_bound"]
    out, problems = {}, []
    Fr = world["tgt"]["indices"].astype(np.int64)
    keep = np.ones(len(Fr), bool)
    keep[merged["removed"]] = False
    row = np.cumsum(keep) - 1
    touched = np.isin(family, np.array(shell_rep["touched_original_triangle_ids"], np.int64))
    kids = np.flatnonzero(touched & keep)
    groups = dict(patch=(merged["patch_tris"], merged["uv_patch"], atlas), shell_split_triangles=(merged["budget_tris"][row[kids]], merged["uv_budget"], world["tgt_img"]),
                  cap_triangles=(merged["cap_tris"], merged["uv_budget"], world["tgt_img"]))
    for name, (tris, uv_arr, img) in groups.items():
        if not len(tris):
            out[name] = dict(triangles=0, failed=0, failed_black=0, failed_delta_e=0, max_median_delta_e=0.0)
            continue
        d_, o_ = colours(np.asarray(tris), uv_arr, img)
        st, fail, med = QT.appearance_stats(d_, o_, bound)
        worst = np.argsort(-med)[:5]
        st["worst"] = [dict(triangle=int(i), median_delta_e=round(float(med[i]), 1), failing=bool(fail[i]),
                            centroid_budget_m=[round(float(v), 5) for v in P1[np.asarray(tris)[i]].mean(0)]) for i in worst]
        st["failing_triangles"] = [int(i) for i in np.flatnonzero(fail)[:40]]
        out[name] = st
        problems += QT.check_appearance(st, name)
    # reference population: untouched retained budget triangles whose centroid lies in an eye zone
    ref_ids = []
    for side in SIDES:
        e_, zm_ = ctx[side]["eye"], ctx[side]["zm"]
        ids_ = np.flatnonzero(keep & ~touched)
        cen_ = e_.L[Fr[ids_]].mean(1)
        i_, j_ = e_.px(cen_[:, :2])
        ref_ids.append(ids_[zm_["zone"][j_, i_] & e_.inside_chart(cen_[:, :2])])
    ref = np.unique(np.concatenate(ref_ids))
    d_, o_ = colours(merged["budget_tris"][row[ref]], merged["uv_budget"], world["tgt_img"])
    st, _, med = QT.appearance_stats(d_, o_, None)
    st["p999_median_delta_e"] = float(np.percentile(med, 99.9))
    out["reference_untouched_budget_in_zone"] = st
    return out, problems



def appearance_images(eye, world, merged, atlas, out, side, op_poly=None):
    """Clean TEXTURED view of the ORIGINAL source, of the repaired destination (patch atlas + budget texture), and its CLAY shading, over the same
    +-30 mm of the eye chart (orthographic, matched).  The opening is the void (dark)."""
    from PIL import Image
    Ps = (eye.M @ np.vstack([merged["positions"].astype(np.float64).T, np.ones(len(merged["positions"]))]))[:3].T
    fr = eye.fr
    kw = dict(center=fr["center_s"], B=fr["B_s"], half=eye.half, res=eye.res, zmin=-0.1, zmax=0.1)
    cp = E.render_chart(Ps, merged["patch_tris"], merged["uv_patch"].astype(np.float64), atlas, **kw)
    cb = E.render_chart(Ps, np.vstack([merged["budget_tris"], merged["cap_tris"]]), merged["uv_budget"].astype(np.float64), world["tgt_img"], **kw)
    use_p = cp["valid"] & (~cb["valid"] | (cp["z"] >= cb["z"] - 1e-4))
    rgb = np.where(use_p[..., None], cp["rgb"], cb["rgb"])
    z = np.where(use_p, cp["z"], cb["z"])
    valid = cp["valid"] | cb["valid"]
    gy, gx = np.gradient(np.where(valid, z, 0.0) * 1000.0)
    nz = 1.0 / np.sqrt(1.0 + gx ** 2 + gy ** 2)
    shade = np.clip(0.25 + 0.75 * (0.5 * nz + 0.5 * (-gx * 0.5 + gy * 0.5 + 1.0) / np.sqrt(1 + gx ** 2 + gy ** 2)), 0, 1)
    clay = np.where(valid, shade * 215, 20)[..., None].repeat(3, 2)
    c0 = int(round(0.030 / eye.res))
    n = eye.n
    sl = slice(n // 2 - c0, n // 2 + c0)
    def crop(a):
        return np.clip(a[sl, sl], 0, 255).astype(np.uint8)[::-1]
    orig_img = crop(np.where(eye.ch["valid"][..., None], eye.ch["rgb"], 20))
    panel = np.concatenate([orig_img, crop(np.where(valid[..., None], rgb, 20)), crop(clay)], axis=1)
    p = out / ("eye-%s-appearance-original-repaired-clay.png" % side)
    Image.fromarray(panel).save(p)
    names = [p.name]
    if op_poly is not None:
        from PIL import ImageDraw
        # canthus close-ups (original | repaired | clay) and the opening polygon drawn over the ORIGINAL clean textured source
        tiles = []
        for ext in (op_poly[np.argmin(op_poly[:, 0])], op_poly[np.argmax(op_poly[:, 0])]):
            ci, cj = eye.px(ext[None, :2])
            w_ = int(round(0.006 / eye.res))
            ys_, xs_ = slice(cj[0] - w_, cj[0] + w_), slice(ci[0] - w_, ci[0] + w_)
            row = [np.clip(a[ys_, xs_], 0, 255).astype(np.uint8)[::-1] for a in (np.where(eye.ch["valid"][..., None], eye.ch["rgb"], 20), np.where(valid[..., None], rgb, 20), clay)]
            tiles.append(np.concatenate(row, axis=1))
        cc = Image.fromarray(np.concatenate(tiles, axis=0)).resize((3 * 2 * w_ * 4, 2 * 2 * w_ * 4), Image.NEAREST)
        cc.save(out / ("eye-%s-canthi-original-repaired-clay.png" % side))
        names.append("eye-%s-canthi-original-repaired-clay.png" % side)
        Z = 20
        x0, x1, y0, y1 = op_poly[:, 0].min() - 0.002, op_poly[:, 0].max() + 0.002, op_poly[:, 1].min() - 0.004, op_poly[:, 1].max() + 0.004
        wpx, hpx = int((x1 - x0) * 1000 * Z), int((y1 - y0) * 1000 * Z)
        xs_ = x0 + (np.arange(wpx) + 0.5) / (1000 * Z)
        ys_ = y1 - (np.arange(hpx) + 0.5) / (1000 * Z)
        ii_, jj_ = eye.px(np.stack(np.meshgrid(xs_, ys_), -1).reshape(-1, 2))
        base = np.clip(eye.ch["rgb"][jj_, ii_], 0, 255).astype(np.uint8).reshape(hpx, wpx, 3)
        im2 = Image.fromarray(base)
        dd = ImageDraw.Draw(im2)
        pts = [((x - x0) * 1000 * Z, (y1 - y) * 1000 * Z) for x, y in op_poly]
        dd.line(pts + [pts[0]], fill=(0, 255, 255), width=2)
        im2.save(out / ("eye-%s-opening-over-original-source.png" % side))
        names.append("eye-%s-opening-over-original-source.png" % side)
    return names

# ------------------------------------------------------- ruling 2: proof and visual

def shell_final_proof(world0, world, merged, shell_rep, ctx, eyes0):
    """Horn-shell / inner-layer touch report for the FINAL repaired mesh: what was touched, what was not, and the hashes."""
    F0o = world0["tgt"]["indices"].astype(np.int64)
    P0o = world0["tgt"]["positions"].astype(np.float32)
    Fr = world["tgt"]["indices"].astype(np.int64)
    touched = np.array(shell_rep["touched_original_triangle_ids"], np.int64)
    keep = np.ones(len(Fr), bool)
    keep[merged["removed"]] = False
    row = np.cumsum(keep) - 1
    rep_ = {}
    for layer in ("other_shell", "behind"):
        ids = set()
        for side in SIDES:
            cb = ctx[side]["cls_b"]
            ids |= set(int(x) for x in cb["tri"][cb["layer"] == layer] if int(x) < len(F0o))
        ids = np.array(sorted(ids), np.int64)
        is_t = np.isin(ids, touched)
        is_rm = ~keep[ids]
        clean = ids[~is_t & ~is_rm]
        rep_[layer] = dict(
            triangles_in_neighbourhood=int(len(ids)), touched_by_refinement=int(is_t.sum()), removed_by_repair=int(is_rm.sum() - (is_rm & is_t).sum()),
            untouched_and_retained=int(len(clean)),
            positions_sha256_before=SH.sha(P0o[F0o[clean]]) if len(clean) else None,
            positions_sha256_after=SH.sha(merged["positions"][merged["budget_tris"][row[clean]]]) if len(clean) else None,
            identical=bool(len(clean) == 0 or SH.sha(P0o[F0o[clean]]) == SH.sha(merged["positions"][merged["budget_tris"][row[clean]]])))
    parents = []
    fam = shell_rep.get("_family")
    for p_ in touched:
        sides_ = {}
        for side in SIDES:
            e0, zm0 = eyes0[side]
            lay, off = SH.centroid_layer(e0, zm0, np.array([p_]))
            sides_[side] = dict(layer=str(lay[0]), centroid_offset_mm=round(float(off[0]), 1))
        kids = np.flatnonzero(fam == p_) if fam is not None else np.array([p_])
        parents.append(dict(triangle=int(p_), before=sides_, children=int(len(kids)),
                            children_removed_by_repair=int((~keep[kids]).sum())))
    rep_["touched_parents"] = parents
    rep_["touched_before_after_triangle_counts"] = dict(before=int(len(touched)), after=int(sum(p_["children"] for p_ in parents)))
    return rep_


def shell_map(eyes0, eyes1, shell_rep, family, side, out):
    """before / after layer map + depth difference over the eye chart: the shell geometry is unchanged, only its triangulation."""
    from PIL import Image, ImageDraw
    Z, half_mm = 8, 46
    Wd = 2 * half_mm * Z
    im = Image.new("RGB", (3 * Wd + 24, Wd + 28), (20, 20, 20))
    d = ImageDraw.Draw(im)
    touched = set(shell_rep["touched_original_triangle_ids"])
    col = {"facial": (120, 200, 120), "other_shell": (80, 140, 255), "behind": (90, 90, 90)}
    stats = {}
    zb = []
    for k, (e, zmk) in enumerate((eyes0[side], eyes1[side])):
        ox = k * (Wd + 12)
        F, L = e.F, e.L
        allt = np.arange(len(F))
        lay, _ = SH.centroid_layer(e, zmk, allt)
        q = L[F][:, :, :2] * 1000
        near = np.flatnonzero((q[:, :, 0].max(1) > -half_mm) & (q[:, :, 0].min(1) < half_mm) & (q[:, :, 1].max(1) > -half_mm) & (q[:, :, 1].min(1) < half_mm))
        in_t = np.array([(int(t_) in touched) if k == 0 else (int(family[t_]) in touched) for t_ in near])
        for t_, tt in zip(near, in_t):
            poly = [(ox + (x + half_mm) * Z, (half_mm - y) * Z) for x, y in q[t_]]
            if tt:
                d.polygon(poly, fill=(120, 20, 20), outline=(255, 140, 60))
            else:
                d.polygon(poly, outline=col[str(lay[t_])])
        stats["before" if k == 0 else "after"] = dict(other_shell=int(((lay[near]) == "other_shell").sum()), facial=int((lay[near] == "facial").sum()), behind=int((lay[near] == "behind").sum()),
                                                      touched_or_children=int(in_t.sum()))
        fid, z = SH.zbuffer_front(e, allt)
        zb.append((fid, z))
        d.text((ox + 6, Wd + 6), ("BEFORE: original budget" if k == 0 else "AFTER: refined (children outlined orange)") + "  green facial / blue other shell (horn) / grey behind", fill=(255, 255, 255))
    z0, z1 = zb[0][1], zb[1][1]
    both = (zb[0][0] >= 0) & (zb[1][0] >= 0)
    dz = np.where(both, np.abs(z0 - z1), 0.0) * 1000.0
    cover = ((zb[0][0] >= 0) != (zb[1][0] >= 0))
    # the touched footprint: every ORIGINAL triangle that was split (and its edge neighbours), rasterised in the eye chart and dilated by 3 px
    e0 = eyes0[side][0]
    foot = np.zeros((e0.n, e0.n), np.uint8)
    for t_ in shell_rep["touched_original_triangle_ids"]:
        pts_ = np.round(((e0.L[e0.F[t_], :2] + e0.half) / e0.res - 0.5) * 16).astype(np.int32)
        cv2.fillConvexPoly(foot, pts_, 1, shift=4)
    foot = ndi_dilate(foot.astype(bool), 3)
    cover_diff = int((cover & ~foot).sum())
    inside_max, outside_max = float(dz[foot].max()) if foot.any() else 0.0, float(dz[~foot].max())
    img = np.clip(dz / max(float(dz.max()), 1e-9) * 255, 0, 255).astype(np.uint8)[::-1]
    pan = Image.fromarray(np.stack([img] * 3, -1)).resize((Wd, Wd))
    im.paste(pan, (2 * (Wd + 12), 0))
    d.text((2 * (Wd + 12) + 6, Wd + 6), "DEPTH DIFFERENCE |z after - z before|: max %.2f mm inside the touched footprint, %.1e mm outside; coverage change outside %d px" % (inside_max, outside_max, cover_diff), fill=(255, 255, 255))
    p = out / ("shell-%s-before-after.png" % side)
    im.save(p)
    return p.name, dict(stats, max_abs_depth_difference_inside_touched_footprint_mm=inside_max, max_abs_depth_difference_outside_touched_footprint_mm=outside_max,
                        pixels_with_different_coverage_outside_footprint=cover_diff, touched_footprint_pixels=int(foot.sum()))


# ------------------------------------------------------------------------ main

def run(out_root, frozen_path=None):
    FROZEN_ = Path(frozen_path) if frozen_path else FROZEN
    frozen, frozen_sha, frozen_applied = apply_frozen(FROZEN_)
    obs = frozen["observability"]
    min_bridge_m = frozen["arch"]["min_bridge_width_mm"] / 1000.0
    world0 = E.load_world(T.SOURCE, T.SOURCE_SHA, T.TARGET, T.TARGET_SHA, T.PARAMS, T.REGISTRATION, T.OLD_OVERLAY)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(out_root) / f"eye-topology-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    orig = TP.OriginalSurface(world0)
    # ---- Gary ruling 2 (limited): geometry-preserving refinement of the budget shell triangles that hide the brow skin (see relay_eye_shell)
    r_pre = {s_: DW.analyze_semantics_declared(world0, s_, min_bridge_m) for s_ in SIDES}
    zm_pre = {}

    def eyes_fn(wc):
        res_ = {}
        for s_ in SIDES:
            e_ = TP.Eye(wc, s_, r_pre[s_])
            if s_ not in zm_pre:
                zm_pre[s_] = TP.zone_masks(e_)
            res_[s_] = (e_, zm_pre[s_])
        return res_
    Minv0 = np.linalg.inv(world0["M"])
    snap_max = TP.RULES["shell_snap_max_mm"]

    def snap_fn(new_p):
        """A new (edge-midpoint) vertex within `shell_snap_max_mm` of the verified original is placed ON it; otherwise it stays on the chord."""
        ps_ = (world0["M"] @ np.vstack([new_p.T, np.ones(len(new_p))]))[:3].T
        _, _, pt_o_, d_o_ = orig.closest(ps_)
        ok_ = (d_o_ > 0) & (d_o_ <= snap_max)
        out_ = new_p.copy()
        if ok_.any():
            out_[ok_] = (Minv0 @ np.vstack([pt_o_[ok_].T, np.ones(int(ok_.sum()))]))[:3].T
        return out_

    def extra_flag_fn(wc, eyes_now):
        """Triangles on both sides of every ring edge that blocks a stitch (the chord deviates > face_tol from the original)."""
        ids_ = set()
        for s_, (e_, zm_) in eyes_now.items():
            w_ = TP._weld(e_)
            adj_ = TP.triangle_adjacency(w_, len(e_.F))
            cls_ = TP.classify(e_, orig, zm_)
            _, _, lg_ = TP.region_with_pockets(e_, zm_, cls_, w_, adj_, orig, opening_poly=TP.declare_opening(r_pre[s_])["polygon_xy"], tol_m=TP.RULES["opening_on_loop_tol_mm"] / 1000.0)
            ids_ |= set(lg_["_blockers"])
        return ids_
    new_tgt, shell_rep, shell_family = SH.refine_shell(world0, eyes_fn, rounds=int(TP.RULES["shell_refine_rounds"]), min_edge_m=TP.RULES["shell_refine_min_edge_mm"] / 1000.0,
                                                       extra_flag_fn=extra_flag_fn, snap_fn=snap_fn)
    world = dict(world0)
    world["tgt"] = new_tgt
    shell_problems = QT.check_shell_refinement(shell_rep, snap_max, allowed_touched_max=int(frozen["shell_edit"]["max_touched_fraction_of_budget_triangles"] * len(world0["tgt"]["indices"])))
    ctx, regions, patches, ring_check = {}, {}, {}, {}
    W = adj = None
    for side in SIDES:
        r = DW.analyze_semantics_declared(world, side, min_bridge_m)
        eye = TP.Eye(world, side, r)
        if W is None:
            W = TP._weld(eye)
            adj = TP.triangle_adjacency(W, len(eye.F))
        zm = TP.zone_masks(eye)
        cls_b = TP.classify(eye, orig, zm)
        opening = TP.declare_opening(r)
        R, rings, log = TP.region_with_pockets(eye, zm, cls_b, W, adj, orig, opening_poly=opening["polygon_xy"], tol_m=TP.RULES["opening_on_loop_tol_mm"] / 1000.0)
        unrepairable_tris = log.get("_unrepairable_tris", [])
        fch = zm["fchart"]
        feats = [r["lid_top"]]                       # the aperture and lower-lid curves ARE the opening boundary now
        first_v = {}
        for t_ in range(len(W)):
            for k_ in range(3):
                first_v.setdefault(int(W[t_, k_]), int(eye.F[t_, k_]))
        pas, pvs, pts = [], [], []
        n_with_opening = 0
        for rg in rings:
            if rg["nested_in"] is not None:
                continue
            ring_poly = eye.L[[first_v[w_] for w_ in rg["loop"]], :2]
            has_open = bool(TP.point_in_polygon(opening["polygon_xy"], ring_poly).all())
            n_with_opening += int(has_open)
            patch = TP.build_patch(eye, zm, R, rg["loop"], W, fch, feats, orig, opening=opening["polygon_xy"] if has_open else None)
            pv = TP.patch_vertices(eye, patch, fch, orig)
            pas.append(TP.eye_patch_arrays(eye, patch, pv))
            pvs.append(pv)
            pts.append(patch)
        TP.need(n_with_opening == 1, "the declared opening lies inside %d patch rings (must be exactly 1)" % n_with_opening)
        ctx[side] = dict(r=r, eye=eye, zm=zm, cls_b=cls_b, R=R, rings=rings, log=log, fch=fch, patches=pts, pvs=pvs, pas=pas, opening=opening)
        # retained triangles INSIDE a patch footprint that would end up IN FRONT of (or on) the new surface would hide it: remove them too
        omega = np.zeros((eye.n, eye.n), bool)
        for pt_ in pts:
            omega |= S.raster_polygon(pt_["ring_xy"], eye.half, eye.res, eye.n)
        cen_all = eye.L[eye.F].mean(1)
        ii_, jj_ = eye.px(cen_all[:, :2])
        off_loc = (cen_all[:, 2] - TP.ref_z(zm, eye, cen_all[:, 0], cen_all[:, 1])) * 1000.0
        omega_in = ndi_erode(omega)
        S7_ = TP.tri_samples(eye.L, eye.F, np.arange(len(eye.F)))
        front_hit = np.zeros(len(eye.F), bool)
        for k_ in range(7):
            i7, j7 = eye.px(S7_[:, k_, :2])
            z7 = (S7_[:, k_, 2] - TP.ref_z(zm, eye, S7_[:, k_, 0], S7_[:, k_, 1])) * 1000.0
            front_hit |= omega_in[j7, i7] & (z7 > 0.4) & (z7 <= TP.RULES["horn_offset_mm"])
        extra = (front_hit | (omega[jj_, ii_] & (off_loc > -0.4) & (off_loc <= TP.RULES["horn_offset_mm"]))) & ~R & eye.inside_chart(cen_all[:, :2])
        # guardrail (c): only the front-most FACIAL sheet and pit wall INSIDE the declared opening may be removed; a hidden inner-layer chord /
        # horn-root skirt outside it stays (the horn rising through the skin is not a layer in front of a defect)
        keep_out_ = TP.keep_out_mask(eye, zm, cls_b, opening["polygon_xy"], TP.RULES["opening_on_loop_tol_mm"] / 1000.0)
        log["in_front_kept_by_guardrail_c"] = int((extra & keep_out_).sum())
        extra &= ~keep_out_
        log["in_front_of_patch_removed"] = int(extra.sum())
        R = R | extra
        ctx[side]["R"] = R
        ctx[side]["omega"] = omega
        regions[side], patches[side] = R, pas
    # patch texture: the ORIGINAL's colour baked under every patch texel (chart half width covers every patch vertex)
    hb = TP.patch_half_for([ctx[s_]["patches"] for s_ in SIDES])
    for s_ in SIDES:
        for patch_, pa_ in zip(ctx[s_]["patches"], ctx[s_]["pas"]):
            TP.set_patch_uv(patch_, pa_, hb)
    P0_, F0_ = world["tgt"]["positions"].astype(np.float64), world["tgt"]["indices"].astype(np.int64)
    closure_log = []
    # (an iterative closure of such loops was tried and rejected: it pulls the whole hidden inner layer into the removal - see the report)
    omega_by_side = {s_: ctx[s_]["omega"] for s_ in SIDES}
    merged = TP.merge_eyes(world, regions, patches)
    # ---- open interior boundary loops created by the repair: close them (cap) and prove none remain
    P1_ = merged["positions"].astype(np.float64)
    F1_ = np.vstack([merged["budget_tris"], merged["patch_tris"]])
    created_all, cinfo = TP.created_open_loops(P0_, F0_, P1_, F1_)
    # the declared OPENING is the only boundary loop the repair is allowed to create: identify it by its vertex positions
    hole_keys, hole_vertex_idx = {}, {}
    for side in SIDES:
        for j_, pt_ in enumerate(ctx[side]["patches"]):
            if pt_["n_hole"]:
                off_ = merged["patch_offset"]["%s:%d" % (side, j_)]
                idx_ = np.arange(off_ + pt_["n_ring"], off_ + pt_["n_ring"] + pt_["n_hole"])
                hole_vertex_idx[side] = idx_
                hole_keys[side] = set(map(tuple, np.round(P1_[idx_] * 1e6).astype(np.int64)))

    def split_opening(loops_):
        by_side, others = {}, []
        for lp_ in loops_:
            ks_ = set(map(tuple, np.round(P1_[np.asarray(lp_)] * 1e6).astype(np.int64)))
            hit_ = [s_ for s_ in SIDES if ks_ == hole_keys[s_]]
            if hit_:
                by_side.setdefault(hit_[0], []).append(lp_)
            else:
                others.append(lp_)
        return by_side, others
    opening_loops_before, created = split_opening(created_all)
    caps, cap_report = TP.cap_loops(P1_, F1_, created, view_dirs=[ctx[s_]["eye"].fr["B_t"][2] for s_ in SIDES]) if created else (np.zeros((0, 3), np.int64), [])
    # a cap is accepted only if it lies BEHIND the repaired surface (an occluding cap would put a second layer in front of the patch)
    keep_caps, off_ = [], 0
    for rep_ in cap_report:
        ntri = rep_.get("triangles", 0) if rep_.get("capped") else 0
        grp = caps[off_:off_ + ntri]
        off_ += ntri
        if not ntri:
            continue
        ok_cap = True
        for side in SIDES:
            eye_ = ctx[side]["eye"]
            cen_g = (((world["M"] @ np.vstack([P1_[grp].mean(1).T, np.ones(len(grp))]))[:3]).T - eye_.fr["center_s"]) @ eye_.fr["B_s"].T
            inside = ctx[side]["omega"][eye_.px(cen_g[:, :2])[1], eye_.px(cen_g[:, :2])[0]]
            if inside.any():
                dz_ = (cen_g[inside, 2] - TP.ref_z(ctx[side]["zm"], eye_, cen_g[inside, 0], cen_g[inside, 1])) * 1000.0
                if (dz_ > 0.4).any():
                    ok_cap = False
        rep_["cap_behind_repaired_surface"] = bool(ok_cap)
        if ok_cap:
            keep_caps.append(grp)
        else:
            rep_["capped"] = False
            rep_["reason"] = "cap would lie in front of the repaired surface (second layer over the patch): not applied"
    caps = np.vstack(keep_caps) if keep_caps else np.zeros((0, 3), np.int64)
    merged["cap_tris"] = caps
    created2_all, cinfo2 = TP.created_open_loops(P0_, F0_, P1_, np.vstack([F1_, caps])) if len(caps) else (created_all, cinfo)
    opening_loops, created2 = split_opening(created2_all)
    loops_report = dict(closure_rounds=closure_log, created_before_capping=len(created), created_edges=cinfo["created_edges"], cap_report=cap_report, cap_triangles=int(len(caps)),
                        created_after_capping=len(created2), opening_loops_per_eye={s_: len(opening_loops.get(s_, [])) for s_ in SIDES},
                        all_boundary_loops_before=len(TP.all_open_loops(P0_, F0_)),
                        all_boundary_loops_after=len(TP.all_open_loops(P1_, np.vstack([F1_, caps]))))
    # cap triangles are NEW triangles: they get their OWN vertices (identical positions, so the surface still closes by position) and one skin
    # UV of the nearest retained budget skin vertex (the budget bake is black on hidden layers; a cap must not inherit an unrelated UV island)
    if len(caps):
        from scipy.spatial import cKDTree as _KD
        keep_t = np.ones(len(world["tgt"]["indices"]), bool)
        keep_t[merged["removed"]] = False
        sv = np.unique(merged["budget_tris"])
        tree_ = _KD(merged["positions"][sv].astype(np.float64))
        nv0 = len(merged["positions"])
        new_pos, new_nrm, new_uv, new_tri = [], [], [], []
        for k_, tri_ in enumerate(caps):
            cen_ = merged["positions"][tri_].astype(np.float64).mean(0)
            _, cand_ = tree_.query(cen_, k=60)
            uvc = merged["uv_budget"][sv[cand_]].astype(np.float64)
            qb_ = merged["positions"][tri_].astype(np.float64)
            pts_c = np.einsum("sk,kj->sj", np.array(QT.APPEARANCE["bary"]), qb_)
            ps_c = (world["M"] @ np.vstack([pts_c.T, np.ones(len(pts_c))]))[:3].T
            t_c, b_c, _, _ = orig.closest(ps_c)
            want = E._bilinear(world["src_img"], np.einsum("mk,mkj->mj", b_c, world["src"]["uv"].astype(np.float64)[world["src"]["indices"][t_c]]))
            lab_c = QT.srgb_to_lab(E._bilinear(world["tgt_img"], uvc))
            lab_w = QT.srgb_to_lab(want)
            de_ = np.linalg.norm(lab_c[:, None, :] - lab_w[None, :, :], axis=2).max(1)       # worst of the four samples vs the colour the ORIGINAL has there
            pick = int(np.argmin(de_))
            for v_ in tri_:
                new_pos.append(merged["positions"][v_])
                new_nrm.append(merged["normals"][v_])
                new_uv.append(uvc[pick])
            new_tri.append([nv0 + 3 * k_, nv0 + 3 * k_ + 1, nv0 + 3 * k_ + 2])
        merged["positions"] = np.vstack([merged["positions"], np.array(new_pos, np.float32)])
        merged["normals"] = np.vstack([merged["normals"], np.array(new_nrm, np.float32)])
        merged["uv_budget"] = np.vstack([merged["uv_budget"], np.array(new_uv, np.float32)])
        merged["uv_patch"] = np.vstack([merged["uv_patch"], np.zeros((len(new_pos), 2), np.float32)])
        merged["cap_tris"] = np.array(new_tri, np.int64)
        merged["cap_vertex_start"] = nv0
    # ---- declared connectivity flips (frozen v6): connectivity only, validated flip by flip
    flip_decl = frozen.get("connectivity_flips")
    flip_info = None
    if flip_decl:
        keys = ("positions", "normals", "uv_budget", "uv_patch", "budget_tris", "cap_tris", "removed", "patch_owner", "patch_side")
        before = {k_: _arr_sha(merged[k_]) for k_ in keys if k_ in merged}
        before["patch_tris"] = _arr_sha(merged["patch_tris"])
        old_pt = np.array(merged["patch_tris"], np.int64)
        P_flip = merged["positions"].astype(np.float64)
        new_pt, flip_rep = RF.apply_flips(old_pt, flip_decl["flips"], P_flip, {}, min_angle_deg=float(flip_decl["min_angle_deg"]))
        for fr_ in flip_rep:
            ra_, rb_ = fr_["rows"]
            if merged["patch_owner"][ra_] != merged["patch_owner"][rb_]:
                raise TP.EyeTopologyRefused("connectivity flip %d joins triangles of different patches (%s / %s)" % (fr_["index"], merged["patch_owner"][ra_], merged["patch_owner"][rb_]))
        changed_rows = np.flatnonzero((old_pt != new_pt).any(1))
        merged["patch_tris"] = new_pt
        after = {k_: _arr_sha(merged[k_]) for k_ in keys if k_ in merged}
        after["patch_tris"] = _arr_sha(merged["patch_tris"])
        glb_offset = int(len(merged["budget_tris"]) + len(merged["cap_tris"]))
        surf = flip_surface_report(world, orig, P_flip, old_pt, new_pt, changed_rows)
        flip_info = dict(declared=int(len(flip_decl["flips"])), changed_patch_rows=[int(r) for r in changed_rows], glb_triangle_offset=glb_offset,
                         changed_glb_triangle_ids=[int(r) + glb_offset for r in changed_rows],
                         arrays_sha256_before=before, arrays_sha256_after=after,
                         arrays_unchanged=[k_ for k_ in before if k_ != "patch_tris" and before[k_] == after[k_]],
                         arrays_changed=[k_ for k_ in before if before[k_] != after[k_]], flips=flip_rep, neutral_surface=surf)
        if flip_info["arrays_changed"] != ["patch_tris"]:
            raise TP.EyeTopologyRefused("the connectivity flips changed arrays other than patch_tris: %s" % flip_info["arrays_changed"])
    # ---- write the repaired working mesh
    atlas = np.concatenate([TP.bake_patch_atlas_panel(ctx[s]["eye"], ctx[s]["patches"], ctx[s]["pvs"], orig, hb) for s in SIDES], axis=1)
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(atlas).save(buf, format="PNG")
    glb = out / "repaired-working-mesh.glb"
    glb_sha = TP.write_glb(glb, merged["positions"], merged["normals"], merged["uv_budget"], merged["uv_patch"], np.vstack([merged["budget_tris"], merged["cap_tris"]]),
                           merged["patch_tris"], T.TARGET, buf.getvalue(), "relay_eye_topology (DERIVED WORKING MESH, not a production candidate)")
    npz = out / "repaired-working-mesh.npz"
    allp = [(s, j, pa) for s in SIDES for j, pa in enumerate(patches[s])]
    np.savez_compressed(npz, positions=merged["positions"], normals=merged["normals"], uv_budget=merged["uv_budget"], uv_patch=merged["uv_patch"],
                        budget_tris=merged["budget_tris"], patch_tris=merged["patch_tris"], cap_tris=merged["cap_tris"], removed_budget_tris=merged["removed"],
                        patch_owner=merged["patch_owner"], n_prefix=np.array(merged["n_prefix"]),
                        **{f"{s}_{j}_patch_src_tri": pa["src_tri"] for s, j, pa in allp}, **{f"{s}_{j}_patch_bary": pa["bary"] for s, j, pa in allp},
                        **{f"{s}_{j}_ring_budget_vertices": pa["ring_v"] for s, j, pa in allp})
    npz_sha = sha_file(npz)
    w2 = DW.repaired_world(world, merged)
    appearance, appearance_problems = appearance_report(world, merged, shell_rep, shell_family, atlas, orig, ctx)
    t0 = world["tgt"]
    stitch_ring = {}
    for s, j, pa in allp:
        off = merged["patch_offset"]["%s:%d" % (s, j)]
        n = pa["n_ring"]
        stitch_ring["%s:%d" % (s, j)] = (merged["positions"][off:off + n], t0["positions"].astype(np.float32)[pa["ring_v"]])
    report = dict(schema=TP.SCHEMA, created_utc=stamp, tool="tools/relay_eye_topology.py", predeclared_rules=TP.RULES,
                  frozen_parameters=dict(path=_repo_path(FROZEN_), sha256=frozen_sha, version=frozen["version"], status_rule=frozen["observability"]["exit_code_rule"]),
                  open_interior_loops=loops_report,
                  predeclared_bounds=dict(patch=QT.PATCH, ellipse=QT.ELLIPSE, arch=QT.ARCH, correspondence=QT.TOLERANCES_CORRESPONDENCE,
                                          facial_window_mm=QT.FACIAL_WINDOW_MM, horn_offset_mm=QT.HORN_OFFSET_MM),
                  note="DERIVED WORKING MESH - not a production candidate; the budget model and its texture bytes are untouched",
                  inputs=dict(source=str(T.SOURCE), source_sha256=T.SOURCE_SHA, target=str(T.TARGET), target_sha256=T.TARGET_SHA,
                              parameters_sha256=world["params_sha256"], registration_sha256=world["registration_sha256"],
                              target_to_source_scale=world["scale"],
                              modules_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in (
                                  "factory/dcc/relay_eye_topology.py", "factory/dcc/relay_eye_topology_dest.py", "factory/qa/eye_topology.py",
                                  "tools/relay_eye_topology.py", "factory/dcc/relay_eye_semantics.py", "factory/qa/eye_semantics.py", "factory/dcc/relay_eye_shell.py")}),
                  repaired_mesh=dict(glb=str(glb), glb_sha256=glb_sha, npz=str(npz), npz_sha256=npz_sha, vertices=int(len(merged["positions"])),
                                     vertices_prefix_budget=int(merged["n_prefix"]), vertices_added=int(len(merged["positions"]) - merged["n_prefix"]),
                                     budget_triangles_original=int(len(t0["indices"])), budget_triangles_retained=int(len(merged["budget_tris"])),
                                     budget_triangles_removed=int(len(merged["removed"])), patch_triangles=int(len(merged["patch_tris"])), cap_triangles=int(len(merged["cap_tris"])),
                                     materials=["budget (texture bytes untouched)", "eye patch atlas (original facial-layer chart, left|right)"]),
                  eyes={})
    overlay = dict(schema=S.OVERLAY_SCHEMA, destination=dict(path=_repo_path(glb), sha256=glb_sha), eyes={}, source_eyes={})
    ok_all = True
    for side in SIDES:
        c = ctx[side]
        r, eye, zm, R = c["r"], c["eye"], c["zm"], c["R"]
        opening = c["opening"]
        op_poly = opening["polygon_xy"]
        tol_m = TP.RULES["opening_on_loop_tol_mm"] / 1000.0            # a sample / triangle ON the loop
        tol_in = TP.RULES["opening_on_boundary_tol_mm"] / 1000.0      # the unchanged correspondence residual tolerance: "the same place"
        eye2 = DW.dest_eye(eye, w2)
        cls_a = TP.classify(eye2, orig, zm)
        sum_b, sum_a = TP.summarise(c["cls_b"]), TP.summarise(cls_a)
        full, fac = DW.dest_charts(eye2, zm)
        r2 = DW.remap_semantics(r, w2, eye.fr, fac, full)
        ctx[side]["r2c"] = r2
        # mean surface normal of the repaired destination inside the aperture (PROVISIONAL pivot constraint)
        cen2 = eye2.L[eye2.F].mean(1)
        i2, j2 = eye.px(cen2[:, :2])
        off2 = (cen2[:, 2] - TP.ref_z(zm, eye, cen2[:, 0], cen2[:, 1])) * 1000.0
        inap = r["sem_gen"]["aperture_poly"][j2, i2] & (off2 > -TP.RULES["facial_window_mm"][1]) & (off2 < TP.RULES["facial_window_mm"][1])
        Pd, Fd = w2["tgt"]["positions"].astype(float), w2["tgt"]["indices"]
        nn_ = np.cross(Pd[Fd[inap, 1]] - Pd[Fd[inap, 0]], Pd[Fd[inap, 2]] - Pd[Fd[inap, 0]]).sum(0)
        ctx[side]["ap_normal"] = nn_ / max(np.linalg.norm(nn_), 1e-30)
        problems = []
        # -- defects and shell identity
        problems += QT.check_no_defects(sum_a)
        removed_layers = c["cls_b"]["layer"][np.isin(c["cls_b"]["tri"], np.flatnonzero(R))]
        in_removed = np.isin(c["cls_b"]["tri"], np.flatnonzero(R))
        problems += QT.check_shell_untouched(c["cls_b"]["layer"][in_removed])
        removed_ids = np.flatnonzero(R)
        cen_rm = eye.L[eye.F[removed_ids]].mean(1)[:, :2]
        in_op_rm = TP.point_in_polygon(cen_rm, op_poly) | (TP._dist_to_ring(cen_rm, op_poly) <= tol_m)
        lay_rm, off_rm = SH.centroid_layer(eye, zm, removed_ids)
        lay_rm = np.where(lay_rm == "behind", np.where(off_rm < TP.RULES["facial_window_mm"][0], "behind", "in_front_of_skin"), lay_rm)
        removed_report = dict(
            total=int(len(removed_ids)),
            by_layer={k_: dict(inside_opening=int(((lay_rm == k_) & in_op_rm).sum()), outside_opening=int(((lay_rm == k_) & ~in_op_rm).sum())) for k_ in sorted(set(lay_rm.tolist()))},
            hidden_or_unclassified_outside_opening=int((np.isin(lay_rm, ("behind", "other_shell")) & ~in_op_rm).sum()),
            outside_detail=[dict(triangle=int(removed_ids[k_]), layer=str(lay_rm[k_]), centroid_mm=[round(float(v_) * 1000, 2) for v_ in eye.L[eye.F[removed_ids[k_]]].mean(0)],
                                 distance_to_opening_mm=round(float(TP._dist_to_ring(cen_rm[k_:k_ + 1], op_poly)[0] * 1000), 2),
                                 vertex_offsets_mm=[round(float(v_), 2) for v_ in (eye.L[eye.F[removed_ids[k_]], 2] - TP.ref_z(zm, eye, eye.L[eye.F[removed_ids[k_]], 0], eye.L[eye.F[removed_ids[k_]], 1])) * 1000])
                            for k_ in np.flatnonzero(np.isin(lay_rm, ("behind", "other_shell")) & ~in_op_rm)],
            triangle_ids=[int(x) for x in removed_ids])
        if removed_report["hidden_or_unclassified_outside_opening"]:
            problems.append("guardrail (c): %d removed non-facial (pit-wall / hidden) triangles lie OUTSIDE the declared opening" % removed_report["hidden_or_unclassified_outside_opening"])
        # -- stitching, patch quality, footprint, provenance (every patch of this eye)
        if side == SIDES[0]:
            problems += QT.check_stitch(t0["positions"].astype(np.float32), t0["normals"].astype(np.float32), t0["uv"].astype(np.float32),
                                        t0["indices"].astype(np.int64), merged, stitch_ring)
        ap = np.zeros((eye.n, eye.n), bool)
        edges, n_tris, n_verts, n_ring_tot, src_all, bary_all, dist_all = [], 0, 0, 0, [], [], []
        ext_d = []
        long_edges = []
        for j, (pa, patch, pv) in enumerate(zip(c["pas"], c["patches"], c["pvs"])):
            off = merged["patch_offset"]["%s:%d" % (side, j)]
            loc_tris = merged["patch_tris"][merged["patch_owner"] == "%s:%d" % (side, j)] - off
            problems += QT.check_ring_edges(loc_tris, pa["n_ring"])
            problems += QT.check_patch_manifold(loc_tris, pa["n_ring"], len(pa["pos"]), n_hole=patch["n_hole"])
            ap |= S.raster_polygon(patch["ring_xy"], eye.half, eye.res, eye.n)
            Pp = (eye.M @ np.vstack([pa["pos"].astype(float).T, np.ones(len(pa["pos"]))]))[:3].T
            cen_p = ((Pp - eye.fr["center_s"]) @ eye.fr["B_s"].T)[loc_tris].mean(1)
            ext_d.append(orig.distance_mm(TP.tri_samples(Pp, loc_tris, np.arange(len(loc_tris))).reshape(-1, 3)))
            ii, jj = eye.px(cen_p[:, :2])
            fine_t = zm["fine"][jj, ii]
            for k in range(3):
                e_len = np.linalg.norm(Pp[loc_tris[fine_t, k]] - Pp[loc_tris[fine_t, (k + 1) % 3]], axis=1) * 1000.0
                edges.append(e_len)
                a_v, b_v = loc_tris[fine_t, k], loc_tris[fine_t, (k + 1) % 3]
                ring_e = (a_v < pa["n_ring"]) & (b_v < pa["n_ring"]) & ((np.abs(a_v - b_v) == 1) | (np.abs(a_v - b_v) == pa["n_ring"] - 1))
                for ii_e in np.flatnonzero(e_len > 1.5):
                    long_edges.append(dict(patch=j, length_mm=round(float(e_len[ii_e]), 2), is_ring_edge=bool(ring_e[ii_e]),
                                           centroid_local_mm=[round(float(x) * 1000, 1) for x in cen_p[fine_t][ii_e]]))
            n_tris += len(loc_tris)
            n_verts += len(pa["pos"])
            n_ring_tot += pa["n_ring"]
            src_all.append(pa["src_tri"])
            bary_all.append(pa["bary"])
            sp = world["src"]
            recon = np.einsum("mk,mkj->mj", pv["bary"][pa["n_ring"]:], sp["positions"].astype(float)[sp["indices"][pv["src_tri"][pa["n_ring"]:]]])
            dist_all.append(np.linalg.norm(recon - pv["pos_src"][pa["n_ring"]:], axis=1) * 1000.0)
        front = TP.front_facial_raster(eye, zm, c["cls_b"], exclude=c["log"].get("_unrepairable_tris", []))
        opening = c["opening"]
        op_poly = opening["polygon_xy"]
        opening_raster = S.raster_polygon(op_poly, eye.half, eye.res, eye.n)
        problems += QT.check_footprint_covers(zm["zone"] & front & ~opening_raster, ap)      # the declared opening is not part of the patch footprint
        ext_all = np.concatenate(ext_d)
        problems += QT.check_exterior_on_source(ext_all, TP.RULES["face_tol_mm"])
        p_, m_res = QT.check_patch_resolution(np.concatenate(edges), n_tris)
        problems += p_
        problems += QT.check_provenance(np.concatenate(src_all), np.vstack(bary_all), np.concatenate(dist_all))
        # -- correspondence: SAME tolerances as 73122918, every sample of every class / curve / control point
        keys = ("residual_mm", "normal_cos", "normal_cos_face", "layer_gap_mm")
        # ACCOUNTING (v2): every requested sample must have destination FACIAL surface.  A sample without one is a HARD FAILURE and stays in
        # the denominator; it is reported as `missing`, never excluded.
        sc_ = world["scale"]

        def missing_mask_raw(local):
            loc = np.asarray(local, float)
            ci_, cj_ = E.local_to_px(loc[:, 0] / sc_, loc[:, 1] / sc_, fac["half"], fac["res"])
            ii_ = np.round(ci_).astype(int)
            jj_ = np.round(cj_).astype(int)
            miss = np.ones(len(loc), bool)
            for dj_ in (-1, 0, 1):
                for di_ in (-1, 0, 1):
                    f_ = fac["fid"][np.clip(jj_ + dj_, 0, fac["n"] - 1), np.clip(ii_ + di_, 0, fac["n"] - 1)]
                    miss &= f_ < 0
            return miss
        INTERIOR = QT.OPENING_INTERIOR_CLASSES
        facet_lim = QB.THRESHOLDS["normal_cos_face_min"]
        waived_facets = []

        def facet_waive(local, cos_face, group):
            on_ = on_boundary(local)
            cf_, wv_ = QT.waive_facet_on_loop(cos_face, on_, facet_lim)
            for i_ in np.flatnonzero(wv_):
                waived_facets.append(dict(group=group, vertex=int(i_), facet_degrees=round(float(np.degrees(np.arccos(np.clip(np.asarray(cos_face)[i_], -1, 1)))), 1),
                                          distance_to_loop_mm=round(float(TP._dist_to_ring(np.asarray(local, float)[i_:i_ + 1, :2], op_poly)[0] * 1000), 4)))
            return cf_

        def raw_missing(local):
            return missing_mask_raw(local)

        def on_boundary(local):
            return TP._dist_to_ring(np.asarray(local, float)[:, :2], op_poly) <= tol_m

        def missing_mask(local):
            """No destination facial surface AND not on the opening boundary loop (a sample ON the loop has the loop as destination)."""
            return missing_mask_raw(local) & ~on_boundary(local)
        groups, requested, missing_n, failed_n = {}, {}, {}, {}
        for k, items in r2["mapped"].items():
            if k in INTERIOR:
                continue
            loc = np.vstack([i["local"] for i in items])
            mm_ = missing_mask(loc)
            cf_ = facet_waive(loc, np.concatenate([np.asarray(i["bud"]["normal_cos_face"]) for i in items]), "polygon_" + k)
            groups["polygon_" + k] = {kk: (cf_ if kk == "normal_cos_face" else np.concatenate([np.asarray(i["bud"][kk]) for i in items]))[~mm_] for kk in keys}
            requested[k] = int(len(loc))
            missing_n[k] = int(mm_.sum())
        for k, it in r2["curves_mapped"].items():
            mm_ = missing_mask(it["local"])
            cf_ = facet_waive(it["local"], it["bud"]["normal_cos_face"], "curve_" + k)
            groups["curve_" + k] = {kk: (cf_ if kk == "normal_cos_face" else np.asarray(it["bud"][kk]))[~mm_] for kk in keys}
            requested[k] = int(len(mm_))
            missing_n[k] = int(mm_.sum())
        for k, it in r2["controls_mapped"].items():
            mm_ = missing_mask(it["local"])
            cf_ = facet_waive(it["local"], it["bud"]["normal_cos_face"], "controls_" + k)
            groups["controls_" + k] = {kk: (cf_ if kk == "normal_cos_face" else np.asarray(it["bud"][kk]))[~mm_] for kk in keys}
            requested[k if k.startswith("controls") else "controls_" + k] = int(len(mm_))
            missing_n["controls_" + k] = int(mm_.sum())
        no_surface = {("polygon_" + k if k in r2["mapped"] else ("curve_" + k if k in r2["curves_mapped"] else k)): v for k, v in missing_n.items()}
        p_c, per_group = QT.check_correspondence_groups(groups)
        flagged_detail = []
        nb_budget = len(merged["budget_tris"])
        for k_, items in list(r2["mapped"].items()) + [("curve_" + k2, [v2]) for k2, v2 in r2["curves_mapped"].items()] + [("controls_" + k2, [v2]) for k2, v2 in r2["controls_mapped"].items()]:
            if k_ in INTERIOR:
                continue
            base = 0
            for it_ in items:
                cr_ = it_["bud"]
                n_ = len(cr_["residual_mm"])
                on_it = on_boundary(it_["local"])
                bad_ = np.flatnonzero((cr_["residual_mm"] > 1.0) | (cr_["normal_cos"] < QB.THRESHOLDS["normal_cos_min"]) | ((cr_["normal_cos_face"] < facet_lim) & ~on_it) | (cr_["layer_gap_mm"] > 0.4))
                for b_ in bad_:
                    ft = int(cr_["front_tri"][b_])
                    flagged_detail.append(dict(group=k_, vertex=int(base + b_), residual_mm=round(float(cr_["residual_mm"][b_]), 3), layer_gap_mm=round(float(cr_["layer_gap_mm"][b_]), 3),
                                               mapped_triangle=int(cr_["tri"][b_]), mapped_is_patch=bool(cr_["tri"][b_] >= nb_budget),
                                               front_triangle=ft, front_is_patch=bool(ft >= nb_budget) if ft >= 0 else None,
                                               other_shell_in_front_mm=round(float(cr_["other_shell_in_front_mm"][b_]), 3)))
                base += n_
        for k_, n_ in no_surface.items():
            if k_ in per_group:
                per_group[k_]["samples_without_destination_surface"] = n_
        problems += p_c
        # accounting table: requested / evaluated / missing / failed per class (denominator = requested)
        req_t = {}
        mis_t = {}
        fail_t = {}
        for k_, n_ in requested.items():
            key_ = ("polygon_" + k_) if ("polygon_" + k_) in per_group else (("curve_" + k_) if ("curve_" + k_) in per_group else k_)
            req_t[k_] = n_
            mis_t[k_] = missing_n.get(k_, missing_n.get("controls_" + k_, 0))
            fail_t[k_] = per_group.get(key_, {}).get("flagged", 0)
        acct_table, acct_problems = QT.account_samples(req_t, mis_t, fail_t)
        # opening-interior samples (sclera / iris / pupil): destination = the declared OPENING; REQUESTED and EVALUATED by containment
        op_req, op_in, op_cov, op_detail = {}, {}, {}, {}
        for k in INTERIOR:
            loc_i = np.vstack([i["local"] for i in r2["mapped"][k]])[:, :2]
            inside_i = TP.point_in_polygon(loc_i, op_poly)
            dist_i = TP._dist_to_ring(loc_i, op_poly)
            contained = inside_i | (dist_i <= tol_in)
            strictly = inside_i & (dist_i > tol_in)
            op_req[k] = int(len(loc_i))
            op_in[k] = int(contained.sum())
            op_cov[k] = int((strictly & ~raw_missing(loc_i)).sum())
            op_detail[k] = dict(inside_strictly=int(strictly.sum()), on_boundary_within_tolerance=int((dist_i <= tol_in).sum()),
                                outside_beyond_tolerance=int((~contained).sum()),
                                max_distance_outside_polygon_mm=float(dist_i[~inside_i].max() * 1000) if (~inside_i).any() else 0.0)
        open_table, open_problems = QT.account_opening_interior(op_req, op_in, op_cov)
        for k in INTERIOR:
            open_table[k].update(op_detail[k])
        # evidence for every missing sample and for the original's own facial-layer discontinuities
        missing_detail = []
        for k_, items in r2["mapped"].items():
            if k_ in INTERIOR:
                continue
            loc_all = np.vstack([i["local"] for i in items])
            mm_all = missing_mask(loc_all)
            for vi_ in np.flatnonzero(mm_all):
                missing_detail.append(dict(group=k_, vertex=int(vi_), local_mm=[round(float(x) * 1000, 2) for x in loc_all[vi_]],
                                           in_budget_skin_gap=bool(zm["zone"][eye.px(loc_all[vi_:vi_ + 1])[1][0], eye.px(loc_all[vi_:vi_ + 1])[0][0]]),
                                           under_other_shell_footprint=bool(zm["horn"][eye.px(loc_all[vi_:vi_ + 1])[1][0], eye.px(loc_all[vi_:vi_ + 1])[0][0]])))
        zf = zm["fchart"]["z"].astype(float)
        vf = zm["fchart"]["valid"]
        step_x = np.abs(np.diff(zf, axis=1)) * 1000.0
        okx = vf[:, 1:] & vf[:, :-1] & zm["zone"][:, 1:]
        step_y = np.abs(np.diff(zf, axis=0)) * 1000.0
        oky = vf[1:, :] & vf[:-1, :] & zm["zone"][1:, :]
        steps = np.concatenate([step_x[okx], step_y[oky]])
        disc = dict(pixel_steps_over_1mm=int((steps > 1.0).sum()), max_pixel_step_mm=float(steps.max()) if len(steps) else 0.0, pixel_mm=eye.res * 1000.0,
                    note="steps in the ORIGINAL's own front-most facial layer inside the zone: a step of >1 mm between 0.1 mm neighbours is a hole / rim in the original skin, which no single-layer surface can follow within 1 mm")
        problems += [p for p in acct_problems if p.startswith("accounting") and "NO destination" in p]
        problems += open_problems
        # the same flagged-vertex count on the ORIGINAL budget (73122918 reproduction)
        a = r["a"]
        g, v = r["sem_gen"]["masks"], r["sem_ver"]["masks"]
        apex = (a["gen"]["apex_low"], a["gen"]["apex_high"])
        ch = a["chart"]
        lid_px = np.nonzero(g["upper_lid"])
        lid_xy = np.stack([-eye.half + (lid_px[1] + 0.5) * eye.res, -eye.half + (lid_px[0] + 0.5) * eye.res], 1)
        lid_in = int(TP.point_in_polygon(lid_xy, op_poly).sum())
        lid_nosurf = int(raw_missing(lid_xy).sum())
        problems += QT.check_eyeliner_preserved(lid_in, int(len(lid_xy)), lid_nosurf)
        eyeliner_report = dict(lid_texels=int(len(lid_xy)), inside_opening=lid_in, without_destination_facial_surface=lid_nosurf)
        # -- semantics (same gates as 73122918 except pupil: no IoU, no allowance)
        pa_, m_agree = QS.check_class_agreement(g, v, ch["res"])
        problems += pa_
        ps_, m_sep = QT.check_separation(g, v, ch["res"])
        problems += ps_
        pl_, m_lid = QS.check_lid_completeness(g["upper_lid"], v["upper_lid"], (apex[0][0], apex[1][0]), ch["res"], ch["half"])
        problems += pl_
        cur = r["curves"]
        vq = dict(lid=v["upper_lid"], sclera=v["sclera"], iris=v["iris"], pupil=v["pupil"])
        ctl_m = {}
        for kind in ("upper", "lower"):
            pc_, ctl_m[kind] = QS.check_control_points(r["controls"][kind], cur[kind], vq, kind, ch["half"], ch["res"], [apex[0], apex[1]])
            problems += pc_
        info_all = cur["arch"]["info"]
        problems += QT.check_arch_declared(info_all, frozen["arch"]["min_bridge_width_mm"])
        bridged_info = [i for i in info_all if i["mode"] == "C2-quintic"]          # DECLARED rule: only bridged spans are arches
        pa2, m_arch = QS.check_arch(cur["bridged_spans_x"], cur["upper"], vq, bridged_info, ch["half"], ch["res"])
        problems += pa2
        # -- hidden arch margins (new, per sample)
        rows = DW.arch_margins(cur, v, ch)
        pm_, m_margin = QT.check_arch_margins(rows)
        problems += pm_
        # -- iris / pupil physical rule
        res_mm_ = ch["res"] * 1000.0
        apmask = c["r"]["sem_gen"]["aperture_poly"]
        centres = {}
        for part_, a_m, b_m in (("iris", "iris", "sclera"), ("pupil", "pupil", "iris")):
            gp = DW._boundary_between(g[a_m], g[b_m], g["upper_lid"] | (g["pupil"] if part_ == "iris" else np.zeros_like(g["pupil"])), res_mm_, 1.0)
            vp = DW._boundary_between(v[a_m], v[b_m], v["upper_lid"] | (v["pupil"] if part_ == "iris" else np.zeros_like(v["pupil"])), res_mm_, 1.0)
            dg = RO.diagnostics(gp, ch, apmask, res_mm_, obs, 1)
            dv = RO.diagnostics(vp, ch, apmask, res_mm_, obs, 2)
            centres[part_] = QO.judge_centre(dg, dv, RO.direct_centre(gp, ch), obs, part_)
        problems += QO.check_centres_required(centres)
        n_loops_eye = 0
        for lp_ in created2:
            cl_ = P1_[lp_].mean(0)
            loc_ = (((world["M"] @ np.append(cl_, 1.0))[:3]) - eye.fr["center_s"]) @ eye.fr["B_s"].T
            if omega_by_side[side][eye.px(loc_[None, :2])[1][0], eye.px(loc_[None, :2])[0][0]]:
                n_loops_eye += 1
        problems += QT.check_open_loops(n_loops_eye, 0)
        lp_list = opening_loops.get(side, [])
        loop_xy = None
        if len(lp_list) == 1:
            lpv = np.asarray(lp_list[0])
            Pl_ = (eye.M @ np.vstack([P1_[lpv].T, np.ones(len(lpv))]))[:3].T
            loop_xy = ((Pl_ - eye.fr["center_s"]) @ eye.fr["B_s"].T)[:, :2]
        p_open, m_open = QT.check_opening_loop(op_poly, loop_xy) if loop_xy is not None else (["opening: no single boundary loop matches the declared opening"], {})
        problems += p_open
        problems += QT.check_one_opening_loop_per_eye(len(lp_list), n_loops_eye)
        if flip_info is not None and len(lp_list) == 1:
            mo_rows = [int(r_) for r_ in RF.margin_only(merged["patch_tris"], set(int(v_) for v_ in lp_list[0])) if merged["patch_side"][r_] == side]
            flip_info.setdefault("margin_only_rows_after", {})[side] = mo_rows
            if mo_rows:
                problems.append("connectivity: %d patch triangles still have all three vertices on the opening loop (rows %s): they collapse onto the closed seam" % (len(mo_rows), mo_rows))
        # lid band evidence: the aperture boundary follows the lower edge of the lid band (outside bridged spans)
        from scipy import ndimage as _nd2
        lidm = g["upper_lid"]
        edge_d = _nd2.distance_transform_edt(~(lidm & ~_nd2.binary_erosion(lidm))) * ch["res"] * 1000.0
        up_ = cur["upper"]
        ii_a, jj_a = eye.px(up_)
        keep_a = ~cur["bridged_idx"]
        d_ap = edge_d[jj_a, ii_a][keep_a]
        lid_follow = dict(samples=int(keep_a.sum()), median_mm=float(np.median(d_ap)), p95_mm=float(np.percentile(d_ap, 95)), max_mm=float(d_ap.max()))
        if lid_follow["p95_mm"] > frozen["lid_band_evidence"]["aperture_to_lid_lower_edge_p95_mm"]:
            problems.append("lid band: aperture boundary p95 %.2f mm from the lid band's lower edge (> %.1f)" % (lid_follow["p95_mm"], frozen["lid_band_evidence"]["aperture_to_lid_lower_edge_p95_mm"]))
        # -- Blink contract on the REPAIRED topology
        # the Blink contract is evaluated with a ONE-texel noise floor (any lid texel in a triangle must be handled), stricter than
        # the 3-texel floor of 73122918, so that 99.99 % lid transfer is real and not hidden in sliver triangles
        _old_floor = QS.THRESHOLDS["noise_texels"]
        QS.THRESHOLDS["noise_texels"] = 1
        # a lid texel in a chart pixel with no destination triangle but ADJACENT (one texel) to destination surface is ON the opening loop
        # (the mapped lid polygon and the opening polygon are rasterised at the same texel size): it takes the adjacent triangle.  Deeper
        # holes keep fid -1 and so stay "on the stationary face" (the band cut into is still caught).
        bc_ = r2["a"]["budget_chart"]
        fid_ = bc_["fid"].copy()
        from scipy import ndimage as _ndi_b
        hole_px = fid_ < 0
        _, (ri_, ci_) = _ndi_b.distance_transform_edt(hole_px, return_indices=True)
        d1_ = _ndi_b.distance_transform_edt(hole_px) <= TP.RULES["blink_opening_band_texels"] + 1e-9
        fid_dil = np.where(hole_px & d1_, fid_[ri_, ci_], fid_)
        n_on_loop_px = int((hole_px & d1_ & (fid_dil >= 0)).sum())
        bc2_ = dict(bc_, fid=fid_dil, valid=fid_dil >= 0)
        a2_ = dict(r2["a"], budget_chart=bc2_)
        r2_blink = dict(r2, a=a2_)
        try:
            blink = S.blink_analysis(r2_blink, w2)
        finally:
            QS.THRESHOLDS["noise_texels"] = _old_floor
        problems += blink["planned"]["problems"]
        m_pl = blink["planned"]["metrics"]
        # layer maps
        patch_global = np.flatnonzero(merged["patch_side"] == side) + len(merged["budget_tris"])
        imgs = appearance_images(eye, world, merged, atlas, out, side, op_poly) + [
                layer_map(eye, c["cls_b"], R, side, out, "before"),
                layer_map(eye2, cls_a, np.zeros(len(eye2.F), bool), side, out, "after", patch_side=np.flatnonzero(np.isin(np.arange(len(eye2.F)), patch_global)))]
        ok = not problems
        ok_all &= ok
        plan_bl = dict(problems=blink["planned"]["problems"], metrics=dict(blink["planned"]["metrics"], partial_triangles_detail=blink["planned"]["metrics"]["partial_triangles"]))
        plan_bl["metrics"].pop("partial_triangles")
        naive_bl = dict(problems=blink["naive"]["problems"], metrics=dict(blink["naive"]["metrics"]))
        naive_bl["metrics"].pop("partial_triangles")
        overlay["eyes"][side] = overlay_block(r2, "eyes")
        overlay["source_eyes"][side] = overlay_block(r2, "source_eyes")
        # horn shell proof: the right-eyebrow '27 mm' layer = other-shell triangles that agree with the original
        shell_proof = dict(other_shell_triangles_in_neighbourhood=int((c["cls_b"]["layer"] == "other_shell").sum()),
                           other_shell_max_dist_to_original_mm=float(c["cls_b"]["dist_mm"][c["cls_b"]["layer"] == "other_shell"].max()) if (c["cls_b"]["layer"] == "other_shell").any() else None,
                           other_shell_offset_mm_range=[float(c["cls_b"]["offset_mm"][c["cls_b"]["layer"] == "other_shell"].min()), float(c["cls_b"]["offset_mm"][c["cls_b"]["layer"] == "other_shell"].max())]
                           if (c["cls_b"]["layer"] == "other_shell").any() else None)
        flagged_other = {k: int((np.asarray([i["bud"]["other_shell_in_front_mm"] for i in v_]).__len__() if False else 0)) for k, v_ in r2["mapped"].items()}
        other_front = {k: float(max([float(np.max(i["bud"]["other_shell_in_front_mm"])) for i in v_] + [0.0])) for k, v_ in r2["mapped"].items()}
        report["eyes"][side] = dict(
            status="PASS" if ok else "FAIL", problems=problems,
            defects=dict(before=sum_b, after=sum_a,
                         explanation=dict(
                             defective_layer="the 'eye patch' of the budget: a crumpled sub-structure of small triangles (<=10 mm2) with alternating normals "
                                             "(inverted + stacked), 2-6 mm behind the surrounding skin; the 2.1-2.3 mm 'layer in front' of the right outer upper lid "
                                             "is the intact skin sheet lying over that pit",
                             shell_proof=shell_proof, other_shell_in_front_of_flagged_samples_mm=other_front)),
            region=dict(log={k_: v_ for k_, v_ in c["log"].items() if not k_.startswith("_")}, triangles_removed=int(R.sum()), ring_vertices=int(n_ring_tot), hidden_open_boundary_loops=c["log"].get("hidden_open_boundary_loops")),
            patch=dict(patches=len(c["pas"]), triangles=int(n_tris), vertices=int(n_verts), ring=int(n_ring_tot), interior=int(n_verts - n_ring_tot),
                       resolution=dict(m_res, long_fine_edges=long_edges[:40], long_fine_edge_count=len(long_edges), distance_refinement=[p_.get('distance_refinement') for p_ in c['patches']], edge_cap_refinement=[p_.get('edge_cap_refinement') for p_ in c['patches']], snapped_vertices=[p_.get('snapped_vertices') for p_ in c['patches']]), provenance="every vertex: original triangle + barycentric (see npz)"),
            correspondence=dict(tolerances=QT.TOLERANCES_CORRESPONDENCE, groups=per_group, flagged_detail=flagged_detail, accounting=acct_table,
                                flagged_total=int(sum(x["flagged"] for x in per_group.values())),
                                vertices_total=int(sum(x["vertices"] for x in per_group.values()))),
            lid_band_evidence=dict(aperture_vs_lid_lower_edge=lid_follow, lid_completeness=m_lid, wings="lid polygon in overlay includes both canthus wings; see lid_completeness low_x_wing / high_x_wing"),
            semantics=dict(agreement=m_agree, separation=m_sep, lid_completeness=m_lid, control_points=ctl_m, arch=m_arch),
            eye_centres=dict(iris=centres["iris"], pupil=centres["pupil"],
                             rule="UNMEASURED / REFUSED centres carry NO number, block eyeball-pivot authoring (not mapping) and do not fail the run"),
            correspondence_accounting=acct_table, missing_samples=missing_detail, original_facial_layer_discontinuities=disc,
            hidden_arch=dict(summary=m_margin, per_sample=rows),
            blink_contract=dict(planned_with_splits=plan_bl, naive_majority_plan=naive_bl, opening_loop_pixels_assigned_to_adjacent_triangle=n_on_loop_px,
                                split_plan=[int(t) for t in blink["plan_split"]], upper_lid_triangles=len(blink["plan_assign"])),
            cut_path=dict(upper_lid_polygons_destination=[_r(i["bud"]["pos"]) for i in r2["mapped"]["upper_lid"]], authoritative=ok,
                          note="authoritative only because the correspondence of every sample passes at the unchanged tolerances" if ok else "NOT authoritative: a gate failed"),
            views=view_directions(eye.fr), wireframe=dict(patch_triangle_index_range=[int(len(merged["budget_tris"]) + np.flatnonzero(merged["patch_side"] == side).min()),
                                                                                   int(len(merged["budget_tris"]) + np.flatnonzero(merged["patch_side"] == side).max())],
                                                          patch_primitive=1),
            images=imgs)
        j_open = next(j_ for j_, pt_ in enumerate(c["patches"]) if pt_["n_hole"])
        pv_open = c["pvs"][j_open]
        pt_open = c["patches"][j_open]
        n_r_, n_h_ = pt_open["n_ring"], pt_open["n_hole"]
        off_open = merged["patch_offset"]["%s:%d" % (side, j_open)]
        poly_mm = [[round(float(x) * 1000, 4), round(float(y) * 1000, 4)] for x, y in op_poly]
        opening_file = out / ("opening-%s.json" % side)
        opening_file.write_text(json.dumps(dict(
            schema="af-relay-eye-opening/1", side=side, rule=opening["rule"], offset_mm=TP.RULES["opening_offset_mm"], source_sha256=T.SOURCE_SHA, target_sha256=T.TARGET_SHA,
            frame="eye-local SOURCE frame, metres x1000 (mm); x along the eye axis, y up, z forward", vertices=len(op_poly),
            polygon_mm=poly_mm, curve_provenance=[list(x) for x in opening["provenance"]],
            mesh_vertex_indices=[int(off_open + n_r_ + k) for k in range(n_h_)],
            original_triangle=[int(x) for x in pv_open["src_tri"][n_r_:n_r_ + n_h_]],
            barycentric=[[round(float(v), 9) for v in b_] for b_ in pv_open["bary"][n_r_:n_r_ + n_h_]],
            distance_to_original_mm=[round(float(x), 6) for x in orig.distance_mm(pv_open["pos_src"][n_r_:n_r_ + n_h_])]), default=_jd), "utf-8")
        (out / ("removed-triangles-%s.json" % side)).write_text(json.dumps(removed_report, default=_jd), "utf-8")
        report["eyes"][side].update(
            opening=dict(vertices=int(opening["vertices"]), perimeter_mm=float(opening["perimeter_mm"]), area_mm2=float(opening["area_mm2"]), offset_mm=TP.RULES["opening_offset_mm"],
                         derivation_rule=opening["rule"], canthus_intersections=opening["canthus_intersections"], dropped_tail_vertices=opening["dropped_tail_vertices"],
                         boundary_loops_in_mesh=int(len(lp_list)), mesh_check=m_open, polyline_file=opening_file.name,
                         on_boundary_tolerance_mm=TP.RULES["opening_on_boundary_tol_mm"], on_loop_tolerance_mm=TP.RULES["opening_on_loop_tol_mm"],
                         facet_normal_waived_on_loop=waived_facets),
            opening_interior_accounting=open_table, eyeliner_band=eyeliner_report,
            removed_triangles=dict({k_: v_ for k_, v_ in removed_report.items() if k_ != "triangle_ids"}, file="removed-triangles-%s.json" % side,
                                   budget_triangles_before=int(len(world0["tgt"]["indices"])), budget_triangles_after_refinement=int(len(world["tgt"]["indices"])),
                                   retained_budget_triangles=int(len(merged["budget_tris"])), patch_triangles=int(n_tris)),
            exterior_on_source=dict(samples=int(len(ext_all)), max_distance_mm=float(ext_all.max()), p99_distance_mm=float(np.percentile(ext_all, 99)), tolerance_mm=TP.RULES["face_tol_mm"]))
        # reuse the semantics pictures (original-texture class masks + lid transfer coverage on the destination)
        blink_for_img = blink
        try:
            files = TS.images(world, r2, blink_for_img, out, side)
            report["eyes"][side]["images"] += files
        except Exception as exc:                       # pictures never decide a gate
            report["eyes"][side]["images_error"] = str(exc)
    # ---- ruling 2: horn-shell / inner-layer touch report, unchanged-outside proof, visual check
    eyes0 = eyes_fn(world0)
    shell_rep["_family"] = shell_family
    shell_final = shell_final_proof(world0, world, merged, shell_rep, ctx, eyes0)
    eyes1 = {s_: (ctx[s_]["eye"], ctx[s_]["zm"]) for s_ in SIDES}
    shell_images, shell_depth = [], {}
    for side in SIDES:
        nm_, st_ = shell_map(eyes0, eyes1, shell_rep, shell_family, side, out)
        shell_images.append(nm_)
        shell_depth[side] = st_
    for layer_ in ("other_shell", "behind"):
        if not shell_final[layer_]["identical"]:
            shell_problems.append("shell edit: untouched %s triangles differ in the final mesh" % layer_)
    for side in SIDES:
        sd_ = shell_depth[side]
        if sd_["max_abs_depth_difference_outside_touched_footprint_mm"] > 1.0e-3 or sd_["pixels_with_different_coverage_outside_footprint"]:
            shell_problems.append("shell edit: the depth map over the %s eye chart changed OUTSIDE the touched footprint (max %.2e mm, %d px coverage)"
                                  % (side, sd_["max_abs_depth_difference_outside_touched_footprint_mm"], sd_["pixels_with_different_coverage_outside_footprint"]))
        if sd_["max_abs_depth_difference_inside_touched_footprint_mm"] > snap_max + 0.01:
            shell_problems.append("shell edit: the %s depth map changed %.2f mm inside the touched footprint (> %.2f declared)" % (side, sd_["max_abs_depth_difference_inside_touched_footprint_mm"], snap_max))
    shell_rep_out = {k_: v_ for k_, v_ in shell_rep.items() if k_ not in ("_family", "touched_original_triangle_ids")}
    report["appearance_fidelity"] = dict(bound_delta_e=QT.APPEARANCE["delta_e_bound"], black_lightness_max=QT.APPEARANCE["black_lightness_max"],
                                         original_lightness_min=QT.APPEARANCE["original_lightness_min"], groups=appearance, problems=appearance_problems,
                                         patch_texture_half_width_mm=hb * 1000.0)
    ok_all &= not appearance_problems
    report["shell_edit"] = dict(report=shell_rep_out, final_mesh=shell_final, depth_map_before_after=shell_depth, images=shell_images, problems=shell_problems,
                                finding="at every brow sample the budget surface in front was a very large triangle ON the original skin whose centroid layer was assigned from an extrapolated reference; "
                                        "the repair splits such triangles exactly (no vertex moves); the hidden inner-layer chords underneath stay as they are (they are legitimate hidden layers)",
                                touched_original_triangle_ids=[int(x) for x in shell_rep["touched_original_triangle_ids"]])
    ok_all &= not shell_problems
    # ---- PROVISIONAL eyeball-pivot constraints (never authoritative)
    cents = {}
    for side in SIDES:
        e_ = report["eyes"][side]
        r2_c = ctx[side]["r2c"]
        up_pos = np.asarray(r2_c["curves_mapped"]["aperture"]["bud"]["pos"])
        lo_pos = np.asarray(r2_c["curves_mapped"]["lower_lid"]["bud"]["pos"])
        ring_pts = np.vstack([up_pos, lo_pos[::-1]])
        cents[side] = (ring_pts.mean(0), ctx[side]["ap_normal"])
    mir = cents["left"][0] * np.array([-1.0, 1.0, 1.0])
    bil = float(np.linalg.norm(mir - cents["right"][0]) * world["scale"] * 1000.0)
    pivot_blockers = QO.blocks_pivot_authoring({s: {p_: report["eyes"][s]["eye_centres"][p_] for p_ in ("iris", "pupil")} for s in SIDES})
    for side in SIDES:
        e_ = report["eyes"][side]
        e_["provisional_pivot_constraints"] = QO.provisional_constraints(side, cents[side][0], cents[side][1], bil, e_["eye_centres"]["iris"], e_["eye_centres"]["pupil"])
    report["eyeball_pivot"] = dict(status="PROVISIONAL", authoritative=False, pivot_authoring_blocked=bool(pivot_blockers), blockers=pivot_blockers,
                                  bilateral_placement_residual_mm=bil, rule=frozen["eyeball_pivot"]["rule"])
    QO.verify_unchanged(FROZEN_, frozen_sha, frozen_applied, TP.RULES)         # refuse when the frozen parameters changed during the run
    report["frozen_parameters"]["verified_unchanged_at_end"] = True
    if flip_info is not None:
        report["connectivity_flips"] = flip_info
        (out / "flip-diff.json").write_text(json.dumps(flip_info, default=_jd, indent=1), "utf-8")
    report["status"] = "PASS" if ok_all else "FAIL"
    report["inputs"]["budget_triangles_before_refinement"] = int(len(world0["tgt"]["indices"]))
    report["inputs"]["frozen_parameters_version"] = frozen["version"]
    (out / "eye-topology.json").write_text(json.dumps(report, default=_jd, indent=1), "utf-8")
    (out / "eye-overlay3.json").write_text(json.dumps(overlay, default=_jd), "utf-8")
    changelog = dict(
        schema="af-relay-eye-topology-changelog/1",
        frozen_parameters=dict(path=_repo_path(FROZEN_), sha256=frozen_sha, v2_untouched="contracts/eye/relay-eye-topology-frozen-v2.json"),
        changes=[
            dict(change="hidden-layer pockets sharing edges with the removed facial sheet are merged into the removal region (region_with_pockets)", gate="open interior loops", since="v3"),
            dict(change="deviation-driven refinement: patch split by inserting the closest ORIGINAL point wherever centroid/edge midpoints exceed rules.refine_distance_mm (0.8) from the original", gate="defective facial triangles, correspondence", since="v3"),
            dict(change="3-D fine-zone edge cap rules.fine_edge_cap_mm (1.3) with exact vertex z via original triangle+barycentric", gate="fine-zone p95 <= 1.5 mm", since="v3"),
            dict(change="cap triangles for created open loops only when the cap lies behind the repaired surface", gate="open interior loops", since="v3"),
            dict(change="RULING 1: the socket opening is declared (TP.declare_opening: aperture upper curve + lower-lid curve, offset 0, canthus crossings clipped at their intersection) and the patch has exactly that ONE hole (triangulate_polygon n_hole, build_patch opening)", gate="defective facial triangles outside the opening (right pit rim), one boundary loop per eye", since="v4"),
            dict(change="RULING 1 accounting: sclera / iris / pupil samples have the opening as destination: requested = evaluated, containment test; facial classes keep the facial-surface rule, a sample ON the opening loop (<= 0.5 mm) has the loop as destination", gate="accounting", since="v4"),
            dict(change="RULING 1 guardrails as gates: opening equals the declared polygon (vertices, area), exactly one opening loop, eyeliner band preserved, exterior patch on the verified original, removed non-facial triangles only inside the opening", gate="opening", since="v4"),
            dict(change="RULING 2: geometry-preserving midpoint refinement of the budget shell triangles that are the front-most surface over the eye zone and whose centroid layer disagrees with the surface under the brow samples (factory/dcc/relay_eye_shell.py), with exact-prefix / untouched-bit-identical / plane / area / facing proofs and a depth-map before-after check", gate="eyebrow samples need destination facial surface; left chord triangle", since="v4"),
            dict(change="frozen v4 declares all of the above (and the unchanged thresholds) before the run", gate="none", since="v4"),
        ],
        unchanged=["face_tol_mm", "correspondence tolerances (residual 1.0 mm, normal 35 deg, facet 60 deg, layer gap 0.4 mm)", "observability thresholds", "arch rule", "patch bounds (fine p95 1.5 mm, mean 1.0 mm, 6000 tris)", "defective definition", "required facial classes (eyebrow, upper_lid, curves, controls)"],
        status=report["status"])
    (out / "changelog.json").write_text(json.dumps(changelog, indent=1), "utf-8")
    return out, report


def main(argv=None):
    from factory.chronicle import iteration as _IT
    _IT.cli_gate(ROOT, "relay", "relay_eye_topology", invocation={"tool": "relay_eye_topology"})
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-root", default=str(ROOT / "builds/_work/relay-v1"))
    ap.add_argument("--frozen", default=None, help="frozen-parameters file (default: the declared contracts/eye file); for development drafts only")
    args = ap.parse_args(argv)
    try:
        out, report = run(args.out_root, args.frozen)
    except (E.EyeBoundaryRefused, S.EyeSemanticsRefused, TP.EyeTopologyRefused, FileNotFoundError) as exc:
        print("REFUSED:", exc, file=sys.stderr)
        return 2
    print(out)
    for side, e in report["eyes"].items():
        print(side, e["status"], "defects before->after", e["defects"]["before"]["defective"], "->", e["defects"]["after"]["defective"],
              "patch tris", e["patch"]["triangles"], "flagged", e["correspondence"]["flagged_total"],
              "opening v/perim/area", e["opening"]["vertices"], round(e["opening"]["perimeter_mm"], 2), round(e["opening"]["area_mm2"], 2))
        for p in e["problems"]:
            print("   ", p)
    for p in report["appearance_fidelity"]["problems"]:
        print("    ", p)
    for k_, v_ in report["appearance_fidelity"]["groups"].items():
        print("    appearance", k_, "triangles", v_["triangles"], "failed", v_.get("failed"), "max median dE %.1f" % v_["max_median_delta_e"])
    for p in report["shell_edit"]["problems"]:
        print("    shell edit:", p)
    print("OVERALL", report["status"])
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
