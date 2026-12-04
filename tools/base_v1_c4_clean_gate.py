"""CLEAN-BASE VISUAL GATE for a BASE-v1 candidate-4 checkpoint.  Refuses (exit 1) if any legacy clothing geometry, garment-colour texel, cuff/band silhouette or unexplained skin discontinuity remains anywhere on the body.

    python -m tools.base_v1_c4_clean_gate --census <census_dir of the checkpoint> --mesh <checkpoint.blend.mesh.npz> --reference-census <census_dir of the predecessor that still had the paint> --reference-mesh <its mesh npz> --out clean_gate.json

Inputs are produced by `blender_scripts/qa/base_v1_c4_census.py` (effective albedo/metal per face, reproduced from the material graphs: bare-skin variants are evaluated as flat*(1-keep)+legacy*keep).
Checks (each recorded with its numbers; a numeric PASS never replaces looking at the renders):
  1. LEGACY MATERIAL BELOW THE HEAD   faces below `head_z` still on a legacy (non-template, non-bare) material                      -> must be 0
  2. GARMENT-COLOUR TEXELS            faces below `head_z` whose effective colour is gold (r-b > 0.1), black (luminance < 0.12), metallic (> 0.5), or farther than `max_de` (ΔE76 in sRGB) from the target skin
                                      colour, excluding the declared keep set (claws: the nail texels of the hands)                                         -> must be 0
  3. CUFF/BAND SILHOUETTE             at the stations where the predecessor had garment faces (per arm: t-intervals along the shoulder->wrist axis), the radial profile of the new mesh may deviate from the profile
                                      interpolated across the zone from its own surroundings by at most `max_ring_mm`                                       -> must hold on both arms
  4. SKIN DISCONTINUITY               adjacent faces on different materials below the head (arm<->hand, arm<->template, leg<->template, ...) must differ by at most `max_de`          -> must hold
  5. REMAINING LEGACY SURFACE         the head (slot-0 faces at/above head_z) is reported as exempt and named; it is the approved head identity with its legacy atlas (face paint, ear and brow ornaments live there)
Writes the verdict and `banner_lines`, from which every preview banner derives its legacy-content claim (never from object names).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from factory.avatar import clean_base as CB

HEAD_Z = 1.45
TARGET_SRGB = (171, 143, 204)
SH = {"L": np.array([0.25, 0.02, 1.28]), "R": np.array([-0.25, 0.02, 1.28])}
WR = {"L": np.array([0.545, 0.01, 1.0]), "R": np.array([-0.545, 0.01, 1.0])}


def lin2srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def srgb2lab(rgb01):
    c = np.where(rgb01 <= 0.04045, rgb01 / 12.92, ((rgb01 + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def load_census(d):
    d = Path(d)
    C = json.load(open(d / "census.json"))
    z = np.load(d / "faces.npz")
    return C, {k: z[k] for k in z.files}


def mesh_arrays(path):
    z = np.load(path)
    off = np.r_[0, np.cumsum(z["poly_sizes"])]
    return z["co"].astype(float), z["poly_verts"], off, z["poly_mat"], z["template_slots"]


def face_groups(C):
    """slot -> kind: template / bare / legacy"""
    kind = {}
    for m in C["materials"]:
        if m["name"] is None:
            kind[m["slot"]] = "none"
        elif m["name"] == "BASE_template_skin":
            kind[m["slot"]] = "template"
        elif m.get("bare_variant"):
            kind[m["slot"]] = "bare"
        else:
            kind[m["slot"]] = "legacy"
    return kind


def garment_zones(Cr, Fr, mr):
    """t-intervals (m, along shoulder->wrist) where the predecessor had garment-like faces on the arm, per side."""
    cen, mat = Fr["cen"], Fr["mat"]
    rgb, met = Fr["rgb"], Fr["metal"]
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    zones = {}
    for side, sg in (("L", 1), ("R", -1)):
        ax = WR[side] - SH[side]
        L = np.linalg.norm(ax)
        ax /= L
        arm = (mat == 0) & (cen[:, 0] * sg > 0.22) & (cen[:, 2] > 0.95) & (cen[:, 2] < 1.40)
        g = arm & ((met > 0.5) | (lum < 0.12) | ((rgb[:, 0] - rgb[:, 2]) > 0.1))
        t = (cen[g] - SH[side]) @ ax
        if not len(t):
            zones[side] = {"axis_len": float(L), "intervals": []}
            continue
        ts = np.sort(t)
        iv, a = [], ts[0]
        for x, y in zip(ts[:-1], ts[1:]):
            if y - x > 0.012:
                iv.append((float(a), float(x)))
                a = y
        iv.append((float(a), float(ts[-1])))
        zones[side] = {"axis_len": float(L), "intervals": [(max(0.0, a - 0.006), b + 0.006) for a, b in iv if b - a > 0.004]}
    return zones


def ring_residual(co, side, intervals, axis_len):
    sg = 1 if side == "L" else -1
    ax = WR[side] - SH[side]
    ax /= np.linalg.norm(ax)
    t = (co - SH[side]) @ ax
    perp = co - SH[side] - np.outer(t, ax)
    r = np.linalg.norm(perp, axis=1)
    sel = (t > 0.06) & (t < axis_len - 0.01) & (r < 0.08) & (co[:, 0] * sg > 0.22) & (co[:, 2] > 0.97)
    T, P, R = t[sel], perp[sel], r[sel]
    nb, step = 12, 0.005
    tb = np.arange(0.06, axis_len - 0.01, step)
    th = np.arctan2(P @ np.cross(ax, [0, 0, 1.0]), P @ np.array([0, 0, 1.0]))
    ib = ((th + np.pi) / (2 * np.pi) * nb).astype(int) % nb
    it = np.clip(((T - 0.06) / step).astype(int), 0, len(tb) - 1)
    grid = np.full((len(tb), nb), np.nan)
    for i in range(len(tb)):
        for j in range(nb):
            k = (it == i) & (ib == j)
            if k.any():
                grid[i, j] = R[k].mean()
    # per-station residual of each azimuth column over its own heavily smoothed profile (a smooth anatomical swelling is in the smoothed profile too; a band, ring or ledge is the excess)
    resid = np.zeros(len(tb))
    for j in range(nb):
        col = grid[:, j].copy()
        ok = ~np.isnan(col)
        if ok.sum() < 8:
            continue
        col = np.interp(np.arange(len(tb)), np.nonzero(ok)[0], col[ok])
        resid = np.maximum(resid, np.abs(col - gaussian_filter1d(col, 6, mode="nearest")) * 1000)
    in_zone = np.zeros(len(tb), bool)
    for lo, hi in intervals:
        in_zone |= (tb >= lo) & (tb <= hi)
    control = resid[~in_zone & (tb > 0.1)]
    ctrl = float(control.max()) if len(control) else 0.0
    out = []
    for lo, hi in intervals:
        k = (tb >= lo) & (tb <= hi)
        out.append({"t_from_m": round(lo, 3), "t_to_m": round(hi, 3), "worst_ring_residual_mm": round(float(resid[k].max()) if k.any() else 0.0, 2), "control_worst_outside_zones_mm": round(ctrl, 2)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--reference-census", required=True)
    ap.add_argument("--source-mesh", help="registered Meshy body source vertices (registered_V.npy) in the candidate frame: enables the matched-source arm rest-form check; without it the verdict can never be BASE_CLEAN_READY")
    ap.add_argument("--preview-ident", help="json of the preview identity that will carry this verdict (checked for region/foreign-binding/contradiction)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-de", type=float, default=3.0)
    ap.add_argument("--max-ring-mm", type=float, default=3.0)
    ap.add_argument("--max-rest-p95-mm", type=float, default=6.0)
    ap.add_argument("--max-rest-mm", type=float, default=12.0)
    ap.add_argument("--rest-t-from", type=float, default=0.10, help="arm rest form is measured from here (the shoulder before it is blended by a spherical fit and measured by the rebuilt-zone surface distance)")
    ap.add_argument("--rest-wrist-margin", type=float, default=0.075, help="...to this far before the nominal wrist: the last 75 mm blend into the APPROVED wrist interface, which is not source geometry (the source wrist is not usable)")
    ap.add_argument("--max-zone-p90-mm", type=float, default=6.5)
    ap.add_argument("--project", default=str(Path(__file__).resolve().parents[1] / "avatar-projects/lord-z/PROJECT.json"), help="PROJECT.json carrying the legacy clothing texture hashes")
    ap.add_argument("--visual-defects", help="json list of {id, region, description, status}: every non-RESOLVED record blocks BASE_CLEAN_READY (missing file = unproven)")
    ap.add_argument("--gary-verdict", help="json {candidate_sha256, verdict, by}: Gary's visual verdict bound to the exact candidate hash")
    ap.add_argument("--candidate-sha256", help="sha256 of the checkpoint blend this gate judges (binds the verdict)")
    ap.add_argument("--rebuild-report", help="<checkpoint>.rebuild.json: its temporary_data list blocks BASE_CLEAN_READY")
    ap.add_argument("--target-srgb", default="171,143,204", help="declared flat skin target (sRGB 0-255); the template material must equal it")
    ap.add_argument("--preserve-base", help="mesh.npz of the PRESERVED predecessor checkpoint: every vertex outside the declared repair boxes must survive bit-identical")
    ap.add_argument("--repair-boxes", help="json {name: [[lo xyz],[hi xyz]]} of the declared repair boxes (required with --preserve-base)")
    ap.add_argument("--allow-images", action="store_true", help="the body materials may reference image textures (default: none exist at the bare-body stage; any legacy image is a failure)")
    a = ap.parse_args(argv)
    C, F = load_census(a.census)
    Cr, Fr = load_census(a.reference_census)
    R = {"schema": "af-clean-base-gate/2", "checkpoint_blend": C["file"], "reference_blend": Cr["file"], "working_estimate_srgb_not_final": list(TARGET_SRGB), "max_de": a.max_de, "max_ring_mm": a.max_ring_mm,
         "head_exempt": False, "failures": []}
    mf, st = CB.material_problems(C, F, max_de=a.max_de)
    R["material_failures"] = mf
    if st:
        R["legacy_faces_whole_body"] = st["legacy_faces"]
        R["garment_colour_faces"] = st["garment_colour_faces"]
        R["declared_keep_faces_named_not_hidden"] = st["keep_faces_named"]
        tm = next(m for m in C["materials"] if m["name"] == CB.TEMPLATE_MATERIAL)["flat_base_color_linear"]
        R["template_skin_srgb"] = [round(float(x) * 255, 1) for x in lin2srgb(np.array(tm))]
        R["template_vs_working_estimate_delta_e"] = round(float(np.linalg.norm(srgb2lab(lin2srgb(np.array(tm))) - srgb2lab(np.array(TARGET_SRGB) / 255.0))), 2)
    co, pv, off, pm, ts = mesh_arrays(a.mesh)
    zones = garment_zones(Cr, Fr, None)
    R["former_garment_zones"] = {s_: z["intervals"] for s_, z in zones.items()}
    R["ring_residuals"] = {s_: ring_residual(co, s_, z["intervals"], z["axis_len"]) for s_, z in zones.items()}
    src_res = None
    if a.source_mesh:
        Vs = np.load(a.source_mesh).astype(float)
        src_res = {s_: ring_residual(Vs, s_, z["intervals"], z["axis_len"]) for s_, z in zones.items()}
    R["source_ring_residuals"] = src_res
    rf, worst_ring = CB.ring_problems(R["ring_residuals"], a.max_ring_mm, src_res)
    R["ring_failures"], R["worst_ring_residual_mm"] = rf, round(worst_ring, 2)
    R["worst_candidate_ring_residual_mm_absolute"] = round(max((z["worst_ring_residual_mm"] for zs in R["ring_residuals"].values() for z in zs), default=0.0), 2)
    R["ring_limit_basis"] = "excess over the matched Meshy source residual" if src_res is not None else "absolute candidate residual"
    pj = json.loads(Path(a.project).read_text("utf-8"))
    _a = (pj.get("build_order_policy") or {}).get("legacy_clothing_texture_hashes")
    _b = (pj.get("garment_policy") or {}).get("legacy_texture_hashes")
    legacy_hashes = (set(_a) if isinstance(_a, list) else set()) | (set(_b) if isinstance(_b, list) else set())      # build_order_policy points at the garment_policy list by name
    if not legacy_hashes:
        mf.append("PROJECT.json declares no legacy clothing texture hashes: texture ownership cannot be checked")
    st_fail = CB.scene_texture_problems(C, legacy_hashes)
    R["scene_texture_failures"] = st_fail
    mf.extend(st_fail)
    imgs = sorted(C.get("images", {}))
    R["body_material_images"] = imgs
    img_fail = [f"body materials still reference image textures {imgs[:6]}" ] if imgs and not a.allow_images else []
    mf.extend(img_fail)
    # skin discontinuity across material boundaries (whole body)
    kind, lab, mat, keep = st.get("k"), st.get("lab"), F["mat"], st.get("keep")
    edge = defaultdict(list)
    for fi in range(len(off) - 1):
        vs = pv[off[fi]:off[fi + 1]]
        for i in range(len(vs)):
            u, v = int(vs[i]), int(vs[(i + 1) % len(vs)])
            edge[(min(u, v), max(u, v))].append(fi)
    worst, nb_ = 0.0, 0
    for (u, v), fs in edge.items():
        if len(fs) != 2 or mat[fs[0]] == mat[fs[1]] or keep[fs[0]] or keep[fs[1]]:
            continue
        worst = max(worst, float(np.linalg.norm(lab[fs[0]] - lab[fs[1]])))
        nb_ += 1
    R["skin_discontinuity"] = {"material_boundary_edges_checked": nb_, "worst_delta_e": round(worst, 2)}
    if worst > a.max_de:
        mf.append(f"skin discontinuity: dE {worst:.1f} across a material boundary")
    rest = {}
    if a.source_mesh:
        V = np.load(a.source_mesh).astype(float)
        for s_, sg in (("L", 1), ("R", -1)):
            rest[s_] = CB.arm_rest_form(co, V, SH["L"], WR["L"], sign=sg, t_from=a.rest_t_from, t_to_margin=a.rest_wrist_margin)
    R["arm_rest_form_vs_source"] = rest
    rest_f = CB.rest_form_problems(rest, max_p95_mm=a.max_rest_p95_mm, max_mm=a.max_rest_mm)
    mesh_text = str(a.mesh)
    auto_repair_path = Path(mesh_text[:-len(".mesh.npz")] + ".repair.json") if mesh_text.endswith(".blend.mesh.npz") else None
    repair_report = json.loads(auto_repair_path.read_text("utf-8")) if auto_repair_path is not None and auto_repair_path.is_file() else None
    repair_f = CB.repair_topology_problems(repair_report) if repair_report is not None else []
    R["repair_report"] = str(auto_repair_path) if repair_report is not None else None
    R["repair_topology_failures"] = repair_f
    rest_f += repair_f
    if a.preserve_base:
        boxes = {k: (tuple(v[0]), tuple(v[1])) for k, v in json.loads(Path(a.repair_boxes).read_text("utf-8")).items()}
        pf_, pst = CB.preservation_problems(np.load(a.preserve_base)["co"], co, boxes, margin=0.0)
        R["preservation"] = pst
        mf.extend(pf_)
    zdist = CB.surface_distance(co, np.load(a.source_mesh).astype(float)) if a.source_mesh else {}
    R["rebuilt_zone_surface_distance_vs_source"] = zdist
    rest_f += CB.surface_distance_problems(zdist, max_p90_mm=a.max_zone_p90_mm)
    R["rest_form_failures"] = rest_f
    pf = []
    if a.preview_ident:
        pf = CB.preview_problems(json.loads(Path(a.preview_ident).read_text("utf-8")))
    R["preview_failures"] = pf
    tm_lin = next((m["flat_base_color_linear"] for m in C["materials"] if m["name"] == CB.TEMPLATE_MATERIAL and "flat_base_color_linear" in m), None)
    tgt = tuple(int(x) for x in a.target_srgb.split(","))
    sk = CB.skin_target_problems(tm_lin, tgt)
    R["skin_target_srgb"], R["skin_target_failures"] = list(tgt), sk
    mf.extend(sk)
    vd = json.loads(Path(a.visual_defects).read_text("utf-8")) if a.visual_defects and Path(a.visual_defects).is_file() else None
    vf = CB.visual_defect_problems(vd)
    gv = json.loads(Path(a.gary_verdict).read_text("utf-8")) if a.gary_verdict and Path(a.gary_verdict).is_file() else None
    gf = CB.gary_verdict_problems(gv, a.candidate_sha256)
    rr = json.loads(Path(a.rebuild_report).read_text("utf-8")) if a.rebuild_report and Path(a.rebuild_report).is_file() else None
    tf = (["no rebuild report: temporary data cannot be ruled out"] if rr is None else
          ["the rebuild report declares no temporary_data list: copies made to keep the rebuild running cannot be ruled out"] if "temporary_data" not in rr else
          CB.temporary_data_problems(rr["temporary_data"]))
    R["visual_defect_failures"], R["gary_verdict_failures"], R["temporary_data_failures"] = vf, gf, tf
    v = CB.verdicts(mf, rf, rest_f, pf, vf, gf, tf)
    R["technical_verdict"] = v["technical"]
    R["material_verdict"], R["base_verdict"] = v["material"], v["base"]
    R["failures"] = mf + rf + rest_f + pf
    R["readiness_blockers"] = vf + gf + tf
    R["verdict"] = "PASS" if v["technical"] == CB.BASE_CLEAN_TECHNICAL_PASS else "REFUSED"      # the TECHNICAL state; readiness is base_verdict
    wr = f"{R['worst_ring_residual_mm']} mm {R['ring_limit_basis']} measured (limit {a.max_ring_mm}); candidate absolute worst {R['worst_candidate_ring_residual_mm_absolute']} mm"
    rs = "; ".join(f"{s_} p95 {r['p95_mm']} / max {r['max_mm']} mm (t {a.rest_t_from}..L-{a.rest_wrist_margin})" for s_, r in rest.items()) or "NOT MEASURED"
    zs = "; ".join(f"{n_} p90 {r['p90_mm']}" for n_, r in zdist.items()) or "NOT MEASURED"
    R["banner_lines"] = [f"CLEAN-BASE GATE (this file, WHOLE BODY, head not exempt): material {v['material']}; technical {v['technical']}; READY: " + ("YES" if v["base"] == CB.BASE_CLEAN_READY else f"NO ({len(vf)} unresolved visual defect(s); Gary verdict {'bound' if not gf else 'NOT bound'}; {len(tf)} temporary data item(s))"),
                         f"legacy faces {R.get('legacy_faces_whole_body')}, garment-colour faces {R.get('garment_colour_faces')}, declared keep faces {R.get('declared_keep_faces_named_not_hidden')}; ring residual {wr}; skin dE {R['skin_discontinuity']['worst_delta_e']}",
                         f"arm rest form vs matched Meshy source: {rs}", f"rebuilt zones vs source surface (mm): {zs}"] + [x[:140] for x in R["failures"][:3]]
    json.dump(R, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: R[k] for k in ("verdict", "material_verdict", "technical_verdict", "base_verdict", "readiness_blockers", "failures", "worst_ring_residual_mm", "arm_rest_form_vs_source")}, indent=1, default=str))
    return 0 if R["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
