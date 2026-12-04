"""CLI: Relay eye SEMANTICS (eyebrow, upper lid / eyeliner, aperture, sclera, iris, pupil, lower lid, canthi).

    python -m tools.relay_eye_semantics [--out-root builds/_work/relay-v1]

Measured on the ORIGINAL Meshy source texture (independent L/R), then mapped to the BUDGET mesh with source
triangle + barycentric and budget triangle + barycentric.  Writes a FRESH `eye-semantics-<UTC>/`:
    eye-semantics.json  provenance, hashes, class areas, gate numbers, partial-coverage lists, cut paths
    eye-overlay3.json   af-relay-eye-overlay/3 (budget "eyes", original "source_eyes"; closed polygons ON the surface)
    eye-<side>-*.png    translucent class masks, high-contrast verifier view, lid-transfer coverage diagram
Exit 0 only if every semantic gate, the planned Blink contract and the surface correspondence pass; 1 otherwise
(everything is still written); 2 on refusal.  Host-side only; no Blender, no Meshy, no writers.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factory.dcc import relay_eye_boundary as E  # noqa: E402
from factory.dcc import relay_eye_semantics as S  # noqa: E402
from factory.qa import eye_boundary as QB  # noqa: E402
from factory.qa import eye_semantics as Q  # noqa: E402
from tools import relay_eye_boundary as T  # noqa: E402

PAL = {"eyebrow": (255, 128, 0), "upper_lid": (160, 32, 240), "sclera": (255, 255, 120), "iris": (0, 150, 255), "pupil": (255, 0, 128)}


def _jd(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def _r(a, nd=7):
    return np.round(np.asarray(a, float), nd).tolist()


def _recs(sr, cr, local, idx=None):
    idx = range(len(local)) if idx is None else idx
    out = []
    for k in idx:
        out.append(dict(local_xy_m=_r(local[k], 7),
                        source=dict(triangle=int(sr["tri"][k]), barycentric=_r(sr["bary"][k], 5), position_m=_r(sr["pos"][k]), uv=_r(sr["uv"][k], 6)),
                        budget=dict(triangle=int(cr["tri"][k]), barycentric=_r(cr["bary"][k], 5), position_m=_r(cr["pos"][k]),
                                    residual_mm=round(float(cr["residual_mm"][k]), 4), normal_cos=round(float(cr["normal_cos"][k]), 4),
                                    layer_gap_mm=round(float(cr["layer_gap_mm"][k]), 4))))
    return out


def _corr_arrays(items):
    keys = ("residual_mm", "normal_cos", "normal_cos_face", "layer_gap_mm")
    return {k: np.concatenate([np.asarray(i["bud"][k]) for i in items]) for k in keys}


# ------------------------------------------------------------------ images

def images(world, r, blink, out, side):
    from PIL import Image, ImageDraw
    a = r["a"]
    ch, bch, frames = a["chart"], a["budget_chart"], a["frames"]
    g = r["sem_gen"]["masks"]
    v = r["sem_ver"]
    xr, yr = T._extent(a)
    xr, yr = (xr[0] - 3, xr[1] + 3), (yr[0] - 2, yr[1] + 14)       # include a strip of the eyebrow
    files = []
    view = T.View(ch, xr, yr, 6)
    # (1) translucent class masks + boundary curves + canthi on the ORIGINAL chart
    rgb = np.clip(ch["rgb"], 0, 255).astype(np.float32)
    for k, m in g.items():
        rgb[m] = rgb[m] * 0.5 + np.array(PAL[k]) * 0.5
    im = view.crop(rgb)
    d = ImageDraw.Draw(im)
    for nm, col, w_ in (("aperture", (255, 255, 255), 2), ("lid_upper_boundary", (255, 220, 0), 2), ("lower_lid", (0, 255, 120), 2)):
        T._line(d, view.px(r["curves_mapped"][nm]["local"]), col, w_)
    cur = r["curves"]
    for (xa, xb) in cur["bridged_spans_x"]:
        sel = (cur["upper"][:, 0] >= xa) & (cur["upper"][:, 0] <= xb)
        T._line(d, view.px(cur["upper"][sel]), (255, 0, 255), 4)
    T._dots(d, view.px(r["controls"]["upper"]), (255, 255, 255), 3, (0, 0, 0))
    T._dots(d, view.px(r["controls"]["lower"]), (0, 255, 120), 3, (0, 0, 0))
    T._dots(d, view.px([a["gen"]["apex_low"], a["gen"]["apex_high"]]), (0, 255, 255), 7, (0, 0, 0))
    d.text((6, 4), "ORIGINAL texture. fill: eyebrow orange, upper lid/eyeliner purple, sclera yellow, iris blue, pupil magenta", fill=(255, 255, 255))
    d.text((6, 18), "lines: aperture white (magenta = bridged ARCH), lid upper boundary yellow, lower lid green; dots = measured control points; cyan = canthi", fill=(255, 255, 255))
    p = out / f"eye-{side}-1-class-masks.png"
    im.save(p)
    files.append(p.name)
    # (2) high contrast: verifier classes recoloured, generator boundaries over it, disagreement shown
    pal = np.array([[110, 110, 110], [255, 255, 160], [0, 150, 255], [60, 0, 90], [220, 110, 0]], np.uint8)
    cm = pal[a["ver"]["cls"]].astype(np.float32)
    for k in ("eyebrow", "upper_lid", "pupil"):
        cm[v["masks"][k]] = np.array({"eyebrow": (255, 128, 0), "upper_lid": (120, 0, 200), "pupil": (255, 0, 128)}[k], np.float32)
    dis = np.zeros(g["upper_lid"].shape, bool)
    for k in g:
        dis |= g[k] ^ v["masks"][k]
    cm[dis] = cm[dis] * 0.5 + np.array([255, 255, 255]) * 0.5
    im = view.crop(cm)
    d = ImageDraw.Draw(im)
    T._line(d, view.px(cur["upper"]), (255, 0, 0), 2)
    T._line(d, view.px(cur["lower"]), (0, 255, 0), 2)
    T._line(d, view.px(r["lid_top"]), (255, 255, 0), 2)
    d.text((6, 4), "VERIFIER (HSV k-means) classes; whitened = generator/verifier disagree; red aperture, green lower lid, yellow lid upper boundary", fill=(255, 255, 255))
    p = out / f"eye-{side}-2-highcontrast-verifier.png"
    im.save(p)
    files.append(p.name)
    # (3) lid-transfer coverage diagram on the BUDGET chart: triangles full / partial / none, cut path
    fid = blink["tri_px"]
    cls = blink["class_px"]
    ids, total, lid_px, cov = Q.triangle_coverage(cls, fid)
    kk = Q.THRESHOLDS["noise_texels"]
    full = set(int(t) for t, lp, n in zip(ids, lid_px, total) if lp >= kk and n - lp < kk)
    part = set(int(t) for t, lp, n in zip(ids, lid_px, total) if lp >= kk and n - lp >= kk)
    n_ = bch["n"]
    img = np.clip(bch["rgb"], 0, 255).astype(np.float32) * 0.6
    for tset, col in ((full, (60, 220, 90)), (part, (255, 150, 0))):
        m = np.isin(fid, list(tset))
        img[m] = img[m] * 0.4 + np.array(col) * 0.6
    brow = cls == Q.CLASS["eyebrow"]
    img[brow] = img[brow] * 0.5 + np.array(PAL["eyebrow"]) * 0.5
    edge = np.zeros((n_, n_), bool)
    edge[:, 1:] |= fid[:, 1:] != fid[:, :-1]
    edge[1:, :] |= fid[1:, :] != fid[:-1, :]
    img[edge & (fid >= 0)] = (30, 30, 30)
    bview = T.View(bch, [x / world["scale"] for x in xr], [y / world["scale"] for y in yr], 6)
    im = bview.crop(img)
    d = ImageDraw.Draw(im)
    cp = blink["cut_path"]
    if len(cp):
        L = S.budget_local(frames, cp)
        pts = bview.px(L[:, :2])
        for item in r["mapped"]["upper_lid"]:
            Lp = S.budget_local(frames, item["bud"]["pos"])
            T._line(d, bview.px(Lp[:, :2]) + [bview.px(Lp[:1, :2])[0]], (255, 0, 0), 3)
    m = blink["planned"]["metrics"]
    d.text((6, 4), "BUDGET mesh. green = triangle fully lid (moves), ORANGE = PARTIAL (%d, must be split along the red cut path), orange-brown = eyebrow (stationary)" % m["partial_count"], fill=(255, 255, 255))
    d.text((6, 18), "lid-transfer coverage: naive majority plan %.1f %%, planned (split) %.2f %%; eyebrow texels in moving sets: %d" % (
        100 * blink["naive"]["metrics"]["lid_transfer_coverage"], 100 * m["lid_transfer_coverage"], m["eyebrow_in_moving_set"]), fill=(255, 255, 255))
    p = out / f"eye-{side}-3-lid-transfer-coverage.png"
    im.save(p)
    files.append(p.name)
    return files


# ------------------------------------------------------------------- main

def run(out_root):
    world = E.load_world(T.SOURCE, T.SOURCE_SHA, T.TARGET, T.TARGET_SHA, T.PARAMS, T.REGISTRATION, T.OLD_OVERLAY)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(out_root) / f"eye-semantics-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    report = dict(schema=S.SCHEMA, created_utc=stamp, tool="tools/relay_eye_semantics.py", thresholds=Q.THRESHOLDS,
                  semantic_truth="thick black region above the eyeball = UPPER EYELID/EYELINER (moves with Blink); separate black strip on the forehead = EYEBROW (stationary)",
                  inputs=dict(source=str(T.SOURCE), source_sha256=T.SOURCE_SHA, target=str(T.TARGET), target_sha256=T.TARGET_SHA,
                              parameters_sha256=world["params_sha256"], registration_sha256=world["registration_sha256"],
                              source_base_color_sha256=world["src"]["material_roles"]["base_color"],
                              target_base_color_sha256=world["tgt"]["material_roles"]["base_color"], target_to_source_scale=world["scale"],
                              modules_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in (
                                  "factory/dcc/relay_eye_semantics.py", "factory/qa/eye_semantics.py", "tools/relay_eye_semantics.py",
                                  "factory/dcc/relay_eye_boundary.py", "factory/qa/eye_boundary.py")},
                              units="source millimetres unless stated; budget model is 1/%.4f larger" % world["scale"]),
                  eyes={})
    overlay = dict(schema=S.OVERLAY_SCHEMA, eyes={}, source_eyes={})
    ok_all = True
    for side in ("left", "right"):
        r = S.analyze_semantics(world, side)
        a = r["a"]
        fr, ch, cur = a["frames"], a["chart"], r["curves"]
        g, v = r["sem_gen"]["masks"], r["sem_ver"]["masks"]
        rev = E.inner_to_outer(fr)
        blink = S.blink_analysis(r, world)
        apex = (a["gen"]["apex_low"], a["gen"]["apex_high"])
        gate = Q.eye_semantics_problems(
            g, v, ch["res"], ch["half"], (apex[0][0], apex[1][0]), controls=r["controls"],
            curves=dict(upper=cur["upper"], lower=cur["lower"], apex_low_y=apex[0][1], apex_high_y=apex[1][1]),
            spans_x=cur["bridged_spans_x"], arch_info=cur["arch"]["info"], class_px=blink["class_px"], tri_px=blink["tri_px"],
            assignment=blink["plan_assign"], split_plan=blink["plan_split"], cut_path=blink["cut_path"])
        # surface correspondence of everything that was mapped (polygon vertices, curves, control points)
        items = [i for k in r["mapped"] for i in r["mapped"][k]] + list(r["curves_mapped"].values()) + list(r["controls_mapped"].values())
        cp, cm = QB.check_correspondence(_corr_arrays(items))
        groups = {k: [i for i in r["mapped"][k]] for k in r["mapped"]}
        groups.update({"curve_" + k: [v_] for k, v_ in r["curves_mapped"].items()})
        groups.update({"controls_" + k: [v_] for k, v_ in r["controls_mapped"].items()})
        cm["by_group"] = {k: dict(zip(("problems", "metrics"), QB.check_correspondence(_corr_arrays(v_)))) for k, v_ in groups.items()}
        cm["by_group"] = {k: dict(vertices=m_["metrics"]["samples"], flagged=len(m_["metrics"]["bad_samples"]),
                                  residual_max_mm=m_["metrics"]["residual_max_mm"], layer_gap_max_mm=m_["metrics"]["layer_gap_max_mm"])
                          for k, m_ in cm["by_group"].items()}
        if len(cp) > 12:
            cp = cp[:12] + ["correspondence: ... and %d more flagged vertices (see correspondence_metrics.bad_samples)" % (len(cp) - 12)]
        # v2 dotted-point bug, measured with the two-sided test on what v2 exported
        diag = S.v2_landmark_diagnosis(a)
        f = a["gen"]["upper"]
        pick = np.arange(0, len(f["x"]), 10)
        keep = (f["used"] | f["bridged"])[pick]
        old_pts = np.stack([f["x"][pick], f["y"][pick]], 1)[keep]
        vq = dict(lid=v["upper_lid"], sclera=v["sclera"], iris=v["iris"], pupil=v["pupil"])
        op, om = Q.check_control_points(old_pts, cur["upper"], vq, "upper", ch["half"], ch["res"], [apex[0], apex[1]])
        diag.update(two_sided_test_failures=len(om["failing"]), of=om["count"], gate_would_have_refused=bool(op))
        sem_ok = not gate["problems"]
        corr_ok = not cp
        ok = sem_ok and corr_ok
        ok_all &= ok
        # ---- overlay3 (inner -> outer arrays, budget "eyes" and original "source_eyes")
        def arr(name, key):
            P = np.asarray(r["curves_mapped"][name][key]["pos"])
            return _r(P[::-1] if rev else P)
        def polys(key):
            return {k: [_r(i[key]["pos"]) for i in r["mapped"][k]] for k in r["mapped"]}
        n_ap = len(cur["upper"])
        spans = []
        idx = np.flatnonzero(cur["bridged_idx"])
        if len(idx):
            for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                spans.append([int(n_ap - 1 - run[-1]), int(n_ap - 1 - run[0])] if rev else [int(run[0]), int(run[-1])])
        spans.sort()
        inner_k, outer_k = (1, 0) if rev else (0, 1)
        for tag, key, C, B in (("eyes", "bud", fr["center_t"], fr["B_t"]), ("source_eyes", "src", fr["center_s"], fr["B_s"])):
            overlay[tag][side] = dict(
                regions=polys(key),
                curves=dict(aperture=arr("aperture", key), lid_upper_boundary=arr("lid_upper_boundary", key), lower_lid=arr("lower_lid", key)),
                inner_canthus=_r(r["curves_mapped"]["canthi"][key]["pos"][inner_k]), outer_canthus=_r(r["curves_mapped"]["canthi"][key]["pos"][outer_k]),
                bridged_spans=spans, center=_r(C), forward=_r(B[2]), up=_r(B[1]))
        files = images(world, r, blink, out, side)
        res_m = ch["res"]
        areas_g, areas_v = S.class_areas_mm2(g, res_m), S.class_areas_mm2(v, res_m)
        b_areas = S.class_areas_mm2({k: blink["class_px"] == Q.CLASS[k] for k in ("eyebrow", "upper_lid", "sclera", "iris", "pupil")}, blink["res_m"])
        def bl(b):
            m = dict(b["metrics"])
            m["partial_triangles_detail"] = m.pop("partial_triangles")
            return dict(problems=b["problems"], metrics=m)
        # cut path on the BUDGET surface: every closed lid polygon, plus the aperture arch/lid boundary
        cut = dict(upper_lid_polygons_budget=[_r(i["bud"]["pos"]) for i in r["mapped"]["upper_lid"]],
                   aperture_budget=arr("aperture", "bud"), lid_upper_boundary_budget=arr("lid_upper_boundary", "bud"),
                   note="polygon of the lid fill on the budget surface = the required cut path; partial triangles must be split along it")
        report["eyes"][side] = dict(
            status="PASS" if ok else "FAIL", semantic_status="PASS" if sem_ok else "FAIL", correspondence_status="PASS" if corr_ok else "FAIL",
            semantic_problems=gate["problems"], correspondence_problems=cp, metrics=gate["metrics"], correspondence_metrics=cm,
            class_areas_mm2=dict(generator_original_source=areas_g, verifier_original_source=areas_v, budget_raster=b_areas),
            blink_contract=dict(naive_majority_plan=bl(blink["naive"]), planned_with_splits=bl(blink["planned"]),
                                plan=dict(upper_lid_triangles=len(blink["plan_assign"]), split_triangles=blink["plan_split"])),
            cut_path=cut, v2_dotted_points_diagnosis=diag,
            arch=dict(spans_x_m=cur["bridged_spans_x"], info=cur["arch"]["info"]),
            control_points=dict(upper=_recs(r["controls_mapped"]["upper"]["src"], r["controls_mapped"]["upper"]["bud"], r["controls"]["upper"]),
                                lower=_recs(r["controls_mapped"]["lower"]["src"], r["controls_mapped"]["lower"]["bud"], r["controls"]["lower"])),
            curves={nm: _recs(c["src"], c["bud"], c["local"]) for nm, c in r["curves_mapped"].items()},
            polygons={k: [_recs(i["src"], i["bud"], i["local"]) for i in r["mapped"][k]] for k in r["mapped"]},
            canthi_local_m=dict(low_x=apex[0], high_x=apex[1]), inner_is_high_x=rev, images=files)
    report["status"] = "PASS" if ok_all else "FAIL"
    (out / "eye-semantics.json").write_text(json.dumps(report, default=_jd, indent=1), "utf-8")
    (out / "eye-overlay3.json").write_text(json.dumps(overlay, default=_jd), "utf-8")
    return out, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-root", default=str(ROOT / "builds/_work/relay-v1"))
    args = ap.parse_args(argv)
    try:
        out, report = run(args.out_root)
    except (E.EyeBoundaryRefused, S.EyeSemanticsRefused, FileNotFoundError) as exc:
        print("REFUSED:", exc, file=sys.stderr)
        return 2
    print(out)
    for side, e in report["eyes"].items():
        print(side, e["status"], "semantic", e["semantic_status"], "correspondence", e["correspondence_status"])
        for p in e["semantic_problems"] + e["correspondence_problems"]:
            print("   ", p)
    print("OVERALL", report["status"])
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
