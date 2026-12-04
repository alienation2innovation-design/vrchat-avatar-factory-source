"""CLI: measure the painted-eye lid boundaries of Relay on the ORIGINAL Meshy source.

    python -m tools.relay_eye_boundary [--out-root builds/_work/relay-v1]

Writes a FRESH directory `eye-boundary-<UTC>/` (never reuses or overwrites one):
    eye-boundary.json   landmarks, curves, per-sample provenance, gates, metrics, input hashes
    eye-overlay2.json   af-relay-eye-overlay/2 (budget surface "eyes", original "source_eyes", "old_hull")
    eye-<side>-*.png    evidence images (a)-(f) per eye
Exit 0 only when every gate of both eyes passes (including the budget correspondence);
1 when a gate fails (everything is still written); 2 on usage/refusal.
Host-side only: no Blender, no Meshy, no writers.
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
from factory.qa import eye_boundary as Q  # noqa: E402

SOURCE = ROOT / "builds/_vault/generation/meshy/01a1027c-a3c7-727e-bb6a-4287a3b87bbe/model.glb"
SOURCE_SHA = "6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140"
TARGET = ROOT / "builds/_work/relay-v1/meshy-budget-import-20261003T2150-recovery/generation/meshy/01a10473-d546-76bf-a45b-88199cd192a2/model.glb"
TARGET_SHA = "700b5dcf91d3ad5ac91f1aa12e19433f084b8be0e8baff51db302e596c668562"
PARAMS = ROOT / ".local/relay-face-v6-root-20261004/parameters.json"
REGISTRATION = ROOT / ".local/relay-normal-surface-20261004T020643Z/body-point.json"
OLD_OVERLAY = ROOT / "docs/afgen/relay-eye-mapping-20261007/eye-overlay.json"


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


# ------------------------------------------------------------------ drawing

class View:
    """Local-metre window -> image pixels for a chart crop at integer zoom."""

    def __init__(self, chart, x_mm, y_mm, zoom):
        self.half, self.res, self.n, self.z = chart["half"], chart["res"], chart["n"], zoom
        i0, j0 = E.local_to_px(x_mm[0] / 1000, y_mm[0] / 1000, self.half, self.res)
        i1, j1 = E.local_to_px(x_mm[1] / 1000, y_mm[1] / 1000, self.half, self.res)
        self.c0, self.c1 = int(max(min(i0, i1), 0)), int(min(max(i0, i1), self.n - 1))
        self.r0, self.r1 = int(self.n - 1 - min(max(j0, j1), self.n - 1)), int(self.n - 1 - max(min(j0, j1), 0))

    def crop(self, rgb):
        from PIL import Image
        im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)[::-1]).crop((self.c0, self.r0, self.c1 + 1, self.r1 + 1))
        return im.resize((im.width * self.z, im.height * self.z), Image.LANCZOS)

    def px(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        i, j = E.local_to_px(xy[:, 0], xy[:, 1], self.half, self.res)
        return [((a - self.c0 + 0.5) * self.z, (self.n - 1 - b - self.r0 + 0.5) * self.z) for a, b in zip(i, j)]


def _line(d, pts, fill, w=2):
    if len(pts) > 1:
        d.line(pts, fill=fill, width=w)


def _dots(d, pts, fill, r=3, outline=None):
    for x, y in pts:
        d.ellipse([x - r, y - r, x + r, y + r], fill=fill, outline=outline)


def _extent(a):
    g = a["gen"]
    xs = [g["apex_low"][0], g["apex_high"][0]]
    ys = [g["apex_low"][1], g["apex_high"][1]]
    cx = (xs[0] + xs[1]) / 2 * 1000
    cy = (ys[0] + ys[1]) / 2 * 1000
    return (cx - 21, cx + 21), (cy - 11, cy + 9)


def make_images(world, a, gi, gate, hull, out, side):
    from PIL import Image, ImageDraw
    ch, bch = a["chart"], a["budget_chart"]
    xr, yr = _extent(a)
    g, ver, vb = a["gen"], a["ver"], a["vb"]
    S = a["samples"]
    files = []

    # (a) original and budget texture, no overlay, same framing
    v = View(ch, xr, yr, 4)
    A = v.crop(ch["rgb"])
    vb_ = View(bch, xr, yr, 4)
    B = vb_.crop(bch["rgb"])
    im = Image.new("RGB", (A.width * 2 + 12, A.height), (30, 30, 30))
    im.paste(A, (0, 0))
    im.paste(B, (A.width + 12, 0))
    d = ImageDraw.Draw(im)
    d.text((6, 4), "ORIGINAL Meshy source texture (appearance authority)", fill=(255, 255, 0))
    d.text((A.width + 18, 4), "BUDGET 700b5dcf texture (destination topology only)", fill=(255, 255, 0))
    p = out / f"eye-{side}-a-original-vs-budget.png"
    im.save(p)
    files.append(p.name)

    # (b) landmarks on the original
    v = View(ch, xr, yr, 8)
    im = v.crop(ch["rgb"])
    d = ImageDraw.Draw(im)
    for nm in ("upper", "lower"):
        fit = g[nm]
        P = v.px(np.stack([fit["x"], fit["y"]], 1))
        for (x, y), u, b_, r_ in zip(P, fit["used"], fit["bridged"], fit["rejected"]):
            col = (255, 255, 255) if u else ((255, 0, 255) if b_ else (0, 255, 255))
            d.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=col)
    d.text((6, 4), "landmarks: white=used, magenta=bridged (lid edge not visible), cyan=dropped detail", fill=(255, 255, 0))
    p = out / f"eye-{side}-b-landmarks.png"
    im.save(p)
    files.append(p.name)

    # (c) smooth curves + canthi
    im = v.crop(ch["rgb"])
    d = ImageDraw.Draw(im)
    _line(d, v.px(S["upper_dense"]["xy"]), (255, 40, 40), 2)
    _line(d, v.px(S["lower_dense"]["xy"]), (40, 255, 40), 2)
    _dots(d, v.px(S["upper"]["xy"]), (255, 255, 0), 3)
    _dots(d, v.px(S["lower"]["xy"]), (255, 255, 0), 3)
    _dots(d, v.px([g["apex_low"], g["apex_high"]]), (0, 200, 255), 7, (0, 0, 0))
    d.text((6, 4), "upper=red lower=green (33 samples yellow) canthi=cyan", fill=(255, 255, 0))
    p = out / f"eye-{side}-c-curves.png"
    im.save(p)
    files.append(p.name)

    # (d) high contrast class map, verifier boundary vs curve, ~8x
    pal = np.array([[110, 110, 110], [255, 255, 160], [0, 150, 255], [60, 0, 90], [220, 110, 0]], np.uint8)
    cm = pal[ver["cls"]].astype(np.float32)
    cm[ver["pupil"]] = cm[ver["pupil"]] * 0.4 + np.array([255, 0, 255]) * 0.6
    cm[~ch["valid"]] = 0
    im = v.crop(cm)
    d = ImageDraw.Draw(im)
    _line(d, v.px(vb["contour"]), (255, 255, 255), 1)
    _line(d, v.px(vb["upper"]), (255, 255, 255), 2)
    _line(d, v.px(vb["lower"]), (255, 255, 255), 2)
    _line(d, v.px(S["upper_dense"]["xy"]), (255, 0, 0), 1)
    _line(d, v.px(S["lower_dense"]["xy"]), (0, 255, 0), 1)
    _dots(d, v.px([vb["tip_low"], vb["tip_high"]]), None, 6, (255, 255, 255))
    _dots(d, v.px([g["apex_low"], g["apex_high"]]), None, 4, (0, 0, 0))
    d.text((6, 4), "verifier HSV k-means classes (skin grey, sclera yellow, iris blue, black purple, edge orange, pupil magenta)", fill=(255, 255, 255))
    d.text((6, 18), "WHITE = verifier boundary   RED/GREEN = generator curve   white circle = verifier apex  black circle = generator apex", fill=(255, 255, 255))
    p = out / f"eye-{side}-d-highcontrast-verifier.png"
    im.save(p)
    files.append(p.name)

    # (e) per-sample error and curvature profile
    m = gate["metrics"]
    W, H = 1000, 760
    pl = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(pl)

    def panel(y0, h, title, series, ymin, ymax, hlines=()):
        d.rectangle([60, y0, W - 20, y0 + h], outline=(0, 0, 0))
        d.text((64, y0 + 3), title, fill=(0, 0, 0))
        for v_, col, lab in hlines:
            yy = y0 + h - (v_ - ymin) / (ymax - ymin) * h
            d.line([60, yy, W - 20, yy], fill=col)
            d.text((W - 150, yy - 11), lab, fill=col)
        for ser, col in series:
            n_ = len(ser)
            pts = [(60 + (W - 80) * i / max(n_ - 1, 1), y0 + h - (np.clip(val, ymin, ymax) - ymin) / (ymax - ymin) * h) for i, val in enumerate(ser)]
            d.line(pts, fill=col, width=2)
            _dots(d, pts, col, 2)
        d.text((8, y0 + h - 12), f"{ymin:g}", fill=(0, 0, 0))
        d.text((8, y0), f"{ymax:g}", fill=(0, 0, 0))

    bu, bl = m["boundary"]["upper"], m["boundary"]["lower"]
    T = Q.THRESHOLDS
    panel(10, 220, "boundary error mm per sample, low-x -> high-x (red upper, green lower); the red plateau is the BRIDGED span (no visible edge, judged vs 1.5 mm)", [(bu["per_sample_mm"], (220, 0, 0)), (bl["per_sample_mm"], (0, 150, 0))], 0, 1.6,
          [(T["boundary_median_mm"], (0, 0, 255), "median limit"), (T["boundary_max_mm"], (255, 0, 255), "max limit")])
    cu, cl = m["curvature"]["upper"], m["curvature"]["lower"]
    panel(250, 220, "signed turning angle deg per DENSE sample (concavity visible as sign changes)", [(cu["signed_turn_deg"], (220, 0, 0)), (cl["signed_turn_deg"], (0, 150, 0))], -60, 60,
          [(T["turn_deg_max"], (0, 0, 255), "+limit"), (-T["turn_deg_max"], (0, 0, 255), "-limit"), (0, (150, 150, 150), "0")])
    sc = (np.asarray(m["boundary"]["upper"]["per_sample_texel"]), np.asarray(m["boundary"]["lower"]["per_sample_texel"]))
    panel(490, 220, "boundary error in TEXELS per sample", [(sc[0], (220, 0, 0)), (sc[1], (0, 150, 0))], 0, 3.2, [(1.0, (150, 150, 150), "1 texel")])
    p = out / f"eye-{side}-e-error-and-curvature.png"
    pl.save(p)
    files.append(p.name)

    # (f) old failed hull vs corrected
    im = v.crop(ch["rgb"])
    d = ImageDraw.Draw(im)
    for k in ("upper", "lower"):
        _line(d, v.px(hull["curves"][k]), (255, 150, 0), 3)
        _dots(d, v.px(hull["curves"][k]), (255, 150, 0), 3)
    _line(d, v.px(S["upper_dense"]["xy"]), (255, 0, 0), 2)
    _line(d, v.px(S["lower_dense"]["xy"]), (0, 255, 0), 2)
    d.text((6, 4), "ORANGE = old failed hull contour (bc8e385a)   RED/GREEN = corrected (original-source measured)", fill=(255, 255, 0))
    p = out / f"eye-{side}-f-old-hull-vs-corrected.png"
    im.save(p)
    files.append(p.name)
    return files


# --------------------------------------------------------------------- main

def run(out_root, source=SOURCE, target=TARGET):
    world = E.load_world(source, SOURCE_SHA, target, TARGET_SHA, PARAMS, REGISTRATION, OLD_OVERLAY)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(out_root) / f"eye-boundary-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    report = dict(schema=E.SCHEMA, created_utc=stamp, tool="tools/relay_eye_boundary.py", thresholds=Q.THRESHOLDS,
                  inputs=dict(source=str(source), source_sha256=SOURCE_SHA, target=str(target), target_sha256=TARGET_SHA,
                              parameters=str(PARAMS), parameters_sha256=world["params_sha256"],
                              registration=str(REGISTRATION), registration_sha256=world["registration_sha256"],
                              old_overlay=str(OLD_OVERLAY), old_overlay_sha256=world["old_overlay_sha256"],
                              source_base_color_sha256=world["src"]["material_roles"]["base_color"],
                              target_base_color_sha256=world["tgt"]["material_roles"]["base_color"],
                              target_to_source_scale=world["scale"],
                              modules_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in (
                                  "factory/dcc/relay_eye_boundary.py", "factory/qa/eye_boundary.py", "tools/relay_eye_boundary.py")},
                              units="source millimetres unless stated (budget model is 1/%.4f larger)" % world["scale"]),
                  eyes={})
    overlay = dict(schema=E.OVERLAY_SCHEMA, eyes={}, source_eyes={}, old_hull={})
    analyses, ok_all = {}, True
    for side in ("left", "right"):
        a = E.analyze_eye(world, side)
        analyses[side] = a
        gi = E.gate_inputs(a)
        corr_sets = {}
        for k in ("upper", "lower", "upper_dense", "lower_dense", "landmarks_upper", "landmarks_lower", "canthi"):
            b = a["samples"][k]["bud"]
            corr_sets[k] = dict(residual_mm=b["residual_mm"], normal_cos=b["normal_cos"], normal_cos_face=b["normal_cos_face"], layer_gap_mm=b["layer_gap_mm"])
        corr_all = {kk: np.concatenate([corr_sets[k][kk] for k in corr_sets]) for kk in corr_sets["upper"]}
        gate = Q.eye_problems(gi["curves"], gi["dense"], gi["ver"], gi["gen_tips"], gi["ver_tips"], gi["half"], gi["res"],
                              corr=corr_all, texel_mm=gi["texel_mm"], bridged_x=gi["bridged_x"], gen_prov=gi["gen_prov"],
                              ver_prov=gi["ver_prov"], gen_classmap=gi["gen_classmap"], ver_classmap=gi["ver_classmap"])
        # per-curve correspondence problems with sample numbering of that curve
        corr_by_set = {k: Q.check_correspondence(v) for k, v in corr_sets.items()}
        gate["correspondence_by_set"] = {k: dict(problems=v[0], metrics=v[1]) for k, v in corr_by_set.items()}
        # must-fail control: the preserved old hull contour through the SAME gates
        hull = E.old_hull_curves(world, a["frames"], side)
        ctrl = Q.eye_problems(hull["curves"], hull["dense"], gi["ver"], hull["gen_tips"], gi["ver_tips"], gi["half"], gi["res"], texel_mm=gi["texel_mm"])
        ok = not gate["problems"]
        ok_all &= ok
        bud, src = E.eye_overlay(world, a)
        overlay["eyes"][side], overlay["source_eyes"][side] = bud, src
        overlay["old_hull"][side] = dict(upper=hull["world_points"]["upper"], lower=hull["world_points"]["lower"])
        rev = E.inner_to_outer(a["frames"])
        order = lambda n: np.arange(n)[::-1] if rev else np.arange(n)   # noqa: E731
        recs = {k: E.sample_records(a, k, order(len(a["samples"][k]["xy"]))) for k in a["samples"]}
        # boundary error attached to the 33 samples (low-x -> high-x order in the metrics; re-ordered here)
        for kind in ("upper", "lower"):
            mm_all = np.asarray(gate["metrics"]["boundary"][kind]["per_sample_mm"])
            mm = mm_all[order(len(mm_all))]
            tx = np.asarray(gate["metrics"]["boundary"][kind]["per_sample_texel"])[order(len(mm_all))]
            for r_, e_, t_ in zip(recs[kind], mm, tx):
                r_["boundary_error_mm"] = round(float(e_), 4)
                r_["boundary_error_texel"] = round(float(t_), 3)
        g = a["gen"]
        images = make_images(world, a, gi, gate, hull, out, side)
        report["eyes"][side] = dict(
            status="PASS" if ok else "FAIL", problems=gate["problems"], metrics=gate["metrics"],
            correspondence_by_set=gate["correspondence_by_set"],
            must_fail_control_old_hull=dict(problems=ctrl["problems"], failed_gate_count=len(ctrl["problems"]),
                                            correctly_rejected=bool(ctrl["problems"]), metrics_summary=dict(
                                                upper_interior_pct=100 * ctrl["metrics"]["interior"]["upper"]["interior_length_fraction"],
                                                lower_interior_pct=100 * ctrl["metrics"]["interior"]["lower"]["interior_length_fraction"],
                                                canthus_errors_mm=ctrl["metrics"]["canthi"],
                                                hausdorff_mm=ctrl["metrics"]["hausdorff"],
                                                enclosure=ctrl["metrics"]["enclosure"])),
            uv_chart=a["uv_report"], frames=dict(center_budget=a["frames"]["center_t"], center_source=a["frames"]["center_s"],
                                                 inner_is_high_x=rev),
            classifier=dict(method=E.GEN_PROV, seeds=g["seg"]["lab_seeds"], seed_counts=g["seg"]["seed_counts"],
                            fit_sigma_mm=E.FIT_SIGMA_MM, canthus_fit_thickness_mm=E.CANTHUS_FIT_MM),
            verifier=dict(method=E.VER_PROV, centroids=a["ver"]["centroids"], cluster_names=a["ver"]["cluster_names"],
                          counts=a["ver"]["counts"], tip_low=a["vb"]["tip_low"], tip_high=a["vb"]["tip_high"]),
            canthi_local_m=dict(generator_low_x=g["apex_low"], generator_high_x=g["apex_high"], verifier_low_x=a["vb"]["tip_low"],
                                verifier_high_x=a["vb"]["tip_high"]),
            bridged_x_intervals_m=gi["bridged_x"], bridged_fraction_of_upper=gate["metrics"]["bridged_fraction"],
            landmarks=dict(upper=[dict(x=float(x), y=float(y), used=bool(u), bridged=bool(b), dropped=bool(r))
                                  for x, y, u, b, r in zip(g["upper"]["x"], g["upper"]["y"], g["upper"]["used"], g["upper"]["bridged"], g["upper"]["rejected"])][::10],
                           lower=[dict(x=float(x), y=float(y), used=bool(u), bridged=bool(b), dropped=bool(r))
                                  for x, y, u, b, r in zip(g["lower"]["x"], g["lower"]["y"], g["lower"]["used"], g["lower"]["bridged"], g["lower"]["rejected"])][::10]),
            samples=recs, images=images)
    # mirrored / borrowed side gate across the two eyes
    prov = {s: dict(side=s, source_triangles=[int(t) for t in analyses[s]["samples"]["upper"]["src"]["tri"]] +
                    [int(t) for t in analyses[s]["samples"]["lower"]["src"]["tri"]]) for s in analyses}
    mirror = Q.check_not_borrowed(analyses["left"]["samples"]["upper"]["xy"] * 1.0, analyses["right"]["samples"]["upper"]["xy"] * 1.0, prov["left"], prov["right"])
    mirror_dev = {}
    for kind in ("upper", "lower"):
        L, R = analyses["left"]["samples"][kind]["xy"], analyses["right"]["samples"][kind]["xy"]
        Lc = (L - L.mean(0)) * 1000
        Rm = (R - R.mean(0)) * 1000 * np.array([-1.0, 1.0])
        # inner->outer matching: mirrored right runs the opposite way along x
        mirror_dev[kind] = dict(max_mm=float(np.abs(Lc - Rm[::-1]).max()) if Lc.shape == Rm.shape else None,
                                rms_mm=float(np.sqrt(np.mean((Lc - Rm[::-1]) ** 2))))
    report["symmetry_soft_diagnostic"] = dict(note="soft diagnostic only; nothing is substituted or borrowed", mirrored_deviation=mirror_dev, borrowed_side_problems=mirror)
    ok_all &= not mirror
    report["status"] = "PASS" if ok_all else "FAIL"
    (out / "eye-boundary.json").write_text(json.dumps(report, default=_json_default, indent=1), "utf-8")
    (out / "eye-overlay2.json").write_text(json.dumps(overlay, default=_json_default), "utf-8")
    return out, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-root", default=str(ROOT / "builds/_work/relay-v1"))
    args = ap.parse_args(argv)
    try:
        out, report = run(args.out_root)
    except (E.EyeBoundaryRefused, FileNotFoundError) as exc:
        print("REFUSED:", exc, file=sys.stderr)
        return 2
    print(out)
    for side, e in report["eyes"].items():
        print(side, e["status"], len(e["problems"]), "problems")
        for p in e["problems"]:
            print("   ", p)
        print("   old-hull control rejected by", e["must_fail_control_old_hull"]["failed_gate_count"], "gate problems")
    print("OVERALL", report["status"])
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
