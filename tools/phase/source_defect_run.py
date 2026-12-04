"""source_defect over the whole body (Meshy-images order R2/R3): nominate local protrusions on every region's source mesh, pair each with the Meshy design image of the same place, ask judge-a whether the bump
exists in the design, and write the list.  A FAIL (bump in the mesh, absent from the design), outside the silhouette guard, is a confirmed source_defect.

    python -m tools.phase.source_defect_run --out <dir>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import prescreen_rule as PR, reference_images as RI, reference_panel as RP, source_defect as SD  # noqa: E402

B = Path(r"C:\Projects\vrchat-avatar-factory\builds\_work\base-v1")
REGIONS = [("head-face-ears", "v1-head-face-ears5"), ("neck-shoulders", "v1-ns10"), ("upper-arms-elbows", "v1-upper-arms-elbows5"), ("forearms-wrists", "v1-forearms-wrists6"), ("thighs-knees", "v1-thighs-knees9"),
           ("lower-legs-ankles-feet", "v1-lower-legs-ankles-feet7"), ("tail", "v1-tail7"), ("torso-back-pelvis", "v2-c007-blend")]
WINDOW_M = 0.06
SILHOUETTE_GUARD_MM = 5.0
DIRS = {"front": [0, -1, 0], "back": [0, 1, 0], "left": [1, 0, 0], "right": [-1, 0, 0]}
HEADER = ("You are checking a 3D source mesh against the approved Meshy DESIGN image of the same avatar. Each file is ONE image: on the LEFT the Meshy design image of a small window, on the RIGHT the clay render "
          "of the 3D mesh of the same window and view. Is there a small local bump, nub or protrusion at the CENTRE of the right image that is NOT in the left image at the same place? Colour and clay shading do not matter. "
          "Answer PASS if the centre of the right image shows nothing that the design does not also show (real anatomy such as a claw, a knuckle, a fold or an ear rim is in the design too). Answer FAIL only if the mesh has a local "
          "protrusion at the centre that the design clearly does not have; say what it is in <what>.")



def _run_blender(cmd, **kw):
    """Every Blender job registers itself in the capacity-one lock (factory/avatar/blender_lock.py) so a writer that has to wait knows what it is waiting for."""
    from factory.avatar import blender_lock as _BL
    return _BL.run_registered(cmd, label=f"{Path(__file__).stem}", **kw)

def region_source(region, it):
    p = B / region / "jobs" / it / "build" / (f"source-region-{it}.npz" if region != "torso-back-pelvis" else f"exposed-skin-source-{it}.npz")
    z = np.load(p)
    return p, z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)


def nominate(region, it):
    p, V, F = region_source(region, it)
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    bv = np.unique(u[c == 1].ravel())
    bt = cKDTree(V[bv]) if len(bv) else None
    out = []
    for cl in SD.detect(V, F):
        pts = V[cl["vertices"]]
        if bt is not None and bt.query(np.asarray(cl["centre"]))[0] < 0.014:
            continue                                           # the annulus is cut by the open edge: not a measurement
        if len(pts) >= 4:
            s = np.linalg.svd(pts - pts.mean(0), compute_uv=False)
            if s[0] / max(s[1], 1e-9) > 3.0:
                continue                                       # a ridge, not a bump
        cl["region"], cl["iteration"] = region, it
        out.append(cl)
    return p, V, F, out


def silhouette_distance_mm(view, point, cams, masks):
    m = masks[view]
    px = RI.project(point, view, cams)[0]
    x, y = int(round(px[0])), int(round(px[1]))
    d = masks[view + "_edt"][min(max(y, 0), m.shape[0] - 1), min(max(x, 0), m.shape[1] - 1)]
    return float(d) * float(cams["views"][view]["millimetres_per_pixel"])


def render_windows(items, out_dir: Path, tmp: Path):
    """One Blender Workbench process per region: a square ortho window of the source mesh around every flag."""
    by_region = {}
    for it in items:
        by_region.setdefault((it["region"], it["iteration"]), []).append(it)
    for (region, iteration), lst in by_region.items():
        p, _V, _F = region_source(region, iteration)
        views = [{"name": it["id"], "target": it["centre"], "dir": DIRS[it["plate_view"]], "dist": 1, "ortho_scale": WINDOW_M} for it in lst]
        spec = {"out": str(out_dir), "res": [420, 420], "objects": [{"npz": str(p), "name": "src", "color": [0.82, 0.8, 0.78]}], "views": views}
        sp = tmp / f"sd-{region}.json"
        sp.write_text(json.dumps(spec))
        r = _run_blender([r"C:\Tools\Blender\4.5.12\blender.exe", "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(REPO / "tools/phase/render_npz.py"), "--", str(sp)], capture_output=True, text=True)
        if "RENDERED" not in r.stdout:
            raise RuntimeError(f"render {region}: {r.stdout[-300:]} {r.stderr[-300:]}")


def chunked(judge, size=8):
    def run(names):
        out = {}
        for i in range(0, len(names), size):
            out.update(judge(names[i:i + size]))
        return out
    return run


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-flags", type=int, default=400)
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    (out / "renders").mkdir(parents=True, exist_ok=True)
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    bind = RI.binding()
    cams = bind["cameras"]
    plates = {v: Image.open(bind["plates"][v]["path"]).convert("RGB") for v in RI.VIEWS}
    masks = {}
    for v in RI.VIEWS:
        m = np.array(Image.open(RI.BLUEPRINT / f"mask-{v}-body-only.png").convert("L")) > 127
        masks[v] = m
        masks[v + "_edt"] = distance_transform_edt(m)
    items, nominated = [], {}
    for region, it in REGIONS:
        _p, _V, _F, fl = nominate(region, it)
        nominated[region] = len(fl)
        for k, c in enumerate(sorted(fl, key=lambda c: -c["height_mm"])):
            c["id"] = f"sd_{region}_{k:03d}"
            c["plate_view"] = RI.view_for_normal(c["normal"])
            c["silhouette_distance_mm"] = silhouette_distance_mm(c["plate_view"], c["centre"], cams, masks)
            items.append(c)
    items = items[:a.max_flags]
    tmp = B / "clothing-ready" / "render-tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    render_windows(items, out / "renders", tmp)
    panels = {}
    for c in items:
        design = RI.window(c["plate_view"], c["centre"], WINDOW_M, 420, cams, plates[c["plate_view"]])
        render = Image.open(out / "renders" / f"{c['id']}.png")
        pair = RP.pair_image(design, render, f"{c['id']} {c['plate_view']} h={c['height_mm']:.1f}mm", height=420)
        p = out / "pairs" / f"{c['id']}.png"
        pair.save(p)
        panels[c["id"]] = {"image": p, "render": p}
    store_p = REPO / "docs/r14/evidence/base-v1/candidate5/source-defect-panels.json"
    store = PR.load_store(store_p)
    judge = chunked(PR.claude_panel_judge(HEADER, {k: str(v["image"]) for k, v in panels.items()}, cwd=out, add_dir=out))
    rule = PR.apply_rule(panels, store, judge, candidate="source_defect:whole-body")
    PR.save_store(store_p, store)
    rows = []
    for c in items:
        r = rule["panels"][c["id"]]
        confirmed = r["verdict"] == "FAIL" and c["silhouette_distance_mm"] > SILHOUETTE_GUARD_MM
        j0 = (r.get("judgements") or [{}])[0]
        rows.append({"id": c["id"], "region": c["region"], "view": c["plate_view"], "height_mm": round(c["height_mm"], 2), "extent_mm": round(c["extent_mm"], 1), "centre_m": [round(x, 4) for x in c["centre"]],
                     "vertices": c["vertices"], "silhouette_distance_mm": round(c["silhouette_distance_mm"], 1), "judge_a": r["verdict"], "judge_a_says": str(j0.get("reason"))[:200],
                     "confirmed_source_defect": bool(confirmed), "panel": str(out / "pairs" / f"{c['id']}.png")})
    res = {"window_m": WINDOW_M, "silhouette_guard_mm": SILHOUETTE_GUARD_MM, "nominated_by_region": nominated, "judged": len(rows), "judge_fail": sum(1 for r in rows if r["judge_a"] == "FAIL"),
           "confirmed": [r for r in rows if r["confirmed_source_defect"]], "all": rows}
    (out / "source-defects.json").write_text(json.dumps(res, indent=1, default=float), "utf-8")
    print("nominated", nominated, "judged", len(rows), "judge FAIL", res["judge_fail"], "confirmed", len(res["confirmed"]))
    for r in res["confirmed"]:
        print(" ", r["id"], r["view"], r["height_mm"], "mm", r["centre_m"], r["judge_a_says"][:80])
    return 0


if __name__ == "__main__":
    sys.exit(main())
