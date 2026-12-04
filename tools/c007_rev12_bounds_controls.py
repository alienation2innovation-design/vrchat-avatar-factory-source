"""c007 rev 12 W4: bounds v2 controls on the REAL zones (rev 11 zone must PASS; poke / shallow spot / uniformly too deep must FAIL).
argv: 1 = scratch dir holding field11.pkl, zone11.pkl, field12.pkl, zone12.pkl.
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_rev7_orientation import jwrite

OUT = R.ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev12"


def raw_sheet(field):
    ext = field["extended"]
    nf = int((~ext["extension_mask"]).sum())
    raw_f = ext["faces"][:nf]
    return ext["vertices"][: int(raw_f.max()) + 1], raw_f


def depths(points, faces, field):
    raw_v, raw_f = raw_sheet(field)
    d = C.zone_raw_depth(points, raw_v, raw_f, field["grid"]["values"], field["grid"])
    return C.consistent_depth_sign(points, faces, d)["depth"]


def verdict(d, wrinkle, t):
    out = C.zone_bounds_v2(d, wrinkle_p95_m=wrinkle, t_m=t)
    return {"status": "PASS" if not out["problems"] else "FAIL", "problems": out["problems"], "measurements": out["measurements"]}


def run(label, scratch, field_name, zone_name, wrinkle):
    field = pickle.load(open(f"{scratch}/{field_name}", "rb"))
    z = pickle.load(open(f"{scratch}/{zone_name}", "rb"))
    v, f, t = np.asarray(z["vertices"], float), np.asarray(z["faces"], np.int64), float(field["t_m"])
    base = depths(v, f, field)
    raw_v, raw_f = raw_sheet(field)
    q, _d, _ = D.SourceSurface(raw_v, raw_f).closest(v, k=48)
    u = q - v
    u /= np.maximum(np.linalg.norm(u, axis=1), 1e-12)[:, None]          # unit direction toward the raw surface (outward)
    interior = int(np.argsort(np.abs(base - np.median(base)))[0])        # a typical, interior vertex
    results = {"zone": verdict(base, wrinkle, t)}
    poke = v.copy(); poke[interior] = v[interior] + u[interior] * (base[interior] + 0.0005)
    results["poke_0.5mm_outside"] = {**verdict(depths(poke, f, field), wrinkle, t), "expected": "FAIL"}
    shallow = v.copy(); shallow[interior] = v[interior] + u[interior] * (base[interior] - 0.0010)
    results["shallow_spot_1.0mm"] = {**verdict(depths(shallow, f, field), wrinkle, t), "expected": "FAIL"}
    deep = v - u * 0.003
    results["uniformly_t_plus_3mm"] = {**verdict(depths(deep, f, field), wrinkle, t), "expected": "FAIL"}
    results["zone"]["expected"] = "PASS"
    for name, r in results.items():
        r["as_expected"] = r["status"] == r["expected"]
        r["measurements"] = {k: r["measurements"][k] for k in ("vertices_outside_raw_cloth", "raw_depth_min_mm", "raw_depth_p95_mm", "shallow_floor_mm", "deep_p95_limit_mm")}
    return {"label": label, "t_mm": t * 1000, "wrinkle_p95_mm": wrinkle * 1000, "results": results}


def main() -> int:
    scratch = sys.argv[1]
    doc = {"schema": "af-c007-rev12-bounds-controls/1", "rule": "W4 bounds v2: inside the raw cloth (0 outside), min raw depth >= wrinkle_p95 + 1 mm, deep p95 <= t + 1 mm",
           "zones": [run("rev 11 zone (cut at the raw hem plane)", scratch, "field11.pkl", "zone11.pkl", 0.0002506),
                     run("rev 12 zone (cut on the wall plane)", scratch, "field12.pkl", "zone12.pkl", 0.0002496)]}
    doc["all_as_expected"] = all(r["as_expected"] for z in doc["zones"] for r in z["results"].values())
    jwrite(OUT / "W4-bounds-v2-controls.json", doc)
    print(json.dumps({z["label"]: {k: (r["status"], r["as_expected"]) for k, r in z["results"].items()} for z in doc["zones"]}, indent=1), doc["all_as_expected"])
    return 0 if doc["all_as_expected"] else 1


if __name__ == "__main__":
    sys.exit(main())
