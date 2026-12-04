"""Feature decomposition of the approved Meshy cuff sheets, per side (host; read-only).

    python -m tools.lordz_cuff_features --measure <prefix from lordz_cuff_source_measure> --out features.json

From the outermost-surface radius field R(phi, t): the clean axial range (every azimuth covered), the mean profile m(t) and its flare, bead rings (peaks of the profile above its own low-pass: station, height, width), end rims, ovality, and any LOCALIZED feature (a gem, bezel or clasp would be a blob in the residual R - m(t)): count, azimuth, station, size, height.  Left and right are analysed independently; the report lists which features of the design card the source does NOT contain."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from scipy import ndimage as ndi


def analyse(npz_path: str) -> dict:
    z = np.load(npz_path)
    R, ts, phis = z["R"], z["ts"], z["phis"]
    dt = float(ts[1] - ts[0])
    cover = np.isfinite(R).mean(axis=0)
    full = np.nonzero(cover >= 0.995)[0]
    lo, hi = int(full[0]), int(full[-1])
    # the sawtooth rim band: stations outside it are partially covered
    Rc = np.where(np.isfinite(R), R, np.nanmean(R))[:, lo:hi + 1]
    tc = ts[lo:hi + 1]
    m = Rc.mean(0)
    low = ndi.gaussian_filter1d(m, 8e-3 / dt, mode="nearest")
    hp = m - low
    rings = []
    for i in range(2, len(hp) - 2):
        if hp[i] > 0.0003 and hp[i] >= hp[i - 1] and hp[i] > hp[i + 1]:
            half = hp[i] / 2
            a = i
            while a > 0 and hp[a] > half:
                a -= 1
            b = i
            while b < len(hp) - 1 and hp[b] > half:
                b += 1
            rings.append({"station_mm": float(tc[i] * 1000), "height_mm": float(hp[i] * 1000), "width_mm": float((tc[b] - tc[a]) * 1000), "mean_radius_mm": float(m[i] * 1000)})
    # merge peaks closer than 2 mm (triangle noise)
    merged = []
    for r in rings:
        if merged and r["station_mm"] - merged[-1]["station_mm"] < 2.0:
            if r["height_mm"] > merged[-1]["height_mm"]:
                merged[-1] = r
        else:
            merged.append(r)
    rings = [r for r in merged if r["height_mm"] >= 0.35 and r["width_mm"] >= 2.5]
    slope = np.polyfit(tc, m, 1)
    # localized features: residual after removing the axisymmetric profile and a broad azimuthal trend
    resid = Rc - m[None, :]
    resid_hp = resid - ndi.gaussian_filter(resid, (6.0, 4e-3 / dt), mode=("wrap", "nearest"))
    mask = np.abs(resid_hp) > 0.0010
    lab, n = ndi.label(mask)
    blobs = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        area_mm2 = len(ys) * (2 * np.pi * float(m[xs].mean()) / R.shape[0]) * dt * 1e6
        if area_mm2 >= 12.0:
            blobs.append({"azimuth_deg": float(np.degrees(phis[int(ys.mean())])), "station_mm": float(tc[int(xs.mean())] * 1000), "area_mm2": float(area_mm2), "peak_mm": float(np.abs(resid_hp[ys, xs]).max() * 1000)})
    ov = (Rc.max(0) - Rc.min(0))
    return {"file": npz_path, "length_source_mm": float(z["length"] * 1000), "clean_range_mm": [float(tc[0] * 1000), float(tc[-1] * 1000)], "ragged_rim_bands_mm": [float((tc[0] - ts[0]) * 1000), float((ts[-1] - tc[-1]) * 1000)],
            "mean_radius_mm": {"distal_end": float(m[:10].mean() * 1000), "middle": float(m[len(m) // 2] * 1000), "proximal_end": float(m[-10:].mean() * 1000)}, "flare_mm_per_100mm": float(slope[0] * 100 * 1000 / 1000),
            "radius_p5_p50_p95_mm": [float(np.percentile(Rc, p) * 1000) for p in (5, 50, 95)], "ovality_mm_max_over_stations": float(ov.max() * 1000), "rings": rings,
            "localized_features": blobs, "profile": {"t_mm": (tc[:: int(1e-3 / dt)] * 1000).tolist(), "mean_radius_mm": (m[:: int(1e-3 / dt)] * 1000).tolist()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = {s: analyse(f"{a.measure}-{s}.npz") for s in ("Left", "Right")}
    for s_ in ("Left", "Right"):
        res[s_]["significant_localized_features"] = [b for b in res[s_]["localized_features"] if b["peak_mm"] >= 2.5 and b["area_mm2"] >= 60.0]   # a gem, bezel or clasp stands proud by several mm over a compact footprint
    res["absent_from_source"] = [k for k in ("central_gem_or_bezel", "side_gems", "clasp") if not any(res[s_]["significant_localized_features"] for s_ in ("Left", "Right"))]
    json.dump(res, open(a.out, "w"), indent=1)
    for s in ("Left", "Right"):
        r = res[s]
        print(s, "clean", [round(x, 1) for x in r["clean_range_mm"]], "radius mm", {k: round(v, 1) for k, v in r["mean_radius_mm"].items()}, "flare/100mm", round(r["flare_mm_per_100mm"], 1), "ovality", round(r["ovality_mm_max_over_stations"], 1))
        print("  rings:", [(round(x["station_mm"], 1), round(x["height_mm"], 2), round(x["width_mm"], 1)) for x in r["rings"]])
        print("  localized undulations (noise scale, <=2.4 mm):", len(r["localized_features"]), "significant (>=2.5 mm, >=60 mm2):", len(r["significant_localized_features"]))
    print("absent from source:", res["absent_from_source"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
