"""v5h I0: apply the nose-underside + upper-lip resculpt to the body of record's head, render the steps, measure.
python -m tools.phase.i0_nose <geom_dir> <out_dir> [--margin-mm 8|14]"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import nose_resculpt as NR, reference_images as RI, self_intersection as SI  # noqa: E402

Z_LO, Z_HI = 1.503, 1.556          # mouth line (z 1.511 from the front render) minus margin .. nose tip
X_HALF = 0.030


def plate_profile(cams):
    out = {}
    for v in ("left", "right"):
        m = binary_erosion(np.asarray(Image.open(RI.BLUEPRINT / f"mask-{v}-body-only.png").convert("L")) > 127, iterations=5)
        M = np.asarray(cams["views"][v]["camera_matrix_world"], float)
        mm = cams["views"][v]["millimetres_per_pixel"] / 1000
        for zz in np.arange(1.49, 1.58, 0.002):
            py = int(round(RI.project(np.array([[0, 0, zz]]), v, cams)[0][1]))
            xs = np.flatnonzero(m[py])
            ys = [(M @ np.array([(px - 1024) * mm, (1536 - py) * mm, 0, 1.0]))[1] for px in (xs.min(), xs.max())]
            out.setdefault(round(zz, 3), []).append(min(ys))
    z = np.array(sorted(out))
    y = np.array([np.mean(out[k]) for k in z])
    return z, y


def main(geom, out, margin_mm=8.0, groove=True, smooth=None, zfloor=1.503, leather=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z0 = np.load(Path(geom) / "asm-v5.npz")
    V, F = z0["V"].astype(float), z0["F"].reshape(-1, 3).astype(np.int64)
    cams = RI.binding()["cameras"]
    pz, py = plate_profile(cams)
    ztip_plate = pz[np.argmin(py)]
    # register at the nose tip: the plates' muzzle is 14 mm shorter than the source muzzle, which is reported, not applied
    m_mid = np.abs(V[:, 0]) < 0.003
    ztip_mesh_sel = m_mid & (V[:, 2] > 1.50) & (V[:, 2] < 1.60) & (V[:, 1] < -0.10)
    tip_y_mesh = V[ztip_mesh_sel, 1].min()
    dy = tip_y_mesh - py.min()
    mg = margin_mm / 1000.0 - 0.008
    patch = (V[:, 2] > Z_LO - mg) & (V[:, 2] < Z_HI) & (np.abs(V[:, 0]) < (X_HALF + mg + (0.012 if leather else 0.0))) & (V[:, 1] < -0.115)
    ax = np.abs(V[:, 0])
    full, zero = (0.006, 0.014) if margin_mm <= 8 else (0.009, 0.018)                                  # the bulb is ~14 mm wide: the profile is imposed over |x| <= 8 mm and fades C1 to nothing at 15 mm
    zt = np.clip((V[:, 2] - zfloor) / 0.012, 0.0, 1.0)
    zt = zt * zt * (3 - 2 * zt)                                # the mouth line below the patch is protected: the profile fades in over 12 mm above zfloor
    taper = zt * np.where(ax <= full, 1.0, np.where(ax >= zero, 0.0, 0.5 * (1 + np.cos(np.pi * (ax - full) / (zero - full)))))
    if leather:
        # v5i J1: the displacement is imposed over the DESIGN's leather outline (measured on the textured source render: an inverted triangle 42 mm wide at z 1.5455, apex 6 mm wide at z 1.5225, then the philtrum stem) grown by 10 mm
        hw = np.interp(V[:, 2], [1.5225, 1.5455, 1.56], [0.004, 0.021, 0.021])
        zt2 = np.clip((V[:, 2] - 1.503) / 0.009, 0.0, 1.0)
        zt2 = zt2 * zt2 * (3 - 2 * zt2)
        taper = zt2 * np.where(ax <= hw, 1.0, np.where(ax >= hw + 0.010, 0.0, 0.5 * (1 + np.cos(np.pi * (ax - hw) / 0.010))))
        zero = 0.031
    mid = patch & (ax < zero) & (V[:, 2] < 1.5535)
    target_mid = np.interp(V[:, 2], pz, py) + dy
    ms = m_mid & (V[:, 2] > Z_LO - 0.004) & (V[:, 2] < Z_HI) & (V[:, 1] < -0.115)
    o = np.argsort(V[ms, 2])
    zc, yc = V[ms, 2][o], V[ms, 1][o]
    cur_mid = np.interp(V[:, 2], zc, yc)                         # the current midline profile: the whole row moves by (target - current) so the surface keeps its own cross-section
    target = V[:, 1] + (target_mid - cur_mid)
    tip_z_target = pz[np.argmin(py)]
    # groove half-widths from the front plate: the dark hourglass notch under the nose
    gw = lambda zz: np.interp(zz, [1.50, 1.51, 1.52, 1.53, 1.54], [0.0035, 0.0030, 0.0025, 0.0030, 0.0040])
    V2, rep = NR.resculpt(V, F, patch, mid, target, taper=taper, smooth_iters=(smooth if smooth is not None else (0 if margin_mm <= 8 else 8)), margin_m=margin_mm / 1000.0, groove_depth_m=0.001 if groove else 0.0, groove_halfwidth_fn=gw)
    # (a) profile deviation of the midline to the tip-registered plate profile, nose..lip span
    sel = mid & (ax < 0.003) & (V2[:, 2] > 1.505) & (V2[:, 2] < 1.548)
    dev = np.abs(V2[sel, 1] - (target_mid[sel])) * 1000
    # (b) positive protrusion above the fitted surface
    h = NR.membrane_height_mm(V2, F, patch)
    h0 = NR.membrane_height_mm(V, F, patch)
    cross = int(SI.census(V2, F)["crossing_pairs"])
    rep.update({"margin_mm": margin_mm, "plate_tip_y_m": float(py.min()), "mesh_tip_y_m": float(tip_y_mesh), "registration_dy_mm": float(dy * 1000), "plate_tip_z_m": float(tip_z_target),
                "a_profile_dev_mm": {"p95": float(np.percentile(dev, 95)), "max": float(dev.max()), "n": int(sel.sum())}, "b_positive_protrusion_mm": {"before": float(h0.max()), "after": float(h.max())}, "self_crossings": cross})
    np.savez(out / "asm-v5.npz", V=V2, F=F, face_part=z0["face_part"], part_names=z0["part_names"])
    (out / "i0.json").write_text(json.dumps(rep, indent=1), "utf-8")
    print(json.dumps(rep))
    return V2


if __name__ == "__main__":
    mg = float(sys.argv[sys.argv.index("--margin-mm") + 1]) if "--margin-mm" in sys.argv else 8.0
    sm = int(sys.argv[sys.argv.index("--smooth") + 1]) if "--smooth" in sys.argv else None
    zf = float(sys.argv[sys.argv.index("--zfloor") + 1]) if "--zfloor" in sys.argv else 1.503
    main(sys.argv[1], sys.argv[2], mg, groove="--no-groove" not in sys.argv, smooth=sm, zfloor=zf, leather="--leather" in sys.argv)
