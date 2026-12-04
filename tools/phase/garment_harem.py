"""v5h I7: harem trousers blockout from the bound design references (final target + concept sheet): fitted at the waist, billowing through the thigh and knee, gathered into an ankle cuff.  Same recipe as the shorts (shell over a
smoothed body proxy, clearance-map driven), with a height-dependent offset profile.  DESIGN-OPTION BLOCKOUT: PENDING_GARY_DESIGN_APPROVAL, not a production part.   python -m tools.phase.garment_harem <geom_dir> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar.eye_aperture import resolve_crossings  # noqa: E402
from tools.phase import garment_shell as GS, clearance as CL  # noqa: E402

WAIST_Z, CUFF_Z = 1.045, 0.19
PROFILE = ([1.045, 0.92, 0.82, 0.72, 0.63, 0.53, 0.44, 0.34, 0.29, 0.255, 0.23, 0.21, 0.19], [4.0, 4.0, 6.0, 12.0, 27.0, 50.0, 48.0, 55.0, 48.0, 34.0, 20.0, 15.0, 13.0])      # z (m) -> outer offset (mm) from the final-target widths (F0), pulled in over the last 10 cm into a 3 cm gathered cuff band that stays 13-15 mm proud of the ankle


def main(geom, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(geom) / "asm-v5.npz")
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    names = list(z["part_names"])
    fp = z["face_part"]
    cz = V[F][:, :, 2].mean(axis=1)
    sel = np.isin(fp, [names.index(n) for n in ("torso", "thighs", "lower-legs")]) & (cz > CUFF_Z) & (cz < WAIST_Z)
    A, Bp = np.array([-0.0016, 0.181, 0.863]), np.array([-0.0010, 0.216, 0.801])
    ax = (Bp - A) / np.linalg.norm(Bp - A)
    cen = V[F].mean(axis=1)
    t = np.clip((cen - A) @ ax, -0.2, 0.6)
    sel &= ~((np.linalg.norm(cen - (A + t[:, None] * ax), axis=1) < 0.05) & (cen[:, 1] > 0.1))
    P, Fs, _ = GS.submesh(V, F, sel)
    Pd, Fd = GS.decimate(P, Fs, 14500)
    bm = GS.boundary_mask(Fd, len(Pd))
    plane = bm & ((Pd[:, 2] > WAIST_Z - 0.006) | (Pd[:, 2] < CUFF_Z + 0.006))
    Pd[bm & (Pd[:, 2] > WAIST_Z - 0.006), 2] = WAIST_Z
    Pd[bm & (Pd[:, 2] < CUFF_Z + 0.006), 2] = CUFF_Z
    Ps = GS.taubin(Pd, Fd, 80, hold=plane)
    n = CL.vertex_normals(Ps, Fd, smooth=4)
    zz, dd = PROFILE
    d = np.interp(Ps[:, 2], zz[::-1], dd[::-1]) / 1000.0
    # the inner thighs face each other: scale the offset by how much the normal points away from the body's mid-plane so the two legs do not fold into each other
    facing_mid = -np.sign(Ps[:, 0]) * n[:, 0]                                  # > 0 where the surface looks toward the body's mid-plane (the inner thigh)
    outward = np.clip(1.0 - 1.6 * np.clip(facing_mid, 0.0, 1.0), 0.10, 1.0)
    d = d * np.where(Ps[:, 2] < 0.98, outward, 1.0)
    S = Ps + n * d[:, None]
    S, rem, rounds = resolve_crossings(S, Fd, plane.copy(), rounds=150)
    S, hist = GS.repair(S, Fd, V, F, min_clearance_mm=2.4, rounds=30)
    rep = GS.verify(S, Fd, V, F)
    rep.update({"triangles": int(len(Fd)), "waist_z_m": WAIST_Z, "ankle_cuff_z_m": CUFF_Z, "offset_profile_mm": {"z_m": PROFILE[0], "offset": PROFILE[1]}, "status": "DESIGN_OPTION_BLOCKOUT / PENDING_GARY_DESIGN_APPROVAL",
                "references": ["assets/reference/lord-beeruz/lord-z-final-target-2026-09-24.png", "assets/reference/lord-beeruz/ChatGPT Image Aug 25, 2026, 09_58_36 PM.png"], "relax_remaining_crossings": int(rem), "repair_rounds": hist})
    np.savez(out / "harem-v1.npz", V=S, F=Fd)
    (out / "harem-v1.json").write_text(json.dumps(rep, indent=1), "utf-8")
    print(json.dumps(rep)[:700])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
