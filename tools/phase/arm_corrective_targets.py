"""Corrective TARGET generators for the shoulder (E2, authorized 2026-11-08), predicted offline on an AFArmMotion capture.  Nothing is applied to the avatar.

A target is a posed surface a driven corrective shape would aim for at a key pose; the shape itself would be exact only at its key poses and blended between them.  Two automatic generators, both
pose-space (they change nothing at rest or bind; they are NOT the rejected rest-shape relax / sculpt methods):
  dqs        dual-quaternion skinning of the same bones and weights (tools.phase.arm_weight_predict.skin_dqs)
  deltamush  the posed LBS surface smoothed inside the shoulder regions, with the rest surface's own local detail restored in the smoothed surface's frames (delta mush); outside the regions LBS is kept

    python -m tools.phase.arm_corrective_targets <capture dir> --out <dir>
writes <out>/deltamush_positions.npz (per pose, world vertices) and <out>/targets.json (zone metrics per generator, from tools.phase.arm_surface; unqualified diagnostics, the judgement is visual)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import arm_surface as AS  # noqa: E402
from tools.phase import arm_weight_predict as AW  # noqa: E402

SMOOTH_ITERS = 25


class DeltaMush:
    def __init__(self, cap, region_mask, iters=SMOOTH_ITERS):
        self.cap, self.R, self.k = cap, region_mask, iters
        self.rep, nbrs = AW._weld_adjacency(cap.rest, cap.tri)
        nw = self.rep.max() + 1
        rows, cols = [], []
        for i, ns in enumerate(nbrs):
            for j in ns:
                rows.append(i); cols.append(j)
        A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(nw, nw))
        self.Wn = sp.diags(1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        self.inside = np.zeros(nw, bool); self.inside[self.rep[region_mask]] = True
        self.first = np.array([min(s) if s else i for i, s in enumerate(nbrs)])
        rw = self._weld(cap.rest); sr = self._smooth(rw)
        self.dl = np.einsum("nij,nj->ni", self._frames(sr), rw - sr)

    def _weld(self, P):
        s = np.zeros((self.rep.max() + 1, 3)); c = np.zeros(self.rep.max() + 1)
        np.add.at(s, self.rep, P); np.add.at(c, self.rep, 1)
        return s / c[:, None]

    def _smooth(self, X):
        for _ in range(self.k):
            X = np.where(self.inside[:, None], 0.5 * X + 0.5 * (self.Wn @ X), X)
        return X

    def _frames(self, Pw):
        T = self.rep[self.cap.tri]
        fn = np.cross(Pw[T[:, 1]] - Pw[T[:, 0]], Pw[T[:, 2]] - Pw[T[:, 0]]); n = np.zeros_like(Pw)
        for k in range(3):
            np.add.at(n, T[:, k], fn)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        t = Pw[self.first] - Pw; t -= n * np.einsum("ij,ij->i", t, n)[:, None]; t /= np.maximum(np.linalg.norm(t, axis=1), 1e-12)[:, None]
        return np.stack([t, np.cross(n, t), n], axis=1)

    def __call__(self, P):
        S = self._smooth(self._weld(P))
        out = S + np.einsum("nji,nj->ni", self._frames(S), self.dl)
        return np.where(self.R[:, None], out[self.rep], P)


def run(capture, out):
    cap = AW.Capture(capture)
    reg = AW.regions(cap); R = reg["Left"] | reg["Right"]
    dm = DeltaMush(cap, R)
    poses = [p for p in cap.rows if (cap.d / "dump" / ("%s_r0_bonemats.f32" % p)).is_file() and cap.rows[p].get("family") != "gesture"]
    lbs = {p: cap.skin_fast(cap.W, p) for p in poses}
    gens = {"lbs": lbs, "dqs": {p: AW.skin_dqs(cap, cap.W, p) for p in poses}, "deltamush": {p: dm(lbs[p]) for p in poses}}
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "deltamush_positions.npz", **{p: v.astype(np.float32) for p, v in gens["deltamush"].items()})
    res = {"schema": "af-arm-corrective-targets/1", "capture": str(cap.d), "scope": "OFFLINE target prediction; nothing applied", "smooth_iters": SMOOTH_ITERS,
           "rest_bind_change_mm": {g: {k: round(float(np.linalg.norm(v[k] - lbs[k], axis=1).max()) * 1000, 3) for k in ("rest", "bind") if k in v} for g, v in gens.items()},
           "surface": {g: {s: {p: z["zones"] for p, z in AS.analyse(cap.d, 0, positions=v)["sides"][s]["poses"].items()} for s in ("Left", "Right")} for g, v in gens.items()}}
    (out / "targets.json").write_text(json.dumps(res) + chr(10), encoding="utf-8", newline=chr(10))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("capture"); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    r = run(a.capture, a.out)
    print(json.dumps(r["rest_bind_change_mm"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
