"""hands-digits iteration 0 (overnight order B7): preparation only, NO build.

Binds the hand references by sha256, cuts the current candidate hands (the registered master's surface beyond the forearm-wrists wrist rings) and measures them, renders a matched
source board of both hands (front/back/side per hand + wrist close-ups) so visible defects can be named, and writes the evidence folder.

    python -m tools.hands_prep --out docs/r14/evidence/base-v1/candidate5/hands-digits/iteration-0 --scratch <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MAIN = Path("C:/Projects/vrchat-avatar-factory")
sys.path.insert(0, str(REPO))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def references():
    cands = {"approved visual anchor (design)": MAIN / "docs/r14/reference-proposals/hand-rebuild-pack-v1/00-approved-visual-anchor.png",
             "close-up modeling blueprint": MAIN / "docs/r14/reference-proposals/hand-rebuild-pack-v1/01-close-up-modeling-blueprint.png",
             "left/right modeling views": MAIN / "docs/r14/reference-proposals/hand-rebuild-pack-v1/02-left-right-modeling-views.png",
             "close-up sculpt reference": MAIN / "docs/r14/reference-proposals/hand-rebuild-pack-v1/03-close-up-sculpt-reference.png",
             "hand-rebuild-pack manifest": MAIN / "docs/r14/reference-proposals/hand-rebuild-pack-v1/manifest.json"}
    out = []
    for k, p in cands.items():
        out.append({"role": k, "path": str(p), "sha256": sha(p) if p.is_file() else None, "present": p.is_file()})
    plan_sources = json.loads((REPO / "contracts/components/lord-z/plans/hands-digits.json").read_text("utf-8"))["source_ids"]
    for sid in plan_sources:
        hits = [p for p in (MAIN / "builds").glob("**/" + Path(sid).name) if sid.split("/")[0] in str(p).replace("\\", "/")][:1] if (MAIN / "builds").is_dir() else []
        out.append({"role": "plan source_id " + sid, "path": str(hits[0]) if hits else None, "sha256": sha(hits[0]) if hits else None, "present": bool(hits)})
    return out


def hand_cut(V, F):
    from factory.avatar import segment_region as S
    prm = json.loads((REPO / "contracts/source/lord-z-forearms-wrists-parameters.json").read_text("utf-8"))["parameters"]["ring_planes"]
    rings, seeds = [], {}
    for nm in ("wrist-left", "wrist-right"):
        side = nm.split("-")[1]
        c = np.asarray(prm[nm]["centre"], float)
        n = np.asarray(prm[nm]["normal_outward"], float)                   # out of the forearm = toward the hand
        rings.append({"name": nm, "side": side, "centre": c, "normal": -n, "pin": None})   # for the hand the cut face points back to the forearm
        seeds[side] = [(c + 0.06 * n).tolist()]
    out = S.segment_cut_groups(V, F, rings, seeds)
    return out, rings


def tips(V, F, wrist_c, geo_mm=14.0):
    """Distal extremities: vertices that are the farthest from the wrist within `geo_mm` of surface distance (BFS over edges): a digit tip, a claw tip, or a spike."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    n = len(V)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    A = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = A.maximum(A.T)
    d = np.linalg.norm(V - wrist_c, axis=1)
    order = np.argsort(-d)
    taken = np.zeros(n, bool)
    found = []
    for i in order[:6000]:
        if taken[i]:
            continue
        g = dijkstra(A, indices=int(i), limit=geo_mm / 1000.0)
        near = np.isfinite(g)
        if d[i] >= d[near].max() - 1e-12:
            found.append(int(i))
        taken |= near
        if len(found) >= 14:
            break
    return found


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", required=True)
    a = ap.parse_args(argv)
    from tools.base_v1_segment_build import load_master
    from factory.avatar import neck_region as N
    from factory.avatar import torso_board as TB
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    auth, V, F = load_master()
    cut, rings = hand_cut(V, F)
    hv, hf = cut["vertices"], cut["faces"]
    comps = N.connected_components(hf) if hasattr(N, "connected_components") else None
    meas = {"source_sha256": auth["glb_sha256"], "triangles_total": int(len(hf)), "area_cm2_total": float(N.mesh_area(hv, hf) * 1e4), "loops": len(cut["loops"]), "ledger": cut["ledger"], "sides": {}}
    classify_centres = {r["name"]: r["centre"] for r in rings}
    for r in rings:
        side = r["side"]
        sel = (hv[:, 0] > 0) if side == "left" else (hv[:, 0] < 0)
        idx = np.flatnonzero(sel)
        remap = -np.ones(len(hv), np.int64)
        remap[idx] = np.arange(len(idx))
        fm = sel[hf].all(1)
        sv, sf = hv[idx], remap[hf[fm]]
        lo, hi = sv.min(0), sv.max(0)
        t = tips(sv, sf, r["centre"])
        meas["sides"][side] = {"triangles": int(len(sf)), "area_cm2": float(N.mesh_area(sv, sf) * 1e4), "bbox_mm": ((hi - lo) * 1000).round(1).tolist(), "length_from_wrist_mm": float(np.linalg.norm(sv - r["centre"], axis=1).max() * 1000),
                               "distal_extremities_found": len(t), "extremity_distances_from_wrist_mm": sorted([round(float(np.linalg.norm(sv[i] - r["centre"]) * 1000), 1) for i in t], reverse=True)}
    budget = json.loads((REPO / "contracts/components/lord-z/budget.json").read_text("utf-8"))
    meas["budget"] = {"newly_authored_pair_target": budget["identity_targets"]["hands-digits"], "source_triangles": budget["source_triangles_per_region"]["hands-digits"], "note": budget.get("hands_note")}
    # board: matched source cameras per hand
    npz = scratch / "hands-source.npz"
    np.savez(npz, V=hv, F=hf.astype(np.int32).ravel(), F_len=np.full(len(hf), 3, np.int32))
    v = TB.v
    views = []
    for side in ("left", "right"):
        pts = hv[(hv[:, 0] > 0) if side == "left" else (hv[:, 0] < 0)]
        lo, hi = pts.min(0), pts.max(0)
        cen = ((lo + hi) / 2).tolist()
        ortho = round(float((hi - lo).max()) * 1.25 + 0.04, 3)
        views += [v(f"{side}_back_of_hand", [cen[0], 6, cen[2]], cen, ortho), v(f"{side}_palm", [cen[0], -6, cen[2]], cen, ortho), v(f"{side}_side", [(6 if side == "left" else -6), cen[1], cen[2]], cen, ortho)]
    TB.render_rows(REPO, scratch / "board_work", npz, None, views, modes=("source",))
    from PIL import Image
    ims = [Image.open(scratch / "board_work" / "raw" / "source" / f"{x['name']}.png").convert("RGBA") for x in views]
    w, h = ims[0].size
    board = Image.new("RGB", (w * 3, h * 2), (90, 90, 96))
    for k, im in enumerate(ims):
        bg = Image.new("RGB", im.size, (90, 90, 96))
        bg.paste(im, mask=im.split()[3])
        board.paste(bg, ((k % 3) * w, (k // 3) * h))
    (out / "board").mkdir(exist_ok=True)
    board.save(out / "board" / "BOARD.png")
    meas["views"] = [x["name"] for x in views]
    (out / "measurements.json").write_text(json.dumps(meas, indent=1, default=float), "utf-8")
    refs = references()
    (out / "reference-mapping.json").write_text(json.dumps({"schema": "af-hands-reference-mapping/0", "status": "ITERATION_0_NO_BUILD", "source_sha256": auth["glb_sha256"], "references": refs,
                                                            "wrist_rings_from": {"path": "contracts/source/lord-z-forearms-wrists-parameters.json", "sha256": sha(REPO / "contracts/source/lord-z-forearms-wrists-parameters.json")}}, indent=1), "utf-8")
    print(json.dumps({"out": str(out), "measurements": meas, "references_present": [r["role"] for r in refs if r["present"]], "references_missing": [r["role"] for r in refs if not r["present"]]}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
