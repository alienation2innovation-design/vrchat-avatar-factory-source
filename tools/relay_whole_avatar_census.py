"""WHOLE-AVATAR failure census of a carrier against the approved Meshy source (host only: numpy + scipy).

    python -m tools.relay_whole_avatar_census --candidate <glb> --label <name> --out <json>

Over EVERY face of the candidate (no scope box, no frozen zone): sampled source deviation over the declared 1.0 mm bound, spans across empty space, foreign-colour faces (the neighbourhood rule on the existing 0.1 bound),
open / non-manifold / fold-back edges, off-surface slivers.  Each observation binds the candidate and source hashes, the review camera, the semantic region, the source UV island of the nearest source triangle, the candidate
material and the affected face ids; the summary tabulates region x defect type.  The regions are rules over landmarks derived from the source (cuffs at x +-0.42, y 0.155; hem y 0.15; crotch y 0; knees y -0.40; ankles y -0.70)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.qa import face_carrier_defects as D  # noqa: E402
from factory.qa import face_preflight as PF  # noqa: E402
from tools import relay_fidelity_graft as GR  # noqa: E402
from tools import relay_fidelity_successor as SU  # noqa: E402

SEM = REPO / "docs/afgen/relay-false-green/phase5/source-semantics.json"
CUFF = np.array([0.42, 0.155, 0.0])


def region_of(p) -> list:
    """Semantic region of each point (left = +x).  Ordered rules; the first match wins."""
    p = np.asarray(p, float)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    ax = np.abs(x)
    side = np.where(x >= 0, "left", "right")
    out = np.empty(len(p), object)
    out[:] = "other"
    rules = [("head", y >= 0.74), ("neck_collar", (y >= 0.595) & (ax < 0.11)), ("shoulder_armpit", (ax >= 0.09) & (ax < 0.28) & (y >= 0.46)),
             ("wrist_cuff", np.linalg.norm(np.stack([ax, y, z], 1) - CUFF, axis=1) < 0.07), ("hand", (ax > 0.36) & (y < 0.12)), ("forearm", (ax >= 0.27) & (y >= 0.12) & (y < 0.28)),
             ("upper_arm_elbow", (ax >= 0.20) & (y >= 0.27) & (y < 0.46)), ("chest_zipper", (ax < 0.20) & (y >= 0.28)), ("waist_hem", (ax < 0.27) & (y >= 0.08) & (y < 0.28)),
             ("crotch", (ax < 0.09) & (y >= -0.14) & (y < 0.08)), ("thigh", (y >= -0.30) & (y < 0.08)), ("knee", (y >= -0.50) & (y < -0.30)), ("lower_leg", (y >= -0.68) & (y < -0.50)),
             ("ankle_cuff", (y >= -0.80) & (y < -0.68)), ("shoe_foot", y < -0.80)]
    for name, m in reversed(rules):
        out[m] = name
    return [f"{o}_{s}" if o in ("shoulder_armpit", "wrist_cuff", "hand", "forearm", "upper_arm_elbow", "thigh", "knee", "lower_leg", "ankle_cuff", "shoe_foot") else o for o, s in zip(out, side)]


CAMERA_OF = {"head": "head_face", "neck_collar": "neck_collar_front", "chest_zipper": "chest_and_zipper", "waist_hem": "waist_hem", "crotch": "crotch_front", "other": "front_full"}
for _s in ("left", "right"):
    CAMERA_OF.update({f"shoulder_armpit_{_s}": f"shoulder_armpit_{_s}", f"wrist_cuff_{_s}": f"wrist_front_{_s}", f"hand_{_s}": f"hand_{_s}", f"forearm_{_s}": f"wrist_front_{_s}", f"upper_arm_elbow_{_s}": f"elbow_{_s}",
                      f"thigh_{_s}": f"thigh_outer_{_s}", f"knee_{_s}": f"knee_{_s}", f"lower_leg_{_s}": f"lower_leg_ankle_{_s}", f"ankle_cuff_{_s}": f"lower_leg_ankle_{_s}", f"shoe_foot_{_s}": f"shoe_{_s}"})


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def census(candidate_glb, label, out_path) -> dict:
    S = SU.load_surface()
    car = GR.Carrier(candidate_glb)
    P, F = car.P.astype(np.float64), car.F.astype(np.int64)
    sem = json.loads(SEM.read_text("utf-8"))
    face_island = np.load(SEM.with_suffix(".face_island.npy"))
    cen = P[F].mean(axis=1)
    reg = np.array(region_of(cen), object)
    ids = np.arange(len(F))
    dev = PF.sampled_deviation_mm(S, P, F, ids)
    ext = (P[F].max(axis=1) - P[F].min(axis=1)).max(axis=1)
    q = D.shape_quality(P, F)
    near = S.query(cen, None, max_distance=0.05, facing_min=-2.0, chunk=150_000)
    src_tri = np.where(near["tri"] >= 0, near["tri"], 0)
    isl = face_island[src_tri]
    bake = GR.bake_corruption(S, car, ids)
    e, cnt, first, second, mid = D.edge_table(P, F)
    fn = D.face_normals(P, F)
    two = cnt == 2
    ang = np.zeros(len(cnt))
    ang[two] = np.degrees(np.arccos(np.clip((fn[first[two]] * fn[second[two]]).sum(1), -1, 1)))
    defects = {"over_bound_1mm": dev > PF.DEV_MM, "span_over_0.15m": ext > PF.MAX_EXTENT_M, "foreign_colour": bake["face_flags"], "sliver_off_surface": (q < PF.SLIVER_Q) & (dev > PF.SLIVER_DEV_MM)}
    edge_defects = {"open_edge": cnt == 1, "nonmanifold_edge": cnt > 2, "fold_edge": two & (ang > PF.FOLD_DEG)}
    face_sets = {k: set(np.nonzero(v)[0].tolist()) for k, v in defects.items()}
    for k, v in edge_defects.items():
        fs = set(first[v].tolist()) | set(second[v][second[v] >= 0].tolist())
        face_sets[k] = fs
    table = defaultdict(lambda: defaultdict(int))
    obs = []
    cand_sha, src_sha = sha_file(candidate_glb), SU.SOURCE_SHA
    islands = {r["island"]: r for r in sem["island_table_top"]}
    for dtype, fs in face_sets.items():
        by = defaultdict(list)
        for f in fs:
            by[(reg[f], int(isl[f]))].append(f)
        for (rg, il), fl in sorted(by.items(), key=lambda kv: -len(kv[1])):
            table[rg][dtype] += len(fl)
            c = cen[fl]
            row = islands.get(il)
            obs.append({"candidate_sha256": cand_sha, "source_sha256": src_sha, "camera": CAMERA_OF.get(rg, "front_full"), "region": rg, "defect": dtype, "affected_faces": len(fl),
                        "face_ids_sample": sorted(fl)[:20], "centroid": np.round(c.mean(axis=0), 4).tolist(), "bbox_lo": np.round(c.min(axis=0), 4).tolist(), "bbox_hi": np.round(c.max(axis=0), 4).tolist(),
                        "material": car.carrier.group_names[int(car.group[fl[0]])], "source_uv_island": il, "source_island_mean_rgb": row["mean_rgb"] if row else None, "source_island_faces": row["faces"] if row else None,
                        "candidate_uv": "per-triangle atlas cell (baked carrier atlas)"})
    summary = {r: dict(v) for r, v in sorted(table.items(), key=lambda kv: -sum(kv[1].values()))}
    res = {"schema": "relay-whole-avatar-census/1", "label": label, "candidate": str(candidate_glb), "candidate_sha256": cand_sha, "source_sha256": src_sha, "faces": int(len(F)),
           "totals": {k: len(v) for k, v in face_sets.items()}, "deviation_max_mm": float(dev.max()), "max_extent_m": float(ext.max()), "components": int(D.components(P, F)),
           "regions_x_defects": summary, "observations": obs[:600], "observation_count": len(obs), "regions_with_defects": sorted(summary), "source_islands": sem["islands"]}
    Path(out_path).write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"totals": res["totals"], "regions": {k: v for k, v in list(summary.items())[:25]}}, indent=1, default=float), flush=True)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    census(a.candidate, a.label, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
