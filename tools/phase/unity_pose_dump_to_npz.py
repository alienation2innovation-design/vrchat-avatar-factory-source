"""Per-pose bone matrices and posed body from the UNITY pose solver, in the Blender frame and the schema host-side constructions read (piece_drape_keys, garment_weight_relax, joint_correctives).

    python -m tools.phase.unity_pose_dump_to_npz <spec.json>
spec = {bones_json (AFGarment -afBoneDump), dump_dir (AFGarment -afDump, mode none: <pose>_none_body.f32, rest_none_body.f32, geometry.json with body_triangles), garment_npz (tools/phase/garment_dump.py: the bone
        order and names), template_npz (V0, F0 carried through), pose_map {name used by the constructions: Unity pose name}, out_npz}

WHY.  Correctives and a banner built against an OFFLINE approximation of 'sit' do not fit the pose the Editor (and the avatar's Humanoid solve) produces: measured on the exact candidate, the offline sit and the Unity sit
differ by 8 cm of head height and the thighs by up to 30 cm, so a banner lying correctly on the offline thighs stood 14 cm off the Unity ones.  The poses a construction is built against must be the poses the avatar is evaluated in.

Skinning matrix of bone b at a pose, Blender frame:  M_b = T^-1 (Wp_b Wr_b^-1) T,  T = the Blender -> Unity world frame map, (x, y, z) -> (-x, z, -y) (a REFLECTION: triangle winding flips with it, so the body triangles are
reversed); Wr = the bone at Unity's 'rest'.  Validated by rebuilding Unity's own skinned vertices from these matrices (median 8 mm, p90 14 mm against Unity's rest-pose mismatch of the same size)."""
import json
import sys
from pathlib import Path

import numpy as np

SOURCE_KEY, SOURCE_UNITY = "pose_source", "UNITY_SOLVER"


class OfflinePoses(Exception):
    pass


def require_unity_poses(poses, allow_offline=False, what="this construction"):
    """REGRESSION GUARD (the offline sit that did not match the Editor's): a host-side construction reads per-pose bone matrices only from the Unity pose solver unless the spec says, in so many words, that offline poses
    are intended (allow_offline_poses) - and then the report says so.  `poses` is an opened npz / dict.  Returns the source label."""
    keys = getattr(poses, "files", None) or list(poses)
    src = str(poses[SOURCE_KEY]) if SOURCE_KEY in keys else None
    if src == SOURCE_UNITY:
        return SOURCE_UNITY
    if allow_offline:
        return "OFFLINE (allowed by the spec)"
    raise OfflinePoses("%s reads poses that are not from the Unity pose solver (pose_source=%r): build them with tools.phase.unity_pose_dump_to_npz from AFGarment -afBoneDump, or set allow_offline_poses in the spec and accept that the result will not fit the Editor's poses" % (what, src))


def pose_agreement(poses_a, poses_b, bones=None) -> dict:
    """how far apart two pose sets put the SAME bones: per shared pose the median/max distance (m) between the bone ORIGINS the skinning matrices carry, about the rest origin of the first set.  Used to compare an offline pose set with the
    Unity one before trusting the first."""
    na = [str(x) for x in poses_a["bone_names"]]
    nb = [str(x) for x in poses_b["bone_names"]]
    pa = {str(n): i for i, n in enumerate(poses_a["pose_names"])}
    pb = {str(n): i for i, n in enumerate(poses_b["pose_names"])}
    shared = [n for n in na if n in nb and (bones is None or n in bones)]
    out = {}
    for pose in sorted(set(pa) & set(pb)):
        d = []
        for n in shared:
            ma, mb = poses_a["mats"][pa[pose]][na.index(n)], poses_b["mats"][pb[pose]][nb.index(n)]
            d.append(float(np.linalg.norm(ma[:3, 3] - mb[:3, 3])))
        out[pose] = {"median_m": round(float(np.median(d)), 4), "max_m": round(float(np.max(d)), 4)}
    return out


T_BLENDER_TO_UNITY = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)


def bone_matrices(bones: dict, names, pose: str) -> np.ndarray:
    """(B, 4, 4) Unity world matrices of `names`, in that order (Unity prints Matrix4x4 column-major)"""
    idx = [bones["bone_names"].index(n) for n in names]
    return np.array([np.array(bones["poses"][pose][i]).reshape(4, 4, order="F") for i in idx])


def skinning_matrices(w_pose: np.ndarray, w_rest: np.ndarray, t=T_BLENDER_TO_UNITY) -> np.ndarray:
    """per-bone skinning matrices in the Blender frame from Unity world matrices at a pose and at rest"""
    ti = np.linalg.inv(t)
    return np.array([ti @ (w_pose[i] @ np.linalg.inv(w_rest[i])) @ t for i in range(len(w_pose))])


def run(spec: dict) -> dict:
    bones = json.loads(Path(spec["bones_json"]).read_text(encoding="utf-8"))
    d = Path(spec["dump_dir"])
    g = np.load(spec["garment_npz"])
    tpl = np.load(spec["template_npz"])
    names = [str(x) for x in g["bone_names"]]
    missing = [n for n in names if n not in bones["bone_names"]]
    if missing:
        raise SystemExit("REFUSED: the Unity renderer has no bone named %s" % missing[:5])
    ti3 = np.linalg.inv(T_BLENDER_TO_UNITY)[:3, :3]
    w_rest = bone_matrices(bones, names, "rest")
    geo = json.loads((d / "geometry.json").read_text(encoding="utf-8"))
    bf = np.array(geo["body_triangles"]).reshape(-1, 3)[:, ::-1].copy()
    mats, bv, pn = [], [], []
    for name, unity in spec["pose_map"].items():
        mats.append(skinning_matrices(bone_matrices(bones, names, unity), w_rest))
        bv.append(np.fromfile(d / ("%s_none_body.f32" % unity), dtype="<f4").reshape(-1, 3).astype(float) @ ti3.T)
        pn.append(name)
    b0 = np.fromfile(d / "rest_none_body.f32", dtype="<f4").reshape(-1, 3).astype(float) @ ti3.T
    np.savez(spec["out_npz"], **{SOURCE_KEY: np.array(SOURCE_UNITY)}, mats=np.array(mats), pose_names=np.array(pn), bone_names=np.array(names), BV=np.array(bv), BF=bf, V0=tpl["V0"], F0=tpl["F0"], B0=b0)
    return {"poses": pn, "bones": len(names)}


if __name__ == "__main__":
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))))
