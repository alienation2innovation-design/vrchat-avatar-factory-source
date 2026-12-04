"""Clothing-ready assembly stage (long order phases 5-6): UVs, bakes, face objects, .blend/.glb, board, manifest.

    python -m tools.phase.asm_v5_build --geom <dir with asm-v5.npz + asm-v5-geometry.json> --iteration asm-v5

Reads the welded, smoothed body of tools.phase.clothing_geometry, computes the seam set (tools.phase.uv_seams), writes the hash-bound plan, runs the ONE Blender writer
(blender_scripts/authoring/clothing_ready_package.py) through factory.avatar.writer_progress inside the Blender WriterLease, measures UV stretch/islands from the saved UVs, and renders the board.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory import source_authority  # noqa: E402
from factory.avatar import assembly_join as AJ, build_order, torso_board as TB  # noqa: E402
from tools import base_v1_assembly_build as AB  # noqa: E402
from tools.phase import uv_seams as US  # noqa: E402
from tools.phase.clothing_geometry import PARTS, B  # noqa: E402

CR = B / "clothing-ready"
FACE = CR / "face"
GARMENT_MASK_MM = AB.GARMENT_MASK_MM
BAKE = dict(AB.BAKE, ao_resolution=2048, ao_samples=32)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def uv_quality(base_png: str, V, F):
    """Island count, per-face stretch (singular-value ratio of the UV->3D map) and the density spread, from the saved UVs."""
    z = np.load(base_png + "-uv.npz")
    UV, FL = z["UV"].astype(float), z["F_len"]
    n = len(FL)
    uv = UV.reshape(n, 3, 2)
    tri = V[F]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    u1, u2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    # orthonormal frame in the triangle
    l1 = np.linalg.norm(e1, axis=1)
    x = e1 / np.maximum(l1, 1e-18)[:, None]
    nrm = np.cross(e1, e2)
    y = np.cross(nrm, x)
    y /= np.maximum(np.linalg.norm(y, axis=1), 1e-18)[:, None]
    p1 = np.stack([l1, np.zeros(n)], 1)
    p2 = np.stack([(e2 * x).sum(1), (e2 * y).sum(1)], 1)
    # J maps 3D (in-plane) -> UV: [u1 u2] = J [p1 p2]
    P = np.stack([p1, p2], 2)
    U = np.stack([u1, u2], 2)
    det = P[:, 0, 0] * P[:, 1, 1] - P[:, 0, 1] * P[:, 1, 0]
    ok = np.abs(det) > 1e-18
    Pinv = np.zeros_like(P)
    Pinv[ok, 0, 0] = P[ok, 1, 1] / det[ok]
    Pinv[ok, 1, 1] = P[ok, 0, 0] / det[ok]
    Pinv[ok, 0, 1] = -P[ok, 0, 1] / det[ok]
    Pinv[ok, 1, 0] = -P[ok, 1, 0] / det[ok]
    J = U @ Pinv
    s = np.linalg.svd(J, compute_uv=False)
    ratio = s[:, 0] / np.maximum(s[:, 1], 1e-18)
    ratio = ratio[ok]
    # islands: faces joined across edges whose two UV endpoints coincide
    key = {}
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for fi in range(n):
        for k in range(3):
            a, b = int(F[fi, k]), int(F[fi, (k + 1) % 3])
            ua, ub = tuple(np.round(uv[fi, k], 6)), tuple(np.round(uv[fi, (k + 1) % 3], 6))
            kk = (min(a, b), max(a, b), min(ua, ub), max(ua, ub))
            if kk in key:
                ra, rb = find(fi), find(key[kk])
                if ra != rb:
                    parent[ra] = rb
            else:
                key[kk] = fi
    roots = {find(i) for i in range(n)}
    # overlap: rasterise at 1024 and count texels covered by more than one island
    from PIL import Image, ImageDraw
    R = 1024
    cover = np.zeros((R, R), np.int16)
    isl = {}
    for fi in range(n):
        isl.setdefault(find(fi), []).append(fi)
    for r_, fl in isl.items():
        im = Image.new("L", (R, R), 0)
        dr = ImageDraw.Draw(im)
        for fi in fl:
            dr.polygon([(float(u) * (R - 1), (1.0 - float(v)) * (R - 1)) for u, v in uv[fi]], fill=255)
        cover += (np.array(im) > 0).astype(np.int16)
    return {"islands": len(roots), "stretch_ratio_max": float(ratio.max()), "stretch_ratio_p95": float(np.percentile(ratio, 95)), "stretch_ratio_median": float(np.median(ratio)),
            "faces_with_stretch_over_4": int((ratio > 4).sum()), "overlap_texels_at_1024": int((cover > 1).sum()), "covered_texels_at_1024": int((cover > 0).sum())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", required=True)
    ap.add_argument("--iteration", default="asm-v5")
    ap.add_argument("--face-dir", default=None, help="directory with the five face-object npz (default: the first fit)")
    a = ap.parse_args(argv)
    it = a.iteration
    t0 = time.time()
    geom = Path(a.geom)
    z = np.load(geom / "asm-v5.npz")
    V, F, fp = z["V"].astype(float), z["F"].astype(np.int64), z["face_part"]
    names = [str(n) for n in z["part_names"]]
    grep = json.loads((geom / "asm-v5-geometry.json").read_text("utf-8"))
    jd = B / "assembly" / "jobs" / it
    jd.mkdir(parents=True, exist_ok=True)
    out_dir = CR / it
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"lord-z-base-body-{it}.blend"
    glb = out_dir / f"lord-z-base-body-{it}.glb"
    ev = REPO / "docs/r14/evidence/base-v1/candidate5/assembly/clothing-ready" / it
    ev.mkdir(parents=True, exist_ok=True)
    authority = source_authority.resolve("lord-z", repo_root=REPO)
    region_parts = [AB.part_record(n, r, i) for n, (r, i) in PARTS.items()]
    # ---- seams + plan ----------------------------------------------------------------------------------------------------------------------------------------------------
    seams, seam_rep = US.part_seams(V, F, fp, names)
    seam_npz = jd / f"seams-{it}.npz"
    np.savez(seam_npz, edges=seams)
    plan = jd / f"plan-{it}.npz"
    np.savez(plan, V=V.astype(np.float32), F=F.astype(np.int32).ravel(), F_len=np.full(len(F), 3, np.int32), face_part=fp.astype(np.int16), part_names=np.asarray(names))
    # ---- the bake source: the region sources + the whole-torso bake source + the hands as copies of themselves (they bake neutral) -----------------------------------------------------
    hand_faces = np.isin(fp, [names.index(n) for n in names if n.startswith("hand")])
    hv = np.unique(F[hand_faces])
    remap = -np.ones(len(V), np.int64)
    remap[hv] = np.arange(len(hv))
    hands_npz = jd / f"hands-copy-{it}.npz"
    np.savez(hands_npz, V=V[hv].astype(np.float32), F=remap[F[hand_faces]].astype(np.int32).ravel())
    tor = PARTS["torso"][1]
    bake_paths = [B / "torso-back-pelvis" / "jobs" / tor / "build" / f"exposed-skin-bake-source-{tor}.npz"] + [Path(p["source_region_path"]) for p in region_parts if p["name"] != "torso"] + [hands_npz]
    body_source = jd / f"body-source-{it}.npz"
    n_bake = AB.union_npz(bake_paths, body_source)
    view_source = jd / f"view-source-{it}.npz"
    AB.union_npz([Path(p["source_region_path"]) for p in region_parts], view_source)
    # ---- the face objects ---------------------------------------------------------------------------------------------------------------------------------------------------
    face_defs = [("LeftEye", "LeftEye", [0.1, 0.3, 0.8]), ("RightEye", "RightEye", [0.1, 0.3, 0.8]), ("TeethUpper", "Beeruz_TeethUpper", [1, 1, 1]), ("TeethLower", "Beeruz_TeethLower", [1, 1, 1]), ("Tongue", "Beeruz_Tongue", [0.9, 0.3, 0.4])]
    fdir = Path(a.face_dir) if a.face_dir else FACE
    face_objs = [{"name": n, "npz": str(fdir / f"{src}.npz"), "color": c, "source": f"LB-FACE1 {src} (builds/_work/lord-beeruz/0.4.0-pc-face), rigid fit + uniform scale, pending Gary"} for n, src, c in face_defs]
    eyes = np.vstack([np.load(fdir / "LeftEye.npz")["V"], np.load(fdir / "RightEye.npz")["V"]])
    head_anchor = eyes.mean(axis=0).tolist()
    # ---- writer ----------------------------------------------------------------------------------------------------------------------------------------------------------------
    from tools.base_v1_segment_build import pinned_blender
    bake = dict(BAKE, source_skin_npz=str(body_source), source_skin_sha256=sha(body_source))
    wspec = {"out": str(out), "glb": str(glb), "plan_npz": str(plan), "plan_sha256": sha(plan), "seam_npz": str(seam_npz), "progress_dir": str(jd / "progress"), "task_id": "r15-final-assembly",
             "source_sha256": authority["glb_sha256"], "status_label": "DIAGNOSTIC_NOT_PROMOTABLE_CLOTHING_READY_CANDIDATE",
             "not_label": "CLOTHING-READY candidate on the Gary-accepted base body (chronicle seq 302, 304): reused hands and LB-FACE1 face objects pending Gary's look; not promoted", "bake": bake, "face_objects": face_objs, "head_anchor": head_anchor}
    wspec_p = jd / f"writer-spec-{it}.json"
    wspec_p.write_text(json.dumps(wspec, indent=1), "utf-8")
    runner = jd / f"writer-runner-{it}.py"
    runner.write_text("import subprocess,sys\nsys.exit(subprocess.run([%r,'-b','--factory-startup','--python-exit-code','1','--python',%r,'--',%r]).returncode)\n"
                      % (TB.pinned_blender(REPO), str(REPO / "blender_scripts/authoring/clothing_ready_package.py"), str(wspec_p)))
    pipe = json.loads((REPO / "contracts/pipeline/lord-z-components.json").read_text("utf-8"))
    deps = next(t["depends_on"] for t in pipe["tasks"] if t["task_id"] == "r15-final-assembly")
    launch = {"profile": "assembly", "task_id": "r15-final-assembly", "source_sha256": authority["glb_sha256"], "sources": [{"role": "assembly_source", "path": str(authority["glb_path"]), "sha256": authority["glb_sha256"]}],
              "metrics": {"assembly": True}, "parts": [{k: p[k] for k in ("name", "export_path", "export_sha256", "candidate_sha256", "label")} for p in region_parts], "pin_tasks": deps,
              "diagnostic": True, "label": "DIAGNOSTIC", "diagnostic_problems": []}
    from factory.avatar import writer_progress as WP
    run_spec = {"repo_root": str(REPO), "product": "lord-z", "candidate_name": f"base body {it} (clothing-ready candidate, not promoted)", "writer_cmd": [sys.executable, str(runner)], "progress_dir": str(jd / "progress"),
                "input_path": str(authority["glb_path"]), "stage": "base_v1_assembly", "operation": f"assembly-{it}", "output_path": str(out), "log_path": str(jd / f"writer-{it}.log"), "max_gap_s": 900.0, "start_grace_s": 600.0,
                "enforce": True, "launch": launch, "preamble": WP.gate_lines([], ok_row="joins")}
    run_p = jd / f"run-{it}.json"
    run_p.write_text(json.dumps(run_spec, indent=1, default=str))
    from factory.supervisor.lease import WriterLease
    with WriterLease(REPO, holder=f"clothing-ready:{it}"):
        r = subprocess.run([sys.executable, "-m", "factory.avatar.writer_progress", "run", "--spec", str(run_p)], cwd=str(REPO))
    if r.returncode != 0 or not out.is_file():
        raise SystemExit(f"clothing-ready writer failed (exit {r.returncode}); see {jd / f'writer-{it}.log'}")
    rep = json.loads(Path(str(out) + ".report.json").read_text("utf-8"))
    base = str(out)[:-len(".blend")]
    uvq = uv_quality(base, V, F)
    # ---- bake rows (the assembly normal-map step) -----------------------------------------------------------------------------------------------------------------------------------
    from PIL import Image, ImageDraw
    from factory.avatar import c007_seamless as C007
    from scipy.spatial import cKDTree
    b = rep["bake"]
    uvz = np.load(b["uv_npz"])
    UV, FL = uvz["UV"], uvz["F_len"]
    hres = b["hit_resolution"]
    hm = np.array(Image.open(b["hitmask_png"]).convert("L")) > 127
    im = Image.new("L", (hres, hres), 0)
    dr = ImageDraw.Draw(im)
    o = 0
    for n in FL:
        dr.polygon([(float(u) * (hres - 1), (1.0 - float(v)) * (hres - 1)) for u, v in UV[o:o + n]], fill=255)
        o += n
    isl = np.array(im) > 0
    reach = float((isl & hm).sum()) / max(1, int(isl.sum()))
    cont = C007.normal_map_discontinuity(V.astype(float), F, UV, np.array(Image.open(b["normal_png"]).convert("RGB")))
    mids = np.asarray(cont.pop("over_limit_edge_midpoints"))
    bake_row = {"invalid_normal_fraction": float(b["invalid_normal_fraction"]), "wrap_bound_reached_fraction": reach, "normal_map_step": {"edges_over_limit": int(cont.get("edges_over_limit", 0)), "max_step_deg": cont.get("max_step_deg")}}
    bake_problems = build_order.assembly_bake_problems(bake_row)
    res = {"iteration": it, "blend": str(out), "blend_sha256": sha(out), "bodyonly_blend": rep["bodyonly_blend"], "glb": str(glb), "glb_sha256": sha(glb), "uv": rep["uv"], "uv_quality": uvq, "bake_rows": bake_row,
           "bake_problems": bake_problems, "normal_map_continuity": {k: v for k, v in cont.items() if not isinstance(v, (list, np.ndarray))}, "seams": {"edges": int(len(seams)), "paths_by_part": seam_rep},
           "ao_png": b["ao_png"], "face_objects": rep["face_objects"], "writer_report": str(out) + ".report.json", "triangles": int(len(F)), "vertices": int(len(V)), "seconds": round(time.time() - t0, 1)}
    (ev / "uv-bake.json").write_text(json.dumps(res, indent=1, default=float), "utf-8")
    print(json.dumps({k: res[k] for k in ("blend_sha256", "glb_sha256", "uv_quality", "bake_rows", "bake_problems")}, indent=1, default=float))
    np.save(jd / "mids.npy", mids)
    return 0


if __name__ == "__main__":
    sys.exit(main())
