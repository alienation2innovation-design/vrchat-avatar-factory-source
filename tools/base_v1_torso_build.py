"""Build the torso-back-pelvis package candidate through the enforced, visible writer path.

    python tools/base_v1_torso_build.py --iteration i001 --bones <skeleton.json> --scratch <dir>

  1. plan   : factory.avatar.c5_torso.build_plan on the registered Meshy full-body master (exact sha256) with the frozen LB-FACE1 skeleton and the BEERUZ_BODY_A topology donor; measured by torso_metrics
  2. gate   : c5_compat.torso_problems must be empty - otherwise nothing is launched (no Blender, no output)
  3. writer : factory.avatar.writer_progress.run (run_visible_writer) with a launch request (task r15-torso-back-pelvis, profile torso, exact source hashes, the measured metrics): the mission check, dependency
              evidence, source-hash and compatibility checks run BEFORE any window / Blender / output exists
Nothing here approves anything; the output is PENDING_GARY_VISUAL_APPROVAL.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory import source_authority  # noqa: E402
from factory.avatar import c5_compat, c5_torso, writer_gate  # noqa: E402

DATA = Path("C:/Projects/vrchat-avatar-factory")
TPL = DATA / "builds/_work/base-v1/template-muscular"
RIG = DATA / "builds/_work/lord-beeruz/0.4.0-pc-face/lord-beeruz-0.4.0-pc-face.blend"
BLENDER = "C:/Tools/Blender/4.5.12/blender.exe"
OUT_DIR = DATA / "builds/_work/base-v1/torso-back-pelvis"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    raise SystemExit(
        "REFUSED: template-wrap torso builder is superseded; use "
        "tools/base_v1_torso_derive_build.py so all regions and stretch edges "
        "come from the resolved source-bound parameter set")
    ap = argparse.ArgumentParser()
    ap.add_argument("--iteration", required=True)
    ap.add_argument("--bones", required=True, help="skeleton json dumped read-only from the frozen LB-FACE1 blend")
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--out-dir", default=None, help="trial builds go to scratch, never under builds/_work")
    a = ap.parse_args(argv)
    # Resolve before creating scratch files or planning geometry.  A missing or
    # stale Gary approval therefore leaves no staged writer state behind.
    authority = source_authority.resolve("lord-z", repo_root=REPO)
    glb = Path(authority["glb_path"])
    torso_master_sha = authority["glb_sha256"]
    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    out = Path(a.out_dir or OUT_DIR) / f"lord-z-torso-back-pelvis-{a.iteration}.blend"
    if out.exists():
        raise SystemExit(f"REFUSED: {out} exists (never overwrite a kept build)")
    target = json.loads(Path(a.bones).read_text("utf-8"))["bones"]
    Vm, Fm, Cm = c5_torso.load_master(str(glb))
    plan = c5_torso.build_plan(str(TPL) + "/", target, Vm, Fm, Cm, **c5_torso.PLAN_PARAMS)
    metrics = c5_torso.torso_metrics(plan, Vm, Fm)
    problems = c5_compat.torso_problems(metrics)
    zones = c5_torso.authored_zones(plan["P"], plan["faces"], Vm, plan["relief_idx"])
    wrap_ids = zones.pop("wrap_bound_face_ids")
    (scratch / f"zones-{a.iteration}.json").write_text(json.dumps(zones, indent=1))
    # bake source: ONLY the master's exposed-skin faces (never the garments' relief), hash-bound
    skin_v = np.zeros(len(Vm), bool)
    skin_v[plan["relief_idx"]] = True
    sf = Fm[skin_v[Fm].all(1)]
    used = np.unique(sf)
    remap = -np.ones(len(Vm), np.int64)
    remap[used] = np.arange(len(used))
    skin_npz = scratch / f"bake-source-skin-{a.iteration}.npz"
    np.savez(skin_npz, V=Vm[used].astype(np.float32), F=remap[sf].astype(np.int32).ravel())
    arrs = c5_torso.plan_arrays(plan)
    plan_npz = scratch / f"plan-{a.iteration}.npz"
    np.savez(plan_npz, **arrs)
    rings = {k: {"loop": [int(i) for i in v["loop"]], "center": v["center"], "normal": v["normal"]} for k, v in plan["rings"].items()}
    (scratch / f"rings-{a.iteration}.json").write_text(json.dumps(rings))
    (scratch / f"metrics-{a.iteration}.json").write_text(json.dumps({"metrics": metrics, "problems": problems}, indent=1))
    print("PLAN", json.dumps({k: v for k, v in metrics.items() if k != "interfaces"}))
    if problems:
        print("COMPAT REFUSED (nothing launched):", problems)
        return 2
    if a.plan_only:
        return 0
    sources = [{"role": "torso_master", "path": str(glb), "sha256": torso_master_sha}, {"role": "rig_skeleton", "path": str(RIG), "sha256": writer_gate.HEAD_IDENTITY},
               {"role": "template_topology", "path": str(TPL / "body_a.npz"), "sha256": writer_gate.TEMPLATE_BODY_A},
               {"role": "template_skeleton", "path": str(TPL / "body_a_skeleton.json"), "sha256": writer_gate.TEMPLATE_SKELETON}]
    pdir = scratch / f"progress-{a.iteration}"
    wspec = {"plan_npz": str(plan_npz), "plan_sha256": sha(plan_npz), "rings_json": str(scratch / f"rings-{a.iteration}.json"), "out": str(out), "progress_dir": str(pdir),
             "task_id": "r15-torso-back-pelvis", "source_sha256": torso_master_sha,
             "source_authority": authority,
             "wrap_bound_faces": wrap_ids,
             "bake": {"resolution": 4096, "hit_resolution": 2048, "angle_limit_deg": 66.0, "island_margin": 0.002, "feather_px": 32, "cage_extrusion_m": 0.004, "max_ray_distance_m": 0.010, "margin_px": 16,
                      "source_skin_npz": str(skin_npz), "source_skin_sha256": sha(skin_npz)}}
    wspec_p = scratch / f"writer-spec-{a.iteration}.json"
    wspec_p.write_text(json.dumps(wspec, indent=1))
    runner = scratch / f"writer-runner-{a.iteration}.py"
    runner.write_text("import subprocess,sys\nsys.exit(subprocess.run(['%s','-b','--factory-startup','--python-exit-code', '1', '--python','%s','--','%s']).returncode)\n"
                      % (BLENDER, (REPO / "blender_scripts/authoring/base_v1_torso_package.py").as_posix(), wspec_p.as_posix()))
    run = {"repo_root": str(REPO), "product": "lord-z", "candidate_name": f"torso-back-pelvis {a.iteration} (PENDING_GARY_VISUAL_APPROVAL)", "writer_cmd": [sys.executable, str(runner)],
           "progress_dir": str(pdir), "input_path": str(glb), "stage": "base_v1_torso_back_pelvis", "operation": f"torso-{a.iteration}", "output_path": str(out), "log_path": str(scratch / f"writer-{a.iteration}.log"),
           "max_gap_s": 3600.0, "start_grace_s": 600.0, "enforce": False,
           "launch": {"profile": "torso", "task_id": "r15-torso-back-pelvis", "sources": sources, "metrics": metrics}}
    run_p = scratch / f"run-{a.iteration}.json"
    run_p.write_text(json.dumps(run, indent=1))
    r = subprocess.run([sys.executable, "-m", "factory.avatar.writer_progress", "run", "--spec", str(run_p)], cwd=str(REPO))
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
