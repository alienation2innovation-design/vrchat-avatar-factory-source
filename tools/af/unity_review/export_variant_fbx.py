"""blend -> prepared derivative -> Unity FBX, for a DIAGNOSTIC review variant (no assemble, no build).

This is exactly the sanctioned preparation + export used to make the current
candidate's FBX (tools/af/lord_z_replay_verify.py `_prepare_and_export`):
  1. blender_scripts/authoring/hand/prune_material_slots.py  (refuses unless coordinates, UVs, weights
     and per-face materials are unchanged)
  2. lb_unity u0_export bound to that prepared blend through LB_CANDIDATE_MASTER
Both run under the capacity-1 Blender lease (they queue behind other lanes). The SOURCE blend is only read.
Outputs go to  builds/_work/arm-v4-lanes/unity-review/variants/<name>/{prepared,export}  (new dirs only).

    python builds/_work/arm-v4-lanes/unity-review/export_variant_fbx.py --name candA --blend <blend>

Prints one JSON line: {"fbx": ..., "prepared_blend": ..., "prepared_sha256": ..., "fbx_sha256": ...}.
This makes NO claim that the variant is approved, assembled or buildable.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.af.unity_review.paths import REPO, TOOLS, PROJECT, WORK  # noqa: E402
HERE = WORK
ROOT = REPO / "builds/_work/lord-z-replay-r1"
BAKE_TEXTURES = ROOT / "recipe-20260926T180845Z" / "retopo" / "textures"
BAKE_NAMES = ("beeruz_basecolor.png", "beeruz_metallic.png", "beeruz_normal.png", "beeruz_roughness.png")
LINEAGE = "lord-z-arm-v4"
FBX_NAME = "lord-beeruz-0.5.0-unity.fbx"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(name, argv, log_dir, env=None, timeout=5400):
    log = log_dir / (name + ".log")
    log_dir.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(argv, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode
    print("%-10s exit %d  (%s)" % (name, rc, log), file=sys.stderr, flush=True)
    if rc != 0:
        raise SystemExit("%s exited %d: see %s" % (name, rc, log))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--blend", required=True)
    ap.add_argument("--timeout", type=int, default=5400)
    a = ap.parse_args(argv)
    from factory.limbs import armdiagnostic
    if not armdiagnostic.NAME_RE.fullmatch(a.name) or a.name in armdiagnostic.RESERVED_NAMES:
        raise SystemExit("bad variant name %r" % a.name)
    blend = Path(a.blend).resolve()
    if not blend.is_file():
        raise SystemExit("blend not found: %s" % blend)
    base = HERE / "variants" / a.name
    P, E = base / "prepared", base / "export"
    if base.exists():
        raise SystemExit("%s exists: variant exports are immutable; pick a new --name" % base)
    logs = base / "_logs"
    py = sys.executable
    # The generic supervised Blender stage runner (capacity-1 lease + parent/child attestation), labelled as this
    # review tool. The CLI wrapper's Lord Z writer-iteration gate is not used: nothing here authors the lineage;
    # the source blend is read and every output lands in the variant's own new directory.
    from tools.af.lord_z_replay import run_cli_stage
    import time
    r = run_cli_stage(REPO / "blender_scripts/authoring/hand/prune_material_slots.py",
                      ["--subject", str(blend), "--out", str(P)], out_dir=P, stage="prune_material_slots",
                      run_id=time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), source_path=str(blend),
                      timeout=a.timeout, lane_prefix="unity_review", launcher="unity-review/export_variant_fbx.py")
    print("prepare    exit %d  (%s)" % (r["returncode"], r["log"]), file=sys.stderr, flush=True)
    if r["returncode"] != 0 or not (P / "candidate.json").is_file():
        raise SystemExit("prepare failed: see %s" % r["log"])
    prep = json.loads((P / "candidate.json").read_text(encoding="utf-8"))
    cand = P / "candidate.blend"
    tex = {n: {"path": str((BAKE_TEXTURES / n).resolve()), "sha256": sha(BAKE_TEXTURES / n)} for n in BAKE_NAMES}
    for e in prep["externalised_images"] + prep["split_metallic_roughness"]:
        f = Path(e["file"])
        tex[f.name] = {"path": str(f.resolve()), "sha256": e["sha256"]}
    job = base / "export-job.json"
    job.write_text(json.dumps({"source_textures": tex, "candidate_lineage": LINEAGE, "out": str(E)}, indent=1) + "\n",
                   encoding="utf-8", newline="\n")
    env = dict(os.environ, LB_CANDIDATE_MASTER=str(cand.resolve()))
    run("export", [py, "-c", (
        "import json,sys; from pathlib import Path; from tools import lb_unity; "
        "j=json.load(open(sys.argv[1])); "
        "r=lb_unity.run_stage('u0_export', Path(j['out']), {'source_textures': j['source_textures'], "
        "'candidate_lineage': j['candidate_lineage']}, 3600, True, None); "
        "sys.exit(0 if r['stage_outcome'] == 'PASS' else 1)"), str(job)], logs, env=env, timeout=a.timeout)
    ex = json.loads((E / "u0_export.json").read_text(encoding="utf-8"))
    if ex.get("source_sha256") != sha(cand):
        raise SystemExit("the export names source %s, not the prepared blend" % ex.get("source_sha256"))
    fbx = E / FBX_NAME
    out = {"name": a.name, "source_blend": str(blend), "source_sha256": sha(blend), "prepared_blend": str(cand),
           "prepared_sha256": sha(cand), "fbx": str(fbx), "fbx_sha256": sha(fbx), "fbm": str(E / (fbx.stem + ".fbm")),
           "export_record": str(E / "u0_export.json")}
    (base / "export-result.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
