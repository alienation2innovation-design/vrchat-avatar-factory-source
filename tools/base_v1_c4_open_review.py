"""Build the review copy of a verified BASE-v1 candidate-4 checkpoint and open it in the Blender viewer (the success step of a visible writer).

    python -m tools.base_v1_c4_open_review --checkpoint <c4_x.blend> --tag topo26 --defects-file <json list of honest defect lines> [--repo <data root>]

1. hashes the checkpoint (the identity the viewer will show);
2. builds <checkpoint stem>_review.blend (read-only copy + join markers + review properties) with the single Blender scene writer;
3. publishes and opens it through `tools.lordz_base_v1_preview` (repairs-first tour: throat, both armpits, both ankles).
Runs only after the writer has exited and its progress window is closed, so capacity one holds.  Refuses an existing review file (builds are immutable).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
BLENDER = "C:/Tools/Blender/4.5.12/blender.exe"
DATA = Path("C:/Projects/vrchat-avatar-factory")
SOURCE = "C:/Projects/vrchat-avatar-factory/builds/_work/lord-z-replay-r1/assembly-20260928T213809Z/c5_garment_bind/rigged.blend"


def sha256_file(p) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--defects-file", required=True)
    ap.add_argument("--clean-gate", default="", help="clean_gate.json of THIS checkpoint (banners derive their legacy-content claims from it)")
    ap.add_argument("--kind", default="geometry", help="word in the preview title: what this checkpoint changed")
    ap.add_argument("--stage-note", default="explicit transition topology (Codex rulings on fair11 and topo25)")
    ap.add_argument("--reuse-review", action="store_true", help="publish an already built review copy (same bytes) instead of refusing")
    ap.add_argument("--composition-note", action="append", default=[], help="banner lines describing what this checkpoint is composed of (first line replaces the generic composition sentence)")
    ap.add_argument("--repo", default=str(DATA))
    ap.add_argument("--template-spec", default=str(DATA / "builds/_work/base-v1/cand-c4/spec-scene-topo25.json"))
    a = ap.parse_args(argv)
    ck = Path(a.checkpoint)
    sha = sha256_file(ck)
    review = ck.with_name(ck.stem + "_review.blend")
    if review.exists() and not a.reuse_review:
        print(json.dumps({"opened": False, "refused": f"{review} exists; builds are immutable"}))
        return 2
    spec = json.loads(Path(a.template_spec).read_text("utf-8"))
    spec["out"] = str(review).replace("\\", "/")
    spec["defects"] = json.loads(Path(a.defects_file).read_text("utf-8"))
    spec["joins"] = [dict(j, label=j["label"].split(" (measured")[0] + " (former join seam; see the new surface)") for j in spec["joins"]]
    spec["identity"].update(candidate=f"BASE-v1 candidate 4 CHECKPOINT {a.tag} ({a.kind})", candidate_blend_sha256=sha,
                            stage=a.stage_note)
    sp = ck.with_name(f"spec-scene-{a.tag}.json")
    sp.write_text(json.dumps(spec, indent=1), "utf-8")
    cp = None
    if not review.exists():
        cp = subprocess.run([BLENDER, "-b", str(ck), "--python-exit-code", "1", "--python", str(HERE / "blender_scripts/authoring/base_v1_scene.py"), "--", str(sp)], capture_output=True, text=True, timeout=1800)
    if not review.exists():
        print(json.dumps({"opened": False, "refused": "review scene was not written", "tail": ((cp.stdout + cp.stderr)[-1500:] if cp else "")}))
        return 2
    pub = subprocess.run([sys.executable, "-m", "tools.lordz_base_v1_preview", "--repo", a.repo, "--scene", str(review), "--source", SOURCE,
                          "--candidate-name", f"BASE-v1 CANDIDATE 4 CHECKPOINT {a.tag} ({a.kind})", "--label", "PENDING_GARY_VISUAL_APPROVAL"] + (["--clean-gate", a.clean_gate] if a.clean_gate else []) + [x for n_ in a.composition_note for x in ("--composition-note", n_)],
                         capture_output=True, text=True, timeout=1800, cwd=str(HERE))
    print(json.dumps({"checkpoint": str(ck), "checkpoint_sha256": sha, "review_copy": str(review), "review_sha256": sha256_file(review), "publisher_rc": pub.returncode,
                      "publisher_stdout": pub.stdout[-1200:], "publisher_stderr": pub.stderr[-600:]}, indent=1))
    return pub.returncode


if __name__ == "__main__":
    sys.exit(main())
