"""Which in-flight repair candidates are READY to load into the AF Review, and which stay PENDING.

    python builds/_work/arm-v4-lanes/unity-review/variant_status.py            # prints the table, rewrites Assets/AFReview/Data/pending.json

Nothing is loaded by this script and no lane's files are touched. A lane is READY only when its own evidence is complete:
  gesture-fix : builds/_avatar/lord-z-arm-v4-gesture/assemble-report.json says PASS, names a Gesture controller, and every file
                it lists still hashes as recorded in the lane's Unity project.
  elbow-120   : a finished candidate blend (a candidate.blend with a sibling candidate.blend.report.json whose output.sha256 is
                the blend's own sha256) exists under builds/_work/arm-v4-lanes/elbow-120/ (excluding the untouched base copies).
Everything else is PENDING and is listed in the panel as not loaded.
"""
import hashlib
import json
import time
from pathlib import Path

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.af.unity_review.paths import REPO, TOOLS, PROJECT, WORK  # noqa: E402
LANES = REPO / "builds/_work/arm-v4-lanes"
DATA = REPO / "builds/_unity/lord-z-replay-r1/Assets/AFReview/Data/pending.json"
VARIANTS = REPO / "builds/_unity/lord-z-replay-r1/Assets/AFReview/Variants"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gesture():
    rep = REPO / "builds/_avatar/lord-z-arm-v4-gesture/assemble-report.json"
    row = {"id": "gesture", "label": "custom Gesture-layer Fist (lane gesture-fix)", "lane": "gesture-fix", "expected": "assemble PASS + controller + clip"}
    if not rep.is_file():
        return dict(row, status="pending", reason="no assemble report yet")
    r = json.loads(rep.read_text(encoding="utf-8"))
    g = r.get("gesture_layer") or {}
    if r.get("result") != "PASS" or not g.get("controller"):
        return dict(row, status="pending", reason="assemble result %r, controller %r" % (r.get("result"), g.get("controller")))
    project = REPO / "builds/_work/arm-v4-lanes/unity-audit/project"
    bad = [f["asset"] for f in g.get("files", []) if not (project / f["asset"]).is_file() or sha(project / f["asset"]) != f["sha256"]]
    if bad:
        return dict(row, status="pending", reason="lane files changed or missing since the report: %s" % bad)
    ctrl = project / g["controller"]
    clips = [str(project / f["asset"]) for f in g["files"] if f["asset"].endswith(".anim")]
    cmd = ("python builds/_work/arm-v4-lanes/unity-review/add_variant.py --name gesture --label \"gesture-layer fist\" "
           "--manifest manifests/lord-z-arm-v4-gesture.json --blend %s --fbx %s --gesture-controller \"%s\" --gesture-clips %s --gesture-report %s"
           % ("<blend named by the lane>", "builds/_work/arm-v4-lanes/unity-audit/source/lord-beeruz-0.5.0-unity.fbx", ctrl, " ".join('"%s"' % c for c in clips), rep))
    return dict(row, status="loaded" if (VARIANTS / "gesture").is_dir() else "ready", reason="assemble PASS %s; controller and clip hashes match the report" % r.get("generated_utc"), command=cmd)


def elbow120():
    row = {"id": "elbow-120", "label": "elbow-120 repair candidates (lane elbow-120)", "lane": "elbow-120", "expected": "candidate.blend + report with output.sha256"}
    found = []
    for b in sorted((LANES / "elbow-120").rglob("candidate.blend")):
        if "base" in b.parts:
            continue
        rp = Path(str(b) + ".report.json")
        if rp.is_file():
            try:
                if (json.loads(rp.read_text(encoding="utf-8")).get("output") or {}).get("sha256") == sha(b):
                    found.append(str(b))
            except (OSError, ValueError):
                pass
    if not found:
        return dict(row, status="pending", reason="no finished candidate.blend with a matching report under elbow-120/ (weight-fit and render experiments only)")
    return dict(row, status="ready", reason="%d finished candidate(s): add each with add_variant.py --from-blend" % len(found), candidates=found)


def main():
    rows = [gesture(), elbow120()]
    for r in rows:
        print("%-14s %-8s %s" % (r["id"], r["status"].upper(), r["reason"]))
        if r.get("command"):
            print("    " + r["command"])
    pend = [{k: r.get(k, "") for k in ("id", "label", "lane", "status", "reason", "expected")} for r in rows if r["status"] != "loaded"]
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with open(DATA, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pending": pend}, indent=1) + "\n")


if __name__ == "__main__":
    main()
