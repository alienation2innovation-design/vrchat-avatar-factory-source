"""Matched comparison sheets from an AFArmMotion capture (targeted set), plus a hash-bound manifest Studio's context operation shows as arm evidence.

    python -m tools.phase.arm_evidence_sheets <capture dir> --product lord-z --candidate-sha256 <blend sha256> [--extra <png> ...]

Each sheet keeps one camera per column / row so a transition reads left to right.  Labels are the pose names (what was requested); validity is printed from pose_check.json, and an INVALID pose is marked on its
tile, never hidden.  Writes <capture>/sheets/*.png and avatar-projects/<product>/motion/arm-evidence.json (the manifest: candidate, capture run, sheet paths and sha256).  Presentation only: no verdict."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
W, H = 304, 248


def _sheet(cap, rows, out, valid):
    cols = max(len(r[1]) for r in rows)
    img = Image.new("RGB", (W * cols, (H + 14) * len(rows)), "white")
    d = ImageDraw.Draw(img)
    for i, (label, files) in enumerate(rows):
        for j, f in enumerate(files):
            p = cap / f
            if not p.is_file():
                continue
            img.paste(Image.open(p).convert("RGB").resize((W, H)), (j * W, i * (H + 14) + 14))
            pose = f.rsplit("_", 2)[0] if f.count("_") >= 2 else f
            name = next((k for k in valid if f.startswith(k + "_")), pose)
            bad = valid.get(name) is False
            d.text((j * W + 3, i * (H + 14) + 1), ("INVALID POSE  " if bad else "") + f[:-4], fill="red" if bad else "black")
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def build(capture, product, candidate_sha256, extra=()):
    cap = Path(capture)
    chk = json.loads((cap / "pose_check.json").read_text(encoding="utf-8"))
    valid = {p["name"]: p["valid"] for p in chk["poses"]}
    S = cap / "sheets"
    sheets = []
    for t, sd in (("L", "Left"), ("R", "Right")):
        lat = ["%s_lat_e%s" % (t, e) for e in ("m40", "m20", "0", "20", "40", "60")]
        sheets.append(_sheet(cap, [(v, ["%s_%s.png" % (p, v) for p in lat]) for v in ("front", "shoulder%s_front34" % t, "shoulder%s_back34" % t, "shoulder%s_under" % t)],
                             S / ("%s_lateral_raise_transition.png" % sd), valid))
        sh = ["%s_lat_e%d_shmax" % (t, e) for e in (30, 40, 50, 60, 70, 80)] + ["%s_overhead_e85_shmax" % t]
        sheets.append(_sheet(cap, [(v, ["%s_%s.png" % (p, v) for p in sh]) for v in ("front", "shoulder%s_front34" % t, "shoulder%s_back34" % t, "shoulder%s_under" % t)],
                             S / ("%s_raise_with_shoulder_and_overhead.png" % sd), valid))
        fw = ["%s_fwd_e%d" % (t, e) for e in (0, 15, 30, 45, 60)] + ["%s_cross_e0_shfbp1" % t]
        sheets.append(_sheet(cap, [(v, ["%s_%s.png" % (p, v) for p in fw]) for v in ("front", "shoulder%s_front34" % t, "shoulder%s_back34" % t, "shoulder%s_under" % t)],
                             S / ("%s_forward_reach_and_cross_body.png" % sd), valid))
        el = ["%s_elbow%d" % (t, e) for e in (15, 30, 45, 60, 75, 90, 105, 120)]
        sheets.append(_sheet(cap, [(v, ["%s_%s.png" % (p, v) for p in el]) for v in ("elbow%s_inner" % t, "elbow%s_outer" % t, "elbow%s_top" % t)], S / ("%s_elbow_transition.png" % sd), valid))
        tw = ["%s_fwd_elbow90_%s" % (t, k) for k in ("ftwist_m10", "ftwist_m05", "ftwist_p05", "ftwist_p10", "utwist_m10", "utwist_p10", "wrist_m10", "wrist_m05", "wrist_p05", "wrist_p10")]
        sheets.append(_sheet(cap, [(v, ["%s_%s.png" % (p, v) for p in ["%s_fwd_elbow90" % t] + tw]) for v in ("elbow%s_outer" % t, "wrist%s_top" % t, "wrist%s_under" % t, "shoulder%s_front34" % t)],
                             S / ("%s_twist_and_wrist.png" % sd), valid))
        # Gestures: Unity's own close-ups in arm-motion-t1 differ per gesture (the independent review checked hashes and pixels) but are framed too poorly to read the fingers, so they are not used; the
        # baked-mesh sheet <side>_native_gestures_baked.png (offline render of Unity's BakeMesh, palm-normal view) is used when present.
        gb = S / ("%s_native_gestures_baked.png" % sd)
        if gb.is_file():
            sheets.append(gb)
    items = [Path(p) for p in sheets] + [Path(p) for p in extra]
    run = json.loads((cap / "run.json").read_text(encoding="utf-8"))
    doc = {"schema": "af-arm-evidence/1", "product": product, "candidate_sha256": candidate_sha256, "fbx_sha256": run["fbx_sha256"], "capture": str(cap).replace("\\", "/"),
           "capture_run_sha256": hashlib.sha256((cap / "run.json").read_bytes()).hexdigest(), "pose_check": chk["summary"],
           "sheets": [{"name": p.stem, "path": str(p).replace("\\", "/"), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in items],
           "scope": "Editor captures and offline predictions; presentation for review, not a verdict and not VRChat"}
    out = REPO / "avatar-projects" / product / "motion" / "arm-evidence.json"
    out.write_text(json.dumps(doc, indent=1) + chr(10), encoding="utf-8", newline=chr(10))
    return out, doc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("capture"); ap.add_argument("--product", required=True); ap.add_argument("--candidate-sha256", required=True); ap.add_argument("--extra", action="append", default=[])
    a = ap.parse_args(argv)
    out, doc = build(a.capture, a.product, a.candidate_sha256, a.extra)
    print(out, len(doc["sheets"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
