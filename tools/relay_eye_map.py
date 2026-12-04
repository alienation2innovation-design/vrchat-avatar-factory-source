"""Relay eye map CLI (host-side, read-only analysis; never edits a mesh).

    python -m tools.relay_eye_map --out builds/_work/relay-v1/eye-mapping-<UTC>

Writes eye-mapping.json, eye-overlay.json and one PNG per eye into a FRESH dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.dcc import relay_eye_map as R  # noqa: E402
from factory.qa import eye_rim  # noqa: E402

DEFAULT_GLB = REPO / "builds/_work/relay-v1/meshy-budget-import-20261003T2150-recovery/generation/meshy/01a10473-d546-76bf-a45b-88199cd192a2/model.glb"
DEFAULT_SHA = "700b5dcf91d3ad5ac91f1aa12e19433f084b8be0e8baff51db302e596c668562"
DEFAULT_PARAMS = REPO / ".local/relay-face-v6-root-20261004/parameters.json"
OVERLAY_SCHEMA = "af-relay-eye-overlay/1"


def _png(path, side, eye, chart, pm, target, params_eye):
    from PIL import Image, ImageDraw
    rgb = np.clip(chart["rgb"], 0, 255).astype(np.uint8)
    n, half, res = chart["n"], chart["half"], chart["res"]
    xy = np.asarray(eye["contour"]["xy"])
    ix, iy = R.local_to_px(xy[:, 0], xy[:, 1], half, res)
    pad = 40
    x0, x1 = int(ix.min()) - pad, int(ix.max()) + pad
    y0, y1 = int(iy.min()) - pad, int(iy.max()) + pad
    s = 3
    H = y1 - y0
    A = Image.fromarray(rgb[y0:y1, x0:x1][::-1]).resize(((x1 - x0) * s, H * s), Image.LANCZOS)
    d = ImageDraw.Draw(A)

    def P(px, py):
        return ((np.asarray(px) - x0) * s, (H - (np.asarray(py) - y0)) * s)

    # eye-patch footprint: projected outline of the old jagged patch
    old = eye.get("old_patch_outline_local_xy")
    if old:
        o = np.asarray(old)
        ox, oy = R.local_to_px(o[:, 0], o[:, 1], half, res)
        px_, py_ = P(ox, oy)
        d.line(list(zip(px_, py_)) + [(px_[0], py_[0])], fill=(255, 255, 255), width=2)
    for key, col in (("upper", (255, 60, 60)), ("lower", (60, 140, 255))):
        q = np.asarray(eye[key]["xy"])
        qx, qy = R.local_to_px(q[:, 0], q[:, 1], half, res)
        px_, py_ = P(qx, qy)
        d.line(list(zip(px_, py_)), fill=col, width=3)
    for key, label in (("inner_canthus", "IN"), ("outer_canthus", "OUT")):
        c = np.asarray(eye[key]["xy"])
        cx, cy = R.local_to_px(c[0], c[1], half, res)
        px_, py_ = P(cx, cy)
        d.ellipse([px_ - 7, py_ - 7, px_ + 7, py_ + 7], outline=(255, 255, 0), width=3)
        d.text((px_ + 9, py_ - 18), label, fill=(255, 255, 0))
    d.text((6, 6), f"{side} eye  class={eye['classification']['class']}  red=upper blue=lower white=old patch outline (projected)  [surface chart, not raw UV]", fill=(255, 255, 255))
    A.save(path)


def _uv_png(path, target, ids):
    """Where the patch's triangles sit in the raw atlas (shows the scattered islands)."""
    from PIL import Image, ImageDraw
    N = 1024
    im = Image.new("RGB", (N, N), (20, 20, 20))
    d = ImageDraw.Draw(im)
    uv = np.asarray(target["uv"])
    f = np.asarray(target["indices"])
    for i in ids:
        q = uv[f[i]] * N
        d.polygon([tuple(p) for p in q], outline=(255, 80, 80))
        c = q.mean(0)
        d.ellipse([c[0] - 6, c[1] - 6, c[0] + 6, c[1] + 6], outline=(255, 255, 0))
    im.save(path)


def run(out, glb=DEFAULT_GLB, sha=DEFAULT_SHA, params_path=DEFAULT_PARAMS):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty {out}")
    out.mkdir(parents=True, exist_ok=True)
    params = json.loads(Path(params_path).read_text(encoding="utf-8"))
    mapping, target, image, charts = R.build_mapping(glb, sha, params)
    mapping["provenance"].update({
        "parameters_path": str(params_path), "parameters_sha256": R.sha256_file(params_path),
        "tool": "tools/relay_eye_map.py", "created_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "modules_sha256": {m: R.sha256_file(REPO / m) for m in ("factory/dcc/relay_eye_map.py", "factory/qa/eye_rim.py")},
        "method": "painted-eye contour from per-triangle UV texture lookup rendered to an eye-local surface chart (raw atlas is triangle-soup; see module docstring)",
    })
    report = eye_rim.eye_report(mapping)
    problems = eye_rim.check_mapping(mapping)
    mapping["gates"] = {"check_mapping_problems": problems, "per_eye": report}
    overlay = {"schema": OVERLAY_SCHEMA, "eyes": {}}
    for side in ("left", "right"):
        e = mapping["eyes"][side]
        pe = params["eyes"][side]
        overlay["eyes"][side] = {
            "upper": e["upper"]["xyz"], "lower": e["lower"]["xyz"],
            "inner_canthus": e["inner_canthus"]["xyz"], "outer_canthus": e["outer_canthus"]["xyz"],
            "old_patch_outline": e["old_patch_outline_xyz"],
            "center": list(map(float, pe["center"])), "axis": list(map(float, pe["axis"])),
            "up": list(map(float, pe["up"])), "forward": list(map(float, pe["forward"])),
            "classification": e["classification"]["class"],
        }
        ch, pm = charts[side]
        _png(out / f"eye-{side}.png", side, e, ch, pm, target, pe)
        _uv_png(out / f"eye-{side}-uv-footprint.png", target, pe["target_face_ids"])
    (out / "eye-overlay.json").write_text(json.dumps(overlay, indent=1), encoding="utf-8")
    mapping["overlay_file"] = str((out / "eye-overlay.json").resolve())
    mapping["provenance"]["overlay_sha256"] = R.sha256_file(out / "eye-overlay.json")
    (out / "eye-mapping.json").write_text(json.dumps(mapping, separators=(",", ":")), encoding="utf-8")
    return mapping, problems, report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--glb", default=str(DEFAULT_GLB))
    ap.add_argument("--sha256", default=DEFAULT_SHA)
    ap.add_argument("--params", default=str(DEFAULT_PARAMS))
    a = ap.parse_args(argv)
    mapping, problems, report = run(a.out, a.glb, a.sha256, a.params)
    print(json.dumps({"out": a.out, "problems": problems,
                      "classes": {s: mapping["eyes"][s]["classification"]["class"] for s in mapping["eyes"]}}, indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
