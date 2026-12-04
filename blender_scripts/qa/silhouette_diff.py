"""DID THE SILHOUETTE MOVE? Two blends, the same cameras, alpha masks compared.

Gary's condition on the class-4 reclaim (2026-09-15): flat garment
panels may be collapsed only "without changing the silhouette". A
deviation figure on removed vertices is not that claim; this is.

Both files are rendered with a transparent film from the same
orthographic cameras (front, back, left, right, top, and two three-
quarter views), every mesh in clay, at `--res` pixels over `--ortho-m`
metres, and the alpha masks are compared: pixels that are covered in
one and not the other, and how far the farthest such pixel is from the
other mask's edge, in millimetres (one pixel = ortho / res).

    blender --background --python blender_scripts/qa/silhouette_diff.py -- \\
        --before <a.blend> --after <b.blend> --out <dir> [--res 1600] [--ortho-m 2.1]

Writes `silhouette-diff.json` and, per view, the two masks and a diff
image (white = before only, red = after only). It approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "blender_scripts" / "qa"))
import arm_deformation_board as board  # noqa: E402

NEWLINE = chr(10)
VIEWS = {"front": (0.0, -1.0, 0.0), "back": (0.0, 1.0, 0.0), "left": (1.0, 0.0, 0.0),
         "right": (-1.0, 0.0, 0.0), "top": (0.0, 0.0, 1.0),
         "front_left_34": (0.7071, -0.7071, 0.0), "back_right_34": (-0.7071, 0.7071, 0.0)}


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out, key = {}, None
    for token in argv:
        if token.startswith("--"):
            key = token[2:]
            out[key] = True
        elif key is not None:
            out[key] = token
            key = None
    return out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def render_masks(blend, out_dir, label, res, ortho):
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    scene = bpy.context.scene
    for obj in bpy.data.objects:
        if obj.type == "LIGHT":
            obj.hide_render = True
    board._engine(res)
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    clay = board._clay_material()
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in meshes:
        o.hide_render = False
        if not o.data.materials:
            o.data.materials.append(clay)
        for i in range(len(o.data.materials)):
            o.data.materials[i] = clay
    pts = np.array([tuple(o.matrix_world @ v.co) for o in meshes for v in o.data.vertices])
    centre = Vector(((pts.min(axis=0) + pts.max(axis=0)) / 2.0).tolist())
    cam_data = bpy.data.cameras.new("af_sil_cam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("af_sil_cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    masks = {}
    for name, d in VIEWS.items():
        direction = Vector(d).normalized()
        dist = 6.0
        board._look_at(cam, centre + direction * dist, centre)
        cam.data.ortho_scale = ortho
        cam.data.clip_start = 0.1
        cam.data.clip_end = 20.0
        path = out_dir / ("%s__%s.png" % (label, name))
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(str(path))
        w, h = img.size
        px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
        masks[name] = px[..., 3] > 0.5
        bpy.data.images.remove(img)
    return masks, {"vertices": int(len(pts)), "meshes": [o.name for o in meshes],
                   "centre_m": [round(float(c), 4) for c in centre]}


def chamfer(mask_a, mask_b, px_mm):
    """Max over pixels in A\\B of the distance to the nearest pixel of B, in mm.
    Brute force against B's boundary pixels, which is what a silhouette is."""
    diff = mask_a & ~mask_b
    n_diff = int(diff.sum())
    if n_diff == 0:
        return 0.0, 0
    # boundary of B: B pixels with a non-B 4-neighbour
    b = mask_b
    inner = b.copy()
    inner[1:, :] &= b[:-1, :]
    inner[:-1, :] &= b[1:, :]
    inner[:, 1:] &= b[:, :-1]
    inner[:, :-1] &= b[:, 1:]
    boundary = b & ~inner
    by, bx = np.nonzero(boundary)
    if not len(by):
        return float("inf"), n_diff
    dy, dx = np.nonzero(diff)
    bpts = np.stack([by, bx], axis=1).astype(np.float64)
    worst = 0.0
    for start in range(0, len(dy), 2048):
        q = np.stack([dy[start:start + 2048], dx[start:start + 2048]], axis=1).astype(np.float64)
        d = np.sqrt(((q[:, None, :] - bpts[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        worst = max(worst, float(d.max()))
    return round(worst * px_mm, 3), n_diff


def main():
    args = _args()
    for k in ("before", "after", "out"):
        if not args.get(k):
            raise SystemExit("REFUSED: --%s is required" % k)
    res = int(args.get("res") or 1600)
    ortho = float(args.get("ortho-m") or 2.1)
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    px_mm = ortho / res * 1000.0
    before, facts_b = render_masks(Path(args["before"]).resolve(), out_dir, "before", res, ortho)
    after, facts_a = render_masks(Path(args["after"]).resolve(), out_dir, "after", res, ortho)
    report = {"schema": "af-silhouette-diff/1",
              "before": {"path": str(args["before"]), "sha256": _sha256(args["before"]), **facts_b},
              "after": {"path": str(args["after"]), "sha256": _sha256(args["after"]), **facts_a},
              "settings": {"res": res, "ortho_m": ortho, "pixel_mm": round(px_mm, 4), "views": list(VIEWS)},
              "views": {}}
    worst = 0.0
    for name in VIEWS:
        a, b = before[name], after[name]
        gone_mm, gone_px = chamfer(a, b, px_mm)       # covered before, not after
        new_mm, new_px = chamfer(b, a, px_mm)         # covered after, not before
        worst = max(worst, gone_mm, new_mm)
        report["views"][name] = {"covered_before_px": int(a.sum()), "covered_after_px": int(b.sum()),
                                 "before_only_px": gone_px, "after_only_px": new_px,
                                 "before_only_max_mm": gone_mm, "after_only_max_mm": new_mm}
        diff = np.zeros(a.shape + (4,), dtype=np.float32)
        diff[..., 3] = 1.0
        diff[(a & ~b)] = (1.0, 1.0, 1.0, 1.0)
        diff[(b & ~a)] = (1.0, 0.1, 0.1, 1.0)
        img = bpy.data.images.new("diff_" + name, width=a.shape[1], height=a.shape[0], alpha=True)
        img.pixels = diff.reshape(-1).tolist()
        img.filepath_raw = str(out_dir / ("diff__%s.png" % name))
        img.file_format = "PNG"
        img.save()
    report["worst_silhouette_change_mm"] = worst
    (out_dir / "silhouette-diff.json").write_text(json.dumps(report, indent=1, sort_keys=True) + NEWLINE,
                                                   encoding="utf-8", newline="\n")
    print(json.dumps({"worst_silhouette_change_mm": worst, "views": report["views"]}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
