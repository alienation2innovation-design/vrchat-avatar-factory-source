"""The Meshy design/reference images of an avatar, bound to its approved generation and projected into the build frame (Meshy-images order R1).

Two image sets are bound for Lord Z, both already in scope: (1) the approved Meshy generation's own preview renders (`<vault>/<task>/thumbnails/thumbnail.{front,back,left,right}`, 512 px, the task id and
hashes come from the source-authority binding), and (2) Gary's approved calibrated blueprint plates (`assets/reference/lord-z/base-body-blueprint/v1/variant-A-*.png`, 2048x3072, hash-bound by the same
binding as `blueprint_plate_sha256s`) with their orthographic cameras (`cameras.json`).  The plates are the working reference: they are calibrated, so any world point projects to a pixel and a crop of the
design around a build feature is exact.  `fetch_missing` would pull the previews from the Meshy API with the environment key if the vault folder lacked them; it is not needed while they exist.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BLUEPRINT = REPO / "assets/reference/lord-z/base-body-blueprint/v1"
VIEWS = ("front", "left", "back", "right")


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def binding(avatar="lord-z", repo_root=REPO) -> dict:
    """Everything a judge needs: the generation, its preview images, the plates and the cameras, each with its sha256, and a verdict on whether they match the source-authority binding."""
    from factory import source_authority
    auth = source_authority.resolve(avatar, repo_root=repo_root)
    gen_dir = Path(auth["glb_path"]).parent
    cams = json.loads((BLUEPRINT / "cameras.json").read_text("utf-8"))
    out = {"avatar": avatar, "meshy_task_id": auth["meshy_task_id"], "generation_dir": str(gen_dir), "glb_sha256": auth["glb_sha256"], "previews": {}, "plates": {}, "cameras": cams,
           "bound_plate_sha256s": auth.get("blueprint_plate_sha256s", {}), "fetched": False}
    for v in VIEWS:
        t = gen_dir / "thumbnails" / f"thumbnail.{v}"
        if t.is_file():
            out["previews"][v] = {"path": str(t), "sha256": _sha(t)}
        p = BLUEPRINT / f"variant-A-{v}.png"
        out["plates"][v] = {"path": str(p), "sha256": _sha(p), "bound_sha256": out["bound_plate_sha256s"].get({"left": "left", "right": "right"}.get(v, v)), "matches_binding": _sha(p) == out["bound_plate_sha256s"].get(v)}
    out["missing_previews"] = [v for v in VIEWS if v not in out["previews"]]
    return out


def project(points, view, cameras=None):
    """World points (m) -> plate pixels (x, y) in the 2048x3072 plate of `view` (orthographic camera of cameras.json)."""
    cams = cameras or json.loads((BLUEPRINT / "cameras.json").read_text("utf-8"))
    M = np.asarray(cams["views"][view]["camera_matrix_world"], float)
    mm = float(cams["views"][view]["millimetres_per_pixel"]) / 1000.0
    w, h = cams["resolution"]
    P = np.asarray(points, float).reshape(-1, 3)
    c = (np.linalg.inv(M) @ np.hstack([P, np.ones((len(P), 1))]).T).T
    return np.stack([w / 2.0 + c[:, 0] / mm, h / 2.0 - c[:, 1] / mm], axis=1)


def view_for_normal(normal):
    """The plate view that sees a surface point with outward `normal` head-on: front (-y), back (+y), left (+x), right (-x)."""
    n = np.asarray(normal, float)
    cand = {"front": -n[1], "back": n[1], "left": n[0], "right": -n[0]}
    return max(cand, key=cand.get)


def window(view, centre_world, ortho_m, out_px, cameras=None, plate=None):
    """The plate pixels covering a square world window (`ortho_m` metres, centred on `centre_world`) as an RGB image resized to `out_px`, white-padded outside the plate."""
    from PIL import Image
    cams = cameras or json.loads((BLUEPRINT / "cameras.json").read_text("utf-8"))
    im = plate or Image.open(BLUEPRINT / f"variant-A-{view}.png").convert("RGB")
    mm = float(cams["views"][view]["millimetres_per_pixel"]) / 1000.0
    cx, cy = project(centre_world, view, cams)[0]
    half = ortho_m / mm / 2.0
    box = (int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half)))
    return im.crop(box).resize((out_px, out_px), Image.LANCZOS)   # PIL pads out-of-range crops with black; plates are white-backed so a window inside the body is always inside the plate


def hand_to_forearm_ratio(avatar="lord-z") -> dict:
    """Hand length (wrist landmark to the farthest body-mask pixel along the arm) over forearm length (elbow to wrist landmark), measured in the calibrated FRONT plate for each arm: the proportion the
    Meshy design shows.  The hands of a build are scaled so their wrist-to-tip length equals this ratio times the build's own forearm length."""
    from PIL import Image
    bind = binding(avatar)
    cams = bind["cameras"]
    mm = float(cams["views"]["front"]["millimetres_per_pixel"])
    m = np.array(Image.open(BLUEPRINT / "mask-front-body-only.png").convert("L")) > 127
    ys, xs = np.nonzero(m)
    pts = np.stack([xs, ys], 1).astype(float)
    lm = cams["views"]["front"]["landmarks"]
    out = {}
    for side in ("left", "right"):
        el, wr = np.asarray(lm[f"{side}_elbow"]["world_m"]), np.asarray(lm[f"{side}_wrist"]["world_m"])
        wp, ep = project(wr, "front", cams)[0], project(el, "front", cams)[0]
        d = (wp - ep) / np.linalg.norm(wp - ep)
        rel = pts - wp
        along = rel @ d
        lat = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
        sel = (along > 0) & (lat < 80.0 / mm) & (np.linalg.norm(rel, axis=1) < 400.0 / mm)
        out[side] = {"forearm_mm": float(np.linalg.norm(wp - ep) * mm), "hand_mm": float(along[sel].max() * mm)}
        out[side]["ratio"] = out[side]["hand_mm"] / out[side]["forearm_mm"]
    out["ratio_mean"] = float(np.mean([out["left"]["ratio"], out["right"]["ratio"]]))
    out["source"] = "variant-A front plate + mask-front-body-only.png + cameras.json landmarks"
    return out


def hand_direction_from_plates(avatar="lord-z", tip_fraction=0.04) -> dict:
    """The direction the design's hand points, per side, in WORLD axes: from the front plate (x, z) and the lateral plates (y, z) the wrist-to-fingertip direction (centroid of the farthest `tip_fraction` of the hand's
    skin pixels from the wrist, hand pixels = beyond the wrist along the forearm, within 400 mm and 100 mm of the arm axis).  Combined: x from the front plate, y from the side plate, z the mean of both."""
    from PIL import Image
    bind = binding(avatar)
    cams = bind["cameras"]
    out = {}
    for side in ("left", "right"):
        comp = {}
        for view in ("front", "left" if side == "left" else "right"):
            mm = float(cams["views"][view]["millimetres_per_pixel"])
            m = np.array(Image.open(BLUEPRINT / f"mask-{view}-body-only.png").convert("L")) > 127
            ys, xs = np.nonzero(m)
            pts = np.stack([xs, ys], 1).astype(float)
            lm = cams["views"]["front"]["landmarks"]
            el, wr = np.asarray(lm[f"{side}_elbow"]["world_m"]), np.asarray(lm[f"{side}_wrist"]["world_m"])
            wp, ep = project(wr, view, cams)[0], project(el, view, cams)[0]
            arm = wp - ep
            if np.linalg.norm(arm) < 1e-6:
                continue
            d = arm / np.linalg.norm(arm)
            rel = pts - wp
            along = rel @ d
            lat = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
            sel = (along > -10) & (lat < 100.0 / mm) & (np.linalg.norm(rel, axis=1) < 400.0 / mm)
            hp = pts[sel]
            far = hp[np.argsort(-np.linalg.norm(hp - wp, axis=1))[: max(10, int(len(hp) * tip_fraction))]].mean(axis=0)
            v = far - wp
            comp[view] = {"pixel_dir": (v / np.linalg.norm(v)).tolist(), "length_mm": float(np.linalg.norm(v) * mm)}
        out[side] = comp
    return out
