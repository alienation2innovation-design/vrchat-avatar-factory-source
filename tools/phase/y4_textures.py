"""Y4 textures from the approved Void Pharaoh pack (assets/reference/lord-z/outfit-packs/void-pharaoh-v1).

    python -m tools.phase.y4_textures <out_dir>

  trousers_albedo.png / trousers_normal.png   1024 x 1024 tileable brocade: dark emerald weave with the pack's gold diamond lattice (refined/D_brocade_closeup: double-thread gold lines, diamond pitch about
                                              6 per leg circumference).  Colours are the closeup's own medians (green ~(18,44,31), gold ~(140,111,63)) lifted for an unlit albedo; the lattice geometry is drawn here, the
                                              threads are procedural: the closeup photograph is NOT tiled (it is not tileable and carries its own lighting).
  panel_albedo.png                            512 x 1024: the front panel (refined/B3_sash) cropped to the pennant and mapped to the panel's UV rectangle: black cloth, gold double frame, key border, sigil.  This is
                                              printed/embroidered cloth detail; the RAISED frame rims are modelled as geometry separately (tools/phase/y4_garments.py), the image never stands in for form.
Writes `textures.json` with the sha256 of every output and of every pack image used (provenance).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

REPO = Path(__file__).resolve().parents[2]
PACK = REPO / "assets" / "reference" / "lord-z" / "outfit-packs" / "void-pharaoh-v1" / "refined"
GREEN = np.array([22, 62, 44], float)
GREEN_DARK = np.array([14, 40, 28], float)
GOLD = np.array([190, 152, 80], float)
GOLD_DARK = np.array([112, 86, 44], float)
N = 1024


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def brocade(seed=7):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:N, 0:N] / N
    # diamond lattice: lines where u+v and u-v are integers (period 1, so the tile repeats seamlessly)
    d1 = np.abs(((x + y + 0.5) % 1.0) - 0.5)
    d2 = np.abs(((x - y + 0.5) % 1.0) - 0.5)
    dist = np.minimum(d1, d2) / np.sqrt(2.0)                          # perpendicular distance to the nearest lattice line, in tile units
    w = 0.0165
    thread = np.clip(1.0 - np.abs(dist - 0.0) / w, 0, 1)              # 1 on the line centre
    line = (dist < w).astype(float)
    # double thread: a thin groove down the middle of the gold line
    groove = np.clip(1.0 - np.abs(dist) / (w * 0.22), 0, 1)
    # weave on the green: fine horizontal ribs with slow tone drift, periodic in x and y
    ribs = 0.5 + 0.5 * np.sin(2 * np.pi * y * 256)
    drift = 0.5 + 0.5 * np.sin(2 * np.pi * (x * 3 + y * 2) + 1.3 * np.sin(2 * np.pi * y * 5))
    grain = rng.random((N, N))
    grain = np.asarray(Image.fromarray((grain * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))) / 255.0
    green = GREEN_DARK[None, None, :] + (GREEN - GREEN_DARK)[None, None, :] * (0.35 * ribs + 0.35 * drift + 0.3 * grain)[..., None]
    twist = 0.5 + 0.5 * np.sin(2 * np.pi * (x + y) * 190)             # the gold thread's twist
    gold = GOLD_DARK[None, None, :] + (GOLD - GOLD_DARK)[None, None, :] * (0.55 + 0.45 * twist)[..., None] * (1.0 - 0.35 * groove)[..., None]
    alb = green * (1 - line[..., None]) + gold * line[..., None]
    # soft anti-aliased edge of the thread
    edge = np.clip((w - dist) / (w * 0.35), 0, 1)
    alb = green * (1 - edge[..., None]) + gold * edge[..., None]
    height = 0.55 * edge * (0.85 + 0.15 * twist) - 0.10 * groove * edge + 0.06 * ribs * (1 - edge) + 0.05 * grain
    return np.clip(alb, 0, 255).astype(np.uint8), height


def normal_from_height(h, strength=6.0):
    # periodic central differences (the tile repeats)
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * N
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * N
    nz = np.ones_like(h)
    n = np.stack([-dx * strength / N * 8, dy * strength / N * 8, nz], axis=-1)       # +Y up convention (OpenGL / Unity)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return ((n * 0.5 + 0.5) * 255).astype(np.uint8)


def panel():
    im = Image.open(PACK / "B3_sash.jpg").convert("RGB")
    crop = im.crop((650, 10, 1035, 985))                              # the pennant: 385 x 975
    arr = np.asarray(crop).astype(float)
    # outside the pennant (grey studio background) -> cloth black
    bg = (np.abs(arr[..., 0] - arr[..., 1]) < 8) & (np.abs(arr[..., 1] - arr[..., 2]) < 8) & (arr.sum(axis=2) > 90) & (arr.sum(axis=2) < 230)
    arr[bg] = (8, 9, 10)
    return Image.fromarray(arr.astype(np.uint8)).resize((512, 1024), Image.LANCZOS)


def main(argv=None):
    out = Path((argv or sys.argv[1:])[0])
    out.mkdir(parents=True, exist_ok=True)
    alb, h = brocade()
    Image.fromarray(alb).save(out / "trousers_albedo.png")
    Image.fromarray(normal_from_height(h)).save(out / "trousers_normal.png")
    panel().save(out / "panel_albedo.png")
    rec = {"schema": "af-y4-textures/1", "pack": "assets/reference/lord-z/outfit-packs/void-pharaoh-v1", "pack_images": {n: sha(PACK / n) for n in ("D_brocade_closeup.jpg", "B3_sash.jpg")},
           "outputs": {n: sha(out / n) for n in ("trousers_albedo.png", "trousers_normal.png", "panel_albedo.png")}, "lattice_diamonds_per_tile": 1}
    (out / "textures.json").write_text(json.dumps(rec, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(rec["outputs"]))


if __name__ == "__main__":
    main()
