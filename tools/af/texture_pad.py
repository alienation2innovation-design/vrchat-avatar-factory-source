"""Pad every baked map outward from its UV islands, and prove no sentinel
texel survives.

The bake wrote each atlas over SENTINEL MAGENTA so that a miss could be
counted rather than hidden, and it measured coverage INSIDE the islands --
0.99988 at worst. That measurement is true and it is not enough: the
background between the islands was left magenta, and between 24% and 59%
of each atlas is background. A bilinear sample at an island edge, every
mip level, and block compression in Unity all reach across that edge, so
the magenta arrives as a coloured fringe on the silhouette. It is visible
on the medallion close-up, which is how it was caught.

So this dilates the island colour outward by a fixed number of texels and
then floods whatever is still background with that map's own neutral
value -- a base colour never sampled at the surface, a flat normal, and
each scalar map's own identity. Nothing inside an island is touched: the
mask is the sentinel itself, so a texel the bake wrote is a texel this
leaves alone. Misses INSIDE an island are filled by the same dilation,
from their neighbours, which is the only authoritative colour available.

    python -m tools.af.texture_pad --textures <dir> --out <dir> [--rounds 16]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

#: The bake's miss colour. A texel is background if and only if it is this.
SENTINEL = (1.0, 0.0, 1.0)

#: How far the island colour is pushed outward. 16 texels covers bilinear
#: sampling plus four mip levels, which is more than a 4096 atlas needs
#: and costs nothing but a few seconds.
DEFAULT_ROUNDS = 16

#: What the background becomes once the dilation stops. These are values
#: that are never sampled at the surface; they exist so the atlas has no
#: magenta left anywhere, not to be seen.
NEUTRAL = {
    "basecolor": (0.5, 0.5, 0.5),
    "normal": (0.5, 0.5, 1.0),
    "ao": (1.0, 1.0, 1.0),
    "roughness": (0.5, 0.5, 0.5),
    "metallic": (0.0, 0.0, 0.0),
    "classmap": (0.0, 0.0, 0.0),
    "mask_gold": (0.0, 0.0, 0.0),
    "mask_green": (0.0, 0.0, 0.0),
}


def channel_of(name: str) -> str:
    stem = name[:-4] if name.lower().endswith(".png") else name
    for key in sorted(NEUTRAL, key=len, reverse=True):
        if stem.endswith("_" + key):
            return key
    return "basecolor"


def sentinel_mask(rgb: np.ndarray) -> np.ndarray:
    """Exact-enough sentinel test: PNG round-tripping of (1,0,1)."""
    return ((rgb[:, :, 0] >= 250) & (rgb[:, :, 1] <= 8)
            & (rgb[:, :, 2] >= 250))


def dilate(rgb: np.ndarray, bg: np.ndarray, rounds: int):
    """Grow known colour into the background, one texel ring per round."""
    out = rgb.astype(np.float32).copy()
    unknown = bg.copy()
    filled = 0
    for _ in range(rounds):
        if not unknown.any():
            break
        known = ~unknown
        acc = np.zeros_like(out)
        cnt = np.zeros(out.shape[:2], dtype=np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1),
                       (1, 1), (1, -1), (-1, 1), (-1, -1)):
            k = np.roll(np.roll(known, dy, axis=0), dx, axis=1)
            v = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            acc += v * k[:, :, None]
            cnt += k
        take = unknown & (cnt > 0)
        if not take.any():
            break
        safe = np.maximum(cnt, 1.0)[:, :, None]
        out[take] = (acc / safe)[take]
        unknown &= ~take
        filled += int(take.sum())
    return out, unknown, filled


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--textures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    a = ap.parse_args()

    src = Path(a.textures).resolve()
    dst = Path(a.out).resolve()
    dst.mkdir(parents=True, exist_ok=True)

    rep = {"schema": "af-texture-pad/1",
           "sentinel": list(SENTINEL),
           "rounds": a.rounds,
           "why": ("coverage was measured inside the islands and the "
                   "background was left at the miss colour; filtering, "
                   "mips and block compression all reach across an island "
                   "edge, so the miss colour arrives as a visible fringe"),
           "maps": {}}
    worst = 0.0
    for fp in sorted(src.glob("*.png")):
        img = Image.open(fp).convert("RGB")
        rgb = np.asarray(img).astype(np.float32) / 255.0
        bg = sentinel_mask(np.asarray(img))
        ch = channel_of(fp.name)
        before = float(bg.mean())
        out, left, filled = dilate(rgb, bg, a.rounds)
        if left.any():
            out[left] = np.array(NEUTRAL[ch], dtype=np.float32)
        inside_changed = int(((~bg) & np.any(
            np.abs(out - rgb) > 1e-6, axis=2)).sum())
        arr = (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        op = dst / fp.name
        Image.fromarray(arr).save(op)
        after = float(sentinel_mask(np.asarray(
            Image.open(op).convert("RGB"))).mean())
        worst = max(worst, after)
        rep["maps"][fp.name] = {
            "channel": ch,
            "size": img.size[0],
            "sentinel_share_before_pct": round(100.0 * before, 4),
            "sentinel_share_after_pct": round(100.0 * after, 6),
            "texels_dilated": filled,
            "texels_flooded_neutral": int(left.sum()),
            "texels_changed_inside_islands": inside_changed,
            "sha256": hashlib.sha256(op.read_bytes()).hexdigest(),
        }
    rep["maps_written"] = len(rep["maps"])
    rep["worst_sentinel_share_after_pct"] = round(100.0 * worst, 6)
    rep["no_sentinel_survives"] = bool(worst == 0.0)
    rep["islands_untouched"] = bool(all(
        m["texels_changed_inside_islands"] == 0 for m in rep["maps"].values()))
    rep["verdict"] = ("PASS" if rep["no_sentinel_survives"]
                      and rep["islands_untouched"] else "FAIL")
    rep["approves"] = "NOTHING."
    (dst.parent / "texture-pad.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"verdict": rep["verdict"],
                      "maps": rep["maps_written"],
                      "worst_sentinel_after_pct":
                          rep["worst_sentinel_share_after_pct"],
                      "islands_untouched": rep["islands_untouched"]},
                     indent=2))
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
