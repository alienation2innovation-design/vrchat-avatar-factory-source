"""Foreground luminance of a review render. Pure numpy; no bpy, no PIL.

WHY THIS EXISTS. The 2026-09-20 handoff boards were dark -- foreground
median 0.084, four fifths of the avatar below 0.18 -- and nothing in a
receipt said so. The exposure ruling (+1.5 EV, BRIGHT_VIVID_REVIEW_V2)
is only checkable if every board records the same measurement the ruling
was made on. This is that measurement, and this module IS the definition:
the figures above reproduce from it on the handoff's front board.

DEFINITION.
  * Input: an (H, W, 3) array of sRGB-ENCODED values in 0..1, exactly as
    the PNG stores them (what a viewer sees).
  * BACKGROUND: the world is one flat colour with a mild vignette and the
    render has no alpha, so background = pixels within `tol` (max channel
    distance) of the image's MODAL colour. All four corners must be within
    `tol` of it, or the mask is reported unusable rather than trusted.
  * FOREGROUND: everything else.
  * `encoded_luma` = Rec.709 weights on the ENCODED channels; this is the
    ruling's figure. `linear_Y` decodes sRGB first; reported beside it.
A tile whose modal colour is not its background (a close-up that is
mostly black garment) marks `mask_usable: false`; its numbers are still
written and must not be read as a foreground measurement.
"""
from __future__ import annotations

import numpy as np

INSTRUMENT = "foreground_luminance"
INSTRUMENT_VERSION = "1"
THRESHOLD = 0.18
DEFAULT_TOL = 14.0 / 255.0
_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def _linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def measure(rgb: np.ndarray, *, tol: float = DEFAULT_TOL) -> dict:
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"expected (H, W, 3+), got {rgb.shape}")
    rgb = rgb[:, :, :3]
    h, w, _ = rgb.shape
    flat = rgb.reshape(-1, 3)
    q = np.rint(flat * 255.0).astype(np.int64)
    packed = q[:, 0] * 65536 + q[:, 1] * 256 + q[:, 2]
    vals, counts = np.unique(packed, return_counts=True)
    mode = int(vals[counts.argmax()])
    bg = np.array([mode // 65536, (mode // 256) % 256, mode % 256]) / 255.0
    corners = rgb[[0, 0, -1, -1], [0, -1, 0, -1], :]
    corners_ok = bool((np.abs(corners - bg).max(axis=1) <= tol).all())
    fg = np.abs(flat - bg).max(axis=1) > tol
    out = {
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "definition": "Rec.709 luma on sRGB-encoded channels; background = "
                      "modal colour +/- tol; foreground = the rest",
        "size": [int(w), int(h)], "tol": round(float(tol), 6),
        "threshold": THRESHOLD,
        "background_rgb_8bit": [int(round(v * 255)) for v in bg],
        "corners_within_tol": corners_ok,
        "foreground_pixels": int(fg.sum()),
        "foreground_fraction": round(float(fg.mean()), 4),
        "mask_usable": bool(corners_ok and 0 < fg.sum() < fg.size),
    }
    px = flat[fg] if fg.any() else np.zeros((0, 3))
    for key, chan in (("encoded_luma", px), ("linear_Y", _linear(px))):
        y = chan @ _W
        out[key] = {
            "median": round(float(np.median(y)), 4) if y.size else None,
            "mean": round(float(y.mean()), 4) if y.size else None,
            "fraction_below_threshold": (round(float((y < THRESHOLD).mean()), 4)
                                         if y.size else None),
        }
    return out
