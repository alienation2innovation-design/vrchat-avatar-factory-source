# -*- coding: utf-8 -*-
"""The separate cuff's AUTHORED appearance -- pure numpy, no bpy.

Drawn from the bound final target (lord-z-final-target-2026-09-24.png): a dark
green-black band; beaded gold trim at the proximal and distal edges; around
the band, alternating gold eight-petal rosettes and green cannabis leaves in
gold oval cartouches, joined by thin gold scrolls. Nothing is sampled from
d45's stretched cuff paint.

Layout: u (image x) runs AROUND the cuff, v (image y) ALONG it, v=0 at the
proximal edge. The image aspect should follow circumference : length so the
motifs are not stretched. Returns sRGB colour in [0, 1] and a metallic mask.
"""
from __future__ import annotations

import math

import numpy as np

BASE = np.array([0.030, 0.050, 0.036])       # dark green-black
BASE_EDGE = np.array([0.012, 0.018, 0.014])
GOLD = np.array([0.86, 0.66, 0.26])
GOLD_DARK = np.array([0.42, 0.28, 0.07])
LEAF = np.array([0.46, 0.82, 0.20])
LEAF_DARK = np.array([0.18, 0.42, 0.08])
MOTIFS_AROUND = 4


def _lance(X, Y, ox, oy, ang, length, width):
    """Mask of a pointed leaflet from (ox, oy) along angle `ang` (radians,
    0 = +y along the image), `length` and max half-width `width` (pixels)."""
    dx, dy = X - ox, Y - oy
    ca, sa = math.cos(ang), math.sin(ang)
    x = dx * sa + dy * ca           # along
    y = dx * ca - dy * sa           # across
    t = np.clip(x / max(length, 1e-6), 0.0, 1.0)
    prof = width * np.sin(np.pi * t) ** 0.85
    return (x > 0) & (x < length) & (np.abs(y) < prof)


def cannabis_leaf(X, Y, cx, cy, size):
    """Seven serration-free leaflets fanning from a point below the centre."""
    m = np.zeros(X.shape, dtype=bool)
    base_y = cy + 0.42 * size
    for deg, frac in ((-78, 0.46), (-52, 0.70), (-26, 0.90), (0, 1.0),
                      (26, 0.90), (52, 0.70), (78, 0.46)):
        m |= _lance(X, Y, cx, base_y, math.pi + math.radians(deg), 0.95 * size * frac,
                    0.10 * size * frac)
    # stem
    m |= (np.abs(X - cx) < 0.025 * size) & (Y > base_y) & (Y < base_y + 0.22 * size)
    return m


def rosette(X, Y, cx, cy, size, petals=8):
    m = np.zeros(X.shape, dtype=bool)
    for k in range(petals):
        a = 2 * math.pi * k / petals
        m |= _lance(X, Y, cx, cy, a, 0.5 * size, 0.09 * size)
        m |= _lance(X, Y, cx, cy, a + math.pi / petals, 0.30 * size, 0.06 * size)
    m |= (X - cx) ** 2 + (Y - cy) ** 2 < (0.08 * size) ** 2
    return m


def make_cuff_texture(width=2048, height=436, trim_frac=0.085, motifs=MOTIFS_AROUND):
    """(rgb HxWx3 in sRGB 0..1, metallic HxW 0..1, report dict)."""
    Y, X = np.mgrid[0:height, 0:width].astype(np.float64)
    v = Y / (height - 1)
    rgb = np.empty((height, width, 3))
    # band: slightly darker toward the trims, reads as a curved surface
    shade = 1.0 - 0.35 * np.abs(v - 0.5) * 2.0
    rgb[:] = BASE_EDGE + (BASE - BASE_EDGE) * shade[..., None]
    metal = np.zeros((height, width))
    gold = np.zeros((height, width), dtype=bool)
    leaf = np.zeros((height, width), dtype=bool)

    # ---- trims: gold band + a row of dark beads, both edges ----------------
    t_px = trim_frac * height
    for edge in (0.0, height - 1.0):
        d = np.abs(Y - edge)
        band = d < t_px
        gold |= band
        bead_y = edge + (0.5 * t_px if edge == 0.0 else -0.5 * t_px)
        pitch = max(6.0, 1.15 * t_px)
        bx = (X % pitch) - pitch / 2.0
        beads = (bx ** 2 + (Y - bead_y) ** 2) < (0.26 * t_px) ** 2
        rgb[band] = GOLD
        rgb[band & beads] = GOLD_DARK
        # inner hairline
        line_y = edge + (1.25 * t_px if edge == 0.0 else -1.25 * t_px)
        hl = np.abs(Y - line_y) < max(1.0, 0.12 * t_px)
        gold |= hl
        rgb[hl] = GOLD

    # ---- motifs around the band -------------------------------------------
    cell = width / motifs
    cy = height / 2.0
    size = 0.92 * (height - 4.0 * t_px)
    for k in range(motifs):
        cx = (k + 0.5) * cell
        if k % 2 == 0:
            m = rosette(X, Y, cx, cy, size)
            gold |= m
            rgb[m] = GOLD
        else:
            a, b = 0.36 * size * 1.25, 0.5 * size
            e = ((X - cx) / a) ** 2 + ((Y - cy) / b) ** 2
            ring = (e < 1.0) & (e > 0.78)
            gold |= ring
            rgb[ring] = GOLD
            lm = cannabis_leaf(X, Y, cx, cy, 0.78 * size)
            leaf |= lm
            shade_l = 0.75 + 0.25 * np.clip((cy + 0.4 * size - Y) / size, 0, 1)
            rgb[lm] = (LEAF_DARK + (LEAF - LEAF_DARK) * shade_l[..., None])[lm]
        # scrolls between motifs: two thin gold sine curves
        x0 = cx + 0.5 * cell
        span = cell * 0.5
        near = np.abs(X - x0) < span * 0.55
        for phase in (0.0, math.pi):
            yc = cy + 0.28 * size * np.sin((X - x0) / span * math.pi + phase)
            sc = near & (np.abs(Y - yc) < 1.6) & ~(((X - cx) ** 2 + (Y - cy) ** 2) < (0.55 * size) ** 2)
            gold |= sc
            rgb[sc] = GOLD
    metal[gold] = 1.0
    # tiny dots of the target's beadwork along the scrolls are omitted: they
    # do not survive a 70 mm band at avatar viewing distance
    report = {"width": width, "height": height, "motifs_around": motifs,
              "gold_fraction": round(float(gold.mean()), 4),
              "leaf_fraction": round(float(leaf.mean()), 4),
              "trim_frac": trim_frac}
    return np.clip(rgb, 0.0, 1.0), metal, report
