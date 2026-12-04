"""The B2 trousers sheet as a measured, versioned profile (contracts/pipeline/b2-sheet-profile.json).

    python -m tools.phase.b2_sheet_profile            # re-measure the image and print the profile (no write)
    python -m tools.phase.b2_sheet_profile --write    # write the contract

Why: the Sculpt Master ruled (2026-10-24, docs/r14/evidence/f3/sculpt-master-rulings-2026-10-24.md) that every BILLOW zone of the trousers is gated by the approved sheet's per-height silhouette, not by distance to the body or
to the raw generation.  This module is the pixel measurement, with its procedure and uncertainty written into the contract beside the numbers.

WHAT THE SHEET CONTAINS.  assets/reference/lord-z/outfit-packs/void-pharaoh-v1/refined/B2_trousers.jpg is ONE image, two views of the same garment: FRONT (left) and BACK (right), both orthographic-looking and frontal.
It therefore gives the lateral (x) silhouette at every height and the inseam slit between the legs.  It contains NO side view: front/back extent (depth, y) is not in it and is never derived here.

PROCEDURE.  Garment mask = pixels whose chroma (max(R,G,B) - min(R,G,B)) exceeds a threshold; the grey background has chroma <= 2, so thresholds 4 / 6 / 10 bracket the edge (6 is the reading, 4 and 10 give the spread).
  Vertical fiducials (rows, front view): cuff bottom (last row with >= 20 px of chroma > 20) and sash top (first such row); the faint ground reflection below the cuffs (chroma 8-14) is not garment.  They are mapped to leg units R (0 = cuff bottom, 1 = body crotch, SASH_TOP_R = 1.50 = the sash top, the
  equality of the generation's own proportions with the sheet's established in docs/r14/evidence/f2/placement-diagnosis.md section 2).  One scale (px per leg unit) maps both axes: lateral widths are stored in LEG UNITS,
  so a gate converts them with the leg length of the body it is judging (no avatar constants are stored).
  Half-width(R) = (right edge - left edge) / 2 of the whole figure (both legs) at the row of R, the median of the +-4 rows around it, averaged over the front and the back view.
  Slit(R) = the empty run through the figure's axis between the legs, in the same rows.  Closure = the highest row at which the slit is still >= 3 px wide in both views.
UNCERTAINTY.  Per height: edge antialias 2 px, the spread between thresholds, the disagreement between the front and the back view (each half-range), added in quadrature (u_meas, leg units).  A separate scale
uncertainty (SCALE_REL, a fraction of the half-width) covers the vertical-fiducial-to-lateral isotropy assumption: the cuff-bottom/sash-top scale and the crotch-apex scale differ by ~10 percent (the slit closes at
R ~ 1.07 on the sheet, where the body crotch defines R = 1), so +-5 percent is carried; it is an assumption and is stated as one.  tolerance(R) = sqrt(u_meas^2 + (SCALE_REL * half_width)^2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SHEET = "assets/reference/lord-z/outfit-packs/void-pharaoh-v1/refined/B2_trousers.jpg"
CONTRACT = "contracts/pipeline/b2-sheet-profile.json"
SCHEMA = "b2-sheet-profile/1"
SASH_TOP_R = 1.50
THRESHOLDS = (4, 6, 10)
PRIMARY = 6
FID_THR, FID_MIN_PX = 20, 20          # fiducial rows: at least 20 px of chroma > 20 (the cuff bottom row ~963, the sash top row ~32)
SCALE_REL = 0.05
EDGE_PX = 2.0
R_GRID = tuple(round(0.10 + 0.025 * i, 3) for i in range(0, 49))        # 0.10 .. 1.30
VIEWS = {"front": (150, 900), "back": (900, 1700)}


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _chroma(path):
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    return a.max(2) - a.min(2)


def _row_edges(ch, y, thr, x0, x1):
    xs = np.where(ch[y, x0:x1] > thr)[0]
    if not len(xs):
        return None
    return int(xs.min() + x0), int(xs.max() + x0)


def _slit(ch, y, thr, x0, x1, xc):
    """Width of the empty run between the legs through the axis column xc (0 if the axis pixel is cloth)."""
    row = ch[y, x0:x1] > thr
    c = int(round(xc)) - x0
    if row[c]:
        return 0
    a = c
    while a > 0 and not row[a - 1]:
        a -= 1
    b = c
    while b < len(row) - 1 and not row[b + 1]:
        b += 1
    if a == 0 or b == len(row) - 1:                    # the run is open to the background: not a slit between legs
        return 0
    return b - a + 1


def measure(sheet=None):
    path = Path(sheet) if sheet else REPO / SHEET
    ch = _chroma(path)
    out = {"schema": SCHEMA, "image": {"path": SHEET, "sha256": sha256_file(path), "size_px": [int(ch.shape[1]), int(ch.shape[0])]}}
    fid = {}
    for v, (x0, x1) in VIEWS.items():
        rows = np.where((ch[:, x0:x1] > FID_THR).sum(1) >= FID_MIN_PX)[0]                  # strong-chroma rows only: the faint ground reflection under the cuffs (chroma 8-14) is not the garment
        fid[v] = (int(rows.min()), int(rows.max()))
    y_top, y_cuff = fid["front"]
    per_unit = (y_cuff - y_top) / SASH_TOP_R                               # px per leg unit
    out["fiducials"] = {"front_sash_top_row": y_top, "front_cuff_bottom_row": y_cuff, "back_rows": list(fid["back"]), "px_per_leg_unit": per_unit, "sash_top_R": SASH_TOP_R,
                        "crotch_R_by_definition": 1.0, "row_uncertainty_px": 5}
    centre = {}
    for v, (x0, x1) in VIEWS.items():
        cs = []
        for y in range(int(y_cuff - 0.15 * per_unit), int(y_cuff - 1.0 * per_unit), -6):
            e = _row_edges(ch, y, PRIMARY, x0, x1)
            if e:
                cs.append(0.5 * (e[0] + e[1]))
        centre[v] = float(np.median(cs))
    out["axis_column_px"] = centre
    prof = []
    for R in R_GRID:
        y = int(round(y_cuff - R * per_unit))
        by_thr = {}
        for thr in THRESHOLDS:
            hv = {}
            for v, (x0, x1) in VIEWS.items():
                hw = []
                for yy in range(y - 4, y + 5):
                    e = _row_edges(ch, yy, thr, x0, x1)
                    if e:
                        hw.append(0.5 * (e[1] - e[0]))
                hv[v] = float(np.median(hw)) if hw else float("nan")
            by_thr[thr] = hv
        prim = np.array([by_thr[PRIMARY]["front"], by_thr[PRIMARY]["back"]])
        hw_px = float(np.nanmean(prim))
        allv = np.array([[by_thr[t][v] for v in VIEWS] for t in THRESHOLDS])
        u_thr = 0.5 * float(np.nanmax(allv) - np.nanmin(allv))
        u_view = 0.5 * float(abs(prim[0] - prim[1]))
        u_px = float(np.sqrt(EDGE_PX ** 2 + u_thr ** 2 + u_view ** 2))
        slit = {v: float(np.median([_slit(ch, yy, PRIMARY, x0, x1, centre[v]) for yy in range(y - 4, y + 5)])) for v, (x0, x1) in VIEWS.items()}
        prof.append({"R": R, "row": y, "half_width_px": round(hw_px, 2), "half_width_leg": round(hw_px / per_unit, 5), "u_meas_leg": round(u_px / per_unit, 5), "u_thr_px": round(u_thr, 2), "u_view_px": round(u_view, 2),
                     "front_px": round(prim[0], 2), "back_px": round(prim[1], 2), "slit_px": slit, "slit_leg": round(float(np.mean(list(slit.values()))) / per_unit, 5)})
    out["scale_rel"] = SCALE_REL
    out["thresholds"] = {"values": list(THRESHOLDS), "primary": PRIMARY, "background_chroma_max": 2}
    out["profile"] = prof
    # slit closure (the crotch curve the sheet permits): highest row where both views still show >= 3 px of slit
    close = {}
    for v, (x0, x1) in VIEWS.items():
        last = None
        for y in range(int(y_cuff - 0.3 * per_unit), int(y_cuff - 1.4 * per_unit), -1):
            if np.median([_slit(ch, yy, PRIMARY, x0, x1, centre[v]) for yy in range(y - 2, y + 3)]) >= 3:
                last = y
            elif last is not None and y < last - 12:
                break
        close[v] = last
    rows = [r for r in close.values() if r is not None]
    out["crotch"] = {"slit_last_seen_row": close, "slit_last_seen_R": {v: (None if r is None else round((y_cuff - r) / per_unit, 4)) for v, r in close.items()},
                     "closure_R_range": ([round((y_cuff - max(rows)) / per_unit, 4), round((y_cuff - min(rows)) / per_unit, 4)] if rows else None),
                     "what_the_sheet_gives": "the inseam slit between the legs (frontal width) and the height at which it closes",
                     "what_the_sheet_does_not_give": "any front/back depth: both views are frontal, so the crotch's depth (y extent), the seat depth and the thigh depth are NOT in the sheet and are never derived from it"}
    return out


def load_contract(repo=REPO):
    p = Path(repo) / CONTRACT
    if not p.is_file():
        return None
    c = json.loads(p.read_text(encoding="utf-8"))
    return c if c.get("schema") == SCHEMA and c.get("profile") else None


def usable(c):
    """A contract with everything a gate reads: schema, the image identity, a profile table, the crotch block and the scale uncertainty."""
    try:
        return bool(c and c["schema"] == SCHEMA and c["image"]["sha256"] and c["image"]["path"] and len(c["profile"]) > 3 and c["profile"][0]["half_width_leg"] and "crotch" in c and c["scale_rel"] >= 0)
    except (KeyError, TypeError, IndexError):
        return False


def verify_image(c, repo=REPO):
    """True when the sheet on disk is the image the contract was measured from."""
    p = Path(repo) / c["image"]["path"]
    return p.is_file() and sha256_file(p) == c["image"]["sha256"]


def sheet_at(c, R_values):
    """Half-width and measurement uncertainty (leg units) at each R (linear interpolation of the table; NaN outside it)."""
    R = np.array([r["R"] for r in c["profile"]])
    hw = np.array([r["half_width_leg"] for r in c["profile"]])
    u = np.array([r["u_meas_leg"] for r in c["profile"]])
    q = np.asarray(R_values, float)
    ok = (q >= R.min() - 1e-9) & (q <= R.max() + 1e-9)
    return np.where(ok, np.interp(q, R, hw), np.nan), np.where(ok, np.interp(q, R, u), np.nan)


def tolerance_leg(c, hw_leg, u_leg):
    return np.sqrt(np.asarray(u_leg) ** 2 + (c["scale_rel"] * np.asarray(hw_leg)) ** 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    c = measure()
    c["procedure"] = __doc__
    if a.write:
        (REPO / CONTRACT).write_text(json.dumps(c, indent=1), encoding="utf-8", newline="\n")
    for r in c["profile"]:
        print(r["R"], r["row"], r["half_width_leg"], r["u_meas_leg"], r["slit_px"])
    print(c["crotch"], c["fiducials"])
    return c


if __name__ == "__main__":
    main()
