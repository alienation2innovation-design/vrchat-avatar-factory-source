"""Overlay the candidate's silhouette on the master's, from matched cameras.

The board renders a FLAT black pass on a transparent film, so the alpha
channel of each image IS that subject's silhouette from that camera. The
cameras are identical, so the two masks are directly comparable and the
difference is the candidate.

Each output encodes three regions, and the legend is the colour:

* grey   -- both subjects cover the texel;
* red    -- the MASTER covers it and the candidate does not (lost);
* green  -- the CANDIDATE covers it and the master does not (gained).

The per-camera counts are reported as a share of the master's own area,
so "2.1% lost" means 2.1% of the master's silhouette at that camera, not
2.1% of the frame.

    python -m tools.af.silhouette_overlay --board <dir> --subject over_body \\
        --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def alpha_of(fp):
    return np.asarray(Image.open(fp).convert("RGBA"))[:, :, 3] > 8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", required=True)
    ap.add_argument("--subject", default="over_body")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    board, out = Path(a.board).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    rep = {"schema": "af-silhouette-overlay/1",
           "subject": a.subject,
           "legend": {"grey": "both", "red": "master only (lost)",
                      "green": "candidate only (gained)"},
           "share_basis": "percentage of the MASTER's silhouette area",
           "cameras": {}}
    made = []
    for mfp in sorted(board.glob("*__master__silhouette.png")):
        cam = mfp.name.split("__")[0]
        cfp = board / ("%s__%s__silhouette.png" % (cam, a.subject))
        if not cfp.is_file():
            continue
        m, c = alpha_of(mfp), alpha_of(cfp)
        if m.shape != c.shape:
            raise SystemExit("REFUSED: %s and %s differ in size"
                             % (mfp.name, cfp.name))
        img = np.zeros(m.shape + (3,), dtype=np.uint8)
        both = m & c
        img[both] = (120, 120, 125)
        img[m & ~c] = (215, 40, 40)
        img[c & ~m] = (40, 200, 70)
        p = out / ("%s__silhouette_overlay.png" % cam)
        Image.fromarray(img).save(p)
        made.append(p.name)
        area = int(m.sum())
        rep["cameras"][cam] = {
            "master_px": area,
            "candidate_px": int(c.sum()),
            "both_px": int(both.sum()),
            "lost_px": int((m & ~c).sum()),
            "gained_px": int((c & ~m).sum()),
            "lost_pct_of_master": round(100.0 * (m & ~c).sum()
                                        / max(area, 1), 3),
            "gained_pct_of_master": round(100.0 * (c & ~m).sum()
                                          / max(area, 1), 3)}
    if not rep["cameras"]:
        raise SystemExit("REFUSED: no matched silhouette pairs at %s" % board)
    worst = max(rep["cameras"].values(),
                key=lambda d: d["lost_pct_of_master"])
    rep["worst_lost_pct_of_master"] = worst["lost_pct_of_master"]
    rep["images"] = made
    rep["approves"] = "NOTHING."
    (out / "silhouette-overlay.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"cameras": len(rep["cameras"]),
                      "worst_lost_pct_of_master":
                          rep["worst_lost_pct_of_master"],
                      "images": len(made)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
