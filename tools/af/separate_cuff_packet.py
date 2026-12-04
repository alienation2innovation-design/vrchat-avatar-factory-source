"""Review packet for the separate-cuff wrist line (Gary's 2026-09-25 reset).

Every rest sheet shows, under ONE camera per view: the bound final target
crop (reference only, different camera) | d45 (VISUAL_REFUSED) | the refused
ring-tube cuff | the new separate-cuff prototype. Every pose sheet shows
d45 | ring tube | new at the same pose and camera. Every image is re-hashed
against the receipt row that produced it, or the packet refuses.

    python -m tools.af.separate_cuff_packet --run <staging> --out <dir>

Approves nothing. Gary judges appearance.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.af import wrist_clay_packet as WP

REPO_ROOT = WP.REPO_ROOT
POSES = ("wrist_bend_30", "wrist_bend_55", "fist", "spread")


def build(run_dir, out_dir):
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    stage = run_dir / "stage-wrist-separate-cuff"
    receipt_path = stage / "receipt.json"
    if not receipt_path.is_file():
        raise SystemExit(f"REFUSED: no separate-cuff receipt under {run_dir}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    cand = receipt["candidate"]
    if WP._sha(cand["path"]) != cand["sha256"]:
        raise SystemExit("REFUSED: the candidate .blend no longer matches its receipt")
    target = REPO_ROOT / WP.TARGET_REL
    if WP._sha(target) != WP.TARGET_SHA:
        raise SystemExit("REFUSED: the target image is not the bound final target")
    from PIL import Image
    target_img = Image.open(target).convert("RGB")
    out_dir.mkdir(parents=True, exist_ok=True)

    def table(rows):
        return {r["view"] + "|" + r["treatment"]: r for r in (rows or {}).values()}

    new, d45, ring = (table(receipt["images"]), table(receipt["parent_images"]),
                      table(receipt["compare_images"]))
    tag_new = ("REFUSED PROTOTYPE " if receipt["verdict"] == "REFUSED" else "NEW SEPARATE CUFF ") + cand["sha256"][:12]
    tag_d45 = "d45 %s (VISUAL_REFUSED)" % receipt["subject"]["sha256"][:12]
    tag_ring = ("RING TUBE %s (VISUAL_REFUSED)" % receipt["compare"]["sha256"][:12]
                if receipt.get("compare") else "RING TUBE (not rendered)")
    footer = [
        f"new {cand['sha256']}   d45 {receipt['subject']['sha256']}"
        + (f"   ring tube {receipt['compare']['sha256']}" if receipt.get("compare") else ""),
        f"final target {WP.TARGET_SHA} -- REFERENCE-ONLY appearance authority; a single generated image, NOT the same camera",
        "the new cuff is a SEPARATE closed garment over the preserved d45 arm; wrap and purple wrist are material on the preserved surface",
        f"verdict {receipt['verdict']}; failed gates: {', '.join(receipt.get('failed_gates') or []) or 'none'}; "
        "nothing here is a visual approval -- Gary rules.",
    ]
    sheets = []

    def sheet(key, title, name, tables, extra=None):
        panels = list(extra or [])
        view, treatment = key.split("|")
        for tag, tab in tables:
            if key in tab:
                panels.append(WP._panel(WP._verified(tab[key]), tag, f"{view} -- {treatment.upper()}"))
        sheets.append(WP._sheet(title, footer, panels, out_dir / name))

    trio = ((tag_d45, d45), (tag_ring, ring), (tag_new, new))
    sheet("full-front|textured", "Target | d45 | ring tube | new -- full front, textured",
          "01-front-textured.png", trio,
          extra=[WP._panel(target_img, "FINAL TARGET df1d9262", "reference only -- generated image")])
    sheet("full-front|clay", "d45 | ring tube | new -- full front, clay", "02-front-clay.png", trio)
    sheet("full-three-quarter|textured", "d45 | ring tube | new -- three-quarter, textured",
          "03-three-quarter-textured.png", trio)
    n = 4
    for side in ("Left", "Right"):
        crop = target_img.crop(WP.TARGET_WRIST_CROP[side]).resize((520, 520))
        tpanel = WP._panel(crop, f"TARGET {side} wrist (crop)", "reference only -- different camera")
        for view in ("dorsal", "palm", "side", "oblique", "cuffedge"):
            vname = f"wrist-{side}-{view}" if view != "cuffedge" else f"cuffedge-{side}-dorsal"
            for treatment in ("textured", "clay", "wireframe"):
                key = f"{vname}|{treatment}"
                if key not in new:
                    continue
                sheet(key, f"{side} wrist -- {view} -- {treatment} (target | d45 | ring tube | new)",
                      f"{n:02d}-{side}-{view}-{treatment}.png", trio,
                      extra=[tpanel] if treatment != "wireframe" else [])
                n += 1
    poses = receipt.get("pose_images") or {}
    for pname in POSES:
        tabs = ((tag_d45, table(poses.get(pname + "|d45"))), (tag_ring, table(poses.get(pname + "|ringtube"))),
                (tag_new, table(poses.get(pname))))
        keys = sorted(table(poses.get(pname)).keys())
        for key in keys:
            view, treatment = key.split("|")
            sheet(key, f"POSE {pname} -- {view} -- {treatment} (d45 | ring tube | new)",
                  f"{n:02d}-pose-{pname}-{view}-{treatment}.png", tabs)
            n += 1
    packet = {"schema": "af-lord-z-separate-cuff-packet/1", "run": str(run_dir),
              "candidate": cand, "receipt": {"path": str(receipt_path), "sha256": WP._sha(receipt_path)},
              "target": {"path": WP.TARGET_REL, "sha256": WP.TARGET_SHA,
                         "presentation": "REFERENCE_ONLY_APPEARANCE_AUTHORITY"},
              "sheets": sheets, "approves": "NOTHING"}
    (out_dir / "packet.json").write_text(json.dumps(packet, indent=2, default=str) + "\n",
                                         encoding="utf-8", newline="\n")
    return packet


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("af-separate-cuff-packet")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    p = build(a.run, a.out)
    print(json.dumps({"sheets": len(p["sheets"]), "out": a.out}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
