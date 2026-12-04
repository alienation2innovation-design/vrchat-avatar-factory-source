"""Changed-pixel board for a matched before/after stage namespace.

Gary 2026-09-21: "Add a displacement/XOR or highlighted changed-vertex
board so future six-vertex repairs are actually visible." For every view
and treatment that has BOTH a before and an after tile with the same
camera block, emit: after | |after-before| x8 | changed pixels (>2/255)
in red over after | before/after overlay. Host-side, PIL, deterministic;
writes ONE board + a JSON of counts beside the receipt.

    python -m tools.af.changed_pixels_board --namespace builds/_work/lord-z-phase2/<op> [--views pendant,pendant-side]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", required=True)
    ap.add_argument("--views", default="pendant,pendant-side,jewellery")
    ap.add_argument("--treatments", default="wireframe,clay,textured")
    ap.add_argument("--threshold", type=int, default=2)
    args = ap.parse_args(argv)
    ns = Path(args.namespace).resolve()
    receipt = json.loads((ns / "receipt.json").read_text(encoding="utf-8"))
    boards = receipt.get("boards") or {}
    rows = []
    for view in [v for v in args.views.split(",") if v]:
        for tr in [t for t in args.treatments.split(",") if t]:
            b = boards.get(f"before|candidate|{view}|{tr}"); a = boards.get(f"after|candidate|{view}|{tr}")
            if not (b and a):
                continue
            cb, ca = b.get("block", {}), a.get("block", {})
            if any(cb.get(k) != ca.get(k) for k in ("location", "rotation_euler", "target")):
                rows.append({"view": view, "treatment": tr, "skipped": "camera blocks differ; not matched"}); continue
            rows.append({"view": view, "treatment": tr, "before": b["path"], "after": a["path"]})
    if not rows:
        print(json.dumps({"result": "REFUSED", "why": "no matched before/after tiles in the receipt"})); return 1
    T = 420; stats = []
    drawn = [r for r in rows if "before" in r]
    board = Image.new("RGB", (4 * T + 50, len(drawn) * (T + 30) + 40), (18, 18, 20)); d = ImageDraw.Draw(board)
    d.text((10, 8), f"CHANGED-PIXEL BOARD {ns.name}: after | |after-before| x8 | changed (>{args.threshold}/255) in RED over after | before green / after magenta", fill=(230, 230, 230))
    for i, r in enumerate(drawn):
        y = 40 + i * (T + 30)
        b = np.asarray(Image.open(r["before"]).convert("RGB")).astype(int); a = np.asarray(Image.open(r["after"]).convert("RGB")).astype(int)
        diff = np.abs(a - b); changed = diff.max(axis=2) > args.threshold
        ys, xs = np.nonzero(changed); bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if changed.any() else None
        hl = a.copy().astype(np.uint8); hl[changed] = (255, 40, 40)
        xor = np.zeros_like(a, dtype=np.uint8); xor[..., 1] = b.mean(axis=2); xor[..., 0] = a.mean(axis=2); xor[..., 2] = a.mean(axis=2)
        for j, t in enumerate((a.astype(np.uint8), np.clip(diff * 8, 0, 255).astype(np.uint8), hl, xor)):
            board.paste(Image.fromarray(t).resize((T, T), Image.LANCZOS), (10 + j * (T + 10), y))
        d.text((10, y + T + 4), f"{r['view']} {r['treatment']}: changed {int(changed.sum())} of {changed.size} px ({100 * changed.mean():.2f}%), bbox {bbox}", fill=(200, 200, 200))
        stats.append({"view": r["view"], "treatment": r["treatment"], "changed_pixels": int(changed.sum()), "fraction": round(float(changed.mean()), 5), "bbox_xyxy": bbox,
                      "before_sha256": hashlib.sha256(Path(r["before"]).read_bytes()).hexdigest(), "after_sha256": hashlib.sha256(Path(r["after"]).read_bytes()).hexdigest()})
    out = ns / f"review-changed-pixels-{ns.name}.png"; board.save(out)
    doc = {"schema": "af-changed-pixels-board/1", "namespace": str(ns), "threshold": args.threshold, "rows": stats + [r for r in rows if "skipped" in r],
           "board": {"path": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}, "approves": "NOTHING."}
    (ns / f"review-changed-pixels-{ns.name}.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"result": "WRITTEN", "board": str(out), "rows": len(stats)}, indent=1)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
