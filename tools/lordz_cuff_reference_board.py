"""Bind the v6 modeled-ornament cuff reference and make the image board Gary approves or refuses BEFORE any paid generation.

    python tools/lordz_cuff_reference_board.py --work <dir with ref-*.png from lordz_cuff_reference_proxy.py> [--repo <worktree>]

Copies the four view images (sent to a generation one image each, never as a collage) and the proxy scene into the packet's references/v6-modeled-ornament/,
records every hash in `views.json`, and writes a labelled board (the four views, the candidate04 target, the NO-GO candidate 1) for human review.  No network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PK = "avatar-projects/lord-z/generation-packets/cuff-1/references/v6-modeled-ornament"
VIEWS = [("front", "index 0, authoritative: one emblem cell facing the camera"), ("radial", "outer side of the same cuff"),
         ("ulnar", "body side of the same cuff"), ("back", "opposite side: two half cells")]


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--repo", default=str(ROOT))
    ap.add_argument("--target-strip", default="")
    ap.add_argument("--nogo-strip", default="")
    a = ap.parse_args(argv)
    from PIL import Image, ImageDraw
    work, out = Path(a.work), Path(a.repo) / PK
    out.mkdir(parents=True, exist_ok=True)
    views = []
    for i, (name, note) in enumerate(VIEWS):
        dst = out / f"cuff-ref-{i:02d}-{name}.png"
        shutil.copy(work / f"ref-{name}.png", dst)
        views.append({"id": name, "path": f"{PK}/{dst.name}", "sha256": sha(dst), "size": [1024, 1024], "note": note})
    shutil.copy(work / "proxy.blend", out / "reference-proxy.blend")
    shutil.copy(work / "proxy-report.json", out / "reference-proxy-report.json")
    board = Image.new("RGB", (2048, 1480), (30, 30, 34))
    d = ImageDraw.Draw(board)
    d.text((20, 10), "CUFF REFERENCE v6 - PENDING_GARY_REFERENCE_APPROVAL - modeled ornament, no wrap, no spacer, no leaf, open at both ends, one cuff per generation, never mirrored", fill=(255, 220, 90))
    d.text((20, 28), "Top row: the four views (front is image 0). Bottom: LEFT = candidate04 target appearance (flat material on a coarse band), RIGHT = cuff candidate 1 (NO-GO: decal ornament, bell flare). Paid generation is NOT authorised.", fill=(210, 210, 210))
    for i, v in enumerate(views):
        im = Image.open(Path(a.repo) / v["path"]).convert("RGB").resize((512, 512))
        board.paste(im, (i * 512, 50))
        d.text((i * 512 + 8, 56), f"{i}: {v['id'].upper()}", fill=(255, 255, 255))
    y = 580
    for k, strip in enumerate((a.target_strip, a.nogo_strip)):
        if strip and Path(strip).is_file():
            im = Image.open(strip).convert("RGB")
            im = im.resize((1024, int(im.height * 1024 / im.width)))
            board.paste(im, (k * 1024, y + 20))
            d.text((k * 1024 + 8, y), ["TARGET: Astral Diamond candidate04 (appearance authority; its own band is a smooth flat-material mesh)", "NO-GO: cuff candidate 1 (Codex): flat decal ornament + bell flare"][k], fill=(255, 255, 255))
    bp = out / "REFERENCE-BOARD.png"
    board.save(bp, optimize=True)
    rec = {"schema": "af-cuff-reference/1", "id": "v6-modeled-ornament", "status": "PENDING_GARY_REFERENCE_APPROVAL", "views": views, "board": {"path": f"{PK}/{bp.name}", "sha256": sha(bp)},
           "proxy": {"path": f"{PK}/reference-proxy.blend", "sha256": sha(out / "reference-proxy.blend"), "what": "REFERENCE_PROXY_RENDER: a picture to reproduce, not production geometry, not a candidate"},
           "camera": json.loads((out / "reference-proxy-report.json").read_text("utf-8"))["camera"]}
    (out / "views.json").write_text(json.dumps(rec, indent=1) + "\n", "utf-8")
    (out / ".gitattributes").write_text("*.json -text\n*.md -text\n")
    print(json.dumps({"views": [(v["id"], v["sha256"][:12]) for v in views], "board": rec["board"]["sha256"][:12]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
