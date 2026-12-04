"""The clay wrist review packet: target | d45 | new, labelled, verified.

    python -m tools.af.wrist_clay_packet --run <staging dir> --out <dir>

Composes, from ONE wrist-clay-silhouette run (its receipt, its parent
render receipt and the boards they list):

  * 01  final target | d45 | new -- full front, textured
  * 02  d45 | new -- full three-quarter, textured, and full front clay
  * 03+ per side and view (dorsal, palm, side, oblique, cuff edge):
        a crop of the TARGET's wrist (reference only -- a different,
        generated camera), then d45 | new in clay (the decision
        surface), textured, and wireframe (supplemental)

Every sheet is stamped with the candidate hash, the parent hash and the
treatment of each panel. Every image is opened and hashed; a board whose
bytes no longer match its render receipt refuses the packet. The target
comparison is answered by `factory.qa.reviewevidence` on the real files
(gate 10); close-up verdicts are Gary's (gate 11 stays UNMEASURED).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

TARGET_REL = "assets/reference/lord-beeruz/lord-z-final-target-2026-09-24.png"
TARGET_SHA = "df1d92626aad7b7632c6ae08aee363d217cc171bc97a0ff1a83e5c5b8e34f3c1"
#: Where each wrist sits in the 900x900 target (viewer-left is the
#: character's RIGHT arm). Crops are display only -- never evidence.
TARGET_WRIST_CROP = {"Right": (70, 380, 330, 640), "Left": (570, 380, 830, 640)}
VIEWS = ("dorsal", "palm", "side", "oblique")
PANEL = 560
BG = (246, 246, 248)
INK = (20, 20, 24)


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _verified(row):
    """Open the board, re-hash it against its receipt row, or refuse."""
    path = Path(row["path"])
    if not path.is_file():
        raise SystemExit(f"REFUSED: {path} is listed but absent")
    if _sha(path) != row["sha256"]:
        raise SystemExit(f"REFUSED: {path} no longer matches its receipt")
    img = Image.open(path)
    img.load()
    return img.convert("RGB")


def _panel(img, caption, sub):
    img = img.copy()
    img.thumbnail((PANEL, PANEL))
    tile = Image.new("RGB", (PANEL, PANEL + 64), BG)
    tile.paste(img, ((PANEL - img.width) // 2, 64 + (PANEL - img.height) // 2))
    d = ImageDraw.Draw(tile)
    d.text((10, 6), caption, fill=INK, font=_font(22))
    d.text((10, 36), sub, fill=(90, 90, 96), font=_font(15))
    return tile


def _sheet(title, footer, panels, out):
    w = PANEL * len(panels) + 16 * (len(panels) + 1)
    h = PANEL + 64 + 150
    sheet = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((16, 12), title, fill=INK, font=_font(28))
    for i, p in enumerate(panels):
        sheet.paste(p, (16 + i * (PANEL + 16), 56))
    y = 56 + PANEL + 72
    for line in footer:
        d.text((16, y), line, fill=(60, 60, 66), font=_font(15))
        y += 20
    sheet.save(out)
    return {"path": str(out), "sha256": _sha(out),
            "panels": len(panels), "title": title}


def build(run_dir, out_dir):
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    stage = next((run_dir / n for n in ("stage-wrist-cuff-rebuild",
                                        "stage-wrist-clay-silhouette")
                  if (run_dir / n / "receipt.json").is_file()), None)
    if stage is None:
        raise SystemExit(f"REFUSED: no wrist stage receipt under {run_dir}")
    receipt_path = stage / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    parent_path = Path(receipt["parent_render_receipt"])
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    cand_sha = receipt["candidate"]["sha256"]
    if _sha(receipt["candidate"]["path"]) != cand_sha:
        raise SystemExit("REFUSED: the candidate .blend no longer matches its receipt")
    parent_sha = parent["candidate"]["sha256"]
    if _sha(parent["candidate"]["path"]) != parent_sha:
        raise SystemExit("REFUSED: the parent .blend no longer matches its receipt")
    target = REPO_ROOT / TARGET_REL
    if _sha(target) != TARGET_SHA:
        raise SystemExit("REFUSED: the target image is not the bound final target")
    target_img = Image.open(target).convert("RGB")
    out_dir.mkdir(parents=True, exist_ok=True)

    new = {r["view"] + "|" + r["treatment"]: r for r in receipt["images"].values()}
    old = {r["view"] + "|" + r["treatment"]: r for r in parent["images"].values()}
    refused = receipt["verdict"] not in ("CLAY_CANDIDATE_BUILT",
                                         "CUFF_REBUILD_CANDIDATE_BUILT")
    tag_new = (f"REFUSED DIAGNOSTIC {cand_sha[:12]}" if refused
               else f"NEW {cand_sha[:12]}")
    tag_old = f"d45 {parent_sha[:12]} (VISUAL_REFUSED)"
    footer = [
        f"candidate {cand_sha}   parent d45 {parent_sha}",
        f"final target {TARGET_SHA} -- REFERENCE-ONLY appearance authority; "
        f"a single generated image, NOT the same camera as any render",
        "clay is the decision surface. Texture was NOT re-authored: textured "
        "panels show d45's paint on the new shape.",
        f"verdict {receipt['verdict']} (refusals: {'; '.join(receipt['refusals']) or 'none'}); "
        "nothing here is a visual approval -- Gary rules.",
    ]
    sheets = []

    def two(key, title, name, extra=None):
        panels = list(extra or [])
        for tag, table in ((tag_old, old), (tag_new, new)):
            view, treatment = key.split("|")
            panels.append(_panel(_verified(table[key]), tag,
                                 f"{view} -- {treatment.upper()}"))
        sheets.append(_sheet(title, footer, panels, out_dir / name))

    two("full-front|textured", "Target | d45 | new -- full front, textured",
        "01-target-d45-new-front-textured.png",
        extra=[_panel(target_img, "FINAL TARGET df1d9262",
                      "reference only -- generated image")])
    two("full-three-quarter|textured", "d45 | new -- three-quarter, textured",
        "02a-d45-new-three-quarter-textured.png")
    two("full-front|clay", "d45 | new -- full front, clay",
        "02b-d45-new-front-clay.png")
    two("full-three-quarter|clay", "d45 | new -- three-quarter, clay",
        "02c-d45-new-three-quarter-clay.png")
    n = 3
    for side in ("Left", "Right"):
        crop = target_img.crop(TARGET_WRIST_CROP[side]).resize((520, 520))
        tpanel = _panel(crop, f"TARGET {side} wrist (crop)",
                        "reference only -- different camera")
        for view in VIEWS + ("cuffedge",):
            vname = (f"wrist-{side}-{view}" if view != "cuffedge"
                     else f"cuffedge-{side}-dorsal")
            for treatment in ("clay", "textured", "wireframe"):
                key = f"{vname}|{treatment}"
                if key not in new or key not in old:
                    continue
                extra = [tpanel] if treatment != "wireframe" else []
                two(key, f"{side} wrist -- {view} -- {treatment} "
                         f"(d45 | new, same camera)",
                    f"{n:02d}-{side}-{view}-{treatment}.png", extra=extra)
                n += 1

    from factory.qa import reviewevidence as RE
    evidence = {}
    for side in ("Left", "Right"):
        row = new.get(f"wrist-{side}-dorsal|clay")
        claim = {"schema": RE.SCHEMA, "target_image": str(target),
                 "target_presentation": RE.TARGET_PRESENTATION,
                 "candidate_blend": receipt["candidate"]["path"],
                 "candidate_image": row["path"] if row else None,
                 "candidate_receipt": str(receipt_path),
                 "region": f"wrist-{side}"}
        ok, measured = RE.verify_comparison(claim)
        evidence[side] = {"claim": claim, "verified": bool(ok),
                          "measured": measured}
    packet = {
        "schema": "af-lord-z-wrist-clay-packet/1",
        "run": str(run_dir),
        "candidate": receipt["candidate"],
        "parent": parent["candidate"],
        "target": {"path": TARGET_REL, "sha256": TARGET_SHA,
                   "presentation": "REFERENCE_ONLY_APPEARANCE_AUTHORITY"},
        "receipt": {"path": str(receipt_path), "sha256": _sha(receipt_path)},
        "parent_receipt": {"path": str(parent_path), "sha256": _sha(parent_path)},
        "sheets": sheets,
        "gate_10_target_comparison": evidence,
        "gate_11_closeups": {"status": "UNMEASURED",
                             "why": "close-up verdicts are Gary's"},
        "approves": "NOTHING",
    }
    (out_dir / "packet.json").write_text(
        json.dumps(packet, indent=2, default=str) + "\n", encoding="utf-8",
        newline="\n")
    return packet


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("af-wrist-clay-packet")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    packet = build(args.run, args.out)
    print(json.dumps({"sheets": len(packet["sheets"]),
                      "gate_10": {s: e["verified"] for s, e in
                                  packet["gate_10_target_comparison"].items()},
                      "out": args.out}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
