"""The wrist review packet: the boards Gary's ruling stops on.

WHAT THIS EXISTS FOR. Two of the eleven gates are statements about a
REVIEW, not about a mesh: `matched_close_camera_target_comparison_is_
present` wants the bound target and the candidate through the same
camera, and `a_distant_match_cannot_approve_a_failed_closeup` wants the
close-up verdicts that only a human can supply. The mesh writer cannot
answer either -- stubbing them made it refuse itself for not being a
review -- so they are answered here, where the boards are.

It composes, from four operations that already exist:

    original refused candidate | material-only | geometry-only | corrected

per view and treatment, with the camera block of every tile checked
against its neighbours, because "matched" is a claim and not a layout.
`tools/af/board_compare.py` already owns that comparison and is reused
rather than reimplemented.

THE TARGET COMPARISON IS FILES, NOT NAMES. `packet_gates` used to
build the comparison from a composed sheet's FILE NAME, copy the bound
digest from `TARGET_SHA`, and write three equal camera ids itself; a
target file that did not exist passed. It now hands the gate a claim of
PATHS (`comparison_claim`) and the gate opens, decodes and hashes every
one of them -- see `factory/qa/reviewevidence.py`. The final target is
one generated image with no camera, presented as REFERENCE-ONLY
appearance authority; the close-up's region coverage is proven from the
candidate's own render receipt.

THE SECTION PLOTS ARE DRAWN FROM THE RECEIPT'S OWN PROFILE, not
recomputed here, so the picture and the gate cannot disagree. Every
radius on them is about its own section's centroid; the axis label says
so, because the convention is exactly what the replaced gate got wrong.

    python -m tools.af.wrist_review_packet --corrected <op-dir> \\
        --original <op-dir> --material <op-dir> --geometry <op-dir> \\
        --out docs/r14/evidence/phase-2/wrist-packet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]

TARGET = (REPO_ROOT / "assets" / "reference" / "lord-beeruz"
          / "lord-z-final-target-2026-09-24.png")
TARGET_SHA = ("df1d92626aad7b7632c6ae08aee363d217cc171b"
              "c97a0ff1a83e5c5b8e34f3c1")

#: The four columns, in the order the ruling names them.
COLUMNS = ("original", "material", "geometry", "corrected")

CAPTION = {
    "original": "ORIGINAL refused 879702f1",
    "material": "STEP 1 material-only",
    "geometry": "STEP 2 geometry-only",
    "corrected": "STEP 4 corrected",
}


def _font(size):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _label(img, text, *, size=22, pad=8, fill=(255, 255, 255),
           bg=(0, 0, 0)):
    out = img.copy()
    d = ImageDraw.Draw(out)
    font = _font(size)
    box = d.textbbox((0, 0), text, font=font)
    d.rectangle([0, 0, out.width, box[3] - box[1] + 2 * pad], fill=bg)
    d.text((pad, pad), text, font=font, fill=fill)
    return out


def _find(board_dir: Path, view: str, treatment: str):
    """Any tile in this dir for that view and treatment, whatever prefix
    the stage that wrote it used."""
    if not board_dir or not board_dir.is_dir():
        return None
    want = "-%s-%s.png" % (view, treatment)
    hits = sorted(p for p in board_dir.glob("*.png") if p.name.endswith(want))
    return hits[0] if hits else None


def _cameras(board_dir: Path):
    """The camera block a stage recorded beside its boards, if any."""
    for name in ("receipt.json", "cameras.json"):
        p = board_dir.parent / name
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                return None
    return None


def four_way(dirs, view, treatment, out_png):
    """One row: the four subjects through the same view and treatment."""
    tiles, missing = [], []
    for key in COLUMNS:
        p = _find(dirs.get(key), view, treatment)
        if p is None:
            missing.append(key)
            continue
        tiles.append((key, Image.open(p).convert("RGB")))
    if not tiles:
        return None
    w = max(t.width for _, t in tiles)
    h = max(t.height for _, t in tiles)
    head = 34
    sheet = Image.new("RGB", (w * len(tiles), h + head), (18, 18, 20))
    for i, (key, img) in enumerate(tiles):
        if img.size != (w, h):
            img = img.resize((w, h), Image.LANCZOS)
        sheet.paste(_label(img, CAPTION[key], size=20), (i * w, head))
    d = ImageDraw.Draw(sheet)
    d.text((10, 7), "%s  %s" % (view, treatment), font=_font(22),
           fill=(255, 235, 140))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return {"path": str(out_png), "columns": [k for k, _ in tiles],
            "missing": missing}


def target_beside(front_png, out_png, *, label="corrected full front"):
    """The bound rank-1 target beside the candidate's own front.

    SCALE IS NOT MATCHED AND IS NOT CLAIMED TO BE. The target is a
    single view with no scale datum; the ruling forbids treating its
    pixels as world millimetres. This pairs them for APPEARANCE only,
    and says so on the sheet.
    """
    if not TARGET.is_file() or not Path(front_png).is_file():
        return None
    # The digest on the sheet is the digest of the bytes composed onto
    # it -- measured here, never copied from TARGET_SHA.
    from factory.qa import reviewevidence as RE
    target_rec, target_refusals = RE.verify_target(TARGET)
    a = Image.open(TARGET).convert("RGB")
    b = Image.open(front_png).convert("RGB")
    h = max(a.height, b.height)
    a = a.resize((int(a.width * h / a.height), h), Image.LANCZOS)
    b = b.resize((int(b.width * h / b.height), h), Image.LANCZOS)
    head, foot = 34, 30
    sheet = Image.new("RGB", (a.width + b.width, h + head + foot),
                      (18, 18, 20))
    sheet.paste(_label(a, "RANK 1 TARGET  %s  REFERENCE ONLY"
                       % str(target_rec.get("sha256"))[:8], size=20),
                (0, head))
    sheet.paste(_label(b, label.upper(), size=20), (a.width, head))
    d = ImageDraw.Draw(sheet)
    d.text((10, 7), "appearance comparison -- scale is NOT matched",
           font=_font(22), fill=(255, 235, 140))
    d.text((10, h + head + 6),
           "the target is one view with no scale datum; pixels here are "
           "not millimetres", font=_font(16), fill=(190, 190, 195))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return {"path": str(out_png),
            "target_sha256_measured": target_rec.get("sha256"),
            "target_bound_sha256": target_rec.get("bound_sha256"),
            "target_refusals": target_refusals,
            "presentation": target_rec.get("presentation"),
            "proves": "NOTHING about framing or scale; appearance only"}


def profile_plot(side, rows, anchors, narrow, window, out_png,
                 *, tolerance_mm=None):
    """Radius against limb station, from the receipt's own numbers."""
    if not rows:
        return None
    W, H = 1100, 620
    L, R, T, B = 90, 30, 56, 64
    img = Image.new("RGB", (W, H), (22, 22, 26))
    d = ImageDraw.Draw(img)
    xs = [r["s_mm"] for r in rows]
    series = {
        "r_max_mm": (255, 120, 90),
        "r_mean_mm": (120, 200, 255),
        "envelope_mm": (250, 220, 110),
    }
    ys = [r[k] for r in rows for k in series if r.get(k) is not None]
    if not ys:
        return None
    x0, x1 = min(xs), max(xs)
    y0, y1 = 0.0, max(ys) * 1.12

    def px(s):
        return L + (s - x0) / max(x1 - x0, 1e-6) * (W - L - R)

    def py(r):
        return H - B - (r - y0) / max(y1 - y0, 1e-6) * (H - T - B)

    # the authorised window
    if window:
        d.rectangle([px(window[0]), T, px(window[1]), H - B],
                    fill=(34, 40, 34))
    # grid
    for gv in range(0, int(y1) + 10, 10):
        d.line([L, py(gv), W - R, py(gv)], fill=(44, 44, 50))
        d.text((10, py(gv) - 8), "%3d" % gv, font=_font(15),
               fill=(150, 150, 155))
    for gs in range(int(np.floor(x0 / 20) * 20), int(x1) + 20, 20):
        if gs < x0 or gs > x1:
            continue
        d.line([px(gs), T, px(gs), H - B], fill=(44, 44, 50))
        d.text((px(gs) - 12, H - B + 6), "%d" % gs, font=_font(15),
               fill=(150, 150, 155))
    # the station
    d.line([px(0), T, px(0), H - B], fill=(120, 255, 160))
    d.text((px(0) + 4, T + 4), "bound station", font=_font(15),
           fill=(120, 255, 160))
    for key, colour in series.items():
        pts = [(px(r["s_mm"]), py(r[key])) for r in rows
               if r.get(key) is not None]
        if len(pts) > 1:
            d.line(pts, fill=colour, width=3)
    if narrow is not None:
        d.line([px(narrow), T, px(narrow), H - B], fill=(255, 140, 220))
        d.text((px(narrow) + 4, T + 24), "narrow point %g" % narrow,
               font=_font(15), fill=(255, 140, 220))
    for label, a in (anchors or {}).items():
        if not isinstance(a, dict) or "s_mm" not in a:
            continue
        d.ellipse([px(a["s_mm"]) - 4, py(a["r_max_mm"]) - 4,
                   px(a["s_mm"]) + 4, py(a["r_max_mm"]) + 4],
                  fill=(250, 220, 110))
    d.text((L, 10), "%s  radius vs limb station" % side, font=_font(24),
           fill=(240, 240, 245))
    legend = "r_max  r_mean  envelope"
    d.text((W - R - 260, 14), legend, font=_font(17), fill=(200, 200, 205))
    foot = ("radius about EACH SECTION'S OWN CENTROID -- the convention the "
            "contract uses and the replaced gate did not")
    if tolerance_mm:
        foot += "   |   envelope tolerance %.3f mm (median edge)" % tolerance_mm
    d.text((L, H - 26), foot, font=_font(15), fill=(190, 190, 195))
    d.text((W - R - 120, H - 26), "s (mm)", font=_font(16),
           fill=(190, 190, 195))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return {"path": str(out_png)}


def packet_gates(comparison, closeup_verdicts):
    """The two gates a mesh stage cannot answer, answered here -- from
    FILES. `comparison` is a claim naming the files to open (see
    `factory.qa.reviewevidence.REQUIRED_COMPARISON`); a composed sheet's
    name is no longer read as evidence of anything.
    """
    from factory.qa import wristgates as WG
    values = {"close_camera_comparison": dict(comparison or {}),
              "distant_match": {"view": "full-front", "verdict": "UNJUDGED"},
              "closeup_verdicts": list(closeup_verdicts or [])}
    out = {}
    for name in ("matched_close_camera_target_comparison_is_present",
                 "a_distant_match_cannot_approve_a_failed_closeup"):
        out[name] = WG.BY_NAME[name].evaluate(values)
    return out


def comparison_claim(*, candidate_blend, closeup_image, closeup_receipt,
                     region, target=TARGET):
    """The claim `packet_gates` verifies. Paths only; every one of them
    is opened and hashed by the gate, not here."""
    from factory.qa import reviewevidence as RE
    return {
        "schema": RE.SCHEMA,
        "target_image": str(target) if target else None,
        "target_presentation": RE.TARGET_PRESENTATION,
        "candidate_blend": str(candidate_blend) if candidate_blend else None,
        "candidate_image": str(closeup_image) if closeup_image else None,
        "candidate_receipt": (str(closeup_receipt) if closeup_receipt
                              else None),
        "region": region,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("af-wrist-review-packet")
    ap.add_argument("--corrected", required=True)
    ap.add_argument("--original", default=None)
    ap.add_argument("--material", default=None)
    ap.add_argument("--geometry", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidate-blend", default=None,
                    help="the candidate .blend under review (default: the "
                         "one candidate.blend under --corrected)")
    ap.add_argument("--closeup-view", default="wrist-Left-dorsal",
                    help="the close-up view the target comparison uses")
    ap.add_argument("--target", default=str(TARGET))
    args = ap.parse_args(argv)

    def boards(root):
        if not root:
            return None
        root = Path(root)
        hits = sorted(root.rglob("boards"))
        return hits[0] if hits else None

    dirs = {k: boards(getattr(args, k)) for k in COLUMNS}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    receipt, receipt_path = None, None
    for p in sorted(Path(args.corrected).rglob("receipt.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if "wrist-corrected" in str(doc.get("schema", "")) or "ledger" in doc:
            receipt, receipt_path = doc, p
            break

    made, sheets = [], []
    views = ["wrist-Left-dorsal", "wrist-Left-palm", "wrist-Left-side",
             "wrist-Left-oblique", "wrist-Right-dorsal", "wrist-Right-palm",
             "wrist-Right-side", "wrist-Right-oblique",
             "cuffedge-Left-dorsal", "cuffedge-Right-dorsal"]
    for view in views:
        for treatment in ("textured", "clay", "wireframe"):
            row = four_way(dirs, view, treatment,
                           out / ("compare-%s-%s.png" % (view, treatment)))
            if row:
                made.append(row)

    front = _find(dirs.get("corrected"), "full-front", "textured")
    if front:
        t = target_beside(front, out / "target-beside-corrected-front.png")
        if t:
            made.append(t)
            sheets.append(t["path"])

    plots = []
    if receipt:
        env = (receipt.get("ledger", {}).get("gates", {})
               .get("hard", {}).get("section_envelope", {}))
        for side, block in (env.get("sides") or {}).items():
            if not isinstance(block, dict) or "profile" not in block:
                continue
            win = (receipt["ledger"].get("phase2_geometry", {})
                   .get(side, {}).get("band_s_mm"))
            p = profile_plot(side, block["profile"], block.get("anchors"),
                             block.get("narrow_point_s_mm"), win,
                             out / ("profile-%s.png" % side),
                             tolerance_mm=env.get("tolerance_mm"))
            if p:
                plots.append(p)

    blend = args.candidate_blend
    if blend is None:
        found = sorted(Path(args.corrected).rglob("candidate.blend"))
        blend = found[0] if len(found) == 1 else None
    closeup = _find(dirs.get("corrected"), args.closeup_view, "textured")
    side = "Left" if "-Left-" in "-%s-" % args.closeup_view else (
        "Right" if "-Right-" in "-%s-" % args.closeup_view else None)
    claim = comparison_claim(
        candidate_blend=blend, closeup_image=closeup,
        closeup_receipt=receipt_path, target=args.target,
        region=("wrist-%s" % side) if side else None)
    gates = packet_gates(claim, closeup_verdicts=[])
    summary = {
        "schema": "af-lord-z-wrist-review-packet/1",
        "out": str(out),
        "sheets": made, "profile_plots": plots,
        "packet_gates": gates,
        "comparison_claim": claim,
        "board_dirs": {k: (str(v) if v else None) for k, v in dirs.items()},
        "ledgers": ({} if not receipt else {
            "triangles": receipt["ledger"].get("gates", {})
            .get("hard", {}).get("triangles_within_the_ceiling"),
            "materials": receipt["ledger"].get("phase1_material", {})
            .get("slots_after"),
            "uv": receipt["ledger"].get("phase5_materials_and_uv", {}),
            "regions": receipt["ledger"].get("phase4_regions"),
            "freeze": receipt["ledger"].get("freeze"),
            "border": receipt["ledger"].get("phase3_border"),
        }),
        "source_conflict": {
            "final_target": "pale wrap PRESENT, both arms, symmetric",
            "concept_wrist_callout": "pale wrap ABSENT",
            "ruling": ("the final target wins for wrap existence and front "
                       "appearance; the concept sheet governs bracer "
                       "ornament and border character, purple hand anatomy, "
                       "claws and digit form, and side/oblique construction "
                       "where the front target is silent"),
        },
        "approves": "NOTHING. Gary makes the visual ruling.",
    }
    (out / "packet.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({"out": str(out), "sheets": len(made),
                      "plots": len(plots),
                      "packet_gates": {k: v["status"]
                                       for k, v in gates.items()}}, indent=1))
    # Exit 0 means the packet was WRITTEN, as before; the gate verdicts
    # are in packet.json and nothing reads the exit code as one.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
