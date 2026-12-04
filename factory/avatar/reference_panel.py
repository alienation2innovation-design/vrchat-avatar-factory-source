"""Reference-image panels for judge-a (Meshy-images order R1): for every board view, the candidate render is paired with the Meshy design image of the same view (calibrated plate window, exact world
framing) and judge-a is asked whether they match.  Determinism is the prescreen rule's: a panel is keyed by the pixels of the pair, an unchanged pair inherits its verdict, a FAIL is re-run twice more and the
majority stands (factory.avatar.prescreen_rule.apply_rule).  Reported as advisory except where judge-a names an ANATOMY mismatch (wrong shape, a missing or extra part), which is the one hard blocker.

Generic by construction (R4): the images come from `factory.avatar.reference_images.binding(avatar)` (the source-authority binding), the views from the board's own view list; nothing here names a region or an avatar.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from factory.avatar import prescreen_rule as PR, reference_images as RI

HEADER = ("You are comparing a 3D build against the approved Meshy DESIGN image of the same avatar. Each file is ONE image: on the LEFT the Meshy design image of this view (the truth), on the RIGHT the candidate clay "
          "render of the same view and world window (clay has no colour, so ignore colour, eye colour and the black shorts/garments in the design). Does the candidate match the Meshy design in this view? List any feature present "
          "in one but not the other (a bump, a mark, a missing or extra part, a shape difference). Answer PASS if the candidate matches the design or differs only in colour, clay shading or fine surface noise. Answer FAIL only for a "
          "difference of FORM, and begin <where> with 'ANATOMY:' if it is a wrong shape or a missing/extra part, or with 'LOCAL:' if it is a local feature (a bump, mark, crease) present in one image but not the other.")


HAND_HEADER = HEADER + (" THIS PANEL SHOWS A HAND. Finger POSE is not anatomy: the rest pose is the rig's business (VRChat poses the fingers from the rig and animations), so IGNORE how the fingers are spread, curled, bent or angled and whether the hand hangs, "
                        "splays or points. Compare only the hand's SHAPE: the number of digits, their relative lengths, their thickness, the palm's proportions, the claws. If the only difference is pose, answer PASS and begin your note with 'POSE:'. "
                        "Answer FAIL (begin <where> with 'ANATOMY:') only if the digit count, length ratios or thickness differ.")
HAND_VIEW_MARKERS = ("hand",)


def is_hand_panel(name: str) -> bool:
    return any(m in name for m in HAND_VIEW_MARKERS)


def _window(view, at, ortho_m, res, cameras, plate):
    w, h = res
    long_side = max(w, h)
    mm = float(cameras["views"][view]["millimetres_per_pixel"]) / 1000.0
    cx, cy = RI.project(at, view, cameras)[0]
    half_w, half_h = ortho_m * w / long_side / mm / 2.0, ortho_m * h / long_side / mm / 2.0
    return plate.crop((int(round(cx - half_w)), int(round(cy - half_h)), int(round(cx + half_w)), int(round(cy + half_h)))).resize((w, h), Image.LANCZOS)


def pair_image(design: Image.Image, render: Image.Image, label: str, height=560):
    d = design.convert("RGB")
    r = render.convert("RGB")
    s = height / d.height
    d = d.resize((int(d.width * s), height))
    r = r.resize((int(r.width * s), height))
    out = Image.new("RGB", (d.width + r.width + 6, height + 22), (30, 30, 34))
    out.paste(d, (0, 22))
    out.paste(r, (d.width + 6, 22))
    ImageDraw.Draw(out).text((4, 4), f"{label} | LEFT: Meshy design   RIGHT: candidate clay", fill=(235, 235, 235))
    return out


def board_views(board_dir: Path):
    bj = board_dir / "board.json"
    if bj.is_file():
        return json.loads(bj.read_text("utf-8"))["views"]
    rv = board_dir / "reference_views.json"
    return json.loads(rv.read_text("utf-8")) if rv.is_file() else []


def build_pairs(board_dir, out_dir=None, *, avatar="lord-z", row="cand_geo") -> dict:
    """{view name: {'image': pair png, 'render': pair png, 'plate_view': ..., 'design_sha256': ...}} for every axis-aligned board view that has a candidate row render."""
    board_dir = Path(board_dir)
    out_dir = Path(out_dir or board_dir / "reference")
    out_dir.mkdir(parents=True, exist_ok=True)
    bind = RI.binding(avatar)
    cams = bind["cameras"]
    plates = {v: Image.open(bind["plates"][v]["path"]).convert("RGB") for v in RI.VIEWS}
    panels = {}
    for vw in board_views(board_dir):
        eye, at = np.asarray(vw["eye"], float), np.asarray(vw["at"], float)
        d = eye - at
        d = d / max(np.linalg.norm(d), 1e-9)
        if np.abs(d).max() < 0.9:                                   # not looking along an axis: no plate of that view
            continue
        pv = RI.view_for_normal(d)
        rp = board_dir / "rows" / f"{vw['name']}__{row}.png"
        if not rp.is_file():
            continue
        render = Image.open(rp)
        design = _window(pv, at, float(vw["ortho"]), render.size, cams, plates[pv])
        pair = pair_image(design, render, f"{vw['name']} ({pv} plate)")
        p = out_dir / f"ref_{vw['name']}.png"
        pair.save(p)
        panels[f"ref_{vw['name']}"] = {"image": p, "render": p, "plate_view": pv, "design_sha256": bind["plates"][pv]["sha256"]}
    return panels


def run(board_dir, *, candidate, store_path, cwd, avatar="lord-z", only=None) -> dict:
    """Judge-a on every reference panel of a board.  Returns {'verdict', 'panels', 'blocking_anatomy', 'advisory_fails'}; the store is updated."""
    panels = build_pairs(board_dir, avatar=avatar)
    if only:
        panels = {k: v for k, v in panels.items() if k in only}
    if not panels:
        return {"verdict": "NO_REFERENCE_PANELS", "panels": {}, "blocking_anatomy": [], "advisory_fails": []}
    store = PR.load_store(store_path)
    images = {k: str(v["image"]) for k, v in panels.items()}
    j_body = PR.claude_panel_judge(HEADER, images, cwd=cwd, add_dir=Path(board_dir))
    j_hand = PR.claude_panel_judge(HAND_HEADER, images, cwd=cwd, add_dir=Path(board_dir))

    def judge(names):                                                    # E3 rule: hand panels are judged on SHAPE with pose ignored; everything else as before
        out = {}
        hands = [n for n in names if is_hand_panel(n)]
        rest = [n for n in names if not is_hand_panel(n)]
        if rest:
            out.update(j_body(rest))
        if hands:
            out.update(j_hand(hands))
        return out
    rule = PR.apply_rule(panels, store, judge, candidate=f"reference:{candidate}")
    PR.save_store(store_path, store)
    anat, adv, pose = [], [], []
    for n, r in rule["panels"].items():
        if r["verdict"] != "FAIL":
            continue
        js = r.get("judgements", [])
        majority_anatomy = sum(1 for j in js if str(j.get("where", "")).strip().lower().startswith("anatomy")) * 2 > len(js)
        majority_pose = sum(1 for j in js if str(j.get("where", "")).strip().lower().startswith("pose")) * 2 > len(js)
        if is_hand_panel(n) and majority_pose:
            pose.append(n)                                               # pose differences are informational, never blocking (E3)
        else:
            (anat if majority_anatomy else adv).append(n)
    return {"verdict": "REFERENCE_ANATOMY_MISMATCH" if anat else ("REFERENCE_PASS" if not adv else "REFERENCE_PASS_WITH_NOTES"), "panels": rule["panels"], "blocking_anatomy": anat, "advisory_fails": adv, "pose_informational": pose,
            "changed": rule["changed"], "inherited": rule["inherited"]}
