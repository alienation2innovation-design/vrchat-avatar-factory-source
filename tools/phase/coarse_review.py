"""Establish a convincing COARSE garment before finishing it (order 2026-10-24).

The writer's `<piece>.prefit.npz` is the rest shape before the bake (UV seams, albedo, normal).  Finishing work (the Blender bake, textures, trim) is not spent on a visibly failed coarse shape, so:

    python -m tools.phase.coarse_review <piece_dir> render [--out DIR] [--stage prefit|final]   host measurements + matched OPAQUE CLAY boards (isolated and on the body) in front / side / back / three-quarter, then a contact
                                                                 sheet [approved reference | isolated clay | clay on the body] per view for the reviewer.  Diagnostic clay: it inspects SHAPE only (materials are
                                                                 judged on the baked candidate; geometry, shading and texture defects are diagnosed separately).
    python -m tools.phase.coarse_review <piece_dir> gate        exits 1 with the reasons unless both the prefit and final bytes are REVIEWED in contracts/pipeline/visual-observations.jsonl (every required view
                                                                 looked at, no open SERIOUS defect, lineage not stalled).

`s6t_post bake` calls `require_reviewed` first: no review of both exact stages, no bake. Contact sheets carry their own identity linking the original renderer receipts and approved references. A measurement never substitutes for a view_review (tools/phase/visual_review.py).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

LINEAGE = "lord-z/trousers/f-series"
BODY = "C:/s/z1/lod-z2.npz"
BODY_BLEND = "C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/lord-z-asm-v5i-ship-z2d.blend"
PACK = "assets/reference/lord-z/outfit-packs/void-pharaoh-v1/"
REFERENCES = {"front": PACK + "refined/B2_trousers.jpg", "back": PACK + "refined/B2_trousers.jpg", "side": PACK + "A_left.jpg", "threeq": PACK + "A_threequarter.jpg"}
SOLO = [{"name": "solo_front", "target": [0, 0, 0.62], "dir": [0, -1, 0.1], "dist": 6, "ortho_scale": 1.15}, {"name": "solo_side", "target": [0, 0, 0.62], "dir": [-1, 0, 0.05], "dist": 6, "ortho_scale": 1.15},
        {"name": "solo_back", "target": [0, 0.05, 0.62], "dir": [0, 1, 0.1], "dist": 6, "ortho_scale": 1.15}, {"name": "solo_threeq", "target": [0, 0, 0.62], "dir": [-0.7, -0.7, 0.2], "dist": 6, "ortho_scale": 1.15}]
FULL = [{"name": "full_front", "target": [0, 0, 0.5], "dir": [0, -1, 0.1], "dist": 6, "ortho_scale": 1.25}, {"name": "full_side", "target": [0, 0, 0.5], "dir": [-1, 0, 0.05], "dist": 6, "ortho_scale": 1.25},
        {"name": "full_back", "target": [0, 0.05, 0.5], "dir": [0, 1, 0.1], "dist": 6, "ortho_scale": 1.25}, {"name": "full_threeq", "target": [0, 0, 0.5], "dir": [-0.7, -0.7, 0.2], "dist": 6, "ortho_scale": 1.25}]
VIEW_OF = {"front": "front", "side": "side", "back": "back", "threeq": "threeq"}
# close-ups (cycle 3): waist, crotch and tail opening, isolated and on the body, same orthographic cameras for every candidate so before/after are matched
CLOSE = [{"name": "waist_front", "target": [0, 0, 0.98], "dir": [0, -1, 0.1], "ortho_scale": 0.55}, {"name": "waist_back", "target": [0, 0.08, 0.98], "dir": [0, 1, 0.1], "ortho_scale": 0.55},
         {"name": "crotch_front", "target": [0, -0.02, 0.80], "dir": [0, -1, 0.1], "ortho_scale": 0.45}, {"name": "crotch_below", "target": [0, 0, 0.78], "dir": [0.0, -0.45, -0.9], "ortho_scale": 0.45},
         {"name": "tail_back", "target": [0, 0.12, 0.92], "dir": [0, 1, 0.12], "ortho_scale": 0.38}, {"name": "tail_side", "target": [0, 0.12, 0.92], "dir": [-1, 0, 0.05], "ortho_scale": 0.38},
         {"name": "tail_threeq", "target": [0, 0.10, 0.92], "dir": [-0.7, 0.7, 0.25], "ortho_scale": 0.38}]


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prefit_sha(d, piece="trousers"):
    p = Path(d) / (piece + ".prefit.npz")
    if not p.is_file():
        raise FileNotFoundError("no %s: the coarse shape does not exist yet" % p)
    return sha256_file(p)


def require_reviewed(d, piece="trousers", lineage=LINEAGE, repo=None):
    """Require both the prefit and the current final geometry before the bake."""
    from tools.phase import visual_review as VR
    sha = prefit_sha(d, piece)
    probs = VR.advancement_problems(sha, lineage, repo, component=piece)
    if probs:
        raise PermissionError("BAKE REFUSED: the coarse shape %s has no passing visual review: %s" % (sha[:12], " | ".join(probs)))
    require_final_reviewed(d, piece, lineage, repo)
    return sha


def require_final_reviewed(d, piece="trousers", lineage=LINEAGE, repo=None):
    """A prefit review never transfers to bytes moved by post-fit operations."""
    from tools.phase import visual_review as VR
    p = Path(d) / (piece + ".npz")
    if not p.is_file():
        raise FileNotFoundError("no final candidate: %s" % p)
    sha = sha256_file(p)
    probs = VR.advancement_problems(sha, lineage, repo, component=piece)
    if probs:
        raise PermissionError("BAKE/FINALIZE REFUSED: final candidate %s requires its own review: %s" % (sha[:12], " | ".join(probs)))
    return sha


def host_measures(d, piece="trousers", stage="prefit"):
    """Shelf/pinch/ledge outline and the rim on the prefit bytes (no UV, no texture needed)."""
    from tools.phase import trousers_instruments as TI
    from tools.phase import visual_defects as VD
    from tests.unit.pipeline import trousers_fixtures as X          # the one loader of the real body and its parts (the tail root and the dressed parts)
    candidate = candidate_path(d, piece, stage)
    z = np.load(candidate)
    V, F = z["V"].astype(float), z["F"]
    BV, BF, parts, txy = X.load_body()
    keep = np.zeros(len(BV), bool)
    for n in TI.KEEP_PARTS:
        keep |= parts[n]
    rim = TI.rim_profile(V, F, min_z=0.5)
    out = {"candidate_sha256": sha256_file(candidate), "stage": stage, "rim": None if rim is None else {"z_min": rim["z_min"], "z_max": rim["z_max"]}}
    out["T15_transition_defects"] = VD.transition_defects(V, F, rim["z_min"], exclude_xy=txy, body=(BV, BF, keep)) if rim else {"pass": False, "status": "UNMEASURED", "problem": "no waist rim"}
    return out


def candidate_path(d, piece, stage):
    if stage not in ("prefit", "final"):
        raise ValueError("stage must be prefit or final")
    return Path(d) / (piece + (".prefit.npz" if stage == "prefit" else ".npz"))


def render(d, piece="trousers", out_root=None, stage="prefit"):
    """Clay boards of the prefit mesh (isolated and with the body) and the reviewer's contact sheets.  One Blender writer: render_board goes through the registered launcher and its queue."""
    from tools.phase import render_board as RB
    d = Path(d)
    out = Path(out_root) if out_root else d / ("coarse-review" if stage == "prefit" else "final-shape-review")
    out.mkdir(parents=True, exist_ok=True)
    spec_base = {"res": [900, 1100], "samples": 16, "body_blend": BODY_BLEND, "body": BODY, "pieces": [{"npz": str(candidate_path(d, piece, stage).resolve())}]}
    res = {}
    for name, views in (("solo", SOLO), ("full", FULL)):
        spec = {**spec_base, "out": str(out / name), "views": [{**v, "reference": str(Path(REFERENCES[v["name"].split("_", 1)[1]]).resolve())} for v in views], **({"hide_body": True} if name == "solo" else {})}      # the isolated board really is the garment alone (it used to draw the body too)
        (out / name).mkdir(exist_ok=True)
        p = out / name / "spec.in.json"
        p.write_text(json.dumps(spec, indent=1), encoding="utf-8", newline="\n")
        res[name] = RB.render(str(p), True)
    sheets = contact_sheets(out, res)
    meas = host_measures(d, piece, stage)
    (out / "host_measures.json").write_text(json.dumps(meas, indent=1, default=float), encoding="utf-8", newline="\n")
    return {"dir": str(out), "sheets": sheets, "measures": meas}


def fitted_source_preview(d, piece="trousers", dest=None):
    """The shell the retopology followed, textured: source-fit REPLAYED on the saved split-vertex source (trousers.source.npz carries the UV).  The writer's own hybrid/fitted arrays are indexed by its welded order, which a re-weld of
    the saved float32 source does not reproduce, so the stage function is applied again (deterministic, the intent plan's source_fit_law) in this weld order and the displacement put back on the split vertices.  A scratch npz for a
    DIAGNOSTIC preview; nothing new is decided here.  Returns the path, or None when the attempt saved no source."""
    from tools.phase import intent_plan as IP
    from tools.phase import s6t_run as T
    d = Path(d)
    src = d / (piece + ".source.npz")
    if not src.is_file():
        return None
    z = np.load(src)
    W, inv, G = T.weld_map(z["V"].astype(float), z["F"])
    used, inv2 = np.unique(G.ravel(), return_inverse=True)
    hV, hF = W[used], inv2.reshape(-1, 3)
    body = np.load(BODY)
    V1, _ = T.source_fit(hV, hF, body["V"].astype(float), body["F"], T.body_parts(), law=IP.SOURCE_FIT_LAW)
    Wf = W.copy()
    Wf[used] = V1
    dest = Path(dest) if dest else d / (piece + ".fitted_source_preview.npz")
    np.savez(dest, V=Wf[inv].astype(np.float32), F=z["F"], UV=z["UV"])
    return dest


def render_source(d, piece="trousers", out=None, base=None, solo=False):
    """SOURCE-MATERIAL preview boards (DIAGNOSTIC): the Meshy-textured fitted source shell, isolated and on the body, four views.  Uses the shell after source-fit when the attempt got that far, else the saved source."""
    from tools.phase import render_board as RB
    d = Path(d)
    out = Path(out) if out else d / "coarse-review"
    base = base or {"res": [900, 1100], "samples": 16, "body_blend": BODY_BLEND, "body": BODY}
    alb = d / (piece + "_source_albedo.png")
    shell = fitted_source_preview(d, piece, out / (piece + ".fitted_source_preview.npz")) or (d / (piece + ".source.npz"))
    res = {}
    if not (Path(shell).is_file() and alb.is_file()):
        return res
    for name, views, hide in ((("source_solo", SOLO, True),) if solo else ()) + (("source_full", FULL, False),):
        spec = {**base, "pieces": [{"npz": str(Path(shell).resolve()), "albedo": str(alb.resolve())}], "out": str(out / name), "views": [{**v, "name": v["name"].replace("solo", "srcsolo").replace("full", "srcfull")} for v in views], **({"hide_body": True} if hide else {})}
        (out / name).mkdir(parents=True, exist_ok=True)
        p = out / name / "spec.in.json"
        p.write_text(json.dumps(spec, indent=1), encoding="utf-8", newline="\n")
        res[name] = RB.render(str(p), True)
    return res


def render_extra(d, piece="trousers", out_root=None, stage="prefit", textured=True):
    """Close-ups of the clay candidate (isolated and on the body) and, when the writer left its fitted source shell and albedo, the SOURCE-MATERIAL preview: the dense fitted source (the Meshy surface as fitted, before the retopology and
    the bake) with its own albedo, four views isolated and on the body.  All DIAGNOSTIC boards; one Blender writer through the queue.  Returns {name: render identity}."""
    from tools.phase import render_board as RB
    d = Path(d)
    out = Path(out_root) if out_root else d / ("coarse-review" if stage == "prefit" else "final-shape-review")
    base = {"res": [900, 1100], "samples": 16, "body_blend": BODY_BLEND, "body": BODY}
    res = {}
    cand = {"pieces": [{"npz": str(candidate_path(d, piece, stage).resolve())}]}
    for name, kind, tgt in (("close_solo", "solo", None), ("close_full", "full", None)):
        views = [{**v, "name": "%s_%s" % (kind, v["name"]), "dist": 6} for v in CLOSE]
        spec = {**base, **cand, "out": str(out / name), "views": views, **({"hide_body": True} if kind == "solo" else {})}
        (out / name).mkdir(parents=True, exist_ok=True)
        p = out / name / "spec.in.json"
        p.write_text(json.dumps(spec, indent=1), encoding="utf-8", newline="\n")
        res[name] = RB.render(str(p), True)
    res.update(render_source(d, piece, out, base))
    return res


def compose_sheet(reference, solo, full):
    """Deterministic pixels, also checked when a sheet is consumed as evidence."""
    from PIL import Image, ImageDraw
    tiles = []
    for title, path in (("approved reference (%s)" % Path(reference).name, reference),
                        ("isolated clay (DIAGNOSTIC)", solo), ("on the body clay (DIAGNOSTIC)", full)):
        with Image.open(path) as image:
            im = image.convert("RGB")
        tiles.append((title, im.resize((max(1, int(im.width * 900 / im.height)), 900))))
    sheet = Image.new("RGB", (sum(im.width for _, im in tiles), 924), (24, 24, 24))
    dr = ImageDraw.Draw(sheet)
    x = 0
    for title, im in tiles:
        sheet.paste(im, (x, 24))
        dr.text((x + 6, 6), title, fill=(255, 255, 255))
        x += im.width
    return sheet


def contact_sheets(out, res):
    from tools.phase.review_binding import file_ref
    out = Path(out)
    candidates = [{c["npz_sha256"] for c in res[k].get("components", [])} for k in ("solo", "full")]
    if len(candidates[0]) != 1 or candidates[0] != candidates[1]:
        raise ValueError("contact sheets require the same single candidate in isolated and assembled renders")
    sheets = {}
    for view in ("front", "side", "back", "threeq"):
        rendered = {}
        for kind in ("solo", "full"):
            f = [v["file"] for v in res[kind]["views"] if v["name"] == "%s_%s" % (kind, view)]
            if len(f) != 1:
                raise ValueError("contact sheet requires one %s_%s image" % (kind, view))
            rendered[kind] = f[0]
        sheet = compose_sheet(REFERENCES[view], rendered["solo"], rendered["full"])
        p = out / ("sheet_%s.png" % view)
        sheet.save(p)
        binding = {"schema": "af-review-sheet/1", "candidate_sha256": next(iter(candidates[0])), "view": view,
                   "image": file_ref(p), "reference": file_ref(REFERENCES[view]),
                   "renders": [{"identity": file_ref(out / kind / "identity.json"), "view": "%s_%s" % (kind, view)} for kind in ("solo", "full")]}
        p.with_suffix(".identity.json").write_text(json.dumps(binding, indent=1), encoding="utf-8", newline="\n")
        sheets[view] = str(p)
    return sheets


def main(argv):
    d, verb = argv[0], argv[1]
    if verb == "render":
        r = render(d, out_root=argv[argv.index("--out") + 1] if "--out" in argv else None,
                   stage=argv[argv.index("--stage") + 1] if "--stage" in argv else "prefit")
        print(json.dumps({"sheets": r["sheets"], "T15": {k: r["measures"]["T15_transition_defects"].get(k) for k in ("status", "max_abs_slope", "worst_z", "shelf_heights", "pinches", "ledges")}}, indent=1, default=float))
        return 0
    if verb == "source":
        r = render_source(d, out=argv[argv.index("--out") + 1] if "--out" in argv else None)
        print(json.dumps({k: [v["file"] for v in x["views"]] for k, x in r.items()}, indent=1))
        return 0
    if verb == "extra":
        r = render_extra(d, out_root=argv[argv.index("--out") + 1] if "--out" in argv else None, stage=argv[argv.index("--stage") + 1] if "--stage" in argv else "prefit")
        print(json.dumps({k: [v["file"] for v in x["views"]] for k, x in r.items()}, indent=1))
        return 0
    if verb == "gate":
        try:
            sha = require_reviewed(d)
        except (PermissionError, FileNotFoundError) as exc:
            print(exc)
            return 1
        print("REVIEWED", sha)
        return 0
    print("usage: <piece_dir> render [--stage prefit|final] [--out DIR] | extra [--stage ..] [--out DIR] | gate")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
