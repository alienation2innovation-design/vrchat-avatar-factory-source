"""S6-T post-fit verbs for one trousers candidate directory (bake -> exposure ID renders -> detectors -> production boards).  Registered launchers only (blender_lock.run_registered through the existing tools).

    python -m tools.phase.s6t_post <piece_dir> bake|expo|checks|boards [--views full|detail|both] [--diagnostic]
    `bake` is refused until `python -m tools.phase.coarse_review <piece_dir> gate` passes (recorded reviews of the coarse and current geometry).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

BODY = "C:/s/z1/lod-z2.npz"
BODY_BLEND = "C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/lord-z-asm-v5i-ship-z2d.blend"
BAKE = Path(__file__).resolve().parent / "s2_bake.py"
BLENDER = r"C:\Tools\Blender\4.5.12\blender.exe"

VIEWS_FULL = [{"name": "full_front", "target": [0, 0, 0.5], "dir": [0, -1, 0.1], "dist": 6, "ortho_scale": 1.25}, {"name": "full_side", "target": [0, 0, 0.5], "dir": [-1, 0, 0.05], "dist": 6, "ortho_scale": 1.25},
              {"name": "full_back", "target": [0, 0.05, 0.5], "dir": [0, 1, 0.1], "dist": 6, "ortho_scale": 1.25}]
VIEWS_DETAIL = [{"name": "front", "target": [0, 0, 0.8], "dir": [0, -1, 0.15], "dist": 6, "ortho_scale": 0.9}, {"name": "waist", "target": [0, -0.1, 0.92], "dir": [0.15, -1, 0.25], "dist": 6, "ortho_scale": 0.75},
                {"name": "threeq", "target": [-0.05, 0, 0.8], "dir": [-0.7, -0.7, 0.25], "dist": 6, "ortho_scale": 0.9}, {"name": "side", "target": [0, 0, 0.8], "dir": [-1, 0, 0.1], "dist": 6, "ortho_scale": 0.9},
                {"name": "back", "target": [0, 0.05, 0.85], "dir": [0, 1, 0.2], "dist": 6, "ortho_scale": 0.8}]


def bake(d, piece="trousers", res=2048):
    from factory.avatar import blender_lock as BL
    from tools.phase import coarse_review as CR
    d = Path(d)
    CR.require_reviewed(d, piece=piece)  # direct callers must pass the same geometry review as the CLI
    spec = {"hi": str(d / (piece + ".source.npz")), "lo": str(d / (piece + ".npz")), "albedo": str(d / (piece + "_source_albedo.png")), "out_dir": str(d), "piece": piece, "res": res, "cage": 0.02, "ray": 0.06}
    (d / "bake.spec.json").write_text(json.dumps(spec), encoding="utf-8")
    with open(d / "bake.log", "w") as f:
        r = BL.run_registered([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(BAKE), "--", str(d / "bake.spec.json")], label="s6t_bake", wait=True, stdout=f, stderr=subprocess.STDOUT, text=True)
    if r.returncode == 0:                                  # attach the bake's UVs (seams split) and re-stamp the receipt: the FINAL bytes are the ones the receipt names
        from tools.phase import s2_garment_derive as SD
        rec = SD.finalize(piece, d)
        print("finalize: albedo_hit_share %.4f normal_nonflat %.4f" % (rec["bake_hits"]["albedo_hit_share"], rec["bake_hits"]["normal_nonflat_share"]))
    return r.returncode


def boards(d, views, out_name, piece="trousers", diagnostic=False, res=(900, 1400), samples=24):
    from tools.phase import render_board as RB
    d = Path(d)
    views = [dict(view) for view in views]
    if piece == "trousers":
        from tools.phase import coarse_review as CR
        for view in views:
            name = view["name"].removeprefix("full_").removeprefix("solo_")
            if name in CR.REFERENCES:
                view["reference"] = CR.REFERENCES[name]
    spec = {"out": str(d / out_name), "res": list(res), "samples": samples, "body_blend": BODY_BLEND, "body": BODY,
            "pieces": [{"npz": str(d / (piece + ".npz")), "albedo": str(d / (piece + "_albedo.png")), "normal": str(d / (piece + "_normal.png"))}], "views": views}
    return RB.render_spec_dict(spec, diagnostic) if hasattr(RB, "render_spec_dict") else _render(spec, diagnostic)


def _render(spec, diagnostic):
    from tools.phase import render_board as RB
    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    p = out / "spec.in.json"
    p.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    return RB.render(str(p), diagnostic)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("piece_dir")
    parser.add_argument("verb", choices=("bake", "expo", "checks", "boards"))
    parser.add_argument("--views", choices=("full", "detail", "both"), default="both")
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args(argv)
    d, verb = args.piece_dir, args.verb
    if verb == "bake":
        rc = bake(d)
        print("bake rc", rc)
        return rc
    elif verb == "expo":
        from tools.phase import s6t_expo as EX
        rc, out = EX.render(d)
        print(rc, out)
        return rc
    elif verb == "checks":
        from tools.phase import s6t_checks as CK
        rec = CK.main([d, "--id-dir", str(Path(d) / "exposure")])
        print("green", rec.get("green"))
        return 0 if rec.get("green") is True else 1
    elif verb == "boards":
        diag, which = args.diagnostic, args.views
        sfx = "-diag" if diag else ""
        if which in ("full", "both"):
            boards(d, VIEWS_FULL, "boards-full" + sfx, diagnostic=diag)
        if which in ("detail", "both"):
            boards(d, VIEWS_DETAIL, "boards" + sfx, res=(900, 1000), diagnostic=diag)
        return 0  # render_board raises on failure; no missing or failed render reaches here


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
