"""v5i J0 outcome: re-run the body comparison against the generation's own preview images (the thumbnails) instead of the blueprint plates (which were the generation's INPUT, not its output).
Normalised width profiles (candidate vs thumbnail, % of body height) for the near-axis views, and judge-a panels thumbnail-vs-render.  python -m tools.phase.j0_rebind <geom_dir> <out_dir>"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import plate_silhouette as PS, prescreen_rule as PR, reference_images as RI, reference_panel as RP  # noqa: E402
from tools.phase.j0_binding import VAULT, bbox, norm_profile  # noqa: E402


def _run_blender(cmd, **kw):
    """Every Blender job registers itself in the capacity-one lock (factory/avatar/blender_lock.py) so a writer that has to wait knows what it is waiting for."""
    from factory.avatar import blender_lock as _BL
    return _BL.run_registered(cmd, label=f"{Path(__file__).stem}", **kw)


def main(geom, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(geom) / "asm-v5.npz")
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    cams = RI.binding()["cameras"]
    res = {}
    for v in ("front", "left", "back", "right"):
        cm = PS.rasterize(V, F, v, cams)
        th = np.asarray(Image.open(VAULT / "thumbnails" / f"thumbnail.{v}").convert("RGBA"))[:, :, 3] > 127
        a, b = np.array(norm_profile(cm)), np.array(norm_profile(th))
        res[v] = {"candidate": a.round(4).tolist(), "thumbnail": b.round(4).tolist(), "max_abs_diff_pct_height": round(float(np.abs(a - b).max() * 100), 2), "p50_abs_diff_pct_height": round(float(np.median(np.abs(a - b)) * 100), 2)}
    (out / "thumbnail-widths.json").write_text(json.dumps(res, indent=1), "utf-8")
    print({k: (v["max_abs_diff_pct_height"], v["p50_abs_diff_pct_height"]) for k, v in res.items()})
    # candidate renders at the same framing for the panels
    np.savez(out / "cand.npz", V=V, F=F)
    views = [{"name": n, "target": [0, 0, 0.95], "dir": d, "dist": 6, "ortho_scale": 2.3} for n, d in (("front", [0, -1, 0]), ("back", [0, 1, 0]), ("left", [1, 0, 0]))]
    (out / "render.json").write_text(json.dumps({"out": str(out / "renders"), "res": [600, 900], "objects": [{"npz": str(out / "cand.npz"), "name": "body", "color": [0.82, 0.82, 0.84]}], "views": views}))
    r = _run_blender([r"C:\Tools\Blender\4.5.12\blender.exe", "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(REPO / "tools/phase/render_npz.py"), "--", str(out / "render.json")], capture_output=True, text=True)
    assert "RENDERED" in r.stdout, r.stdout[-300:]
    panels = {}
    for n in ("front", "back", "left"):
        th = Image.open(VAULT / "thumbnails" / f"thumbnail.{n}").convert("RGBA")
        bg = Image.new("RGB", th.size, (255, 255, 255))
        bg.paste(th, mask=th.split()[3])
        x0, x1, y0, y1 = bbox(np.asarray(th)[:, :, 3] > 127)
        design = bg.crop((max(x0 - 20, 0), max(y0 - 20, 0), min(x1 + 20, 512), min(y1 + 20, 512))).resize((560 * 1, 840))
        render = Image.open(out / "renders" / f"{n}.png")
        pair = RP.pair_image(design, render, f"thumbnail_{n} (generation preview) vs candidate", height=840)
        p = out / f"ref_thumb_{n}.png"
        pair.save(p)
        panels[f"ref_thumb_{n}"] = {"image": p, "render": p}
    HEADER = ("Each file: LEFT the approved generation's own preview image of the character (it may be turned a little from a straight view), RIGHT a clay render of the 3D model. Compare PROPORTIONS and BODY SHAPE only: leg thickness, "
              "thigh and calf volume, tail, arm length, shoulder width, head size. Ignore viewing angle, shading, colour, the shorts and fine surface detail. Answer PASS if the body proportions match; FAIL and say what differs in <what> if a limb or the torso is clearly thicker or thinner or a different length.")
    store_p = REPO / "docs/r14/evidence/base-v1/candidate5/v5i/thumbnail-panels.json"
    store = PR.load_store(store_p)
    judge = PR.claude_panel_judge(HEADER, {k: str(v["image"]) for k, v in panels.items()}, cwd=out, add_dir=out)
    rule = PR.apply_rule(panels, store, judge, candidate="asm-v5h-vs-thumbnails")
    PR.save_store(store_p, store)
    jr = {k: {"verdict": v["verdict"], "says": str((v.get("judgements") or [{}])[0].get("reason"))[:300]} for k, v in rule["panels"].items()}
    (out / "thumbnail-judge.json").write_text(json.dumps(jr, indent=1), "utf-8")
    print(json.dumps(jr))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
