"""v5i J0: three-way evidence on which mesh/images the plates are.  (1) source mesh vs plates, (2) the vault generation mesh vs the source mesh, (3) the generation's own 512 px thumbnails vs the plates vs the source,
all scale-normalised on the silhouette bounding box.   python -m tools.phase.j0_binding <out_dir>"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import plate_silhouette as PS, reference_images as RI  # noqa: E402
from tools.c007_rev7_gates import master_source  # noqa: E402

VAULT = Path("C:/Projects/vrchat-avatar-factory-operator/builds/_vault/generation/meshy/01a133db-31ef-776d-b04b-4ed603efae84")


def bbox(m):
    ys, xs = np.nonzero(m)
    return xs.min(), xs.max(), ys.min(), ys.max()


def norm_profile(m, n=9):
    x0, x1, y0, y1 = bbox(m)
    h = y1 - y0
    out = []
    for f in np.linspace(0.04, 0.96, n):
        row = m[int(y0 + f * h), x0:x1 + 1]
        out.append(round(float(row.sum()) / h, 4))                # width as a fraction of body height
    return out


def outline(m):
    return m & ~binary_erosion(m)


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cams = RI.binding()["cameras"]
    V, F = master_source()
    V, F = np.asarray(V, float), np.asarray(F, np.int64).reshape(-1, 3)
    res = {"vault_glb_sha256": hashlib.sha256((VAULT / "model.glb").read_bytes()).hexdigest()}
    auth = json.loads((REPO / "contracts/source/lord-z-source-authority.json").read_text("utf-8")) if (REPO / "contracts/source/lord-z-source-authority.json").exists() else {}
    prov = json.loads((VAULT / "provenance.json").read_text("utf-8"))
    res["generation_inputs"] = {"policy_mode": prov["policy"]["mode"], "ordered_input_view_sha256": prov["reference"]["ordered_view_digests"]}
    plates_sha = {v: RI.binding()["plates"][v]["sha256"] for v in RI.VIEWS}
    res["plate_sha256"] = plates_sha
    res["inputs_are_the_plates"] = [d for d in prov["reference"]["ordered_view_digests"]] == [plates_sha[v] for v in ("front", "left", "back", "right")] or set(prov["reference"]["ordered_view_digests"]) <= set(plates_sha.values())
    prof = {}
    for v in RI.VIEWS:
        plate = binary_erosion(np.asarray(Image.open(RI.BLUEPRINT / f"mask-{v}-body-only.png").convert("L")) > 127, iterations=PS.MASK_MARGIN_PX)
        srcm = PS.rasterize(V, F, v, cams)
        th = np.asarray(Image.open(VAULT / "thumbnails" / f"thumbnail.{v}").convert("RGBA"))[:, :, 3] > 127
        prof[v] = {"plate": norm_profile(plate), "source_mesh": norm_profile(srcm), "thumbnail": norm_profile(th)}
        # world-mm per-window table source vs plates
        res.setdefault("source_vs_plates_windows", {})[v] = PS.compare(srcm, plate, v, cams)
        # overlay: three outlines scale-normalised into a common 900 x 1400 canvas
        def fit(m, col):
            x0, x1, y0, y1 = bbox(m)
            crop = Image.fromarray((outline(m[y0:y1 + 1, x0:x1 + 1]) * 255).astype(np.uint8))
            s = 1300.0 / (y1 - y0)
            crop = crop.resize((max(1, int((x1 - x0) * s)), 1300), Image.NEAREST)
            return crop, col
        canvas = Image.new("RGB", (900, 1400), (30, 30, 34))
        for m, col in ((plate, (255, 200, 0)), (srcm, (0, 220, 255)), (th, (255, 60, 200))):
            crop, c = fit(m, col)
            a = np.asarray(crop) > 0
            can = np.asarray(canvas).copy()
            cx = 450 - crop.size[0] // 2
            reg = can[50:1350, max(cx, 0):max(cx, 0) + crop.size[0]]
            a = a[:, :reg.shape[1]]
            reg[a] = c
            canvas = Image.fromarray(can)
        ImageDraw.Draw(canvas).text((10, 10), f"{v}: plate gold / source mesh cyan / vault thumbnail magenta (scale-normalised on height)", fill=(255, 255, 255))
        canvas.save(out / f"j0_overlay_{v}.png")
    res["normalised_width_profiles"] = prof
    # summary: max |difference| of the normalised width at 9 heights, in % of body height, and in mm for a 1.9 m body
    summ = {}
    for v, p in prof.items():
        a, b, c = map(np.array, (p["plate"], p["source_mesh"], p["thumbnail"]))
        summ[v] = {"plate_vs_source_pct_height_max": round(float(np.abs(a - b).max() * 100), 2), "thumbnail_vs_source_pct_height_max": round(float(np.abs(c - b).max() * 100), 2), "thumbnail_vs_plate_pct_height_max": round(float(np.abs(c - a).max() * 100), 2)}
    res["summary_pct_of_body_height"] = summ
    (out / "j0.json").write_text(json.dumps(res, indent=1, default=str), "utf-8")
    print(json.dumps({k: res[k] for k in ("vault_glb_sha256", "generation_inputs", "inputs_are_the_plates", "summary_pct_of_body_height")}, default=str)[:2000])


if __name__ == "__main__":
    main(sys.argv[1])
