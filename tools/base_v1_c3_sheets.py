"""BASE-v1 candidate 3: matched blueprint / Meshy source / candidate sheets (textured, clay, wireframe), whole views and region close-ups.

    python -m tools.base_v1_c3_sheets --candidate <dir with textured|clay|wire/matched-<view>.png> --meshy <meshy-mv-1 dir> --plates <blueprint dir> --out <dir>

All three columns go through the SAME frozen cameras (cameras.json), so every crop box is identical across columns.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

H, W = 3072, 2048
CAM = {}


def box(view, u0, u1, z0, z1):
    tx, ty, tz, mm = CAM["tx"], CAM["ty"], CAM["tz"], CAM["mm"]
    f = {"front": lambda u: u - tx, "back": lambda u: -(u - tx), "left": lambda u: u - ty, "right": lambda u: -(u - ty)}[view]
    xs = sorted([W / 2 + f(u0) / mm, W / 2 + f(u1) / mm])
    return (int(xs[0]), int(H / 2 - (z1 - tz) / mm), int(xs[1]), int(H / 2 - (z0 - tz) / mm))


def font(sz):
    try:
        return ImageFont.truetype("arial.ttf", sz)
    except Exception:
        return ImageFont.load_default()


PELVIS = "PELVIS = AUTHORED transition geometry between the wrapped regions; what lies under the shorts is UNPROVEN, not recovered from Meshy"
REGIONS = [
    ("whole-front", "front", (-0.75, 0.75, 0, 1.93), "WHOLE BODY front", ""), ("whole-left", "left", (-0.35, 0.45, 0, 1.93), "WHOLE BODY left", ""),
    ("whole-back", "back", (-0.75, 0.75, 0, 1.93), "WHOLE BODY back", ""), ("whole-right", "right", (-0.45, 0.35, 0, 1.93), "WHOLE BODY right", ""),
    ("torso", "front", (-0.30, 0.30, 0.95, 1.48), "TORSO front", ""), ("back", "back", (-0.30, 0.30, 0.95, 1.48), "BACK", ""),
    ("pelvis-front", "front", (-0.28, 0.28, 0.62, 1.10), "PELVIS front", PELVIS), ("pelvis-back", "back", (-0.28, 0.28, 0.62, 1.10), "PELVIS back", PELVIS),
    ("neck", "front", (-0.20, 0.20, 1.36, 1.62), "NECK join front", ""), ("neck-side", "left", (-0.15, 0.20, 1.36, 1.62), "NECK join side", ""),
    ("shoulder-left", "front", (0.10, 0.50, 1.10, 1.46), "SHOULDER / upper-arm join, left", ""), ("shoulder-left-back", "back", (0.10, 0.50, 1.10, 1.46), "SHOULDER join, left, back", ""),
    ("wrist-left", "front", (0.42, 0.76, 0.74, 1.06), "WRIST left (retained Lord Z; Meshy hand is diagnostic only)", ""), ("wrist-right", "front", (-0.76, -0.42, 0.74, 1.06), "WRIST right (retained Lord Z)", ""),
    ("hip-left", "left", (-0.22, 0.26, 0.62, 1.12), "HIP / glute side, left", PELVIS), ("ankle-left", "front", (0.06, 0.28, 0.0, 0.30), "ANKLE join, left", ""),
    ("ankle-left-side", "left", (-0.14, 0.20, 0.0, 0.30), "ANKLE join, left, side", ""), ("tail-root", "left", (0.02, 0.30, 0.70, 1.14), "TAIL ROOT, left side", ""),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--meshy", required=True)
    ap.add_argument("--plates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cand_label", default="CANDIDATE 3")
    a = ap.parse_args(argv)
    cam = json.loads((Path(a.plates) / "cameras.json").read_text("utf-8"))
    CAM.update(tx=cam["target_world_m"][0], ty=cam["target_world_m"][1], tz=cam["target_world_m"][2], mm=cam["millimetres_per_pixel"] / 1000.0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cand, meshy, plates = Path(a.candidate), Path(a.meshy), Path(a.plates)
    index = []
    for name, view, (u0, u1, z0, z1), label, note in REGIONS:
        bx = box(view, u0, u1, z0, z1)
        rows = []
        for mode in ("textured", "clay", "wire"):
            plate = Image.open(plates / f"variant-A-{view}.png").convert("RGB").crop(bx) if mode == "textured" else None
            if mode == "wire":
                src = None
            else:
                src = Image.open(meshy / "renders" / f"{mode}-{view}.png").convert("RGB").crop(bx)
            cim = Image.open(cand / mode / f"matched-{view}.png").convert("RGB").crop(bx)
            rows.append((mode, plate, src, cim))
        ch = 700 if not name.startswith("whole") else 900
        cw = int(rows[0][3].size[0] * ch / rows[0][3].size[1])
        pad = 78
        sheet = Image.new("RGB", (cw * 3, pad + ch * 3), (255, 255, 255))
        d = ImageDraw.Draw(sheet)
        d.text((8, 6), f"{label}   |   frozen cameras.json cameras, identical crop in every cell", fill=(0, 70, 0), font=font(22))
        if note:
            d.text((8, 34), note, fill=(190, 0, 0), font=font(18))
        for c, t in enumerate(("APPROVED BLUEPRINT PLATE (image, not geometry)", "MESHY SOURCE (registered, body-authority reference only)", f"{a.cand_label} (exact verified candidate)")):
            d.text((c * cw + 8, 58), t, fill=(0, 0, 0), font=font(16))
        for r, (mode, plate, src, cim) in enumerate(rows):
            y = pad + r * ch
            for c, im in enumerate((plate, src, cim)):
                if im is None:
                    d.rectangle((c * cw, y, c * cw + cw - 1, y + ch - 1), fill=(235, 235, 235))
                    d.text((c * cw + 10, y + ch // 2), "n/a (image plate)" if c == 0 else "n/a (337k-triangle source; no wire)", fill=(90, 90, 90), font=font(18))
                else:
                    sheet.paste(im.resize((cw, ch)), (c * cw, y))
                d.text((c * cw + 8, y + 4), mode.upper(), fill=(255, 255, 0), font=font(18)) if im is not None else None
        p = out / f"{name}.png"
        sheet.save(p)
        index.append({"id": name, "view": view, "label": label, "file": p.name, "pelvis_authored_note": bool(note)})
    (out / "index.json").write_bytes((json.dumps(index, indent=1) + "\n").encode())
    print(len(index), "sheets")


if __name__ == "__main__":
    main()
