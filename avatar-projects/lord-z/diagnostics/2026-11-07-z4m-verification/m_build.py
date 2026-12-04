"""Matched z4i / z4m motion and pose sheets from Unity frames; published to Studio's history as a saved comparison."""
import hashlib, json, re, shutil, subprocess, sys, tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from factory.avatar import livepreview as LP
repo = Path(".").resolve(); B = Path(r"C:/Projects/vrchat-avatar-factory/builds"); A = B / "_avatar"; R = B / "_missions/lord-z/repairs/lz-trouser-silhouette"
PID = "pv-z4m-trouser-motion"; P = B / "_preview/lord-z"; EV = P / (PID + ".evidence"); EV.mkdir(parents=True, exist_ok=True)
FF = shutil.which("ffmpeg")
FONT = ImageFont.truetype("arial.ttf", 20); BIG = ImageFont.truetype("arialbd.ttf", 24); SM = ImageFont.truetype("arial.ttf", 15)
rows = {t: json.load(open(A / f"lord-z-ship-{t}/motion-review/side/garment.json"))["transition"] for t in ("z4i", "z4m")}
BOX = {"side": (110, 170, 410, 620), "front": (110, 170, 410, 620), "threeq": (90, 170, 430, 620)}
NAME = {"w0": "left heel strike", "w1": "left loading", "w2": "passing", "w3": "right heel strike", "w4": "right loading", "w5": "passing", "rest": "rest", "lhip60": "left hip 60", "rhip60": "right hip 60"}
CW, CH = 340, 500


def tile(tag, v, i):
    return Image.open(A / f"lord-z-ship-{tag}/motion-review/{v}/seq/{i:03d}.png").convert("RGB").crop(BOX[v]).resize((CW, CH), Image.LANCZOS)


def frame(i):
    W = CW * 3 + 40; H = CH * 2 + 130
    im = Image.new("RGB", (W, H), (24, 26, 32)); d = ImageDraw.Draw(im); r = rows["z4m"][i]; ri = rows["z4i"][i]
    d.text((12, 8), f"{NAME[r['from']]} → {NAME[r['to']]}", font=BIG, fill="white"); d.text((W - 150, 12), f"frame {i+1}/110", font=SM, fill=(170, 170, 170))
    for rw, (tag, rr, label, col) in enumerate((("z4i", ri, "z4i (rollback)", (170, 200, 255)), ("z4m (new, awaiting your review)", r, "z4m (new, awaiting your review)", (150, 240, 180)))):
        tt = tag.split()[0]; y = 42 + rw * (CH + 45); beh = rr["piece_behind_host_fraction"] * 100
        d.text((12, y), f"{label}   banner behind trousers {beh:.1f} %", font=FONT, fill=col)
        for c, v in enumerate(("front", "threeq", "side")):
            im.paste(tile(tt, v, i), (10 + c * (CW + 10), y + 30))
    return im


tmp = Path(tempfile.mkdtemp(prefix="z4m"))
for i in range(110):
    frame(i).save(tmp / f"{i:03d}.png")
vid = A / "lord-z-ship-z4m/motion-review"
def enc(start, count, fps, name):
    com = [FF, "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", str(start), "-i", str(tmp / "%03d.png"), "-frames:v", str(count)]
    subprocess.run(com + ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(vid / (name + ".mp4"))], check=True)
    subprocess.run(com + ["-vf", "scale=860:-1", "-c:v", "libwebp_anim", "-loop", "0", "-quality", "70", str(EV / (name + ".webp"))], check=True)
enc(0, 60, 10, "01-walk-cycle-slow"); enc(0, 60, 30, "02-walk-cycle-about-walking-speed"); enc(60, 50, 10, "03-rest-to-hip-60-and-back")
shutil.rmtree(tmp)


def still(name, srcs, poses, views, cell=400):
    im = Image.new("RGB", (cell * 2 * len(views), (int(cell * 620 / 520) + 24) * len(poses)), "white"); d = ImageDraw.Draw(im)
    for r_, p in enumerate(poses):
        for v_, v in enumerate(views):
            for c_, (lab, base) in enumerate(srcs(p)):
                f = base / f"{p}_{v}.png"; x = (2 * v_ + c_) * cell; y = r_ * (int(cell * 620 / 520) + 24)
                d.text((x + 4, y + 3), f"{lab} {p} {v}" + ("" if f.is_file() else " NOT CAPTURED"), font=SM, fill="black")
                if f.is_file():
                    t = Image.open(f).convert("RGB").resize((cell, int(cell * 620 / 520)), Image.LANCZOS); im.paste(t, (x, y + 24))
    im.save(EV / (name + ".png")); im.resize((im.width * 2 // 3, im.height * 2 // 3)).convert("RGB").save(Path(sys.argv[1]) / "z4lv" / (name + ".jpg"), quality=88)


wi, st, mid = A / "lord-z-ship-z4i/regression/walk", A / "lord-z-ship-z4i/captures/stills", A / "lord-z-ship-z4i-fxdiag/before-images"; zm = A / "lord-z-ship-z4m/verification"
walk = lambda p: (("z4i", wi if (wi / f"{p}_front.png").is_file() else st), ("z4m", zm))
stills = lambda p: (("z4i", st), ("z4m", zm))
raises = lambda p: (("z4i diag", mid), ("z4m", zm))
still("04-rest-and-walk-w1-w2", walk, ["rest", "w1", "w2"], ["front", "threeq", "side"])
still("05-walk-w0-w3-w5", walk, ["w0", "w3", "w5"], ["close_front", "close_side", "threeq"])
still("06-raises-hip30-45-60", raises, ["lhip30", "lhip45", "lhip60"], ["close_front", "close_side", "threeq"])
still("07-deep-crouch-sit-hip90", stills, ["crouch", "sit", "lhip90"], ["front", "side", "threeq"])
ident = LP.identity(product="lord-z", lineage="lord-z/base-v1/clothing-ready/ship", app="UNITY", kind="REVIEW_ONLY", candidate_path=str(R / "attempt-12.blend"), candidate_sha256=hashlib.sha256((R / "attempt-12.blend").read_bytes()).hexdigest(),
                    source_path=str(B / "_unity/lord-z-ship-z4m/Assets/LordZ/Model/lord-z.fbx"), source_sha256=hashlib.sha256((B / "_unity/lord-z-ship-z4m/Assets/LordZ/Model/lord-z.fbx").read_bytes()).hexdigest(), stage="z4i-vs-z4m-trouser-motion", operation_id="z4m-trouser-motion", app_project_path=str(B / "_unity/lord-z-ship-z4m"), unity_prefab="Assets/LordZ/Prefabs/LordZ_Ship_z4m_rt.prefab")
idf = P / (PID + ".identity.json")
if not idf.exists():
    idf.write_text(json.dumps({"preview_id": PID, "identity": ident, "banner": "REVIEW ONLY - Unity frames side by side, saved; not approval", "controls": [], "review_dependencies": []}, indent=2), encoding="utf-8", newline="\n")
    for e in ({"event": "PREPARING", "preview_id": PID, "identity": ident}, {"event": "AVAILABLE", "preview_id": PID, "opened": False}, {"event": "CLOSED", "preview_id": PID, "disposition": "SAVED_COMPARISON", "reason": "matched motion and pose comparison from saved Unity frames"}):
        LP._append(repo, "lord-z", e)
print(sorted(f.name for f in EV.iterdir()))
