"""Published evidence: Unity isolation sheets (real) and a clearly labelled PREDICTED shape comparison.  Also the prediction with z4i's calmer controller (no lift samples)."""
import hashlib, json, pickle, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw, ImageFont
S = Path(sys.argv[1]); d = pickle.load(open(S / "k_iso.pkl", "rb"))
src = open(S / "k_fix.py", encoding="utf-8").read()
exec(src[src.index('exec(open(S / "k_eval.py"'):src.index('print("calibration')])
from factory.avatar import livepreview as LP
B = Path(r"C:/Projects/vrchat-avatar-factory/builds"); DI = A / "lord-z-ship-z4i-fxdiag/trouser-isolation"
PID = "pv-trouser-bulge-diagnosis"; P_ = B / "_preview/lord-z"; EV = P_ / (PID + ".evidence"); EV.mkdir(parents=True, exist_ok=True)
F = lambda s, b=False: ImageFont.truetype("arialbd.ttf" if b else "arial.ttf", s)
D, info = design(25)
print("design", info)
# Unity numbers of the isolation: skin alone vs driven agree with the offline split
for p in ("w1", "w2", "w5"):
    a = np.fromfile(DI / f"driven/dump/{p}_driven_V.f32", "<f4").reshape(-1, 3); b = np.fromfile(DI / f"none/dump/{p}_none_V.f32", "<f4").reshape(-1, 3)
    print(p, "Unity: skin-only vs driven trousers max mm %.1f" % (np.linalg.norm(a[host] - b[host], axis=1).max() * 1000), "prominence side driven %.0f none %.0f" % (max(score(a.astype(float))["R side front"][0], score(a.astype(float))["L side front"][0]), max(score(b.astype(float))["R side front"][0], score(b.astype(float))["L side front"][0])))
# z4i controller weights
ri = {}
for f in (A / "lord-z-ship-z4i/regression/walk/garment.json", A / "lord-z-ship-z4i-fxdiag/before/garment.json"):
    for r in json.load(open(f))["poses"]:
        ri.setdefault(r["pose"], r)


def pose_with(p, Dm, rowsrc):
    w = {m[0]: float(m[1]) / 100 for m in re.findall(r"(Corr\w*_\w+)=([\d.]+)", rowsrc[p].get("driven_weights_over_0_5") or "")}
    P = bind + Dm
    for k, v in w.items():
        if k in keys:
            dk = keys[k]
            if k.startswith("Corr_Hip"):
                sign = 1 if k.endswith("_R") else -1
                dk = dk.copy(); own = np.intersect1d(np.where(np.sign(bind[:, 0]) == sign)[0], host); dk[own] = dk[own] - Dm[own]
            P = P + dk * v
    return skin(DUMPS[p], p, P)


print("with z4i's controller (no walking-angle banner lift), predicted behind % and side prominence:")
tab = {}
for p in ("rest", "w0", "w1", "w2", "w3", "w4", "w5", "lhip30", "lhip45", "lhip60", "rhip45", "rhip60"):
    if p not in ri:
        continue
    V0 = pose_with(p, 0 * bind, ri); V1 = pose_with(p, D, ri); s1 = score(V1)
    tab[p] = (behind(V0) * 100, behind(V1) * 100, max(s1["R side front"][0], s1["L side front"][0]), inside(DUMPS[p], p, V1))
    print(f"  {p}: z4i now {tab[p][0]:.2f} %, predicted {tab[p][1]:.2f} %; side prominence {tab[p][2]:.0f}; inside {tab[p][3]:.4f}")
# per-frame banner travel with the calmer controller
fr = ["w0", "w1", "w2", "w3", "w4", "w5", "w0"]
tr = lambda rs, Dm: max(np.linalg.norm(pose_with(a, Dm, rs)[piece] - pose_with(b, Dm, rs)[piece], axis=1).max() for a, b in zip(fr, fr[1:])) * 1000
print("banner travel between walk keys: z4i %.0f z4l %.0f" % (tr(ri, 0 * bind), tr(rows, 0 * bind)))

# ---- 1. real Unity sheet: driven vs skin only
c = 400; poses = ["rest", "w1", "w2", "w5"]; views = ["side", "threeq", "front"]; box = (60, 230, 460, 620)
im = Image.new("RGB", (c * 2 * len(views), (c + 26) * len(poses)), "white"); dr = ImageDraw.Draw(im)
for r_, p in enumerate(poses):
    for v_, v in enumerate(views):
        for m_, (lab, mode) in enumerate((("as driven", "driven"), ("skinning alone, correctives off", "none"))):
            t = Image.open(DI / mode / f"{p}_{v}.png").convert("RGB").crop(box).resize((c, c), Image.LANCZOS); x = (2 * v_ + m_) * c; y = r_ * (c + 26); im.paste(t, (x, y + 26)); dr.text((x + 4, y + 4), f"{p} {v}: {lab}", font=F(15), fill="black")
im.save(EV / "01-unity-driven-vs-skinning-alone.png")
# ---- 2. predicted shape: flat-shaded renders from vertices, labelled
hp = np.intersect1d(host, host); gt = tri
GREEN, BLK = np.array([48, 92, 72.]), np.array([40, 40, 44.])
pm = np.zeros(len(bind), bool); pm[piece] = True; hm = np.zeros(len(bind), bool); hm[host] = True
draw_t = tri[(pm[tri].all(1)) | (hm[tri].all(1))]
BODY = None


def shade(V, view, size=460):
    az = {"side": 90, "threeq": 35, "front": 0}[view]; a = np.radians(az)
    Rm = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    Q = V @ Rm.T
    px = lambda q: np.c_[size / 2 + q[:, 0] * size / 0.95, size - 10 - (q[:, 1] - 0.16) * size / 0.95]
    T = Q[draw_t]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    vis = n[:, 2] > 0 if False else np.ones(len(T), bool)
    order = np.argsort(T[:, :, 2].mean(1)); light = np.abs(n[:, 2]) * 0.8 + 0.2
    im_ = Image.new("RGB", (size, size), (205, 205, 210)); dd = ImageDraw.Draw(im_)
    X = px(Q)
    for t in order:
        tt = draw_t[t]; col = (BLK if pm[tt[0]] else GREEN) * light[t] * 1.5
        dd.polygon([tuple(X[i]) for i in tt], fill=tuple(np.clip(col, 0, 255).astype(int)))
    return im_


def walk_tile(p, view, Dm, rs):
    return shade(pose_with(p, Dm, rs), view)


tmp = S / "k_frames"; tmp.mkdir(exist_ok=True)
seq = ["rest", "w0", "w1", "w2", "w3", "w4", "w5"]
for n_, p in enumerate(seq):
    W_ = 460 * 2 + 30; H_ = 460 * 2 + 110; f_ = Image.new("RGB", (W_, H_), (24, 26, 32)); e = ImageDraw.Draw(f_)
    e.text((12, 8), f"pose {p}   PREDICTION from recorded Unity data, not a Unity render", font=F(24, True), fill=(255, 210, 120))
    e.text((10, 46), "current z4l shape", font=F(20), fill=(170, 200, 255)); e.text((10 + 470, 46), "predicted: forward thigh bump straightened", font=F(20), fill=(150, 240, 180))
    for v_, v in enumerate(("side", "threeq")):
        f_.paste(walk_tile(p, v, 0 * bind, rows), (10, 80 + v_ * 465)); f_.paste(walk_tile(p, v, D, ri if p in ri else rows), (480, 80 + v_ * 465))
    f_.save(tmp / f"{n_:03d}.png"); f_.save(EV / f"02-predicted-{n_}-{p}.png")
subprocess.run([shutil.which("ffmpeg"), "-y", "-loglevel", "error", "-framerate", "1.2", "-i", str(tmp / "%03d.png"), "-vf", "scale=720:-1", "-c:v", "libwebp_anim", "-loop", "0", "-quality", "75", str(EV / "03-predicted-flipbook.webp")], check=True)
shutil.rmtree(tmp)
idf = P_ / (PID + ".identity.json")
if not idf.exists():
    ident = LP.identity(product="lord-z", lineage="lord-z/base-v1/clothing-ready/ship", app="UNITY", kind="DIAGNOSTIC", candidate_path=str(B / "_missions/lord-z/repairs/lz-trouser-silhouette/attempt-11.blend"), candidate_sha256="7b4650754d7c02d2fe9b3fcf843e45466c44b06522e2925cfedca02a9a55ff6d",
                        source_path=str(B / "_work/base-v1/clothing-ready/ship/lord-z-asm-v5i-ship-z4l.fbx"), source_sha256="35f92ee49124e3748734fa4b116534e2d212aa3ccb4e4b29bc57226679d3ce49", stage="trouser-bulge-diagnosis-and-prediction", operation_id="trouser-bulge-diagnosis", app_project_path=str(B / "_unity/lord-z-ship-z4i-fxdiag"))
    idf.write_text(json.dumps({"preview_id": PID, "identity": ident, "banner": "DIAGNOSTIC - isolation on a diagnostic copy and a labelled prediction; no repair was written", "controls": [], "review_dependencies": []}, indent=2), encoding="utf-8", newline="\n")
    LP._append(Path(".").resolve(), "lord-z", {"event": "PREPARING", "preview_id": PID, "identity": ident}); LP._append(Path(".").resolve(), "lord-z", {"event": "AVAILABLE", "preview_id": PID, "opened": False}); LP._append(Path(".").resolve(), "lord-z", {"event": "CLOSED", "preview_id": PID, "disposition": "SAVED_COMPARISON", "reason": "diagnosis evidence; no viewer opened"})
print(sorted(f.name for f in EV.iterdir()))
