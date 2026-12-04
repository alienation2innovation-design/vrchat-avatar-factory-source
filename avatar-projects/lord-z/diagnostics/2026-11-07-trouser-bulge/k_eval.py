"""Silhouette prominence per pose and view, split into rest / skinning / correctives, and predicted options.  Validated reconstruction; offline prediction, not a Unity result."""
import json, pickle, re, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
S = Path(sys.argv[1]); d = pickle.load(open(S / "k_iso.pkl", "rb"))
A = Path(r"C:/Projects/vrchat-avatar-factory/builds/_avatar")
keys, bind, host, keep = d["keys"], d["bind"], d["host"], d["keep"]
Z = A / "lord-z-ship-z4l"
DUMPS = {"rest": Z / "regression/walk/dump", "w0": Z / "regression/walk/dump", "w1": Z / "regression/walk/dump", "w2": Z / "regression/walk/dump", "w3": Z / "regression/walk/dump", "w4": Z / "regression/walk/dump", "w5": Z / "regression/walk/dump", "lsit": Z / "regression/walk/dump", "rsit": Z / "regression/walk/dump",
         "lhip30": Z / "midraise/dump", "lhip45": Z / "midraise/dump", "lhip60": Z / "midraise/dump", "rhip45": Z / "midraise/dump", "rhip60": Z / "midraise/dump", "lhip45k90": Z / "midraise/dump", "crouch": Z / "regression/dump/dump" if (Z / "regression/dump/dump").is_dir() else Z / "regression/dump", "sit": Z / "regression/dump/dump" if (Z / "regression/dump/dump").is_dir() else Z / "regression/dump", "lhip90": Z / "regression/dump/dump" if (Z / "regression/dump/dump").is_dir() else Z / "regression/dump"}
rows = {}
for f in (Z / "captures/stills/garment.json", Z / "midraise/garment.json", Z / "regression/walk/garment.json"):
    for r in json.load(open(f))["poses"]:
        rows.setdefault(r["pose"], r)


def skin(dump, pose, P):
    M = np.fromfile(dump / f"{pose}_driven_skin_garment.f32", "<f4").reshape(-1, 4, 4)
    return np.einsum("ij,jkl,il->ik", keep, M[:, :3, :], np.c_[P, np.ones(len(P))])


def weights(pose):
    return {m[0]: float(m[1]) / 100 for m in re.findall(r"(Corr\w*_\w+)=([\d.]+)", rows[pose].get("driven_weights_over_0_5") or "")}


def prominence(V, ids, axis_fn):
    """Largest local outward bump of the silhouette: the outline u(y) in 2 cm bands, against the chord over +-8 cm.  mm, and the height it is at."""
    y = V[ids, 1]; u = axis_fn(V[ids]); bands = np.arange(y.min() + 0.04, y.max() - 0.02, 0.02)
    prof = np.array([np.percentile(u[np.abs(y - b) < 0.015], 97) if (np.abs(y - b) < 0.015).sum() > 3 else np.nan for b in bands])
    best = (0.0, None); step = 4
    for i in range(step, len(bands) - step):
        if np.isnan(prof[[i - step, i, i + step]]).any():
            continue
        p = prof[i] - 0.5 * (prof[i - step] + prof[i + step])
        if p > best[0]:
            best = (p, bands[i])
    return best[0] * 1000, best[1]


R_, L_ = host[bind[host, 0] > 0], host[bind[host, 0] < 0]
# Unity forward: dump z+ is the banner's side (banner z 0.13-0.19 at rest)
VIEWS = {"front out": lambda v, s: s * v[:, 0], "side front": lambda v, s: v[:, 2], "side back": lambda v, s: -v[:, 2], "3q out": lambda v, s: 0.707 * (s * v[:, 0] + v[:, 2])}


def score(V):
    out = {}
    for leg, ids, s in (("R", R_, 1), ("L", L_, -1)):
        for name, fn in VIEWS.items():
            out[f"{leg} {name}"] = prominence(V, ids, lambda p, f=fn, sg=s: f(p, sg))
    return out


def inside(dump, pose, V):
    """AFGarment's rule rebuilt: trouser vertex behind the nearest body vertex's baked normal, within 6 cm."""
    B = np.fromfile(dump / f"{pose}_driven_body.f32", "<f4").reshape(-1, 3); N = np.fromfile(dump / f"{pose}_driven_body_N.f32", "<f4").reshape(-1, 3)
    dist, j = cKDTree(B).query(V[host]); sd = ((V[host] - B[j]) * N[j]).sum(1)
    return float(np.mean((sd < 0) & (dist < 0.06)))


POSES = [p for p in ("rest", "w0", "w1", "w2", "w3", "w5", "lhip30", "lhip45", "lhip60", "rhip60", "lhip45k90", "lhip90", "lsit", "sit", "crouch") if (DUMPS[p] / f"{p}_driven_skin_garment.f32").is_file()]
print("poses", POSES)
hdr = list(score(bind).keys())
print("\nA. silhouette prominence mm, measured on Unity's posed vertices (rest shape row first). Only values >= 4 mm listed")
base = {}
for p in POSES:
    Vu = np.fromfile(DUMPS[p] / f"{p}_driven_V.f32", "<f4").reshape(-1, 3).astype(float); sc = score(Vu); base[p] = sc
    sk = score(skin(DUMPS[p], p, bind))
    print(p, weights(p) and {k: round(v, 2) for k, v in weights(p).items() if k.startswith("Corr_")}, "\n   driven:", {k: (round(v[0]), round(v[1], 2)) for k, v in sc.items() if v[0] >= 4}, "\n   skin only:", {k: round(v[0]) for k, v in sk.items() if v[0] >= 4})
print("\nB. inside test rebuilt vs Unity's recorded")
for p in POSES:
    Vu = np.fromfile(DUMPS[p] / f"{p}_driven_V.f32", "<f4").reshape(-1, 3).astype(float)
    print(p, "rebuilt %.4f recorded %.4f" % (inside(DUMPS[p], p, Vu), rows[p]["host"].get("inside_body_fraction", -1)))


def predict(p, w_over=None, key_edit=None):
    w = weights(p)
    for k, f in (w_over or {}).items():
        if k in w:
            w[k] = f(w[k])
    P = bind.copy()
    for k, v in w.items():
        if k in keys:
            P = P + keys[k] * v + ((key_edit or {}).get(k, 0) * v)
    return skin(DUMPS[p], p, P)


pickle.dump(dict(base=base), open(S / "k_base.pkl", "wb"))
print("\nC. options, predicted (delta prominence for the leg's worst view; inside fraction)")
# restoration rows: what the straightening took off the Basis; Corr_Hip* lateral beyond the pivot on the same side
def outer_restore(k, f):
    sign = 1 if k.endswith("_R") else -1     # unity x>0 is the Right leg here
    v = np.zeros_like(bind); ids = np.where((np.sign(bind[:, 0]) == sign) & (np.abs(bind[:, 0]) > 0.11))[0]; ids = np.intersect1d(ids, host)
    out = keys[k][ids, 0] * sign > 0
    v[ids[out], 0] = -(1 - f) * keys[k][ids[out], 0]
    return v


for f in (1.0, 0.75, 0.5, 0.25, 0.0):
    edit = {k: outer_restore(k, f) for k in ("Corr_Hip90_L", "Corr_Hip90_R", "Corr_Hip110_L", "Corr_Hip110_R")}
    line = []
    for p in ("lhip45", "lhip60", "lhip90", "lsit", "sit", "crouch"):
        if p not in POSES:
            continue
        V = predict(p, key_edit=edit); sc = score(V)
        line.append(f"{p}: front-out {max(sc['R front out'][0], sc['L front out'][0]):.0f} 3q {max(sc['R 3q out'][0], sc['L 3q out'][0]):.0f} in {inside(DUMPS[p], p, V):.4f}")
    print(f"hip keys' outer lateral kept {f:.2f}: " + " | ".join(line))
for gain in (1, 2, 3, 4):
    line = []
    for p in ("w1", "w2", "w5", "lhip45k90"):
        V = predict(p, w_over={k: (lambda w, g=gain: min(1.0, w * g)) for k in ("Corr_Knee90_L", "Corr_Knee90_R")}); sc = score(V)
        line.append(f"{p}: front-out {max(sc['R front out'][0], sc['L front out'][0]):.0f} 3q {max(sc['R 3q out'][0], sc['L 3q out'][0]):.0f} side {max(sc['R side front'][0], sc['L side front'][0]):.0f} in {inside(DUMPS[p], p, V):.4f}")
    print(f"knee 90 weight x{gain}: " + " | ".join(line))
