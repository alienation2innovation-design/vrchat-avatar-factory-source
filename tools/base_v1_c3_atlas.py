"""BASE-v1 candidate 3: build the UNIFIED clean skin atlas (pure Python, no network, no credits).

    python -m tools.base_v1_c3_atlas --faces <c3_uv.blend.faces.npz> --bake <bake_normal_raw.png> --out <dir>

One 8192 x 8192 atlas in four quadrants (see base_v1_c3_uv.py):
  Q0  Lord Z's retained islands (head, feet, tail, upper arms, eyes) kept texel-exact and IN PLACE; every legacy clothing / jewelry / face-paint pixel is repainted from surrounding skin, every texel outside the retained
      islands is skin colour, so no legacy clothing pixel remains anywhere in the atlas;
  Q1  the new torso/leg region: tone matched to the Lord Z skin at each join, Lord Z's own fine skin grain (taken from his approved arm atlas, zero-mean, restrained), and a RESTRAINED normal map baked from the
      Meshy body-authority surface (strength reduced, tilt limited, shorts band masked flat).  Meshy's colour texture is never used;
  Q2/Q3 the approved left/right forearm-and-hand atlases, unchanged.
Writes basecolor.png, normal.png, roughness.png (metallic is 0 everywhere: skin) and atlas-report.json.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

Image.MAX_IMAGE_PIXELS = None
LB = Path(r"C:\Projects\vrchat-avatar-factory\builds\_work\lord-z-replay-r1\recipe-20260926T180845Z\retopo\textures")
ARM = Path(r"C:\Projects\vrchat-avatar-factory\builds\_work\base-v1\c3-src\armimgs")
EYE_BOX = (0.02, 0.876, 0.289, 0.994)                         # Lord Z's eye UV island in the original atlas (u0, v0, u1, v1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def raster_tris(shape, tris_px, values=None, fill=1.0):
    """Rasterize triangles (n,3,2 pixel coords: x right, y down).  values: (n,3,C) per-vertex attributes -> interpolated; else a coverage mask."""
    H, W = shape
    C = 0 if values is None else values.shape[2]
    out = np.zeros((H, W, C), np.float32) if C else np.zeros((H, W), bool)
    for k, t in enumerate(tris_px):
        x0, y0 = np.floor(t.min(0)).astype(int)
        x1, y1 = np.ceil(t.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1 + 1, W), min(y1 + 1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        (ax, ay), (bx, by), (cx, cy) = t
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        l1 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
        l2 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
        l3 = 1 - l1 - l2
        m = (l1 >= -0.002) & (l2 >= -0.002) & (l3 >= -0.002)
        if not m.any():
            continue
        if C:
            val = l1[..., None] * values[k, 0] + l2[..., None] * values[k, 1] + l3[..., None] * values[k, 2]
            out[y0:y1, x0:x1][m] = val[m]
        else:
            out[y0:y1, x0:x1] |= m
    return out


def dilate(mask, px):
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def blur(a, sigma):
    import cv2
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def rgb_to_hsv(a):
    a = a.astype(np.float32) / 255.0
    mx, mn = a.max(2), a.min(2)
    d = mx - mn
    h = np.zeros_like(mx)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = d > 1e-6
    h = np.where(m & (mx == r), ((g - b) / np.where(m, d, 1)) % 6, h)
    h = np.where(m & (mx == g), (b - r) / np.where(m, d, 1) + 2, h)
    h = np.where(m & (mx == b), (r - g) / np.where(m, d, 1) + 4, h)
    return h * 60.0, np.where(mx > 0, d / np.maximum(mx, 1e-6), 0), mx


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", required=True)
    ap.add_argument("--bake", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--de_limit", type=float, default=42.0)
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--tilt_deg", type=float, default=32.0)
    ap.add_argument("--grain", type=float, default=0.8)
    ap.add_argument("--band", nargs=2, type=float, default=[0.70, 1.04])
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.faces, allow_pickle=False)
    cls, vi, uv, offs, dom, V, buv = z["cls"], z["vi"], z["uv"], z["offs"], z["dom"], z["V"], z["bake_uv"]
    rep = {"sources": {}}
    N = 8192
    Q = 4096
    # ------------------------------------------------------------------ Q0: Lord Z retained islands, cleaned
    base = np.array(Image.open(LB / "beeruz_basecolor.png").convert("RGB"))
    nrm0 = np.array(Image.open(LB / "beeruz_normal.png").convert("RGB"))
    rgh0 = np.array(Image.open(LB / "beeruz_roughness.png").convert("L").resize((Q, Q), Image.BILINEAR))
    met0 = np.array(Image.open(LB / "beeruz_metallic.png").convert("L").resize((Q, Q), Image.NEAREST))
    for n in ("beeruz_basecolor", "beeruz_normal", "beeruz_roughness", "beeruz_metallic"):
        rep["sources"][n + ".png"] = sha(LB / (n + ".png"))
    # retained-island coverage in original-atlas pixel space (Q0 pixel coordinates are exactly the original ones)
    tris, owner = [], []
    for f in range(len(cls)):
        if cls[f] != 0:
            continue
        uvs = uv[offs[f]:offs[f + 1]]
        px = np.c_[uvs[:, 0] * N, (1 - uvs[:, 1]) * N]
        for k in range(1, len(px) - 1):
            tris.append(np.array([px[0], px[k], px[k + 1]]))
    cover = raster_tris((Q, Q), np.array(tris))
    cover_d = dilate(cover, 10)
    eye = np.zeros((Q, Q), bool)
    eye[int((1 - EYE_BOX[3]) * Q):int((1 - EYE_BOX[1]) * Q), int(EYE_BOX[0] * Q):int(EYE_BOX[2] * Q)] = True
    keep_zone = cover_d | eye
    hue, sat, val = rgb_to_hsv(base)
    lab = cv2.cvtColor(base, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref0 = np.median(base[cover & ~eye].reshape(-1, 3), axis=0).astype(np.uint8)
    de = np.linalg.norm(lab - cv2.cvtColor(ref0[None, None, :], cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0], axis=2)
    paint = ((hue > 35) & (hue < 200) & (sat > 0.18) & (val > 0.12)) | (met0 > 127) | ((val < 0.11) & (met0 > 60)) | (de > a.de_limit)
    paint = dilate(paint & cover & ~eye, 3) | (~cover & ~eye)                  # paint inside the islands + EVERY texel outside them (padding included): none of it is trusted
    paint &= ~eye
    skin_pix = cover & ~paint & ~eye
    ref_rgb = np.median(base[skin_pix].reshape(-1, 3), axis=0)
    rep["q0"] = {"retained_island_pixels": int(cover.sum()), "paint_pixels_repainted_inside_islands": int((paint & cover).sum()), "skin_reference_rgb": [int(x) for x in ref_rgb], "de_limit": a.de_limit}
    # normalized-convolution fill from surrounding skin texels (never from paint)
    w = skin_pix.astype(np.float32)
    num = blur(base.astype(np.float32) * w[..., None], 18)
    den = blur(w, 18)[..., None]
    filled = np.where(den > 0.02, num / np.maximum(den, 1e-3), ref_rgb[None, None, :])
    q0 = np.where(skin_pix[..., None], base.astype(np.float32), filled)
    q0[eye] = base[eye]
    q0 = np.clip(q0, 0, 255).astype(np.uint8)
    keep_zone = cover_d | eye
    flat = np.array([128, 128, 255], np.uint8)
    n0 = nrm0.copy()
    n0[paint | ~keep_zone] = flat
    rough_ref = int(np.median(rgh0[skin_pix & cover]))
    r0 = rgh0.copy()
    r0[paint | ~keep_zone] = rough_ref
    # ------------------------------------------------------------------ Q2 / Q3: approved arm atlases, unchanged
    armL = np.array(Image.open(ARM / "Image_0_armskin.png").convert("RGB"))
    armR = np.array(Image.open(ARM / "Image_0.002_armskin.png").convert("RGB"))
    nL = np.array(Image.open(ARM / "Image_2.png").convert("RGB"))
    nR = np.array(Image.open(ARM / "Image_2.002.png").convert("RGB"))
    rL = np.array(Image.open(ARM / "Image_1.png").convert("RGB").resize((Q, Q), Image.BILINEAR))[..., 1]
    rR = np.array(Image.open(ARM / "Image_1.002.png").convert("RGB").resize((Q, Q), Image.BILINEAR))[..., 1]
    for n in ("Image_0_armskin", "Image_0.002_armskin", "Image_1", "Image_1.002", "Image_2", "Image_2.002"):
        rep["sources"][n + ".png"] = sha(ARM / (n + ".png"))
    arm_med = [np.median(armL.reshape(-1, 3), axis=0), np.median(armR.reshape(-1, 3), axis=0)]
    # ------------------------------------------------------------------ Q1: the new torso / leg region
    tmpl = [f for f in range(len(cls)) if cls[f] == 3]
    # tones: per-region medians of the cleaned Lord Z skin, blended into the template toward each join
    tone = {}
    dom_l = np.array([str(d) for d in dom])

    def region_tone(match):
        pts = []
        for f in range(len(cls)):
            if cls[f] == 0 and any(m in dom_l[f] for m in match):
                u, v = uv[offs[f]:offs[f + 1]].mean(0)
                x, y = int(u * N), int((1 - v) * N)
                if 0 <= x < Q and 0 <= y < Q and skin_pix[y, x]:
                    pts.append(q0[y, x])
        return np.median(np.array(pts), axis=0) if len(pts) > 20 else ref_rgb
    def local_tone(centre, r, fallback):
        pts = []
        for f in range(len(cls)):
            if cls[f] != 0:
                continue
            vv = vi[offs[f]:offs[f + 1]]
            if np.linalg.norm(V[vv].mean(0) - centre) > r:
                continue
            u, v = uv[offs[f]:offs[f + 1]].mean(0)
            x, y = int(u * N), int((1 - v) * N)
            if 0 <= x < Q and 0 <= y < Q and skin_pix[y, x]:
                pts.append(q0[y, x])
        return np.median(np.array(pts), axis=0) if len(pts) > 8 else fallback
    JC = {"neck": np.array([-0.003, 0.017, 1.485]), "armL": np.array([0.281, 0.045, 1.239]), "armR": np.array([-0.285, 0.048, 1.244]), "ankleL": np.array([0.164, 0.019, 0.112]),
          "ankleR": np.array([-0.165, 0.019, 0.112])}
    tone["neck"] = local_tone(JC["neck"], 0.09, region_tone(("Neck", "Head")))
    tone["foot"] = region_tone(("Foot", "Toe"))
    tone["armL"] = local_tone(JC["armL"], 0.12, arm_med[0])
    tone["armR"] = local_tone(JC["armR"], 0.12, arm_med[1])
    tone["ankleL"] = local_tone(JC["ankleL"], 0.08, tone["foot"])
    tone["ankleR"] = local_tone(JC["ankleR"], 0.08, tone["foot"])
    tone["tail"] = local_tone(np.array([0.0, 0.14, 0.93]), 0.10, interior_guess := np.mean([tone["neck"], tone["foot"], tone["armL"], tone["armR"]], axis=0))
    interior = np.mean([tone["neck"], tone["foot"], tone["armL"], tone["armR"]], axis=0)
    centres = {"neck": (np.array([-0.003, 0.017, 1.485]), "neck"), "armL": (np.array([0.281, 0.045, 1.239]), "armL"), "armR": (np.array([-0.285, 0.048, 1.244]), "armR"),
               "ankleL": (np.array([0.164, 0.019, 0.112]), "ankleL"), "ankleR": (np.array([-0.165, 0.019, 0.112]), "ankleR"), "tail": (np.array([0.0, 0.14, 0.93]), "tail")}
    vt = np.zeros((len(V), 3), np.float32)
    ws = np.zeros(len(V), np.float32)
    acc = np.zeros((len(V), 3), np.float32)
    for nm, (c, tk) in centres.items():
        d = np.linalg.norm(V - c, axis=1)
        wj = np.exp(-(d / (0.20 if nm == "neck" else 0.14)) ** 2).astype(np.float32)
        acc += wj[:, None] * (0.6 if nm == "neck" else 1.0) * (tone[tk][None, :] - interior[None, :]).astype(np.float32)
        ws += wj
    scale_ws = np.minimum(1.0, 1.0 / np.maximum(ws, 1e-6))
    vt = interior[None, :] + acc * scale_ws[:, None]
    rep["tones"] = {k: [int(x) for x in v] for k, v in tone.items()} | {"interior": [int(x) for x in interior]}
    tri_px, tri_val, tri_band = [], [], []

    def band_w(zv):
        sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
        return sm((zv - (a.band[0] - 0.08)) / 0.08) * (1 - sm((zv - a.band[1]) / 0.08))     # flat from the hem band to the waistband, feathered 8 cm each side
    for f in tmpl:
        uvs = buv[offs[f]:offs[f + 1]]
        px = np.c_[uvs[:, 0] * Q, (1 - uvs[:, 1]) * Q]
        vv = vi[offs[f]:offs[f + 1]]
        for k in range(1, len(px) - 1):
            tri_px.append(np.array([px[0], px[k], px[k + 1]]))
            tri_val.append(np.array([vt[vv[0]], vt[vv[k]], vt[vv[k + 1]]]))
            tri_band.append(np.array([band_w(V[vv[0], 2]), band_w(V[vv[k], 2]), band_w(V[vv[k + 1], 2])], np.float32)[:, None])
    tri_px, tri_val = np.array(tri_px), np.array(tri_val)
    colr = raster_tris((Q, Q), tri_px, tri_val)
    cov1 = raster_tris((Q, Q), tri_px)
    bandm = raster_tris((Q, Q), tri_px, np.array(tri_band, np.float32))[..., 0]
    cov1_d = dilate(cov1, 14)
    # bleed colours outward so padding never shows black
    num = blur(colr * cov1[..., None], 10)
    den = blur(cov1.astype(np.float32), 10)[..., None]
    colr = np.where(cov1[..., None], colr, np.where(den > 0.01, num / np.maximum(den, 1e-3), interior[None, None, :]))
    # Lord Z's own fine skin grain (zero-mean residual of his approved arm atlas), tiled with flips, restrained
    crop = armL[1024:2048, 1024:2048].astype(np.float32)
    resid = crop - blur(crop, 10)
    resid -= resid.mean((0, 1), keepdims=True)
    amp = float(resid.std())
    # seamless grain with the SAME statistics as Lord Z's approved arm skin: random phase over the amplitude spectrum of his own residual (no tiles, no repeats, no mirrored seams)
    lum = resid.mean(2)
    win = np.outer(np.hanning(lum.shape[0]), np.hanning(lum.shape[1])).astype(np.float32)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(lum * win)))
    mag4 = cv2.resize(mag, (Q, Q), interpolation=cv2.INTER_LINEAR) * (Q / lum.shape[0])
    rng = np.random.default_rng(20261013)
    phase = np.exp(1j * rng.uniform(0, 2 * np.pi, (Q, Q)))
    gl = np.real(np.fft.ifft2(np.fft.ifftshift(mag4 * phase)))
    gl = gl / max(float(gl.std()), 1e-6) * float(lum.std() / max(win.mean(), 1e-6) ** 0.5 * 0.6)
    chan = resid.reshape(-1, 3).std(0) / max(float(lum.std()), 1e-6)
    grain = gl[..., None] * chan[None, None, :]
    colr = np.clip(colr + a.grain * grain, 0, 255)
    q1 = np.where(cov1_d[..., None], colr, interior[None, None, :]).astype(np.uint8)
    rep["grain"] = {"source": "amplitude spectrum of the Image_0_armskin.png crop 1024-2048 residual (Lord Z approved arm atlas), random phase, seamless; source residual std %.2f, amplitude factor %s" % (amp, a.grain)}
    # restrained normal map from the Meshy body-authority surface
    bk = np.array(Image.open(a.bake).convert("RGB")).astype(np.float32) / 255.0 * 2 - 1
    bk[..., :2] = cv2.medianBlur((bk[..., :2] * 127 + 128).clip(0, 255).astype(np.uint8), 3).astype(np.float32) / 127 - 128 / 127
    xy = bk[..., :2] * a.strength
    mag = np.linalg.norm(xy, axis=2)
    lim = np.sin(np.radians(a.tilt_deg))
    xy = np.where((mag > lim)[..., None], xy / np.maximum(mag, 1e-6)[..., None] * lim, xy)
    zc_ = np.sqrt(np.maximum(1 - (xy ** 2).sum(2), 0))
    m = blur(bandm, 3)[..., None]               # shorts band (waistband and thigh-hem ridges): flat
    xy = xy * (1 - m)
    zc_ = zc_ * (1 - m[..., 0]) + m[..., 0]
    n1 = np.dstack([xy, zc_])
    n1 = np.where(cov1_d[..., None], n1, np.array([0, 0, 1.0], np.float32))
    n1 = ((n1 * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
    r1 = np.full((Q, Q), rough_ref, np.uint8)
    rep["q1"] = {"coverage_pixels": int(cov1.sum()), "band_masked_pixels": int((m[..., 0] > 0.5).sum()), "band_feather_m": 0.08, "normal_strength": a.strength, "tilt_limit_deg": a.tilt_deg, "roughness": rough_ref}
    # ------------------------------------------------------------------ compose
    A = np.zeros((N, N, 3), np.uint8)
    Nn = np.zeros((N, N, 3), np.uint8)
    R = np.zeros((N, N), np.uint8)
    for (x, y), c, n_, r_ in (((0, 0), q0, n0, r0), ((Q, 0), q1, n1, r1), ((0, Q), armL, nL, rL), ((Q, Q), armR, nR, rR)):     # Q0 top-left, Q1 top-right, Q2 bottom-left (left arm), Q3 bottom-right
        A[y:y + Q, x:x + Q] = c
        Nn[y:y + Q, x:x + Q] = n_
        R[y:y + Q, x:x + Q] = r_
    Image.fromarray(A).save(out / "basecolor.png")
    Image.fromarray(Nn).save(out / "normal.png")
    Image.fromarray(R).save(out / "roughness.png")
    # the clean-atlas test: no green/gold/black legacy pixel class inside the colour atlas
    hue, sat, val = rgb_to_hsv(A[::2, ::2])
    bad = ((hue > 35) & (hue < 200) & (sat > 0.18) & (val > 0.12))
    eye_px = np.zeros(bad.shape, bool)
    eye_px[int((1 - EYE_BOX[3]) * Q / 2):int((1 - EYE_BOX[1]) * Q / 2), int(EYE_BOX[0] * Q / 2):int(EYE_BOX[2] * Q / 2)] = True
    claw = np.zeros(bad.shape, bool)
    rep["clean_test"] = {"non_skin_hue_pixels_outside_eyes_(half_res)": int((bad & ~eye_px).sum()), "pixels_(half_res)": int(bad.size), "note": "green/yellow-hue pixels outside the eye island; the approved arm atlases carry brown claw texels, which are not in that class"}
    rep["outputs"] = {n: sha(out / n) for n in ("basecolor.png", "normal.png", "roughness.png")}
    rep["layout"] = {"atlas": N, "Q0": "Lord Z retained islands (head, feet, tail, upper arms, eyes), cleaned in place", "Q1": "new torso/leg region", "Q2": "left forearm/hand (approved, unchanged)", "Q3": "right forearm/hand (approved, unchanged)"}
    (out / "atlas-report.json").write_bytes((json.dumps(rep, indent=1) + "\n").encode())
    print(json.dumps({k: rep[k] for k in ("q0", "q1", "clean_test", "tones")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
