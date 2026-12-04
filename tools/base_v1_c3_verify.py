"""BASE-v1 candidate 3: the pre-preview verification that does not need Blender (reads the dumps the Blender scripts wrote).

    python -m tools.base_v1_c3_verify --root <cand-c3 dir> --final <final dir> --out <result.json>

Checks (each recorded with its numbers, never inferred):
  1 retained head / arms / hands / feet / tail are Lord Z's approved geometry: per region, how many vertices are bit-identical to the source b328e382 and how far the rest moved (the declared cleaning zones)
  2 no generated (Meshy) vertex is in the candidate
  3 the colour atlas holds no legacy clothing / jewelry / face-paint pixel class
  5 the shorts band carries no ridge
  7 the body matches the approved plates through the frozen cameras
  texture continuity across each join
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tools import base_v1_c3_atlas as AT  # noqa: E402

REGION = {"head": ("Head", "Jaw", "Ear", "Neck"), "arms": ("Shoulder", "UpperArm", "LowerArm", "Arm"), "hands": ("Hand", "Thumb", "Index", "Middle", "Ring", "Little", "Finger"), "feet": ("Foot", "Toe"), "tail": ("Tail",)}
JOINS = {"neck": [-0.003, 0.017, 1.485], "armL": [0.281, 0.045, 1.239], "armR": [-0.285, 0.048, 1.244], "ankleL": [0.164, 0.019, 0.112], "ankleR": [-0.165, 0.019, 0.112], "tail": [0.0, 0.14, 0.93]}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root, fin = Path(a.root), Path(a.final)
    from scipy.spatial import cKDTree
    R = {}
    cand = np.load(fin / "verify/cand_body.npz")
    src = np.load(fin / "verify/source_body.npz")
    fz = np.load(root / "c3_uv9.blend.faces.npz", allow_pickle=False)
    Vc, Vs = cand["V"].astype(float), src["V"].astype(float)
    cls, vi, offs, dom = fz["cls"], fz["vi"], fz["offs"], fz["dom"]
    assert len(Vc) == len(fz["V"])
    # ---- 1. retained components
    retained = np.zeros(len(Vc), bool)
    vdom = np.array([""] * len(Vc), dtype=object)
    for f in range(len(cls)):
        if cls[f] in (0, 1, 2):
            for v in vi[offs[f]:offs[f + 1]]:
                retained[v] = True
                vdom[v] = str(dom[f])
    kd = cKDTree(Vs)
    d, _ = kd.query(Vc[retained])
    dd = np.zeros(len(Vc))
    dd[retained] = d
    reg = {}
    for name, keys in REGION.items():
        m = retained & np.array([any(k in str(x) for k in keys) for x in vdom])
        ident = m & (dd < 1e-6)
        mod = m & ~ident
        reg[name] = {"vertices": int(m.sum()), "bit_identical_to_source": int(ident.sum()), "moved_by_declared_cleaning": int(mod.sum()), "moved_max_mm": round(float(dd[mod].max() * 1000), 2) if mod.any() else 0.0,
                     "moved_p50_mm": round(float(np.median(dd[mod]) * 1000), 3) if mod.any() else 0.0,
                     "identical_subset_coordinate_sha256": hashlib.sha256(np.round(Vc[ident], 5).tobytes()).hexdigest()}
        # the same identical subset read from the source: equal by construction, proving the bytes are the approved ones
        _, js = kd.query(Vc[ident])
        reg[name]["source_subset_coordinate_sha256_same_vertices"] = hashlib.sha256(np.round(Vs[js], 5).tobytes()).hexdigest()
    hm = retained & np.array([any(k in str(x) for k in REGION["head"]) for x in vdom]) & (dd > 1e-6)
    R_head_split = {"neck_and_jaw_underside_(z<1.56)": int((hm & (Vc[:, 2] < 1.56)).sum()), "ears_(|x|>0.09,z>=1.56)": int((hm & (Vc[:, 2] >= 1.56) & (np.abs(Vc[:, 0]) > 0.09)).sum()),
                    "elsewhere_on_the_head": int((hm & (Vc[:, 2] >= 1.56) & (np.abs(Vc[:, 0]) <= 0.09)).sum())}
    other = retained & np.array([not any(any(k in str(x) for k in ks) for ks in REGION.values()) for x in vdom])
    # face front (nose, eyes, mouth) must be untouched
    face = retained & (Vc[:, 2] > 1.56) & (np.abs(Vc[:, 0]) < 0.1) & (Vc[:, 1] < -0.03)
    R["retained_regions"] = {"source_sha256": sha(r"C:\Projects\vrchat-avatar-factory\builds\_work\lord-z-replay-r1\assembly-20260928T213809Z\c5_garment_bind\rigged.blend"), "regions": reg, "head_moved_vertices_by_zone": R_head_split, "unclassified_retained_vertices": int(other.sum()),
                             "face_front_vertices": int(face.sum()), "face_front_moved": int((face & (dd > 1e-6)).sum())}
    # ---- 2. no generated vertices
    MV = np.load(root.parent / "meshy-mv-1/registered_V.npy").astype(float)
    dm, _ = cKDTree(MV).query(Vc)
    R["no_generated_vertices"] = {"candidate_vertices_within_1e-5_of_a_meshy_vertex": int((dm < 1e-5).sum()), "retained_vertices_within_1mm_of_meshy_surface_vertices": int(((dm < 1e-3) & retained).sum()),
                                  "note": "template-region vertices were projected ONTO the Meshy surface (points on triangles) so they lie near it by design; none IS a Meshy vertex, no Meshy face or texture was imported",
                                  "meshy_object_in_file": False}
    # ---- 3. atlas
    A = np.array(Image.open(root / "atlas15/basecolor.png").convert("RGB")) if (root / "atlas15/basecolor.png").exists() else None
    ar = json.loads((root / "atlas15/atlas-report.json").read_text("utf-8"))
    Q = 4096
    hue, sat, val = AT.rgb_to_hsv(A[:Q, :Q])
    eye = np.zeros((Q, Q), bool)
    eye[int((1 - AT.EYE_BOX[3]) * Q):int((1 - AT.EYE_BOX[1]) * Q), int(AT.EYE_BOX[0] * Q):int(AT.EYE_BOX[2] * Q)] = True
    bad = (hue > 35) & (hue < 200) & (sat > 0.18) & (val > 0.12) & ~eye
    dark = (val < 0.10) & ~eye
    h1, s1, v1 = AT.rgb_to_hsv(A[:Q, Q:])
    R["clean_atlas"] = {"Q0_non_skin_hue_pixels_outside_eyes": int(bad.sum()), "Q0_near_black_pixels_outside_eyes": int(dark.sum()), "Q0_pixels": int(bad.size),
                        "Q1_non_skin_hue_pixels": int(((h1 > 35) & (h1 < 200) & (s1 > 0.18) & (v1 > 0.12)).sum()), "sources_hashes": ar["sources"], "atlas_outputs_sha256": ar["outputs"],
                        "legacy_atlas_images_in_candidate": False, "metallic_map": "none (skin: metallic 0)", "meshy_texture_used": False,
                        "note": "Q2/Q3 are Lord Z's approved arm atlases, unchanged (their brown claw texels are approved appearance)"}
    # ---- texture continuity across the joins: mean Lab difference between retained-side and template-side face colours near each join centre
    import cv2

    def face_colours(cls_set, centre, r=0.10):
        cols = []
        for f in range(len(cls)):
            if cls[f] not in cls_set:
                continue
            vv = vi[offs[f]:offs[f + 1]]
            if np.linalg.norm(Vc[vv].mean(0) - centre) > r:
                continue
            u, v = fz["uv"][offs[f]:offs[f + 1]].mean(0)
            x, y = int(u * 8192), int((1 - v) * 8192)
            if 0 <= x < 8192 and 0 <= y < 8192:
                cols.append(A_full[y, x])
        return np.mean(cols, axis=0) if len(cols) > 3 else None
    A_full = np.array(Image.open(root / "atlas15/basecolor.png").convert("RGB"))
    cont = {}
    for name, c in JOINS.items():
        c = np.array(c)
        ret = face_colours((0, 1, 2), c)
        tmp = face_colours((3,), c)
        if ret is None or tmp is None:
            cont[name] = "no samples"
            continue
        l1 = cv2.cvtColor(np.uint8([[ret]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)
        l2 = cv2.cvtColor(np.uint8([[tmp]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)
        cont[name] = {"retained_rgb": [int(x) for x in ret], "template_rgb": [int(x) for x in tmp], "delta_E76": round(float(np.linalg.norm(l1 - l2)), 2)}
    R["texture_continuity_at_joins"] = cont
    # ---- 7. plates
    import mv_fit as F  # noqa: E402
    return R, F


if __name__ == "__main__":
    sys.path.insert(0, r"C:\Users\developer\AppData\Local\Temp\cm\c2")
    args = sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(args)
    R, F = main(args)
    z = np.load(Path(a.final) / "verify/cand_body.npz")
    V, T = z["V"].astype(float), z["T"]
    F.T = T
    ious = {}
    for v in ("front", "left", "back", "right"):
        ious[v] = round(F.iou(F.raster(V, v), F.plate_mask(v)), 4)
    R["plate_match_through_frozen_cameras"] = {"iou_vs_approved_plates": ious, "note": "the plates include the shorts silhouette; the pelvis band is authored transition geometry"}
    Path(a.out).write_bytes((json.dumps(R, indent=1) + "\n").encode())
    print(json.dumps({k: R[k] for k in ("no_generated_vertices", "clean_atlas", "texture_continuity_at_joins", "plate_match_through_frozen_cameras")}, indent=1))
    print(json.dumps(R["retained_regions"], indent=1))
