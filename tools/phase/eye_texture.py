"""Texture + surface side of the eye-look model, for painted eyes whose iris/pupil may be spread over SEVERAL UV islands (avatar-agnostic apart from its arguments).

    python -m tools.phase.eye_texture <spec.json>
spec = {atlas_png, face_uv_npz (V, VN, FV, FUV, FC: per-face vertices, UVs, world centroids; tools/phase/eye_pupil_author's companion dump), out_png, out_json,
        eyes: {BoneName: {center_world: [x, y, z]}}, radius_m (0.022: faces searched around each eye), dark_lum (80), hull_shrink (0.96), block_texel_xy (a free atlas corner for the pupil-colour block), block_rgb (its colour; the pupils' own mean colour is reported)}

WHAT IT DOES.  Per eye, every face within `radius_m` is rasterised in UV space; each texel gets its 3D surface point (barycentric) whatever island it lives in.  The iris is the yellow-green texels, the pupil the DARK texels that lie inside the
convex hull (in the surface's tangent plane) of the iris texels, shrunk a little (the outline is dark too, and lies outside).  The pupil's outline is the convex hull of those texels' own 3D points (real surface points).  The pupil texels
are filled with the surrounding iris colour in a COPY of the atlas (never the source), a pure black 4x4 block is written into a free corner for the pupil patch to use, and the local sphere the eye surface follows is fitted so the eye
bone can pivot at its centre (the patch then slides along the surface instead of leaving it)."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, cKDTree


def tangent_basis(n):
    n = n / np.linalg.norm(n)
    a = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(a, n)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def fit_sphere(P):
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:3]
    return c, float(np.sqrt(max(x[3] + (c ** 2).sum(), 0.0)))


def run(spec: dict) -> dict:
    tex = Image.open(spec["atlas_png"]).convert("RGB")
    A = np.array(tex).astype(int)
    H, W, _ = A.shape
    lum = A.sum(2) / 3.0
    iris = (A[..., 1] > 150) & (A[..., 0] > 100) & (A[..., 2] < 110) & (A[..., 1] > A[..., 2] + 60)
    d = np.load(spec["face_uv_npz"])
    V, VN, FV, FUV, FC = d["V"], d["VN"], d["FV"], d["FUV"], d["FC"]
    area = np.abs(np.cross(FUV[:, 1] - FUV[:, 0], FUV[:, 2] - FUV[:, 0])) / 2
    rad = float(spec.get("radius_m", 0.022))
    out = A.astype(float).copy()
    wgt = iris.astype(float)
    field = np.stack([ndi.gaussian_filter(A[..., c] * wgt, 5) for c in range(3)], -1) / (ndi.gaussian_filter(wgt, 5)[..., None] + 1e-6)
    report = {"eyes": {}}
    for name, e in spec["eyes"].items():
        c0 = np.array(e["center_world"], float)
        faces = np.where((np.linalg.norm(FC - c0, axis=1) < rad) & (area > 1e-9))[0]
        pts3, tx, ty, kind = [], [], [], []
        for f in faces:
            uv = FUV[f] * np.array([W, H])
            uv[:, 1] = H - uv[:, 1]
            x0, x1 = int(np.floor(uv[:, 0].min())), int(np.ceil(uv[:, 0].max()))
            y0, y1 = int(np.floor(uv[:, 1].min())), int(np.ceil(uv[:, 1].max()))
            X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            px, py = X.ravel() + 0.5, Y.ravel() + 0.5
            (ax, ay), (bx, by), (cx, cy) = uv
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(den) < 1e-9:
                continue
            l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / den
            l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / den
            l3 = 1 - l1 - l2
            ok = (l1 >= -0.02) & (l2 >= -0.02) & (l3 >= -0.02) & (px < W) & (py < H) & (px >= 0) & (py >= 0)
            if not ok.any():
                continue
            vs = V[FV[f]]
            pos = l1[ok, None] * vs[0] + l2[ok, None] * vs[1] + l3[ok, None] * vs[2]
            xi, yi = px[ok].astype(int), py[ok].astype(int)
            pts3.append(pos); tx.append(xi); ty.append(yi)
        P = np.concatenate(pts3); TX = np.concatenate(tx); TY = np.concatenate(ty)
        isi, isd = iris[TY, TX], lum[TY, TX] < float(spec.get("dark_lum", 80))
        nrm = VN[np.unique(FV[faces].ravel())].mean(0)
        e1, e2 = tangent_basis(nrm)
        cen = P[isi].mean(0)
        P2 = np.c_[(P - cen) @ e1, (P - cen) @ e2]
        hull = ConvexHull(P2[isi])
        hv = P2[isi][hull.vertices] * float(spec.get("hull_shrink", 0.96))
        # point-in-convex-polygon test for the dark texels
        def inside(pt):
            m = True
            for k in range(len(hv)):
                a, b = hv[k], hv[(k + 1) % len(hv)]
                if (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0]) < 0:
                    return False
            return m
        cand = np.where(isd)[0]
        pup = np.array([k for k in cand if inside(P2[k])], int)
        if len(pup) < 10:
            raise SystemExit("REFUSED: %s: only %d pupil texels found" % (name, len(pup)))
        # only the largest connected dark cluster is the pupil (single linkage, link_mm): anti-aliased outline texels along the hull edge are not
        from scipy.cluster.hierarchy import fcluster, linkage
        cl = fcluster(linkage(P[pup], "single"), float(spec.get("link_mm", 0.5)) / 1000.0, criterion="distance")
        keep = np.argmax(np.bincount(cl))
        pup = pup[cl == keep]
        pp = P2[pup]
        ph = ConvexHull(pp)
        contour3 = P[pup][ph.vertices]
        # the pupil's TRUE outline (not its convex hull, which inflates a hooked shape): the pupil points rasterised on a cell_mm grid in the tangent plane, closed, filled, largest contour, simplified
        import cv2
        cell = float(spec.get("cell_mm", 0.1)) / 1000.0
        gx = np.floor((pp[:, 0] - pp[:, 0].min()) / cell).astype(int) + 8
        gy = np.floor((pp[:, 1] - pp[:, 1].min()) / cell).astype(int) + 8
        grid = np.zeros((gy.max() + 9, gx.max() + 9), np.uint8)
        grid[gy, gx] = 1
        from scipy.spatial import Delaunay                                   # an alpha shape: Delaunay triangles whose longest edge is under alpha_mm are filled (the texel samples of a pupil that spans several UV islands are sparse)
        tri = Delaunay(pp)
        for sm in tri.simplices:
            q = pp[sm]
            if max(np.linalg.norm(q[i] - q[(i + 1) % 3]) for i in range(3)) < float(spec.get("alpha_mm", 1.4)) / 1000.0:
                cv2.fillConvexPoly(grid, np.c_[gx[sm], gy[sm]].astype(np.int32), 1)
        k = int(spec.get("close_cells", 2))
        grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea)
        cnt = cv2.approxPolyDP(cnt, float(spec.get("simplify_cells", 1.2)), True)[:, 0, :].astype(float)
        out2 = np.c_[(cnt[:, 0] + 0.5 - 8) * cell + pp[:, 0].min(), (cnt[:, 1] + 0.5 - 8) * cell + pp[:, 1].min()]
        outline3 = cen + np.outer(out2[:, 0], e1) + np.outer(out2[:, 1], e2)
        centre3 = P[pup].mean(0)
        # the local sphere the eye surface follows: the head-surface vertices within 18 mm of the pupil
        vmask = np.unique(FV[faces].ravel())
        near = V[vmask][np.linalg.norm(V[vmask] - centre3, axis=1) < 0.018]
        sc, sr = fit_sphere(near) if len(near) >= 8 else (centre3 - nrm / np.linalg.norm(nrm) * 0.02, 0.02)
        if not (0.012 <= sr <= 0.08):
            sr = 0.025                                                          # a fit that is not credible: a 25 mm pivot
        nu = nrm / np.linalg.norm(nrm)
        sc = centre3 - nu * sr                      # the pivot sits one fitted radius straight BEHIND the pupil centre: the patch then turns about the centre of the sphere tangent to the surface at the pupil and slides along it
        # fill the pupil texels (and a 2 texel margin) with the iris colour field, in the COPY
        # the pupil's own texels plus its anti-aliased fringe (texels inside the iris hull that are NOT iris-coloured and lie within fringe_mm of the pupil); the lid outline outside the hull is never touched
        mask = np.zeros((H, W), bool)
        mask[TY[pup], TX[pup]] = True
        ptree = cKDTree(P[pup])
        dd, _ = ptree.query(P)
        hull_in = np.array([inside(P2[k]) for k in range(len(P))])
        near_p = dd < float(spec.get("fringe_mm", 1.4)) / 1000.0
        # the anti-aliased fringe passes the iris colour test (it is a pupil/iris blend), so it is told apart by its distance from the LOCAL iris colour: texels near the pupil whose colour is far from the iris texels farther out
        far_iris = isi & (dd > float(spec.get("fringe_mm", 1.4)) / 1000.0)
        ref = A[TY[far_iris], TX[far_iris]].mean(0) if far_iris.any() else np.array([170.0, 215.0, 40.0])
        off_col = np.abs(A[TY, TX] - ref).sum(1) > float(spec.get("fringe_colour_dist", 45))
        fr = np.where(hull_in & near_p & off_col)[0]
        mask[TY[fr], TX[fr]] = True
        mask = ndi.binary_dilation(mask, iterations=1)
        wgt2 = wgt.copy()
        wgt2[ndi.binary_dilation(mask, iterations=3)] = 0.0            # the fringe does not feed the iris colour field
        field2 = np.stack([ndi.gaussian_filter(A[..., c] * wgt2, 5) for c in range(3)], -1) / (ndi.gaussian_filter(wgt2, 5)[..., None] + 1e-6)
        out[mask] = field2[mask]
        report["eyes"][name] = {"faces": int(len(faces)), "texels_rasterised": int(len(P)), "iris_texels": int(isi.sum()), "pupil_texels": int(len(pup)), "islands_touched_texel_x": sorted(set((TX[pup] // 256 * 256).tolist())),
                                "pupil_centre_world": centre3.tolist(), "normal": (nrm / np.linalg.norm(nrm)).tolist(), "contour_world": contour3.tolist(), "outline_world": outline3.tolist(), "outline_area_mm2": round(float(cv2.contourArea(cnt.astype(np.float32))) * cell * cell * 1e6, 2), "hull_area_mm2": round(float(ph.volume) * 1e6, 2), "pupil_half_extent_mm": [round(float(np.ptp(pp[:, 0]) / 2) * 1000, 2), round(float(np.ptp(pp[:, 1]) / 2) * 1000, 2)],
                                "iris_half_extent_mm": [round(float(np.ptp(P2[isi][:, 0]) / 2) * 1000, 2), round(float(np.ptp(P2[isi][:, 1]) / 2) * 1000, 2)], "sphere_centre_world": sc.tolist(), "sphere_radius_mm": round(sr * 1000, 2), "pupil_dark_mean_rgb": A[TY[pup], TX[pup]].mean(0).round(0).tolist()}
    bx, by = spec.get("block_texel_xy", [4090, 4090])
    out[by:by + 4, bx:bx + 4] = tuple(spec.get("block_rgb", (6, 6, 8)))
    report["black_block_texel_xy"] = [bx, by]
    report["atlas"] = [W, H]
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(spec["out_png"])
    Path(spec["out_json"]).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print(json.dumps({k: (v if k != "eyes" else {n: {kk: vv for kk, vv in e.items() if kk not in ("contour_world",)} for n, e in v.items()}) for k, v in r.items()}, indent=1))
