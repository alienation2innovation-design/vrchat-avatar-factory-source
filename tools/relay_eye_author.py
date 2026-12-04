"""CLI: functional-eye AUTHORING on the reviewed topology interface (eyeballs, sockets, eyelids, Blink shape keys).

    python -m tools.relay_eye_author [--out-root builds/_work/relay-v1] [--interface DIR] [--frozen FILE]

Writes a FRESH `eye-author-<UTC>/` (never reuses one):
    eye-author.json            frozen-parameter hash, per-side eyeball / socket / lid numbers, every gate, metrics
    eye-author-views.json      per side: pivot, forward, up, axis, radius, look limits (+ basis) for the live viewer
    relay-eye-author.glb       DIAGNOSTIC derived working mesh: face body 'Relay_Body' with shape keys AF_Blink_025/050/075/Blink, plus one eyeball
                               object per side whose origin is the sphere centre.  Not a production candidate.
    relay-eye-author.npz       the same arrays (rest positions, the four frames, weights, groups)
    evidence: neutral front vs original (dE map), closed seam plot, void-ray maps, per-frame clearance table
Exit 0 means different things for the two kinds of run, and the printed line and `result_kind` in eye-author.json say which:
    FULL run (both sides)      exit 0 = every gate of BOTH eyes passed ("OVERALL PASS"; result_kind PASS).
    FOCUSED run (one --side)   exit 0 = the DIAGNOSTIC operation completed with a passing FOCUSED verdict (result_kind FOCUSED_DIAGNOSTIC_PASS).  It is NEVER avatar
                               readiness and never prints `OVERALL PASS`; the unselected side is SKIPPED ENTIRELY and the export is a bounded REGION_ONLY packet:
                               a `Relay_RegionWindow` node (never `Relay_Body`) with only the selected eye(s), their socket / lid structures and a local face window,
                               marked in the GLB (asset.extras.region_packet) and in a `region-packet.json` sidecar.  Consumers must refuse it as a face
                               (factory.qa.packet_guard).  `status` in eye-author.json is the typed kind, never the bare string PASS, for a focused run.
Host side only: no Blender, no Meshy, no writers.  Iris / pupil centres stay UNMEASURED / REFUSED and
drive nothing: the eyeball pivot is the centre of the authored sphere.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factory.dcc import relay_blink_frames as BF  # noqa: E402
from factory.iterate import loop as IT  # noqa: E402
from factory.dcc import relay_eye_author as A  # noqa: E402
from factory.dcc import relay_eye_author_build as B  # noqa: E402
from factory.dcc import relay_eye_author_export as X  # noqa: E402
from factory.dcc import relay_eye_procedural as PR  # noqa: E402
from factory.dcc import relay_eye_params as PRM  # noqa: E402
from factory.qa import eye_local_checks as LC  # noqa: E402
from factory.qa import eye_glb as GLB  # noqa: E402
from factory.qa import eye_measure as MEAS  # noqa: E402
from factory.qa import eye_routing as ROUTE  # noqa: E402
from factory.dcc import relay_eye_boundary as E  # noqa: E402
from factory.dcc import relay_eye_topology as TP  # noqa: E402
from factory.qa import eye_author as Q  # noqa: E402
from factory.qa import eye_topology as QT  # noqa: E402
from tools import relay_eye_boundary as T  # noqa: E402

SIDES = A.SIDES
REGION_WINDOW_RADIUS_M = 0.045          # a region packet keeps face triangles within this distance of an authored opening centre ...
REGION_WINDOW_EXCLUDE_M = 0.030         # ... and drops any within this distance of a skipped side's opening centre
PRODUCT, LINEAGE = "relay", "relay-v1"          # the packet's scope (region-packet-index/1)
FROZEN = ROOT / "contracts/eye/relay-eye-author-frozen-v12.json"
INTERFACE = ROOT / "builds/_work/relay-v1/eye-topology-20261007T145716Z"          # Codex-approved interface successor d048b0f7
INTERFACE_GLB_SHA = "13c7ab8d79817466b7293703f1806da913d72f4b366905edcfb93d2dd32cc353"


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _jd(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


class FrozenChanged(RuntimeError):
    pass


def apply_frozen(path):
    """Load the frozen v6 parameters, hash them, make them the live rules / thresholds (the code defaults must already equal them)."""
    raw = Path(path).read_bytes()
    frozen = json.loads(raw.decode("utf-8"))
    sha = hashlib.sha256(raw).hexdigest()
    applied = {}
    for k, v in frozen["author_rules"].items():
        applied[k] = v
        A.RULES[k] = tuple(v) if isinstance(v, list) else (dict(v) if isinstance(v, dict) else v)
    for k, v in frozen["thresholds"].items():
        applied["thr:" + k] = v
        Q.THRESHOLDS[k] = v
    return frozen, sha, applied


def verify_unchanged(path, sha, applied):
    if sha_file(path) != sha:
        raise FrozenChanged("frozen parameters file changed during the run")
    for k, v in applied.items():
        live = Q.THRESHOLDS[k[4:]] if k.startswith("thr:") else A.RULES[k]
        if (list(live) if isinstance(live, tuple) else live) != (list(v) if isinstance(v, (list, tuple)) else v):
            raise FrozenChanged("live parameter %r differs from the frozen value" % k)


def lab(rgb):
    return QT.srgb_to_lab(np.reshape(rgb, (-1, 3)))


# ------------------------------------------------------------------- poses

def side_masks(S, si):
    sm = S.side == si
    return np.where(sm, S.w_u, 0.0), np.where(sm, S.w_l, 0.0)


def pose_body(S, recs, cols, t, sides=None):
    sides = tuple(sides) if sides else tuple(recs)
    Pn = S.P.copy()
    Ps = S.P.copy()
    for side in sides:
        r = recs[side]
        sel = (S.side == r["side_index"]) & (S.owner == 1) & (S.dcyl != 0).any(1)
        Pn[sel] = A.pose_displaced(S.P[sel], r["E"], r["centre"], r["radius"], S.dcyl[sel], t)
        Ps[sel] = A.pose_displaced(S.P[sel], r["E"], r["centre"], r["radius"], S.dsm[sel], t)
    # the socket collar hangs from the margin: the SMOOTH part of its column's loop-vertex displacement, plus the margin-conforming correction fading over
    # the first rings, all scaled by the ring weight; then kept outside the shell sphere
    for side in sides:
        r = recs[side]
        idx = np.flatnonzero((S.owner == 2) & (S.side == r["side_index"]))
        lk = S.link[idx]
        # the collar turns WITH the lid about the eyeball: the cylindrical displacement (x, rho, phi about the axis through the centre along a) of the
        # loop vertex it hangs from, smooth part plus the conformity-profile share of the margin correction, scaled by the ring weight
        def cyl(Pp, Ep=r["E"], cp=r["centre"]):
            rel_ = (Pp - cp) @ Ep.T
            return np.stack([rel_[:, 0], np.hypot(rel_[:, 1], rel_[:, 2]), np.arctan2(rel_[:, 1], rel_[:, 2])], 1)
        c0, ctot, csm = cyl(S.P[lk]), cyl(Pn[lk]), cyl(Ps[lk])
        dphi = lambda a_, b_: (a_ - b_ + np.pi) % (2 * np.pi) - np.pi
        dcyl = np.stack([ctot[:, 0] - c0[:, 0], ctot[:, 1] - c0[:, 1], dphi(ctot[:, 2], c0[:, 2])], 1)
        dsm = np.stack([csm[:, 0] - c0[:, 0], csm[:, 1] - c0[:, 1], dphi(csm[:, 2], c0[:, 2])], 1)
        dd_ = dsm + S.link_c[idx, None] * (dcyl - dsm)
        cv = cyl(S.P[idx]) + S.link_w[idx, None] * dd_
        Pn[idx] = r["centre"] + np.stack([cv[:, 0], cv[:, 1] * np.sin(cv[:, 2]), cv[:, 1] * np.cos(cv[:, 2])], 1) @ r["E"]
        if t > 0:
            nr1, nl = r["collar_shape"]
            base = r["collar_base"]
            grid = (np.arange(nr1 * nl).reshape(nr1, nl) + base)
            inner = grid[1:nr1 - 1]                                 # rings 1 .. last-1 are free; ring 0 hangs from the margin, the last ring is the static shell ring
            for _ in range(int(A.RULES["collar_relax_iterations"])):
                up_, dn_ = Pn[np.roll(grid, 1, axis=1)[1:nr1 - 1]], Pn[np.roll(grid, -1, axis=1)[1:nr1 - 1]]
                ra_, rb_ = Pn[grid[0:nr1 - 2]], Pn[grid[2:nr1]]
                avg = (up_ + dn_ + ra_ + rb_) / 4.0
                Pn[inner] = (1 - A.RULES["collar_relax_weight"]) * Pn[inner] + A.RULES["collar_relax_weight"] * avg
            rel = Pn[idx] - r["centre"]
            d = np.linalg.norm(rel, axis=1)
            low = d < r["shell_radius"] - 1.0e-9
            Pn[idx[low]] = r["centre"] + rel[low] / np.maximum(d[low], 1e-30)[:, None] * r["shell_radius"]
    return Pn


def repair_patch_inversions(S, recs, cols, run_sides, frames, rules):
    """Sliver triangles of the reviewed patch (two margin vertices and one free vertex a fraction of a millimetre apart) flip at some Blink frame when the aperture was authored
    (the closing displacement of the free vertex differs a little from the margin's).  Free (non-margin) patch vertices of every triangle that is inverted at any of `frames` take the
    relaxed displacement of their one-ring (weight repair_relax_weight), repeated up to repair_max_rounds times, until no patch triangle is inverted.  The loop vertices (the
    exact closure) never change.  Returns dict(rounds, relaxed_vertices, remaining)."""
    ids = np.flatnonzero((S.owner == 1) & np.isin(S.side, [recs[s]["side_index"] for s in run_sides]))
    tris = S.patch_tris
    q0 = S.P[tris]
    n0 = np.cross(q0[:, 1] - q0[:, 0], q0[:, 2] - q0[:, 0])
    a0 = np.linalg.norm(n0, axis=1) / 2
    n0u = n0 / np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-30)
    ok = a0 * 1e6 >= Q.THRESHOLDS["min_neutral_area_mm2"]
    loop_ids = np.zeros(len(S.P), bool)
    for s in run_sides:
        loop_ids[recs[s]["loop"]] = True
    nb = {}
    for tr in tris:
        for i in range(3):
            nb.setdefault(int(tr[i]), set()).update((int(tr[(i + 1) % 3]), int(tr[(i + 2) % 3])))
    lam = rules["repair_relax_weight"]
    mind = rules["repair_min_normal_dot"]
    relaxed = set()
    rounds = 0
    remaining = 0
    for rounds in range(int(rules["repair_max_rounds"]) + 1):
        bad = np.zeros(len(tris), bool)
        for f in frames:
            Pt = pose_body(S, recs, cols, f, sides=run_sides)
            q = Pt[tris]
            n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
            nd = (n * n0u).sum(1) / np.maximum(np.linalg.norm(n, axis=1), 1e-30)
            bad |= (nd < mind) & ok
        remaining = int(bad.sum())
        if not remaining or rounds == int(rules["repair_max_rounds"]):
            break
        vs = set(int(v) for v in np.unique(tris[bad]))
        grow = set(vs)
        for v in vs:
            grow |= nb.get(v, set())
        todo = [v for v in grow if not loop_ids[v] and S.owner[v] == 1 and (S.dcyl[v] != 0).any()]
        newc, news = {}, {}
        for v in todo:
            nn = [u for u in nb.get(v, ()) if (S.dcyl[u] != 0).any() or loop_ids[u]]
            if nn:
                newc[v] = (1 - lam) * S.dcyl[v] + lam * np.mean([S.dcyl[u] for u in nn], axis=0)
                news[v] = (1 - lam) * S.dsm[v] + lam * np.mean([S.dsm[u] for u in nn], axis=0)
        for v in newc:
            S.dcyl[v], S.dsm[v] = newc[v], news[v]
        relaxed |= set(newc)
    return dict(rounds=int(rounds), relaxed_vertices=int(len(relaxed)), remaining_inverted_patch_triangles=int(remaining), min_normal_dot_target=float(mind))


def choose_collar_diagonals(S, recs, cols, frames=(0.25, 0.5, 0.75, 1.0), sides=None):
    """Authored connectivity of the collar: every quad between two rings is split along the diagonal that keeps BOTH of its triangles oriented and uncollapsed through
    the Blink frames (a twisted quad has one good and one bad diagonal).  Deterministic: the better of the two by the minimum normal dot, then the minimum area ratio."""
    sides = tuple(sides) if sides else SIDES
    poses = [pose_body(S, recs, cols, f, sides=sides) for f in frames]
    tris = S.collar_tris.copy()
    changed = 0
    for side in sides:
        r = recs[side]
        nr1, nl = r["collar_shape"]
        base = r["collar_base"]
        for rr in range(nr1 - 1):
            k = np.arange(nl)
            a, b = base + rr * nl + k, base + rr * nl + (k + 1) % nl
            c, d = base + (rr + 1) * nl + (k + 1) % nl, base + (rr + 1) * nl + k
            opt = {0: [(a, b, c), (a, c, d)], 1: [(a, b, d), (b, c, d)]}
            score = {}
            for o_, trs in opt.items():
                worst_dot = np.full(nl, np.inf)
                worst_ar = np.full(nl, np.inf)
                for (x, y, z) in trs:
                    q0 = S.P[np.stack([x, y, z], 1)]
                    n0 = np.cross(q0[:, 1] - q0[:, 0], q0[:, 2] - q0[:, 0])
                    a0 = np.linalg.norm(n0, axis=1)
                    n0u = n0 / np.maximum(a0[:, None], 1e-30)
                    for Pt in poses:
                        q1 = Pt[np.stack([x, y, z], 1)]
                        n1 = np.cross(q1[:, 1] - q1[:, 0], q1[:, 2] - q1[:, 0])
                        a1 = np.linalg.norm(n1, axis=1)
                        worst_dot = np.minimum(worst_dot, (n1 * n0u).sum(1) / np.maximum(a1, 1e-30))
                        worst_ar = np.minimum(worst_ar, a1 / np.maximum(a0, 1e-30))
                score[o_] = (worst_dot, worst_ar)
            use1 = (score[1][0] > score[0][0] + 1e-9)
            # rows of this ring pair in the collar triangle list: two per column, in the order of collar_triangles (a,b,c),(a,c,d) per k, ring-major
            start = int(sum(len(recs[s_]["loop"]) * (recs[s_]["collar_shape"][0] - 1) * 2 for s_ in sides[:sides.index(side)])) + rr * nl * 2
            for kk in np.flatnonzero(use1):
                row = start + 2 * kk
                tris[row] = (a[kk], b[kk], d[kk])
                tris[row + 1] = (b[kk], c[kk], d[kk])
                changed += 1
    S.collar_tris = tris
    return changed


def rotation_about(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(np.asarray(axis, float))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def look_rotation(rec, name, limits):
    """Rotation matrix (world) of the eyeball for a look limit.  Positive rotation about `a` tilts the forward axis DOWN (a x n = -u)."""
    a, u, n = rec["E"]
    if name == "none":
        return np.eye(3)
    if name == "up":
        return rotation_about(a, -np.radians(limits["up"]))
    if name == "down":
        return rotation_about(a, np.radians(limits["down"]))
    inward_dir = -np.sign(rec["centre"][0]) * np.array([1.0, 0.0, 0.0])
    inward_sign = 1.0 if float(a @ inward_dir) > 0 else -1.0       # does +a point towards the midline?
    ang = np.radians(limits["inward"] if name == "in" else limits["outward"])
    toward_a = (inward_sign > 0) if name == "in" else (inward_sign < 0)
    return rotation_about(u, ang if toward_a else -ang)


# ------------------------------------------------------------------- evidence helpers

def front_view(rec, Pose, S, eye_world, eye_tris, groups, half, res, direction=None, centre_xy=(0.0, 0.0)):
    """Exact front-most triangle of an orthographic view of the posed face body + eyeball.  Returns (fid, z, bary, group_of_triangle, VF)."""
    o, E_ = rec["o"], rec["E"]
    d = E_[2] if direction is None else direction
    VF = A.view_frame(d, E_[1])
    V = np.vstack([Pose, eye_world])
    L = (V - o) @ VF.T
    T_all = np.vstack([groups["tris"], eye_tris + len(Pose)])
    G = np.concatenate([groups["gid"], np.full(len(eye_tris), 4, np.int8)])
    fid, z, bary = A.raster_front(L, T_all, half, res, centre_xy)
    return fid, z, bary, G, T_all, L, VF


def project_polygon(points_world, o, VF, half, res, centre_xy=(0.0, 0.0)):
    import cv2
    L = (np.asarray(points_world) - o) @ VF.T
    n = int(round(2 * half / res))
    px = np.stack([(L[:, 0] - centre_xy[0] + half) / res - 0.5, (half - (L[:, 1] - centre_xy[1])) / res - 0.5], 1)
    img = np.zeros((n, n), np.uint8)
    cv2.fillPoly(img, [np.round(px * 16).astype(np.int32)], 1, shift=4)
    return img.astype(bool)


def png_bytes(arr):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.asarray(arr, np.uint8)).save(b, format="PNG")
    return b.getvalue()


# ------------------------------------------------------------------- main

def load_patch_atlas(glb_path):
    """The patch material's base colour image of the interface glb (the original painted face around the eye)."""
    from PIL import Image
    from factory.dcc import gltf
    d, binary = gltf._read_container(Path(glb_path))
    mat = next(m for m in d["materials"] if m.get("name") == "eye_patch_original_chart")
    tex = d["textures"][mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    payload, _ = gltf._view_bytes(d, [binary], d["images"][tex["source"]]["bufferView"])
    return np.array(Image.open(io.BytesIO(bytes(payload))).convert("RGB"))


def closed_eye_counts(S, recs, r, P_closed, atlas, views_n=6):
    """At Blink 100: from several view directions, pixels of the closed eye that still show the eyeball / collar / shell, and lid pixels near the seam showing painted
    eyeball colour.  Returns {view: dict(visible, bad_colour)}."""
    from scipy import ndimage as ndi
    a, u, n = r["E"]
    ico = r["eye_dirs"]
    P = np.vstack([P_closed, r["eye_world"]])
    eyeT = r["eye_faces"] + len(P_closed)
    T = np.vstack([S.budget_tris, S.patch_tris, S.collar_tris, S.shell_tris, eyeT])
    inb = (np.maximum(S.w_u, S.w_l)[S.patch_tris] >= 1.0 - 1e-9).all(1) & (S.owner[S.patch_tris] == 1).all(1) & (S.side[S.patch_tris[:, 0]] == r["side_index"])
    G = np.concatenate([np.zeros(len(S.budget_tris), int), np.where(inb, 5, 1), np.full(len(S.collar_tris), 2), np.full(len(S.shell_tris), 3), np.full(len(eyeT), 4)])     # 5 = clean lid band
    dirs = {"eye-forward": n, "world +Z": np.array([0.0, 0.0, 1.0]), "+20 in-plane": np.cos(0.35) * n + np.sin(0.35) * a, "-20 in-plane": np.cos(0.35) * n - np.sin(0.35) * a,
            "+20 up": np.cos(0.35) * n + np.sin(0.35) * u, "-20 up": np.cos(0.35) * n - np.sin(0.35) * u}
    out = {}
    res = 0.0001
    half = 0.03
    H, W = atlas.shape[:2]
    for name, d in dirs.items():
        right, up, zv = A.view_frame(d, u)
        Mv = np.stack([right, up, zv])
        L = (P - r["o"]) @ Mv.T
        fid, z, bary = A.raster_front(L, T, half, res)[:3]
        hit = fid >= 0
        g = np.where(hit, G[np.where(hit, fid, 0)], -1)
        # restrict to the neighbourhood of the opening (the rest of the head behind the eye is not this eye's business)
        loopL = L[r["loop"]][:, :2]
        mask = np.zeros(fid.shape, bool)
        ci = np.clip(np.round((loopL[:, 0] + half) / res - 0.5).astype(int), 0, fid.shape[1] - 1)
        cj = np.clip(np.round((half - loopL[:, 1]) / res - 0.5).astype(int), 0, fid.shape[0] - 1)
        mask[cj, ci] = True
        near = ndi.binary_dilation(mask, iterations=int(0.0025 / res))
        inside = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=int(0.004 / res)))
        vis_mask = ndi.binary_opening(np.isin(g, (2, 3, 4)) & inside, structure=np.ones((3, 3), bool))      # a see-through region must be at least 0.3 mm wide: isolated 1-pixel rasteriser specks on a seam (micron T-junction cracks between the two lid polylines) are not visible
        visible = int(vis_mask.sum())
        jj, ii = np.nonzero((g == 1) & near)
        tri = T[fid[jj, ii]]
        uv = np.einsum("mk,mkj->mj", bary[jj, ii], S.UV[tri])
        x = np.clip((uv[:, 0] * W).astype(int), 0, W - 1)
        y = np.clip((uv[:, 1] * H).astype(int), 0, H - 1)
        c = atlas[y, x].astype(float)
        bad = ((c[:, 2] > c[:, 0] + 25) & (c[:, 2] > c[:, 1]) & (c[:, 2] > 90)) | (c.min(1) > 200)      # iris blue (not the blue-black of the eyeliner) or sclera white
        out[name] = dict(visible=visible, bad_colour=int(bad.sum()))
    return out


SOURCE_TARGET = ROOT / "contracts/eye/relay-eye-source-target-v1.json"


def load_source_target(rules, path=None):
    """The source-matched target (derived from the ORIGINAL Meshy, never from a candidate) is hash-bound by the frozen contract: a changed target is refused."""
    if "source_target_sha256" not in rules:
        return None
    tp = Path(path) if path else SOURCE_TARGET
    if sha_file(tp) != rules["source_target_sha256"]:
        raise A.AuthorRefused("the source-matched target contract %s does not match the frozen source_target_sha256" % tp)
    return json.loads(tp.read_text("utf-8"))


def run(out_root, frozen_path=None, interface=None, mode=None):
    """mode: factory.iterate IterationMode.  None or full_certification = the certification run (both sides, every gate, export, evidence); otherwise a FAST LOOP:
    only the selected sides are gated for void / fidelity, nothing is exported unless asked, and the output goes under builds/_dev with FAST_LOOP.json (never certifiable)."""
    frozen_path = Path(frozen_path) if frozen_path else FROZEN
    interface = Path(interface) if interface else INTERFACE
    A.need(sha_file(interface / "repaired-working-mesh.glb") == INTERFACE_GLB_SHA, "the reviewed interface glb differs from the declared one")   # before ANY mkdir/write
    frozen, frozen_sha, applied = apply_frozen(frozen_path)
    rules = A.RULES
    cov_start = PRM.coverage_problems(frozen, A.RULES, Q.THRESHOLDS)
    missing_reg = [p_ for p_ in cov_start if "is not in the frozen contract" in p_]
    if missing_reg:
        raise A.AuthorRefused("frozen coverage: the frozen contract %s lacks output-affecting parameters (%d): %s" % (frozen_path, len(missing_reg), "; ".join(missing_reg[:6])))
    A.RULES.reset_tracking()
    Q.THRESHOLDS.reset_tracking()
    target = load_source_target(rules)
    full = mode is None or mode.full_certification
    # source routing (Lead, ef29f1dd): a painted-eye source must use the clean authored texture method; patch projection is REFUSED here, not advised
    source_class = ROUTE.classify_glb(T.SOURCE)
    texture_method = PR.TEXTURE_METHOD if rules.get("eye_method") == "procedural" else "project_painted_patch"
    ROUTE.require_clean_texture_method(source_class, texture_method)
    run_sides = SIDES if full else tuple(mode.sides)
    if set(run_sides) != set(SIDES) and rules.get("eye_method") != "procedural":
        raise A.AuthorRefused("a one-side REGION_ONLY packet is only built by the procedural eye method (the legacy painted-eye path iterates both sides)")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if full:
        out = Path(out_root) / f"eye-author-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = IT.fast_output_dir(ROOT, "relay", "eye-author")
        IT.write_fast_marker(out, reason="eye-author fast loop (diagnostic checkpoint; gates of the unselected side not evaluated)",
                             inputs=dict(interface=str(interface), frozen=str(frozen_path), frozen_sha256=frozen_sha), mode=mode)
    A.need(sha_file(interface / "repaired-working-mesh.glb") == INTERFACE_GLB_SHA, "the reviewed interface glb differs from the declared one")
    inputs = dict(interface_dir=str(interface), interface_glb_sha256=sha_file(interface / "repaired-working-mesh.glb"), interface_npz_sha256=sha_file(interface / "repaired-working-mesh.npz"),
                  opening_left_sha256=sha_file(interface / "opening-left.json"), opening_right_sha256=sha_file(interface / "opening-right.json"),
                  overlay_sha256=sha_file(interface / "eye-overlay3.json"),
                  frozen_v4_sha256=sha_file(ROOT / "contracts/eye/relay-eye-topology-frozen-v4.json"), frozen_v5_sha256=sha_file(ROOT / "contracts/eye/relay-eye-topology-frozen-v5.json"),
                  source_sha256=T.SOURCE_SHA)
    world = E.load_world(T.SOURCE, T.SOURCE_SHA, T.TARGET, T.TARGET_SHA, T.PARAMS, T.REGISTRATION, T.OLD_OVERLAY)
    sc = world["scale"]
    iface = A.load_interface(interface)
    params = world["params"]
    S = B.State(iface)
    recs = {}
    for si, side in enumerate(SIDES):
        recs[side] = B.author_side(S, si, side, iface, world, params, rules, authored=side in run_sides)
    n_prefix_interface = S.n_interface
    # ---- eye textures (the ORIGINAL painted eye through the opening) and UV of collar + eyeballs
    panels, masks, charts = [None] * len(SIDES), [None] * len(SIDES), [None] * len(SIDES)
    for side in run_sides:                                              # a skipped side has no panel, mask or chart
        r = recs[side]
        panel, inside, ch = A.eye_texture_panel(world, r["o"], r["E"], r["hole_polygon_xy"])
        panels[r["side_index"]], masks[r["side_index"]], charts[r["side_index"]] = panel, inside, ch
        r["panel_half_m"] = 0.040
    _blank = next(p_ for p_ in panels if p_ is not None)
    atlas = np.concatenate([p_ if p_ is not None else np.zeros_like(_blank) for p_ in panels], axis=1)
    half_s = 0.040
    procedural = rules.get("eye_method") == "procedural"
    iris_ref = {}
    if procedural:
        for side in run_sides:
            si_ = recs[side]["side_index"]
            try:
                design0 = PR.fit_design(panels[si_], masks[si_], sc)
                src_img = np.clip(charts[si_]["rgb"], 0, 255)[::-1]
                px_ = 1.0e-4 / sc
                mp_ = dict(dark_max=rules["design_dark_max"], blue_margin=rules["design_blue_margin"], blue_min=rules["design_blue_min"], reach=rules["design_pupil_dark_reach"])
                cpx0 = ((design0["centre_xy_mm"][0] / 1e3 * sc + 0.04) / 1e-4 - 0.5, (0.04 - design0["centre_xy_mm"][1] / 1e3 * sc) / 1e-4 - 0.5, design0["radius_mm"] / 1e3 * sc / 1e-4)
                src_measure = MEAS.measure_all(src_img, masks[si_], cpx0, px_ * 1e3, **mp_)
                dsg_ = PR.match_design(design0, masks[si_], src_measure, px_ * 1e3)
                cpx = ((dsg_["centre_xy_mm"][0] / 1e3 * sc + 0.04) / 1e-4 - 0.5, (0.04 - dsg_["centre_xy_mm"][1] / 1e3 * sc) / 1e-4 - 0.5, dsg_["radius_mm"] / 1e3 * sc / 1e-4)
                iris_ref[side] = dict(dsg_, source_measure=src_measure, source_image=src_img, iris_circle_px=cpx)
            except ValueError as exc:
                raise A.AuthorRefused("%s eye: the iris design reference could not be fitted from the painted eye (%s)" % (side, exc))

    def eye_uv(P, rec):
        loc = (P - rec["o"]) @ rec["E"].T
        u = (loc[:, 0] * sc + half_s) / (2 * half_s)
        v = (half_s - loc[:, 1] * sc) / (2 * half_s)
        u = np.clip(u, 0.002, 0.998)
        v = np.clip(v, 0.002, 0.998)
        return np.stack([0.5 * u + 0.5 * rec["side_index"], v], 1)
    for side in run_sides:
        r = recs[side]
        idx = np.flatnonzero((S.owner == 2) & (S.side == r["side_index"]))
        ico, fs = A.icosphere(rules["sphere_subdivisions"])
        fs = fs.copy()
        q = ico[fs]
        outward = (np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * q.mean(1)).sum(1) < 0
        fs[outward] = fs[outward][:, [0, 2, 1]]
        r["eye_dirs"] = ico
        r["eye_faces"] = fs
        r["eye_world"] = r["centre"] + r["radius"] * ico
        if procedural:
            S.UV[idx] = 0.5                                              # the collar / shell carry a flat interior material, no texture
            if side in iris_ref:
                a_, u_, n_ = r["E"]
                cxy = np.array(iris_ref[side]["centre_xy_mm"]) / 1000.0     # the design iris centre seen along the eye forward, in the opening frame
                ray_o = r["o"] + cxy[0] * a_ + cxy[1] * u_
                oc = ray_o - r["centre"]
                bq, cq = oc @ n_, oc @ oc - r["radius"] ** 2
                disc = bq * bq - cq
                if disc <= 0:
                    raise A.AuthorRefused("%s eye: the design iris centre does not hit the authored eyeball" % side)
                hit = ray_o + (-bq + np.sqrt(disc)) * n_                  # front surface seen from +n
                iris_dir = (hit - r["centre"]) / r["radius"]
                r["iris_frame"] = PR.iris_frame(n_, u_, iris_dir)
                r["iris_radius_m"] = iris_ref[side]["radius_mm"] / 1000.0
                r["eye_uv"] = PR.eyeball_uv(ico, r["iris_frame"])
                dsg = iris_ref[side]
                pe = rules["iris_pupil_edge_mm"] / 1e3
                le = rules["iris_limbus_edge_mm"] / 1e3
                r["design"] = dict(centre_xy_mm=dsg["centre_xy_mm"], radius_mm=dsg["radius_mm"], pupil_ratio=dsg["pupil_ratio"], fit=dsg.get("fit"), pupil_edge_mm=pe * 1e3, limbus_edge_mm=le * 1e3,
                                   iris_outer=dsg["iris_outer"], iris_inner=dsg["iris_inner"])
                src_rgb_ = np.asarray(iris_ref[side]["source_image"], float)
                wh_ = (src_rgb_.min(-1) > rules["sclera_min_channel"]) & masks[r["side_index"]]
                sclera_rgb = tuple(float(x_) for x_ in np.median(src_rgb_[wh_], axis=0)) if wh_.sum() >= rules["sclera_min_pixels"] else tuple(float(x_) for x_ in rules["sclera_fallback_rgb"])
                sclera_shade = tuple(rules["sclera_shade_factor"] * x_ for x_ in sclera_rgb) if wh_.sum() >= rules["sclera_min_pixels"] else tuple(float(x_) for x_ in rules["sclera_shade_fallback_rgb"])
                r["eye_texture"] = PR.make_texture(int(rules["eyeball_texture_px"]), r["radius"], r["iris_radius_m"], dsg["pupil_ratio"], pe, le,
                                                   dict(iris_outer=tuple(dsg["iris_outer"]), iris_inner=tuple(dsg["iris_inner"]), sclera=sclera_rgb, sclera_shade=sclera_shade))
            else:
                r["eye_uv"] = np.full((len(ico), 2), 0.5)
        else:
            S.UV[idx] = eye_uv(S.P[idx], r)
            r["eye_uv"] = eye_uv(r["eye_world"], r)
    patch_atlas = load_patch_atlas(interface / "repaired-working-mesh.glb")
    if procedural:
        # the painted eye outline is repainted around the AUTHORED aperture: thin even liner + lid skin (atlas texels only; no vertex, no uv)
        if "lid_method" in rules and rules["lid_method"] == "source_band":
            patch_atlas, lid_paint = A.paint_source_lid(S, recs, patch_atlas, run_sides, rules)
        else:
            patch_atlas, lid_paint = A.paint_clean_lid(S, recs, patch_atlas, run_sides, rules)
        rim_changed, band_edge_changed = {}, {}
    else:
        lid_paint = {}
        rim_changed = A.rim_recolour(S, recs, patch_atlas, rules)
        band_edge_changed = {}
    # ---- old eye shells: budget triangles with a vertex inside a shell sphere are removed (the eyeball occupies that volume)
    removed_old = {}
    keep = np.ones(len(S.budget_tris), bool)
    for side in run_sides:
        r = recs[side]
        inside_any = (np.linalg.norm(S.P[S.budget_tris] - r["centre"], axis=2) < r["shell_radius"] + 0.0005).any(1)
        removed_old[side] = int(inside_any.sum())
        keep &= ~inside_any
    for s_ in SIDES:
        removed_old.setdefault(s_, 0)
    removed_idx = np.flatnonzero(~keep)
    S.budget_tris = S.budget_tris[keep]
    # ---- closing functions per side
    cols = {}
    for side in run_sides:
        r = recs[side]
        cols[side] = A.column_functions(r["E"], r["centre"], S.P[r["upper_ids"]], S.P[r["lower_ids"]], r["radius"], rules)
    if rules.get("collar_diagonals"):
        choose_collar_diagonals(S, recs, cols, sides=run_sides)
    if not full:
        # an unauthored side keeps its reviewed-interface state: no socket, no eyeball
        for tri_attr in ("collar_tris", "shell_tris"):
            tris_ = getattr(S, tri_attr)
            sd_ = S.side[tris_[:, 0]]
            setattr(S, tri_attr, tris_[np.isin(sd_, [recs[s_]["side_index"] for s_ in run_sides])])
    fractions = list(rules["blink_fractions"])
    weights17 = [k / 16 for k in range(17)]
    repair_report = {}
    if procedural:
        repair_report = repair_patch_inversions(S, recs, cols, run_sides, sorted(set(weights17 + fractions)), rules)
    groups = dict(tris=np.vstack([S.budget_tris, S.patch_tris, S.collar_tris, S.shell_tris]),
                  gid=np.concatenate([np.full(len(S.budget_tris), 0, np.int8), np.full(len(S.patch_tris), 1, np.int8), np.full(len(S.collar_tris), 2, np.int8),
                                      np.full(len(S.shell_tris), 3, np.int8)]))
    T_body = groups["tris"]
    P0 = S.P
    q0 = P0[T_body]
    n0 = np.cross(q0[:, 1] - q0[:, 0], q0[:, 2] - q0[:, 0])
    a0 = np.linalg.norm(n0, axis=1) / 2
    n0u = n0 / np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-30)
    problems = {s: [] for s in SIDES}
    glob_problems = []
    report = dict(schema=A.SCHEMA, created_utc=stamp, tool="tools/relay_eye_author.py", status="PENDING", inputs=inputs,
                  frozen_parameters=dict(path=str(frozen_path.relative_to(ROOT)).replace("\\", "/") if str(frozen_path).startswith(str(ROOT)) else str(frozen_path),
                                         sha256=frozen_sha, version=frozen["version"]),
                  note="DIAGNOSTIC derived working mesh - not a production candidate; iris / pupil centres are UNMEASURED / REFUSED and drive nothing", eyes={})
    # ---- poses over the 17 sampled weights
    poses = {}
    for t in sorted(set(weights17 + fractions)):
        poses[round(t, 6)] = pose_body(S, recs, cols, t, sides=run_sides)
    clear = {s: dict(lid={}, socket={}) for s in SIDES}
    slack = {s: {} for s in SIDES}
    slack_bins = {s: {} for s in SIDES}
    ar_min = np.full(len(T_body), np.inf)
    ar_max = np.zeros(len(T_body))
    nd_min = np.full(len(T_body), np.inf)
    for t, Pt in poses.items():
        qt = Pt[T_body]
        nt = np.cross(qt[:, 1] - qt[:, 0], qt[:, 2] - qt[:, 0])
        ar = np.linalg.norm(nt, axis=1) / 2 / np.maximum(a0, 1e-30)
        nd = (nt * n0u).sum(1) / np.maximum(np.linalg.norm(nt, axis=1), 1e-30)
        ar_min = np.minimum(ar_min, ar)
        ar_max = np.maximum(ar_max, ar)
        nd_min = np.minimum(nd_min, nd)
        for side in run_sides:
            r = recs[side]
            wu, wl = side_masks(S, r["side_index"])
            lid = (S.owner == 1) & ((wu > 0) | (wl > 0))
            soc = ((S.owner == 2) | (S.owner == 3)) & (S.side == r["side_index"])
            c, R = r["centre"], r["radius"]
            clear[side]["lid"][t] = float((np.linalg.norm(Pt[lid] - c, axis=1) - R).min() * 1000)
            clear[side]["socket"][t] = float((np.linalg.norm(Pt[soc] - c, axis=1) - R).min() * 1000)
            # lid-lid order per lid_lid_bin_mm column
            rel = (Pt - c) @ r["E"].T
            phi = np.arctan2(rel[:, 1], rel[:, 2])
            rho = np.hypot(rel[:, 1], rel[:, 2])
            up_set = (S.owner == 1) & (wu > 0)
            lo_set = (S.owner == 1) & (wl > 0)
            xb_u = np.floor(rel[up_set, 0] / (A.RULES["lid_lid_bin_mm"] / 1000.0)).astype(int)
            xb_l = np.floor(rel[lo_set, 0] / (A.RULES["lid_lid_bin_mm"] / 1000.0)).astype(int)
            per_bin = {}
            for b in set(xb_u.tolist()) & set(xb_l.tolist()):
                pu_min = phi[up_set][xb_u == b].min()
                pl_max = phi[lo_set][xb_l == b].max()
                per_bin[b] = (pu_min - pl_max) * float(rho[up_set][xb_u == b].mean()) * 1000
            slack_bins[side][t] = per_bin
            base = slack_bins[side].get(0.0, per_bin)
            # a crossing that exists at rest (the painted wing hangs below the lower margin) is not penetration; only a NEW crossing counts
            slack[side][t] = float(min([v - min(base.get(b, 0.0), 0.0) for b, v in per_bin.items()] + [0.0]))
    # ---- per-side gates
    cl_bound = Q.THRESHOLDS["lid_clearance_bound_mm"]
    for side in run_sides:
        r = recs[side]
        pr = problems[side]
        pr += Q.check_clearance(clear[side]["lid"], "%s lid vs eyeball" % side)
        pr += Q.check_clearance(clear[side]["socket"], "%s socket vs eyeball" % side, bound_mm=rules["socket_gap_mm"] * 0.5)
        pr += Q.check_lid_lid(slack[side])
        for lid_name, ids in (("upper", r["upper_ids"]), ("lower", r["lower_ids"])):
            order = np.arange(len(ids))                       # the chain is ordered along the outline
            chains = {t_: ((Pt_[np.asarray(ids)[order]] - r["centre"]) @ r["E"].T) for t_, Pt_ in poses.items()}
            pr += Q.check_margin_order(chains, "%s %s margin" % (side, lid_name))
        # seam at 100 %: 33 columns of both margins
        P1 = poses[1.0]
        c, E_ = r["centre"], r["E"]
        U, L_ = P1[r["upper_ids"]], P1[r["lower_ids"]]
        xu, xl = ((U - c) @ E_.T)[:, 0], ((L_ - c) @ E_.T)[:, 0]
        ou, ol = np.arange(len(xu)), np.arange(len(xl))
        # 33 columns at equal fractions of the ARC LENGTH of each posed rim (both rims run canthus to canthus)
        def at_fractions(V):
            s_ = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(V, axis=0), axis=1))])
            f33 = np.linspace(0.0, 1.0, 33) * s_[-1]
            return np.stack([np.interp(f33, s_, V[:, k]) for k in range(3)], 1)
        u33 = at_fractions(U[ou])
        l33 = at_fractions(L_[ol])
        seam_problems = Q.check_seam(u33, l33, "%s closure" % side)
        pr += seam_problems
        r["seam"] = dict(gap_max_mm=float(np.linalg.norm(u33 - l33, axis=1).max() * 1000), upper33=u33, lower33=l33)
        # static regions
        wu, wl = side_masks(S, r["side_index"])
        eb_idx = np.flatnonzero((S.owner == 1) & (np.linalg.norm(S.P - r["o"], axis=1) < 0.05))
        exy = ((S.P[eb_idx] - r["o"]) @ r["E"].T)[:, :2]
        in_brow = np.zeros(len(eb_idx), bool)
        for poly in r["eyebrow_polys"]:
            in_brow |= TP.point_in_polygon(exy, poly) | (A._dist_to_polyline(exy, poly, closed=True)[0] < 1e-9)
        disp = np.stack([np.linalg.norm(poses[round(f, 6)][eb_idx[in_brow]] - S.P[eb_idx[in_brow]], axis=1) for f in fractions]) if in_brow.any() else np.zeros((1, 1))
        pr += Q.check_static_exact(disp, "%s eyebrow vertices" % side)
        r["eyebrow_vertices"] = int(in_brow.sum())
        # band membership: random samples inside the band polygon, located on the cut patch
        band = np.array(iface["overlay"]["eyes"][side]["regions"]["upper_lid"][0])
        bxy = r["band_polygon_xy"]                          # the band polygon as the author moved it with the aperture (equal to the overlay polygon when the aperture is untouched)
        rng = np.random.default_rng(7)
        lo_, hi_ = bxy.min(0), bxy.max(0)
        cand = rng.uniform(lo_, hi_, size=(6000, 2))
        cand = cand[TP.point_in_polygon(cand, bxy)]
        VF = r["E"]
        Lp = (S.P - r["o"]) @ VF.T
        # exact point location (barycentric containment in the eye-frame xy projection), not a raster: a 0.2 mm pixel centre is not the sample
        tri_xy = Lp[S.patch_tris][:, :, :2]
        cen = tri_xy.mean(1)
        rad = np.linalg.norm(tri_xy - cen[:, None, :], axis=2).max(1)
        from scipy.spatial import cKDTree
        tree = cKDTree(cen)
        f_hit = np.full(len(cand), -1, np.int64)
        best_depth = np.full(len(cand), -np.inf)
        for si_, pt in enumerate(cand):
            for ti_ in tree.query_ball_point(pt, float(rad.max()) + 1e-9):
                a_, b_, c_ = tri_xy[ti_]
                d_ = (b_[0] - a_[0]) * (c_[1] - a_[1]) - (b_[1] - a_[1]) * (c_[0] - a_[0])
                if abs(d_) < 1e-18:
                    continue
                w1 = ((pt[0] - a_[0]) * (c_[1] - a_[1]) - (pt[1] - a_[1]) * (c_[0] - a_[0])) / d_
                w2 = ((b_[0] - a_[0]) * (pt[1] - a_[1]) - (b_[1] - a_[1]) * (pt[0] - a_[0])) / d_
                if min(w1, w2, 1 - w1 - w2) >= -1e-9:
                    z_ = (1 - w1 - w2) * Lp[S.patch_tris[ti_, 0], 2] + w1 * Lp[S.patch_tris[ti_, 1], 2] + w2 * Lp[S.patch_tris[ti_, 2], 2]
                    if z_ > best_depth[si_]:          # the front-most surface along the eye forward
                        best_depth[si_], f_hit[si_] = z_, ti_
        good = f_hit >= 0
        wmax = np.maximum(wu, wl)                      # the band belongs to the moving lid: the upper lid, or the lower lid where a painted wing hangs below the lower margin
        tri_w = np.where(good[:, None], wmax[S.patch_tris[np.where(good, f_hit, 0)]], 0.0)
        frac = float((tri_w.min(1) >= 1.0 - 1e-12)[good].mean()) if good.any() else 0.0
        r["band_membership"] = dict(samples=int(good.sum()), fraction_all_vertices_weight_one=frac, uncovered_samples=int((~good).sum()))
        pr += Q.check_band_membership(frac, 0.0)
        r["cut_texture_check"] = "UV interpolated barycentrically on the parent; see cut report"
    # triangle collapse / inversion over all frames
    cen_t = P0[T_body].mean(1)
    side_mask = np.zeros(len(T_body), bool)
    for s_ in run_sides:
        side_mask |= np.linalg.norm(cen_t - recs[s_]["centre"], axis=1) < 0.05
    tri_problems_by_side = {}
    for s_ in run_sides:
        m_ = np.linalg.norm(cen_t - recs[s_]["centre"], axis=1) < 0.05
        tri_problems_by_side[s_] = Q.check_no_collapse(ar_min[m_], nd_min[m_], (a0 * 1e6)[m_])
    pr_all = Q.check_no_collapse(ar_min[side_mask], nd_min[side_mask], (a0 * 1e6)[side_mask])
    glob_problems += pr_all
    # attribute the inverted / collapsed triangles to their triangles, side and region (report) -- ids are indices into the face-body triangle list
    tri_attr = {}
    bad_t = np.flatnonzero(side_mask & (a0 * 1e6 >= Q.THRESHOLDS["min_neutral_area_mm2"]) & ((nd_min < Q.THRESHOLDS["normal_dot_min"]) | (ar_min < Q.THRESHOLDS["area_ratio_min"])))
    gid_names = ["budget", "patch", "collar", "shell"]
    for i_ in bad_t:
        sd_ = next((s_ for s_ in run_sides if np.linalg.norm(cen_t[i_] - recs[s_]["centre"]) < 0.05), None)
        tri_attr.setdefault(sd_, []).append(dict(triangle=int(i_), region=gid_names[int(groups["gid"][i_])], vertices=[int(v_) for v_ in T_body[i_]], min_normal_dot=float(nd_min[i_]),
                                                 min_area_ratio=float(ar_min[i_]), neutral_area_mm2=float(a0[i_] * 1e6),
                                                 eye_frame_mm=[float(x_) for x_ in ((cen_t[i_] - recs[sd_]["o"]) @ recs[sd_]["E"].T) * 1000.0]))
    # ---- eyeball inventory
    inside_counts = {}
    for side in run_sides:
        r = recs[side]
        cen = P0[T_body].mean(1)
        inside_counts[side] = int((np.linalg.norm(cen - r["centre"], axis=1) < r["radius"]).sum())
    eye_nodes = [("Relay_%sEye" % ("Left" if s == "left" else "Right"), s) for s in run_sides]
    glob_problems += Q.check_eyeball_inventory(eye_nodes, inside_counts, sides=run_sides)
    # ---- void rays: front camera fan through the opening, all Blink frames and eye-look limits
    limits = rules["look_limits_deg"]
    look_names = ["none", "up", "down", "in", "out"]
    views_deg = [(0, 0), (25, 0), (-25, 0), (0, 25), (0, -25)]
    void_report = {s: {} for s in SIDES}
    pose_list = [(0.0, "none"), (0.25, "none"), (0.5, "none"), (0.75, "none"), (1.0, "none")] + [(t, nm) for nm in look_names[1:] for t in (0.0, 0.5, 1.0)]
    for side in run_sides:
        r = recs[side]
        c, R, o = r["centre"], r["radius"], r["o"]
        loop_pts = P0[r["loop"]]
        for t, nm in pose_list:
            Pt = poses[round(t, 6)]
            Rm = look_rotation(r, nm, limits)
            eye_world = c + (R * r["eye_dirs"]) @ Rm.T
            # both eyes present: the other eyeball stays neutral (not within this window anyway)
            counts = dict(total=0, background=0, back_face=0, lid=0, eyeball=0, socket=0)
            for yaw, pitch in views_deg:
                d = r["E"][2] * np.cos(np.radians(yaw)) * np.cos(np.radians(pitch)) + r["E"][0] * np.sin(np.radians(yaw)) * np.cos(np.radians(pitch)) + r["E"][1] * np.sin(np.radians(pitch))
                fid, z, bary, G, T_all, Lw, VF = front_view(r, Pt, S, eye_world, r["eye_faces"], groups, 0.03, 0.0004, direction=d)
                region = project_polygon(loop_pts, o, VF, 0.03, 0.0004)
                from scipy import ndimage as ndi
                region = ndi.binary_erosion(region, iterations=1) | False
                ok = region
                hit = fid[ok]
                counts["total"] += int(ok.sum())
                counts["background"] += int((hit < 0).sum())
                h = hit[hit >= 0]
                if len(h):
                    q = Lw[T_all[h]]
                    nz = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])[:, 2]
                    counts["back_face"] += int((nz <= 0).sum())
                    g = G[h]
                    counts["lid"] += int(np.isin(g, (0, 1)).sum())
                    counts["socket"] += int(np.isin(g, (2, 3)).sum())
                    counts["eyeball"] += int((g == 4).sum())
            void_report[side]["%.2f/%s" % (t, nm)] = counts
            problems[side] += Q.check_void(counts, "%s blink %.2f look %s" % (side, t, nm))
    # ---- closed eye: no eyeball / socket / painted eyeball colour visible at Blink 100
    closed_report = {}
    for side in run_sides:
        closed_report[side] = closed_eye_counts(S, recs, recs[side], poses[1.0], patch_atlas)
        problems[side] += Q.check_closed_eye(closed_report[side], side)
    # ---- neutral appearance fidelity through the opening
    fidelity = {s: dict(pixels=0, median=None, p99=None, max=None, pixels_hit_lid_or_skin=0, region_pixels=0, status=("NOT_APPLICABLE (procedural eye: no painted-eye transfer)" if procedural else "NOT_EVALUATED (fast loop, side not selected)")) for s in SIDES}
    for side in (run_sides if not procedural else ()):
        r = recs[side]
        res_f = 0.0001
        half_f = 0.026
        fid, z, bary, G, T_all, Lw, VF = front_view(r, P0, S, r["eye_world"], r["eye_faces"], groups, half_f, res_f)
        region = project_polygon(P0[r["loop"]], r["o"], VF, half_f, res_f)
        from scipy import ndimage as ndi
        if rules["fidelity_erosion_px"]:
            region = ndi.binary_erosion(region, iterations=int(rules["fidelity_erosion_px"]))
        jj, ii = np.nonzero(region & (fid >= 0))
        h = fid[jj, ii]
        g = G[h]
        # eye UV of the hit
        uv_face = S.UV
        uv_eye = np.vstack([np.zeros((len(P0), 2)), r["eye_uv"]])
        tris_idx = T_all[h]
        uvs = np.zeros((len(h), 2))
        for gi in (2, 4):
            m = g == gi
            if not m.any():
                continue
            if gi == 2:
                uvv = uv_face[tris_idx[m]]
            else:
                uvv = r["eye_uv"][tris_idx[m] - len(P0)]
            uvs[m] = np.einsum("mk,mkj->mj", bary[jj[m], ii[m]], uvv)
        eyehit = np.isin(g, (2, 4))
        col_dest = E._bilinear(atlas, uvs[eyehit])
        xs_ = (-half_f + (ii[eyehit] + 0.5) * res_f)
        ys_ = (half_f - (jj[eyehit] + 0.5) * res_f)
        ch = charts[r["side_index"]]
        px = (xs_ * sc + half_s) / 1.0e-4 - 0.5
        py = (ys_ * sc + half_s) / 1.0e-4 - 0.5
        n_ch = ch["n"]
        ii_c = np.clip(np.round(px).astype(int), 0, n_ch - 1)
        jj_c = np.clip(np.round(py).astype(int), 0, n_ch - 1)
        col_orig = ch["rgb"][jj_c, ii_c]
        de = np.linalg.norm(lab(col_dest) - lab(col_orig), axis=1)
        fidelity[side] = dict(pixels=int(len(de)), median=float(np.median(de)), p99=float(np.percentile(de, 99)), max=float(de.max()),
                              pixels_hit_lid_or_skin=int((~eyehit).sum()), region_pixels=int(region.sum()))
        problems[side] += Q.check_fidelity(de)
        if (~eyehit).sum() > 0.002 * region.sum():
            problems[side].append("fidelity: %d opening pixels are covered by lid / skin at neutral" % int((~eyehit).sum()))
        de_img = np.zeros(fid.shape + (3,), np.uint8)
        de_map = np.zeros(fid.shape)
        de_map[jj[eyehit], ii[eyehit]] = de
        de_img[..., 0] = np.clip(de_map / 25.0 * 255, 0, 255).astype(np.uint8)
        de_img[..., 1] = np.where(region, 40, 0)
        from PIL import Image
        if full or mode.captures:
            Image.fromarray(de_img).save(out / ("eye-%s-neutral-vs-original-deltaE.png" % side))
        # destination and original front views side by side
        dest_img = np.zeros(fid.shape + (3,), np.uint8)
        dest_img[jj[eyehit], ii[eyehit]] = np.clip(col_dest, 0, 255).astype(np.uint8)
        orig_img = np.zeros(fid.shape + (3,), np.uint8)
        orig_img[jj[eyehit], ii[eyehit]] = np.clip(col_orig, 0, 255).astype(np.uint8)
        if full or mode.captures:
            Image.fromarray(np.concatenate([orig_img, dest_img], axis=1)).save(out / ("eye-%s-neutral-original-left-authored-right.png" % side))
    # ---- shape keys (absolute poses relative to Basis) and compaction
    # the exported triangle set: the whole authored face for a full run; for a partial run ONLY a bounded local window around the authored eye(s), with the neighbourhood of
    # every skipped side excluded (the skipped side was never cut, weighted, collared or shelled, and none of it may travel in the packet)
    partial = set(run_sides) != set(SIDES)
    export_tris = dict(budget=S.budget_tris, patch=S.patch_tris, collar=S.collar_tris, shell=S.shell_tris)
    if partial:
        export_tris = X.region_window(P0, export_tris, [recs[s_]["o"] for s_ in run_sides], [recs[s_]["o"] for s_ in SIDES if s_ not in run_sides],
                                      REGION_WINDOW_RADIUS_M, REGION_WINDOW_EXCLUDE_M)
    used = np.unique(np.vstack([t_ for t_ in export_tris.values() if len(t_)]))
    # EXPLICIT window declaration (docs/afgen/relay-baseline/PACKET-FORMAT.md): the centroid-radius rule above CHOOSES the window; what is recorded is explicit lists of the
    # interface vertices/faces the packet replaces (+ the interface faces the authoring removed inside the window) and their directed boundary.  The producer never re-derives it.
    decl = reg = None
    if partial and (full or mode.export):
        iface_glb = interface / "repaired-working-mesh.glb"
        final_all = np.vstack([t_ for t_ in (S.budget_tris, S.patch_tris, S.collar_tris, S.shell_tris) if len(t_)])
        gone = X.interface_faces_missing_from(iface_glb, final_all)
        try:
            gone_win = X.region_window(P0, dict(removed=gone), [recs[s_]["o"] for s_ in run_sides], [recs[s_]["o"] for s_ in SIDES if s_ not in run_sides],
                                       REGION_WINDOW_RADIUS_M, REGION_WINDOW_EXCLUDE_M)["removed"] if len(gone) else gone
        except X.ExportRefused:                                     # no removed face lies in the window: nothing to add
            gone_win = gone[:0]
        decl = X.window_declaration(used, iface_glb, X.interface_face_ids(iface_glb, gone_win))
        reg = X.registration_from_evidence(T.REGISTRATION, source_sha256=T.SOURCE_SHA, target_sha256=T.TARGET_SHA, scale=sc)
    remap = -np.ones(len(P0), np.int64)
    remap[used] = np.arange(len(used))
    face_pos = P0[used].astype(np.float32)
    deltas = []
    for f in fractions:
        deltas.append((poses[round(f, 6)][used] - P0[used]).astype(np.float32))
    names = list(BF.NAMES)
    for side in SIDES:
        problems[side] += Q.check_blink_names(names)
    # exterior bit-identical: rest positions of every reviewed vertex vs the reviewed mesh; ring = vertices that can move
    moved_any = np.zeros(len(P0), bool)
    for side in run_sides:
        wu, wl = side_masks(S, recs[side]["side_index"])
        moved_any |= (wu > 0) | (wl > 0)
        moved_any |= ((S.owner == 2) | (S.owner == 3)) & (S.side == recs[side]["side_index"])
        if len(recs[side].get("aperture_moved", [])):
            moved_any[recs[side]["aperture_moved"]] = True              # the authored aperture moved these vertices at rest (declared region)
    ref = iface["P"]
    nref = len(ref)
    glob_problems += QT.check_exterior_identical(S.P[:nref], ref, moved_any[:nref]) if False else []
    from factory.qa import eye_author as QA2
    glob_problems += QA2.check_exterior_identical(S.P[:nref], ref, moved_any[:nref])
    still = ~moved_any
    zero_disp = np.stack([np.linalg.norm(poses[round(f, 6)][still] - S.P[still], axis=1) for f in fractions])
    glob_problems += Q.check_static_exact(zero_disp, "vertices outside the transition ring / socket")
    # ---- write the glb (face body + eyeballs)
    face_groups = []
    flat_mats = {}
    textured_mats = {}
    face_nrm = S.N[used].astype(np.float32)
    face_uv = S.UV[used].astype(np.float32)
    if procedural:
        c_ = np.array(rules["socket_interior_srgb"], float) / 255.0
        flat_mats["socket_interior"] = tuple(float(x) for x in np.where(c_ <= 0.04045, c_ / 12.92, ((c_ + 0.055) / 1.055) ** 2.4)) + (1.0,)
        for name, mat in (("budget", "budget"), ("patch", "patch"), ("collar", "socket_interior"), ("shell", "socket")):
            face_groups.append((name, remap[export_tris[name]], mat))
    else:
        for name, mat in (("budget", "budget"), ("patch", "patch"), ("collar", "eye"), ("shell", "socket")):
            face_groups.append((name, remap[export_tris[name]], mat))
    eye_objs = []
    views = dict(schema="af-relay-eye-author-views/1", frame="glTF Y-up, metres, the face body's own frame (Relay_Body node at the origin)", eyes={})
    for side in SIDES:
        r = recs[side]
        name = "Relay_%sEye" % ("Left" if side == "left" else "Right")
        if side not in run_sides:
            views["eyes"][side] = dict(node=name, authored=False, skipped=True, note="side not selected: nothing was authored, exported or evaluated for it")
            continue
        a, u, n = r["E"]
        if side in run_sides:
          eye_objs.append(dict(png=(PR.png_bytes(r["eye_texture"]) if procedural else None), name=name, centre=r["centre"], vertices=(r["radius"] * r["eye_dirs"]).astype(np.float32), normals=r["eye_dirs"].astype(np.float32),
                               uv=r["eye_uv"].astype(np.float32), tris=r["eye_faces"],
                               extras=dict(pivot=[float(x) for x in r["centre"]], radius=float(r["radius"]), forward=[float(x) for x in n], up=[float(x) for x in u], axis=[float(x) for x in a],
                                           look_limits_deg=limits)))
        views["eyes"][side] = dict(node=name, pivot=[float(x) for x in r["centre"]], radius_m=float(r["radius"]), forward=[float(x) for x in n], up=[float(x) for x in u],
                                   axis=[float(x) for x in a], opening_centre=[float(x) for x in r["o"]],
                                   look_limits_deg=dict(up=limits["up"], down=limits["down"], inward=limits["inward"], outward=limits["outward"]),
                                   look_limits_basis=("Unity humanoid default eye muscle limits: Eye Down-Up about -10 / +15 degrees, Eye In-Out about -20 / +20 degrees; applied about the "
                                                      "sphere centre with the eye frame (axis, up, forward); positive 'up' tilts the forward axis towards +up, 'in' towards the midline"),
                                   authored=bool(side in run_sides),
                                   pivot_basis="centre of the authored sphere (depth from the opening plane and radius from the aperture width, see eye-author.json); NOT inferred from the iris / pupil arcs")
    glb = out / "relay-eye-author.glb"
    atlas_png = png_bytes(atlas)
    export = full or mode.export
    packet = None
    if partial:
        packet = dict(packet_kind=X.PACKET_KIND, authored_sides=list(run_sides), result_kind="FOCUSED_DIAGNOSTIC_PENDING", certifiable=False, source_sha256=T.SOURCE_SHA,
                      window=dict(node=X.REGION_WINDOW_NODE, include_radius_m=REGION_WINDOW_RADIUS_M, exclude_radius_m=REGION_WINDOW_EXCLUDE_M),
                      editable_regions=[("%s_%s" % (s_, k_)) for s_ in run_sides for k_ in ("eyeball", "socket", "lids")],
                      protected_regions=[("%s_%s" % (s_, k_)) for s_ in SIDES if s_ not in run_sides for k_ in ("eyeball", "socket", "lids", "surrounding_face")] + ["face_outside_window"],
                      note="the GLB marker is sealed before the gates finish, so its result_kind is PENDING; the final typed result is in region-packet.json and eye-author.json")
        if decl is not None:
            uvset = X.vertex_uv_set_for(used, S.owner, decl["n_interface"])
            packet.update(X.producer_packet_fields(used, decl, product=PRODUCT, lineage=LINEAGE, control_set_hash=frozen_sha, interface_sha256=INTERFACE_GLB_SHA, registration=reg, vertex_uv_set=uvset))
    glb_sha = None if not export else X.write_author_glb(glb, dict(name=(X.REGION_WINDOW_NODE if partial else X.WHOLE_FACE_NODE), positions=face_pos, normals=face_nrm, uv=face_uv, groups=face_groups, deltas=deltas),
                                 eye_objs, interface / "repaired-working-mesh.glb", None if procedural else atlas_png, names, "relay_eye_author (DERIVED WORKING MESH, not a production candidate)",
                                 flat_materials=flat_mats, textured_materials=textured_mats, patch_atlas_png=(png_bytes(patch_atlas) if procedural else None), packet=packet,
                                 require_producer_fields=packet is not None)
    # ---- source-matched measurements (REPORT-ONLY: they support visual review and never approve): the original Meshy eye and the candidate, same camera, origin and pixel size
    source_matched = {}
    local_checks = {}
    if procedural and not export:
        for side in run_sides:
            problems[side].append("local visual checks were not evaluated (no glb export): a procedural eye cannot PASS without them")
    if export and procedural:
        gl = GLB.load(glb)
        names_g = [g_["name"] for g_ in gl["face"]["groups"]]
        sock = [names_g.index(n_) for n_ in ("collar", "shell") if n_ in names_g]
        px_mm_b = 1.0e-4 / sc * 1e3
        for side in run_sides:
            vv = views["eyes"][side]
            fw_, up_, o_ = np.array(vv["forward"]), np.array(vv["up"]), np.array(vv["opening_centre"])
            ir = iris_ref[side]
            Rn = GLB.render(gl, [0, 0, 0, 0], fw_, up_, o_, 0.04 / sc, 1.0e-4 / sc)
            vis_n = MEAS.largest_component(np.isin(Rn["label"], sock) | (Rn["label"] >= 100))
            Rc = GLB.render(gl, [0, 0, 0, 1], fw_, up_, o_, 0.04 / sc, 1.0e-4 / sc)
            thr_ = Q.THRESHOLDS
            if target is not None:
                lc_vals = LC.measure_retained(Rn["rgb"], vis_n, ir["iris_circle_px"], ir["pupil_ratio"], px_mm_b, thr_, target["metrics"]["iris"]["visible_width_mm"])
                lc_probs, lc_rows = LC.judge_retained(lc_vals, thr_)
                tmeas = LC.target_measure(Rn["rgb"], vis_n, Rc["rgb"], ir["iris_circle_px"], ir["pupil_ratio"], px_mm_b, target["method"])
                t_probs, t_rows = LC.judge_target(tmeas, target)
                lc_probs, lc_rows, lc_vals = lc_probs + t_probs, lc_rows + t_rows, dict(retained=lc_vals, target_measure=tmeas)
            else:
                lc_vals = LC.measure_all(Rn["rgb"], vis_n, Rc["rgb"], ir["iris_circle_px"], ir["pupil_ratio"], px_mm_b, thr_, ir["source_measure"]["iris_pupil"]["iris_width_mm"])
                lc_probs, lc_rows = LC.judge(lc_vals, thr_)
            loop0_ = np.array(iface["openings"][side]["mesh_vertex_indices"], np.int64)
            orig_xy_ = ((iface["P"][loop0_] - recs[side]["o"]) @ recs[side]["E"].T)[:, :2]
            mask_orig = A.eye_texture_panel(world, recs[side]["o"], recs[side]["E"], orig_xy_)[1]          # the ORIGINAL painted opening (with its horn), for the report-only source columns
            lc_src = (target["metrics"] if target is not None else LC.measure_all(np.asarray(ir["source_image"], float), mask_orig, None, ir["iris_circle_px"], ir["pupil_ratio"], px_mm_b, thr_))
            problems[side] += lc_probs
            local_checks[side] = dict(report_only_values=True, gate="a failing row is a problem of the eye", candidate=lc_vals, source=lc_src, rows=lc_rows, failed=len(lc_probs))
            cand = MEAS.measure_all(Rn["rgb"], vis_n, ir["iris_circle_px"], px_mm_b)
            cand["aperture"]["iou_with_source_aperture"] = MEAS.iou(vis_n, mask_orig)
            cand["aperture"]["iou_with_authored_hole"] = MEAS.iou(vis_n, masks[recs[side]["side_index"]])
            src = MEAS.measure_all(np.asarray(ir["source_image"], float), mask_orig, ir["iris_circle_px"], px_mm_b)
            src["aperture"] = dict(src["aperture"], iou_with_source_aperture=1.0, iou_with_authored_hole=MEAS.iou(mask_orig, masks[recs[side]["side_index"]]))
            rough = {}
            rough_src = MEAS.boundary_roughness(mask_orig, px_mm_b)
            for nm_, wgt_ in (("neutral", [0, 0, 0, 0]), ("blink25", [1, 0, 0, 0]), ("blink50", [0, 1, 0, 0]), ("blink75", [0, 0, 1, 0])):
                Rf = Rn if nm_ == "neutral" else GLB.render(gl, wgt_, fw_, up_, o_, 0.04 / sc, 1.0e-4 / sc)
                vis_f = MEAS.largest_component(np.isin(Rf["label"], sock) | (Rf["label"] >= 100))
                rough[nm_] = MEAS.boundary_roughness(vis_f, px_mm_b)
            cand["silhouette_roughness_neutral"] = rough["neutral"]
            src["silhouette_roughness_neutral"] = rough_src
            source_matched[side] = dict(report_only=True, note="support visual review; never an approval", camera="eye forward axis, origin = opening centroid, half 40 mm (source) / pixel 0.1 mm (source), same for both",
                                        rows=MEAS.comparison_table(src, cand), blink_silhouette_roughness=rough, design_circle=dict(centre_xy_mm=ir["centre_xy_mm"], radius_mm=ir["radius_mm"], pupil_ratio=ir["pupil_ratio"]),
                                        lid_paint=lid_paint.get(side))
    npz = out / "relay-eye-author.npz"
    if export:
      np.savez_compressed(npz, rest_positions=face_pos, **{("frame_%s" % n_): d_ for n_, d_ in zip(names, deltas)}, **(X.declaration_arrays(used, decl, vertex_uv_set=X.vertex_uv_set_for(used, S.owner, decl["n_interface"])) if decl is not None else dict(vertex_index_map=used)), budget_tris=remap[export_tris["budget"]],
                          patch_tris=remap[export_tris["patch"]], collar_tris=remap[export_tris["collar"]], shell_tris=remap[export_tris["shell"]], w_upper=S.w_u[used], w_lower=S.w_l[used],
                          margin_upper=S.m_u[used], margin_lower=S.m_l[used], vertex_owner=S.owner[used], vertex_side=S.side[used])
    if export and decl is not None:
        glob_problems += X.index_map_binding_problems(glb)           # the sidecar's index_map_sha256 must be the npz content hash just written
    (out / "eye-author-views.json").write_text(json.dumps(views, indent=1, default=_jd), "utf-8")
    # ---- evidence tables
    (out / "clearance-table.json").write_text(json.dumps(dict(unit="mm", bound=cl_bound, per_side={s: dict(lid_vs_eyeball=clear[s]["lid"], socket_vs_eyeball=clear[s]["socket"], lid_lid_slack=slack[s]) for s in SIDES}), indent=1), "utf-8")
    (out / "void-ray-map.json").write_text(json.dumps(void_report, indent=1), "utf-8")
    # seam plot
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (1400, 640), (24, 24, 24))
    dr = ImageDraw.Draw(im)
    for k, side in enumerate(run_sides):
        r = recs[side]
        u33, l33 = r["seam"]["upper33"], r["seam"]["lower33"]
        loc_u, loc_l = (u33 - r["centre"]) @ r["E"].T, (l33 - r["centre"]) @ r["E"].T
        ox = 40 + k * 690
        for tag, loc, col in (("upper", loc_u, (255, 120, 80)), ("lower", loc_l, (80, 200, 255))):
            pts = [(ox + 340 + p[0] * 14000, 160 - (p[1]) * 14000) for p in loc]
            dr.line(pts, fill=col, width=2)
            pts2 = [(ox + 340 + p[0] * 14000, 480 - (p[2] - loc[:, 2].mean()) * 14000 * 4) for p in loc]
            dr.line(pts2, fill=col, width=2)
        dr.text((ox, 6), "%s: closed seam, upper (orange) vs lower (blue) rims; top = front (u vs a), bottom = depth x4; max gap %.3f mm" % (side, r["seam"]["gap_max_mm"]), fill=(255, 255, 255))
    im.save(out / "closed-seam-plot.png")
    # ---- report
    coverage_final = PRM.coverage_problems(frozen, A.RULES, Q.THRESHOLDS)
    for side in SIDES:
        r = recs[side]
        if side not in run_sides:
            report["eyes"][side] = dict(status="NOT_EVALUATED", problems=[], skipped=True, note="side not selected: skipped entirely in the build (no cut, weights, collar, shell, eyeball), not exported, not gated")
            continue
        report["eyes"][side] = dict(
            status=Q.derive_eye_status(side, run_sides, problems[side], glob_problems, tri_problems_by_side, coverage_final), problems=problems[side],
            triangle_problems=tri_attr.get(side, []),
            eyeball=dict(object="Relay_%sEye" % ("Left" if side == "left" else "Right"), centre_pivot=r["centre"], radius_m=r["radius"], shell_radius_m=r["shell_radius"],
                         forward=r["E"][2], up=r["E"][1], axis=r["E"][0], sphere_rule=("R = %.2f x half aperture width; centre on the opening axis, at the smallest depth (>= %.1f mm behind the opening plane) "
                                                                                           "that keeps every exterior lid vertex >= %.1f mm outside the sphere"
                                                                                           % (rules["eyeball_to_aperture_width"], rules["apex_depth_min_mm"], rules["lid_clearance_target_mm"])),
                         apex_depth_behind_opening_plane_mm=r["sphere"]["apex_depth_behind_opening_plane"] * 1000, half_aperture_width_mm=r["sphere"]["half_aperture_width"] * 1000,
                         rim_distance_to_sphere_mm={k: v * 1000 for k, v in r["sphere"]["rim_distance_to_sphere"].items()}, min_lid_clearance_at_rest_mm=r["sphere"]["min_lid_clearance"] * 1000,
                         triangles=int(len(r["eye_faces"])), vertices=int(len(r["eye_dirs"]))),
            socket=dict(collar_rings=r["collar_shape"][0], collar_vertices_per_ring=r["collar_shape"][1], collar_triangles=int(2 * (r["collar_shape"][0] - 1) * r["collar_shape"][1]),
                        back_shell_vertices=int(r["shell_n"]), old_eye_shell_triangles_removed=removed_old[side], interior_material="dark skin tone (collar carries the sampled painted eye)"),
            lids=dict(lower_lid_fraction=rules["lower_lid_fraction"], upper_angle_deg_max=float(np.degrees(np.abs(cols[side]["theta_u"])).max()), lower_angle_deg_max=float(np.degrees(np.abs(cols[side]["theta_l"])).max()),
                      seam_smoothing_mm=rules["seam_smoothing_mm"], transition_ring_mm=rules["transition_ring_mm"], eyebrow_clear_mm=rules["eyebrow_clear_mm"], margin_conform_mm=rules["margin_conform_mm"],
                      moving_upper_vertices=r["weights"]["moving_upper"], moving_lower_vertices=r["weights"]["moving_lower"], band_vertices=r["weights"]["band_vertices"],
                      band_membership=r["band_membership"], eyebrow_vertices_checked=r["eyebrow_vertices"], cut=r["cut"]),
            seam_at_100_percent=dict(gap_max_mm=r["seam"]["gap_max_mm"]),
            clearance_min_mm=dict(lid=min(clear[side]["lid"].values()), socket=min(clear[side]["socket"].values()), lid_lid_slack=min(slack[side].values())),
            void_rays=dict(poses=len(void_report[side]), total_rays=sum(v["total"] for v in void_report[side].values()), void=sum(v["background"] + v["back_face"] for v in void_report[side].values())),
            neutral_fidelity=fidelity[side], closed_eye=closed_report.get(side), rim_uv_resampled=rim_changed.get(side), band_edge_uv_resampled=band_edge_changed.get(side),
            aperture_rounding=r.get("aperture_rounding"), source_matched_measurements=source_matched.get(side), local_checks=local_checks.get(side))
    report["triangles"] = dict(face_body_vertices=int(len(used)), face_body_triangles=int(len(T_body)), by_group=dict(budget=int(len(S.budget_tris)), patch=int(len(S.patch_tris)),
                                                                                                              collar=int(len(S.collar_tris)), shell=int(len(S.shell_tris))),
                               area_ratio_min=float(ar_min[a0 * 1e6 >= Q.THRESHOLDS["min_neutral_area_mm2"]].min()), area_ratio_max=float(ar_max[a0 * 1e6 >= Q.THRESHOLDS["min_neutral_area_mm2"]].max()),
                               normal_dot_min=float(nd_min[a0 * 1e6 >= Q.THRESHOLDS["min_neutral_area_mm2"]].min()), interface_vertices=int(nref), interface_triangles_in_glb=int(len(T_body)))
    report["blink_frames"] = dict(names=names, fractions=fractions, encoding="absolute pose relative to Basis (glTF morph target delta; weight 1.0 = that frame)")
    report["glb"] = dict(path=str(glb) if export else None, sha256=glb_sha, npz=str(npz) if export else None, npz_sha256=sha_file(npz) if export else None, vertices=int(len(used)))
    if export and decl is not None:
        report["glb"].update(packet_format=X.PACKET_FORMAT, index_map_sha256=packet["index_map_sha256"], registration_id=reg["registration_id"], interface_sha256=INTERFACE_GLB_SHA,
                             replaced_interface_faces=int(len(decl["replaced_interface_faces"])), window_vertices=int(len(decl["window_vertex_ids"])),
                             boundary_edges=int(len(decl["boundary_directed_edges"])))
    report["global_problems"] = glob_problems
    verify_unchanged(frozen_path, frozen_sha, applied)
    report["frozen_parameters"]["verified_unchanged_at_end"] = True
    report["inversion_repair"] = repair_report
    report["source_target"] = (dict(path="contracts/eye/relay-eye-source-target-v1.json", sha256=rules["source_target_sha256"], source_sha256=target["provenance"]["source"]["sha256"]) if target is not None else None)
    report["frozen_coverage"] = dict(problems=coverage_final, complete=not coverage_final,
                                     note="every output-affecting parameter must come from the frozen contract; a code default or an uncovered live value makes every evaluated eye FAIL")
    report["consumed_parameters"] = PRM.consumed_table(frozen, A.RULES, Q.THRESHOLDS)
    sts = {s: report["eyes"][s]["status"] for s in SIDES}
    run_status = Q.derive_run_status(sts, run_sides, glob_problems, coverage_final)
    result_kind = Q.derive_result_kind(run_status, run_sides, SIDES)
    report["run_status"] = run_status
    report["result_kind"] = result_kind
    report["status"] = result_kind              # never the bare string PASS for a focused run
    report["avatar_readiness"] = Q.is_avatar_readiness(result_kind)
    if partial and export:
        report["region_packet"] = dict(packet_kind=X.PACKET_KIND, authored_sides=list(run_sides), certifiable=False, glb_node=X.REGION_WINDOW_NODE, sidecar=X.SIDECAR_NAME)
        X.update_sidecar(glb, result_kind=result_kind, run_status=run_status)
    if not full:
        IT.update_fast_marker(out, result_kind=result_kind)
        report["fast_loop"] = dict(certifiable=False, status=IT.FAST_STATUS, evaluated_sides=list(run_sides), note="gates of the sides not listed were not evaluated; this is a diagnostic checkpoint, never a certification")
    (out / "eye-author.json").write_text(json.dumps(report, default=_jd, indent=1), "utf-8")
    return out, report, dict(recs=recs, S=S, cols=cols, poses=poses)


def _authorize(args, mode):
    """Build the REQUESTED invocation from the parsed arguments and the bytes on disk (reads only) and
    refuse unless the open plan structurally authorised exactly it. Called before run() creates anything."""
    from factory.chronicle import iteration as _IT
    from factory.iterate import invocation as _INV
    frozen = Path(args.frozen) if args.frozen else FROZEN
    interface = Path(args.interface) if args.interface else INTERFACE
    out_dir = Path(args.out_root) if mode.full_certification else ROOT / "builds" / "_dev" / "relay" / "eye-author"
    requested = _INV.request(tool="relay_eye_author", root=ROOT, interface_glb=interface / "repaired-working-mesh.glb",
                             frozen=frozen, sides=mode.sides, full_certification=mode.full_certification, output_dir=out_dir)
    _IT.cli_gate(ROOT, "relay", "relay_eye_author", invocation=requested)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-root", default=str(ROOT / "builds/_work/relay-v1"))
    ap.add_argument("--interface", default=None)
    ap.add_argument("--frozen", default=None)
    IT.add_iteration_args(ap)
    args = ap.parse_args(argv)
    try:
        mode = IT.resolve_mode(args)
    except IT.ModeError as exc:
        print("REFUSED:", exc, file=sys.stderr)
        return 2
    _authorize(args, mode)          # structured invocation vs the plan, BEFORE any directory/file/Blender/candidate write
    try:
        out, report, _ = run(args.out_root, args.frozen, args.interface, mode)
    except (A.AuthorRefused, FrozenChanged, FileNotFoundError) as exc:
        print("REFUSED:", exc, file=sys.stderr)
        return 2
    print(out)
    for side, e in report["eyes"].items():
        if e["status"] == "NOT_EVALUATED":
            print(side, "NOT_EVALUATED (fast loop)")
            continue
        print(side, e["status"], "R %.2f mm" % (e["eyeball"]["radius_m"] * 1000), "seam gap %.3f mm" % e["seam_at_100_percent"]["gap_max_mm"],
              "min clearance lid %.2f socket %.2f" % (e["clearance_min_mm"]["lid"], e["clearance_min_mm"]["socket"]), "void", e["void_rays"]["void"], "fidelity p99 dE %s" % ("n/a" if e["neutral_fidelity"]["p99"] is None else "%.1f" % e["neutral_fidelity"]["p99"]))
        for p in e["problems"]:
            print("   ", p)
    for p in report["global_problems"]:
        print("   ", p)
    print(Q.overall_line(report["result_kind"]), "(FAST LOOP - not certifiable)" if not mode.full_certification else "")
    # exit 0 = the diagnostic operation completed with a passing verdict of its KIND; only result_kind PASS (a full run) is avatar readiness
    return 0 if report["result_kind"] in ("PASS", "FOCUSED_DIAGNOSTIC_PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
