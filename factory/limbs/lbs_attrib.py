"""HOST-SIDE LINEAR BLEND SKINNING for deformation ATTRIBUTION (B10 step 2).

WHAT IT IS FOR. Gary (2026-09-29, via the Codex B9 review): locate the
forearm collapse and attribute it BEFORE any correction. B9 reached full
forearm twist for the first time and the wrist girth fell to ~0.71 at
pronate_90 / supinate_90 / elbow_90+supinate_90. This module re-skins the
EXACT candidate's rest vertices and normalised weights (the read-only export
`blender_scripts/qa/skin_export.py`) under the bone transforms Unity actually
produced (the Play-Mode pose dump), with the mesh and weights HELD FIXED, and
then changes ONE input at a time:

  * ``driver``   -- the LowerArm (and Hand) replaced by an ideal chain: the
    upper arm's transport, a pure hinge flexion of the achieved angle about
    the bind hinge, and a pure twist of the achieved angle about the bind
    forearm axis (no swing leakage);
  * ``helper``   -- the actual forearm helper replaced by the INDEPENDENTLY
    expected one (factory/limbs/mechruntime.py: the helper's twist relative
    to its parent LowerArm is ``signed_gain`` x the LowerArm's twist relative
    to the UpperArm carrier, gain -1 at constraint weight 1);
  * ``chain k``  -- the forearm's helper+LowerArm weight mass re-blended over
    an ideal k-segment twist chain (nodes at station j/k carrying j/k of the
    LowerArm's twist on the expected helper's untwisted frame), the vertex's
    station fraction being the blend;
  * ``bound``    -- the analytic LBS law: a vertex whose weights sum rotations
    theta_b about one axis keeps |sum_b w_b e^{i theta_b}| of its radius
    (factory.limbs.mechoracle.lbs_ring_analytic for two bones; cos(t/2) at
    w = 0.5 is the candy-wrapper floor).

DEFINITIONS ARE REUSED, never re-invented: the Unity->Blender mapping is the
replay's measured one (`blender_scripts/qa/unity_pose_replay.fit_mapping`,
re-fitted here and compared with the replay's own), each bone's posed world
rotation is ``P (q_now q_ref^T) P^T R_rest`` with its head at ``s P p + t``
exactly as the replay poses Blender, and the wrist girth is the replay's
``slice_girths`` (a slice's vertices' mean distance to their own centroid,
membership fixed at rest) on the replay's stations (4 mm slices, -90..+30 mm
from the Hand head along LowerArm->Hand, radius < 70 mm, dominant group in
the side's hand chain or LowerArm). Twist decomposition is
``factory.limbs.mechoracle.decompose``.

WHAT THE EXPORT DOES NOT CARRY, and how that is handled (reported, never
hidden): the export holds the arm groups only (UpperArm, LowerArm, Hand and
the forearm helper per side); the rest of a vertex's normalised weight (the
``remainder``: digits, shoulder, chest) is skinned rigidly to the nearest
non-exported deforming bone head. There are no faces, so face-pair crossings
(the replay's garment census) cannot be reproduced; the cuff is judged by a
labelled vertex PROXY (radial clearance to the body, per station and angle).

Numpy only; Blender-free and Unity-free.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from blender_scripts.qa import unity_pose_replay as _replay
from blender_scripts.qa.unity_pose_replay import fit_mapping, slice_girths
from factory.limbs.mechoracle import decompose, lbs_ring_analytic

SCHEMA = "af-lbs-attribution/1"
SIDES = ("Left", "Right")
# the replay's wrist-slice definition, in millimetres (unity_pose_replay.main):
# slice width, station window from the Hand head, radius cut
REPLAY_SLICE = float(_replay.SLICE_MM)
REPLAY_WRIST_STATIONS = np.arange(-90.0, 30.0, REPLAY_SLICE)
REPLAY_WRIST_RADIUS = 70.0
HAND_WORDS = ("Hand", "Thumb", "Index", "Middle", "Ring", "Little")
MAX_VALID_SWING_DEG = 170.0
HELPER_SIGNED_GAIN = -1.0            # mechruntime: signed_gain = -constraint_strength (weight 1.0)


# --------------------------------------------------------------------------
# rotations (3x3) and quaternions (w, x, y, z)
# --------------------------------------------------------------------------

def quat_xyzw_to_mat(q):
    """unity_pose_replay.quat_to_mat, vectorised-safe copy of the SAME formula."""
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    """(w, x, y, z) of a proper rotation matrix (Shepperd)."""
    R = np.asarray(R, float)
    tr = float(np.trace(R))
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        q = [0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / S, 0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S]
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / S, (R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S]
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / S, (R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S]
    q = np.array(q)
    return q / np.linalg.norm(q)


def axis_angle(axis, deg):
    """Rotation matrix about a unit axis by deg (right-hand rule)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def relative_rot(Pb, Cb, Pn, Cn):
    """mechoracle.relative in matrix form: C's motion against P, bind
    removed, in C's bind frame: (Pb^T Cb)^T (Pn^T Cn)."""
    return (Pb.T @ Cb).T @ (Pn.T @ Cn)


def twist_about(D, axis_local):
    """mechoracle.decompose on a rotation matrix; returns the dict."""
    return decompose(mat_to_quat(D), axis_local, MAX_VALID_SWING_DEG)


def rigid(R, head):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = head
    return M


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------

def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_skin(npz_path, json_path) -> dict:
    meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
    z = np.load(npz_path)
    meshes = {}
    for name, m in meta["meshes"].items():
        if not isinstance(m, dict):
            continue
        meshes[name] = {"co": np.asarray(z[name + "__co"], float), "w": np.asarray(z[name + "__w"], float),
                        "groups": list(m["groups"])}
    rest = {n: np.asarray(M, float) for n, M in zip(meta["bones"], z["bone_rest_world"])}
    return {"meta": meta, "meshes": meshes, "rest": rest,
            "provenance": {"npz": Path(npz_path).as_posix(), "npz_sha256": sha256_file(npz_path),
                           "json": Path(json_path).as_posix(), "json_sha256": sha256_file(json_path)}}


def load_dump(path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    names = [b["name"] for b in doc["bones"]]
    poses = {}
    for p in doc["poses"]:
        label = p.get("sweep") or p.get("source")
        if p.get("source") == "pinch.refined_start":
            label = "pinch:%s:%s" % (p.get("side"), p.get("start"))
        poses[label] = np.asarray(p["transforms"], float)
    return {"names": names, "idx": {n: i for i, n in enumerate(names)}, "poses": poses,
            "path": Path(path).as_posix(), "sha256": sha256_file(path)}


def mapping(dump, rest_world, replay_mapping=None) -> dict:
    """Re-fit the replay's mapping (fit_mapping over the dump's REST row and
    the export's rest bone heads) and compare it with the replay's own."""
    present = [n for n in dump["names"] if n in rest_world]
    U = dump["poses"]["rest"][[dump["idx"][n] for n in present], :3]
    B = np.array([rest_world[n][:3, 3] for n in present])
    P, s, t, res = fit_mapping(U, B)
    out = {"P": P, "s": float(s), "t": np.asarray(t, float),
           "rest_residual_mm": {"max": float(res.max()), "p95": float(np.percentile(res, 95))},
           "handedness_flip": bool(np.linalg.det(P) < 0)}
    if replay_mapping is not None:
        out["agrees_with_replay"] = bool(np.allclose(np.asarray(replay_mapping["P"]), P)
                                         and abs(replay_mapping["scale"] - s) < 1e-6
                                         and np.allclose(replay_mapping["translation_m"], t, atol=1e-6))
    return out


def posed_worlds(dump, rows, mp, rest_world, ref_label="rest") -> dict:
    """World 4x4 of every mapped bone, posed exactly as unity_pose_replay
    poses Blender: R = P (q_now q_ref^T) P^T R_rest (columns normalised),
    head = s P p_now + t."""
    ref = dump["poses"][ref_label]
    P, s, t = mp["P"], mp["s"], mp["t"]
    out = {}
    for n in dump["names"]:
        if n not in rest_world:
            continue
        i = dump["idx"][n]
        D = P @ (quat_xyzw_to_mat(rows[i, 3:]) @ quat_xyzw_to_mat(ref[i, 3:]).T) @ P.T
        Rw = D @ rest_world[n][:3, :3]
        Rw = Rw / np.linalg.norm(Rw, axis=0)
        out[n] = rigid(Rw, s * (P @ rows[i, :3]) + t)
    return out


# --------------------------------------------------------------------------
# skinning
# --------------------------------------------------------------------------

def remainder_bones(co, W, groups, rest_world, exclude=()) -> list:
    """For each vertex, the non-exported deforming bone its REMAINDER weight
    (1 - sum of the exported groups) is skinned to: the nearest rest head
    among bones not exported and not excluded (up-objects are non-deforming)."""
    rem = 1.0 - np.asarray(W, float).sum(axis=1)
    out = [None] * len(co)
    need = np.where(rem > 1e-9)[0]
    if len(need) == 0:
        return out
    cand = [n for n in rest_world if n not in groups and n not in exclude and not n.endswith("TwistUp")]
    if not cand:
        raise ValueError("vertices carry weight outside the exported groups and no other bone exists to take it")
    H = np.array([rest_world[n][:3, 3] for n in cand])
    d = np.linalg.norm(co[need][:, None, :] - H[None, :, :], axis=2)
    for v, k in zip(need, np.argmin(d, axis=1)):
        out[v] = cand[k]
    return out


class Skin:
    """One mesh's fixed rest vertices and weights (export groups + the
    remainder column), skinned under any bone world set."""

    def __init__(self, co, W, groups, rest_world):
        self.co = np.asarray(co, float)
        self.groups = list(groups)
        self.rest = rest_world
        rem = np.clip(1.0 - np.asarray(W, float).sum(axis=1), 0.0, 1.0)
        self.rem_bone = remainder_bones(self.co, W, self.groups, rest_world)
        self.cols = self.groups + sorted(set(b for b in self.rem_bone if b is not None))
        Wf = np.zeros((len(self.co), len(self.cols)))
        Wf[:, :len(self.groups)] = W
        ci = {n: i for i, n in enumerate(self.cols)}
        for v, (b, r) in enumerate(zip(self.rem_bone, rem)):
            if b is not None:
                Wf[v, ci[b]] += r
        self.W = Wf
        self.remainder = rem

    def deform(self, worlds, W=None, extra=None):
        """sum_b w_b (M_b,now M_b,rest^-1) v_rest. `extra` = list of
        (weight column (n,), deform 4x4) for synthetic bones."""
        W = self.W if W is None else W
        V = np.c_[self.co, np.ones(len(self.co))]
        out = np.zeros((len(self.co), 3))
        for j, n in enumerate(self.cols):
            w = W[:, j]
            if not np.any(w):
                continue
            M = worlds[n] @ np.linalg.inv(self.rest[n])
            out += w[:, None] * (V @ M.T)[:, :3]
        for w, M in extra or []:
            out += w[:, None] * (V @ M.T)[:, :3]
        return out

    def col(self, name):
        return self.W[:, self.cols.index(name)] if name in self.cols else np.zeros(len(self.co))

    def dominant(self):
        """Dominant group per vertex over the export groups and the
        remainder's bone (the replay's `dom`, as far as the export reaches)."""
        k = np.argmax(self.W, axis=1)
        return np.array([self.cols[i] for i in k])


# --------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------

def wrist_members(skin, rest_world, side):
    """unity_pose_replay's wrist slices: stations -90..+30 mm (4 mm) from the
    Hand head along LowerArm->Hand, radius < 70 mm, dominant group in the
    side's hand chain or its LowerArm."""
    h, la = rest_world[side + "Hand"][:3, 3], rest_world[side + "LowerArm"][:3, 3]
    ax = (h - la) / np.linalg.norm(h - la)
    rel = skin.co - h
    st = rel @ ax * 1000.0
    rad = np.linalg.norm(rel - np.outer(st / 1000.0, ax), axis=1) * 1000.0
    dom = skin.dominant()
    ok = np.array([d.startswith(tuple(side + w for w in HAND_WORDS)) or d.startswith(side + "LowerArm")
                   for d in dom])
    return [np.where((st >= s0) & (st < s0 + REPLAY_SLICE) & (rad < REPLAY_WRIST_RADIUS) & ok)[0]
            for s0 in REPLAY_WRIST_STATIONS]


def forearm_stations(skin, rest_world, side, n=21, lo=-0.25, hi=1.10, radius_mm=70.0, arm_min=0.5):
    """Stations as fractions t of the LowerArm bind segment (elbow head ->
    Hand head); t < 0 reaches back across the elbow crease along the same
    (extended) axis. Membership fixed at rest: within radius_mm of the axis,
    arm-group weight (UpperArm + LowerArm + helper + Hand) >= arm_min."""
    e, h = rest_world[side + "LowerArm"][:3, 3], rest_world[side + "Hand"][:3, 3]
    L = float(np.linalg.norm(h - e))
    ax = (h - e) / L
    rel = skin.co - e
    t = rel @ ax / L
    rad = np.linalg.norm(rel - np.outer(t * L, ax), axis=1) * 1000.0
    armw = sum(skin.col(side + b) for b in ("UpperArm", "LowerArm", "Hand")) + skin.col("Z%sLowerArmTwist" % side)
    ts = np.round(np.linspace(lo, hi, int(round((hi - lo) / ((1.0 / (n - 1))))) + 1), 4)
    half = 0.5 / (n - 1)
    members = [np.where((np.abs(t - s0) <= half) & (rad < radius_mm) & (armw >= arm_min))[0] for s0 in ts]
    return ts, members, t


# --------------------------------------------------------------------------
# joint twists and the counterfactual bone sets
# --------------------------------------------------------------------------

def forearm_frame(rest_world, side):
    e, h = rest_world[side + "LowerArm"][:3, 3], rest_world[side + "Hand"][:3, 3]
    return e, h, (h - e) / np.linalg.norm(h - e)


def joint_state(worlds, rest_world, side) -> dict:
    """The LowerArm's motion against the UpperArm and the Hand's against the
    LowerArm, both decomposed about the BIND forearm axis (in each child's
    bind frame), plus the actual helper's twist against its parent and the
    expected one (gain x LowerArm-vs-UpperArm). Angles in Blender's
    right-handed frame (the dump's Unity signs are mirrored by P)."""
    U, L, H, Z = side + "UpperArm", side + "LowerArm", side + "Hand", "Z%sLowerArmTwist" % side
    _, _, f = forearm_frame(rest_world, side)
    R = {n: rest_world[n][:3, :3] for n in (U, L, H, Z)}
    N = {n: worlds[n][:3, :3] for n in (U, L, H, Z)}
    D_LU = relative_rot(R[U], R[L], N[U], N[L])
    D_HL = relative_rot(R[L], R[H], N[L], N[H])
    D_HU = relative_rot(R[U], R[H], N[U], N[H])
    D_ZL = relative_rot(R[L], R[Z], N[L], N[Z])
    D_ZU = relative_rot(R[U], R[Z], N[U], N[Z])
    lu = twist_about(D_LU, R[L].T @ f)
    hl = twist_about(D_HL, R[H].T @ f)
    hu = twist_about(D_HU, R[H].T @ f)
    zl = twist_about(D_ZL, R[Z].T @ f)
    zu = twist_about(D_ZU, R[Z].T @ f)
    exp_zl = (HELPER_SIGNED_GAIN * lu["twist_deg"]) if lu["valid"] else None
    return {"lowerarm_vs_upperarm": lu, "hand_vs_lowerarm": hl, "hand_vs_upperarm": hu,
            "helper_vs_lowerarm": zl, "helper_vs_upperarm": zu,
            "helper_expected_vs_lowerarm_deg": exp_zl,
            "helper_residual_deg": (None if exp_zl is None or not zl["valid"]
                                    else _wrap(zl["twist_deg"] - exp_zl)),
            "helper_rotation_vs_expected_deg": None}


def _wrap(d):
    return (float(d) + 180.0) % 360.0 - 180.0


def expected_helper(worlds, rest_world, side, gain=HELPER_SIGNED_GAIN):
    """World 4x4 of the INDEPENDENTLY expected forearm helper: rigidly
    carried by its parent LowerArm, then twisted relative to it by
    gain x (LowerArm twist vs UpperArm) about the bind forearm axis;
    head at the actual LowerArm head (the helper's head is the elbow)."""
    U, L, Z = side + "UpperArm", side + "LowerArm", "Z%sLowerArmTwist" % side
    _, _, f = forearm_frame(rest_world, side)
    RU, RL, RZ = (rest_world[n][:3, :3] for n in (U, L, Z))
    NU, NL = worlds[U][:3, :3], worlds[L][:3, :3]
    lu = twist_about(relative_rot(RU, RL, NU, NL), RL.T @ f)
    tau = lu["twist_deg"] if lu["valid"] else 0.0
    D = axis_angle(RZ.T @ f, gain * tau)            # in the helper's bind frame
    Rz = NL @ RL.T @ RZ @ D
    head = worlds[L] @ np.linalg.inv(rest_world[L]) @ np.append(rest_world[Z][:3, 3], 1.0)
    return rigid(Rz, head[:3]), tau


def ideal_driver(worlds, rest_world, side):
    """LowerArm and Hand replaced by an ideal chain: the UpperArm's actual
    transport, then about the LowerArm's bind head a PURE hinge flexion by the
    achieved swing angle about the bind hinge (u x f) and a PURE twist by the
    achieved LowerArm twist about the bind forearm axis; the Hand rides that
    LowerArm with only its own achieved twist about the same axis (its swing
    dropped). Returns (new worlds, what was kept)."""
    U, L, H = side + "UpperArm", side + "LowerArm", side + "Hand"
    e, h, f = forearm_frame(rest_world, side)
    u_head = rest_world[U][:3, 3]
    hinge = np.cross(e - u_head, h - e)
    hinge = hinge / np.linalg.norm(hinge)
    RU, RL, RH = (rest_world[n][:3, :3] for n in (U, L, H))
    NU, NL, NH = (worlds[n][:3, :3] for n in (U, L, H))
    D_LU = relative_rot(RU, RL, NU, NL)
    lu = twist_about(D_LU, RL.T @ f)
    tau_l = lu["twist_deg"] if lu["valid"] else 0.0
    # achieved flexion: angle between the carried bind forearm and the actual one
    carry = NU @ RU.T                                    # upper arm's world rotation delta
    f_carried = carry @ f
    f_now = worlds[H][:3, 3] - worlds[L][:3, 3]
    f_now = f_now / np.linalg.norm(f_now)
    hinge_now = carry @ hinge
    flex = math.degrees(math.atan2(float(np.cross(f_carried, f_now) @ hinge_now), float(f_carried @ f_now)))
    Dw = axis_angle(hinge_now, flex) @ carry @ axis_angle(f, tau_l)   # world delta for the ideal LowerArm
    new = dict(worlds)
    new[L] = rigid(Dw @ RL, worlds[L][:3, 3])
    hl = twist_about(relative_rot(RL, RH, NL, NH), RH.T @ f)
    tau_h = hl["twist_deg"] if hl["valid"] else 0.0
    DwH = Dw @ axis_angle(f, tau_h)
    new[H] = rigid(DwH @ RH, (new[L] @ np.linalg.inv(rest_world[L]) @ np.append(h, 1.0))[:3])
    swing_leak = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(NL.T @ (Dw @ RL)) - 1) / 2))))
    return new, {"flex_deg": flex, "tau_lowerarm_deg": tau_l, "tau_hand_deg": tau_h,
                 "lowerarm_actual_vs_ideal_deg": swing_leak}


def chain_weights(skin, side, t_of_vertex, k):
    """Redistribute each vertex's helper+LowerArm weight mass over an ideal
    k-segment chain: nodes at t_j = j/k (j = 0..k), the vertex blended
    linearly between its two bracketing nodes by its station fraction t
    (clipped to [0, 1]). Returns (W with helper/LowerArm zeroed, node columns
    (k+1, n))."""
    Z, L = "Z%sLowerArmTwist" % side, side + "LowerArm"
    mass = skin.col(Z) + skin.col(L)
    W = skin.W.copy()
    for n in (Z, L):
        if n in skin.cols:
            W[:, skin.cols.index(n)] = 0.0
    t = np.clip(t_of_vertex, 0.0, 1.0) * k
    j = np.minimum(np.floor(t).astype(int), k - 1)
    u = t - j
    nodes = np.zeros((k + 1, len(t)))
    nodes[j, np.arange(len(t))] = mass * (1.0 - u)
    nodes[j + 1, np.arange(len(t))] += mass * u
    return W, nodes


def chain_deforms(worlds, rest_world, side, k):
    """Deform 4x4 per chain node: the expected helper's untwisted frame
    (twist relative to the UpperArm 0) twisted by (j/k) x the LowerArm's twist
    against the UpperArm about the forearm axis through the posed elbow;
    rest = the helper's rest frame."""
    Z = "Z%sLowerArmTwist" % side
    Hexp, tau = expected_helper(worlds, rest_world, side)
    _, _, f = forearm_frame(rest_world, side)
    f_now = Hexp[:3, :3] @ rest_world[Z][:3, :3].T @ f
    out = []
    for j in range(k + 1):
        Rj = axis_angle(f_now, tau * j / k) @ Hexp[:3, :3]
        out.append(rigid(Rj, Hexp[:3, 3]) @ np.linalg.inv(rest_world[Z]))
    return out, tau


def ring_bound(W_cols, thetas_deg):
    """Per vertex |sum_b w_b e^{i theta_b}| / sum_b w_b: the radius a ring
    keeps when its bones rotate by theta_b about ONE axis (mechoracle's
    lbs_ring_analytic generalised to many bones)."""
    W_cols = np.asarray(W_cols, float)
    z = sum(W_cols[:, b] * np.exp(1j * math.radians(th)) for b, th in enumerate(thetas_deg))
    s = W_cols.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, np.abs(z) / s, np.nan)


def girth_ratio(points, members, rest_girth):
    return slice_girths(points, members) / rest_girth


# --------------------------------------------------------------------------
# the cuff proxy
# --------------------------------------------------------------------------

def cuff_clearance(body_pts, body_sel, cuff_pts, e_now, f_now, t_edges, L, bins=24):
    """PROXY, not the replay's face-pair crossing: in the posed forearm frame
    (axis through the posed elbow along the posed LowerArm), per station band
    and angular bin, the body's OUTER radius (95th percentile) minus the
    cuff's INNER radius (min). > 0 mm means the cuff's inside lies under the
    body skin there. Returns per band (max mm, bins > 0)."""
    def cyl(Pp):
        rel = Pp - e_now
        t = rel @ f_now / L
        r = rel - np.outer(rel @ f_now, f_now)
        e1 = np.cross(f_now, [0.0, 0.0, 1.0])
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.cross(f_now, [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(f_now, e1)
        ang = np.arctan2(r @ e2, r @ e1)
        return t, np.linalg.norm(r, axis=1), ((ang + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    tb, rb, ab = cyl(body_pts[body_sel])
    tc, rc, ac = cyl(cuff_pts)
    out = []
    for lo, hi in zip(t_edges[:-1], t_edges[1:]):
        worst, n_pos = 0.0, 0
        for a in range(bins):
            mb = (tb >= lo) & (tb < hi) & (ab == a)
            mc = (tc >= lo) & (tc < hi) & (ac == a)
            if mb.sum() < 2 or mc.sum() < 1:
                continue
            pen = (np.percentile(rb[mb], 95) - rc[mc].min()) * 1000.0
            if pen > 0:
                n_pos += 1
                worst = max(worst, pen)
        out.append({"t": [round(float(lo), 3), round(float(hi), 3)], "max_mm": round(worst, 3), "bins_under": n_pos})
    return out


# --------------------------------------------------------------------------
# the analysis
# --------------------------------------------------------------------------

def analyse_pose(skin, cuffs, worlds, rest_world, side, wrist_m, wrist_rest, fst, chains=(1, 2, 4)):
    ts, members, t_v = fst
    rest_g = slice_girths(skin.co, members)
    js = joint_state(worlds, rest_world, side)
    Hexp, tau_lu = expected_helper(worlds, rest_world, side)
    Z = "Z%sLowerArmTwist" % side
    js["helper_rotation_vs_expected_deg"] = math.degrees(math.acos(max(-1.0, min(1.0, (
        np.trace(worlds[Z][:3, :3].T @ Hexp[:3, :3]) - 1) / 2))))
    variants = {}
    P_act = skin.deform(worlds)
    variants["actual"] = P_act
    w_drv, drv_info = ideal_driver(worlds, rest_world, side)
    variants["a_driver"] = skin.deform(w_drv)
    w_hel = dict(worlds)
    w_hel[Z] = Hexp
    variants["b_helper"] = skin.deform(w_hel)
    for k in chains:
        W, nodes = chain_weights(skin, side, t_v, k)
        defs, _ = chain_deforms(worlds, rest_world, side, k)
        variants["c_chain%d" % k] = skin.deform(worlds, W=W, extra=list(zip(nodes, defs)))
    res = {"joint": js, "driver_ideal": drv_info, "variants": {}}
    for name, Pp in variants.items():
        wr = girth_ratio(Pp, wrist_m, wrist_rest)
        fr = slice_girths(Pp, members) / rest_g
        k = int(np.nanargmin(wr))
        res["variants"][name] = {"wrist_min_girth_ratio": float(wr[k]),
                                 "wrist_min_at_station_mm": float(REPLAY_WRIST_STATIONS[k]),
                                 "forearm_girth_ratio": [None if not np.isfinite(x) else round(float(x), 4)
                                                         for x in fr]}
    # bound (d): each vertex's rings under the ACTUAL joint twists, one axis
    tau_hl = js["hand_vs_lowerarm"]["twist_deg"] if js["hand_vs_lowerarm"]["valid"] else 0.0
    tau_z = js["helper_vs_upperarm"]["twist_deg"] if js["helper_vs_upperarm"]["valid"] else 0.0
    U, L, H = side + "UpperArm", side + "LowerArm", side + "Hand"
    Wb = np.stack([skin.col(U), skin.col(Z), skin.col(L), skin.col(H)], axis=1)
    thetas = [0.0, tau_z, tau_lu, tau_lu + tau_hl]
    rb = ring_bound(Wb, thetas)
    res["bound"] = {"thetas_deg": {"UpperArm": 0.0, "helper": tau_z, "LowerArm": tau_lu, "Hand": tau_lu + tau_hl},
                    "per_station_mean_retention": [None if len(m) == 0 else round(float(np.nanmean(rb[m])), 4)
                                                   for m in members],
                    "candy_wrapper_floor_w05": round(abs(math.cos(math.radians(tau_lu) / 2.0)), 4)}
    # dominant influences per station
    res["weights"] = []
    for m in members:
        if len(m) == 0:
            res["weights"].append(None)
            continue
        mw = {n: round(float(skin.col(n)[m].mean()), 3) for n in (U, Z, L, H)}
        mw["remainder"] = round(float(skin.remainder[m].mean()), 3)
        res["weights"].append(mw)
    # cuff (proxy) in the same variants
    cuff_name = next((n for n in cuffs if n.startswith(side)), None)
    if cuff_name is not None:
        cs = cuffs[cuff_name]
        e_rest, h_rest, _ = forearm_frame(rest_world, side)
        Lm = float(np.linalg.norm(h_rest - e_rest))
        tc = (cs.co - e_rest) @ ((h_rest - e_rest) / Lm) / Lm
        edges = np.linspace(-0.1, 1.1, 13)
        body_sel = (np.abs(t_v - 0.5) < 0.7) & (skin.col(L) + skin.col(Z) + skin.col(H) + skin.col(U) >= 0.5)
        cvars = {"actual": cs.deform(worlds), "a_driver": cs.deform(w_drv), "b_helper": cs.deform(w_hel)}
        for k in chains:
            W, nodes = chain_weights(cs, side, tc, k)
            defs, _ = chain_deforms(worlds, rest_world, side, k)
            cvars["c_chain%d" % k] = cs.deform(worlds, W=W, extra=list(zip(nodes, defs)))
        cres = {}
        rest_cg = slice_girths(cs.co, [np.where(np.abs(tc - x) <= 0.05)[0] for x in ts])
        for name, Pc in cvars.items():
            Pb = variants[name]
            src = w_drv if name == "a_driver" else worlds
            e_now = src[L][:3, 3]
            f_now = src[H][:3, 3] - e_now
            f_now = f_now / np.linalg.norm(f_now)
            cg = slice_girths(Pc, [np.where(np.abs(tc - x) <= 0.05)[0] for x in ts]) / rest_cg
            fin = cg[np.isfinite(cg)]
            cres[name] = {"cuff_min_girth_ratio": round(float(fin.min()), 4) if len(fin) else None,
                          "clearance": cuff_clearance(Pb, body_sel, Pc, e_now, f_now, edges, Lm)}
        res["cuff"] = cres
    return res


def run(skin_npz, skin_json, dumps, poses, body_mesh, garment_suffix="ForearmCuff", out_path=None) -> dict:
    """dumps: {label: (pose-transforms.json, replay.json | None)}; body_mesh
    names the skinned body in the export; meshes ending in `garment_suffix`
    are the per-side forearm garments (`<Side><suffix>`)."""
    sk = load_skin(skin_npz, skin_json)
    rest = sk["rest"]
    bm = sk["meshes"][body_mesh]
    body = Skin(bm["co"], bm["w"], bm["groups"], rest)
    cuffs = {n: Skin(m["co"], m["w"], m["groups"], rest) for n, m in sk["meshes"].items()
             if n.endswith(garment_suffix)}
    report = {"schema": SCHEMA, "skin": sk["provenance"], "blend": sk["meta"]["blend"], "runs": {},
              "remainder": {"rule": "remainder weight (1 - exported arm groups) skinned rigidly to the nearest "
                                    "non-exported deforming bone head"},
              "not_reproduced": "face-pair crossings (no faces in the export); the cuff is a labelled vertex proxy"}
    per_side = {}
    for side in SIDES:
        wm = wrist_members(body, rest, side)
        per_side[side] = (wm, slice_girths(body.co, wm), forearm_stations(body, rest, side))
    report["stations_t"] = per_side["Left"][2][0].tolist()
    for run_label, (tf, rj) in dumps.items():
        dump = load_dump(tf)
        rep = json.loads(Path(rj).read_text(encoding="utf-8")) if rj else None
        mp = mapping(dump, rest, rep.get("mapping") if rep else None)
        rr = {"transforms": {"path": dump["path"], "sha256": dump["sha256"]},
              "replay": {"path": Path(rj).as_posix(), "sha256": sha256_file(rj)} if rj else None,
              "mapping": {"rest_residual_mm": mp["rest_residual_mm"],
                          "agrees_with_replay": mp.get("agrees_with_replay"),
                          "handedness_flip": mp["handedness_flip"]},
              "poses": {}}
        for pose in poses:
            if pose not in dump["poses"]:
                continue
            worlds = posed_worlds(dump, dump["poses"][pose], mp, rest)
            pr = {}
            Pp = body.deform(worlds)
            if pose == "rest":
                d = np.linalg.norm(Pp - body.co, axis=1) * 1000.0
                pr["rest_reproduction_mm"] = {"max": float(d.max()), "p95": float(np.percentile(d, 95))}
            for side in SIDES:
                wm, wrest, fst = per_side[side]
                a = analyse_pose(body, cuffs, worlds, rest, side, wm, wrest, fst)
                ref = None
                if rep and pose in rep.get("poses", {}):
                    ref = rep["poses"][pose]["sides"][side]["wrist_min_girth_ratio"]
                a["replay_wrist_min_girth_ratio"] = ref
                pr[side] = a
            rr["poses"][pose] = pr
        report["runs"][run_label] = rr
    if out_path:
        Path(out_path).write_text(json.dumps(report, indent=1, default=_js) + "\n", encoding="utf-8", newline="\n")
    return report


def _js(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skin", required=True, help="skin export .npz (the .json sidecar beside it)")
    ap.add_argument("--run", action="append", required=True,
                    help="label=<pose-transforms.json>[,<replay.json>]")
    ap.add_argument("--poses", required=True)
    ap.add_argument("--body", required=True, help="the skinned body mesh's name in the export")
    ap.add_argument("--garment-suffix", default="ForearmCuff")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dumps = {}
    for r in a.run:
        lab, rest_ = r.split("=", 1)
        parts = rest_.split(",")
        dumps[lab] = (parts[0], parts[1] if len(parts) > 1 else None)
    npz = Path(a.skin)
    run(npz, npz.with_suffix(".json"), dumps, a.poses.split(","), a.body, a.garment_suffix, a.out)
    print("LBS_ATTRIB_OK", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
