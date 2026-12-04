"""Pinch diagnosis across humanoid references (B10 step 3). Pure, host-side.

Question it answers: when the humanoid REFERENCE changes (palm-down vs
hand-carried), does a previously successful pinch still exist inside the
muscle range, and the probe's search missed it -- or does reproducing it
need a muscle outside [-1, 1]?

It reads only what the probe already dumped (pose-transforms rows, the
thumb_frame pre-rotations, the pinch refined starts) and uses Unity's
humanoid digit model, which the dumps themselves confirm:

    local = P * R(a) * Q^-1,   local(0 muscles) = L0 = P * Q^-1
    => local = D * L0,  D = P * R(a) * P^-1
    R(a) = normalize(tan(a0/2), tan(a1/2), tan(a2/2), 1)   ("half-tan")
    a_k = sign_k * (m * hi_k  if m >= 0 else  -m * lo_k)

so D's vector part over its scalar part is sum_k tan(f_k(m)/2) * e_k, with
e_k = sign_k * P * axis_k the dof's EFFECTIVE AXIS in the parent's frame.
A digit Proximal carries dof1 (Spread) and dof2 (1 Stretched), never a
twist; Intermediate and Distal carry dof2 only. Whatever a target rotation
holds outside those axes is UNREACHABLE and is reported as a residual, never
dropped silently.

Effective axes come from the probe's own `thumb_frame` pre-rotations where
reported (thumbs), and are otherwise FITTED from poses whose muscles are
known exactly (zero-muscle neutral, pinch refined starts, fist/open) --
every model reports its own fit residual, and `validate_*` replays the
round trip against the dumped `unity.rest`.

`pad_gap_surrogate_mm` is an ESTIMATE, not a pinch measurement: it moves the
two pads RIGIDLY with their Distal bones (the probe's own pads are
dominant-weight regions). It exists only to rank candidate muscle vectors for
a Unity verification step; the verdict on any pinch stays the probe's.
"""
from __future__ import annotations

import hashlib
import json
import math

SCHEMA = "af-pinchdiag/1"

#: Unity's HumanTrait default ranges, degrees (lo, hi), for the digits.
#: The thumbs are cross-checked against the probe's thumb_dof report.
DEFAULT_LIMITS = {
    "Thumb Spread": (-25.0, 25.0), "Thumb 1 Stretched": (-20.0, 20.0),
    "Thumb 2 Stretched": (-40.0, 35.0), "Thumb 3 Stretched": (-40.0, 35.0),
    "Spread": (-20.0, 20.0), "1 Stretched": (-50.0, 50.0),
    "2 Stretched": (-45.0, 45.0), "3 Stretched": (-45.0, 45.0),
}

JOINTS = ("Proximal", "Intermediate", "Distal")


# ---------------------------------------------------------------- quaternions
# (x, y, z, w), Unity order.

def q_norm(q):
    n = math.sqrt(sum(c * c for c in q))
    if n == 0.0:
        raise ValueError("zero quaternion")
    return tuple(c / n for c in q)


def q_mul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return (w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2)


def q_inv(q):
    x, y, z, w = q_norm(q)
    return (-x, -y, -z, w)


def q_pos(q):
    """The representative with w >= 0."""
    q = q_norm(q)
    return q if q[3] >= 0.0 else tuple(-c for c in q)


def q_angle_deg(a, b):
    d = abs(sum(x * y for x, y in zip(q_norm(a), q_norm(b))))
    return math.degrees(2.0 * math.acos(min(1.0, d)))


def q_rotate(q, v):
    p = (v[0], v[1], v[2], 0.0)
    r = q_mul(q_mul(q_norm(q), p), q_inv(q))
    return r[:3]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _scale(a, s):
    return tuple(x * s for x in a)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _unit(v):
    n = math.sqrt(_dot(v, v))
    if n == 0.0:
        raise ValueError("zero vector")
    return _scale(v, 1.0 / n)


def _vec_angle_deg(a, b):
    c = _dot(_unit(a), _unit(b))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


# ------------------------------------------------------------ muscle mapping

def muscle_to_angle(m, lo, hi):
    """Unity: m in [-1, 1] -> degrees; m=-1 reaches lo, m=+1 reaches hi."""
    return m * hi if m >= 0.0 else -m * lo


def angle_to_muscle(a, lo, hi):
    """Inverse of `muscle_to_angle`; NOT clamped -- |m| > 1 is the answer
    when the angle lies outside the range."""
    if a >= 0.0:
        return a / hi if hi != 0.0 else math.inf
    return -a / lo if lo != 0.0 else -math.inf


def limits_for(muscle_name):
    """The default (lo, hi) for a muscle name such as 'Left Index Spread'."""
    parts = muscle_name.split(" ", 1)[1]            # drop the side
    if parts.startswith("Thumb "):
        return DEFAULT_LIMITS[parts]
    return DEFAULT_LIMITS[parts.split(" ", 1)[1]]   # drop the digit


# ---------------------------------------------------------------- bone model

class BoneModel:
    """One digit bone: its zero-muscle local rotation L0 and the effective
    axes (parent frame) of the dofs it carries."""

    def __init__(self, bone, l0, dofs, source, fit_residual_deg=None, twist_axis=None):
        self.bone = bone
        self.l0 = q_norm(l0)
        #: [(muscle name, lo, hi, effective axis)]
        self.dofs = [(n, float(lo), float(hi), _unit(e)) for n, lo, hi, e in dofs]
        self.source = source
        self.fit_residual_deg = fit_residual_deg
        #: the muscle frame's x (twist) axis in the parent's frame. Unity's
        #: GetHumanPose REMOVES the twist about it first and reads the
        #: half-tan of the remaining swing (verified on the thumbs against
        #: the probe's baseline muscles to 1e-4 deg). None: plain half-tan.
        self.twist_axis = None if twist_axis is None else _unit(twist_axis)

    def forward(self, muscles):
        """Local rotation for `muscles` ({name: value}); missing -> 0."""
        v = (0.0, 0.0, 0.0)
        for name, lo, hi, e in self.dofs:
            a = muscle_to_angle(float(muscles.get(name, 0.0)), lo, hi)
            v = _add(v, _scale(e, math.tan(math.radians(a) / 2.0)))
        d = q_norm((v[0], v[1], v[2], 1.0))
        return q_norm(q_mul(d, self.l0))

    def inverse(self, local):
        """Muscles (unclamped) reproducing `local` as far as the dofs allow,
        and the unreachable residual in degrees."""
        d = q_pos(q_mul(q_norm(local), q_inv(self.l0)))
        if self.twist_axis is not None:
            x = self.twist_axis
            t = q_norm(_scale(x, _dot(d[:3], x)) + (d[3],))
            d = q_pos(q_mul(d, q_inv(t)))
        muscles = {}
        angles = {}
        for name, lo, hi, e in self.dofs:
            a = math.degrees(2.0 * math.atan2(_dot(d[:3], e), d[3]))
            angles[name] = a
            muscles[name] = angle_to_muscle(a, lo, hi)
        # the reachable projection, WITHOUT clamping, to isolate the
        # off-axis part from the range question
        v = (0.0, 0.0, 0.0)
        for name, lo, hi, e in self.dofs:
            v = _add(v, _scale(e, math.tan(math.radians(angles[name]) / 2.0)))
        proj = q_mul(q_norm((v[0], v[1], v[2], 1.0)), self.l0)
        return muscles, angles, q_angle_deg(local, proj)


def model_from_pre_rotation(bone, l0, pre, limit_sign, dofs):
    """A model from the probe's reported pre-rotation. `dofs` is
    [(dof index 1|2, muscle name, lo, hi)]."""
    axes = {1: (0.0, 1.0, 0.0), 2: (0.0, 0.0, 1.0)}
    out = []
    for k, name, lo, hi in dofs:
        e = _scale(q_rotate(pre, axes[k]), float(limit_sign[k]))
        out.append((name, lo, hi, e))
    return BoneModel(bone, l0, out, "thumb_frame.pre_rotation",
                     twist_axis=q_rotate(pre, (1.0, 0.0, 0.0)))


def fit_model(bone, l0, samples, dof_names):
    """Fit effective axes from samples [(local, {muscle: value})].
    Linear least squares on the half-tan vector:
    vec(D)/w(D) = sum_k tan(f_k/2) e_k.

    A 2-dof sample may carry the FIRST dof (Spread) as None: the sweeps
    leave it at its (unknown) rest value, shared by every such sample, so
    its term is one extra unknown vector w = tan(f(rest)/2) e_1."""
    lims = [limits_for(n) for n in dof_names]
    k = len(dof_names)
    shared = any(mus.get(dof_names[0]) is None for _, mus in samples) and k == 2
    rows = []
    for local, mus in samples:
        d = q_pos(q_mul(q_norm(local), q_inv(l0)))
        row = []
        for n, (lo, hi) in zip(dof_names, lims):
            v = mus.get(n)
            row.append(0.0 if v is None else
                       math.tan(math.radians(muscle_to_angle(float(v), lo, hi)) / 2.0))
        if shared:
            row.append(1.0 if mus.get(dof_names[0]) is None else 0.0)
        rows.append((row, [c / d[3] for c in d[:3]]))
    n_unk = len(rows[0][0])
    ata = [[sum(r[0][i] * r[0][j] for r in rows) for j in range(n_unk)] for i in range(n_unk)]
    cols = []
    for c in range(3):
        atb = [sum(r[0][i] * r[1][c] for r in rows) for i in range(n_unk)]
        cols.append(_solve(ata, atb))
    axes = [tuple(cols[c][i] for c in range(3)) for i in range(k)]
    model = BoneModel(bone, l0, [(n, lo, hi, e) for n, (lo, hi), e in zip(dof_names, lims, axes)],
                      "fitted from %d poses (%s)" % (len(samples),
                                                      "rest spread shared" if shared
                                                      else "all muscles known"))
    if k == 2:
        model.twist_axis = _unit(_cross(axes[0], axes[1]))
    if shared:
        w = tuple(cols[c][k] for c in range(3))
        e1 = axes[0]
        ts = _dot(w, e1) / _dot(e1, e1)
        lo, hi = lims[0]
        model.fitted_rest_spread = angle_to_muscle(math.degrees(2.0 * math.atan(ts)), lo, hi)
    resid = []
    for local, mus in samples:
        full = dict(mus)
        if full.get(dof_names[0]) is None:
            full[dof_names[0]] = model.fitted_rest_spread
        resid.append(q_angle_deg(local, model.forward(full)))
    model.fit_residual_deg = max(resid)
    model.axis_norms = [math.sqrt(_dot(e, e)) for e in axes]
    if k == 2:
        model.axis_orthogonality_deg = _vec_angle_deg(axes[0], axes[1])
    return model


def _solve(a, b):
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            raise ValueError("singular fit: the samples do not span every dof")
        m[col], m[piv] = m[piv], m[col]
        for r in range(n):
            if r != col:
                f = m[r][col] / m[col][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[col])]
    return [m[i][n] / m[i][i] for i in range(n)]


def digit_dof_names(side, digit, joint):
    if joint == "Proximal":
        return [f"{side} {digit} Spread", f"{side} {digit} 1 Stretched"]
    n = 2 if joint == "Intermediate" else 3
    return [f"{side} {digit} {n} Stretched"]


# ------------------------------------------------------------- dump readers

def local_rotations(doc, bones, pose):
    """{bone: local rotation} of one pose row of a pose-transforms dump;
    the parent is read from the bone path."""
    names = [b["name"] for b in doc["bones"]]
    idx = {n: i for i, n in enumerate(names)}
    parent = {b["name"]: b["path"].rsplit("/", 2)[-2] if b["path"].count("/") >= 1 else None
              for b in doc["bones"]}
    out = {}
    for b in bones:
        q = tuple(pose["transforms"][idx[b]][3:])
        p = parent[b]
        out[b] = q_norm(q_mul(q_inv(tuple(pose["transforms"][idx[p]][3:])), q)) if p in idx else q_norm(q)
    return out


def pose_label(meta):
    if meta.get("sweep"):
        return meta["sweep"]
    if meta.get("source") == "pinch.refined_start":
        return "pinch.%s.%d" % (meta["side"], meta["start"])
    return "%s:%s" % (meta.get("source"), meta.get("case"))


# ------------------------------------------------------------ pad surrogate

def _point_triangle_distance(p, a, b, c):
    """Closest distance from p to triangle abc (Ericson, RTCD 5.1.5)."""
    ab, ac, ap = _sub(b, a), _sub(c, a), _sub(p, a)
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return math.dist(p, a)
    bp = _sub(p, b)
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return math.dist(p, b)
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return math.dist(p, _add(a, _scale(ab, v)))
    cp = _sub(p, c)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return math.dist(p, c)
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return math.dist(p, _add(a, _scale(ac, w)))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return math.dist(p, _add(b, _scale(_sub(c, b), w)))
    denom = 1.0 / (va + vb + vc)
    v, w = vb * denom, vc * denom
    return math.dist(p, _add(a, _add(_scale(ab, v), _scale(ac, w))))


class Chain:
    """Hand-relative forward kinematics of the thumb and partner chains:
    constant local positions, local rotations from BoneModels."""

    def __init__(self, local_positions, parents, order):
        self.local_positions = {k: tuple(v) for k, v in local_positions.items()}
        self.parents = dict(parents)
        self.order = list(order)          # parents before children

    def world(self, locals_):
        pos, rot = {}, {}
        for b in self.order:
            p = self.parents[b]
            if p not in pos:
                pos[p], rot[p] = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)
            rot[b] = q_norm(q_mul(rot[p], locals_[b]))
            pos[b] = _add(pos[p], q_rotate(rot[p], self.local_positions[b]))
        return pos, rot


def pads_in_bone_frames(positions, region, triangles, thumb_world, partner_world,
                        thumb_region=2, partner_region=3):
    """Pad vertices in their Distal bones' frames, from a pinch-poses side
    and those bones' WORLD (pos, rot) in the same pose."""
    def to_local(v, frame):
        return q_rotate(q_inv(frame[1]), _sub(v, frame[0]))
    thumb = [to_local(positions[i], thumb_world)
             for i, r in enumerate(region) if r == thumb_region]
    ids = [i for i, r in enumerate(region) if r == partner_region]
    local = {i: to_local(positions[i], partner_world) for i in ids}
    tris = [tuple(local[i] for i in t) for t in triangles
            if all(region[i] == partner_region for i in t)]
    return thumb, tris


def pad_gap_surrogate_mm(thumb_pad, partner_tris, thumb_frame, partner_frame):
    """ESTIMATE: minimum distance, mm, between the rigidly carried pads."""
    tp = [_add(thumb_frame[0], q_rotate(thumb_frame[1], v)) for v in thumb_pad]
    tris = [tuple(_add(partner_frame[0], q_rotate(partner_frame[1], v)) for v in t)
            for t in partner_tris]
    return 1000.0 * min(_point_triangle_distance(p, *t) for p in tp for t in tris)


# ----------------------------------------------------------------- search

def coordinate_descent(objective, start, names, steps=(0.5, 0.25, 0.1, 0.05, 0.02, 0.01),
                       lo=-1.0, hi=1.0):
    """The probe's own refinement (coordinate descent, clamped to the range)
    with two finer steps; deterministic."""
    cur = dict(start)
    best = objective(cur)
    for step in steps:
        improved = True
        while improved:
            improved = False
            for n in names:
                for sgn in (-1.0, 1.0):
                    trial = dict(cur)
                    trial[n] = max(lo, min(hi, trial[n] + sgn * step))
                    if trial[n] == cur[n]:
                        continue
                    g = objective(trial)
                    if g < best - 1e-9:
                        best, cur, improved = g, trial, True
    return cur, best


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def canonical_sha256(obj):
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


# ------------------------------------------------- proposed Unity verification

#: B10 step 3's proposed Unity check (Left, under B9's configuration:
#: computed_tpose_swing_handcarried + upper-arm roll + twist windows). Each
#: vector is driven over the probe's rest muscles with bodyRotation reset,
#: exactly as PinchFacts poses a start; the probe's PadGap and ChainCheck
#: measure it. `surrogate_mm` is this module's rigid-pad ESTIMATE with the
#: B9 pads (bias against the probe on the six B9 starts: -0.01..+0.01 mm).
_T, _I = "Left Thumb ", "Left Index "


def _vec(ts, t1, t2, t3, is_, i1, i2, i3):
    return {_T + "Spread": ts, _T + "1 Stretched": t1, _T + "2 Stretched": t2,
            _T + "3 Stretched": t3, _I + "Spread": is_, _I + "1 Stretched": i1,
            _I + "2 Stretched": i2, _I + "3 Stretched": i3}


PROPOSED_VERIFICATION = [
    {"id": "V0-probe-best", "why": "reproducibility: B9's own selected start 3",
     "muscles": _vec(0.478, -1, -1, 0.48, 1, -1, -0.435, 1), "probe_measured_mm": 3.972,
     "surrogate_mm": 3.972},
    {"id": "V1-in-range-optimum", "why": "the best in-range vector a finer search found",
     "muscles": _vec(0.58, -1, -1, 0.426, 1, -1, -0.502, 1), "surrogate_mm": 3.944},
    {"id": "V2-index-spread-1.3", "why": "one muscle past its range",
     "muscles": _vec(0.588, -1, -1, 0.48, 1.3, -1, -0.435, 1), "surrogate_mm": 1.569},
    {"id": "V3-index-spread-1.5", "why": "the contact the frame change took away",
     "muscles": _vec(0.648, -1, -1, 0.48, 1.5, -1, -0.435, 1), "surrogate_mm": 0.002},
    {"id": "V4-index-stretch1--1.3", "why": "the other single-muscle route",
     "muscles": _vec(-0.332, -1, -1, 0.48, 1, -1.3, 0.065, 1), "surrogate_mm": 0.612},
    {"id": "V5-B6star-start0-reconstructed", "why": "B6*'s successful local rotations "
     "re-expressed in B9 muscles: out of range AND off-axis",
     "muscles": _vec(1.0267, -1.0778, -0.5298, 0.8037, 1.9126, -0.3627, -0.2699, 0.4367),
     "surrogate_mm": 9.733},
]


# ------------------------------------------------------------------ excerpt

DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
EXCERPT_POSES = ("rest:bind.imported", "rest_matrix:neutral.zero_muscles", "unity.rest",
                 "hand.fist", "hand.open", "hand.point", "hand.pinch", "hand.opposition",
                 "hand.thumb_spread_out", "hand.thumb_spread_in", "hand.thumb_stretch1_in",
                 "hand.curl.Thumb", "hand.curl.Index", "hand.curl.Middle",
                 "hand.curl.Ring", "hand.curl.Little")


def excerpt_run(report, transforms, pinch_poses, side="Left", partner="Index"):
    """The small, committed excerpt of one probe run this module needs.
    Inputs are the parsed motion-probe-report, -pose-transforms and
    -pinch-poses documents."""
    bones = [s + d + j for s in ("Left", "Right") for d in DIGITS for j in JOINTS]
    bones += ["LeftHand", "RightHand"]
    names = [b["name"] for b in transforms["bones"]]
    idx = {n: i for i, n in enumerate(names)}
    parent = {b["name"]: b["path"].rsplit("/", 2)[-2] for b in transforms["bones"]}
    poses = {}
    for p in transforms["poses"]:
        lab = pose_label(p)
        keep = lab in EXCERPT_POSES or lab.startswith("pinch.%s." % side)
        if not keep:
            continue
        loc = local_rotations(transforms, bones, p)
        row = {"local": {b: [round(c, 7) for c in loc[b]] for b in bones}}
        if p.get("muscles"):
            row["muscles"] = p["muscles"]
        if lab in ("rest:bind.imported", "unity.rest"):
            row["world_rotation"] = {b: list(p["transforms"][idx[b]][3:]) for b in bones}
        poses[lab] = row
    bind = next(p for p in transforms["poses"] if pose_label(p) == "rest:bind.imported")
    local_positions = {}
    for b in bones:
        if b.endswith("Hand"):
            continue
        pw, cw = bind["transforms"][idx[parent[b]]], bind["transforms"][idx[b]]
        local_positions[b] = [round(c, 7) for c in
                              q_rotate(q_inv(tuple(pw[3:])), _sub(tuple(cw[:3]), tuple(pw[:3])))]
    tf = {b["bone"]: b for b in report["thumb_frame"]["bones"]}
    dof = {b["bone"]: b for b in report["thumb_dof"]["bones"]}
    thumb = {}
    for s in ("Left", "Right"):
        for j in JOINTS:
            b = s + "Thumb" + j
            thumb[b] = {"pre_rotation": [float(x) for x in tf[b]["pre_rotation"].split(",")],
                        "limit_sign": tf[b]["limit_sign"],
                        "dofs": [[k, dof[b]["dof%d_name" % k], dof[b]["dof%d_min" % k],
                                  dof[b]["dof%d_max" % k]] for k in (1, 2)
                                 if ("dof%d_name" % k) in dof[b]]}
    baselines = {m["muscle_name"]: m["baseline_muscle_value"]
                 for m in report["thumb_frame"]["model_free"]["muscles"]}
    pin = report["pinch"]["sides"][side]
    starts = [{"start": o["start"], "gap_mm": o["gap_mm"], "penetration_mm": o["penetration_mm"],
               "contact": o["contact"], "in_frame": o["in_frame"], "selected": o["selected"],
               "muscles": o["muscles"]} for o in pin["refined_starts"]]
    pp = next(s for s in pinch_poses["sides"] if s["side"] == side)
    keep = [i for i, r in enumerate(pp["region"]) if r in (2, 3)]
    remap = {i: k for k, i in enumerate(keep)}
    pads = {"regions": "2 thumb pad, 3 partner pad",
            "pose": "pinch.%s.%d" % (side, pin["best"]["start"]),
            "positions": [pp["positions"][i] for i in keep],
            "region": [pp["region"][i] for i in keep],
            "triangles": [[remap[i] for i in t] for t in pp["triangles"]
                          if all(pp["region"][i] == 3 for i in t)]}
    best = next(p for p in transforms["poses"] if pose_label(p) == pads["pose"])
    pads["distal_world"] = {b: list(best["transforms"][idx[b]]) for b in
                            (side + "ThumbDistal", side + partner + "Distal")}
    return {"schema": SCHEMA + "-excerpt", "side": side, "partner": partner,
            "probe_version": report.get("probe_version"),
            "parents": {b: parent[b] for b in bones},
            "local_positions": local_positions,
            "poses": poses, "thumb_frame": thumb, "thumb_baselines": baselines,
            "pinch": {"selection_rule": pin["selection_rule"].split(":")[0],
                      "best_start": pin["best"]["start"],
                      "rest_gap_mm": pin["rest"]["gap_mm"], "starts": starts},
            "pads": pads}


# ----------------------------------------------------------------- models

def build_models(ex, side=None):
    """Every digit bone's model for one run excerpt."""
    side_list = [side] if side else ["Left", "Right"]
    poses = ex["poses"]
    zero = poses["rest_matrix:neutral.zero_muscles"]["local"]
    models = {}
    for s in side_list:
        for d in DIGITS:
            for j in JOINTS:
                b = s + d + j
                l0 = tuple(zero[b])
                names = digit_dof_names(s, d, j)
                if d == "Thumb":
                    t = ex["thumb_frame"][b]
                    dofs = [(k, n, lo, hi) for k, n, lo, hi in t["dofs"]]
                    models[b] = model_from_pre_rotation(b, l0, t["pre_rotation"],
                                                        t["limit_sign"], dofs)
                    continue
                samples = [(zero[b], {n: 0.0 for n in names})]
                if s == ex["side"] and d == ex["partner"]:
                    for lab, row in poses.items():
                        if lab.startswith("pinch.%s." % s):
                            samples.append((row["local"][b], row["muscles"]))
                sweeps = (("hand.fist", -1.0), ("hand.open", 1.0), ("hand.curl." + d, -1.0),
                          ("hand.point", 1.0 if d == "Index" else -1.0))
                if j != "Proximal":
                    n = names[0]
                    for lab, val in sweeps:
                        if lab in poses:
                            samples.append((poses[lab]["local"][b], {n: val}))
                    models[b] = fit_model(b, l0, samples, names)
                    models[b].twist_axis = one_dof_twist_axis(ex, b, l0, models[b].dofs[0][3])
                elif len(samples) >= 2:
                    # known-spread pinch samples + the sweeps' shared rest spread
                    for lab, val in sweeps:
                        if lab in poses:
                            samples.append((poses[lab]["local"][b],
                                            {names[0]: None, names[1]: val}))
                    models[b] = fit_model(b, l0, samples, names)
                else:
                    models[b] = _fit_proximal_from_fist_open(b, l0, poses, names)
    # a non-pinch Proximal's spread-axis sign follows the pinch partner's
    for s in side_list:
        ref = models.get(s + ex["partner"] + "Proximal")
        for d in DIGITS:
            m = models.get(s + d + "Proximal")
            if m is None or not getattr(m, "spread_sign_free", False):
                continue
            if ref is None or getattr(ref, "spread_sign_free", False):
                continue
            n, lo, hi, e = m.dofs[0]
            if _dot(e, ref.dofs[0][3]) < 0:
                m.dofs[0] = (n, lo, hi, _scale(e, -1.0))
            m.spread_sign_free = False
    return models


def one_dof_twist_axis(ex, bone, l0, flex_axis):
    """APPROXIMATE muscle-frame x axis (parent frame) of a one-dof digit
    bone: the bone's own direction -- to its child, or its local +Y (the
    exporter's bone axis) at a Distal -- carried by L0, made orthogonal to
    the flex axis. The thumbs, whose true axis is reported, measure the
    approximation (`thumb_twist_axis_check`)."""
    child = None
    for a, b in (("Proximal", "Intermediate"), ("Intermediate", "Distal")):
        if bone.endswith(a):
            child = bone[: -len(a)] + b
    v = tuple(ex["local_positions"][child]) if child in ex.get("local_positions", {}) \
        else (0.0, 1.0, 0.0)
    x = q_rotate(l0, _unit(v))
    return _unit(_sub(x, _scale(flex_axis, _dot(x, flex_axis))))


def thumb_twist_axis_check(ex, models):
    """Degrees between the approximate one-dof twist axis and the true one
    (pre-rotation x) on the thumbs' Intermediate and Distal."""
    out = {}
    for s in ("Left", "Right"):
        for j in ("Intermediate", "Distal"):
            b = s + "Thumb" + j
            m = models.get(b)
            if m is None:
                continue
            approx = one_dof_twist_axis(ex, b, m.l0, m.dofs[0][3])
            out[b] = round(_vec_angle_deg(approx, m.twist_axis), 3)
    return out


def _fit_proximal_from_fist_open(bone, l0, poses, names):
    """A Proximal with no known-spread sample: fist and open share the rest
    spread, so their half-tan vectors differ only along the stretch axis.
    The spread axis is the part of the common vector orthogonal to it; its
    SIGN is fixed afterwards against the pinch partner's (same side)."""
    lo2, hi2 = limits_for(names[1])

    def ht(local):
        d = q_pos(q_mul(q_norm(local), q_inv(l0)))
        return _scale(d[:3], 1.0 / d[3])
    vf, vo = ht(poses["hand.fist"]["local"][bone]), ht(poses["hand.open"]["local"][bone])
    t_lo = math.tan(math.radians(lo2) / 2.0)
    t_hi = math.tan(math.radians(hi2) / 2.0)
    e2 = _scale(_sub(vo, vf), 1.0 / (t_hi - t_lo))
    common = _sub(vo, _scale(e2, t_hi))
    e1 = _unit(_sub(common, _scale(_unit(e2), _dot(common, _unit(e2)))))
    m = BoneModel(bone, l0, [(names[0],) + limits_for(names[0]) + (e1,),
                             (names[1], lo2, hi2, e2)],
                  "fist/open pair (spread sign by the pinch partner)")
    m.spread_sign_free = True
    m.twist_axis = _unit(_cross(e1, _unit(e2)))
    m.fit_residual_deg = max(
        q_angle_deg(poses[lab]["local"][bone],
                    m.forward({names[0]: m.inverse(poses[lab]["local"][bone])[0][names[0]],
                               names[1]: v}))
        for lab, v in (("hand.fist", -1.0), ("hand.open", 1.0)))
    return m


# --------------------------------------------------------------- diagnosis

def bind_reading(ex, models):
    """Per digit bone: the bind's muscles (unclamped), the off-axis part the
    round trip must drop, and what unity.rest actually moved (local and
    world) -- the reference offset of Q1."""
    poses = ex["poses"]
    bind, rest = poses["rest:bind.imported"], poses["unity.rest"]
    out = {}
    for b, m in models.items():
        mus, ang, off = m.inverse(tuple(bind["local"][b]))
        clamped = {k: max(-1.0, min(1.0, v)) for k, v in mus.items()}
        out[b] = {"bind_muscles": {k: round(v, 4) for k, v in mus.items()},
                  "bind_angles_deg": {k: round(v, 3) for k, v in ang.items()},
                  "bind_off_axis_deg": round(off, 3),
                  "rest_local_move_deg": round(q_angle_deg(bind["local"][b],
                                                           rest["local"][b]), 3),
                  "rest_world_move_deg": round(q_angle_deg(bind["world_rotation"][b],
                                                           rest["world_rotation"][b]), 3),
                  "roundtrip_model_error_deg": round(q_angle_deg(m.forward(clamped),
                                                                 rest["local"][b]), 4),
                  "model_fit_residual_deg": None if m.fit_residual_deg is None
                  else round(m.fit_residual_deg, 4)}
    return out


def frame_change(ex_a, ex_b, models_a, models_b):
    """Per digit bone: how far the zero-muscle rotation L0 and each dof's
    effective axis moved between two references."""
    za = ex_a["poses"]["rest_matrix:neutral.zero_muscles"]["local"]
    zb = ex_b["poses"]["rest_matrix:neutral.zero_muscles"]["local"]
    out = {}
    for b in models_a:
        if b not in models_b:
            continue
        out[b] = {"l0_moved_deg": round(q_angle_deg(za[b], zb[b]), 3),
                  "axis_moved_deg": {n: round(_vec_angle_deg(ea, eb), 3)
                                     for (n, _, _, ea), (_, _, _, eb)
                                     in zip(models_a[b].dofs, models_b[b].dofs)}}
    return out


def chain_for(ex):
    side, partner = ex["side"], ex["partner"]
    order = [side + d + j for d in ("Thumb", partner) for j in JOINTS]
    return Chain({b: ex["local_positions"][b] for b in order},
                 {b: ex["parents"][b] for b in order}, order)


def pads_for(ex):
    """The two pads in their Distal bones' frames, from the excerpt's
    pinch-poses pose."""
    side, partner = ex["side"], ex["partner"]
    pads = ex["pads"]
    tw = pads["distal_world"][side + "ThumbDistal"]
    pw = pads["distal_world"][side + partner + "Distal"]
    return pads_in_bone_frames(pads["positions"], pads["region"], pads["triangles"],
                               (tuple(tw[:3]), tuple(tw[3:])),
                               (tuple(pw[:3]), tuple(pw[3:])))


def surrogate_gap(pads, ex_run, locals_):
    """ESTIMATE of the pad gap (mm): `pads` (from `pads_for`) carried by the
    Distal bones of `ex_run`'s chain posed with `locals_` (hand frame)."""
    side, partner = ex_run["side"], ex_run["partner"]
    pos, rot = chain_for(ex_run).world(locals_)
    t, p = side + "ThumbDistal", side + partner + "Distal"
    return pad_gap_surrogate_mm(pads[0], pads[1], (pos[t], rot[t]), (pos[p], rot[p]))


def chain_locals(models, ex_run, muscles):
    return {b: models[b].forward(muscles) for b in chain_for(ex_run).order}


def pinch_muscle_names(side="Left", partner="Index"):
    return [f"{side} Thumb Spread", f"{side} Thumb 1 Stretched", f"{side} Thumb 2 Stretched",
            f"{side} Thumb 3 Stretched", f"{side} {partner} Spread",
            f"{side} {partner} 1 Stretched", f"{side} {partner} 2 Stretched",
            f"{side} {partner} 3 Stretched"]


def muscle_map(models_from, models_to, bone, muscle, values=(-1.0, -0.5, 0.0, 0.5, 1.0)):
    """Drive ONE muscle of `bone` in `models_from`'s space (its other dof at
    0), read the achieved local rotation back in `models_to`'s space: the
    joint curve of one reference expressed in the other's muscles. Returns
    rows and the least-squares line to_value = offset + scale * from_value
    for the driven muscle."""
    rows = []
    for v in values:
        local = models_from[bone].forward({muscle: v})
        mus, _, off = models_to[bone].inverse(local)
        rows.append({"from": v, "to": {k: round(x, 4) for k, x in mus.items()},
                     "off_axis_deg": round(off, 3)})
    xs = [r["from"] for r in rows]
    ys = [r["to"][muscle] for r in rows]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    scale = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return {"rows": rows, "offset": round(my - scale * mx, 4), "scale": round(scale, 4)}


def reconstruct(target_locals, models, bones):
    """The muscles (unclamped) that reproduce `target_locals` in `models`'
    space, the off-axis residual per bone, and the range verdict."""
    out = {"muscles": {}, "angles_deg": {}, "off_axis_deg": {}}
    for b in bones:
        mus, ang, off = models[b].inverse(tuple(target_locals[b]))
        out["muscles"].update(mus)
        out["angles_deg"].update(ang)
        out["off_axis_deg"][b] = off
    out["out_of_range"] = {k: v for k, v in out["muscles"].items() if abs(v) > 1.0 + 1e-6}
    out["in_range"] = not out["out_of_range"]
    return out
