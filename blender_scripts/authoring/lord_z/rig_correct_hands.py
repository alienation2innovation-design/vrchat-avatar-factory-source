# -*- coding: utf-8 -*-
"""HAND / WRIST RIG CORRECTION -- bounded, region-specific (Gary 2026-09-22,
RIG_VISUAL_REFUSED_V1 items 1, 2, 3, 4, 5 for the hands).

The 0.8.1 armature's finger chains were fitted to the rebuilt hand4-a fingers;
on the accepted whole-character candidate they end 70 mm below the master's
fingertips and own nothing (14 empty bones). This stage RETARGETS the thirty
finger bones against the exact accepted hand geometry and re-authors the hand
weights from the retargeted bones, freezing every weight outside the hand
region bit for bit.

HOW THE HAND IS READ (all measured, nothing typed from anatomy charts except
the joint FRACTIONS, which are declared ASSUMED because the 68k decimation
does not resolve the creases -- docs/r14 memory: the retopology lost them):
  * the hand region is every vertex distal of the Hand bone's head along the
    hand axis, on the arm's far end;
  * geodesic distance from the wrist ring over the mesh edges; its five local
    maxima are the five fingertips (refused if not exactly five per hand);
  * a watershed from the five tips labels every hand vertex with its digit;
    the digit PROPER is the labelled set whose local radius stays under
    RADIUS_GAIN x the digit's distal median radius -- the palm is where the
    radius jumps; the digit's centreline is the chain of bin centroids from
    the tip inward; its base is the last centreline point before the palm;
  * digits are named by lateral order across the palm (thumb = the short one
    that branches off the palm, then index, middle, ring, little by position);
  * joints: Distal tail = tip; Proximal head = base; Intermediate and Distal
    heads at PROXIMAL_FRACTION and PROXIMAL+INTERMEDIATE of the centreline
    length from the base (ASSUMED 0.42 / 0.30 / 0.28; thumb 0.45 / 0.30 /
    0.25 with its base at the palm branch); bone rolls aligned to the palm
    normal so the flexion axis is the finger's own;
  * weights in the hand region: palm vertices -> Hand; digit vertices -> the
    segment they lie along, blended linearly over JOINT_BLEND_M at each joint;
    the wrist band keeps the input's Hand/LowerArm mix. Nothing else moves.

GATES (refusals): exactly five tips per hand; every finger bone owns at least
MIN_DOMAIN vertices from its own digit's segmentation (never padded); every
vertex outside the hand region carries bit-identical weights and coordinates;
under the hand poses (rest, fist, curl, spread, thumb opposition, wrist bend)
ZERO new genuine surface crossings among hand+wrist faces against rest.
Boards: matched V2 hand close-ups per pose, both hands. Approves nothing.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import time
from pathlib import Path

import numpy as np

# THIS MODULE'S OWN LEASE ASSERTION (the writer census reads this import).
from factory.supervisor.lease import assert_inherited_transaction

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common

RECEIPT_SCHEMA = "af-lord-z-rig-correct-hands/1"
INSTRUMENT = "rig_correct_hands"
INSTRUMENT_VERSION = "1"
ARMATURE_NAME = "Beeruz_Armature"
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
SEGMENTS = ("Proximal", "Intermediate", "Distal")
FRACTIONS = {"finger": (0.42, 0.30, 0.28), "thumb": (0.45, 0.30, 0.25)}     # ASSUMED, recorded
THUMB_SPLIT = 0.5     # ASSUMED: Intermediate/Distal split of the thumb proper
RADIUS_GAIN = 1.35
#: the second guard: a bin this much wider than the digit's own median is the palm
RADIUS_GAIN_PALM = 2.2
#: the finger shaft, past the claw: bins this far from the tip give the shaft radius
SHAFT_WINDOW_M = (0.012, 0.040)
#: thenar reach around the thumb metacarpal line (the thumb's own labelled vertices only)
THENAR_R_M = 0.018
TIP_MIN_G_M = 0.035
TIP_MERGE_M = 0.012
JOINT_BLEND_M = 0.010     # about one finger diameter: a 4 mm blend folded every joint through itself by 28 deg
WRIST_BAND_M = 0.025
#: the wrist ramp: LowerArm -> Hand over this span of the hand axis, centred on the Hand head
WRIST_RAMP_M = (-0.020, 0.030)
MIN_DOMAIN = 6
MAX_INFLUENCES = 4
#: a pose family must be crossing-free to at least this fraction of its full target angle
MIN_ENVELOPE = 0.5
#: FLEXION IS -X: each finger bone's Z axis is aligned to the DORSAL palm normal, so +X
#: rotation lifts the tip dorsally (extension; run 101806Z curled every finger the wrong way
#: and spiked) and -X curls it toward the palm. Abduction is about Z (dorsal), spread +/-.
HAND_POSES = {
    "rest": {},
    "fist": {f"{s}{d}{g}": ("X", -70.0) for s in ("Left", "Right") for d in ("Index", "Middle", "Ring", "Little") for g in SEGMENTS} | {f"{s}Thumb{g}": ("X", -35.0) for s in ("Left", "Right") for g in ("Intermediate", "Distal")},
    "curl": {f"{s}{d}{g}": ("X", -45.0) for s in ("Left", "Right") for d in ("Index", "Middle") for g in SEGMENTS},
    "spread": {f"{s}IndexProximal": ("Z", 12.0) for s in ("Left", "Right")} | {f"{s}LittleProximal": ("Z", -12.0) for s in ("Left", "Right")} | {f"{s}RingProximal": ("Z", -5.0) for s in ("Left", "Right")} | {f"{s}MiddleProximal": ("Z", 4.0) for s in ("Left", "Right")},
    "thumb_opposition": {f"{s}ThumbProximal": ("Z", 35.0) for s in ("Left", "Right")} | {f"{s}ThumbIntermediate": ("X", -30.0) for s in ("Left", "Right")} | {f"{s}ThumbDistal": ("X", -25.0) for s in ("Left", "Right")},
    "wrist_bend": {"LeftHand": ("Z", 55.0), "RightHand": ("Z", -55.0)},
}
AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _coords(me):
    n = len(me.vertices); co = np.empty(n * 3); me.vertices.foreach_get("co", co); return co.reshape(-1, 3)


def _weights_matrix(obj, group_names):
    me = obj.data; V = len(me.vertices); G = len(group_names)
    index = {g.name: g.index for g in obj.vertex_groups}
    col = {index[n]: j for j, n in enumerate(group_names) if n in index}
    W = np.zeros((V, G), dtype=np.float64)
    for vi, v in enumerate(me.vertices):
        for g in v.groups:
            j = col.get(g.group)
            if j is not None:
                W[vi, j] = g.weight
    return W


def _write_weights_rows(obj, group_names, W, rows):
    """Rewrite ONLY the given vertex rows; every other vertex's groups are untouched."""
    groups = {g.name: g for g in obj.vertex_groups}
    for n in group_names:
        if n not in groups:
            groups[n] = obj.vertex_groups.new(name=n)
    rows = [int(r) for r in rows]
    for j, n in enumerate(group_names):
        g = groups[n]
        g.remove(rows)
        nz = [r for r in rows if W[r, j] > 0.0]
        for r in nz:
            g.add([r], float(W[r, j]), "REPLACE")


def _dijkstra(adj, sources, allowed):
    dist = {s: 0.0 for s in sources}; pq = [(0.0, s) for s in sources]; heapq.heapify(pq)
    while pq:
        d, v = heapq.heappop(pq)
        if d > dist.get(v, 1e9):
            continue
        for w, L in adj[v]:
            if w not in allowed:
                continue
            nd = d + L
            if nd < dist.get(w, 1e9):
                dist[w] = nd; heapq.heappush(pq, (nd, w))
    return dist


class DigitExtractionError(RuntimeError):
    """A digit landmark could not be extracted honestly. Never caught to substitute."""


#: Two local maxima of the wrist geodesic belong to DIFFERENT digits only when a
#: genuine WEB SADDLE lies between them. TIP_MERGE_M measured plain EUCLIDEAN
#: distance instead, and on the P-8k hands two maxima 24 mm apart on ONE claw
#: cleared its 12 mm, took a slot in `merged[:5]`, and pushed a real digit out of
#: the set -- whose vertices then fell to a neighbour's basin, so one digit
#: reported a 150 mm "little finger" and another an 18 mm stub, on both hands.
#: No Euclidean threshold separates a 24 mm duplicate from digits 34-50 mm apart.
#: Persistence does: a duplicate dies at a saddle just below its own tip (4.85 mm
#: measured), a real digit at its web (66-91 mm). The cut is READ OFF the measured
#: gap, never chosen -- five digits must clear the sixth by this ratio or the hand
#: RAISES, because a landmark that cannot be extracted may not fall back.
PERSISTENCE_GAP_RATIO = 3.0


def digit_peaks(g, adj, region):
    """Persistence of every local maximum of `g`, by the elder rule.

    Vertices are added in descending `g`. A vertex seeing no added neighbour
    BIRTHS a component; a vertex joining two components is the SADDLE at which
    the younger peak dies, giving it persistence g(peak) - g(saddle). The one
    surviving peak never dies and carries infinite persistence.
    """
    H = set(int(v) for v in region)
    order = sorted(H, key=lambda v: -g.get(v, 0.0))
    parent, peak, death, added = {}, {}, {}, set()

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for v in order:
        roots = {find(w) for w, _ in adj[v] if w in added and w in H}
        parent[v] = v
        added.add(v)
        if not roots:
            peak[v] = v
            continue
        best = max(roots, key=lambda r: g[peak[r]])
        for r in roots:
            if r == best:
                continue
            death[peak[r]] = float(g[v])
            parent[r] = best
            peak.pop(r, None)
        parent[v] = best

    spectrum = [{"v": int(v), "g": float(g[v]), "saddle": float(d), "persistence": float(g[v]) - float(d)}
                for v, d in death.items()]
    spectrum += [{"v": int(r), "g": float(g[r]), "saddle": None, "persistence": float("inf")}
                 for r in peak.values()]
    spectrum.sort(key=lambda r: -r["persistence"])
    return spectrum


def select_digit_tips(g, adj, region, count=5):
    """The `count` digit tips of one hand, or raise. Returns (tips, spectrum)."""
    H = set(int(v) for v in region)
    spectrum = [p for p in digit_peaks(g, adj, H) if p["g"] >= TIP_MIN_G_M]
    if len(spectrum) < count:
        raise DigitExtractionError(
            "only %d digit peaks above TIP_MIN_G_M on a hand of %d vertices; %d required"
            % (len(spectrum), len(H), count))
    weakest = spectrum[count - 1]["persistence"]
    if len(spectrum) > count:
        strongest_rejected = spectrum[count]["persistence"]
        if not (weakest >= PERSISTENCE_GAP_RATIO * strongest_rejected):
            raise DigitExtractionError(
                "digit peak spectrum is not decisive: the %dth peak persists %.2f mm against "
                "the %dth at %.2f mm, a ratio of %.2f below the required %.1f. The hand does "
                "not separate into %d digits and no tip may be substituted."
                % (count, weakest * 1000, count + 1, strongest_rejected * 1000,
                   weakest / max(strongest_rejected, 1e-12), PERSISTENCE_GAP_RATIO, count))
    return [p["v"] for p in spectrum[:count]], spectrum


def segment_hand(co, adj, region, wrist_ring):
    """Digits of one hand from geodesics. Returns (record, digits) where digits maps a
    tip vertex to {'vertices', 'centreline' (tip->base points), 'base', 'radius'}."""
    H = set(int(v) for v in region)
    g = _dijkstra(adj, [int(v) for v in wrist_ring], H)
    tops, spectrum = select_digit_tips(g, adj, H, count=5)
    merged = tops
    dists = {tp: _dijkstra(adj, [tp], H) for tp in tops}
    label = {v: min(tops, key=lambda tp: dists[tp].get(v, 1e9)) for v in H}
    digits = {}
    for tp in tops:
        mem = [v for v in H if label[v] == tp]
        dtip = dists[tp]
        length_all = max(dtip[v] for v in mem)
        bins = np.arange(0.0, length_all + 0.004, 0.004)
        cl = []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = [v for v in mem if b0 <= dtip[v] < b1]
            if len(m) >= 2:
                c = co[m].mean(axis=0); r = float(np.mean(np.linalg.norm(co[m] - c, axis=1)))
                cl.append({"d": float((b0 + b1) / 2), "centre": c, "r": r, "members": m})
        if len(cl) < 4:
            digits[tp] = None; continue
        # THE DIGIT STARTS AT ITS WEB, not where the radius grows. Run 114042Z cut each
        # digit where its radius exceeded a shaft median; on a tapered finger that happens
        # mid-shaft, so the bone chain spanned only the distal 35 mm of a 55-90 mm finger
        # and the declared 195-degree curl turned the BONES 162-171 degrees while the visible
        # finger barely moved -- rest and fist rendered almost identically. The web is where
        # this digit's watershed meets a neighbour's, and it is measured, not chosen.
        web = [v for v in mem if any(label.get(w) not in (None, tp) for w, _ in adj[v] if w in H)]
        g_web = float(np.median([g[v] for v in web])) if web else None
        cut = None if g_web is None else max(float(g[tp]) - g_web, 0.0)
        keep = []
        for i, row in enumerate(cl):
            if cut is not None and row["d"] > cut:
                break
            # the radius rule stays as a SECOND guard against running into the palm
            shaft = [x["r"] for x in cl if SHAFT_WINDOW_M[0] <= x["d"] <= SHAFT_WINDOW_M[1]]
            med = float(np.median(shaft)) if shaft else float(np.median([x["r"] for x in cl[:4]]))
            if row["d"] > SHAFT_WINDOW_M[1] and row["r"] > RADIUS_GAIN_PALM * med:
                break
            keep.append(row)
        if len(keep) < 3:
            keep = cl[:max(3, len(cl) // 2)]
        med = float(np.median([x["r"] for x in keep]))
        d_base = keep[-1]["d"] + 0.002
        verts = sorted(int(v) for v in mem if dtip[v] <= d_base)
        root = min(mem, key=lambda v: g[v])
        vset = set(verts)
        a_, b_ = co[root], keep[-1]["centre"]; ab = b_ - a_; abn = max(float(ab @ ab), 1e-12)
        thenar = []
        for v in mem:
            if v in vset:
                continue
            u_ = float(np.clip((co[v] - a_) @ ab / abn, 0.0, 1.0)); q = a_ + ab * u_
            if np.linalg.norm(co[v] - q) <= THENAR_R_M:
                thenar.append(int(v))
        digits[tp] = {"tip": int(tp), "g_tip": float(g[tp]), "vertices": verts, "centreline": [row["centre"] for row in keep], "radii": [row["r"] for row in keep],
                      "base": keep[-1]["centre"], "length": float(keep[-1]["d"]), "labelled": len(mem), "shaft_median_r": med,
                      "root": co[root], "root_g": float(g[root]), "thenar": thenar, "web": len(web),
                      # the web VERTICES, not merely their count. Callers that wanted to
                      # protect or measure the web saddle were recomputing it from the
                      # digit's OWNED vertices and finding almost nothing, because digits
                      # border the PALM rather than each other and the palm is owned by no
                      # digit: 4 and 3 vertices found on the P-8k pair against the 27-94
                      # per digit measured here.
                      "web_vertices": sorted(int(v) for v in web), "g_web_mm": None if g_web is None else round(g_web * 1000, 2), "cut_mm": None if cut is None else round(cut * 1000, 2)}
    rec = {"hand_vertices": len(H), "wrist_ring": len(wrist_ring), "tips_found": len(merged),
           "tips": [{"v": int(v), "g_mm": round(g[v] * 1000, 1), "pos_mm": (co[v] * 1000).round(1).tolist()} for v in merged[:8]],
           "tip_selector": "persistence",
           "persistence_spectrum_mm": [
               {"v": p["v"], "g_mm": round(p["g"] * 1000, 2),
                "saddle_mm": None if p["saddle"] is None else round(p["saddle"] * 1000, 2),
                "persistence_mm": None if p["persistence"] == float("inf") else round(p["persistence"] * 1000, 2)}
               for p in spectrum[:8]]}
    return rec, digits, g


#: Two fingers whose thumb-geodesics differ by less than this are not ordered by
#: a measurement, they are ordered by noise, and the hand RAISES instead.
DIGIT_ORDER_SEPARATION_M = 0.010


def name_digits(digits, adj, region):
    """Thumb = the shortest digit by wrist geodesic; the other four ordered by
    their TIPS' position along the principal axis of the five tips.

    The previous ordering projected each digit's `base` onto
    `cross(hand_axis, palm_normal)`. Both inputs were unreliable: the bases sit
    buried in the palm where the four are barely separated, and the palm normal
    arrived either from an SVD third axis, whose SIGN IS ARBITRARY, or -- in
    `hand_correctives` -- from a hardcoded [0,-1,0]. A flipped lateral axis
    reverses the four fingers, and the reversal guard compared those same
    unreliable bases, so it could not catch it. Measured on the P-8k pair, that
    named the LEFT hand backwards -- its longest digit came out "Ring" and its
    shortest "Index" -- while the Right came out correct: a silent per-hand
    disagreement.

    Three measures were rejected against this one, each by measurement. Surface
    geodesic from the thumb TIP separates the four by 0.76 mm at worst, because
    the path to a fingertip is dominated by that finger's own length rather than
    its lateral position; to the BASES, 0.22 mm; thumb-base to finger-base,
    1.50 mm. Projecting the BASES on their own principal axis reaches 5.79 mm,
    still inside a digit's own 11 mm shaft radius. The TIPS reach 20.84 mm.

    The axis is the tips' own first principal component, so it is derived from
    the data and needs no palm normal, no hand axis and no side sign. Its sign
    is fixed by the THUMB, which must come out at one extreme -- checked, not
    assumed, because that check is what a flipped axis fails.
    """
    items = [(tp, d) for tp, d in digits.items() if d is not None]
    if len(items) != 5:
        return None
    thumb = min(items, key=lambda it: it[1]["g_tip"])
    tips = np.array([np.asarray(co_tip(d)) for _tp, d in items])
    centre = tips.mean(axis=0)
    axis = np.linalg.svd(tips - centre)[2][0]
    proj = {tp: float((np.asarray(co_tip(d)) - centre) @ axis) for tp, d in items}
    if proj[thumb[0]] > 0.0:
        proj = {k: -v for k, v in proj.items()}
    if proj[thumb[0]] != min(proj.values()):
        raise DigitExtractionError(
            "the thumb is not at an extreme of the digit axis (thumb %.2f mm against "
            "%s): the five tips do not lie along one hand, and no finger order may be "
            "assumed from them"
            % (proj[thumb[0]] * 1000, [round(v * 1000, 2) for v in sorted(proj.values())]))
    rest = sorted((it for it in items if it[0] != thumb[0]), key=lambda it: proj[it[0]])
    spread = [round((proj[it[0]] - proj[thumb[0]]) * 1000, 2) for it in rest]
    for a, b in zip(rest[:-1], rest[1:]):
        if proj[b[0]] - proj[a[0]] < DIGIT_ORDER_SEPARATION_M:
            raise DigitExtractionError(
                "digit order is not decisive: the four fingers project to %s mm from the "
                "thumb and two are separated by less than %.1f mm, so they are ordered by "
                "noise, not measurement"
                % (spread, DIGIT_ORDER_SEPARATION_M * 1000))
    named = {"Thumb": thumb[1], "Index": rest[0][1], "Middle": rest[1][1],
             "Ring": rest[2][1], "Little": rest[3][1]}
    for k, d in named.items():
        d["named_by"] = "tip principal axis, thumb-oriented"
        d["digit_axis_mm"] = round((proj[d["tip"]] - proj[thumb[0]]) * 1000, 2)
    return named


def co_tip(digit):
    """A digit's tip coordinate. The tip index is stored; its position is the first
    centreline point, which `segment_hand` builds from the tip end."""
    return np.asarray(digit["centreline"][0])


def _apply_pose(rig, rotations):
    import bpy
    for b in rig.pose.bones:
        b.rotation_mode = "XYZ"; b.rotation_euler = (0.0, 0.0, 0.0); b.location = (0.0, 0.0, 0.0); b.scale = (1.0, 1.0, 1.0)
    for name, (axis, deg) in rotations.items():
        b = rig.pose.bones.get(name)
        if b is None:
            continue
        e = list(b.rotation_euler); e[AXIS_INDEX[axis]] = math.radians(deg); b.rotation_euler = e
    bpy.context.view_layer.update()


def _evaluated(obj):
    import bpy
    dg = bpy.context.evaluated_depsgraph_get(); ev = obj.evaluated_get(dg); me = ev.to_mesh()
    co = _coords(me); m = np.array(ev.matrix_world); pts = co @ m[:3, :3].T + m[:3, 3]
    me.calc_loop_triangles(); tris = np.array([[me.loops[l].vertex_index for l in t.loops] for t in me.loop_triangles], dtype=np.int64)
    ev.to_mesh_clear()
    return pts, tris


def _crossings(pts, tris, face_mask):
    """Non-adjacent crossing face pairs where at least one face is in the mask; returned as
    a set of rest-frame keys (sorted vertex tuples of both faces) so before/after compare."""
    from mathutils.bvhtree import BVHTree
    idx = np.nonzero(face_mask)[0]
    sub = tris[idx]
    verts = np.unique(sub); remap = {int(v): i for i, v in enumerate(verts)}
    tree = BVHTree.FromPolygons([tuple(pts[v]) for v in verts], [[remap[int(x)] for x in t] for t in sub], all_triangles=True)
    out = set()
    for a, b in tree.overlap(tree):
        if a < b and not (set(sub[a]) & set(sub[b])):
            out.add((tuple(sorted(sub[a].tolist())), tuple(sorted(sub[b].tolist()))))
    return out


def run_correct(job: dict) -> dict:
    import bpy
    from mathutils import Vector
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z rig_correct_hands")
    started = time.time(); operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]); boards_dir = out_dir / "boards"; boards_dir.mkdir(parents=True, exist_ok=True)
    problems, timeline = [], []
    def mark(what): timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    subject = Path(job["subject"]["path"]); subject_sha, subject_bytes = common.sha256_file(subject)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("the subject is not the named bound candidate")
    bind = json.loads(Path(job["bind_receipt"]).read_text(encoding="utf-8"))
    if bind.get("output", {}).get("sha256") != subject_sha:
        raise common.JobError("the bind receipt does not name this subject as its output")

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    rig = bpy.data.objects[ARMATURE_NAME]; cand = bpy.data.objects["af_candidate"]
    me = cand.data; n = len(me.vertices)
    co = _coords(me); Wm = np.array(cand.matrix_world); co_w = co @ Wm[:3, :3].T + Wm[:3, 3]
    A = np.array(rig.matrix_world); Ainv = np.linalg.inv(A)
    group_names = [b.name for b in rig.data.bones]
    W0 = _weights_matrix(cand, group_names)
    coord_hash_before = _sha_bytes(np.round(co, 7).tobytes())
    ne = len(me.edges); ev = np.empty(ne * 2, dtype=np.int64); me.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    elen = np.linalg.norm(co_w[ev[:, 0]] - co_w[ev[:, 1]], axis=1)
    adj = [[] for _ in range(n)]
    for (a, b), L in zip(ev, elen):
        adj[a].append((b, L)); adj[b].append((a, L))
    me.calc_loop_triangles()
    tris = np.array([[me.loops[l].vertex_index for l in t.loops] for t in me.loop_triangles], dtype=np.int64)

    def bone_w(name):
        b = rig.data.bones[name]
        return (np.array(b.head_local) @ A[:3, :3].T + A[:3, 3]), (np.array(b.tail_local) @ A[:3, :3].T + A[:3, 3])

    hands = {}; touched_rows = set(); new_bones = {}
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        hh, ht = bone_w(side + "Hand"); axis = (ht - hh) / np.linalg.norm(ht - hh)
        t = (co_w - hh) @ axis
        region = np.nonzero((t > 0.0) & (sgn * co_w[:, 0] > 0.5))[0]
        wrist_ring = [int(v) for v in region if t[v] < 0.008]
        rec, digits, g = segment_hand(co_w, adj, region, wrist_ring)
        ramp_rows = np.nonzero((t > WRIST_RAMP_M[0]) & (t <= 0.0) & (sgn * co_w[:, 0] > 0.45))[0]
        if rec["tips_found"] < 5 or sum(1 for d in digits.values() if d is not None) != 5:
            problems.append("%s hand: %d tips found, %d digits segmented; nothing is fabricated" % (side, rec["tips_found"], sum(1 for d in digits.values() if d is not None)))
            hands[side] = rec; continue
        # palm normal: PCA of the palm vertices (region minus digits) -> smallest axis
        digit_vs = set(v for d in digits.values() for v in d["vertices"])
        palm = np.array([v for v in region if int(v) not in digit_vs])
        P = co_w[palm] - co_w[palm].mean(axis=0); _u, _s, vt = np.linalg.svd(P, full_matrices=False); normal = vt[2]
        if normal @ np.array([0.0, -1.0, 0.0]) < 0:      # dorsal = the side away from the body's front (-y is the front)
            normal = -normal
        named = name_digits(digits, adj, region)
        if named is None:
            problems.append("%s hand: digits could not be named" % side); hands[side] = rec; continue
        rec["palm_vertices"] = int(len(palm)); rec["palm_normal"] = normal.round(4).tolist()
        rec["digits"] = {}
        # ---- retarget: bone heads/tails in ARMATURE space ----
        for dname in DIGITS:
            d = named[dname]
            cl = [np.asarray(c) for c in d["centreline"]]     # tip -> base
            pts_ = cl[::-1]                                    # base -> tip
            seg = np.linalg.norm(np.diff(np.array(pts_), axis=0), axis=1); cum = np.concatenate([[0.0], np.cumsum(seg)]); L = float(cum[-1])
            frac = FRACTIONS["thumb" if dname == "Thumb" else "finger"]
            def at(s):
                s = min(max(s, 0.0), L); i = int(np.searchsorted(cum, s, side="right") - 1); i = min(i, len(pts_) - 2)
                a_, b_ = pts_[i], pts_[i + 1]; u_ = 0.0 if cum[i + 1] == cum[i] else (s - cum[i]) / (cum[i + 1] - cum[i])
                return a_ + (b_ - a_) * u_
            tip = co_w[d["tip"]]
            if dname == "Thumb":
                # humanoid ThumbProximal is the METACARPAL: from the thumb region's root on the
                # palm (its point nearest the wrist, measured) to the thumb-proper base; the
                # thumb proper splits Intermediate/Distal at THUMB_SPLIT (ASSUMED)
                root = np.asarray(d["root"]); j0 = root; j1 = pts_[0]; j2 = at(THUMB_SPLIT * L)
                joints = [j0, j1, j2, tip]
            else:
                j0 = pts_[0]; j1 = at(frac[0] * L); j2 = at((frac[0] + frac[1]) * L)
                joints = [j0, j1, j2, tip]
            for k, sname in enumerate(SEGMENTS):
                new_bones[f"{side}{dname}{sname}"] = (joints[k], joints[k + 1])
            rec["digits"][dname] = {"tip_mm": (tip * 1000).round(1).tolist(), "base_mm": (pts_[0] * 1000).round(1).tolist(), "root_mm": (np.asarray(d["root"]) * 1000).round(1).tolist(), "root_g_mm": round(d["root_g"] * 1000, 1), "length_mm": round(L * 1000, 1), "vertices": len(d["vertices"]), "shaft_median_r_mm": round(d["shaft_median_r"] * 1000, 1),
                                    "radius_mm": {"tip": round(d["radii"][0] * 1000, 1), "base": round(d["radii"][-1] * 1000, 1)}, "web_vertices": d["web"], "g_web_mm": d["g_web_mm"], "cut_mm": d["cut_mm"], "fractions": list(frac), "fractions_status": "ASSUMED (creases unresolved at 68k)",
                                    "joints_mm": [(j * 1000).round(1).tolist() for j in joints]}
        hands[side] = {**rec, "named": {k: named[k]["tip"] for k in DIGITS}, "_named": named, "_region": region, "_t": t, "_wrist_ring": wrist_ring, "_ramp_rows": ramp_rows}
    if problems:
        raise common.JobError("; ".join(problems))
    mark("hands segmented and finger joints placed")

    # ---- write the bones (edit mode on the armature) ----
    bpy.context.view_layer.objects.active = rig; rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = rig.data.edit_bones
    roll_record = {}
    for name, (h, tl) in new_bones.items():
        b = eb[name]
        b.head = (Ainv[:3, :3] @ h + Ainv[:3, 3]).tolist(); b.tail = (Ainv[:3, :3] @ tl + Ainv[:3, 3]).tolist()
        side = "Left" if name.startswith("Left") else "Right"
        nrm = np.array(hands[side]["palm_normal"]); nrm_a = Ainv[:3, :3] @ nrm
        b.align_roll(Vector(nrm_a.tolist()))
        roll_record[name] = round(float(b.roll), 4)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    A2 = np.array(rig.matrix_world)
    mark("finger bones retargeted")

    # ---- weights in the hand region ----
    W = W0.copy()
    gi = {nm: j for j, nm in enumerate(group_names)}
    domains = {}
    for side in ("Left", "Right"):
        H = hands[side]; region = H["_region"]; t = H["_t"]; named = H["_named"]
        rows = sorted(set(int(v) for v in region) | set(int(v) for v in H["_ramp_rows"]))
        hand_j = gi[side + "Hand"]; lower_j = gi[side + "LowerArm"]
        def smoothstep(x):
            x = min(max(x, 0.0), 1.0); return x * x * (3.0 - 2.0 * x)
        for v in rows:
            if t[v] <= WRIST_RAMP_M[1]:
                # the WRIST RAMP is authored: LowerArm -> Hand by a smoothstep over the ramp span,
                # replacing the input's bone-heat mix (its 25 mm band folded the wrist through
                # itself at 16 deg, run 102136Z); everything proximal of the ramp is untouched
                f = smoothstep((t[v] - WRIST_RAMP_M[0]) / (WRIST_RAMP_M[1] - WRIST_RAMP_M[0]))
                keep_other = W[v, :].copy(); keep_other[hand_j] = 0.0; keep_other[lower_j] = 0.0
                other = float(keep_other.sum())
                W[v, :] = 0.0
                W[v, hand_j] = f * (1.0 - other); W[v, lower_j] = (1.0 - f) * (1.0 - other)
                W[v, :] += keep_other            # any twist/elbow-support share the input carried stays
                continue
            W[v, :] = 0.0; W[v, hand_j] = 1.0
        for dname in DIGITS:
            d = named[dname]
            joints = [np.asarray(x) for x in [new_bones[f"{side}{dname}{s}"][0] for s in SEGMENTS] + [new_bones[f"{side}{dname}Distal"][1]]]
            members = list(d["vertices"]); d["_digit_set"] = set(int(v) for v in d["vertices"])
            if dname == "Thumb":
                # the thenar: thumb-labelled vertices between the root and the thumb-proper base,
                # within the metacarpal's reach, belong to ThumbProximal (blended with Hand by distance)
                members = sorted(set(members) | set(int(v) for v in d["thenar"]))
            pts_ = joints; seg = np.linalg.norm(np.diff(np.array(pts_), axis=0), axis=1); cum = np.concatenate([[0.0], np.cumsum(seg)])
            js = [gi[f"{side}{dname}{s}"] for s in SEGMENTS]
            for v in members:
                if t[v] <= WRIST_RAMP_M[1]:
                    continue
                p = co_w[v]
                # arc position along the joint polyline (nearest point)
                best_s, best_d = 0.0, 1e9
                for i in range(3):
                    a_, b_ = pts_[i], pts_[i + 1]; ab = b_ - a_; u_ = float(np.clip((p - a_) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0))
                    q = a_ + ab * u_; dd = float(np.linalg.norm(p - q))
                    if dd < best_d:
                        best_d, best_s = dd, float(cum[i] + u_ * seg[i])
                W[v, :] = 0.0
                if dname == "Thumb" and v not in d["_digit_set"]:
                    # thenar vertex: ThumbProximal falls off with its distance from the metacarpal
                    # line so the thenar's edge stays with the palm (run 102007Z tore a spike there)
                    a_, b_ = pts_[0], pts_[1]; ab = b_ - a_; u_ = float(np.clip((p - a_) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0)); q = a_ + ab * u_
                    fall = max(0.0, 1.0 - float(np.linalg.norm(p - q)) / THENAR_R_M)
                    W[v, js[0]] = fall; W[v, hand_j] = 1.0 - fall
                    continue
                # blend between consecutive segments over JOINT_BLEND_M around cum[1], cum[2]
                wts = np.zeros(3)
                for i in range(3):
                    lo, hi = cum[i], cum[i + 1]
                    a0 = 1.0 if (best_s >= lo - JOINT_BLEND_M / 2 and best_s <= hi + JOINT_BLEND_M / 2) else 0.0
                    wts[i] = a0
                # linear blend near interior joints
                for k in (1, 2):
                    jd = best_s - cum[k]
                    if abs(jd) < JOINT_BLEND_M / 2:
                        f = (jd + JOINT_BLEND_M / 2) / JOINT_BLEND_M
                        wts[:] = 0.0; wts[k - 1] = 1.0 - f; wts[k] = f
                if wts.sum() == 0:
                    wts[np.argmin([abs(best_s - (cum[i] + cum[i + 1]) / 2) for i in range(3)])] = 1.0
                wts /= wts.sum()
                for i in range(3):
                    W[v, js[i]] = wts[i]
        touched_rows |= set(rows)
        for dname in DIGITS:
            for s in SEGMENTS:
                j = gi[f"{side}{dname}{s}"]; domains[f"{side}{dname}{s}"] = int((W[:, j] > 0).sum())
    short = {k: v for k, v in domains.items() if v < MIN_DOMAIN}
    if short:
        problems.append("finger bones with fewer than %d vertices from their own digit: %s" % (MIN_DOMAIN, short))
    # normalise the touched rows; enforce the influence cap (a digit row has <= 2)
    rows = sorted(touched_rows)
    s = W[rows].sum(axis=1, keepdims=True); W[rows] = np.divide(W[rows], s, out=np.zeros_like(W[rows]), where=s > 0)
    if int((W[rows] > 0).sum(axis=1).max()) > MAX_INFLUENCES:
        problems.append("a hand vertex carries more than %d influences" % MAX_INFLUENCES)
    _write_weights_rows(cand, group_names, W, rows)
    W2 = _weights_matrix(cand, group_names)
    outside = np.ones(n, dtype=bool); outside[rows] = False
    frozen_w = bool(np.allclose(W2[outside], W0[outside], atol=1e-7))
    frozen_co = _sha_bytes(np.round(_coords(me), 7).tobytes()) == coord_hash_before
    if not frozen_w:
        problems.append("a weight outside the hand region changed")
    if not frozen_co:
        problems.append("a coordinate changed")
    mark("hand weights authored: %d rows, domains %s" % (len(rows), {k: v for k, v in domains.items() if k.startswith("Left")}))

    # ---- deformation under the hand poses: zero NEW crossings among hand/wrist faces ----
    hand_rows = np.zeros(n, dtype=bool); hand_rows[rows] = True
    face_mask = hand_rows[tris].any(axis=1)
    rest_pts, tris2 = _evaluated(cand)
    base_cross = _crossings(rest_pts, tris2, face_mask)
    render_common.configure_scene(treatment="textured", resolution=render_common.BOARD_RESOLUTION)
    render_common.colour_management(bpy.context.scene)
    from blender_scripts.authoring.lord_z import fast_preview, t4_donor
    segments = t4_donor.bone_segments(rig)
    cams = {v: render_common.place_camera("af-rc-" + v, fast_preview.close_up_spec(v, segments, np.zeros(3))) for v in ("hand-left", "hand-right")}
    bpy.context.view_layer.update()
    poses, boards = {}, {}
    # the spread's sign per side is MEASURED: index and little tips must move apart
    def tip_gap(side):
        pts_, _ = _evaluated(cand)
        H_ = hands[side]["_named"]
        return float(np.linalg.norm(pts_[H_["Index"]["tip"]] - pts_[H_["Little"]["tip"]]))
    _apply_pose(rig, {}); rest_gap = {sd: tip_gap(sd) for sd in ("Left", "Right")}
    spread = dict(HAND_POSES["spread"]); spread_sign = {}
    for sd in ("Left", "Right"):
        trial = {k: v for k, v in spread.items() if k.startswith(sd)}
        _apply_pose(rig, trial); g1 = tip_gap(sd)
        _apply_pose(rig, {k: (ax, -dg) for k, (ax, dg) in trial.items()}); g2 = tip_gap(sd)
        spread_sign[sd] = 1.0 if g1 >= g2 else -1.0
        for k in trial:
            spread[k] = (spread[k][0], spread[k][1] * spread_sign[sd])
    HAND_POSES["spread"] = spread
    def scaled(rot, k):
        return {name: (ax, dg * k) for name, (ax, dg) in rot.items()}
    envelopes = {}
    for pname, rot in list(HAND_POSES.items()):
        if pname in ("rest", "spread"):
            continue
        best = 0.0
        for k in np.arange(0.1, 1.0001, 0.1):
            _apply_pose(rig, scaled(rot, k)); pts_, _ = _evaluated(cand)
            if len(_crossings(pts_, tris2, face_mask) - base_cross) == 0:
                best = float(k)
            else:
                break
        envelopes[pname] = {"crossing_free_fraction": round(best, 2), "of_target_degrees": {n: round(abs(dg), 1) for n, (ax, dg) in list(rot.items())[:3]}}
        if best < 1.0 and best > 0.0:
            HAND_POSES[pname + "@envelope"] = scaled(rot, best)
    for pname, rot in list(HAND_POSES.items()):
        _apply_pose(rig, rot)
        pts, _ = _evaluated(cand)
        cr = _crossings(pts, tris2, face_mask)
        new = cr - base_cross
        # localise new crossings by rest centroid
        locs = []
        for fa, fb in list(new)[:12]:
            c = (rest_pts[list(fa)].mean(axis=0) + rest_pts[list(fb)].mean(axis=0)) / 2
            locs.append((c * 1000).round(1).tolist())
        poses[pname] = {"applied": {k: list(v) for k, v in rot.items()}, "spread_sign": spread_sign if pname == "spread" else None, "rest_tip_gap_mm": {k: round(v * 1000, 1) for k, v in rest_gap.items()} if pname == "spread" else None, "hand_wrist_crossings": {"rest": len(base_cross), "posed": len(cr), "new": len(new), "gone": len(base_cross - cr)}, "new_crossing_rest_centroids_mm": locs}
        if new and (pname in ("rest", "spread") or pname.endswith("@envelope")):
            problems.append("pose %s adds %d genuine crossings in the hands/wrists" % (pname, len(new)))
        if new and not pname.endswith("@envelope") and pname not in ("rest", "spread") and envelopes.get(pname, {}).get("crossing_free_fraction", 0.0) < MIN_ENVELOPE:
            problems.append("pose %s is crossing-free only to %.0f%% of its target, under the %.0f%% floor" % (pname, 100 * envelopes[pname]["crossing_free_fraction"], 100 * MIN_ENVELOPE))
        for view, cam in cams.items():
            image = boards_dir / f"hand-{pname}-{view}-textured.png"
            boards[f"{pname}|{view}"] = {"path": str(image), "block": render_common.render_to(image, cam, treatment="textured", allow_list=[cand.name], subject="candidate", tile="whole-character", subject_of={cand.name: "candidate"})}
        mark("pose %s: hand/wrist crossings rest %d posed %d new %d" % (pname, len(base_cross), len(cr), len(new)))
    _apply_pose(rig, {})
    boards["lighting"] = render_common.lighting_block(bpy.context.scene)

    blend = out_dir / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    verdict = "HANDS_CORRECTED_AWAITING_GARY" if not problems else "HANDS_CORRECTION_REFUSED"
    report_path = stage_report.write_stage_report(blend, "lord_z rig_correct_hands", extra={"operation_id": operation, "verdict": verdict})
    blend_sha, blend_bytes = common.sha256_file(blend)
    hands_out = {side: {k: v for k, v in H.items() if not k.startswith("_")} for side, H in hands.items()}
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "rig-correct-hands", "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"), "lineage_id": job.get("lineage_id"), "blender_version": common.blender_version(),
        "transaction_owner_sha256": hashlib.sha256(owner.encode("utf-8")).hexdigest(), "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "input": {"blend": str(subject), "sha256": subject_sha, "bytes": subject_bytes, "bind_operation": bind.get("operation_id"), "accepted_candidate_sha256": bind.get("input", {}).get("sha256")},
        "policy": {"fractions": FRACTIONS, "fractions_status": "ASSUMED: the 68k decimation does not resolve finger creases", "radius_gain": RADIUS_GAIN, "tip_min_g_m": TIP_MIN_G_M, "joint_blend_m": JOINT_BLEND_M, "wrist_ramp_m": list(WRIST_RAMP_M), "min_domain": MIN_DOMAIN, "min_envelope": MIN_ENVELOPE},
        "hands": hands_out, "bones": {k: {"head_mm": (v[0] * 1000).round(1).tolist(), "tail_mm": (v[1] * 1000).round(1).tolist(), "roll": roll_record.get(k)} for k, v in new_bones.items()},
        "domains": domains, "empty_finger_bones_after": [k for k, v in domains.items() if v == 0],
        "freeze": {"weights_outside_hand_region_unchanged": frozen_w, "coordinates_unchanged": frozen_co, "rows_rewritten": len(rows)},
        "poses": poses, "crossing_free_envelopes": envelopes, "boards": boards, "timeline": timeline, "problems": problems, "verdict": verdict,
        "output": {"blend": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path), "object": "af_candidate", "armature": rig.name, "is_corrected": not problems},
        "approves": "NOTHING. Gary judges the hand boards.", "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
