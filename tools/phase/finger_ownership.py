"""Which finger does each finger-end vertex sit ON, and which finger's bone carries it?  (numpy / pure Python core; a thin Blender wrapper at the bottom.)

    blender -b --factory-startup --python tools/phase/finger_ownership.py -- <out.json> <blend> [<blend> ...]

WHY (lord-z, 2026-11-05, dr-0450): in a left-hand peace sign a 4 mm edge stretched to 127 mm on the imported renderers.  The first reading ("faces bridge two fingers") was wrong.  Cutting the hand at the finger roots leaves FIVE
separate pieces in every candidate of the line -- no face joins two fingers above the roots -- but since z2a some vertices of one finger's surface are weighted wholly to the NEXT finger's bone: `hand_weights.apply` gives a hand
vertex to the digit whose bone chain is nearest in space, and where fingers touch, the neighbour's chain can be the nearer one.  Such a vertex flies with the wrong finger whenever the two fingers part.

The test is topological, so a few mislabelled vertices cannot hide or fake it: keep only vertices labelled Intermediate or Distal, split what remains into connected pieces (one per finger end on a healthy hand), take each piece's
majority digit as the finger it IS, and report every vertex in the piece that some other digit's bone carries.  A piece holding two digits in bulk (fingers really joined by faces) is reported separately as `joined_pieces`."""
from __future__ import annotations

DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
PHALANGES = ("Proximal", "Intermediate", "Distal")


def label(bone_name):
    """(side, digit, phalanx) for a finger bone name such as 'LeftIndexIntermediate'; (side, 'Palm', 'Palm') for '<side>Hand'; else None."""
    side = "Left" if bone_name.startswith("Left") else ("Right" if bone_name.startswith("Right") else None)
    d = next((x for x in DIGITS if x in bone_name), None)
    p = next((x for x in PHALANGES if x in bone_name), None)
    if side and d and p:
        return side, d, p
    if side and bone_name.endswith("Hand"):
        return side, "Palm", "Palm"
    return None


def census(labels, edges, min_piece=12, joined_fraction=0.25):
    """labels: per vertex None or (side, digit, phalanx) of its DOMINANT bone; edges: iterable of (a, b) vertex index pairs.  Returns {side: {...}}."""
    out = {}
    for side in ("Left", "Right"):
        tip = [l is not None and l[0] == side and l[2] in ("Intermediate", "Distal") for l in labels]
        if not any(tip):
            continue
        par = {i: i for i, t in enumerate(tip) if t}

        def find(a):
            while par[a] != a:
                par[a] = par[par[a]]
                a = par[a]
            return a
        for a, b in edges:
            a, b = int(a), int(b)
            if a in par and b in par:
                ra, rb = find(a), find(b)
                if ra != rb:
                    par[ra] = rb
        comps = {}
        for i in par:
            comps.setdefault(find(i), []).append(i)
        pieces, wrong, joined = [], [], 0
        for c in sorted(comps.values(), key=len, reverse=True):
            if len(c) < min_piece:
                continue
            cnt = {}
            for i in c:
                cnt[labels[i][1]] = cnt.get(labels[i][1], 0) + 1
            major = max(cnt, key=cnt.get)
            second = max((n for d, n in cnt.items() if d != major), default=0)
            is_joined = second >= joined_fraction * len(c)
            joined += is_joined
            foreign = sorted(i for i in c if labels[i][1] != major)
            if not is_joined:
                wrong += foreign
            pieces.append({"vertices": len(c), "finger": major, "digits": dict(sorted(cnt.items())), "joined": bool(is_joined), "wrong_finger_vertices": [] if is_joined else foreign,
                           "wrong_finger_labels": sorted({labels[i][1] + labels[i][2] for i in foreign}) if not is_joined else []})
        out[side] = {"finger_end_vertices": sum(tip), "pieces": pieces, "piece_count": len(pieces), "joined_pieces": int(joined), "wrong_finger_vertex_count": len(wrong), "wrong_finger_vertices": wrong}
    return out


# =========================================================================== independently established digit membership (audit 2026-11-05)
# The census above names each piece by the MAJORITY of its own weight labels, so it sees a few stray vertices but not a whole finger handed to its neighbour (five pieces, nothing "wrong") or to the palm
# (the finger drops out of the inspection).  Expected ownership must not come from the weights under test.  establish_membership() derives it from the rest GEOMETRY and the mesh CONNECTIVITY alone:
#   1. the cut: a hand vertex is a finger END when it lies beyond the middle joint of the bone chain it lies along (the nearest chain is used only for this "how far up a finger" question, never for "whose");
#   2. the finger ends fall into connected pieces; a hand has exactly five;
#   3. each piece is one digit: the one-to-one assignment of pieces to bone chains with the smallest total distance, accepted only when every piece is clearly nearer its own chain than any other;
#   4. each digit then grows back along the mesh to its knuckle; a vertex two digits reach together is WEB and belongs to neither.
# It REFUSES (MembershipRefused) rather than guess: not five pieces, a piece that cannot be told apart, a digit with no root.  A vertex it cannot place is returned as "undetermined", never labelled.
import numpy as _np


class MembershipRefused(Exception):
    """Digit membership could not be established with certainty; nothing is labelled by a guess."""


def _adjacency(edges, ids):
    pos = {int(v): i for i, v in enumerate(ids)}
    nb = [[] for _ in ids]
    for a, b in edges:
        a, b = int(a), int(b)
        if a in pos and b in pos:
            nb[pos[a]].append(pos[b])
            nb[pos[b]].append(pos[a])
    return nb


def edges_of_faces(F):
    out = set()
    for f in F:
        f = [int(x) for x in f]
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            out.add((a, b) if a < b else (b, a))
    return sorted(out)


def _section_cost(X, members, arc_k, chain, polyline_project, bin_m=0.006, min_ring=4):
    """How far a bone chain runs from the CENTRE of a finger piece: the piece is cut into rings along the chain and the median distance of the ring centroids to the chain is returned (surface distance would
    measure the finger's thickness, not whose finger it is)."""
    members = _np.asarray(members)
    bins = _np.floor(arc_k[members] / bin_m).astype(int)
    cs = [X[members[bins == b]].mean(axis=0) for b in _np.unique(bins) if (bins == b).sum() >= min_ring]
    if not cs:
        return float("inf")
    d, _, _ = polyline_project(_np.array(cs), chain)
    return float(_np.median(d))


def establish_membership(V, edges, bone_ends, side, hand_vertices, *, min_piece=12, alt_ratio=1.5, max_axis_dist=0.03, min_separation=0.005, root_margin=0.6, max_root_dist=0.04, min_root=3):
    """Digit membership of one hand from rest positions `V`, mesh `edges`, the bones' (head, tail) ends and the hand's vertex ids.
    Returns {"side", "vertices": [ids], "digit": [per vertex: a digit name | "Palm" | "Web" | "Undetermined"], "zone": [per vertex: "end" | "root" | "palm" | "web" | "undetermined" | "loose"],
             "pieces": {digit: n}, "roots": {digit: n}, "certainty": {...}, "undetermined": [ids], "loose": [ids of vertices with no edge]}.
    Raises MembershipRefused when the hand does not show five clearly separate digits with their roots.  The three certainty tests are independent of each other and of the weights:
      * the best one-to-one assignment of pieces to bone chains must beat every other assignment by `alt_ratio` in total centre-to-chain distance;
      * every piece's centre must lie within `max_axis_dist` of its own chain;
      * along the knuckle row the four fingers' pieces must stand in the order Index, Middle, Ring, Little, at least `min_separation` apart."""
    from tools.phase.hand_weights import SLOTS, chain_points, polyline_project
    ids = _np.asarray(sorted(int(v) for v in hand_vertices), _np.int64)
    if not len(ids):
        raise MembershipRefused("%s hand: no vertices" % side)
    X = _np.asarray(V, float)[ids]
    dist = _np.zeros((len(ids), 5))
    arc = _np.zeros((len(ids), 5))
    cums, chains = [], []
    for k, slot in enumerate(SLOTS):
        try:
            ch = chain_points(bone_ends, side, slot)
        except KeyError as exc:
            raise MembershipRefused("%s hand: bone %s is missing, so the %s chain cannot be placed" % (side, exc, slot)) from exc
        dist[:, k], arc[:, k], cum = polyline_project(X, ch)
        cums.append(cum)
        chains.append(ch)
    along = dist.argmin(axis=1)                                   # which chain a vertex lies ALONG: used only to measure how far up a finger it is
    row = _np.arange(len(ids))
    end = arc[row, along] >= _np.array([cums[k][1] for k in along])
    nb = _adjacency(edges, ids)
    comp = _np.full(len(ids), -1, _np.int64)
    pieces = []
    for s in _np.nonzero(end)[0]:
        if comp[s] >= 0:
            continue
        stack, members = [int(s)], []
        comp[s] = len(pieces)
        while stack:
            a = stack.pop()
            members.append(a)
            for b in nb[a]:
                if end[b] and comp[b] < 0:
                    comp[b] = len(pieces)
                    stack.append(b)
        pieces.append(members)
    big = [p for p in pieces if len(p) >= min_piece]
    small = [i for p in pieces if len(p) < min_piece for i in p]
    if len(big) != 5:
        raise MembershipRefused("%s hand: %d separate finger ends beyond the middle joints (sizes %s), not five; fingers joined by faces, a missing digit or a duplicated one cannot be labelled"
                                % (side, len(big), sorted((len(p) for p in big), reverse=True)))
    cost = _np.array([[_section_cost(X, p, arc[:, k], chains[k], polyline_project) for k in range(5)] for p in big])
    import itertools
    totals = sorted((sum(cost[i, perm[i]] for i in range(5)), perm) for perm in itertools.permutations(range(5)))
    best, best_perm = totals[0]
    runner = totals[1][0]
    if not _np.isfinite(best) or runner < alt_ratio * best:
        raise MembershipRefused("%s hand: the finger ends cannot be assigned to the bone chains with certainty (best assignment %.1f mm in total, the next %.1f mm)" % (side, best * 1000, runner * 1000))
    for i, k in enumerate(best_perm):
        if cost[i, k] > max_axis_dist:
            raise MembershipRefused("%s hand: the centre of the finger end assigned to %s lies %.1f mm from that bone chain" % (side, SLOTS[k], cost[i, k] * 1000))
    knuckle = chains[4][0] - chains[1][0]                         # Index knuckle -> Little knuckle
    knuckle = knuckle / _np.linalg.norm(knuckle)
    where = {k: float((X[big[i]].mean(axis=0) - chains[1][0]) @ knuckle) for i, k in enumerate(best_perm)}
    order = [where[k] for k in (1, 2, 3, 4)]
    if any(b - a < min_separation for a, b in zip(order, order[1:])):
        raise MembershipRefused("%s hand: across the knuckle row the finger ends do not stand in the order Index, Middle, Ring, Little (positions %s mm)" % (side, [round(x * 1000, 1) for x in order]))
    digit = _np.full(len(ids), -1, _np.int64)                     # -1 palm, -2 web, -3 undetermined, 0..4 a digit
    zone = _np.array(["palm"] * len(ids), dtype=object)
    for i, k in enumerate(best_perm):
        digit[big[i]] = k
        zone[big[i]] = "end"
    stray = _np.zeros(len(ids), bool)
    stray[small] = True                                           # a fragment beyond the middle joint that is not part of a finger end: placed below by the mesh distance like a root vertex, or left undetermined
    end = end & ~stray
    # roots: the distance ALONG THE MESH from each finger end back toward its knuckle; a vertex belongs to a digit's root only when that digit's end is clearly the nearest one (else it is web)
    import heapq
    geo = _np.full((len(ids), 5), _np.inf)
    for i, k in enumerate(best_perm):
        heap = [(0.0, a) for a in big[i]]
        seen = {}
        while heap:
            d, a = heapq.heappop(heap)
            if a in seen:
                continue
            seen[a] = d
            for b in nb[a]:
                if b in seen or end[b] or arc[b, k] < 0.0:
                    continue
                nd = d + float(_np.linalg.norm(X[a] - X[b]))
                if nd <= max_root_dist + cums[k][1]:
                    heapq.heappush(heap, (nd, b))
        for a, d in seen.items():
            if not end[a]:
                geo[a, k] = d
    for a in _np.nonzero(~end)[0]:
        if not _np.isfinite(geo[a]).any():
            if stray[a]:
                digit[a], zone[a] = (-4, "loose") if not nb[a] else (-3, "undetermined")       # a vertex with no edge is on no surface: reported, not inspected and not a doubt about a finger
            continue
        srt = _np.sort(geo[a])
        k = int(geo[a].argmin())
        if srt[0] <= root_margin * srt[1]:
            digit[a], zone[a] = k, "root"
        else:
            digit[a], zone[a] = -2, "web"
    roots = {SLOTS[k]: int(((digit == k) & (zone == "root")).sum()) for k in range(5)}
    short = [d for d, n in roots.items() if n < min_root]
    if short:
        raise MembershipRefused("%s hand: no root coverage for %s (the digit's skin between knuckle and middle joint could not be reached along the mesh)" % (side, ", ".join(short)))
    names = {-1: "Palm", -2: "Web", -3: "Undetermined", -4: "Loose"}
    return {"side": side, "vertices": [int(v) for v in ids], "digit": [SLOTS[k] if k >= 0 else names[int(k)] for k in digit], "zone": [str(z) for z in zone],
            "pieces": {SLOTS[k]: len(big[i]) for i, k in enumerate(best_perm)}, "roots": roots,
            "certainty": {"assignment_total_mm": round(float(best) * 1000, 2), "next_assignment_total_mm": round(float(runner) * 1000, 2),
                          "centre_to_own_chain_mm": {SLOTS[k]: round(float(cost[i, k]) * 1000, 2) for i, k in enumerate(best_perm)},
                          "knuckle_row_position_mm": {SLOTS[k]: round(where[k] * 1000, 1) for k in (1, 2, 3, 4)}},
            "undetermined": [int(ids[i]) for i in _np.nonzero(digit == -3)[0]], "loose": [int(ids[i]) for i in _np.nonzero(digit == -4)[0]]}


def ownership_check(labels, membership, min_piece=12):
    """Compare each vertex's carrying bone (`labels[v]` = (side, digit, phalanx) of its dominant bone, (side, 'Palm', 'Palm'), or None) with INDEPENDENT membership (establish_membership of one side).
    {inspected{digit: n}, roots_inspected{digit: n}, wrong_owner[{vertex, on, zone, carried_by}], web, undetermined, complete, problems[]}.  A finger END must be carried by its own digit; a ROOT vertex by
    its own digit or the palm.  `complete` is False unless all five digits were inspected at their ends and roots -- an inspection that skipped a finger is not a pass."""
    side = membership["side"]
    out = {"side": side, "inspected": {d: 0 for d in DIGITS}, "roots_inspected": {d: 0 for d in DIGITS}, "wrong_owner": [], "web": 0, "undetermined": len(membership.get("undetermined") or []), "problems": []}
    for v, d, z in zip(membership["vertices"], membership["digit"], membership["zone"]):
        if z == "web":
            out["web"] += 1
            continue
        if z not in ("end", "root"):
            continue
        lab = labels[v] if v < len(labels) else None
        carried = None if lab is None else ("%s%s" % (lab[1], "" if lab[1] == "Palm" else lab[2]) if lab[0] == side else "%s:%s" % (lab[0], lab[1]))
        ok = lab is not None and lab[0] == side and (lab[1] == d or (z == "root" and lab[1] == "Palm"))
        out["inspected" if z == "end" else "roots_inspected"][d] += 1
        if not ok:
            out["wrong_owner"].append({"vertex": int(v), "on": d, "zone": z, "carried_by": carried})
    for d in DIGITS:
        if out["inspected"][d] < min_piece:
            out["problems"].append("%s %s: only %d finger-end vertices inspected" % (side, d, out["inspected"][d]))
        if out["roots_inspected"][d] < 1:
            out["problems"].append("%s %s: no root vertices inspected" % (side, d))
    if out["undetermined"]:
        out["problems"].append("%s: %d vertices have undetermined membership" % (side, out["undetermined"]))
    out["wrong_owner_count"] = len(out["wrong_owner"])
    out["complete"] = not out["problems"]
    return out


if __name__ == "__main__":
    import json
    import sys

    import bpy

    argv = sys.argv[sys.argv.index("--") + 1:]
    result = {"schema": "af-finger-ownership/1", "rows": []}
    for path in argv[1:]:
        bpy.ops.wm.open_mainfile(filepath=path)
        row = {"blend": path.replace("\\", "/"), "meshes": []}
        for ob in bpy.data.objects:
            if ob.type != "MESH":
                continue
            names = [g.name for g in ob.vertex_groups]
            if not any(label(n) and label(n)[1] in DIGITS for n in names):
                continue
            L = [None] * len(ob.data.vertices)
            for v in ob.data.vertices:
                best = max(v.groups, key=lambda g: g.weight, default=None)
                if best is not None:
                    L[v.index] = label(names[best.group])
            c = census(L, [e.vertices[:] for e in ob.data.edges])
            if c:
                row["meshes"].append({"object": ob.name, "vertices": len(ob.data.vertices), "hands": c})
        result["rows"].append(row)
    json.dump(result, open(argv[0], "w"), indent=1)
    print("FINGER OWNERSHIP OK")
