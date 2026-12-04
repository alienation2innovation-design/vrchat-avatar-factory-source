"""The palm, measured: loops, arch, knuckle, and the nulls it closes.

    blender --background --factory-startup --python handpalm.py -- \
        --blend <file.blend> --out palm.json

Read-only. Three things it settles that no committed record does.

**1. `mcp_outer_width_mm` and `mcp_outer_depth_mm` are null on both
sides of all five committed builds**, because the rescued probe
intersected `{side}Hand`-DOMINANT vertices with a knuckle slab and at
the knuckle line the digit Proximals dominate, so the set is empty by
construction. `limb_shell_probe` already carries the fix; nothing had
run it. This runs it, through `limb_shell_probe`'s own functions rather
than a copy of them, so the number this reports and the number that
module would report cannot drift apart.

**2. How many loops the palm HAS, across and along.** The acceptance
asks for the loops the transverse arch and depth need, "stated rather
than inherited". A number cannot be stated without the one it is being
compared to, and the palm's own sampling has never been counted.

**3. Whether a knuckle can be NAMED.**
`ZYVRAX-HAND-TOPOLOGY-PLAN.md` §6.1 proposes defining the metacarpal
head topologically -- the crest ring is the last closed ring that still
encircles all four digits, the split ring is the first that does not --
which removes the sweep that currently lands in the webbing. That
construction needs those two rings to EXIST. This tests it directly: it
walks the hand from wrist to fingertip in thin slabs and counts the
connected components of each slab's own edge graph. One component is
still one tube; four is four digits. The crest is the last station that
is one.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION. Exits through `os._exit`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
except ImportError:                               # pragma: no cover
    bpy = None

from blender_scripts.authoring.hand import handgeom as hg  # noqa: E402
from blender_scripts.authoring.hand import handsurvey as hs  # noqa: E402
from blender_scripts.authoring.motion import limb_shell_probe as sp  # noqa: E402

SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Little")
DIGITS = ("Index", "Middle", "Little", "Thumb")

#: Stations along `Hand.head -> MCP plane`, expressed as a fraction of
#: the hand bone, and continued PAST 1.0 into the digits. The crest and
#: split rings the plan names sit either side of the knuckle line, and
#: the knuckle line is near q = 1.0, so the scan has to cross it.
SCAN_Q = tuple(round(0.05 * i, 3) for i in range(0, 29))

#: Half-thickness of a scan slab. 2.0 mm is thin enough to separate two
#: stations 5 mm apart and thick enough that a slab is not empty on a
#: mesh whose median vertex spacing is 4.93 mm.
SCAN_HALF_SLAB_MM = 2.0


def components(indices, adj):
    """Connected components of the sub-graph induced on `indices`."""
    inside = set(indices)
    seen, out = set(), []
    for i in indices:
        if i in seen:
            continue
        stack, comp = [i], []
        seen.add(i)
        while stack:
            v = stack.pop()
            comp.append(v)
            for j in adj[v]:
                if j in inside and j not in seen:
                    seen.add(j)
                    stack.append(j)
        out.append(comp)
    out.sort(key=len, reverse=True)
    return out


def scan(mesh, armature, side):                   # pragma: no cover
    bones = armature.data.bones
    co = [tuple(v.co) for v in mesh.data.vertices]
    weights = hs._weights(mesh)
    dom = [hs._dominant(w) for w in weights]
    adj = hg.adjacency(len(co), [tuple(e.vertices) for e in mesh.data.edges])

    hand_bone = bones[f"{side}Hand"]
    root = tuple(hand_bone.head_local)
    tail = tuple(hand_bone.tail_local)
    axis_len = hg.dist(tail, root)

    # everything the hand owns, plus every digit -- the crest ring is
    # by definition a ring the digits have not split from yet, so the
    # scan set must contain both or the ring cannot be found
    groups = {f"{side}Hand"}
    for d in DIGITS:
        for j in ("Proximal", "Intermediate", "Distal"):
            groups.add(f"{side}{d}{j}")
    idx = [i for i, d in enumerate(dom) if d in groups]

    rows = []
    for q in SCAN_Q:
        plane_t = axis_len * q
        band = [i for i in idx
                if abs(hg.axial_t(co[i], root, tail) - plane_t) * 1000.0
                <= SCAN_HALF_SLAB_MM]
        comps = components(band, adj)
        rows.append({
            "q": q,
            "mm": round(plane_t * 1000.0, 4),
            "verts": len(band),
            "components": len(comps),
            "component_sizes": [len(c) for c in comps[:6]],
            "dominant_groups": sorted({dom[i] for i in band}),
        })

    # WITHOUT this the scan cannot be read. A thin plane slab of a quad
    # mesh fragments whenever the edge flow is not aligned with the
    # slab, so "every station has many components" has two completely
    # different meanings -- the shell is in pieces, or the shell is one
    # piece with no axis-aligned loop in it. The unslabbed count of the
    # same vertex pool separates them, and the report must say which.
    pool_components = components(idx, adj)

    one = [r for r in rows if r["components"] == 1 and r["verts"] > 0]
    crest = max(one, key=lambda r: r["q"]) if one else None
    split = None
    if crest is not None:
        after = [r for r in rows
                 if r["q"] > crest["q"] and r["components"] > 1]
        split = min(after, key=lambda r: r["q"]) if after else None
    return {"axis_mm": round(axis_len * 1000.0, 4),
            "stations": rows, "crest": crest, "split": split,
            "scan_half_slab_mm": SCAN_HALF_SLAB_MM,
            "scan_vertex_pool": len(idx),
            "unslabbed_components": len(pool_components),
            "unslabbed_component_sizes": [len(c) for c in
                                          pool_components[:8]]}


def palm_columns(mesh, armature, side):           # pragma: no cover
    """How many samples the palm carries ACROSS, and how deep it is.

    Across = the Index->Little direction at the knuckle line, which is
    the direction the transverse arch runs in. Reported as the count of
    distinct columns a 4 mm bucket finds, which is a lower bound on the
    loop count and does not need an edge-loop walker to exist.
    """
    bones = armature.data.bones
    co = [tuple(v.co) for v in mesh.data.vertices]
    weights = hs._weights(mesh)
    hand_group = f"{side}Hand"
    idx = [i for i, w in enumerate(weights)
           if w.get(hand_group, 0.0) >= sp.PALM_WEIGHT_FLOOR]
    if not idx:
        return {"palm_verts": 0}

    prox = [f"{side}{d}Proximal" for d in FINGERS]
    f, s, n, centroid = sp.palm_frame(
        [tuple(bones[p].head_local) for p in prox],
        [tuple(bones[p].tail_local) for p in prox],
        tuple(bones[hand_group].head_local),
        tuple(bones[f"{side}IndexProximal"].head_local),
        tuple(bones[f"{side}LittleProximal"].head_local))

    across, along, depth = [], [], []
    for i in idx:
        d = hg.sub(co[i], centroid)
        across.append(hg.dot(d, s) * 1000.0)
        along.append(hg.dot(d, f) * 1000.0)
        depth.append(hg.dot(d, n) * 1000.0)

    def buckets(vals, size):
        return len({int(v // size) for v in vals})

    return {
        "palm_verts": len(idx),
        "across_span_mm": round(max(across) - min(across), 4),
        "along_span_mm": round(max(along) - min(along), 4),
        "depth_span_mm": round(max(depth) - min(depth), 4),
        "columns_across_at_4mm": buckets(across, 4.0),
        "rows_along_at_4mm": buckets(along, 4.0),
        "columns_across_at_8mm": buckets(across, 8.0),
        "rows_along_at_8mm": buckets(along, 8.0),
    }


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    bpy.ops.wm.open_mainfile(filepath=args.blend)
    mesh = hs._resolve("MESH")[0]
    arm = hs._resolve("ARMATURE")[0]

    # `limb_shell_probe.measure` is the FIXED probe. Running it here is
    # what turns `mcp_outer_width_mm` from null into a number, and it is
    # run whole rather than reimplemented so the two cannot drift.
    shell = sp.measure(mesh, arm)

    rec = {"schema": "af-hand-palm/1", "subject": args.blend, "sides": {}}
    for side in SIDES:
        hand = shell["sides"][side]["hand"]
        rec["sides"][side] = {
            "mcp_outer_width_mm": hand["mcp_outer_width_mm"],
            "mcp_outer_depth_mm": hand["mcp_outer_depth_mm"],
            "mcp_depth_over_width": hand["mcp_depth_over_width"],
            "palm_verts_selected": hand["palm_verts_selected"],
            "rescued_dominance_control_n": hand["rescued_dominance_control"]["n"],
            "floor_sweep": hand["floor_sweep"],
            "index_little_mcp_spread_mm": hand["index_little_mcp_spread_mm"],
            "hand_bone_mm": hand["hand_bone_mm"],
            "columns": palm_columns(mesh, arm, side),
            "crest_scan": scan(mesh, arm, side),
        }
        w = rec["sides"][side]["mcp_outer_width_mm"]
        cols = rec["sides"][side]["columns"]["columns_across_at_4mm"]
        if w:
            rec["sides"][side]["arch_chord_error_mm"] = {
                f"{arch}mm_arch_at_{n}_samples": round(
                    hg.chord_error_mm(arch, w, n), 4)
                for arch in (8.29, 15.0)
                for n in (5, 7, 9, 11, max(2, cols))}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print("HAND_PALM_OK")
    return 0


if __name__ == "__main__":                        # pragma: no cover
    try:
        _rc = main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc)
