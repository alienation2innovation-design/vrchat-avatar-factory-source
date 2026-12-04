"""Export the hand SURFACES z25's collision check needs. READ ONLY.

WHY THIS EXISTS. z25 established that the current 8.x geometry reaches a
<= 5 mm real pad-to-pad pinch, well oriented, inside the existing ROM
prior -- and could not finish, because two of the six conditions for a
valid pinch are unmeasurable host-side:

    no palm penetration
    no inter-digit collision

`factory/motion/topology.py` already carries this repository's triangle
instrument -- `triangles_intersect`, `analyse_self_intersections` -- and
it takes `faces`, `positions` and a `vertex_digit` map. Both of its
callers are Blender-side. Host-side the tree holds 51 thumb and 24 index
PAD vertices and no faces at all: no palm, no thenar, no finger
surfaces. The check is not blocked on judgement, it is blocked on data,
and this closes that gap and nothing else.

WHY NOT A PLANE TEST. z25 tried `min dot(vertex, PALM_N) > 0` as palm
clearance and WITHDREW it: the Middle finger itself sits at N -6.356 to
-11.420 on the Left, so that test fails the hand's own fingers. The palm
is a volume, not a half-space, so the palm must be exported as surface.

IT WRITES NO GEOMETRY. It opens the blend read-only, reads vertices,
weights and polygons, and emits JSON. It is the same shape as
`pad_coordinates_probe.py`, which produced the pad coordinates this
campaign already depends on, and it reuses that module's canonical frame
and `thumbprobe`'s weights rather than defining either again. A read is
not the capacity-1 authoring lease being spent, and this file must never
grow into one.

FRAME. `factory.motion.hand.palm_frame` via the same `_canonical_frame`
construction `pad_coordinates_probe` uses -- the frame that flips S and N
together and so stays right-handed on both hands -- so these surfaces
land in the same space as `pad-coordinates.json` and the fixture's
`rest_chain_palm_mm`, with no conversion in between.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import bpy                                            # noqa: F401

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[2]
for extra in (str(REPO), str(REPO / "blender_scripts" / "authoring" / "thumb")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import thumbprobe as tp                               # noqa: E402
from factory.motion import digit_axis as da           # noqa: E402
from factory.motion import hand as hand_mod           # noqa: E402

SCHEMA = "af-hand-surfaces/1"

#: The regions the collision check needs, and the bones that carry them.
#: `palm` is taken from the Hand bone, which is what makes "the thumb
#: entered the palm" a measurable statement about a surface rather than
#: about a half-space.
REGIONS = {
    "thumb": ("ThumbProximal", "ThumbIntermediate", "ThumbDistal"),
    "index": ("IndexProximal", "IndexIntermediate", "IndexDistal"),
    "middle": ("MiddleProximal", "MiddleIntermediate", "MiddleDistal"),
    "little": ("LittleProximal", "LittleIntermediate", "LittleDistal"),
    "palm": ("Hand",),
}


def _canonical_frame(bones):
    """`factory.motion.hand.palm_frame` on this armature, per side.

    Called rather than reimplemented, and identical to
    `pad_coordinates_probe._canonical_frame` so the two documents share
    one frame exactly.
    """
    def entry(name):
        b = bones[name]
        head = tuple(b.head_local)
        return {"head": list(head),
                "direction": list(da.sub(tuple(b.tail_local), head))}

    out = {}
    for side in ("Left", "Right"):
        spec = {f"{d}Proximal": entry(f"{side}{d}Proximal")
                for d in ("Index", "Middle", "Little")}
        spec["Hand"] = entry(f"{side}Hand")
        out[side] = hand_mod.palm_frame(spec)
    return out


def _to_palm(co, frame):
    rel = da.sub(tuple(co), tuple(frame["knuckle_centroid"]))
    return {"F": da.dot(rel, frame["F"]) * 1000.0,
            "S": da.dot(rel, frame["S"]) * 1000.0,
            "N": da.dot(rel, frame["N"]) * 1000.0}


def collect(mesh, armature, side, frame):
    """One hand's regions, their vertices and the faces among them."""
    bones = {b.name: b for b in armature.data.bones}
    weights = tp.vertex_weights(mesh)          # a LIST, indexed by vertex
    floor = tp.PAD_WEIGHT_FLOOR

    region_of, bone_of = {}, {}
    regions = {}
    for region, suffixes in REGIONS.items():
        names = {f"{side}{s}" for s in suffixes}
        ids = [i for i, w in enumerate(weights)
               if any(w.get(n, 0.0) >= floor for n in names)]
        regions[region] = {"vertex_ids": ids, "count": len(ids),
                           "bones": sorted(names)}
        for i in ids:
            region_of.setdefault(i, region)
            # THE DOMINANT BONE. PROVENANCE AND DEBUGGING ONLY -- it is
            # NOT authoritative deformation and nothing final may pose
            # by it. A skinned vertex is a weighted blend of several
            # bones; posing it rigidly by its heaviest one moves flesh
            # the armature would not move, inventing collisions where
            # the metacarpal gets dragged with the fingertip and missing
            # them where the pad does not. The final surface truth is
            # `posed_hand_probe.py`, which reads Blender's own evaluated
            # mesh, and `test_posed_hand_probe.py` forbids the fallback.
            if i not in bone_of:
                owned = {n: weights[i].get(n, 0.0) for n in names}
                bone_of[i] = max(owned, key=owned.get)

    keep = set(region_of)
    faces = [list(poly.vertices) for poly in mesh.data.polygons
             if all(v in keep for v in poly.vertices)]
    order = sorted(keep)
    return {
        "side": side,
        "regions": regions,
        "vertex_ids": order,
        "vertex_region": [region_of[i] for i in order],
        "vertex_bone": [bone_of[i] for i in order],
        "co_palm_mm": [_to_palm(mesh.data.vertices[i].co, frame)
                       for i in order],
        "faces": faces,
        "face_count": len(faces),
        "weight_floor": floor,
        "faces_are_indices_into": ("the MESH's own vertex ids, not into "
                                   "`vertex_ids`; a reader must map "
                                   "through `vertex_ids` before handing "
                                   "them to topology.analyse_self_"
                                   "intersections"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hand-surface-probe")
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    rest = argv
    if rest is None:
        rest = (sys.argv[sys.argv.index("--") + 1:]
                if "--" in sys.argv else [])
    args = ap.parse_args(rest)

    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    mesh = tp.resolve("MESH")
    armature = tp.resolve("ARMATURE")
    frames = _canonical_frame({b.name: b for b in armature.data.bones})
    digest = hashlib.sha256(
        pathlib.Path(args.blend).read_bytes()).hexdigest()

    doc = {
        "schema": SCHEMA,
        "what": ("the thumb, the three fingers and the palm/thenar "
                 "region as SURFACES -- vertices and faces -- in the "
                 "canonical palm frame, which is the input z25's "
                 "collision and penetration check lacks"),
        "producer": "blender_scripts/qa/hand_surface_probe.py",
        "read_only": True,
        "instrument_it_feeds": ("factory/motion/topology.py "
                                "analyse_self_intersections"),
        "frame_from": ("factory.motion.hand.palm_frame, the same "
                       "construction pad_coordinates_probe.py uses, so "
                       "these surfaces share a frame with "
                       "pad-coordinates.json exactly"),
        "subject": {"candidate": args.blend, "candidate_sha256": digest},
        "units": {"co_palm_mm": "millimetres in the canonical palm frame, "
                                "origin at the knuckle-row centroid"},
        "sides": {},
    }
    for side in ("Left", "Right"):
        doc["sides"][side] = collect(mesh, armature, side, frames[side])

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(doc, indent=2, sort_keys=True) + "\n")
                    .encode("utf-8"))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
