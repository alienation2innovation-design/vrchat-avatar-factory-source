"""Emit the pad vertex COORDINATES, which are the input the rescore lacks.

    blender --background --python blender_scripts/qa/pad_coordinates_probe.py \
        -- --blend <in.blend> --out <coords.json>

`z23-pool-rescore` could score no row of the multi-axis pool because
`endpoint_surface_gap_mm` is a REQUIRED fact, it is a minimum over PAIRS
of pad vertices, and **the `{side}IndexDistal` pad coordinates do not
exist outside Blender**. `z22-pads` published the vertex IDS and the
counts and the rest-centroid gap -- everything except the positions. So
every row of 81,936 carried `provenance_incomplete` and the best
available verdict was `STOP`.

This closes exactly that gap and nothing else. It authors nothing,
selects nothing, and decides nothing.

**IT DOES NOT DEFINE A PAD.** `thumbprobe.choose_pads` is imported and
called, so the pad membership here is the same function that produced
the published ids -- not a reimplementation that would agree today and
drift tomorrow. The ids are re-emitted alongside the coordinates so the
two records can be compared rather than trusted: if the membership has
moved since `z22-pads`, that is visible instead of silent.

Coordinates are emitted in BOTH the mesh's own space and the canonical
palm frame.

**THE FRAME IS `factory.motion.hand.palm_frame`, AND THAT MATTERS.**
The first version of this probe expressed coordinates in
`thumbprobe.palm_frame_of`, on the reasoning that the frame should match
the implementation that produced the published pad ids. That reasoning
was wrong and the frame is not interchangeable:

`thumbprobe.palm_frame_of` -- faithfully reproducing
`limb_shell_probe.palm_frame:394` -- builds `s` as Little - Index and
then flips only `n` toward the wrist. Flipping ONE axis of a
right-handed triple inverts its determinant, so that frame is
**LEFT-handed on the Right hand**: measured `(F x S).N = -1`.
`hand.palm_frame` flips S and N **together** and stays right-handed on
both.

The error was not cosmetic. Re-expressing the same vertices in the
canonical frame moved the Right hand's pads by up to **137.6 mm** and
the Left's by **0.0**.

Pad MEMBERSHIP is unaffected either way -- `choose_pads` selects by
centroid distance, which no frame changes -- so `thumbprobe` is still
what picks the vertices, and the ids still reproduce exactly. Only the
coordinates are expressed canonically.
"""
import argparse
import hashlib
import json
import os
import pathlib
import sys

import bpy                                        # noqa: F401

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[2]
for extra in (str(REPO), str(REPO / "blender_scripts" / "authoring" / "thumb")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import thumbprobe as tp                           # noqa: E402
from factory.motion import digit_axis as da       # noqa: E402
from factory.motion import hand as hand_mod       # noqa: E402


def _canonical_frame(bones):
    """`factory.motion.hand.palm_frame` on this armature, per side.

    Called rather than reimplemented. This frame flips S and N together,
    which is what keeps it right-handed on both hands -- the property
    the Blender-side frames lose.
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
    """(F, S, N) components of a mesh-space point, in millimetres.

    Relative to the knuckle centroid, the origin `rest_chain_palm_mm`
    uses, so the numbers land in the frame the fixture and the metric
    already speak.
    """
    rel = da.sub(tuple(co), tuple(frame["knuckle_centroid"]))
    return {"F": da.dot(rel, frame["F"]) * 1000.0,
            "S": da.dot(rel, frame["S"]) * 1000.0,
            "N": da.dot(rel, frame["N"]) * 1000.0}


def collect(mesh, armature):
    bones = {b.name: b for b in armature.data.bones}
    weights = tp.vertex_weights(mesh)
    out = {}
    canonical = _canonical_frame(bones)
    for side in ("Left", "Right"):
        # thumbprobe's n picks the pad halves -- membership only, and
        # its n is correctly flipped toward the wrist on both hands.
        _f, _s, n_axis, _c = tp.palm_frame_of(bones, side)
        frame = canonical[side]
        chosen = tp.choose_pads(mesh, weights, bones, side, n_axis)
        if not chosen.get("chosen"):
            # STOP rather than guess a half. An absent pad is
            # unmeasured, and this whole probe exists because an
            # unmeasured pad was being read as a zero.
            out[side] = {
                "STOP": ("choose_pads found no facing pair on this "
                         "side, so there is no pad to emit"),
                "thumb_total": chosen["thumb"]["total"],
                "index_total": chosen["index"]["total"],
            }
            continue
        entry = {"palm_frame": {
            "F": list(frame["F"]), "S": list(frame["S"]),
            "N": list(frame["N"]),
            "knuckle_centroid": list(frame["knuckle_centroid"]),
            "s_is": ("CANONICAL: factory.motion.hand.palm_frame. S and "
                     "N flip TOGETHER per side, so the triple stays "
                     "right-handed on both hands."),
            "handedness_F_cross_S_dot_N": round(
                da.dot(da.cross(frame["F"], frame["S"]), frame["N"]), 9),
            "membership_n_from": ("thumbprobe.palm_frame_of, whose n is "
                                  "correct; only its S convention is "
                                  "not canonical")},
                 "digits": {}}
        for digit in ("thumb", "index"):
            half = chosen["chosen"][digit]
            ids = list(chosen[digit][half])
            entry["digits"][digit] = {
                "bone": chosen[digit]["bone"],
                "chosen_half": half,
                "vertex_ids": ids,
                "count": len(ids),
                "co_mesh": [list(mesh.data.vertices[i].co) for i in ids],
                "co_palm_mm": [_to_palm(mesh.data.vertices[i].co, frame)
                               for i in ids],
            }
        entry["chosen_centroid_gap_mm"] = chosen.get(
            "chosen_centroid_gap_mm")
        out[side] = entry
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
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

    digest = hashlib.sha256(
        pathlib.Path(args.blend).read_bytes()).hexdigest()
    doc = {
        "schema": "af-pad-coordinates/1",
        "what": ("the chosen facing-half pad vertices of ThumbDistal and "
                 "IndexDistal, as COORDINATES -- the input "
                 "endpoint_surface_gap_mm needs and z23-pool-rescore "
                 "could not obtain"),
        "producer": "blender_scripts/qa/pad_coordinates_probe.py",
        "pad_membership_from": ("thumbprobe.choose_pads, imported rather "
                                "than reimplemented"),
        "subject": {"candidate": args.blend, "candidate_sha256": digest},
        "weight_floor": tp.PAD_WEIGHT_FLOOR,
        "units": {"co_mesh": "blender units",
                  "co_palm_mm": "millimetres in the canonical palm frame, "
                                "relative to the knuckle centroid"},
        "sides": collect(mesh, armature),
    }

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8", newline="\n")
    counts = {s: {d: doc["sides"][s]["digits"][d]["count"]
                  for d in ("thumb", "index")}
              for s in ("Left", "Right")}
    sys.stderr.write(f"pad coordinates written: {counts}\n")
    sys.stderr.flush()
    os.fsync(sys.stderr.fileno()) if sys.stderr.isatty() else None
    return 0


if __name__ == "__main__":
    main()
