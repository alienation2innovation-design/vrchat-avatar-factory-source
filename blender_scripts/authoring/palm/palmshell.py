"""The palm author: knuckle heads, extensor gutters, thenar, hypothenar.

    blender --background --factory-startup --python palmshell.py -- \
        --blend <in.blend> --out <out.blend> --record <rec.json> \
        --candidate p1-minimum [--scale 1.0]

ADDITIVE IN SHAPE, NOT IN TOPOLOGY. Not one vertex is created, deleted
or renumbered, and that is a deliberate choice this lane can defend with
its own measurement rather than with a preference:

`palmprobe` counts 12 to 14 transverse columns on each sheet inside the
knuckle-row face band, against `palmgeom.MIN_TRANSVERSE_SAMPLES = 9` --
the count `ZYVRAX-HAND-TOPOLOGY-PLAN.md` 4.1 derives from the digit
count and `ZYVRAX-HAND-SHELL.md` 5 independently confirms against the
arch. **The palm already carries the loops its arch needs.** Adding a
loop schedule to a surface that is already sampled finely enough would
cost vertices, re-index every landmark, defeat `region_freeze` (which
returns UNMEASURED when a vertex count changes) and buy nothing the
faceting arithmetic asks for. So the loops are counted, the count is
reported, and the topology is left alone.

WHAT IS AUTHORED, and it is all one field:

  mcp_knuckle_heads   three convex dorsal heads on the knuckle row, one
                      per finger, at the amplitude the contract states
  extensor_gutters    the valleys between them, running proximally
  thenar/hypothenar   volar volume at the radial and ulnar borders of the
                      distal palm, which is what makes the transverse
                      arch a cup instead of a slab

Zyvrax is a FOUR-DIGIT hand (ruling 4) but only Index, Middle and Little
leave the palm at the knuckle row, so the dorsal row carries THREE heads,
not the four a five-digit hand shows. The thumb leaves at the carpo-
metacarpal, which is a different feature, a different lane, and ruling 5
gates it on this one finishing.

THE DISCIPLINE, from `axilla_anatomy.py` and `knee_anatomy.py`:

  * the field is expressed in the PALM FRAME, so the right hand is the
    left hand's mirror by construction. It is then MEASURED as a mirror
    (`mirror_worst_mm` in the record) rather than asserted.
  * every lobe reaches EXACTLY zero at its ROI edge, so a vertex outside
    the ROI is multiplied by 0.0 and written back bit-identical.
  * the two sheets of the shell are authored SEPARATELY, by their own
    vertex normals. A field applied to both sheets translates the hand;
    a field applied to one shapes it.
  * no bone head, tail or roll is touched. The arch is SHELL-ONLY, which
    `#/features/palm_arch` requires explicitly: there are no metacarpal
    bones on the fingers and the arch may not be produced by adding any.

THE BASIS AND ALL 61 DELTAS MOVE TOGETHER. `c16_arm_silhouette` wrote
`obj.data.vertices[i].co` and had no second loop over
`shape_keys.key_blocks`, so its correction landed on the shape nothing
reads and has never been rendered, exported or worn. Every displacing
step in this repository that worked has that second loop. This one adds
the SAME displacement to the base mesh and to every one of the 62
blocks, which preserves each block's delta exactly and keeps
`base mesh == Basis` -- Z5's repair -- true by construction.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION, measured on this pin. This
module exits through `os._exit` and its caller passes `--expect-output`.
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
    from mathutils import Vector
except ImportError:                               # pragma: no cover
    bpy = Vector = None

from blender_scripts.authoring import stage_report  # noqa: E402
from blender_scripts.authoring.hand import handgeom as hg  # noqa: E402
from blender_scripts.authoring.hand import handsurvey as hs  # noqa: E402
from blender_scripts.authoring.motion import limb_shell_probe as sp  # noqa: E402
from blender_scripts.authoring.palm import palmgeom as pg  # noqa: E402

SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Little")

#: The ONLY vertices this lane may move: the hand shell itself and the
#: three finger Proximals, whose bases ARE the knuckles. Intermediate
#: and Distal are excluded because `z11-hand-shell` owns the fingertips
#: and the brief forbids re-authoring them; every Thumb bone is excluded
#: because ruling 5 gates the thumb on this lane finishing, and a lane
#: that moves the thumb it is a prerequisite for has moved its own
#: target.
def author_groups(side):
    return {f"{side}Hand"} | {f"{side}{d}Proximal" for d in FINGERS}


#: A vertex is written back only if its displacement clears this. Equal
#: to `region_contract.IMMUTABLE_MAX_DISPLACEMENT_MM` and quoted from it
#: rather than re-chosen, so "moved" means the same thing here as it does
#: in the freeze that will grade this candidate.
MOVE_EPS_MM = 0.01


def palm_frame_for(bones, side):                  # pragma: no cover
    prox = [f"{side}{d}Proximal" for d in FINGERS]
    return sp.palm_frame(
        [tuple(bones[p].head_local) for p in prox],
        [tuple(bones[p].tail_local) for p in prox],
        tuple(bones[f"{side}Hand"].head_local),
        tuple(bones[f"{side}IndexProximal"].head_local),
        tuple(bones[f"{side}LittleProximal"].head_local))


def surface_extremes(co, pool, centroid, s, f, axis_len_m,
                     band_m=sp.PALM_BAND_M):       # pragma: no cover
    """`S` min and max of the knuckle-row slab, in mm.

    The eminence sites are derived from the surface's own edge, so a
    palm that is 97.18 mm wide gets eminences at its own borders and a
    palm that is some other width gets them at that one. Nothing is
    hard-coded to this candidate.
    """
    vals = []
    for i in pool:
        d = hg.sub(co[i], centroid)
        if abs(hg.dot(d, f)) <= band_m:
            vals.append(hg.dot(d, s) * 1000.0)
    return (min(vals), max(vals)) if vals else (0.0, 0.0)


def build_field(mesh, armature, side, scale=1.0, sigma_scale=1.0,
                sites=None):  # pragma: no cover
    """Every displacement this side contributes, keyed by vertex id.

    `sites` overrides the lobe layout. THE RIGHT HAND IS AUTHORED WITH
    THE LEFT HAND'S SITES, which is the `axilla_anatomy` discipline
    verbatim -- left authored, right an exact mirror -- and it is not a
    convenience. The head and valley sites derive from bone positions and
    already mirror to 0.0001 mm, but the two eminence sites derive from
    the SURFACE's own edge, and the two hands' surfaces differ: this
    subject measures 48.4721 mm of left palm past the frame origin
    against 49.1008 mm of right. Deriving each side's eminences from its
    own edge would place them 0.31 mm apart in the palm frame and author
    a second, slightly different hand. Taking the left's layout for both
    makes the field bit-identical in frame coordinates, so the world
    displacements are exact reflections of each other and the record can
    say `worst_mm` rather than `about`.
    """
    bones = armature.data.bones
    co = [tuple(v.co) for v in mesh.data.vertices]
    normals = [tuple(v.normal) for v in mesh.data.vertices]
    weights = hs._weights(mesh)
    dom = [hs._dominant(w) for w in weights]

    groups = author_groups(side)
    pool = [i for i, g in enumerate(dom) if g in groups]

    f, s, n, centroid = palm_frame_for(bones, side)
    wrist = tuple(bones[f"{side}Hand"].head_local)
    axis_len_m = abs(hg.dot(hg.sub(centroid, wrist), f))
    axis_mm = axis_len_m * 1000.0

    knuckle_s = {d: hg.dot(hg.sub(
        tuple(bones[f"{side}{d}Proximal"].head_local), centroid), s) * 1000.0
        for d in FINGERS}
    s_min, s_max = surface_extremes(co, pool, centroid, s, f, axis_len_m)
    own_sites = pg.palm_sites(knuckle_s, s_min, s_max)
    if sigma_scale != 1.0:
        own_sites = {k: [dict(lobe, sigma_mm=lobe["sigma_mm"] * sigma_scale)
                         for lobe in v] for k, v in own_sites.items()}
    if sites is None:
        sites = own_sites

    amps = {k: v * scale for k, v in pg.PALM_AMPLITUDES_MM.items()}

    disp = {}
    stats = {"pool": len(pool), "volar": 0, "dorsal": 0, "flat": 0,
             "moved": 0, "worst_mm": 0.0}
    for i in pool:
        d = hg.sub(co[i], centroid)
        u = 1.0 + (hg.dot(d, f) * 1000.0) / axis_mm
        s_mm = hg.dot(d, s) * 1000.0
        nd = hg.dot(normals[i], n)
        sheet = 1 if nd > 0 else (-1 if nd < 0 else 0)
        stats["volar" if sheet > 0 else
              ("dorsal" if sheet < 0 else "flat")] += 1
        mm = pg.palm_displacement_mm(u, s_mm, sheet, sites, amplitudes=amps)
        if abs(mm) < MOVE_EPS_MM:
            continue
        disp[i] = hg.scale(n, mm / 1000.0)
        stats["moved"] += 1
        stats["worst_mm"] = max(stats["worst_mm"], abs(mm))

    return {"displacements": disp, "stats": stats, "sites": sites,
            "sites_this_side_would_have_derived": own_sites,
            "sites_are_inherited_from_left": sites is not own_sites,
            "knuckle_s_mm": {k: round(v, 4) for k, v in knuckle_s.items()},
            "s_min_mm": round(s_min, 4), "s_max_mm": round(s_max, 4),
            "axis_mm": round(axis_mm, 4),
            "amplitudes_mm": amps,
            "sigma_scale": sigma_scale,
            "max_surface_tilt_deg": {
                lobe["name"]: round(pg.max_lobe_slope_deg(
                    amps["head_mm" if group == "heads" else
                         ("gutter_mm" if group == "valleys"
                          else "eminence_mm")], lobe["sigma_mm"]), 3)
                for group in ("heads", "valleys", "eminences")
                for lobe in sites[group]},
            "frame": {"F": [round(c, 6) for c in f],
                      "S": [round(c, 6) for c in s],
                      "N": [round(c, 6) for c in n]}}


def mirror_partners(co, left_ids, right_pool):    # pragma: no cover
    """Nearest right-hand partner of each left ROI vertex, and how near.

    Returns `(partner, distances_mm)`. NEAREST, not exact, and the first
    version of this function demanded exact and got ZERO partners out of
    263: this mesh has no bit-exact mirror pairing anywhere in the hand.
    That is a MEASUREMENT of the subject, not a failure of the field --
    `docs/REST-DIGIT-CLEARANCE.md` already records 1.7594 mm of purely
    webbing asymmetry, and this lane measures 0.6287 mm between the two
    palms' own S extents on a rig whose bones mirror to 0.0001 mm.

    So this map cannot prove the field mirrors, and it is not asked to.
    It reports how far from symmetric the SUBJECT is, which is the
    context a reader needs for the number that does prove it: the
    frame-space field comparison in `main`, which is exact because both
    hands are authored from one set of sites in one frame.
    """
    right = list(right_pool)
    partner, distances = {}, []
    for i in left_ids:
        target = pg.mirror_x(co[i])
        best_j, best_d = None, None
        for j in right:
            d = hg.dist(target, co[j])
            if best_d is None or d < best_d:
                best_j, best_d = j, d
        if best_j is not None:
            partner[i] = best_j
            distances.append(best_d * 1000.0)
    return partner, distances


def apply_field(mesh, disp):                      # pragma: no cover
    """Move the base mesh AND every shape key block by the same offset.

    The second loop is the whole point. See the module docstring: c16
    had no second loop and its correction has never been seen by
    anything. Adding the SAME offset to every block preserves each
    block's delta from the Basis exactly, so no expression changes shape,
    and keeps `base mesh == Basis` if it held before.
    """
    for i, d in disp.items():
        v = mesh.data.vertices[i]
        v.co = Vector((v.co[0] + d[0], v.co[1] + d[1], v.co[2] + d[2]))
    keys = mesh.data.shape_keys
    touched = 0
    if keys:
        for kb in keys.key_blocks:
            for i, d in disp.items():
                p = kb.data[i].co
                kb.data[i].co = Vector((p[0] + d[0], p[1] + d[1], p[2] + d[2]))
            touched += 1
    return touched


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--record", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="uniform multiplier on every authored amplitude")
    ap.add_argument("--sigma-scale", type=float, default=1.0,
                    help="uniform multiplier on every lobe HALF-WIDTH. "
                         "Narrowing a lobe raises its surface tilt without "
                         "touching the contract's amplitude, which is the "
                         "quantity the contract actually states.")
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    bpy.ops.wm.open_mainfile(filepath=args.blend)
    mesh = hs._resolve("MESH")[0]
    arm = hs._resolve("ARMATURE")[0]
    co_before = [tuple(v.co) for v in mesh.data.vertices]
    keys = mesh.data.shape_keys
    blocks_before = list(keys.key_blocks.keys()) if keys else []

    fields = {"Left": build_field(mesh, arm, "Left", scale=args.scale,
                                  sigma_scale=args.sigma_scale)}
    fields["Right"] = build_field(mesh, arm, "Right", scale=args.scale,
                                  sigma_scale=args.sigma_scale,
                                  sites=fields["Left"]["sites"])

    # THE MIRROR, PROVED IN THE FRAME AND MEASURED ON THE MESH.
    #
    # (1) THE PROOF. Both hands are authored from ONE set of sites by ONE
    #     function of `(u, s, sheet)`, so their fields are identical
    #     functions in palm-frame coordinates. What remains to check is
    #     that the two frames are reflections, and they are checked here
    #     rather than assumed: `S` is `little_head - index_head` with `F`
    #     removed and the bones mirror, so `S_R = reflect_X(S_L)`; `N` is
    #     `F x S`, which does NOT reflect on its own -- a cross product is
    #     a PSEUDO-vector and `reflect(F) x reflect(S) = -reflect(F x S)`
    #     -- and it comes out right only because `palm_frame` then flips
    #     `n` until it points volar on each side independently. That sign
    #     fix is load-bearing and this is where it is verified.
    #
    # (2) THE CONTEXT. A displacement is a TRUE vector, so its mirror is
    #     `reflect_X(d)` and not `-reflect_X(d)`. This campaign has
    #     already paid once for applying a pseudo-vector's mirror rule to
    #     a quantity that did not need it (one eyelid opened while the
    #     other closed), so the kind of quantity is named, not assumed.
    left = fields["Left"]["displacements"]
    right = fields["Right"]["displacements"]

    frame_mirror = {}
    for axis in ("F", "S", "N"):
        lv = fields["Left"]["frame"][axis]
        rv = fields["Right"]["frame"][axis]
        frame_mirror[axis] = round(
            max(abs(a - b) for a, b in zip(pg.mirror_x(lv), rv)), 9)

    partner, mesh_distances = mirror_partners(
        co_before, sorted(left), list(right))
    mirror_worst, mirror_pairs = 0.0, 0
    for i, j in partner.items():
        want = pg.mirror_x(left[i])
        got = right[j]
        mirror_worst = max(mirror_worst, hg.dist(want, got) * 1000.0)
        mirror_pairs += 1
    mesh_distances.sort()

    disp = dict(left)
    overlap = sorted(set(disp) & set(right))
    if overlap:
        raise SystemExit(
            f"REFUSED: {len(overlap)} vertices are claimed by BOTH hands; "
            f"first {overlap[:5]}")
    disp.update(right)

    blocks_touched = apply_field(mesh, disp)
    mesh.data.update()

    co_after = [tuple(v.co) for v in mesh.data.vertices]
    moved = [i for i in range(len(co_after))
             if hg.dist(co_before[i], co_after[i]) * 1000.0 > 0.0]
    worst = max((hg.dist(co_before[i], co_after[i]) * 1000.0
                 for i in moved), default=0.0)
    outside = sorted(set(moved) - set(disp))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out))

    rec = {
        "schema": "af-palm-shell/1",
        "candidate": args.candidate,
        "subject": args.blend,
        # `"output": str(out)` was WORSE than silence. The export path
        # reads `(report.get("output") or {}).get("sha256")`; a
        # non-empty string is truthy, so `or {}` does not fire and
        # `.get` lands on `str`, raising AttributeError instead of the
        # refusal this chain took the trouble to author. Measured.
        "output": stage_report.output_record(out),
        "stage_report": str(stage_report.write_stage_report(
            out, stage="palm/palmshell",
            extra={"schema": "af-palm-shell/1",
                   "candidate": args.candidate,
                   "subject": args.blend})),
        "scale": args.scale,
        "sigma_scale": args.sigma_scale,
        "amplitudes_mm": pg.PALM_AMPLITUDES_MM,
        "knuckle_band_u": pg.KNUCKLE_BAND,
        "lobe_u": pg.LOBE_U,
        "topology": {
            "vertices_before": len(co_before),
            "vertices_after": len(co_after),
            "added": len(co_after) - len(co_before),
            "why_none": ("palmprobe counts 12-14 transverse columns per "
                         "sheet inside the knuckle-row face band against "
                         "palmgeom.MIN_TRANSVERSE_SAMPLES = 9, so the "
                         "palm already carries the loops its arch needs. "
                         "Adding a loop schedule would re-index every "
                         "landmark and make region_freeze UNMEASURABLE "
                         "for no faceting gain."),
        },
        "shape_key_blocks_before": len(blocks_before),
        "shape_key_blocks_after": (len(mesh.data.shape_keys.key_blocks)
                                   if mesh.data.shape_keys else 0),
        "shape_key_blocks_offset": blocks_touched,
        "moved_vertices": len(moved),
        "worst_move_mm": round(worst, 6),
        "moved_outside_the_field": len(outside),
        "moved_outside_first": outside[:10],
        "mirror": {
            "sites_shared": True,
            "frame_reflection_worst": frame_mirror,
            "frame_reflection_note": (
                "max |reflect_X(axis_Left) - axis_Right| per axis. N is "
                "F x S, a PSEUDO-vector, so it does not reflect on its "
                "own; it comes out reflected only because palm_frame "
                "flips n until it points volar on each side "
                "independently. Verified, not assumed."),
            "nearest_partner_pairs": mirror_pairs,
            "displacement_vs_reflected_partner_worst_mm": round(
                mirror_worst, 6),
            "mesh_asymmetry_mm": {
                "n": len(mesh_distances),
                "median": (round(mesh_distances[len(mesh_distances) // 2], 4)
                           if mesh_distances else None),
                "p90": (round(mesh_distances[int(0.9 * (len(mesh_distances)
                                                        - 1))], 4)
                        if mesh_distances else None),
                "max": round(mesh_distances[-1], 4) if mesh_distances else None,
                "what_this_is": (
                    "distance from each left ROI vertex's MIRROR to the "
                    "nearest right ROI vertex. It measures THE SUBJECT, "
                    "not the field: this mesh has no bit-exact mirror "
                    "pairing in the hand at all. The field's mirror is "
                    "established by frame_reflection_worst plus shared "
                    "sites, and displacement_vs_reflected_partner_worst_mm "
                    "is bounded below by this asymmetry, so it is "
                    "reported as context and is NOT a gate."),
            },
            "quantity_kind": ("a displacement is a TRUE vector, so its "
                              "mirror is reflect_X(d), not -reflect_X(d). "
                              "The negated form is what a PSEUDO-vector "
                              "such as a rotation needs, and this "
                              "campaign has already paid for confusing "
                              "the two."),
        },
        "sides": {side: {k: v for k, v in fields[side].items()
                         if k != "displacements"}
                  for side in SIDES},
        "authored_vertex_ids": sorted(disp),
    }
    Path(args.record).parent.mkdir(parents=True, exist_ok=True)
    with open(args.record, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print("PALM_SHELL_OK", args.candidate, len(moved), round(worst, 4))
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
