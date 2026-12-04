"""STEP 0: measure the palm before a vertex moves, and settle the width.

    blender --background --factory-startup --python palmprobe.py -- \
        --blend <file.blend> --out palm-probe.json

Read-only. Nothing here mutates anything.

THE QUESTION THIS LANE WAS GIVEN. `z11-hand-shell` measured
`mcp_outer_width_mm` at 57.8529 mm left and 46.6552 mm right against an
`index_little_mcp_spread_mm` of 74.9426 mm, and reported that a palm
57.85 mm wide cannot contain knuckle centres 74.94 mm apart. It named
the spread as the suspect number, because the spread is a distance
between two BONE HEADS placed by the tube-base sweep that lands in the
webbing, so it re-measures its own input.

That reasoning is sound and the conclusion does not follow from it,
because the OTHER number in the comparison was never checked. This
module checks it, and the check is a selector question:

`limb_shell_probe.palm_extent` measures over `palm_indices`, which is
every vertex whose `{side}Hand` weight is at or above 0.10. At the
knuckle line the digit Proximals own the surface, so the vertices that
still carry a tenth of their weight on `Hand` at u = 1.00 are an
INTERIOR RESIDUE -- 8 of them on the left and 4 on the right, out of a
hand shell of 1,531 and 1,534. `mcp_outer_width_mm` is the width of that
residue. It is not the width of the surface, and the contract's own
requirement -- "any outer surface enclosing them is at least that wide"
-- is about the surface.

So this module reports THREE widths at the same station in the same
frame, and names them so they can never be confused again:

    mcp_outer_width_mm          the contract instrument, run whole
                                through limb_shell_probe, unmodified
    mcp_surface_width_mm        the same slab over the hand SURFACE:
                                every vertex the hand or a finger owns
    mcp_surface_width_with_thumb_mm

`limb_shell_probe` is IMPORTED AND CALLED, never reimplemented and never
edited, so the number this reports for the contract instrument and the
number that module would report cannot drift apart. Nothing here relaxes,
reparameterises or deletes any gate: `PALM_WEIGHT_FLOOR`, `PALM_BAND_M`
and the 0.10 floor sweep are used exactly as they stand.

It also builds the arch instrument the contract records as missing
(`#/features/palm_arch`, third defect) and runs the convexity finder over
the dorsal knuckle row, so "is a metacarpal head findable" has a
BEFORE number.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION, measured on this pin. This
module exits through `os._exit` and its caller passes `--expect-output`.
"""
from __future__ import annotations

import argparse
import json
import math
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
from blender_scripts.authoring.palm import palmgeom as pg  # noqa: E402

SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Little")
DIGITS = ("Index", "Middle", "Little", "Thumb")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: Stations along the palm, `u = 0` at `Hand.head` and `u = 1` at the
#: knuckle centroid. 0.15 and 1.00 are the two the contract states its
#: monotonicity requirements between (`#/features/palm_proportions`,
#: `#/features/palm_depth`); the rest fill in so a monotonicity claim is
#: made over a curve and not over its endpoints.
PALM_U = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.00)

#: Half-thickness of a station slab, metres. `limb_shell_probe.PALM_BAND_M`
#: quoted, not re-chosen: the contract instrument's own knuckle band.
STATION_HALF_M = sp.PALM_BAND_M

#: Transverse bucket for a profile, mm. The mesh's median vertex spacing
#: is 4.93 mm (`ZYVRAX-HAND-SHELL.md` 1b), so a 4 mm bucket resolves the
#: surface without inventing columns the mesh does not have.
PROFILE_BUCKET_MM = 8.0

#: A transverse bucket with fewer members than this contributes no
#: sample. 2 is the smallest number for which a median is not a single
#: vertex, and the sheet separation below already removes the failure
#: mode that made 1 unsafe.
MIN_PER_BUCKET = 2

#: Millimetres of tissue allowed outside the outer knuckle CENTRES when
#: bounding the palmar face. The surface measurement below reports the
#: real figure (about 11 mm per side); 12.0 is that rounded up, so the
#: band contains the whole knuckle row and stops before the shell's own
#: lateral rounding, which is not part of any arch.
FACE_MARGIN_MM = 12.0


def _dominant_pool(dom, side, with_thumb):
    names = {f"{side}Hand"}
    for d in (DIGITS if with_thumb else FINGERS):
        for j in JOINTS:
            names.add(f"{side}{d}{j}")
    return [i for i, g in enumerate(dom) if g in names]


def _frame(bones, side):                          # pragma: no cover
    prox = [f"{side}{d}Proximal" for d in FINGERS]
    return sp.palm_frame(
        [tuple(bones[p].head_local) for p in prox],
        [tuple(bones[p].tail_local) for p in prox],
        tuple(bones[f"{side}Hand"].head_local),
        tuple(bones[f"{side}IndexProximal"].head_local),
        tuple(bones[f"{side}LittleProximal"].head_local))


def profile(rows, bucket_mm=PROFILE_BUCKET_MM, min_per_bucket=MIN_PER_BUCKET):
    """An ordered `(across_mm, height_mm)` surface profile of ONE sheet.

    `rows` is `(across_mm, height_mm)` for the vertices of a single
    sheet -- already separated by `sheet_sign` below -- inside one slab.
    Each transverse bucket contributes the MEDIAN height of its members,
    and a bucket with fewer than `min_per_bucket` members contributes
    nothing.

    THE FIRST VERSION OF THIS FUNCTION TOOK THE PER-BUCKET EXTREME AND IT
    DID NOT MEASURE A SURFACE. A shell has two sheets in every slab, so
    "the maximum height in this bucket" is the volar sheet only where the
    bucket actually contains a volar vertex; where it does not, the
    maximum is a DORSAL vertex and the profile silently steps 20 mm
    through the hand. Measured on `h2-claw` at u = 1.00 that produced a
    volar profile containing -9.9 mm beside +16.8 mm, and an arch reading
    of 13.98 mm that was mostly the shell's own lateral rounding.
    Separating the sheets by vertex NORMAL first is what makes a median
    meaningful, and the median is what makes one stray vertex not a
    feature.
    """
    buckets = {}
    for across, height in rows:
        key = int(math.floor(across / bucket_mm)) if bucket_mm else 0
        buckets.setdefault(key, []).append((across, height))
    out = []
    for key in sorted(buckets):
        members = buckets[key]
        if len(members) < min_per_bucket:
            continue
        out.append((hg.median([m[0] for m in members]),
                    hg.median([m[1] for m in members])))
    return out


def station(co, idx, centroid, f, s, n, u, axis_len_m,
            half_m=STATION_HALF_M, normals=None):
    """Every vertex in the slab at `u`, in palm-frame mm.

    Rows are `(vertex, across_mm, height_mm, along_mm, sheet)` where
    `sheet` is `+1` when the vertex NORMAL points volar (`+N`), `-1` when
    it points dorsal, and `0` when no normals were supplied. Separating
    the shell's two sheets by their own normals is the only classifier
    here that does not need a threshold: a vertex is on the sheet its
    surface faces.
    """
    plane = (u - 1.0) * axis_len_m       # u = 1 is the knuckle centroid
    rows = []
    for i in idx:
        d = hg.sub(co[i], centroid)
        along = hg.dot(d, f)
        if abs(along - plane) <= half_m:
            sheet = 0
            if normals is not None:
                nd = hg.dot(normals[i], n)
                sheet = 1 if nd > 0 else (-1 if nd < 0 else 0)
            rows.append((i, hg.dot(d, s) * 1000.0, hg.dot(d, n) * 1000.0,
                         along * 1000.0, sheet))
    return rows


def face_band(rows, half_span_mm):
    """Rows inside `+/- half_span_mm` of the palm frame's S origin.

    The arch and the knuckle row are features of the palmar and dorsal
    FACES, between the outer knuckles. Measured across the shell's full
    width they are swamped by its lateral rounding, which is not part of
    either.
    """
    return [r for r in rows if abs(r[1]) <= half_span_mm]


def measure_side(mesh, armature, side, shell):    # pragma: no cover
    bones = armature.data.bones
    co = [tuple(v.co) for v in mesh.data.vertices]
    normals = [tuple(v.normal) for v in mesh.data.vertices]
    weights = hs._weights(mesh)
    dom = [hs._dominant(w) for w in weights]
    hand_group = f"{side}Hand"

    f, s, n, centroid = _frame(bones, side)
    wrist = tuple(bones[hand_group].head_local)
    axis_len_m = abs(hg.dot(hg.sub(centroid, wrist), f))

    surface = _dominant_pool(dom, side, with_thumb=False)
    surface_thumb = _dominant_pool(dom, side, with_thumb=True)
    hand_only = [i for i, g in enumerate(dom) if g == hand_group]
    contract_idx = sp.palm_indices(weights, hand_group)

    hand = shell["sides"][side]["hand"]
    spread = hand["index_little_mcp_spread_mm"]

    def sproj(point):
        return hg.dot(hg.sub(point, centroid), s) * 1000.0

    knuckle_s = {d: round(sproj(tuple(bones[f"{side}{d}Proximal"].head_local)), 4)
                 for d in FINGERS}
    half_face = max(abs(v) for v in knuckle_s.values()) + FACE_MARGIN_MM

    # WHAT THE CONTRACT INSTRUMENT ACTUALLY SELECTED. The 8 and the 4 are
    # the whole finding; naming their coordinates is what turns "the
    # sample is small" into "the sample is interior".
    residue = station(co, contract_idx, centroid, f, s, n, 1.0, axis_len_m,
                      normals=normals)
    residue_rows = sorted(
        [{"vertex": r[0], "across_mm": round(r[1], 4),
          "depth_mm": round(r[2], 4), "dominant": dom[r[0]],
          "hand_weight": round(weights[r[0]].get(hand_group, 0.0), 4)}
         for r in residue], key=lambda r: r["across_mm"])
    residue_span = (round(max(r["across_mm"] for r in residue_rows)
                          - min(r["across_mm"] for r in residue_rows), 4)
                    if residue_rows else None)

    def extent(pool, u=1.0):
        rows = station(co, pool, centroid, f, s, n, u, axis_len_m,
                       normals=normals)
        if not rows:
            return {"n": 0, "width_mm": None, "depth_mm": None,
                    "s_min_mm": None, "s_max_mm": None}
        across = [r[1] for r in rows]
        deep = [r[2] for r in rows]
        return {"n": len(rows),
                "width_mm": round(max(across) - min(across), 4),
                "depth_mm": round(max(deep) - min(deep), 4),
                "s_min_mm": round(min(across), 4),
                "s_max_mm": round(max(across), 4)}

    surf = extent(surface)
    surf_t = extent(surface_thumb)

    # ---- the arch, the knuckle row, and the depth, station by station
    stations = []
    for u in PALM_U:
        rows = station(co, surface, centroid, f, s, n, u, axis_len_m,
                       normals=normals)
        if not rows:
            stations.append({"u": u, "n": 0})
            continue
        across = [r[1] for r in rows]
        deep = [r[2] for r in rows]
        band = face_band(rows, half_face)
        volar = profile([(r[1], r[2]) for r in band if r[4] > 0])
        dorsal = profile([(r[1], r[2]) for r in band if r[4] < 0])

        # A dorsal knuckle head stands OUTWARD, which is -N. Heights are
        # negated so `convex_heads` measures prominence in the direction
        # the feature actually rises.
        heads = pg.convex_heads([(x, -y) for x, y in dorsal])
        for h in heads:
            h["nearest_mcp"] = min(
                knuckle_s, key=lambda d: abs(knuckle_s[d] - h["across_mm"]))
            h["mcp_offset_mm"] = round(
                h["across_mm"] - knuckle_s[h["nearest_mcp"]], 4)

        # Proudness. `p2_materials.json` established the shape of this
        # signal on the shoulder: r_max 134.243 against r_mean 56.744,
        # the armband standing proud inside one material. The cuff and
        # gauntlet do the same thing on the hand, and the skin/jewellery
        # separator is REFUSED on this subject, so a station where this
        # ratio is high is a station measuring an accessory.
        cx = hg.median(across)
        cy = hg.median(deep)
        radii = sorted(((a - cx) ** 2 + (d - cy) ** 2) ** 0.5
                       for a, d in zip(across, deep))
        r_med = hg.median(radii)
        r_p90 = radii[max(0, int(round(0.9 * (len(radii) - 1))))]

        stations.append({
            "u": u,
            "n": len(rows),
            "width_mm": round(max(across) - min(across), 4),
            "depth_mm": round(max(deep) - min(deep), 4),
            "face_band_half_mm": round(half_face, 4),
            "volar_columns": len(volar),
            "dorsal_columns": len(dorsal),
            "volar_arch": pg.arch_depth(volar),
            "dorsal_arch": pg.arch_depth(dorsal),
            "dorsal_heads": heads,
            "dorsal_head_count": len(heads),
            "r_median_mm": round(r_med, 4),
            "r_p90_mm": round(r_p90, 4),
            "proud_ratio": round(r_p90 / r_med, 4) if r_med else None,
            "volar_profile": [[round(x, 3), round(y, 3)] for x, y in volar],
            "dorsal_profile": [[round(x, 3), round(y, 3)] for x, y in dorsal],
        })

    ok = [st for st in stations if st.get("n")]
    widths = [st["width_mm"] for st in ok]
    depths = [st["depth_mm"] for st in ok]

    # `palm_length_P_mm` is STALE and its own contract entry says what
    # would settle it: "re-measure P in the palm frame". Measured here as
    # EVIDENCE FOR THE LEAD over the HAND-DOMINANT pool only -- the
    # finger-inclusive pool spans the whole hand plus its digits, which
    # is not P and must not be reported as if it were. Nothing is
    # repointed; the contract's `do_not` is explicit and is obeyed.
    along_hand = [hg.dot(hg.sub(co[i], centroid), f) * 1000.0
                  for i in hand_only]
    along_all = [hg.dot(hg.sub(co[i], centroid), f) * 1000.0 for i in surface]

    return {
        "frame": {"F": [round(v, 6) for v in f],
                  "S": [round(v, 6) for v in s],
                  "N": [round(v, 6) for v in n],
                  "knuckle_centroid": [round(v, 6) for v in centroid],
                  "hand_axis_mm": round(axis_len_m * 1000.0, 4),
                  "N_is_volar_per_contract": True,
                  "N_sign_source": ("limb_shell_probe.palm_frame flips n "
                                    "until dot(wrist - centroid, n) >= 0; "
                                    "contracts/hand-topology #/palm_frame "
                                    "declares that +N is volar")},
        "contract_instrument": {
            "mcp_outer_width_mm": hand["mcp_outer_width_mm"],
            "mcp_outer_depth_mm": hand["mcp_outer_depth_mm"],
            "mcp_depth_over_width": hand["mcp_depth_over_width"],
            "palm_verts_selected": hand["palm_verts_selected"],
            "floor_sweep": hand["floor_sweep"],
            "index_little_mcp_spread_mm": spread,
            "hand_bone_mm": hand["hand_bone_mm"],
            "selected_in_mcp_slab": len(residue),
            "selected_across_span_mm": residue_span,
            "selected_rows": residue_rows,
        },
        "surface_instrument": {
            "pool_fingers": len(surface),
            "pool_with_thumb": len(surface_thumb),
            "pool_hand_only": len(hand_only),
            "mcp_surface_width_mm": surf["width_mm"],
            "mcp_surface_depth_mm": surf["depth_mm"],
            "mcp_surface_n": surf["n"],
            "mcp_surface_s_min_mm": surf["s_min_mm"],
            "mcp_surface_s_max_mm": surf["s_max_mm"],
            "mcp_surface_width_with_thumb_mm": surf_t["width_mm"],
            "mcp_surface_n_with_thumb": surf_t["n"],
            "tissue_outside_index_mm": (
                round(abs(surf["s_min_mm"] - knuckle_s["Index"]), 4)
                if surf["s_min_mm"] is not None else None),
            "tissue_outside_little_mm": (
                round(abs(surf["s_max_mm"] - knuckle_s["Little"]), 4)
                if surf["s_max_mm"] is not None else None),
        },
        "spread_containment": {
            "spread_mm": spread,
            "index_S_mm": knuckle_s["Index"],
            "middle_S_mm": knuckle_s["Middle"],
            "little_S_mm": knuckle_s["Little"],
            "middle_offset_from_S_midpoint_mm": round(
                knuckle_s["Middle"]
                - 0.5 * (knuckle_s["Index"] + knuckle_s["Little"]), 4),
            "contract_requires": ("mcp_outer_width_mm > "
                                  "index_little_mcp_spread_mm, strictly "
                                  "(#/features/mcp_topology)"),
            "contract_instrument_margin_mm": (
                round(hand["mcp_outer_width_mm"] - spread, 4)
                if hand["mcp_outer_width_mm"] is not None and spread else None),
            "surface_instrument_margin_mm": (
                round(surf["width_mm"] - spread, 4)
                if surf["width_mm"] is not None and spread else None),
        },
        "stations": stations,
        "width_monotone_violations": pg.monotone_non_increasing(
            list(reversed(widths))),
        "depth_monotone_violations": pg.monotone_non_decreasing(depths),
        "palm_frame_spans_mm": {
            "hand_dominant_along_F": (round(max(along_hand) - min(along_hand), 4)
                                      if along_hand else None),
            "hand_plus_fingers_along_F": (round(max(along_all) - min(along_all), 4)
                                          if along_all else None),
            "note": ("EVIDENCE ONLY, and NEITHER of these is "
                     "palm_length_P_mm. P was measured in the palm frame "
                     "on a 106.033 mm Hand bone and is STALE; its "
                     "contract entry's do_not forbids repointing "
                     "palm_length_mm_reference, and nothing here "
                     "repoints it. The hand-dominant span is reported "
                     "because the finger-inclusive span covers the hand "
                     "AND its digits, which is a different quantity "
                     "again -- and this design space already has a "
                     "recorded numeric collision at 104 mm."),
        },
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

    shell = sp.measure(mesh, arm)

    rec = {"schema": "af-palm-probe/1",
           "subject": args.blend,
           "mesh": {"name": mesh.name,
                    "vertices": len(mesh.data.vertices),
                    "polygons": len(mesh.data.polygons),
                    "triangles": hs.tri_count(mesh)},
           "shape_key_blocks": (len(mesh.data.shape_keys.key_blocks)
                                if mesh.data.shape_keys else 0),
           "profile_bucket_mm": PROFILE_BUCKET_MM,
           "station_half_mm": STATION_HALF_M * 1000.0,
           "palm_weight_floor": sp.PALM_WEIGHT_FLOOR,
           "sides": {}}
    for side in SIDES:
        rec["sides"][side] = measure_side(mesh, arm, side, shell)

    lw = rec["sides"]["Left"]["contract_instrument"]["mcp_outer_width_mm"]
    rw = rec["sides"]["Right"]["contract_instrument"]["mcp_outer_width_mm"]
    ls = rec["sides"]["Left"]["surface_instrument"]["mcp_surface_width_mm"]
    rs = rec["sides"]["Right"]["surface_instrument"]["mcp_surface_width_mm"]
    rec["bilateral"] = {
        "mcp_outer_width_disagreement_mm": pg.bilateral_disagreement_mm(lw, rw),
        "mcp_surface_width_disagreement_mm":
            pg.bilateral_disagreement_mm(ls, rs),
        "why_this_is_the_discriminator": (
            "the rig's bones mirror to 0.0001 mm, so a bilateral "
            "disagreement in a shell quantity is either a real mesh "
            "asymmetry or an under-sampling. An instrument that "
            "disagrees with itself across the midline by an order of "
            "magnitude more than another instrument on the same slab is "
            "the one measuring its selector."),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print("PALM_PROBE_OK")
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
