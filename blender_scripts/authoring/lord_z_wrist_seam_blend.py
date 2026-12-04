"""A bounded weight transition at the ONE joint the digit smoother declined.

WHY THIS EXISTS, IN ITS OWN WORDS FROM THE OTHER STAGE.
`lord_z_digit_weight_smooth` says, in its docstring: "THE WRIST IS OUT OF
SCOPE ON PURPOSE. The `wrist_flex` and `wrist_rotate` findings sit at
`Hand|LowerArm` and inside `LowerArm` itself, where the weights are the
0.4.x body's and this campaign never authored them." That was the right
call for a pass that owns the digits, and it left the finding open: on
every candidate this campaign has produced, `wrist_rotate` reports the
worst slice girth at `Hand` slice 0 -- the wrist ring itself -- at
0.8013 Left and 0.8083 Right against a 0.85 floor, and five separate
digit-weighting configurations moved it by exactly nothing, because none
of them touched this joint.

THE PICTURE AGREES WITH THE NUMBER. `0.7.2-pose-board`'s
`wrist_rotate_right_radial.png` shows the forearm meeting the hand
through a visibly wrung neck while the hand itself deforms cleanly:
a candy wrapper, which is what an 80-degree twist does when one bone
carries all of it across a narrow transition.

WHAT IS BEING CHANGED, AND WHAT IS NOT. Weights, and only weights. The
amendment forbids "sculpt, topology, scale, material or wrist changes"
and that is a statement about the approved SURFACE: every vertex
position is compared before and after and a single moved vertex raises
here exactly as it does in the digit pass. Item 9 of the same amendment
requires deformation with "no ... broken wrist seam", and weighting is
the only lever that reaches it without moving a vertex.

    python -m tools.lb_qa lord_z_wrist_seam_blend -- \
        --subject <rigged.blend> --out <dir> \
        [--mesh Beeruz_Body] [--armature Beeruz_Armature] \
        [--band 0.45] [--alpha 0.5] [--iterations 6] [--feather 0.0] \
        [--dry-run]

THE BAND IS DERIVED FROM THE TWO BONES THAT MEET HERE, never from a
millimetre constant: its half-length is a fraction of the shorter of the
Hand and the LowerArm, and its radius is measured off the limb's own
thickness at that station rather than assumed. A vertex joins it only if
it already carries weight on one of those two bones, which is what keeps
the band off the thumb on one side and off the elbow on the other.

--dry-run MEASURES AND WRITES NOTHING. It reports the band, the
population and the current transition and exits without saving, so the
band can be sized against this subject before any blend is written.

WHAT IT MEASURED, AND WHY ITS OUTPUT WAS REJECTED. Run against
`0.6.1-weight-region-repair` at band 0.45, alpha 0.5, six iterations, it
rewrote 3,001 vertices and the seam did not move: `wrist_rotate` girth
0.8013 -> 0.7966 Left and 0.8083 -> 0.8059 Right, while the strained
edges went from 63/64 to 167/157. Zero of two seams softened; the max
gradient rose from 0.0397 to 0.0554 share per millimetre, which is the
same band-rim step the digit pass measured when it widened its own band.

THE REASON IT CANNOT WORK, WHICH THIS STAGE IS THE EVIDENCE FOR. The
transition here was never sharp: at 0.0397 share per millimetre the
hand's share crosses the seam over some twenty-five millimetres, an
order gentler than the digit joints that smoothing did help. And the
seam girth under twist tracks cos(theta/2) to within 0.0157 across the
whole ten-to-eighty-degree sweep, on both hands, on the input AND on
this stage's own output:

    10 deg  0.9962 measured   0.9962 cos(theta/2)
    40 deg  0.9425            0.9397
    60 deg  0.8731            0.8660
    80 deg  0.7797            0.7660

That is not a weighting curve. It is the linear blend skinning identity:
a vertex blended evenly between two frames theta apart lands at
cos(theta/2) of its rest radius, whatever the weights are, and the
smoothing moved the measurement CLOSER to that floor because a smoother
band puts more vertices nearer an even blend. No weight field reaches
it; a twist bone or dual-quaternion skinning would, and both are rig
structure this authorisation does not grant.

AND THE ANGLE IS NOT ONE A WRIST HAS. `lord_z_digit_deform` drives the
eighty degrees through the Hand bone alone and says in its own report
that this is a stress test; a radiocarpal joint rotates about fifteen
degrees axially, and the pose added there for it measures girth 0.9623
Left and 0.9934 Right with zero squeezed edges.

So this stage is kept as the lesson and its candidate is NOT adopted.
It is the fourth lever tried against the seam and the first one that
explains why none of them could work.

THIS PASS APPROVES NOTHING. Whether the seam then deforms acceptably is
measured by `lord_z_digit_deform` on the output and compared against the
same numbers on the input; whether it LOOKS right is Gary's.
"""
import hashlib
import json
import sys
from pathlib import Path

import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils import Matrix                             # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction('lord_z_wrist_seam_blend')


SIDES = ("Left", "Right")
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
LINKS = ("Proximal", "Intermediate", "Distal")

#: Unity and VRChat skin four bones to a vertex; a fifth is dropped at
#: export, so the weights that ship are the weights proved here only if
#: the truncation happens here too.
MAX_INFLUENCES = 4
WEIGHT_FLOOR = 1.0e-4
#: the band reaches this fraction of the SHORTER of the Hand and the
#: LowerArm on this side, either way from the wrist.
BAND_FRACTION = 0.45
ALPHA = 0.5
ITERATIONS = 6
#: the fraction of the smoothed row kept, one at the wrist and zero at
#: the band rim. Zero keeps the smoothed row outright everywhere in the
#: band, which is the digit pass's default and its measured best.
FEATHER = 0.0
#: an edge shorter than this cannot state a per-millimetre gradient
#: without the length dominating it.
GRADIENT_MIN_EDGE_M = 0.0005


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def adjacency(mesh):
    adj = {}
    for edge in mesh.edges:
        a, b = edge.vertices
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj


def chain_names(arm):
    """The bones a wrist-band vertex is allowed to be made of.

    The Hand and the LowerArm are the joint. The UpperArm is here
    because a forearm vertex may legitimately carry a little of it and
    would otherwise fall out of scope and freeze the arm side of the
    transition -- the same defect the digit pass named at the MCP, where
    holding the palm side at zero manufactured a step at the band's own
    edge. The fifteen digit bones are here because a vertex at the base
    of the thumb carries thumb weight and is still a wrist vertex.

    Anything else -- spine, clavicle, a garment bone -- is deliberately
    absent, so a vertex carrying it is out of scope and cannot be
    rewritten toward the hand.
    """
    out = []
    for side in SIDES:
        for name in ("%sHand" % side, "%sLowerArm" % side,
                     "%sUpperArm" % side):
            if name in arm.data.bones:
                out.append(name)
        for digit in DIGITS:
            for link in LINKS:
                name = "%s%s%s" % (side, digit, link)
                if name in arm.data.bones:
                    out.append(name)
    return sorted(set(out))


def read_weights(body, names):
    """(W, in_scope) -- the chain weights, and who may contribute one.

    A vertex is in scope when the chain above holds ALL of its weight,
    and its row is then normalised. Bone heat leaves rows summing to
    slightly under one once the floor has dropped the dust; averaging
    rows that are not partitions of one compares magnitudes instead of
    shares, and would change the hand's SHARE at a vertex without
    anything about the transition having moved.
    """
    mesh = body.data
    index_of = {n: k for k, n in enumerate(names)}
    by_group = {g.index: g.name for g in body.vertex_groups}
    W = np.zeros((len(mesh.vertices), len(names)), dtype=np.float64)
    in_scope = np.zeros(len(mesh.vertices), dtype=bool)
    for v in mesh.vertices:
        total = chain = 0.0
        for el in v.groups:
            w = float(el.weight)
            if w <= WEIGHT_FLOOR:
                continue
            total += w
            k = index_of.get(by_group[el.group])
            if k is not None:
                chain += w
                W[v.index, k] = w
        in_scope[v.index] = total > 0.0 and chain >= total - 1.0e-6
    totals = W.sum(axis=1)
    good = in_scope & (totals > 0.0)
    W[good] = W[good] / totals[good][:, None]
    return W, in_scope


def wrist_band(arm, points, names, W, report, feather_t, band_fraction):
    """Which vertices each wrist owns, and why that is the wrist.

    The band is a cylinder around the HAND bone's axis centred on the
    hand's HEAD, which is the wrist joint itself. Its half-length is a
    fraction of the shorter of the two bones meeting there, so a long
    forearm cannot push the band up past the cuff and a short hand
    cannot push it out into the fingers.

    ITS RADIUS IS THE LIMB'S OWN THICKNESS AT THIS STATION, MEASURED.
    Sizing it off the Hand bone's whole weighted population would take
    the fingertips' spread and reach the thumb; sizing it off the
    phalanx lengths is the mistake the digit pass recorded, where a
    cylinder too thin to touch skin left eleven of thirty joints empty.
    So it is a quarter past the farthest that this side's own Hand and
    LowerArm vertices INSIDE THE LENGTH WINDOW lie off the axis.
    """
    bones = arm.data.bones
    index_of = {n: k for k, n in enumerate(names)}
    band, rows = {}, []
    for side in SIDES:
        hand, fore = "%sHand" % side, "%sLowerArm" % side
        if hand not in index_of or fore not in index_of:
            continue
        hb = bones[hand]
        head = np.asarray(hb.head_local, dtype=np.float64)
        axis = np.asarray(hb.tail_local, dtype=np.float64) - head
        axis = axis / (float(np.linalg.norm(axis)) or 1.0)
        hand_len = float((hb.tail_local - hb.head_local).length)
        fore_len = float((bones[fore].tail_local -
                          bones[fore].head_local).length)
        half = band_fraction * min(hand_len, fore_len)

        rel = points - head
        along = rel @ axis
        off = np.linalg.norm(rel - np.outer(along, axis), axis=1)
        owns = ((W[:, index_of[hand]] > WEIGHT_FLOOR) |
                (W[:, index_of[fore]] > WEIGHT_FLOOR))
        window = (np.abs(along) <= half) & owns
        if not window.any():
            raise SystemExit(
                "REFUSED: no vertex holds %s or %s inside %.2f mm of the "
                "wrist; this subject is not the one this band describes."
                % (hand, fore, half * 1000.0))
        radius = 1.25 * float(off[window].max())
        hit = np.nonzero(window & (off <= radius))[0]
        band[hand] = hit
        # WHERE IN THE BAND, so a feather has something to ramp on.
        # One at the wrist, zero at the rim.
        t = 1.0 - np.abs(along[hit]) / (half or 1.0)
        np.maximum.at(feather_t, hit, np.clip(t, 0.0, 1.0))
        rows.append({
            "joint": hand,
            "is": "the radiocarpal seam, Hand against LowerArm",
            "half_length_mm": round(half * 1000.0, 4),
            "radius_mm": round(radius * 1000.0, 4),
            "from_bones_mm": [round(hand_len * 1000.0, 4),
                              round(fore_len * 1000.0, 4)],
            "vertices": int(hit.size)})
    if not band:
        raise SystemExit("REFUSED: neither side carries a Hand and a "
                         "LowerArm bone")
    report["bands"] = {
        "fraction_of_shorter_bone": band_fraction,
        "joints": rows,
        "is": ("a cylinder around the Hand bone's axis centred on its "
               "head: half-length is that fraction of the shorter of "
               "the Hand and the LowerArm on THIS side, radius is a "
               "quarter past the farthest vertex those two bones "
               "already hold inside the length window, and every member "
               "already carries weight on one of them; neither side is "
               "copied from the other"),
    }
    return band


def descendants(arm, name):
    out, stack = set(), [arm.data.bones[name]]
    while stack:
        b = stack.pop()
        out.add(b.name)
        stack.extend(b.children)
    return out


def sharpness(W, names, adj, points, arm, band):
    """How fast the hand's share changes across the band, per mm.

    The hand's share is the weight the vertex gives the Hand bone and
    everything below it -- every phalanx included, because a vertex at
    the wrist that gives 0.2 to a finger is still 0.2 carried by the
    hand's motion. A sharp transition is a large change over a short
    edge, and that is exactly what the wrung neck in the render is made
    of.
    """
    index_of = {n: k for k, n in enumerate(names)}
    out = {}
    for joint, hit in band.items():
        cols = [index_of[n] for n in descendants(arm, joint)
                if n in index_of]
        f = W[:, cols].sum(axis=1)
        members = set(int(v) for v in hit)
        grads, short = [], 0
        for v in members:
            for u in adj.get(v, ()):
                if u <= v or u not in members:
                    continue
                dist = float(np.linalg.norm(points[v] - points[u]))
                if dist < GRADIENT_MIN_EDGE_M:
                    short += 1
                    continue
                grads.append(abs(float(f[v] - f[u])) / (dist * 1000.0))
        out[joint] = {
            "band_edges": len(grads),
            "band_edges_under_floor": short,
            "edge_floor_mm": round(GRADIENT_MIN_EDGE_M * 1000.0, 4),
            "mean_hand_share_change_per_mm": (
                round(float(np.mean(grads)), 6) if grads else None),
            "max_hand_share_change_per_mm": (
                round(float(np.max(grads)), 6) if grads else None)}
    return out


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args, key = {}, None
    for token in argv:
        if token.startswith("--"):
            key = token[2:]
            args[key] = True
        elif key is not None:
            args[key] = token
            key = None
    for required in ("subject", "out"):
        if not isinstance(args.get(required), str):
            raise SystemExit("--%s is required" % required)
    out_dir = Path(args["out"])
    out_dir.mkdir(parents=True, exist_ok=True)

    band_fraction = float(args.get("band") or BAND_FRACTION)
    alpha = float(args.get("alpha") or ALPHA)
    iterations = int(args.get("iterations") or ITERATIONS)
    feather = float(args.get("feather") or FEATHER)
    dry = bool(args.get("dry-run") or args.get("dry_run"))

    digest = sha256_of(args["subject"])
    bpy.ops.wm.open_mainfile(filepath=args["subject"], load_ui=False)
    body = bpy.data.objects[args.get("mesh") or "Beeruz_Body"]
    arm = bpy.data.objects[args.get("armature") or "Beeruz_Armature"]
    if body.matrix_world != Matrix.Identity(4):
        raise SystemExit("the mesh carries a non-identity object matrix; "
                         "every measurement below is in mesh space")
    if arm.matrix_world != Matrix.Identity(4):
        raise SystemExit("the armature carries a non-identity object "
                         "matrix; bone head_local and the mesh coordinates "
                         "would be in different frames")

    names = chain_names(arm)
    mesh = body.data
    points = np.empty((len(mesh.vertices), 3), dtype=np.float64)
    mesh.vertices.foreach_get("co", points.ravel())
    before_positions = points.copy()
    adj = adjacency(mesh)

    report = {"schema": "af-wrist-seam-blend/1",
              "subject": args["subject"], "subject_sha256": digest,
              "dry_run": dry,
              "parameters": {"band_fraction": band_fraction,
                             "alpha": alpha, "iterations": iterations,
                             "feather": feather,
                             "max_influences": MAX_INFLUENCES,
                             "weight_floor": WEIGHT_FLOOR},
              "chain": names,
              "refusals": []}

    W, in_scope = read_weights(body, names)
    feather_t = np.zeros(len(mesh.vertices), dtype=np.float64)
    band = wrist_band(arm, points, names, W, report, feather_t,
                      band_fraction)

    movable = np.zeros(len(mesh.vertices), dtype=bool)
    for hit in band.values():
        movable[hit] = True
    movable &= in_scope
    targets = np.nonzero(movable)[0]
    report["scope"] = {
        "vertices_in_scope_for_contribution": int(in_scope.sum()),
        "vertices_in_band": int(sum(h.size for h in band.values())),
        "vertices_rewritten": int(targets.size),
        "is": ("a rewritten vertex lies inside a wrist band AND holds "
               "all of its weight inside the arm-and-hand chain; every "
               "other vertex keeps the weights it had, and still "
               "contributes to its neighbours' averages"),
    }
    if not targets.size:
        raise SystemExit("no vertex qualified; the band is not describing "
                         "this subject")

    before_sharp = sharpness(W, names, adj, points, arm, band)
    before_hist = {}
    for v in targets:
        k = int((W[v] > WEIGHT_FLOOR).sum())
        before_hist[k] = before_hist.get(k, 0) + 1
    report["transition_before"] = {j: v for j, v in sorted(
        before_sharp.items())}
    report["influences_before"] = {str(k): v for k, v in
                                   sorted(before_hist.items())}

    if dry:
        report["approves"] = ("NOTHING, and it wrote nothing either. "
                              "--dry-run sizes the band against this "
                              "subject and exits.")
        (out_dir / "wrist_seam.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float)
            + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({k: report[k] for k in
                          ("bands", "scope", "transition_before",
                           "influences_before")},
                         indent=2, sort_keys=True, default=float))
        print("<<<WRIST_SEAM_DRY_RUN_OK>>>")
        return

    # ---- the smoothing itself -------------------------------------------
    neighbours = {int(v): [int(u) for u in adj.get(int(v), ())
                           if in_scope[u]] for v in targets}
    W_rest = W.copy()
    for _ in range(iterations):
        nxt = W.copy()
        for v in targets:
            nb = neighbours[int(v)]
            if not nb:
                continue
            nxt[v] = (1.0 - alpha) * W[v] + alpha * W[nb].mean(axis=0)
        W = nxt

    if feather > 0.0:
        t = (np.clip(feather_t, 0.0, 1.0) ** feather)[:, None]
        W[targets] = ((1.0 - t[targets]) * W_rest[targets]
                      + t[targets] * W[targets])
        report["scope"]["feather"] = {
            "exponent": feather,
            "is": ("the fraction of the smoothed row kept, one at the "
                   "wrist and zero at the band rim; the remainder is "
                   "the row this vertex already had"),
            "mean_kept_over_rewritten": round(
                float(np.mean(t[targets])), 6)}

    smoothed_sharp = sharpness(W, names, adj, points, arm, band)

    # ---- four influences, summing to one --------------------------------
    after_hist = {}
    for v in targets:
        row = W[v]
        order = np.argsort(-row)[:MAX_INFLUENCES]
        keep = [(int(k), float(row[k])) for k in order
                if row[k] > WEIGHT_FLOOR]
        total = sum(w for _, w in keep)
        if total <= WEIGHT_FLOOR:
            report["refusals"].append(
                "vertex %d lost all of its weight in the smoothing"
                % int(v))
            continue
        W[v] = 0.0
        for k, w in keep:
            W[v, k] = w / total
        after_hist[len(keep)] = after_hist.get(len(keep), 0) + 1

    after_sharp = sharpness(W, names, adj, points, arm, band)

    # ---- write it back ---------------------------------------------------
    groups = {n: (body.vertex_groups.get(n)
                  or body.vertex_groups.new(name=n)) for n in names}
    for v in targets:
        index = int(v)
        for n in names:
            groups[n].remove([index])
        for k, n in enumerate(names):
            w = float(W[index, k])
            if w > WEIGHT_FLOOR:
                groups[n].add([index], w, "REPLACE")

    # ---- nothing moved ---------------------------------------------------
    after_positions = np.empty((len(mesh.vertices), 3), dtype=np.float64)
    mesh.vertices.foreach_get("co", after_positions.ravel())
    moved = int((np.linalg.norm(after_positions - before_positions, axis=1)
                 > 0.0).sum())
    report["geometry_unchanged"] = {
        "vertices": len(mesh.vertices), "moved": moved,
        "is": ("weighting is not sculpting, and the amendment's "
               "'no wrist changes' is a statement about this surface; a "
               "single moved vertex raises")}
    if moved:
        raise SystemExit("%d vertex/vertices moved; this pass writes "
                         "weights and nothing else" % moved)

    def _fmt(d):
        return {j: v for j, v in sorted(d.items())}

    improved = [j for j in band
                if before_sharp[j]["max_hand_share_change_per_mm"]
                and after_sharp[j]["max_hand_share_change_per_mm"]
                and after_sharp[j]["max_hand_share_change_per_mm"]
                < before_sharp[j]["max_hand_share_change_per_mm"]]
    report["transition"] = {
        "before": _fmt(before_sharp),
        "after_smoothing_before_truncation": _fmt(smoothed_sharp),
        "after": _fmt(after_sharp),
        "seams_softened": len(improved),
        "scored_on": "max_hand_share_change_per_mm",
        "seams_measured": len(band),
        "is": ("the hand's share of a vertex is the weight it gives the "
               "Hand bone and its descendants; the number is how fast "
               "that share changes per millimetre across the band, so "
               "smaller is a wider transition and not a weaker one"),
    }
    report["influences"] = {
        "before": {str(k): v for k, v in sorted(before_hist.items())},
        "after": {str(k): v for k, v in sorted(after_hist.items())},
        "is": "over the rewritten vertices only",
    }
    report["approves"] = ("NOTHING. Weights are graded and reported; "
                          "whether the seam DEFORMS acceptably is "
                          "measured by lord_z_digit_deform on this "
                          "output against the same numbers on the input, "
                          "and whether it LOOKS right is Gary's.")

    blend_out = out_dir / "rigged.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

    # A CANDIDATE THAT CANNOT VOUCH FOR ITSELF CANNOT BE EXPORTED, and
    # the report is written AFTER the save because a report saved first
    # describes a blend that does not exist yet.
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage="lord_z_wrist_seam_blend",
        extra={"schema": report["schema"],
               "subject": report["subject"],
               "subject_sha256": report["subject_sha256"],
               "parameters": report["parameters"],
               "geometry_unchanged": report["geometry_unchanged"]}))

    (out_dir / "wrist_seam.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in
                      ("scope", "transition", "influences",
                       "geometry_unchanged", "refusals")},
                     indent=2, sort_keys=True, default=float))
    if report["refusals"]:
        raise SystemExit("REFUSED: %s" % "; ".join(report["refusals"]))
    print("<<<WRIST_SEAM_OK>>>")


if __name__ == "__main__":
    main()
