"""A bounded weight transition at the fifteen digit joints per hand.

THE GEOMETRY IS NOT TOUCHED AND MAY NOT BE. The amendment forbids a
sculpt, a topology change, a scale change, a material change and a wrist
change; it does not forbid weighting, and weighting is the only lever
that moves deformation without moving a vertex. Every position in the
subject is compared before and after and a single moved vertex raises.

WHY THIS EXISTS. `lord_z_digit_rig` weights the hand island with
`ARMATURE_AUTO` -- bone heat, the same generic baseline the head got,
and `CLAUDE.md` records what comes next: "a generic baseline is allowed.
When the generic result fails region quality, author a REGION-SPECIFIC
OVERRIDE and retain the lesson." Bone heat hands a joint a narrow
transition: one ring of vertices is almost wholly the parent, the next
almost wholly the child. Rotate the child ninety-five degrees and the
edge between those two rings is the only thing absorbing the fold, so it
collapses. `lord_z_digit_deform` measured exactly that on the fist -- a
6.36 mm rest edge posed at 0.16 mm across
`MiddleDistal|MiddleIntermediate` -- with the slice girths, the clipping
depths and the seam all inside their floors. That is a transition that
is too sharp, not a chain that is wrong.

THE BAND IS DERIVED FROM THE BONES IT SMOOTHS, not from a millimetre
constant. Each joint's radius is a declared fraction of the shorter of
the two phalanges meeting there, so a little finger's distal joint gets
a small band and an index proximal joint a larger one, and no digit
inherits another digit's scale.

THE WRIST IS OUT OF SCOPE ON PURPOSE. The `wrist_flex` and
`wrist_rotate` findings sit at `Hand|LowerArm` and inside `LowerArm`
itself, where the weights are the 0.4.x body's and this campaign never
authored them. Smoothing there would edit weighting the digit rig does
not own, so the band is built around the thirty digit joints only and
the wrist findings are reported as untouched rather than quietly
changed.

    python -m tools.lb_qa lord_z_digit_weight_smooth -- \
        --subject <rigged.blend> --rig <digit_rig.json> --out <dir> \
        [--mesh Beeruz_Body] [--armature Beeruz_Armature] \
        [--band 0.5] [--alpha 0.5] [--iterations 4]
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

assert_inherited_transaction('lord_z_digit_weight_smooth')


DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
LINKS = ("Proximal", "Intermediate", "Distal")
SIDES = ("Left", "Right")

#: Unity and VRChat skin four bones to a vertex. A fifth is dropped at
#: export, so the weights that ship are the weights proved here only if
#: the truncation happens here too.
MAX_INFLUENCES = 4
WEIGHT_FLOOR = 1.0e-4
#: a joint's band reaches this fraction of the SHORTER of the two
#: phalanges that meet there, measured on this digit of this hand.
BAND_FRACTION = 0.5
#: how much of each pass is the neighbourhood average. One is a full
#: Laplacian step and loses the bone's authority; zero is a no-op.
ALPHA = 0.5
ITERATIONS = 4
#: HOW MUCH OF THE SMOOTHED FIELD IS KEPT, AS A FUNCTION OF WHERE IN
#: THE BAND THE VERTEX SITS. Zero is the original behaviour and the
#: default: every band member takes the smoothed row outright, and
#: the vertex just outside the band keeps the row bone heat gave it,
#: so the band RIM is a step the smoothing itself put there. Widening
#: the band then moves that step instead of removing it -- measured:
#: band 0.5 -> 0.9 took the fist from 448 failing edges to 541. With
#: the feather on, the kept fraction ramps from one at the joint to
#: zero at the rim, so the band can be as wide as the fold needs and
#: still meet the frozen surface at its own value.
FEATHER = 0.0
#: a CHANGE PER MILLIMETRE NEEDS A MILLIMETRE. `lord_z_digit_deform`
#: already had to learn this on the strain ratios -- 72 of its edges are
#: shorter than half a millimetre and one is sub-micron, and a ratio
#: standing on a denominator like that reports arithmetic rather than
#: skin. The transition gradients below are scored on edges at or over
#: this length, the same floor, for the same reason.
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


def read_weights(body, names):
    """(W, in_scope) -- the chain weights, and who may contribute one.

    A vertex is in scope when the chain holds ALL of its weight. A
    forearm vertex sitting wholly in `LowerArm` qualifies and never
    matters, because the band below never reaches it; a body vertex
    carrying spine or clavicle weight does not, so no smoothing step can
    dilute a band vertex toward a bone outside this hand.
    """
    mesh = body.data
    index_of = {n: k for k, n in enumerate(names)}
    by_group = {g.index: g.name for g in body.vertex_groups}
    W = np.zeros((len(mesh.vertices), len(names)), dtype=np.float64)
    in_scope = np.zeros(len(mesh.vertices), dtype=bool)
    for v in mesh.vertices:
        total = 0.0
        chain = 0.0
        for el in v.groups:
            w = float(el.weight)
            if w <= WEIGHT_FLOOR:
                continue
            total += w
            name = by_group[el.group]
            k = index_of.get(name)
            if k is not None:
                chain += w
                W[v.index, k] = w
        in_scope[v.index] = total > 0.0 and chain >= total - 1.0e-6
    # A ROW IS A PARTITION OF ONE, AND AVERAGING ROWS THAT ARE NOT
    # COMPARES MAGNITUDES INSTEAD OF SHARES. Bone heat leaves rows that
    # sum to slightly less than one once the floor has dropped the dust;
    # a neighbour summing to 0.98 would then drag a target's total down
    # and change the child's SHARE without anything about the transition
    # having moved. Every scoped row is normalised once, here.
    totals = W.sum(axis=1)
    good = in_scope & (totals > 0.0)
    W[good] = W[good] / totals[good][:, None]
    return W, in_scope


def joint_bands(arm, points, names, W, report, FEATHER_T):
    """Which vertices each of the thirty digit joints owns, and why.

    A joint is the HEAD of a Proximal, Intermediate or Distal bone: the
    MCP, the PIP and the DIP, and on the thumb the MCP and its two
    interphalangeal joints.

    THE BAND IS A LENGTH OF THE DIGIT, NOT A BALL AROUND THE JOINT. The
    first version of this took every vertex within a radius of the
    joint's head and caught nothing: a joint head sits on the bone axis
    and the skin is a finger's half-thickness away from it, so a sphere
    sized by the phalanx never reaches the surface it is meant to
    smooth -- eleven of the thirty joints came back with zero vertices
    and four with fewer than five. The band is therefore a cylinder
    around the child bone's axis, centred on the joint, and a vertex
    joins it only if it already carries weight on one of the two bones
    that meet there, which is what keeps one finger's band off its
    neighbour.
    """
    bones = arm.data.bones
    index_of = {n: k for k, n in enumerate(names)}
    rows, band = [], {}
    for side in SIDES:
        for digit in DIGITS:
            chain = ["%s%s%s" % (side, digit, link) for link in LINKS]
            lengths = {n: float((bones[n].tail_local -
                                 bones[n].head_local).length)
                       for n in chain}
            for k, name in enumerate(chain):
                bone = bones[name]
                head = np.asarray(bone.head_local, dtype=np.float64)
                axis = np.asarray(bone.tail_local, dtype=np.float64) - head
                axis = axis / (float(np.linalg.norm(axis)) or 1.0)
                parent = chain[k - 1] if k else "%sHand" % side
                radius = BAND_FRACTION * min(
                    lengths[name],
                    lengths[parent] if parent in lengths else lengths[name])
                rel = points - head
                along = rel @ axis
                off = np.linalg.norm(rel - np.outer(along, axis), axis=1)
                # THE HALF-LENGTH IS A FRACTION OF THE PHALANX; THE
                # RADIUS IS THE DIGIT'S OWN THICKNESS. Sizing the
                # cylinder's radius by the phalanx too left eight joints
                # with no vertices at all -- a little finger's distal
                # phalanx is 18 mm and half of that does not reach skin
                # that sits a finger's half-thickness off the axis. So
                # the radius is measured: how far off its own axis the
                # child bone's own weighted vertices actually lie, with
                # a quarter more to catch the ring beyond them.
                own_child = W[:, index_of[name]] > WEIGHT_FLOOR
                rcap = (1.25 * float(off[own_child].max())
                        if own_child.any() else radius)
                owns = ((W[:, index_of[name]] > WEIGHT_FLOOR) |
                        (W[:, index_of[parent]] > WEIGHT_FLOOR)
                        if parent in index_of else
                        W[:, index_of[name]] > WEIGHT_FLOOR)
                hit = np.nonzero((np.abs(along) <= radius) &
                                 (off <= rcap) & owns)[0]
                band[name] = hit
                # WHERE IN THE BAND, so the feather has something to ramp
                # on. One at the joint, zero at the rim, per joint; a
                # vertex inside two bands keeps the larger, because the
                # joint that claims it most is the fold it belongs to.
                if hit.size:
                    t = 1.0 - np.abs(along[hit]) / (radius or 1.0)
                    np.maximum.at(FEATHER_T, hit, np.clip(t, 0.0, 1.0))
                rows.append({
                    "joint": name,
                    "is": ({"Proximal": "MCP", "Intermediate": "IP",
                            "Distal": "IP2"}
                           if digit == "Thumb" else
                           {"Proximal": "MCP", "Intermediate": "PIP",
                            "Distal": "DIP"})[name.split(digit)[-1]],
                    "half_length_mm": round(radius * 1000.0, 4),
                    "radius_mm": round(rcap * 1000.0, 4),
                    "from_phalanges_mm": [
                        round(lengths[name] * 1000.0, 4),
                        round(lengths.get(parent, lengths[name]) * 1000.0, 4)],
                    "vertices": int(hit.size)})
    report["bands"] = {
        "fraction_of_shorter_phalanx": BAND_FRACTION,
        "joints": rows,
        "is": ("a cylinder around the child bone's axis: half-length is "
               "that fraction of the shorter of the two phalanges "
               "meeting at the joint, radius is a quarter past the "
               "farthest vertex the child bone already holds, and every "
               "member already carries weight on one of those two "
               "bones; no band is copied from another digit or from the "
               "opposite hand"),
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
    """How fast the child's share changes across the band, per mm.

    The child's share is the weight the vertex gives the bone distal of
    the joint and everything below it. A sharp transition is a large
    change over a short edge, and that is the quantity the collapsed
    fist edge is made of.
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
            "mean_child_share_change_per_mm": (
                round(float(np.mean(grads)), 6) if grads else None),
            "max_child_share_change_per_mm": (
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
    for required in ("subject", "rig", "out"):
        if not isinstance(args.get(required), str):
            raise SystemExit("--%s is required" % required)
    out_dir = Path(args["out"])
    out_dir.mkdir(parents=True, exist_ok=True)

    band_fraction = float(args.get("band") or BAND_FRACTION)
    alpha = float(args.get("alpha") or ALPHA)
    iterations = int(args.get("iterations") or ITERATIONS)
    feather = float(args.get("feather") or FEATHER)
    globals()["BAND_FRACTION"] = band_fraction

    digest = sha256_of(args["subject"])
    rig = json.loads(Path(args["rig"]).read_text(encoding="utf-8"))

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

    names = sorted({n for side in rig["chains"]
                    for n in rig["chains"][side]["bones"]})
    mesh = body.data
    points = np.empty((len(mesh.vertices), 3), dtype=np.float64)
    mesh.vertices.foreach_get("co", points.ravel())
    before_positions = points.copy()
    adj = adjacency(mesh)

    report = {"schema": "af-digit-weight-smooth/1",
              "subject": args["subject"], "subject_sha256": digest,
              "rig": args["rig"],
              "parameters": {"band_fraction": band_fraction,
                             "alpha": alpha, "iterations": iterations,
                             "feather": feather,
                             "max_influences": MAX_INFLUENCES,
                             "weight_floor": WEIGHT_FLOOR},
              "refusals": []}

    W, in_scope = read_weights(body, names)
    feather_t = np.zeros(len(mesh.vertices), dtype=np.float64)
    band = joint_bands(arm, points, names, W, report, feather_t)

    # THE ZERO SIDE OF A TRANSITION HAS TO BE ALLOWED TO MOVE.
    # The first version rewrote only vertices that already carried
    # weight on a digit bone, which freezes exactly the population the
    # fold needs to reach: at an MCP the palm side is pure `Hand`, and
    # holding it at zero while the finger side softens manufactures a
    # step at the band's own edge instead of removing one. The
    # membership test that keeps one digit off another is the band's --
    # a cylinder around this digit's axis whose members already sit on
    # this joint's two bones -- so inside it every scoped vertex is
    # rewritable, and how many gained a digit influence they did not
    # have is reported rather than assumed to be none.
    index_of = {n: k for k, n in enumerate(names)}
    digit_cols = {side: [index_of["%s%s%s" % (side, d, l)]
                         for d in DIGITS for l in LINKS
                         if "%s%s%s" % (side, d, l) in index_of]
                  for side in SIDES}
    movable = np.zeros(len(mesh.vertices), dtype=bool)
    for joint, hit in band.items():
        movable[hit] = True
    movable &= in_scope
    had_digit = np.zeros(len(mesh.vertices), dtype=bool)
    for side in SIDES:
        had_digit |= W[:, digit_cols[side]].sum(axis=1) > WEIGHT_FLOOR
    targets = np.nonzero(movable)[0]
    report["scope"] = {
        "vertices_in_scope_for_contribution": int(in_scope.sum()),
        "vertices_rewritten": int(targets.size),
        "digit_rig_vertices_written": rig["weights"]["vertices_written"],
        "is": ("a rewritten vertex lies inside a joint band and holds "
               "all of its weight inside this hand's chain; every other "
               "vertex keeps the weights bone heat gave it, and still "
               "contributes to its neighbours' averages"),
    }
    if not targets.size:
        raise SystemExit("no vertex qualified; the band or the rig report "
                         "is not describing this subject")

    report["scope"]["had_no_digit_weight_before"] = int(
        (movable & ~had_digit).sum())
    before_sharp = sharpness(W, names, adj, points, arm, band)
    before_hist = {}
    for v in targets:
        k = int((W[v] > WEIGHT_FLOOR).sum())
        before_hist[k] = before_hist.get(k, 0) + 1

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

    # THE BAND'S RIM IS PART OF THE TRANSITION.
    # Outside the band nothing is rewritten, so a band member that takes
    # the smoothed row outright meets its frozen neighbour at whatever
    # value the smoothing left -- a step the pass created. Ramping the
    # kept fraction to zero at the rim makes the two sides meet, and it
    # is off unless asked for, so the shared default is untouched.
    if feather > 0.0:
        t = (np.clip(feather_t, 0.0, 1.0) ** feather)[:, None]
        W[targets] = ((1.0 - t[targets]) * W_rest[targets]
                      + t[targets] * W[targets])
        report["scope"]["feather"] = {
            "exponent": feather,
            "is": ("the fraction of the smoothed row kept, one at the "
                   "joint and zero at the band rim; the remainder is "
                   "the row this vertex already had"),
            "mean_kept_over_rewritten": round(
                float(np.mean(t[targets])), 6)}

    # THE TRUNCATION IS ITS OWN STEP AND IS MEASURED AS ONE.
    # Smoothing raises the influence count, and cutting back to four
    # can put a bone inside one vertex's four and outside its
    # neighbour's -- a discontinuity the smoothing did not create and
    # the export would ship. The transition is therefore measured twice
    # after the passes: once on the smoothed field, once on the field
    # that will actually be written.
    smoothed_sharp = sharpness(W, names, adj, points, arm, band)

    # ---- four influences, summing to one --------------------------------
    after_hist, cross = {}, 0.0
    for v in targets:
        row = W[v]
        order = np.argsort(-row)[:MAX_INFLUENCES]
        keep = [(int(k), float(row[k])) for k in order
                if row[k] > WEIGHT_FLOOR]
        total = sum(w for _, w in keep)
        if total <= WEIGHT_FLOOR:
            report["refusals"].append(
                "vertex %d lost all of its weight in the smoothing" % int(v))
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
        "is": "weighting is not sculpting; a single moved vertex raises"}
    if moved:
        raise SystemExit("%d vertex/vertices moved; this pass writes "
                         "weights and nothing else" % moved)

    def _fmt(d):
        return {j: v for j, v in sorted(d.items())}

    # THE MEAN GRADIENT CANNOT ANSWER THIS AND THE MAXIMUM CAN.
    # Across a band whose child share rises monotonically from zero to
    # one, the sum of the per-edge changes IS one however the profile is
    # shaped, so spreading a step over ten edges leaves the mean where
    # it was. What spreading changes is the WORST edge, which is the
    # edge that collapses in a fist. Both are reported; the count below
    # is scored on the maximum.
    improved = [j for j in band
                if before_sharp[j]["max_child_share_change_per_mm"]
                and after_sharp[j]["max_child_share_change_per_mm"]
                and after_sharp[j]["max_child_share_change_per_mm"]
                < before_sharp[j]["max_child_share_change_per_mm"]]
    report["transition"] = {
        "before": _fmt(before_sharp),
        "after_smoothing_before_truncation": _fmt(smoothed_sharp),
        "after": _fmt(after_sharp),
        "joints_softened": len(improved),
        "scored_on": "max_child_share_change_per_mm",
        "joints_measured": len(band),
        "is": ("the child's share of a vertex is the weight it gives the "
               "bone distal of the joint and its descendants; the number "
               "is how fast that share changes per millimetre across the "
               "band, so smaller is a wider fold and not a weaker one"),
    }
    report["influences"] = {
        "before": {str(k): v for k, v in sorted(before_hist.items())},
        "after": {str(k): v for k, v in sorted(after_hist.items())},
        "is": "over the rewritten vertices only",
    }
    report["approves"] = ("NOTHING. Weights are smoothed and reported; "
                          "whether the hands DEFORM acceptably is measured "
                          "by lord_z_digit_deform and whether they LOOK "
                          "right is Gary's.")
    report["fold_guard"] = (
        "the fist/open fold distance per digit is measured by "
        "lord_z_digit_deform on this output and compared with the same "
        "numbers on the input; this pass does not certify itself")

    blend_out = out_dir / "rigged.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

    # A CANDIDATE THAT CANNOT VOUCH FOR ITSELF CANNOT BE EXPORTED.
    # `test_no_blend_writer_starts_or_stops_vouching` is a ratchet
    # whose recorded rule is that a NEW silent writer is REPAIRED
    # rather than admitted, and the reason is downstream rather than
    # bureaucratic: the 0.5 export path builds from a blend whose own
    # producer hashed it, and a stage report written afterwards by
    # anything else vouches for a file it did not make.
    #
    # The report is written AFTER the save for the same reason. A
    # report saved first describes a blend that does not exist yet,
    # and if the save then fails it is a description of nothing.
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage="lord_z_digit_weight_smooth",
        extra={"schema": report["schema"],
               "subject": report["subject"],
               "subject_sha256": report["subject_sha256"],
               "parameters": report["parameters"],
               "geometry_unchanged": report["geometry_unchanged"]}))

    (out_dir / "weight_smooth.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in
                      ("scope", "influences", "geometry_unchanged",
                       "refusals")},
                     indent=2, sort_keys=True, default=float))
    if report["refusals"]:
        raise SystemExit("REFUSED: %s" % "; ".join(report["refusals"]))
    print("<<<WEIGHT_SMOOTH_OK>>>")


if __name__ == "__main__":
    main()
