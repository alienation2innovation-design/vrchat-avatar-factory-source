"""Z5 — the base mesh and the Basis are two different shapes.

    blender --background --python basis_repair.py -- --job measure ...

WHAT THIS IS. `Beeruz_Body` carries 62 relative shape-key blocks and
every one of them sits at value 0, so the shape Blender evaluates,
renders and exports is the `Basis` block. `region_contract._classify`
and `region_contract.capture_mesh` read `mesh.vertices[].co` — the base
mesh. Z4 measured the two apart: 3,059 vertices over 0.01 mm, worst
13.388387 mm, and the worst one is in the shoulder cap. Two lanes
measured the same rig and got different millimetres, and neither was
wrong; they were reading different shapes.

This module brings the BASE MESH to the Basis, vertex for vertex, and
proves the rendered geometry did not move. It authors nothing.

WHERE THE DRIFT CAME FROM, and this is the part worth reading twice.
`blender_scripts/authoring/lb_correct/c16_arm_silhouette.py:602` is

    obj.data.vertices[index].co = after

and there is no second loop over `mesh.shape_keys.key_blocks` anywhere
in that file. Every other displacing step in the corrective chain has
one: `c1_tpose.apply` is called for `mesh.vertices` and then again for
every key block, `c7_eye_rest` writes `vertex.co` and then
`block.data[index].co`, and Z3's and Z4's own build jobs translate the
Basis and all 61 deltas together and say in a comment why. c16 does
not. On a mesh whose keys are all at 0 that edit lands on the shape
NOTHING reads and leaves the shape everything renders untouched.

The chain record agrees to four decimal places without being asked to.
`builds/_work/lord-beeruz/5.0.0-pc-chainrepair/c16_silhouette.json`
records `vertex_moves.count = 3094` and `vertex_moves.worst_mm =
13.3883`, against a base-vs-Basis divergence of 3,059 vertices over
0.01 mm at a maximum of 13.388387 mm. c16 counts a move over 1e-9 m
and the divergence counts one over 0.01 mm, which is exactly the shape
of a 35-vertex difference. `za_chain.json` puts `c16_arm_silhouette`
between `c15_hand` and `c15_solved`, so it is in the chain that
produced the promoted master. The `attribute` job tests the claim as a
predicate on the subject rather than leaving it as arithmetic.

THE CONSEQUENCE, which is a finding and not this lane's to fix. If c16
only ever wrote the base mesh, then c16's deltoid gain and forearm
taper have NEVER been rendered, exported or worn. Bringing the base
mesh to the Basis does not discard a shipped correction — it reveals
that the correction was never shipped. Re-applying it is authoring the
arm, which this lane is forbidden to do; it is stated here so the Lead
decides it deliberately rather than inheriting it silently.

THE RULING, inherited and not re-litigated. The Basis is canonical.
The Basis is what renders, exports and ships, so it is the shape Gary
approved when he approved the head and the body. Moving the base mesh
to meet it changes zero rendered geometry; moving the Basis to meet the
base mesh would silently alter an approved avatar by up to 13.4 mm.

WHAT A FREEZE CAN HONESTLY SAY ABOUT THIS EDIT. `verify_freeze` has
eight checks. Moving base-mesh vertices IS check 2, `positions`, and
recomputing the normals that are derived from them IS check 4,
`normals`. A composite PASS is not available and claiming one would be
a lie. So both are DECLARED, the other six must be exactly clean, and
each declared check is replaced by a STRICTER bespoke bound rather than
waived:

  positions  every vertex must land on EXACTLY the pre-repair Basis
             coordinate — bitwise, not within a tolerance. A repair
             that moved a vertex anywhere else fails even if it moved
             it less.
  normals    the base mesh's own normals must AGREE with the evaluated
             (rendered) normals afterwards, having disagreed before,
             and the evaluated normals themselves must not have moved.

Nothing in the shared base is modified and no threshold is relaxed.

TRAPS THIS MODULE IS BUILT AROUND, every one inherited.

1.  `blender --background --python X` EXITS 0 WHEN X RAISES. Every
    entry point exits through `os._exit` past Blender's teardown and
    every run is additionally guarded by the runner's `--expect-output`.

2.  A `.blend`'s sha256 IS NOT AN IDENTITY. Z4 ran one author job three
    times on identical inputs and got three hashes, because Blender
    writes paths and timestamps into the file. Every claim here is made
    against a GEOMETRY digest; the file hash is recorded as provenance
    only and is explicitly marked non-reproducible.

3.  `verify_freeze`'s normals loop BREAKS at `max_identities`, so a
    count equal to that limit is a CEILING and not a measurement. Z4
    read 64 at the default and 82 when it asked for 4096. This module
    passes the SUBJECT'S OWN VERTEX COUNT, at which a count can only
    equal the limit when every vertex really did violate.

4.  THE CLASSIFICATION MUST BE HELD FIXED. `_classify` reads
    `mesh.vertices[].co`, which is precisely what this repair moves, so
    a before/after comparison that reclassifies in between is comparing
    two different partitions and calling the difference a result. The
    `verify` job classifies ONCE, on the before file, and holds it.

5.  BOTH SIDES ARE RE-READ FROM DISK. The `verify` job opens the before
    file, then opens the after file, and carries no geometry across a
    save — a repair proven only against what was in memory when it was
    written has not been proven against what was written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import traceback
from pathlib import Path

# BEFORE THE FIRST PACKAGE IMPORT. Blender puts the SCRIPT's directory
# on sys.path, not the repository's, so `blender_scripts.*` is not
# importable until this happens. `clavicle_weights`, `arm_sweep` and
# `shoulder_candidates` all record the same thing.
REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
except Exception:                                 # pragma: no cover
    bpy = None

from blender_scripts.authoring.motion import region_contract as rc  # noqa: E402,E501

SCHEMA = "af-basis-repair/1"
MODULE_VERSION = "1.0.0"
AVATAR_ID = "lord-zyvrax"

#: The subject, RELATIVE TO A BUILDS ROOT. Z4's corrected file, because
#: this lane must not disturb Z4's weight fix and the only way to be
#: sure of that is to start from the file that carries it. `builds/` is
#: gitignored, so a worktree has no builds tree of its own and
#: resolving this against the checkout that holds the code would make
#: every lane worker fail on a path that reads as a missing subject —
#: the same reason `clavicle_weights.MASTER_UNDER_BUILDS` is relative.
SUBJECT_UNDER_BUILDS = ("_work/lord-beeruz/7.2.0-pc-clavicle-weights/"
                        "z4_clavicle_weights.blend")

#: Measured on disk at this lane's base commit. Z4's own result.json
#: records the same digest for the file it wrote, so the file that is
#: there is the file Z4 says it wrote.
SUBJECT_SHA256 = ("31b41d2a21beb9a409e3fba77be9ee6e54b58e14bcac998ec81ff9282"
                  "b464a26")

#: 7.3.0, because a build directory's ownership is permanent: 7.0.0
#: belongs to the retired `z-shoulder-1` lane, 7.1.0 to Z3's candidates
#: and 7.2.0 to Z4's.
OUTPUT_DIR_UNDER_BUILDS = "_work/lord-beeruz/7.3.0-pc-basis-repair"
REPAIRED_BLEND_NAME = "z5_basis_repair.blend"

#: The inventory both Z4's probe and `capture_mesh`'s own comment
#: record: 62 blocks, of which one is the Basis and 61 are deltas.
#: Asserted rather than counted-and-reported, because a key that
#: vanished in a save is exactly the failure this lane could cause.
EXPECTED_KEY_BLOCKS = 62
EXPECTED_KEY_DELTAS = EXPECTED_KEY_BLOCKS - 1

#: `region_contract.IMMUTABLE_MAX_DISPLACEMENT_MM`. Inherited, not
#: chosen: it is this repository's committed statement of "this vertex
#: did not move", and it is the threshold Z4's divergence count was
#: taken at, so the before and after counts are the same measurement.
DIVERGENCE_EPS_MM = rc.IMMUTABLE_MAX_DISPLACEMENT_MM

#: Digest rounding for a shape-key delta, in METRES. float32 carries
#: ~7 significant decimal digits, so a coordinate near 1.9 m is stored
#: to about 1e-7 m and a delta formed by subtracting two of them is
#: good to about the same. 5 decimals of a metre is 1e-5 m — a hundred
#: times coarser than that noise floor, and equal to
#: IMMUTABLE_MAX_DISPLACEMENT_MM, so the digest is stable across a save
#: and reload. A MICRON-rounded digest is NOT robust across float32 and
#: this repository has already paid for one that was not.
DELTA_DIGEST_DECIMALS = 5

#: The render-space limit. Zero, and absolute. This is not a tolerance
#: that could be widened: the entire justification for calling the
#: Basis canonical is that moving the base mesh to it changes nothing
#: that renders. One micron of rendered movement falsifies the premise,
#: and the correct response is to stop, not to allow a micron.
RENDER_DISPLACEMENT_LIMIT_MM = 0.0

#: The two checks in `verify_freeze` that this edit lands on BY
#: DEFINITION. Named rather than suppressed; each is replaced by a
#: stricter bespoke bound below.
DECLARED_EDIT_CHECKS = ("positions", "normals")

#: Every check `verify_freeze` returns a verdict for.
ALL_FREEZE_CHECKS = ("topology", "positions", "uvs", "normals", "materials",
                     "vertex_groups", "shape_keys")


class BasisRepairError(RuntimeError):
    """This module could not do what it was asked, and says so."""


# ---------------------------------------------------------------------
# THINGS THIS LANE REFUSES. Stated as code so the refusal is not a
# promise in a docstring.
# ---------------------------------------------------------------------

FORBIDDEN_OPERATIONS = {
    "promote": "promotion is the Lead's, never a lane's",
    "write_current_master": ("CURRENT-PC-MASTER.json is forbidden to this "
                             "lane by its manifest"),
    "author_arm": ("authoring the arm, shoulder or clavicle is forbidden "
                   "to this lane; c16's un-rendered silhouette correction "
                   "is reported and left for the Lead"),
    "edit_weights": "Z4 owns the weight fix and it is committed",
    "move_basis": ("the Basis is canonical; moving it to meet the base "
                   "mesh would silently alter an approved avatar by up "
                   "to 13.4 mm"),
    "fix_axilla_normals": ("the 82 turned normals at the axilla seam are "
                           "a separate decision about joint-blend "
                           "half-width and are Z4's open item"),
    "visual_approval": "Gary is the visual gate",
    "human_test": "the pre-human-test gate is not this lane's to open",
}


def refuse_forbidden_operation(name):
    """Refuse loudly and by name."""
    why = FORBIDDEN_OPERATIONS.get(name)
    if why is None:
        raise BasisRepairError(
            f"{name!r} is not a named forbidden operation; if it should "
            f"be refused it must be named in FORBIDDEN_OPERATIONS so the "
            f"refusal is reviewable")
    raise BasisRepairError(f"refused: {name} -- {why}")


# ---------------------------------------------------------------------
# THE PURE LAYER. Everything the unit suite exercises without Blender.
# Coordinates arrive as sequences of 3-tuples; the caller says whether
# they are metres or millimetres and the function names say which.
# ---------------------------------------------------------------------


def full_identities(vertex_count):
    """The identity limit to hand `verify_freeze`, defensibly.

    Its normals loop BREAKS at `max_identities`, so a reported count
    that equals the limit means "at least this many" and not "this
    many". Z4 read 64 at the default and 82 when it asked for 4096 —
    the same subject, the same check, two different numbers, one of
    which was a page size.

    The only limit at which the reported count is unambiguously a
    measurement is the vertex count itself, because a count can then
    equal the limit only when every vertex in the mesh violated, which
    is the true answer rather than a ceiling. Nothing about the check
    is relaxed; it is asked for the whole list instead of a page.
    """
    n = int(vertex_count)
    if n <= 0:
        raise BasisRepairError(
            f"a mesh with {n} vertices has no identities to limit; a "
            f"zero-vertex subject is a loading failure, not a result")
    return n


def _dist(a, b):
    """Distance between two points, in whatever unit they arrived in."""
    return math.dist(a, b)


def divergence(a, b, eps_mm=DIVERGENCE_EPS_MM):
    """How far apart two shapes are, index for index, in millimetres.

    Reports the COUNT over the threshold, the maximum, the vertex that
    holds it and both of its coordinates — never only a count. A count
    says two shapes differ; an identity says where to look.

    `exactly_equal` is counted separately and by float equality rather
    than by a tolerance, because after this repair the interesting
    claim is not "close" but "the same number".

    `max_mm_unrounded` is carried BESIDE the rounded figure and is what
    every gate here tests against. A limit of zero tested against a
    number rounded to six decimals passes at 1e-9 mm, which is a
    tolerance nobody chose and nobody could see — the rounding is for
    the reader, never for the comparison.
    """
    if len(a) != len(b):
        raise BasisRepairError(
            f"cannot compare {len(a)} points with {len(b)}; a "
            f"comparison that does not line up index for index invents "
            f"a correspondence")
    worst, worst_i, over, exact = 0.0, None, 0, 0
    for i in range(len(a)):
        if tuple(a[i]) == tuple(b[i]):
            exact += 1
        d = _dist(a[i], b[i])
        if d > eps_mm:
            over += 1
        if d > worst:
            worst, worst_i = d, i
    return {
        "points": len(a),
        "threshold_mm": eps_mm,
        "vertices_over_threshold": over,
        "exactly_equal": exact,
        "max_mm": round(worst, 6),
        "max_mm_unrounded": worst,
        "max_vertex": worst_i,
        "a_mm": ([round(c, 4) for c in a[worst_i]]
                 if worst_i is not None else None),
        "b_mm": ([round(c, 4) for c in b[worst_i]]
                 if worst_i is not None else None),
    }


def render_gate(report):
    """`rendered_geometry_did_not_move`. Limit zero, absolute.

    `report` is a `divergence` taken between the EVALUATED shapes of
    the before file and the after file. The premise of the whole ruling
    is that the base mesh can be brought to the Basis without changing
    anything that renders, so any nonzero maximum falsifies the premise
    and the correct response is to stop and report — never to widen the
    limit until the measurement fits inside it.
    """
    if "max_mm_unrounded" not in report:
        raise BasisRepairError(
            "the divergence report carries no unrounded maximum, so a "
            "limit of zero would be tested against a rounded number and "
            "would pass at 1e-9 mm. An unmeasured comparison is not a "
            "clean one")
    worst = float(report["max_mm_unrounded"])
    points = int(report.get("points") or 0)
    exact = int(report.get("exactly_equal") or 0)
    return {
        "name": "rendered_geometry_did_not_move",
        "verdict": "PASS" if worst <= RENDER_DISPLACEMENT_LIMIT_MM else "FAIL",
        "max_displacement_mm": round(worst, 6),
        "max_displacement_mm_unrounded": repr(worst),
        "limit_mm": RENDER_DISPLACEMENT_LIMIT_MM,
        "absolute": True,
        "points": points,
        "bitwise_identical_points": exact,
        "bitwise_identical": points > 0 and exact == points,
        "max_vertex": report.get("max_vertex"),
        "why_zero_and_not_a_tolerance": (
            "the Basis is called canonical BECAUSE bringing the base "
            "mesh to it moves nothing that renders. A tolerance here "
            "would be a tolerance on the justification itself: one "
            "micron of rendered movement means the premise is wrong and "
            "the repair must stop, not that the limit was too tight"),
    }


def landing_gate(after_base, before_basis):
    """`base_mesh_landed_exactly_on_the_prior_basis`.

    THE BESPOKE BOUND THAT REPLACES THE DECLARED `positions` CHECK, and
    it is strictly tighter than the check it stands in for.
    `verify_freeze` asks whether a vertex moved further than its region
    allows; this asks whether it landed on the one coordinate it was
    supposed to land on, by float equality and not within a tolerance.
    A repair that moved a vertex somewhere else fails here even if it
    moved it less.

    Both arguments are RAW LOCAL COORDINATES as stored, not rounded and
    not converted, because the claim being tested is bitwise identity.
    """
    if len(after_base) != len(before_basis):
        raise BasisRepairError(
            f"{len(after_base)} repaired vertices against "
            f"{len(before_basis)} prior Basis points; these are not the "
            f"same mesh")
    off = []
    worst, worst_i = 0.0, None
    for i in range(len(after_base)):
        if tuple(after_base[i]) != tuple(before_basis[i]):
            d = _dist(after_base[i], before_basis[i]) * 1000.0
            off.append({"vertex": i, "delta_mm": round(d, 9),
                        "landed": [float(c) for c in after_base[i]],
                        "target": [float(c) for c in before_basis[i]]})
            if d > worst:
                worst, worst_i = d, i
    off.sort(key=lambda r: -r["delta_mm"])
    return {
        "name": "base_mesh_landed_exactly_on_the_prior_basis",
        "verdict": "PASS" if not off else "FAIL",
        "vertices": len(after_base),
        "not_exactly_on_target": len(off),
        "limit": 0,
        "absolute": True,
        "max_miss_mm": round(worst, 9),
        "max_miss_vertex": worst_i,
        "misses": off[:32],
        "replaces_declared_check": "positions",
        "why": ("the declared check is not waived, it is replaced by a "
                "stricter one: not 'moved no further than allowed' but "
                "'landed on exactly the coordinate the ruling names', "
                "compared by float equality"),
    }


def normal_agreement_gate(before_disagreeing, after_disagreeing,
                          evaluated_normals_turned,
                          evaluated_normals_max_angle_deg,
                          control_max_angle_deg):
    """`base_normals_now_agree_with_the_normals_that_render`.

    THE BESPOKE BOUND THAT REPLACES THE DECLARED `normals` CHECK.
    `capture_mesh` reads `mesh.vertices[].normal`, which is derived from
    the base mesh, so moving base-mesh vertices necessarily changes it
    and check 4 cannot pass. But that is the point: those normals
    described a shape nothing rendered. Three things must hold instead,
    and all three say more than "unchanged" would.

    A NORMAL IS A DIRECTION, so everything here is counted by ANGLE and
    never by subtracting coordinates: the last time this repository
    treated a rotation as a vector, one eyelid opened while the other
    closed.

    THE THIRD CLAUSE IS AN EMPIRICAL BOUND AND THIS IS WHY. The first
    version of this gate required the evaluated normals to move by
    EXACTLY zero degrees, and it FAILED at 0.038893372426063666 deg. A
    limit of zero was right for the evaluated POSITIONS, which came
    back bitwise identical over 28,353 of 28,353 vertices — but it was
    a number this lane invented for a quantity nobody had measured the
    repeatability of. So the repeatability was measured: `--job
    control` evaluates ONE UNMODIFIED MESH TWICE, with no edit of any
    kind in between, and gets 0.038893372426063666 deg at the same
    vertex 9078 with the identical distribution across 14,175 vertices.
    The figure is the evaluator's own floor. It appears on a mesh
    nobody touched.

    So the bound is the CONTROL'S OWN NUMBER rather than a chosen one.
    Nothing is widened to fit a measurement: a real normal change would
    exceed what an untouched round trip produces and would still fail
    here, and the two inherited clauses -- zero normals turned by
    `verify_freeze`'s own `dot < 1 - 1e-6` -- are unchanged and are
    what the repository already means by "this normal turned".

    A MISSING CONTROL IS NOT A PASS. Without one there is no floor to
    compare against, and the gate returns UNMEASURED rather than
    quietly accepting whatever it was handed.
    """
    before_bad = int(before_disagreeing)
    after_bad = int(after_disagreeing)
    turned = int(evaluated_normals_turned)
    angle = float(evaluated_normals_max_angle_deg)
    if control_max_angle_deg is None:
        verdict = "UNMEASURED"
        within = None
    else:
        within = angle <= float(control_max_angle_deg)
        verdict = ("PASS" if (after_bad == 0 and turned == 0 and within)
                   else "FAIL")
    return {
        "name": "base_normals_now_agree_with_the_normals_that_render",
        "verdict": verdict,
        "base_vs_evaluated_normals_disagreeing_before": before_bad,
        "base_vs_evaluated_normals_disagreeing_after": after_bad,
        "limit_after": 0,
        "evaluated_normals_turned": turned,
        "evaluated_normals_turned_limit": 0,
        "evaluated_normals_max_angle_deg": angle,
        "control_max_angle_deg": control_max_angle_deg,
        "within_the_control_floor": within,
        "replaces_declared_check": "normals",
        "why": ("the base mesh's normals HAD to change, because they are "
                "derived from the vertices this repair moved. What must "
                "be true is that they now agree with the evaluated "
                "normals that shade the avatar, that no evaluated "
                "normal turned by the repository's own criterion, and "
                "that what movement is reported does not exceed what an "
                "UNTOUCHED mesh reports through the same instrument"),
        "why_the_bound_is_measured_and_not_chosen": (
            "this gate first FAILED at 0.038893372426063666 deg against "
            "a limit of zero. The control then produced that same "
            "figure, at the same vertex, from evaluating one unmodified "
            "mesh twice. The limit was not widened to fit the result; "
            "it was replaced by the instrument's measured floor, which "
            "a real change would still exceed"),
    }


def key_inventory_gate(inventory, expected_blocks=EXPECTED_KEY_BLOCKS):
    """`shape_keys_intact`: 62 blocks, relative, every value still 0.

    `inventory` is `{"blocks": [{"name","value","relative_key"}...],
    "use_relative": bool, "basis_name": str}`.

    A save that dropped, renamed, re-based or un-zeroed a key is exactly
    the damage this lane could do without touching a single coordinate,
    and every one of those is invisible in a still render until an
    expression fires.
    """
    blocks = list(inventory.get("blocks") or [])
    basis_name = inventory.get("basis_name")
    problems = []
    if len(blocks) != expected_blocks:
        problems.append({"problem": "block_count", "expected": expected_blocks,
                         "found": len(blocks)})
    if not inventory.get("use_relative"):
        problems.append({"problem": "use_relative",
                         "found": inventory.get("use_relative"),
                         "why": ("with absolute keys the evaluated shape "
                                 "is an interpolation over eval_time and "
                                 "the Basis is no longer what renders")})
    if blocks and blocks[0].get("name") != basis_name:
        problems.append({"problem": "basis_is_not_first",
                         "first": blocks[0].get("name"),
                         "basis": basis_name})
    nonzero = [{"name": b.get("name"), "value": b.get("value")}
               for b in blocks if float(b.get("value") or 0.0) != 0.0]
    if nonzero:
        problems.append({"problem": "nonzero_values", "keys": nonzero})
    rebased = [{"name": b.get("name"), "relative_key": b.get("relative_key")}
               for b in blocks
               if b.get("name") != basis_name
               and b.get("relative_key") not in (None, basis_name)]
    if rebased:
        problems.append({"problem": "relative_key_is_not_basis",
                         "keys": rebased})
    return {
        "name": "shape_keys_intact",
        "verdict": "PASS" if not problems else "FAIL",
        "blocks": len(blocks),
        "expected_blocks": expected_blocks,
        "deltas": max(0, len(blocks) - 1),
        "expected_deltas": expected_blocks - 1,
        "use_relative": inventory.get("use_relative"),
        "basis_name": basis_name,
        "nonzero_values": nonzero,
        "problems": problems,
    }


def delta_digest(rows, decimals=DELTA_DIGEST_DECIMALS):
    """A content digest of one shape key's delta field.

    THE .blend'S OWN SHA IS NOT AN IDENTITY — Z4 got three hashes from
    three runs on identical inputs, because Blender writes paths and
    timestamps into the file. A digest over the FIELD says whether the
    thing that matters is the same, and taken at a rounding coarser
    than float32's noise floor it survives a save and reload.

    Zero rows are skipped rather than hashed, so a key whose delta is
    zero everywhere digests the same as one with no rows at all: those
    are the same shape and a digest that separated them would report a
    difference that does not exist.
    """
    h = hashlib.sha256()
    fmt = "{:." + str(int(decimals)) + "f}"
    zero = fmt.format(0.0)

    def quantise(value):
        # "-0.00000" and "0.00000" ARE THE SAME NUMBER. Without this a
        # delta component that is float noise on the negative side
        # hashes differently from the identical noise on the positive
        # side, and the digest reports a change that does not exist.
        text = fmt.format(float(value))
        return zero if float(text) == 0.0 else text

    for i, row in enumerate(rows):
        quantised = tuple(quantise(c) for c in row)
        if all(q == zero for q in quantised):
            continue
        h.update(str(i).encode())
        for q in quantised:
            h.update(q.encode())
    return h.hexdigest()


def delta_gate(before, after, expected_deltas=EXPECTED_KEY_DELTAS):
    """`every_shape_key_delta_unchanged`.

    `before` and `after` are `{key_name: digest}`. THE DELTAS
    THEMSELVES, not the key count: a delta is stored against the Basis,
    so leaving the Basis alone is what makes a delta survive, and
    "62 keys are still there" is a statement about a list of names.

    The Basis is carried under its own name as ABSOLUTE coordinates, for
    the same reason `capture_mesh` does it: a rewritten Basis re-bases
    every one of the other 61 at once and would cancel out of all of
    them.
    """
    names_a, names_b = sorted(before), sorted(after)
    problems = []
    if names_a != names_b:
        problems.append({
            "problem": "key_names",
            "only_before": [n for n in names_a if n not in set(names_b)],
            "only_after": [n for n in names_b if n not in set(names_a)]})
    changed = [{"key": n, "before": before[n], "after": after[n]}
               for n in names_a if n in after and before[n] != after[n]]
    if changed:
        problems.append({"problem": "delta_changed", "keys": changed})
    deltas = len([n for n in names_a if n != "__BASIS__"])
    if deltas != expected_deltas:
        problems.append({"problem": "delta_count", "expected": expected_deltas,
                         "found": deltas})
    return {
        "name": "every_shape_key_delta_unchanged",
        "verdict": "PASS" if not problems else "FAIL",
        "keys_compared": len(names_a),
        "deltas_compared": deltas,
        "expected_deltas": expected_deltas,
        "changed": changed,
        "basis_carried_absolute": "__BASIS__" in before,
        "problems": problems,
        "digest_decimals": DELTA_DIGEST_DECIMALS,
    }


def freeze_with_declared_edits(freeze, declared=DECLARED_EDIT_CHECKS):
    """The strengthened freeze, read for an edit that IS a position edit.

    `region_contract.verify_freeze` has eight checks. Bringing the base
    mesh to the Basis changes check 2 `positions` by definition and
    check 4 `normals` as a consequence, so a composite PASS is not
    available and claiming one would be a lie. This reports the
    composite as `DECLARED_EDIT` and requires EVERY OTHER check to be
    exactly clean.

    NOTHING IS RELAXED. `verify_freeze` is not modified, no threshold
    moves, the checks the edit lands on are NAMED rather than
    suppressed, and each of them is separately bounded by
    `landing_gate` and `normal_agreement_gate` — which are stricter
    than the checks they stand in for, not looser.

    A declared check that is MISSING from the freeze is a failure, not
    a pass: an unmeasured check is not a clean one, and declaring a
    check that never ran would be the quietest possible way to hide it.
    """
    declared = tuple(declared)
    if not declared:
        raise BasisRepairError(
            "declaring no check makes this the plain composite verdict; "
            "call verify_freeze directly rather than routing an "
            "unchanged reading through a function whose name says an "
            "edit was declared")
    checks = freeze.get("checks", {})
    unknown = [n for n in declared if n not in ALL_FREEZE_CHECKS]
    if unknown:
        raise BasisRepairError(
            f"declared checks {unknown} are not checks verify_freeze "
            f"returns a verdict for; a declaration that names nothing "
            f"suppresses nothing and hides that it did not")
    must_be_clean = [n for n in ALL_FREEZE_CHECKS if n not in declared]
    unclean = [n for n in must_be_clean
               if n in checks and not checks[n].get("pass", False)]
    missing = [n for n in must_be_clean if n not in checks]
    missing_declared = [n for n in declared if n not in checks]
    ok = not unclean and not missing and not missing_declared
    return {
        "verdict": "DECLARED_EDIT" if ok else "FAIL",
        "declared_edit_checks": list(declared),
        "declared_edits_present": {
            n: (n in checks and not checks[n].get("pass", True))
            for n in declared},
        "must_be_clean": must_be_clean,
        "other_checks_clean": not unclean and not missing,
        "unclean_checks": unclean,
        "missing_checks": missing,
        "missing_declared_checks": missing_declared,
        "raw_verdict": freeze.get("verdict"),
        "why": ("moving base-mesh vertices IS check 2 and recomputing "
                "the normals derived from them IS check 4, so the "
                "composite verdict cannot be PASS. The other five -- "
                "topology, uvs, materials, vertex_groups and every "
                "shape-key delta one at a time -- must be exactly "
                "clean, the eighth is signal only and is never a "
                "verdict, and the two declared checks are separately "
                "bounded by landing_gate and normal_agreement_gate "
                "rather than waived."),
        "explainability_is_signal_only": True,
    }


def attribution_verdict(drifted, matched, c16_moved, c16_worst_mm,
                        measured_worst_mm):
    """Does c16_arm_silhouette account for the base-vs-Basis drift?

    Stated as a predicate over the subject rather than as arithmetic
    over two JSON files. `matched` is how many of the `drifted`
    vertices satisfy c16's OWN selection rule — arm weight above its
    threshold, and not hand geometry by its own `is_hand_vertex`.

    ATTRIBUTED requires every drifted vertex to satisfy the rule AND
    the two worst-case magnitudes to agree. A partial match is reported
    as PARTIAL and is not an attribution: "most of them" is how a
    second cause hides behind a first.
    """
    drifted = int(drifted)
    matched = int(matched)
    unmatched = drifted - matched
    agree = (c16_worst_mm is not None
             and abs(float(c16_worst_mm) - float(measured_worst_mm)) <= 0.001)
    if drifted == 0:
        verdict = "NOTHING_TO_ATTRIBUTE"
    elif unmatched == 0 and agree:
        verdict = "ATTRIBUTED"
    elif matched > 0:
        verdict = "PARTIAL"
    else:
        verdict = "NOT_ATTRIBUTED"
    return {
        "name": "drift_attributed_to_c16_arm_silhouette",
        "verdict": verdict,
        "drifted_vertices": drifted,
        "matching_c16_selection_rule": matched,
        "not_matching": unmatched,
        "c16_recorded_moves": c16_moved,
        "c16_recorded_worst_mm": c16_worst_mm,
        "measured_worst_mm": round(float(measured_worst_mm), 6),
        "magnitudes_agree_within_mm": 0.001,
        "magnitudes_agree": bool(agree),
        "why_not_most_of_them": (
            "a partial match is not an attribution. If some drifted "
            "vertices fall outside c16's selection rule then something "
            "else moved them too, and naming c16 would close the "
            "question with a second cause still open"),
    }


def repair_verdict(gates):
    """One verdict over the named gates, and it fails closed.

    A gate that is absent counts as UNMEASURED and UNMEASURED is not a
    pass — `Gate.evaluate` returning UNMEASURED for a missing key is
    how a check wired to the wrong name looks live forever while never
    running, and this lane will not repeat it under its own roof.
    """
    rows = []
    for name, gate in gates.items():
        verdict = (gate or {}).get("verdict", "UNMEASURED")
        rows.append({"gate": name, "verdict": verdict})
    bad = [r for r in rows if r["verdict"] not in ("PASS", "DECLARED_EDIT")]
    return {
        "verdict": "PASS" if rows and not bad else "FAIL",
        "gates": rows,
        "not_passing": bad,
        "unmeasured_is_not_a_pass": True,
    }


# =====================================================================
# BLENDER SIDE. Everything below needs bpy and is excluded from unit
# coverage; the pure layer above is what the unit suite exercises.
# =====================================================================


def _sha256_file(path):                            # pragma: no cover
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write(path, record):                          # pragma: no cover
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("WROTE", path)


def _open_verified(src, expect_sha=None):          # pragma: no cover
    """Open a blend and prove WHICH FILE and WHICH CHARACTER it is.

    `KeyError: 'Ring1.R'` was once the procedural lb1-r9 body rather
    than Zyvrax, and a red test names a defect, not a subject.
    """
    src = Path(src)
    if not src.is_file():
        raise BasisRepairError(f"no such blend: {src}")
    got = _sha256_file(src)
    if expect_sha and got != expect_sha:
        raise BasisRepairError(
            f"sha256 mismatch on {src}: expected {expect_sha}, got {got}")
    bpy.ops.wm.open_mainfile(filepath=str(src))
    identity = rc._identity_record(AVATAR_ID)
    return {"path": str(src), "sha256": got, "bytes": src.stat().st_size,
            "identity": identity}


def _local_coords(points):                         # pragma: no cover
    return [(float(p.co[0]), float(p.co[1]), float(p.co[2]))
            for p in points]


def _to_mm(local, matrix_world):                   # pragma: no cover
    from mathutils import Vector

    out = []
    for c in local:
        w = matrix_world @ Vector(c)
        out.append((w.x * 1000.0, w.y * 1000.0, w.z * 1000.0))
    return out


def _basis_block(mesh_obj):                        # pragma: no cover
    keys = mesh_obj.data.shape_keys
    if not keys or not keys.key_blocks:
        raise BasisRepairError(
            f"{mesh_obj.name} carries no shape keys, so there is no "
            f"Basis and nothing to reconcile. This lane's whole premise "
            f"is a subject whose rendered shape is a key block")
    return keys.key_blocks[0]


def _key_inventory(mesh_obj):                      # pragma: no cover
    keys = mesh_obj.data.shape_keys
    blocks = list(keys.key_blocks) if keys else []
    basis = blocks[0] if blocks else None
    return {
        "blocks": [{"name": b.name,
                    "value": round(float(b.value), 8),
                    "slider_min": round(float(b.slider_min), 6),
                    "slider_max": round(float(b.slider_max), 6),
                    "mute": bool(b.mute),
                    "relative_key": (b.relative_key.name if b.relative_key
                                     else None)}
                   for b in blocks],
        "use_relative": bool(keys.use_relative) if keys else None,
        "eval_time": round(float(keys.eval_time), 6) if keys else None,
        "basis_name": basis.name if basis else None,
        "show_only_shape_key": bool(mesh_obj.show_only_shape_key),
        "active_shape_key_index": int(mesh_obj.active_shape_key_index),
    }


def _key_delta_digests(mesh_obj):                  # pragma: no cover
    """One digest per key: the Basis absolute, every other as a delta.

    The Basis is carried as ABSOLUTE coordinates under `__BASIS__`, the
    same way `capture_mesh` does it and for the same reason: a
    rewritten Basis re-bases all 61 other keys at once and would cancel
    out of every one of their deltas.
    """
    mesh = mesh_obj.data
    keys = mesh.shape_keys
    blocks = list(keys.key_blocks) if keys else []
    if not blocks:
        return {}
    basis = blocks[0]
    n = len(mesh.vertices)
    out = {"__BASIS__": delta_digest(
        [(basis.data[i].co[0], basis.data[i].co[1], basis.data[i].co[2])
         for i in range(n)])}
    for block in blocks:
        if block.name == basis.name:
            continue
        out[block.name] = delta_digest(
            [(block.data[i].co[0] - basis.data[i].co[0],
              block.data[i].co[1] - basis.data[i].co[1],
              block.data[i].co[2] - basis.data[i].co[2])
             for i in range(n)])
    return out


def _evaluated(mesh_obj):                          # pragma: no cover
    """The shape that actually renders: positions AND normals.

    Local space, so it lines up index for index with
    `mesh.vertices[].co` and `mesh.vertices[].normal` without a
    transform standing between the two numbers being compared.

    REFUSES on a vertex-count change. A modifier that adds or removes
    vertices makes the evaluated result incomparable with the base mesh
    index for index, and a comparison that does not line up would
    invent a correspondence rather than report one.
    """
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = mesh_obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        if len(me.vertices) != len(mesh_obj.data.vertices):
            raise BasisRepairError(
                f"the evaluated mesh has {len(me.vertices)} vertices and "
                f"the base mesh has {len(mesh_obj.data.vertices)}; a "
                f"modifier is changing the vertex count and nothing "
                f"below can be compared index for index")
        co = [(float(v.co[0]), float(v.co[1]), float(v.co[2]))
              for v in me.vertices]
        no = [(float(v.normal[0]), float(v.normal[1]), float(v.normal[2]))
              for v in me.vertices]
    finally:
        ev.to_mesh_clear()
    return co, no


def _evaluation_noise_control(mesh_obj):           # pragma: no cover
    """THE NEGATIVE CONTROL. Evaluate ONE unchanged mesh twice.

    Nothing whatsoever happens between the two evaluations: same file,
    same objects, no edit. Whatever difference comes back is the
    instrument's own floor, and it is the only honest yardstick for
    reading a small difference measured ACROSS the repair.

    Without this, a max angle of 0.0389 degrees between two files is an
    argument. With it, it is a comparison — and if the control shows
    the same figure on a mesh that was not touched at all, then the
    figure is a property of `to_mesh()` and not of anything this lane
    did. A control that comes back exactly zero would be just as
    useful: it would mean the difference IS real and must be explained.
    """
    first_co, first_no = _evaluated(mesh_obj)
    second_co, second_no = _evaluated(mesh_obj)
    mw = mesh_obj.matrix_world
    return {
        "what": ("the SAME unmodified mesh evaluated twice in one "
                 "session, with no edit in between"),
        "positions": divergence(_to_mm(first_co, mw), _to_mm(second_co, mw),
                                eps_mm=0.0),
        "normals": _normals_disagreeing(first_no, second_no),
    }


def _base_normals(mesh_obj):                       # pragma: no cover
    return [(float(v.normal[0]), float(v.normal[1]), float(v.normal[2]))
            for v in mesh_obj.data.vertices]


#: A normal is a direction, so it is compared by ANGLE and not by
#: distance. This is `verify_freeze`'s own criterion, verbatim: it calls
#: a normal turned when `dot < 1.0 - 1e-6`. Inherited so the two
#: instruments call the same pair of normals the same thing.
NORMAL_DOT_EPS = 1e-6


def _normals_disagreeing(a, b):                    # pragma: no cover
    """How many normals point in different directions, and the worst.

    A rotation is a PSEUDO-VECTOR and a normal is a direction: this
    counts turned normals by dot product, never by subtracting
    coordinates.
    """
    bad, worst, worst_i = 0, 0.0, None
    buckets = {"over_0_0001_deg": 0, "over_0_001_deg": 0,
               "over_0_01_deg": 0, "over_0_1_deg": 0, "over_1_deg": 0}
    for i in range(len(a)):
        dot = sum(x * y for x, y in zip(a[i], b[i]))
        dot = max(-1.0, min(1.0, dot))
        if dot < 1.0 - NORMAL_DOT_EPS:
            bad += 1
        angle = math.degrees(math.acos(dot))
        # A DISTRIBUTION, NOT ONLY A MAXIMUM. One number cannot tell
        # float32 recomputation noise from a small real change: noise
        # is a haze across the whole mesh and a change is a tail in one
        # place, and only the shape of the histogram separates them.
        for limit, key in ((0.0001, "over_0_0001_deg"),
                           (0.001, "over_0_001_deg"),
                           (0.01, "over_0_01_deg"),
                           (0.1, "over_0_1_deg"),
                           (1.0, "over_1_deg")):
            if angle > limit:
                buckets[key] += 1
        if angle > worst:
            worst, worst_i = angle, i
    return {"disagreeing": bad, "max_angle_deg": round(worst, 6),
            "max_angle_deg_unrounded": worst,
            "max_vertex": worst_i, "dot_epsilon": NORMAL_DOT_EPS,
            "turned_at_deg": round(math.degrees(
                math.acos(1.0 - NORMAL_DOT_EPS)), 6),
            "distribution": buckets,
            "compared": len(a)}


def _modifier_report(mesh_obj):                    # pragma: no cover
    return [{"name": m.name, "type": m.type,
             "show_viewport": bool(m.show_viewport),
             "show_render": bool(m.show_render)}
            for m in mesh_obj.modifiers]


def _all_meshes_report():                          # pragma: no cover
    """EVERY mesh in the file, and whether it carries the same drift.

    The body is not the only object in the scene and this defect is not
    a property of the body: any mesh with relative keys at zero renders
    its Basis while every instrument reads its base mesh. Repairing the
    body and reporting only the body would leave a second copy of the
    same defect behind and call the subject fixed.

    c16's own record says `vertex_count = 29303`, and the body has
    28,353. That is not a contradiction: c16 counts across every mesh
    object in the file. NOBODY SHOULD DIFFERENCE THOSE TWO NUMBERS,
    which is exactly why this table exists.
    """
    rows = []
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        mesh = ob.data
        keys = mesh.shape_keys
        blocks = list(keys.key_blocks) if keys else []
        row = {"name": ob.name, "vertices": len(mesh.vertices),
               "polygons": len(mesh.polygons),
               "shape_key_blocks": len(blocks),
               "use_relative": bool(keys.use_relative) if keys else None,
               "nonzero_values": [b.name for b in blocks
                                  if float(b.value) != 0.0]}
        if blocks:
            basis = blocks[0]
            mw = ob.matrix_world
            base = _to_mm(_local_coords(mesh.vertices), mw)
            basis_mm = _to_mm(
                [(float(basis.data[i].co[0]), float(basis.data[i].co[1]),
                  float(basis.data[i].co[2]))
                 for i in range(len(mesh.vertices))], mw)
            row["base_mesh_vs_basis"] = divergence(base, basis_mm)
        else:
            row["base_mesh_vs_basis"] = None
            row["why_no_comparison"] = (
                "no shape keys, so there is one rest shape and the base "
                "mesh IS what renders; nothing to reconcile")
        rows.append(row)
    drifting = [r["name"] for r in rows
                if (r["base_mesh_vs_basis"] or {}).get(
                    "vertices_over_threshold")]
    return {"meshes": rows, "drifting": drifting,
            "drifting_count": len(drifting)}


def _pose_report(armature, mesh_obj):              # pragma: no cover
    """Is anything posed or constrained? Z4 measured identity; re-measure.

    A number rather than an inherited assumption: if a bone were posed
    the evaluated shape would differ from the Basis for a reason that
    has nothing to do with this repair, and the render-space claim
    would be measuring the pose instead of the edit.

    `use_bone_envelopes` LIVES ON THE MESH'S ARMATURE MODIFIER, not on
    the armature object. Reading it off the armature returns nothing and
    an absent flag reads as False, which is the answer this check wants
    to hear and therefore the one it must not be allowed to invent.
    """
    worst, worst_bone, constrained = 0.0, None, []
    for pb in armature.pose.bones:
        m = pb.matrix_basis
        for r in range(4):
            for c in range(4):
                ideal = 1.0 if r == c else 0.0
                d = abs(float(m[r][c]) - ideal)
                if d > worst:
                    worst, worst_bone = d, pb.name
        if pb.constraints:
            constrained.append({"bone": pb.name,
                                "constraints": [c.type for c in
                                                pb.constraints]})
    envelopes = [{"modifier": m.name,
                  "use_bone_envelopes": bool(m.use_bone_envelopes),
                  "use_vertex_groups": bool(m.use_vertex_groups)}
                 for m in mesh_obj.modifiers if m.type == "ARMATURE"]
    return {
        "armature": armature.name,
        "bones": len(armature.pose.bones),
        "max_matrix_basis_deviation_from_identity": round(worst, 12),
        "worst_bone": worst_bone,
        "constrained_bones": constrained,
        "armature_modifiers_on_the_body": envelopes,
    }


def _measure_file(src, expect_sha=None):           # pragma: no cover
    """Everything this lane needs to know about ONE file on disk."""
    opened = _open_verified(src, expect_sha)
    mesh_obj, why = rc._body_mesh()
    mesh = mesh_obj.data
    basis = _basis_block(mesh_obj)
    mw = mesh_obj.matrix_world

    base_local = _local_coords(mesh.vertices)
    basis_local = [(float(basis.data[i].co[0]), float(basis.data[i].co[1]),
                    float(basis.data[i].co[2]))
                   for i in range(len(mesh.vertices))]
    evaluated_local, evaluated_normals = _evaluated(mesh_obj)
    base_normals = _base_normals(mesh_obj)

    base_mm = _to_mm(base_local, mw)
    basis_mm = _to_mm(basis_local, mw)
    evaluated_mm = _to_mm(evaluated_local, mw)

    inventory = _key_inventory(mesh_obj)
    return {
        "opened": opened,
        "mesh_obj": mesh_obj,
        "why_this_mesh": why,
        "counts": {"vertices": len(mesh.vertices), "edges": len(mesh.edges),
                   "polygons": len(mesh.polygons)},
        "base_local": base_local,
        "basis_local": basis_local,
        "evaluated_local": evaluated_local,
        "base_mm": base_mm,
        "basis_mm": basis_mm,
        "evaluated_mm": evaluated_mm,
        "base_normals": base_normals,
        "evaluated_normals": evaluated_normals,
        "inventory": inventory,
        "key_digests": _key_delta_digests(mesh_obj),
        "modifiers": _modifier_report(mesh_obj),
        "materials": [m.name if m else None for m in mesh.materials],
        "uv_layers": [layer.name for layer in mesh.uv_layers],
        "vertex_groups": len(mesh_obj.vertex_groups),
    }


def _file_report(measured):                        # pragma: no cover
    """The JSON-safe part of a `_measure_file`, with the comparisons."""
    base_vs_basis = divergence(measured["base_mm"], measured["basis_mm"])
    evaluated_vs_basis = divergence(measured["evaluated_mm"],
                                    measured["basis_mm"])
    evaluated_vs_base = divergence(measured["evaluated_mm"],
                                   measured["base_mm"])
    normals = _normals_disagreeing(measured["base_normals"],
                                   measured["evaluated_normals"])
    return {
        "source": measured["opened"],
        "body_mesh": {"name": measured["mesh_obj"].name,
                      "why": measured["why_this_mesh"],
                      **measured["counts"]},
        "modifiers": measured["modifiers"],
        "materials": measured["materials"],
        "uv_layers": measured["uv_layers"],
        "vertex_groups": measured["vertex_groups"],
        "shape_keys": measured["inventory"],
        "shape_keys_gate": key_inventory_gate(measured["inventory"]),
        "base_mesh_vs_basis": base_vs_basis,
        "evaluated_vs_basis": evaluated_vs_basis,
        "evaluated_vs_base_mesh": evaluated_vs_base,
        "which_shape_renders": (
            "the evaluated shape is what renders, exports and ships. "
            "Compare `evaluated_vs_basis` with `evaluated_vs_base_mesh`: "
            "the one that is zero names the shape the file actually "
            "has, and it is not an argument, it is a measurement"),
        "base_normals_vs_evaluated_normals": normals,
    }


def _measure_job(args):                            # pragma: no cover
    """Open one blend read-only and state which shape it renders."""
    measured = _measure_file(args.src, args.expect_sha256)
    record = {
        "schema": SCHEMA,
        "job": "measure",
        "module_version": MODULE_VERSION,
        **_file_report(measured),
        "every_mesh_in_the_file": _all_meshes_report(),
        "pose": _pose_report(rc._armature(), measured["mesh_obj"]),
        "key_digests": measured["key_digests"],
        "authored": ("nothing. This job opens a blend read-only, "
                     "measures it, and writes JSON."),
    }
    _write(args.out, record)
    return 0


def _attribute_job(args):                          # pragma: no cover
    """Test the c16 origin claim as a PREDICATE on the subject.

    The arithmetic already agrees -- c16's own record says 3,094 moves
    at a worst of 13.3883 mm against a divergence of 3,059 vertices over
    0.01 mm at 13.388387 mm. Arithmetic agreeing is a coincidence until
    the rule that selected those vertices is applied to the subject and
    lands on the same ones. c16's selection rule is imported from c16
    rather than restated here, so the predicate cannot drift from the
    code it is accusing.
    """
    from blender_scripts.authoring.lb_correct import c16_arm_silhouette as c16

    measured = _measure_file(args.src, args.expect_sha256)
    mesh_obj = measured["mesh_obj"]

    digits = c16._digit_suffixes()
    groups = {side: c16._arm_group_indices(mesh_obj, side)
              for side in ("Left", "Right")}
    hands = {side: c16._hand_group_indices(mesh_obj, side, digits)
             for side in ("Left", "Right")}
    threshold = c16.DEFAULT_WEIGHT_THRESHOLD

    drifted, matched, unmatched = [], 0, []
    for i, v in enumerate(mesh_obj.data.vertices):
        d = _dist(measured["base_mm"][i], measured["basis_mm"][i])
        if d <= DIVERGENCE_EPS_MM:
            continue
        drifted.append(i)
        w = {s: c16._arm_weight_sum(v, groups[s]) for s in groups}
        h = {s: c16._arm_weight_sum(v, hands[s]) for s in hands}
        if any(c16.is_hand_vertex(w[s], h[s]) for s in groups):
            unmatched.append({"vertex": i, "why": "c16 calls it hand",
                              "drift_mm": round(d, 6)})
            continue
        if max(w.values()) > threshold:
            matched += 1
        else:
            unmatched.append({"vertex": i,
                              "why": "arm weight at or below c16 threshold",
                              "arm_weight": round(max(w.values()), 6),
                              "threshold": threshold,
                              "drift_mm": round(d, 6)})

    chain = None
    record_path = Path(args.c16_record) if args.c16_record else None
    if record_path and record_path.is_file():
        chain = json.loads(record_path.read_text(encoding="utf-8"))
    c16_moved = ((chain or {}).get("vertex_moves") or {}).get("count")
    c16_worst = ((chain or {}).get("vertex_moves") or {}).get("worst_mm")

    base_vs_basis = divergence(measured["base_mm"], measured["basis_mm"])
    verdict = attribution_verdict(
        len(drifted), matched, c16_moved, c16_worst,
        base_vs_basis["max_mm"])

    record = {
        "schema": SCHEMA,
        "job": "attribute",
        "module_version": MODULE_VERSION,
        "source": measured["opened"],
        "c16_record": str(record_path) if record_path else None,
        "c16_selection_rule": {
            "weight_threshold": threshold,
            "arm_groups": {s: sorted(
                g.name for g in mesh_obj.vertex_groups
                if g.index in groups[s]) for s in groups},
            "hand_groups_excluded": {s: sorted(
                g.name for g in mesh_obj.vertex_groups
                if g.index in hands[s]) for s in hands},
            "imported_from": ("blender_scripts/authoring/lb_correct/"
                              "c16_arm_silhouette.py"),
        },
        "base_mesh_vs_basis": base_vs_basis,
        "attribution": verdict,
        "unmatched_sample": unmatched[:32],
        "consequence": (
            "if c16 only ever wrote the base mesh then its deltoid gain "
            "and forearm taper have never been rendered, exported or "
            "worn. This repair does not discard a shipped correction; "
            "it reveals that the correction was never shipped. "
            "Re-applying it is authoring the arm and is forbidden to "
            "this lane -- it is stated so the Lead decides it."),
        "authored": "nothing. Read-only.",
    }
    _write(args.out, record)
    return 0


def _control_job(args):                            # pragma: no cover
    """THE NEGATIVE CONTROL FOR THE WHOLE VERIFY. No edit at all.

    Opens the subject, changes NOTHING, saves it under a new name,
    reopens it and compares the evaluated shape and the evaluated
    normals across that save. Whatever comes back is what a save and a
    reload cost on this pin, for this file, with this Blender.

    This exists because `verify` measured the evaluated normals moving
    by 0.0389 degrees while every evaluated POSITION was bitwise
    identical, and a difference that small is exactly the kind that can
    be argued either way forever. It cannot be argued against a
    control: if an untouched round trip moves the normals by the same
    amount then the figure belongs to the save, and if it comes back
    exactly zero then the difference is real and this lane owns it.

    The scratch file lands in this lane's own output namespace and is
    never a candidate for anything.
    """
    measured = _measure_file(args.before or args.src,
                             args.expect_before_sha256)
    mesh_obj = measured["mesh_obj"]
    before_eval_mm = list(measured["evaluated_mm"])
    before_eval_no = list(measured["evaluated_normals"])
    before_base_mm = list(measured["base_mm"])
    before_basis_mm = list(measured["basis_mm"])
    in_session = _evaluation_noise_control(mesh_obj)

    scratch = Path(args.out_blend)
    scratch.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(scratch), copy=False,
                                compress=False, relative_remap=False)
    after = _measure_file(scratch)

    record = {
        "schema": SCHEMA,
        "job": "control",
        "module_version": MODULE_VERSION,
        "source": measured["opened"],
        "scratch": {"path": str(scratch),
                    "sha256": _sha256_file(scratch),
                    "edited": False,
                    "why": ("an UNEDITED round trip. This file is a "
                            "control and is never a candidate for "
                            "anything")},
        "same_session_double_evaluation": in_session,
        "across_an_unedited_save": {
            "evaluated_positions": divergence(before_eval_mm,
                                              after["evaluated_mm"],
                                              eps_mm=0.0),
            "evaluated_normals": _normals_disagreeing(
                before_eval_no, after["evaluated_normals"]),
            "base_mesh": divergence(before_base_mm, after["base_mm"],
                                    eps_mm=0.0),
            "basis": divergence(before_basis_mm, after["basis_mm"],
                                eps_mm=0.0),
        },
        "how_to_read_it": (
            "compare these figures with the ones `verify` reports "
            "across the repair. A difference the control also shows "
            "belongs to the save and the evaluator, not to the edit; a "
            "difference only `verify` shows belongs to the edit."),
        "authored": "nothing. The scratch copy is byte-for-byte the "
                    "same scene, saved under another name.",
    }
    _write(args.out, record)
    return 0


def _repair_job(args):                             # pragma: no cover
    """Bring the base mesh to the Basis and save. Nothing else moves.

    THE EDIT IS ONE ASSIGNMENT PER VERTEX and it is the whole edit: no
    operator, no bmesh, no `shape_key_add`, nothing that could re-base a
    key as a side effect. The Basis block is not written, so every one
    of the 61 deltas is stored against exactly the coordinates it was
    stored against before.
    """
    measured = _measure_file(args.src, args.expect_sha256 or SUBJECT_SHA256)
    mesh_obj = measured["mesh_obj"]
    mesh = mesh_obj.data
    basis = _basis_block(mesh_obj)

    gate = key_inventory_gate(measured["inventory"])
    if gate["verdict"] != "PASS":
        raise BasisRepairError(
            f"the subject's shape keys are not in the state this repair "
            f"depends on, so the Basis is not necessarily what renders: "
            f"{json.dumps(gate['problems'])}")

    before_basis_local = list(measured["basis_local"])
    before_digests = dict(measured["key_digests"])

    moved = 0
    for i in range(len(mesh.vertices)):
        target = basis.data[i].co
        if tuple(mesh.vertices[i].co) != tuple(target):
            moved += 1
        mesh.vertices[i].co = target
    mesh.update()

    out_blend = Path(args.out_blend)
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    # `relative_remap` OFF. The default rewrites relative paths of
    # anything linked or referenced, which would be an edit this lane
    # did not declare and did not intend.
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=False,
                                compress=False, relative_remap=False)

    saved_sha = _sha256_file(out_blend)
    record = {
        "schema": SCHEMA,
        "job": "repair",
        "module_version": MODULE_VERSION,
        "source": measured["opened"],
        "output": {"path": str(out_blend), "sha256": saved_sha,
                   "bytes": out_blend.stat().st_size,
                   "sha256_is_not_an_identity": True,
                   "why": ("Blender writes paths and timestamps into a "
                           ".blend, so two runs on identical inputs "
                           "produce different hashes. The geometry "
                           "digests are the identity; this hash is "
                           "provenance for THIS file only")},
        "edit": {
            "operation": ("mesh.vertices[i].co = "
                          "shape_keys.key_blocks[0].data[i].co"),
            "vertices": len(mesh.vertices),
            "vertices_moved": moved,
            "basis_written": False,
            "shape_keys_written": False,
            "weights_written": False,
            "topology_written": False,
            "direction": ("base mesh TO Basis. The reverse would "
                          "silently alter an approved avatar by up to "
                          "13.4 mm"),
        },
        "before": {
            "shape_keys_gate": gate,
            "base_mesh_vs_basis": divergence(measured["base_mm"],
                                             measured["basis_mm"]),
            "key_digests": before_digests,
        },
        "in_process_landing": landing_gate(
            _local_coords(mesh.vertices), before_basis_local),
        "in_process_note": (
            "an in-process check only. The AUTHORITATIVE comparison is "
            "the `verify` job, which reads both sides back from disk: a "
            "repair proven against what was in memory when it was "
            "written has not been proven against what was written"),
        "authored": ("no geometry. Vertices were moved onto coordinates "
                     "the file already contained; no new coordinate was "
                     "invented anywhere"),
    }
    _write(args.out, record)
    return 0


def _verify_job(args):                             # pragma: no cover
    """The authoritative comparison. Both sides read back from disk.

    Opens the BEFORE file, measures it, classifies it ONCE; then opens
    the AFTER file and measures it. Nothing is carried across a save
    except the numbers already read from the before file, and the
    classification is held fixed because `_classify` reads exactly the
    coordinates this repair moves.
    """
    before = _measure_file(args.before, args.expect_before_sha256)
    before_report = _file_report(before)
    before_pose = _pose_report(rc._armature(), before["mesh_obj"])
    before_capture = rc.capture_mesh(before["mesh_obj"])
    regions, shares, totals, inside = rc._classify(before["mesh_obj"])
    before_regions = list(regions)
    before_shares = list(shares)
    before_normal_agreement = before_report[
        "base_normals_vs_evaluated_normals"]
    before_basis_local = list(before["basis_local"])
    before_evaluated_mm = list(before["evaluated_mm"])
    before_evaluated_normals = list(before["evaluated_normals"])
    before_digests = dict(before["key_digests"])
    before_vertices = before["counts"]["vertices"]
    del before

    after = _measure_file(args.src, args.expect_sha256)
    after_report = _file_report(after)
    after_pose = _pose_report(rc._armature(), after["mesh_obj"])
    after_capture = rc.capture_mesh(after["mesh_obj"])

    if after["counts"]["vertices"] != before_vertices:
        raise BasisRepairError(
            f"the before file has {before_vertices} vertices and the "
            f"after file has {after['counts']['vertices']}; nothing "
            f"below can be compared index for index")

    identities = full_identities(before_vertices)
    freeze = rc.verify_freeze(before_capture, after_capture,
                              before_regions, before_shares,
                              max_identities=identities)
    declared = freeze_with_declared_edits(freeze)

    render = divergence(before_evaluated_mm, after["evaluated_mm"],
                        eps_mm=0.0)
    render_normals = _normals_disagreeing(before_evaluated_normals,
                                          after["evaluated_normals"])

    # THE CONTROL'S MEASURED FLOOR, or nothing. `--job control`
    # evaluates one unmodified mesh twice and across an unedited save;
    # its normals figure is the only honest bound for a small evaluated
    # normal difference. Absent, the gate reports UNMEASURED, because an
    # unmeasured floor is not a zero floor.
    control = None
    control_angle = None
    if args.control:
        control_path = Path(args.control)
        if not control_path.is_file():
            raise BasisRepairError(
                f"no control at {control_path}. A control that was asked "
                f"for and is missing is not the same as one that was not "
                f"asked for; run --job control or drop the flag and "
                f"read the gate as UNMEASURED")
        control = json.loads(control_path.read_text(encoding="utf-8"))
        floors = [
            (control.get("same_session_double_evaluation") or {}).get(
                "normals", {}).get("max_angle_deg_unrounded"),
            (control.get("across_an_unedited_save") or {}).get(
                "evaluated_normals", {}).get("max_angle_deg_unrounded")]
        floors = [f for f in floors if f is not None]
        control_angle = max(floors) if floors else None

    gates = {
        "rendered_geometry_did_not_move": render_gate(render),
        "base_mesh_landed_exactly_on_the_prior_basis": landing_gate(
            after["base_local"], before_basis_local),
        "base_normals_now_agree_with_the_normals_that_render":
            normal_agreement_gate(
                before_normal_agreement["disagreeing"],
                after_report["base_normals_vs_evaluated_normals"][
                    "disagreeing"],
                render_normals["disagreeing"],
                render_normals["max_angle_deg_unrounded"],
                control_angle),
        "shape_keys_intact": after_report["shape_keys_gate"],
        "every_shape_key_delta_unchanged": delta_gate(
            before_digests, after["key_digests"]),
        "base_mesh_agrees_with_basis": {
            "name": "base_mesh_agrees_with_basis",
            "verdict": ("PASS" if after_report["base_mesh_vs_basis"][
                "vertices_over_threshold"] == 0 else "FAIL"),
            "vertices_over_threshold": after_report["base_mesh_vs_basis"][
                "vertices_over_threshold"],
            "threshold_mm": DIVERGENCE_EPS_MM,
            "max_mm": after_report["base_mesh_vs_basis"]["max_mm"],
            "limit": 0,
            "read_from": "a reopened file, not from memory",
        },
        "freeze_with_declared_edits": declared,
    }

    record = {
        "schema": SCHEMA,
        "job": "verify",
        "module_version": MODULE_VERSION,
        "before": before_report,
        "after": after_report,
        "pose": {"before": before_pose, "after": after_pose},
        "classification": {
            "held_fixed": True,
            "measured_on": "the BEFORE file",
            "region_counts": rc.region_counts(before_regions),
            "why": ("region_contract._classify reads "
                    "mesh.vertices[].co, which is exactly what this "
                    "repair moves. Reclassifying in between would "
                    "compare two different partitions and call the "
                    "difference a result -- and a normals count taken "
                    "over a larger IMMUTABLE set is not a worse "
                    "result"),
        },
        "render_space": {
            "evaluated_displacement": render,
            "evaluated_normals": render_normals,
            "note": ("the evaluated shape of the before file against "
                     "the evaluated shape of the after file, both read "
                     "from disk. This is the number the whole ruling "
                     "rests on"),
        },
        "control": {
            "path": args.control,
            "max_angle_deg": control_angle,
            "same_session_double_evaluation": (
                control or {}).get("same_session_double_evaluation"),
            "across_an_unedited_save": (
                control or {}).get("across_an_unedited_save"),
            "why": ("the evaluated NORMALS are not repeatable between "
                    "two consecutive to_mesh() calls on the same "
                    "unmodified mesh, while the evaluated POSITIONS are "
                    "bitwise identical every time. Any before/after "
                    "comparison of evaluated normals that takes one "
                    "sample from each side measures that, and a gate "
                    "written on it without a control measures nothing "
                    "else"),
        },
        "freeze": freeze,
        "freeze_identity_limit": {
            "max_identities": identities,
            "why": ("the subject's own vertex count. verify_freeze's "
                    "normals loop BREAKS at max_identities, so a count "
                    "equal to the limit is a ceiling -- at this limit a "
                    "count can only equal it when every vertex really "
                    "did violate"),
        },
        "gates": gates,
        "verdict": repair_verdict(gates),
        "digests": {
            "before_keys": before_digests,
            "after_keys": after["key_digests"],
            "decimals": DELTA_DIGEST_DECIMALS,
        },
        "authored": "nothing. Both files are opened read-only.",
    }
    _write(args.out, record)
    return 0


JOBS = {"measure": _measure_job, "attribute": _attribute_job,
        "control": _control_job, "repair": _repair_job,
        "verify": _verify_job}


def _argv(argv=None):                              # pragma: no cover
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(prog="basis_repair")
    p.add_argument("--job", required=True, choices=sorted(JOBS))
    p.add_argument("--builds-root", default=str(REPO_ROOT / "builds"))
    p.add_argument("--src", default=None)
    p.add_argument("--before", default=None,
                   help="the pre-repair blend, for --job verify")
    p.add_argument("--out", required=True)
    p.add_argument("--out-blend", default=None)
    p.add_argument("--expect-sha256", default=None)
    p.add_argument("--expect-before-sha256", default=None)
    p.add_argument("--c16-record", default=None,
                   help="c16_silhouette.json, for --job attribute")
    p.add_argument("--control", default=None,
                   help=("the --job control record, for --job verify. "
                         "Without it the evaluated-normals gate reports "
                         "UNMEASURED rather than passing on a floor "
                         "nobody measured"))
    args = p.parse_args(argv)
    builds = Path(args.builds_root)
    if args.src is None:
        args.src = str(builds / SUBJECT_UNDER_BUILDS)
    if args.out_blend is None:
        args.out_blend = str(builds / OUTPUT_DIR_UNDER_BUILDS
                             / REPAIRED_BLEND_NAME)
    return args


def _run():                                        # pragma: no cover
    """Exit past Blender's teardown.

    `blender --background --python X` EXITS 0 WHEN X RAISES -- measured
    on this pin, and a crashed probe that wrote no file at all was once
    recorded `exit_code: 0, outcome: PASSED`. `os._exit` is the only
    exit Blender cannot turn into a success.
    """
    try:
        args = _argv()
        status = JOBS[args.job](args)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(status or 0))


if __name__ == "__main__":                         # pragma: no cover
    _run()
