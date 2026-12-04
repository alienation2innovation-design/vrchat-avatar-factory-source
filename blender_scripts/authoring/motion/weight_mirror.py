"""Z7 -- the bilateral weight-field mirror, promoted into an instrument.

    blender --background --python weight_mirror.py -- --job mirror ...

WHAT THIS IS. `bilateral_weight_mirror` is a declared domain gate of the
limb contract's `limb_weights` node, and `z5-limb-adapters` reported that
"no weight-field mirror check exists anywhere in the repository". That
report is very nearly right. Z4 built a working mirror while fixing the
clavicle and left it trapped inside `clavicle_weights.py`, wired to two
bones and one character. This module is that mirror PROMOTED to a general
instrument over an arbitrary bone set. It is not a second one.

WHAT WAS TAKEN FROM Z4, AND FROM WHERE. `clavicle_weights.py` is
permanently owned by the `z4-clavicle-weights` lane and is forbidden to
this one, so the shared code is DUPLICATED WITH ATTRIBUTION rather than
extracted -- a proposal that stalls helps nobody. Each function below
names the Z4 original it came from and what changed.

THE THING THAT MUST NOT BE LOST IN THE MOVE. The correspondence residual
is reported beside every verdict, and here it is also ACTED ON. Z4
measured its own residual on the shipped master at median 0.979 mm, p90
3.13, p99 10.63, max 26.13. That is not small. A weight disagreement
measured across a 26 mm correspondence error is not evidence about the
weight field at all -- it is the mesh's own shape asymmetry being read as
a skinning defect. Z4 recorded `correspondence_mm` on each mismatch row
but counted every mismatch toward the verdict regardless. This does not.

THREE VERDICTS, AND WHY THERE ARE THREE.

    PASS      every sample was within the correspondence bound and
              every one agreed under the mirror renaming
    FAIL      a sample INSIDE the bound disagreed; the disagreement is
              attributable to the weight field
    UNPROVEN  no attributable disagreement, but samples fell outside the
              bound. The instrument could not see them. That is not a
              pass, and calling it one would be the exact failure the
              residual exists to prevent

THE BOUND CANNOT BE TUNED TOWARD GREEN, AND THAT IS PROVED, NOT ASSERTED.
Raising the bound moves samples from unseen into seen, which can only
expose more disagreement; the limit of an infinite bound is Z4's original
unguarded semantics. Lowering it moves samples out of the verdict, which
can turn PASS or FAIL into UNPROVEN and never into PASS. So for every
bound, `PASS(bound)` implies `PASS(infinity)`: no bound can manufacture a
pass that the unguarded comparison would not also give.
`test_weight_mirror.py` sweeps the bound over a field with a known
one-sided error and asserts PASS never appears.

AND THE BOUND IS NOT A NUMBER ANYBODY PICKED. `mirror_report` REQUIRES
`residual_bound_mm` and has no default, so it cannot be quietly defaulted
into existence. The bpy half derives it from the subject mesh's own
median edge length: a hit landing within one median edge of the mirrored
position is the same place on the surface at the only resolution the mesh
can represent. It is measured from the subject, per run, the way Z4's
envelope was measured from its control chain.

THE FALSE GREEN THIS PROMOTION FOUND. Z4's `mirror_name` handles the
`Left`/`Right` PREFIX convention only, because that is what the Zyvrax
master uses. This repository also contains, and ships, the `.L`/`.R`
SUFFIX convention -- `builder/v2/skeleton2.py`, the frozen 48-bone core,
and `builder/skeleton.py`. Applied unchanged to a suffix-named rig,
`mirror_name("Shoulder.L")` returns `"Shoulder.L"`, every bone is compared
against ITSELF, every difference is exactly zero, and the instrument
reports a confident zero mismatches on an arbitrarily asymmetric weight
field. Promoting that function as-is would have put a silent false green
into the one gate nobody could previously run. So the naming is detected
from the bone set, both conventions are supported, and an ambiguous or
one-sided set is REFUSED rather than judged.

WHAT THIS DOES NOT DO. It opens no Blender, imports no bpy at import
time, authors no geometry, promotes nothing, registers no gate as passing
on any subject, and records no visual approval. Running it on Zyvrax
needs the capacity-1 geometry lease and a subject, and neither belongs to
this lane.

`builder/v2/symmetry.py` is the obvious primitive and is NOT usable here,
for the reason Z4 recorded: every frozen `symmetry_map.json` is
v2-production-base lineage, no map exists for this shell, and
`verify_symmetry_map` demands a proven bijection under a hard 10 mm
pairing ceiling this retopologised derivative has never been shown to
satisfy. An unproven map would either stop the pipeline or be quietly
forced.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import traceback
from pathlib import Path

# BEFORE THE FIRST PACKAGE IMPORT. Blender puts the SCRIPT's directory on
# sys.path, not the repository's, so `blender_scripts.*` is not importable
# until this happens. Inherited from `clavicle_weights.py`, which records
# that the documented direct invocation had never actually been run.
REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
except Exception:                                 # pragma: no cover
    bpy = None

SCHEMA = "af-weight-mirror/1"
MODULE_VERSION = "1.0.0"

#: The mirror plane, from the limb contract: "x = 0, consistent with
#: lb_retopo/qa.py:311. Do not silently substitute a mean-x plane."
#: Carried as both the number and the string the fact consumer reads.
MIRROR_PLANE_X = 0.0
MIRROR_PLANE = "x=0"

#: Where the support threshold actually lives. Not copied -- read.
CLEAN_LIMIT_SOURCE = Path("blender_scripts/authoring/lb_rig/g2_weights.py")
CLEAN_LIMIT_NAME = "CLEAN_LIMIT"

PASS = "PASS"
FAIL = "FAIL"
UNPROVEN = "UNPROVEN"


class WeightMirrorError(RuntimeError):
    """This instrument could not do what it was asked, and says so."""


# ---------------------------------------------------------------------
# THE SUPPORT THRESHOLD, READ FROM ITS SOURCE RATHER THAN COPIED.
# ---------------------------------------------------------------------


def read_clean_limit(path=None):
    """`g2_weights.CLEAN_LIMIT`, read out of the file by `ast`.

    Z4 copied this number into a constant with a comment naming
    `g2_weights.py:38`. A comment is not a link: if that file's value
    moves, the copy keeps answering the old number and the instrument's
    definition of "this bone SUPPORTS this point" silently stops matching
    the value the pipeline's own `vertex_group_clean` deletes below.
    `g2_weights` imports `bpy` at module scope so it cannot be imported to
    ask, and `ast` is therefore the only honest read.

    Same intent as Z4's `_cap_radius_mm`, which reads a default out of
    `region_contract._cap_set` by `inspect.signature` "so the link is
    real". It RAISES rather than falling back, for the same reason.
    """
    path = Path(path) if path is not None else REPO_ROOT / CLEAN_LIMIT_SOURCE
    if not path.exists():
        raise WeightMirrorError(
            CLEAN_LIMIT_SOURCE.as_posix() + " is not present, so the "
            "support threshold this instrument's verdict is defined in "
            "terms of cannot be read and must not be guessed")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        raise WeightMirrorError(
            "%s could not be parsed to read %s: %s"
            % (path, CLEAN_LIMIT_NAME, exc)) from exc
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == CLEAN_LIMIT_NAME:
                try:
                    return float(ast.literal_eval(node.value))
                except (ValueError, TypeError) as exc:
                    raise WeightMirrorError(
                        "%s in %s is no longer a literal number and "
                        "cannot be read: %s"
                        % (CLEAN_LIMIT_NAME, path, exc)) from exc
    raise WeightMirrorError(
        "%s no longer defines a module-level %s; the cleanup floor this "
        "instrument inherits its support definition from has moved and "
        "must not be guessed" % (path, CLEAN_LIMIT_NAME))


_SUPPORT_MIN_CACHE = {}


def support_min():
    """The contract's support definition: a bone SUPPORTS a sample point
    when its weight there is >= the pipeline's own cleanup floor.

    Resolved lazily and cached, so importing this module never depends on
    another file's contents, but USING it does.
    """
    if "value" not in _SUPPORT_MIN_CACHE:
        _SUPPORT_MIN_CACHE["value"] = read_clean_limit()
    return _SUPPORT_MIN_CACHE["value"]


# ---------------------------------------------------------------------
# THE NAMING. Two conventions ship in this repository, and confusing them
# is a silent false green.
# ---------------------------------------------------------------------

#: The Zyvrax / `region_contract.limb_bones()` convention.
PREFIX_PAIR = ("Left", "Right")

#: The frozen `vrchat-humanoid-v2` core and `builder/skeleton.py`.
SUFFIX_PAIR = (".L", ".R")


def mirror_name_prefix(name):
    """The Left <-> Right renaming. Z4's `mirror_name`, VERBATIM.

    A name carrying neither prefix is a midline bone and maps to itself,
    which is correct: a midline bone must support a point and its mirror
    equally.
    """
    if name.startswith("Left"):
        return "Right" + name[4:]
    if name.startswith("Right"):
        return "Left" + name[5:]
    return name


def mirror_name_suffix(name):
    """The `.L` <-> `.R` renaming. NEW -- Z4 had no need of it.

    Without this, every bone of the frozen 48-bone core compares against
    itself and the instrument reports zero mismatches on any field.
    """
    if name.endswith(".L"):
        return name[:-2] + ".R"
    if name.endswith(".R"):
        return name[:-2] + ".L"
    return name


CONVENTIONS = {"prefix": mirror_name_prefix, "suffix": mirror_name_suffix}


def _is_sided(name, convention):
    if convention == "prefix":
        return name.startswith(PREFIX_PAIR)
    return name.endswith(SUFFIX_PAIR)


def detect_convention(bones):
    """Which side-naming convention this bone set uses.

    REFUSES rather than guessing. A set with no sided bone at all cannot
    be bilaterally compared, and a set mixing both conventions is a rig
    this instrument has never seen and must not judge.
    """
    bones = list(bones)
    if not bones:
        raise WeightMirrorError(
            "an empty bone set cannot be bilaterally compared")
    found = sorted(c for c in CONVENTIONS
                   if any(_is_sided(b, c) for b in bones))
    if not found:
        raise WeightMirrorError(
            "no bone in this set carries a side marker under either "
            "convention (%s prefix or %s suffix), so there is nothing to "
            "mirror. Judging it would compare every bone against itself "
            "and report a confident zero on any field at all"
            % (PREFIX_PAIR, SUFFIX_PAIR))
    if len(found) > 1:
        raise WeightMirrorError(
            "this bone set mixes both side-naming conventions (%s); the "
            "mirror renaming is ambiguous and this instrument will not "
            "guess which one the rig means" % ", ".join(found))
    return found[0]


def mirror_map(bones, convention=None):
    """`{bone: its mirror}` over a bone set, with the convention used.

    Every sided bone must have its partner IN THE SET. A sided bone whose
    partner is absent cannot be compared: `there.get(missing, 0.0)`
    returns zero, which reads either as a fabricated mismatch or, when
    the near side is also zero, as a fabricated agreement. Both are lies,
    so this refuses.
    """
    bones = list(bones)
    convention = convention or detect_convention(bones)
    if convention not in CONVENTIONS:
        raise WeightMirrorError(
            "unknown side-naming convention %r; known: %s"
            % (convention, sorted(CONVENTIONS)))
    rename = CONVENTIONS[convention]
    known = set(bones)
    mapping = {}
    unpaired = []
    for bone in bones:
        partner = rename(bone)
        if partner not in known and _is_sided(bone, convention):
            unpaired.append({"bone": bone, "wanted": partner})
        mapping[bone] = partner
    if unpaired:
        raise WeightMirrorError(
            "these sided bones have no partner in the bone set, so no "
            "bilateral comparison is defined for them: " +
            ", ".join("%s wants %s" % (r["bone"], r["wanted"])
                      for r in sorted(unpaired, key=lambda r: r["bone"])))
    return mapping, convention


# ---------------------------------------------------------------------
# THE COMPARISON. Z4's pure half, generalised off its two bones.
# ---------------------------------------------------------------------


def support_mismatches(here, there, bones, mirror, min_support=None):
    """Which bones support a point but not its mirror, or the reverse.

    Z4's `mirror_support_mismatches`, with the renaming INJECTED as a map
    instead of being hardcoded to the Left/Right function. The comparison
    itself is unchanged.

    A support-set mismatch is a structural fact and needs no tolerance,
    which is why it is separated from the worst-difference figure -- that
    one has no reference for how much asymmetry is visible and stays
    observational.
    """
    if min_support is None:
        min_support = support_min()
    out = []
    for bone in bones:
        partner = mirror[bone]
        a = float(here.get(bone, 0.0))
        b = float(there.get(partner, 0.0))
        sa = a >= min_support
        sb = b >= min_support
        if sa != sb:
            out.append({"bone": bone, "mirror": partner,
                        "weight": round(a, 8), "mirror_weight": round(b, 8),
                        "supported_here": sa, "supported_there": sb})
    return out


def worst_difference(here, there, bones, mirror):
    """The largest per-bone weight difference under the renaming.

    Z4's `mirror_worst`, renaming injected. OBSERVATIONAL and it stays
    that way: `weight_mirror_worst` is in the contract's
    `gates_provisional_pending_calibration` with `limit: null`, because no
    reference exists for how much weight asymmetry is visible. Authoring
    a plausible-looking limit is the failure the paw-4 contract records.
    It must not falsely block a build and must not falsely certify one.
    """
    worst = 0.0
    worst_bone = None
    for bone in bones:
        diff = abs(float(here.get(bone, 0.0))
                   - float(there.get(mirror[bone], 0.0)))
        if diff > worst:
            worst, worst_bone = diff, bone
    return {"worst": round(worst, 8), "bone": worst_bone,
            "limit": None, "provisional": True,
            "why_no_number": ("no reference exists for how much weight "
                              "asymmetry is visible; carried beside the "
                              "verdict and never in it")}


def quantiles(values):
    """samples / median / p90 / p99 / max, for the correspondence residual.

    Z4's `quantiles`, VERBATIM. Its field names are exactly the five
    `factory.motion.rigweights.RESIDUAL_FIELDS` the fact consumer demands,
    and it refuses to invent them for an empty sample.

    THE PROBE MUST REPORT ITS OWN RESIDUAL. Without it a mirror
    disagreement caused by a geometrically asymmetric surface is
    indistinguishable from a genuinely asymmetric weight field, and the
    probe would convict the weights for the mesh's shape.
    """
    values = sorted(float(v) for v in values)
    if not values:
        return {"samples": 0, "median_mm": None, "p90_mm": None,
                "p99_mm": None, "max_mm": None}

    def pick(q):
        if len(values) == 1:
            return values[0]
        index = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
        return values[index]

    return {"samples": len(values),
            "median_mm": round(pick(0.5), 6),
            "p90_mm": round(pick(0.90), 6),
            "p99_mm": round(pick(0.99), 6),
            "max_mm": round(values[-1], 6)}


# ---------------------------------------------------------------------
# THE CORRESPONDENCE. Extracted from Z4's BVH job so it can be tested.
# ---------------------------------------------------------------------


def _distance(a, b):
    return sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)) ** 0.5


def mirror_position(point):
    """A sample position reflected through the contract's mirror plane."""
    return (2.0 * MIRROR_PLANE_X - float(point[0]),
            float(point[1]), float(point[2]))


def interpolate_weights(corners, hit, positions, weights, epsilon=1e-9):
    """Inverse-distance blend of a face's corner weights at a hit point.

    Z4's arithmetic, LIFTED OUT of `_mirror_job` where it was inline under
    `# pragma: no cover` and could never be tested. Nothing about the
    numbers changed; it can now be shown to do what it claims.

    Z4's reason for inverse distance stands: a barycentric weight for an
    n-gon is not defined, and this degenerates to the nearest corner as
    the hit approaches one.
    """
    total = 0.0
    interp = {}
    for corner in corners:
        share = 1.0 / max(_distance(positions[corner], hit), epsilon)
        total += share
        for name, w in weights[corner].items():
            interp[name] = interp.get(name, 0.0) + float(w) * share
    if total > 0.0:
        interp = {k: v / total for k, v in interp.items()}
    return interp


def median_edge_length_mm(edges, positions):
    """The subject mesh's own median edge length, in mm.

    THIS IS WHERE THE CORRESPONDENCE BOUND COMES FROM, and it is measured
    from the subject on every run rather than chosen. A BVH hit that lands
    within one median edge of the mirrored position is the same place on
    the surface at the finest resolution the mesh is able to express;
    beyond that, the two points being compared are different parts of the
    body and their weights are not evidence about each other.
    """
    lengths = sorted(_distance(positions[a], positions[b]) for a, b in edges)
    if not lengths:
        raise WeightMirrorError(
            "the subject mesh reports no edges, so no correspondence "
            "bound can be measured from it and none may be invented")
    middle = len(lengths) // 2
    if len(lengths) % 2:
        return lengths[middle]
    return 0.5 * (lengths[middle - 1] + lengths[middle])


# ---------------------------------------------------------------------
# THE VERDICT. A mismatch count is never returned without its residual.
# ---------------------------------------------------------------------


def mirror_report(samples, bones, residual_bound_mm, convention=None,
                  min_support=None, max_rows=32):
    """The whole bilateral verdict, from samples a caller supplies.

    `samples` is an iterable of dicts, each with:

        index            the near-side vertex index
        position_mm      its position
        here             `{bone: weight}` at the near side
        there            `{bone: weight}` interpolated at the
                         corresponding point across the plane
        residual_mm      how far the correspondence hit landed from the
                         mirrored position

    THE SPLIT IS THE POINT. The bpy half finds correspondences; this half
    judges them, and takes no Blender to run. That is what makes the
    controls provable rather than asserted, and it is exactly the part of
    Z4's mirror that was unreachable inside a `# pragma: no cover` job.

    `residual_bound_mm` IS REQUIRED AND HAS NO DEFAULT, so a
    correspondence bound cannot be quietly defaulted into existence by a
    caller who never measured one.
    """
    if residual_bound_mm is None:
        raise WeightMirrorError(
            "mirror_report requires a correspondence bound measured from "
            "the subject; there is no default and one must not be "
            "invented")
    bound = float(residual_bound_mm)
    if not bound >= 0.0:
        raise WeightMirrorError(
            "the correspondence bound must be a non-negative distance in "
            "mm; got %r" % (residual_bound_mm,))

    bones = list(bones)
    mapping, convention = mirror_map(bones, convention)
    if min_support is None:
        min_support = support_min()

    residual = []
    attributable = []
    unattributable_disagreements = []
    unseen = []
    worst = {"worst": 0.0, "bone": None, "vertex": None,
             "correspondence_mm": None}

    for sample in samples:
        distance = float(sample["residual_mm"])
        residual.append(distance)
        rows = support_mismatches(sample["here"], sample["there"], bones,
                                  mapping, min_support)
        record = {"vertex": sample["index"],
                  "position_mm": [round(float(c), 3)
                                  for c in sample.get("position_mm", ())],
                  "correspondence_mm": round(distance, 6),
                  "bones": rows}
        if distance <= bound:
            if rows:
                attributable.append(record)
            row = worst_difference(sample["here"], sample["there"], bones,
                                   mapping)
            if row["worst"] > worst["worst"]:
                worst = {"worst": row["worst"], "bone": row["bone"],
                         "vertex": sample["index"],
                         "correspondence_mm": round(distance, 6)}
        else:
            unseen.append(record)
            if rows:
                unattributable_disagreements.append(record)

    if attributable:
        verdict = FAIL
    elif unseen:
        verdict = UNPROVEN
    else:
        verdict = PASS

    return {
        "schema": SCHEMA,
        "module_version": MODULE_VERSION,
        "verdict": verdict,
        # FLAT, and an int only when the verdict is decidable. This is the
        # shape `factory.motion.rigweights.assemble_mirror` reads:
        # `record["mismatches"]`, `record["correspondence_residual"]`,
        # `record["support_threshold"]`, `record["mirror_plane"]`. Under
        # UNPROVEN it is deliberately NOT an integer, so the fact consumer
        # refuses instead of reading an absence of evidence as a zero.
        "mismatches": len(attributable) if verdict != UNPROVEN else None,
        "support_threshold": min_support,
        "mirror_plane": MIRROR_PLANE,
        "correspondence_residual": quantiles(residual),
        "weight_mirror_worst": worst,
        "attributable_mismatches": len(attributable),
        "unseen_samples": len(unseen),
        "unattributable_disagreements": len(unattributable_disagreements),
        "samples": len(residual),
        "correspondence_bound_mm": round(bound, 6),
        "naming_convention": convention,
        "bones": sorted(bones),
        "vertices": attributable[:max_rows],
        "unseen": unseen[:max_rows],
        "method": {
            "decision": "MIRROR BY SURFACE CORRESPONDENCE, NOT BY INDEX",
            "mirror_plane": MIRROR_PLANE,
            "support_min": min_support,
            "support_min_from": (
                CLEAN_LIMIT_SOURCE.as_posix() + " " + CLEAN_LIMIT_NAME +
                ", read by ast at run time, not copied"),
            "bound_from": ("the subject mesh's own median edge length; "
                           "measured per run, never chosen"),
            "rejected": ("builder/v2/symmetry.py -- its frozen maps are "
                         "v2-lineage only and no map exists for this "
                         "shell"),
            "promoted_from": ("blender_scripts/authoring/motion/"
                              "clavicle_weights.py, owned by "
                              "z4-clavicle-weights"),
        },
        "mandatory_self_report": (
            "without the residual a mirror disagreement caused by a "
            "geometrically asymmetric surface is indistinguishable from "
            "an asymmetric weight field, and the probe would convict the "
            "weights for the mesh's shape"),
        "why_unproven_is_not_a_pass": (
            "samples whose correspondence landed further than the "
            "subject's own median edge from the mirrored position were "
            "not seen by this instrument. Reporting zero mismatches for "
            "them would be reporting an absence of evidence as evidence "
            "of symmetry"),
        "why_the_bound_cannot_be_tuned": (
            "raising the bound can only move samples into the verdict, "
            "which can only expose more disagreement; lowering it can "
            "only move them out, which yields UNPROVEN and never PASS. "
            "PASS at any bound therefore implies PASS at an infinite "
            "bound, which is Z4's original unguarded comparison"),
    }


# ---------------------------------------------------------------------
# THE BVH HALF. Needs bpy and the capacity-1 geometry lease. NOT RUN BY
# THIS LANE -- z6-shoulder-board holds the lease.
# ---------------------------------------------------------------------


def _write(path, record):                         # pragma: no cover
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def collect_samples(mesh_obj, bones, min_support=None):   # pragma: no cover
    """Correspondences for every vertex any named bone supports.

    Z4's `_mirror_job` BVH body, generalised off `clavicle_bones()`.
    Returns `(samples, positions, edges)` so the caller can measure the
    bound from the same mesh it sampled.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    if min_support is None:
        min_support = support_min()
    bones = list(bones)
    mesh = mesh_obj.data
    mw = mesh_obj.matrix_world

    verts = [mw @ v.co for v in mesh.vertices]
    positions = [(v.x * 1000.0, v.y * 1000.0, v.z * 1000.0) for v in verts]
    polys = [list(p.vertices) for p in mesh.polygons]
    edges = [tuple(e.vertices) for e in mesh.edges]

    groups = {g.index: g.name for g in mesh_obj.vertex_groups}
    weights = [{groups[g.group]: g.weight for g in v.groups
                if g.group in groups} for v in mesh.vertices]

    tree = BVHTree.FromPolygons([tuple(v) for v in verts], polys,
                                all_triangles=False)

    samples = []
    for i, row in enumerate(weights):
        if not any(row.get(b, 0.0) >= min_support for b in bones):
            continue
        target = Vector([c / 1000.0 for c in mirror_position(positions[i])])
        hit, _normal, index, distance = tree.find_nearest(target)
        if hit is None:
            continue
        samples.append({
            "index": i,
            "position_mm": positions[i],
            "here": row,
            "there": interpolate_weights(
                polys[index],
                (hit.x * 1000.0, hit.y * 1000.0, hit.z * 1000.0),
                positions, weights),
            "residual_mm": distance * 1000.0,
        })
    return samples, positions, edges


def _mirror_job(args):                            # pragma: no cover
    """Run the instrument over a subject. NEEDS THE LEASE."""
    from blender_scripts.authoring.motion import region_contract as rc

    if bpy is None:
        raise WeightMirrorError(
            "this job needs Blender; run it under the pinned executable "
            "with --background --python")
    bpy.ops.wm.open_mainfile(filepath=str(Path(args.src).resolve()))
    mesh_obj, why = rc._body_mesh()
    bones = list(args.bones) if args.bones else list(rc.limb_bones())

    samples, positions, edges = collect_samples(mesh_obj, bones)
    bound = median_edge_length_mm(edges, positions)
    record = mirror_report(samples, bones, residual_bound_mm=bound)
    record["source"] = {"path": str(args.src)}
    record["body_mesh"] = {"name": mesh_obj.name, "why": why}
    _write(args.out, record)
    return 0


JOBS = {"mirror": _mirror_job}


def main(argv=None):                              # pragma: no cover
    parser = argparse.ArgumentParser(description="bilateral weight mirror")
    parser.add_argument("--job", required=True, choices=sorted(JOBS))
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--bones", nargs="*", default=None)
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parser.parse_args(argv)
    try:
        code = JOBS[args.job](args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        # `blender --background --python X` EXITS 0 WHEN X RAISES.
        # Measured on this pin by Z2-A: a crashed probe that wrote no file
        # at all was recorded `exit_code: 0, outcome: PASSED`.
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":                        # pragma: no cover
    main()
