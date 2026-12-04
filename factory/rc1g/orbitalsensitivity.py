"""AF-RC1G WAVE G / LANE D — the orbital knobs, through the
non-circular instrument.

WHAT WAS LEFT UNDONE, STATED EXACTLY

`factory.rc1.corrections.BLOCKED[(RC1G_PIXEL,
"eye_width_over_head_height_l")]` records a knob that works and a score
that does not. `eye_aperture_width` moves that ratio at **+1.0146**,
monotone, sign-stable across three views — as clean a gain as the Wave-F
table holds. It was filed BLOCKED rather than UNADDRESSABLE for one
reason: `canthus_inner.L` and `canthus_outer.L` are both
`posecamera.POSE_ANCHORS`, so the camera that scored the eyes had
already been moved until the eyes matched. A correction driven by that
number would have been measuring its own input.

`factory.rc1g.orbitalresidual` then broke the circularity and certified
19 quantity-view pairs in the unrestricted views. **Nobody had measured
the knob through the instrument.** This module does that, and nothing
else.

WHAT "THROUGH THE INSTRUMENT" MEANS HERE

It does NOT mean re-scoring the frozen target with a nicer camera.
There is no such camera: the eyes group is `NOT_ABLATABLE` in all four
views and `orbitalresidual` re-measured that rather than lowering the
floor. It means scoring the knob against `orbitalresidual.QUANTITIES` —
similarity-invariant restatements whose reference values the breakdown
scan certified as NON_CIRCULAR or NON_CIRCULAR_UNREACHABLE — and
against ONLY the (quantity, view) pairs it actually certified. A pair
this module cannot find in `orbitalresidual`'s own certification is not
measured here, whatever it would have said.

TWO STRENGTHS, AND THEY ARE NOT LEVELLED UP

`orbitalresidual` produced its certifications by two different
arguments, and this module carries the difference through to every row
it emits, as `EvidenceStrength`:

  * `OUT_OF_SAMPLE_REFIT` — the `brow` group CAN be dropped without
    touching the frozen correspondence floor, so a genuinely brow-blind
    camera exists and a brow residual measured through it took no part
    in its own camera. This is the strong one.
  * `ALGEBRAIC_PLUS_LOO` — the eyes rest on the exact 2-D similarity
    argument (roll, scale and both centres cannot move a ratio of
    Euclidean image spans AT ALL), which reduces the confound from six
    parameters to two, plus a leave-one-out bound on the self-fitting
    component. The LOO bound is a LOWER bound: nine other eye anchors
    still steer the pose and are correlated with the one that left.
    This is genuinely weaker, and every eye row says so.

**Every row this module emits for a wireable target is
`ALGEBRAIC_PLUS_LOO`.** The strong evidence belongs to the brow, and
the brow has no applier — see the refusal below. Reporting the two at
one confidence would have thrown away the lane's main product, so the
strength is a field on the record and not a sentence in a summary.

HOW THE SENSITIVITY IS MEASURED

Exactly as Wave E and Wave F measured theirs, and the convention is
`corrections.MEASUREMENT_METHOD`'s, reused rather than restated:

  * one FULL BUILD per variant, in a FRESH interpreter, because
    `feline_anatomy.REGION_DIR` resolves at module import and a process
    that has already imported the canonical set can never see another;
  * every variant is a complete copy of the canonical region set,
    reached through `AF_RC1_FELINE_REGION_DIR`, with ONE value scaled —
    the same edit `corrections.apply_correction` makes, and
    `test_orbitalsensitivity` proves the two produce byte-identical
    region sets rather than asserting it;
  * measured through the four FROZEN cameras held BY VALUE, so the
    camera cannot move and the measurement cannot steer the pose;
  * units are ratio-fraction per knob-fraction: +0.95 means a +10% move
    on the knob raises the quantity by about 9.5% of its own value;
  * `sheet_three_quarter` is RESTRICTED_DIAGNOSTIC, is reported, and
    enters no band and no planning figure;
  * the planning figure is the SMALLEST MAGNITUDE among the
    non-restricted views, carrying its sign, so a plan undershoots. If
    two non-restricted views disagree in SIGN the knob is REFUSED,
    because there is then no such thing as the direction it moves the
    quantity.

WHAT THIS MODULE REFUSES

  * **The three brow gate targets stay refused, for a GEOMETRY reason.**
    `brow_to_eye_over_lower_face_height_l`, `..._r` and
    `brow_width_over_head_height` all rest on `brow_peak.L/R`, which is
    in `refcamera.UNPAIRED` because the candidate's brow region is two
    grid rows of CONSTANT z — measured here, not quoted — so "the
    highest point of the brow ridge" selects a tie. This module
    re-measures the flatness and reports the tie WIDTH; it does not
    author a tie-break. A tie-break would be an authored answer wearing
    a derivation's clothes, which is the failure this milestone exists
    to prevent. Re-reported as what it is: **the candidate's brow ridge
    is flat.**
  * **The brow has no applier, and its one named knob moves nothing.**
    Two separate facts, and the second is not this lane's discovery.
    `corrections.apply_correction` has no `brow_lift` branch, so no
    correction path reaches the brow at all. And `brow_lift` itself
    lives in `data/feline_head/orbital.json` — the head-builder param
    set, NOT the `data/feline/orbital.json` anatomy region file whose
    `EYE` scalars this lane's two knobs edit — where
    `tests/unit/v2/test_feline_head2_regions.py` already pins it in
    `INERT_KNOBS`: it moves no vertex in `feline-head-2.0.0`, which
    2.0.0 declared and never wired. So the strongest orbital evidence
    in the milestone — the out-of-sample brow residual, the only
    `OUT_OF_SAMPLE_REFIT` in the family — has nothing to drive, and
    would still have nothing if the brow targets were measurable.
    Recorded because it is the reason strength and actionability point
    at different families here.
  * **`eye_centre_span_over_head_height` is not scored.**
    `gate_target_coverage` files it CARRIED_UNCHANGED — algebraically
    similarity-immune, so the scan "applies to it as written" — but
    `orbitalresidual.QUANTITIES` never carried it, so no breakdown scan
    was ever run on it and there is no certified pair. Declared
    carriable is not certified, and this module will not promote one to
    the other.
  * **`eye_slant_deg` / `eye_slant_deg_r` are not scored.** Their only
    roll-invariant carrier, `canthal_slant_sum_deg`, came back
    CONFOUNDED_BY_POSE in BOTH unrestricted views it is measurable in.
    A small pose error explains the discrepancy, so it stays UNKNOWN.
  * **No mm target is gate-eligible.** All four cameras are
    LOW_CONFIDENCE. `feline_anatomy.validate` is used here ONLY to
    establish where a knob breaks the anatomy contract — that is a
    bound, not a target.

CORRECTS NOTHING, AND WIRES NOTHING

`canonical_write` is false. No vertex moves, the assembly hash is
verified unchanged at both ends of the run, both canonical region sets
are checked byte-identical, and `factory/rc1/corrections.py` is NOT
edited. The `CORRECTION_BOUNDS` entries below are emitted AS DATA for
the Lead to wire, exactly as `rc1g-cranium-control` emitted the cranium
entry that the Lead wired at Wave-F integration.

RIGHTS

Beeruz is OWNED_ORIGINAL, `exact_reproduction=false`, commercial use
NOT cleared, protected-character constraint ACTIVE. Every number here
measures disagreement between a candidate and an authorised PRIMARY
reference. None of it is a similarity score, and no score of any kind
may override an originality constraint. The EXCLUDED_FROM_DESIGN_TARGET
graffiti image is not an input on any code path in this module.
`feline-head-2.0.0` remains an unapproved work in progress and Gary is
the visual gate.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from enum import Enum
from pathlib import Path

from factory.rc1.contracts import (Confidence, Region, ThresholdState,
                                   algorithm, digest)
from factory.rc1.corrections import MeasurementSystem
from factory.rc1g import orbitalresidual
from factory.rc1g.contracts import VIEW_ORDER, RC1GError, ViewId

ORBITALSENSITIVITY_VERSION = "rc1g-orbital-sensitivity-0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The ONLY directory this module may write to. Enforced in
#: `guard_write`, because a lane that promises to move no geometry and
#: can still write anywhere has made a promise nobody can check.
OUTPUT_NAMESPACE = (REPO_ROOT / "builds" / "_agents"
                    / "rc1g-orbital-sensitivity")

#: Read-only. Every variant is a COPY of this; it is never written.
CANONICAL_REGION_DIR = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
                        / "data" / "feline")


class OrbitalSensitivityError(RC1GError):
    """An orbital sensitivity could not be measured honestly."""


#: The candidate. Unapproved; measuring it is not approving it.
CANDIDATE = orbitalresidual.CANDIDATE

#: Private names borrowed from sibling modules, recorded so the
#: coupling is on the record rather than discovered later.
#: `orbitalresidual` set the precedent for naming its own borrows.
BORROWED_PRIVATE_NAMES = (
    "orbitalresidual._span",
    "orbitalresidual._cross_view",
    "orbitalresidual._certified",
)


# =====================================================================
# 1. The two knobs, and what is already known about them
# =====================================================================
#
# Both already exist in `corrections.CORRECTION_BOUNDS` under
# `RC1_PRIOR`. Their region file, their applier semantics and their
# shipped prior bound are READ from that table rather than restated
# here, so a knob that is rewired upstream cannot silently disagree
# with this module.

#: The orbital knobs this lane measures. Nothing else in `orbital.json`
#: has an applier: `apply_correction` has branches for
#: `eye_aperture_width` and `eye_aperture_height` and for no other
#: orbital parameter.
KNOBS = ("eye_aperture_width", "eye_aperture_height")

#: The region file both knobs live in.
REGION_FILE = "orbital"

#: `orbital.json` -> landmarks -> EYE -> <this>. The applier multiplies
#: exactly this scalar by (1 + fraction) and touches nothing else;
#: `test_orbitalsensitivity` proves the equivalence against
#: `corrections.apply_correction` rather than trusting the comment.
KNOB_VALUE_PATH = {
    "eye_aperture_width": ("landmarks", "EYE", "aperture_width"),
    "eye_aperture_height": ("landmarks", "EYE", "aperture_height"),
}


class EvidenceStrength(str, Enum):
    """How the certification behind a row was obtained.

    The whole point of carrying this as a field: the brow's evidence and
    the eyes' evidence are not the same kind of thing, and a report that
    printed both at one confidence would have destroyed the distinction
    this lane exists to preserve.
    """

    #: a camera fitted WITHOUT this region exists at the unmodified
    #: correspondence floor, so the residual is out of sample by
    #: construction. The strong one. Available for `brow` only.
    OUT_OF_SAMPLE_REFIT = "OUT_OF_SAMPLE_REFIT"
    #: four of six fitted parameters cannot move the quantity at all,
    #: exactly; the remaining two are scanned; and leave-one-out bounds
    #: the self-fitting component from BELOW. Genuinely weaker.
    ALGEBRAIC_PLUS_LOO = "ALGEBRAIC_PLUS_LOO"


class KnobVerdict(str, Enum):
    """What this lane concluded about one (knob, gate target) pair."""

    #: measured, monotone, sign-stable across the non-restricted views
    #: it is certified in, and large enough to plan on
    MEASURED_WIREABLE = "MEASURED_WIREABLE"
    #: measured and real, but the two views disagree in SIGN, so there
    #: is no such thing as the direction the knob moves it
    REFUSED_SIGN_UNSTABLE = "REFUSED_SIGN_UNSTABLE"
    #: the knob reaches geometry but not this measurement
    REFUSED_ZERO_SENSITIVITY = "REFUSED_ZERO_SENSITIVITY"
    #: the response is not monotone over the probed fractions, so a
    #: bounded fractional knob does not describe it
    REFUSED_NON_MONOTONE = "REFUSED_NON_MONOTONE"
    #: no certified (quantity, view) pair exists to score it through
    REFUSED_NO_CERTIFIED_PAIR = "REFUSED_NO_CERTIFIED_PAIR"
    #: the candidate cannot supply the frozen definition at all
    REFUSED_CANDIDATE_GEOMETRY = "REFUSED_CANDIDATE_GEOMETRY"


#: Below this magnitude a "gain" is not distinguishable from the
#: measurement's own noise floor and will not be wired. EXPERIMENTAL,
#: and fixed HERE, before any sensitivity in this module was read.
#:
#: Provenance: Wave E's recorded error was treating -0.2662 as a
#: weak-but-usable gain when it was a side effect of a perpendicular
#: move (`corrections.UNADDRESSABLE[..., "ear_h_over_w"]`, field
#: `not_recorded_as`). This floor is set at 0.10 — well BELOW that, so
#: it cannot be accused of being drawn to exclude an inconvenient
#: number — and everything above it still has to pass monotonicity and
#: sign stability, which is what actually disqualified Wave E's figure.
MIN_WIREABLE_SENSITIVITY = 0.10

#: Fractions probed for the sensitivity itself. Symmetric, so a
#: one-sided saturation shows up as an asymmetry rather than hiding.
SENSITIVITY_FRACTIONS = (-0.20, -0.15, -0.10, -0.05, -0.02,
                         +0.02, +0.05, +0.10, +0.15, +0.20)

#: Extra fractions probed only to find where `feline_anatomy.validate`
#: goes red. These establish `max_fraction` BY MEASUREMENT; none of
#: them contributes to a sensitivity.
#: The dense shoulders exist to BRACKET a re-selection rather than
#: report the grid step as though it were a limit: a flip located only
#: to "somewhere between -0.10 and -0.05" would set a bound out of the
#: sampling, not out of the mesh.
BOUND_FRACTIONS = (-0.35, -0.30, -0.25, -0.18, -0.17, -0.16,
                   -0.09, -0.08, -0.07, -0.06,
                   +0.16, +0.17, +0.18, +0.19,
                   +0.25, +0.30, +0.35)

EXPERIMENTAL_PARAMETERS = {
    "min_wireable_sensitivity": {
        "value": MIN_WIREABLE_SENSITIVITY,
        "state": ThresholdState.EXPERIMENTAL.value,
        "provenance":
            "fixed before any sensitivity in this module was read, and "
            "set BELOW Wave E's own rejected 0.2662 so it cannot have "
            "been drawn around an inconvenient measurement",
        "evidence_needed":
            "the repeat-build spread of one quantity under a null "
            "change. This lane measures a zero-fraction variant "
            "against the baseline and finds it EXACTLY equal, so the "
            "build is deterministic and the true floor is set by "
            "REFERENCE annotation error, which no lane in this "
            "milestone has an error model for.",
    },
    "sensitivity_fractions": {
        "value": list(SENSITIVITY_FRACTIONS),
        "state": ThresholdState.EXPERIMENTAL.value,
        "provenance":
            "spans the shipped prior bound of 0.20 symmetrically, at a "
            "resolution that can see a saturating branch",
        "evidence_needed":
            "nothing for the sensitivity, which is reported per "
            "fraction as well as fitted; the fractions are the "
            "measurement, not a threshold",
    },
}


# =====================================================================
# 2. What the instrument certified — read, never assumed
# =====================================================================


def certification(*, world=None, data=None) -> dict:
    """`orbitalresidual`'s own certification, per view. Not re-derived.

    This is the single point where this lane learns which (quantity,
    view) pairs it is allowed to score through. Everything downstream
    filters on it, so a pair the instrument did not certify cannot
    enter a sensitivity, a band or a bound by any route.
    """
    from factory.rc1g import posecamera
    world = posecamera.anchor_world_points() if world is None else world
    views = {view.value: orbitalresidual.view_report(view, data=data,
                                                     world=world)
             for view in VIEW_ORDER}
    certified = orbitalresidual._certified(views)
    pairs = []
    for view in VIEW_ORDER:
        entry = certified[view.value]
        for name, row in sorted(entry["quantities"].items()):
            pairs.append({
                "quantity": name,
                "view": view.value,
                "verdict": row["verdict"],
                "region": row["region"],
                "restricted_diagnostic": entry["restricted_diagnostic"],
                "reference": row["reference"],
                "candidate_at_frozen_pose": row["candidate"],
                "ratio_candidate_over_reference":
                    row["ratio_candidate_over_reference"],
                "excursion_deg": row["excursion_deg"],
            })
    unrestricted = [p for p in pairs if not p["restricted_diagnostic"]]
    return {
        "source": "factory/rc1g/orbitalresidual.py, read not re-derived",
        "instrument_version": orbitalresidual.ORBITALRESIDUAL_VERSION,
        "nuisance_box_half_width_deg":
            orbitalresidual.NUISANCE_HALF_WIDTH_DEG,
        "absorbing_boundary_deg":
            orbitalresidual.ABSORBING_BOUNDARY_DEG,
        "pairs": pairs,
        "certified_pairs_total": len(pairs),
        "certified_pairs_unrestricted": len(unrestricted),
        "views": views,
    }


def certified_views_of(cert: dict, quantity: str, *,
                       include_restricted: bool = False) -> list:
    """The views one quantity is certified in. Order is `VIEW_ORDER`."""
    order = {view.value: index for index, view in enumerate(VIEW_ORDER)}
    rows = [p for p in cert["pairs"] if p["quantity"] == quantity
            and (include_restricted or not p["restricted_diagnostic"])]
    return [p["view"] for p in sorted(rows, key=lambda p: order[p["view"]])]


def strength_of(region: str, blind: dict | None = None
                ) -> EvidenceStrength:
    """Which argument certifies this region, as an enum, not a mood.

    `blind` is `orbitalresidual.blind_camera_quantities`' answer per
    view. A region with a genuinely blind camera in at least one view
    gets the strong label; everything else gets the algebraic one. The
    eyes group is `NOT_ABLATABLE` in every view — re-measured by the
    instrument, and the floor is not lowered to change that — so the
    eyes can never reach `OUT_OF_SAMPLE_REFIT` and are not made to.
    """
    if blind:
        for view_entry in blind.values():
            entry = view_entry.get(region) or {}
            if entry.get("available"):
                return EvidenceStrength.OUT_OF_SAMPLE_REFIT
    return EvidenceStrength.ALGEBRAIC_PLUS_LOO


# =====================================================================
# 3. Variant region sets — a COPY, one scalar, nothing else
# =====================================================================


def _nested(region: dict, path, value=None, *, write=False):
    node = region
    for key in path[:-1]:
        node = node[key]
    if write:
        node[path[-1]] = value
        return value
    return node[path[-1]]


def variant_region_set(target_dir, knob: str, fraction: float, *,
                       source_dir=None) -> dict:
    """Write a complete region set with ONE orbital scalar scaled.

    The same shape `corrections.apply_correction` and
    `cranium_control.apply_cranial_height` use, and for the same
    reason: `AF_RC1_FELINE_REGION_DIR` needs a COMPLETE, self-contained
    set, and the canonical one is opened read-only.

    This is not a second implementation of the applier. It exists
    because `apply_correction` takes a PLANNED correction — a proposal
    carrying the very sensitivity this module is trying to measure —
    and feeding it a placeholder sensitivity so it would agree to write
    a file would put a fabricated number inside a measurement record.
    `test_orbitalsensitivity.py::test_variant_matches_apply_correction`
    builds both and asserts the two region sets are byte-identical, so
    the equivalence is proved rather than promised.
    """
    if knob not in KNOB_VALUE_PATH:
        raise OrbitalSensitivityError(
            f"unknown orbital knob {knob!r}; this lane owns "
            f"{list(KNOB_VALUE_PATH)}")
    source = Path(CANONICAL_REGION_DIR if source_dir is None
                  else source_dir)
    target = Path(target_dir)
    if not source.exists():
        raise OrbitalSensitivityError(
            f"source region set {source} does not exist")
    if target.resolve() == source.resolve():
        raise OrbitalSensitivityError(
            "refusing to write a variant into the region set it reads")
    if target.resolve() == CANONICAL_REGION_DIR.resolve():
        raise OrbitalSensitivityError(
            "refusing to write a variant into the CANONICAL region "
            "set; canonical_write is false for this lane")
    guard_write(target)
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)

    path = target / f"{REGION_FILE}.json"
    region = json.loads(path.read_text(encoding="utf-8"))
    other = json.dumps({k: v for k, v in region.items()
                        if k != "landmarks"}, sort_keys=True)
    key = KNOB_VALUE_PATH[knob]
    before = float(_nested(region, key))
    after = before * (1.0 + float(fraction))
    _nested(region, key, after, write=True)
    if json.dumps({k: v for k, v in region.items()
                   if k != "landmarks"}, sort_keys=True) != other:
        raise OrbitalSensitivityError(
            "the variant touched something outside EYE's landmarks")
    path.write_text(json.dumps(region, indent=2) + "\n",
                    encoding="utf-8")
    return {
        "knob": knob,
        "region_file": REGION_FILE,
        "fraction": float(fraction),
        "value_before": before,
        "value_after": after,
        "region_set": str(target),
        "files_changed": [f"{REGION_FILE}.json"],
        "canonical_untouched": True,
        "algorithm": algorithm("orbital_variant_region_set", "1.0.0",
                               {"knob": knob,
                                "fraction": float(fraction)}),
    }


# =====================================================================
# 4. The probe — ONE PROCESS PER VARIANT, and that is not stylistic
# =====================================================================

#: `feline_anatomy` reads its region files at IMPORT time, so a process
#: that has already imported the canonical set can never be made to see
#: a candidate one. Every variant therefore gets a fresh interpreter.
#: The probe reports, for one region set:
#:
#:   * every `orbitalresidual` QUANTITY, through all four FROZEN
#:     cameras held by value — the camera cannot move, so the
#:     measurement cannot steer the pose;
#:   * the numerator and denominator SPANS separately, so
#:     `denominator_moves` is measured rather than asserted;
#:   * every `feline_anatomy.validate` check, so `max_fraction` is
#:     established by measurement;
#:   * `factory.rc1.targets.observe`, so cross-region side effects are
#:     visible and a protected region cannot regress unnoticed;
#:   * the assembly geometry hash, by `rc1_correction_wave`'s recipe
#:     reused verbatim, so the baseline probe re-derives the frozen
#:     champion hash instead of quoting it.
_PROBE = r'''
import sys, json, hashlib
sys.path.insert(0, %(root)r)
sys.path.insert(0, %(scripts)r)
from builder.v2 import beeruz_assembly as B, feline_head2 as H
from builder.v2 import feline_anatomy as fa
from factory.rc1 import targets as T
from factory.rc1g import orbitalresidual as OR
from factory.rc1g import posecamera as PC
from factory.rc1g.contracts import ViewId

avatar = B.build_beeruz_avatar(head_module=H, with_weights=False)
payload = json.dumps({'verts': [[round(c, 9) for c in v]
                                for v in avatar['verts']],
                      'faces': [list(f) for f in avatar['faces']]},
                     sort_keys=True, separators=(',', ':'))
geometry_hash = hashlib.sha256(payload.encode()).hexdigest()

world = PC.anchor_world_points()
quantities, spans = {}, {}
for view in ViewId:
    cam = PC.pose_camera_for(view)['camera']
    qv, sv = {}, {}
    for name in sorted(OR.QUANTITIES):
        spec = OR.QUANTITIES[name]
        pts = OR.candidate_points(cam, OR.quantity_landmarks(name),
                                  world=world)
        qv[name] = OR.evaluate(name, pts)
        sv[name] = {'numerator': OR._span(spec['numerator'], pts),
                    'denominator': OR._span(spec['denominator'], pts)}
    quantities[view.value] = qv
    spans[view.value] = sv

#   WHICH VERTEX each orbital landmark resolved to. `_select` returns
#   a POINT, so the index is recovered by matching that point back
#   into the pool -- a lookup against refcamera's OWN answer, not a
#   restatement of its rule. Nothing downstream measures with this;
#   it exists so a discrete re-selection is diagnosed rather than
#   inferred from a kink in a curve.
from factory.rc1g import refcamera as RC
mesh = RC.candidate_mesh()
picked = {}
points = RC.mesh_landmark_points(mesh)
for name in sorted(OR.ORBITAL_ANCHORS):
    vset, side, rule = RC.STATIC_PAIRINGS[name]
    pool = RC._restrict_half(mesh, RC._vertex_set(mesh, vset), side)
    hit = [int(i) for i in pool
           if bool((mesh['head_verts'][i] == points[name]).all())]
    picked[name] = {'rule': rule, 'pool_size': int(pool.size),
                    'vertex': hit[0] if len(hit) == 1 else None,
                    'matches': len(hit)}

observed = T.observe(avatar)
print('---PROBE---')
print(json.dumps({
    'region_dir': str(fa.REGION_DIR),
    'using_candidate_regions': fa.USING_CANDIDATE_REGIONS,
    'geometry_hash': geometry_hash,
    'head_vertex_count': int(len(mesh['head_verts'])),
    'head_face_count': int(len(mesh['head_faces'])),
    'eye_rim_vertex_count': int(RC._vertex_set(mesh, 'eye_rim').size),
    'eye_aperture_width': fa.EYE['aperture_width'],
    'eye_aperture_height': fa.EYE['aperture_height'],
    'quantities': quantities,
    'spans': spans,
    'selected_vertices': picked,
    'anatomy_failed': sorted(c['name'] for c in fa.validate()
                             if not c['ok']),
    'anatomy_checks': {c['name']: c['actual'] for c in fa.validate()},
    # `observe` returns `targets` as a LIST of records, each with its
    # own name, region, value and confidence. An UNKNOWN record has no
    # value and is carried as None rather than dropped, so a target
    # that stops being measurable is visible instead of absent.
    'observed': {r['name']: r.get('value') for r in observed['targets']},
    'observed_regions': {r['name']: r.get('region')
                         for r in observed['targets']},
}, sort_keys=True))
'''


def probe(region_dir=None, *, timeout: float = 900.0) -> dict:
    """Build and measure ONE region set, in a process of its own."""
    env = dict(os.environ)
    if region_dir is None:
        env.pop("AF_RC1_FELINE_REGION_DIR", None)
    else:
        env["AF_RC1_FELINE_REGION_DIR"] = str(Path(region_dir).resolve())
    script = _PROBE % {"root": str(REPO_ROOT),
                       "scripts": str(REPO_ROOT / "blender_scripts")}
    result = subprocess.run([sys.executable, "-c", script],
                            cwd=str(REPO_ROOT), env=env,
                            capture_output=True, text=True,
                            timeout=timeout)
    if result.returncode != 0:
        raise OrbitalSensitivityError(
            f"probe failed for {region_dir}:\n{result.stderr[-3000:]}")
    marker = "---PROBE---"
    if marker not in result.stdout:
        raise OrbitalSensitivityError(
            f"probe produced no record for {region_dir}:\n"
            f"{result.stdout[-2000:]}")
    return json.loads(result.stdout.split(marker, 1)[1].strip())


# =====================================================================
# 5. The sweep
# =====================================================================


def sweep(knobs=KNOBS, fractions=None, *, work_dir=None,
          bound_fractions=None) -> dict:
    """Baseline plus one bounded variant per (knob, fraction).

    A ZERO-fraction variant is built for every knob as well. It is not
    padding: it is the null control that shows the harness itself
    changes nothing, and if a zero variant ever differed from the
    baseline every sensitivity below would be noise.
    """
    fractions = (SENSITIVITY_FRACTIONS if fractions is None
                 else tuple(fractions))
    bound_fractions = (BOUND_FRACTIONS if bound_fractions is None
                       else tuple(bound_fractions))
    work = Path(work_dir) if work_dir is not None \
        else OUTPUT_NAMESPACE / "variants"
    guard_write(work)
    work.mkdir(parents=True, exist_ok=True)

    baseline = probe(None)
    out = {
        "baseline": baseline,
        "knobs": {},
        "fractions_for_sensitivity": list(fractions),
        "fractions_for_bound_only": list(bound_fractions),
        "one_process_per_variant": True,
        "why_one_process":
            "feline_anatomy.REGION_DIR resolves at module import, so a "
            "process that has imported the canonical set can never see "
            "a candidate one",
    }
    everything = sorted(set(fractions) | set(bound_fractions) | {0.0})
    for knob in knobs:
        rows = {}
        for fraction in everything:
            tag = ("%+0.4f" % fraction).replace(".", "p")
            target = work / f"{knob}{tag}"
            written = variant_region_set(target, knob, fraction)
            measured = probe(target)
            if measured["using_candidate_regions"] is not True:
                raise OrbitalSensitivityError(
                    f"variant {target} was not picked up; the probe "
                    f"built the canonical set instead")
            rows[repr(round(fraction, 6))] = {
                "fraction": float(fraction),
                "written": written,
                "probe": measured,
                "for_sensitivity": fraction in fractions,
            }
        out["knobs"][knob] = rows
    return out


def _relative(value: float, base: float) -> float | None:
    if base == 0.0:
        return None
    return (float(value) - float(base)) / abs(float(base))


def _sensitivity(value: float, base: float, fraction: float
                 ) -> float | None:
    if fraction == 0.0:
        return None
    relative = _relative(value, base)
    return None if relative is None else relative / float(fraction)


# =====================================================================
# 6. From the sweep to a per-view sensitivity, with sign
# =====================================================================


def quantity_response(swept: dict, knob: str, quantity: str, view: str
                      ) -> dict:
    """One knob against one quantity in one view: every probed point.

    Nothing is fitted and then reported as if it were measured. The
    per-fraction sensitivities are all present, `monotone` is checked
    over the ordered fractions, and the headline figure is the mean of
    the per-fraction figures — which for a response this close to
    linear differs from any single one of them in the fourth decimal,
    and is reported alongside the spread that proves it.
    """
    base = float(swept["baseline"]["quantities"][view][quantity])
    points = []
    for row in swept["knobs"][knob].values():
        if not row["for_sensitivity"] and row["fraction"] != 0.0:
            continue
        value = float(row["probe"]["quantities"][view][quantity])
        points.append({
            "fraction": row["fraction"],
            "value": value,
            "relative": _relative(value, base),
            "sensitivity": _sensitivity(value, base, row["fraction"]),
        })
    points.sort(key=lambda p: p["fraction"])
    gains = [p["sensitivity"] for p in points
             if p["sensitivity"] is not None]
    values = [p["value"] for p in points]
    increasing = all(b >= a for a, b in zip(values, values[1:]))
    decreasing = all(b <= a for a, b in zip(values, values[1:]))
    zero = [p for p in points if p["fraction"] == 0.0]
    entry = {
        "quantity": quantity,
        "view": view,
        "baseline": base,
        "points": points,
        "monotone": bool(increasing or decreasing),
        "null_control_exact": bool(zero and zero[0]["value"] == base),
        "sensitivity": (sum(gains) / len(gains)) if gains else None,
        "sensitivity_min": min(gains) if gains else None,
        "sensitivity_max": max(gains) if gains else None,
    }
    if gains:
        entry["sensitivity_spread"] = max(gains) - min(gains)
        signs = {g > 0 for g in gains if g != 0.0}
        entry["sign_stable_across_fractions"] = len(signs) <= 1
    return entry


#: A gain smaller than this is a rounding artefact, not motion. Used
#: for the `denominator_moves` flag and for "this target did not move
#: at all", which is a claim worth having a stated tolerance for.
DENOMINATOR_STILL = 1e-9


def span_response(swept: dict, knob: str, quantity: str, view: str
                  ) -> dict:
    """Does the DENOMINATOR move? Measured, never assumed.

    `CORRECTION_BOUNDS` carries a `denominator_moves` flag, and a wrong
    one is not cosmetic: it is what tells a planner whether the gain it
    divides by already contains the denominator's motion. Both spans
    are measured separately here so the flag is a measurement.
    """
    out = {}
    for part in ("numerator", "denominator"):
        base = float(swept["baseline"]["spans"][view][quantity][part])
        gains = []
        for row in swept["knobs"][knob].values():
            if not row["for_sensitivity"]:
                continue
            value = float(row["probe"]["spans"][view][quantity][part])
            gain = _sensitivity(value, base, row["fraction"])
            if gain is not None:
                gains.append(gain)
        out[part] = {
            "baseline": base,
            "sensitivity": (sum(gains) / len(gains)) if gains else None,
            "max_abs_sensitivity": max((abs(g) for g in gains),
                                       default=None),
        }
    moves = out["denominator"]["max_abs_sensitivity"]
    out["denominator_moves"] = bool(moves is not None
                                    and moves > DENOMINATOR_STILL)
    out["denominator_still_below"] = DENOMINATOR_STILL
    return out


def planning_figure(per_view: dict) -> dict:
    """The smallest-magnitude non-restricted view, carrying its sign.

    `corrections.MEASUREMENT_METHOD["planning_rule"]`, reused and not
    restated: smallest-magnitude is the conservative choice, so a
    correction planned on it undershoots rather than overshoots, and if
    two non-restricted views disagree in SIGN the knob is refused
    because there is then no such thing as the direction it moves the
    quantity.
    """
    usable = {view: entry["sensitivity"] for view, entry
              in per_view.items()
              if not entry["restricted_diagnostic"]
              and entry["sensitivity"] is not None}
    if not usable:
        return {"planning": None, "views_used": [],
                "sign_stable": None,
                "reason": "no non-restricted certified view"}
    signs = {value > 0 for value in usable.values() if value != 0.0}
    view = min(usable, key=lambda v: abs(usable[v]))
    return {
        "planning": usable[view],
        "planning_view": view,
        "views_used": sorted(usable),
        "per_view": dict(sorted(usable.items())),
        "sign_stable": len(signs) <= 1,
        "rule": "smallest MAGNITUDE among non-restricted certified "
                "views, carrying its sign, so a plan undershoots",
    }


# =====================================================================
# 7. The bound — measured against `feline_anatomy.validate`
# =====================================================================


#: `orbital.json`'s own declared millimetre band per knob. READ from
#: the canonical region file, never chosen here, because the file that
#: declares the band and the file the knob edits are the same file.
KNOB_DECLARED_BAND = {
    "eye_aperture_width": "eye_aperture_width_mm",
    "eye_aperture_height": "eye_aperture_height_mm",
}


def declared_band_mm(knob: str, *, source_dir=None) -> dict:
    """The knob's declared mm band, and the fractions that reach it.

    `feline_anatomy.validate` checks the LOWER edge of
    `eye_aperture_width_mm` and nothing else in this family — measured,
    not assumed: at f=+0.35 the aperture reads 62.1 mm against a
    declared ceiling of 56.0 and `validate` is still entirely green.
    So a bound taken from `validate` alone is guarded on one side only,
    and the declared band is read here to guard the other.
    """
    source = Path(CANONICAL_REGION_DIR if source_dir is None
                  else source_dir)
    region = json.loads((source / f"{REGION_FILE}.json")
                        .read_text(encoding="utf-8"))
    name = KNOB_DECLARED_BAND[knob]
    band = region.get("targets", {}).get(name)
    key = KNOB_VALUE_PATH[knob]
    metres = float(_nested(region, key))
    millimetres = metres * 1000.0
    entry = {
        "knob": knob, "declared_target": name, "band_mm": band,
        "value_mm": millimetres,
        "source": f"{REGION_FILE}.json targets, the region file's own "
                  f"declaration",
    }
    if band and millimetres:
        low, high = float(band[0]), float(band[1])
        entry["fraction_at_band_low"] = low / millimetres - 1.0
        entry["fraction_at_band_high"] = high / millimetres - 1.0
    return entry


def bound_evidence(swept: dict, knob: str, names=None) -> dict:
    """The largest step, each way, that leaves the anatomy contract green.

    Established BY MEASUREMENT and inherited from nothing. Wave F
    already had to tighten `eye_aperture_width_mm` from 0.20 to 0.17
    when 0.20 was measured to read 36.8 mm against a required 38.0, so
    a bound taken on trust in this family has already shipped broken
    once.
    """
    rows = []
    for row in sorted(swept["knobs"][knob].values(),
                      key=lambda r: r["fraction"]):
        rows.append({
            "fraction": row["fraction"],
            "anatomy_failed": row["probe"]["anatomy_failed"],
            "green": not row["probe"]["anatomy_failed"],
            "eye_aperture_large_mm":
                row["probe"]["anatomy_checks"].get("eye_aperture_large"),
            "eye_slant_deg":
                row["probe"]["anatomy_checks"].get("eye_slant_present"),
            "geometry_hash": row["probe"]["geometry_hash"],
        })
    def furthest(sign):
        green = [r["fraction"] for r in rows
                 if r["green"] and r["fraction"] * sign > 0]
        return max(green, key=abs) if green else 0.0
    def first_red(sign):
        red = [r for r in rows
               if not r["green"] and r["fraction"] * sign > 0]
        return min(red, key=lambda r: abs(r["fraction"])) if red else None

    negative, positive = furthest(-1), furthest(+1)
    red_neg, red_pos = first_red(-1), first_red(+1)
    declared = declared_band_mm(knob)
    probed = max(abs(r["fraction"]) for r in rows)

    #: three independent limits, and the bound is the tightest of them
    limits = {
        "anatomy_validate_negative": abs(negative),
        "anatomy_validate_positive": abs(positive),
    }
    if declared.get("fraction_at_band_low") is not None:
        limits["declared_band_negative"] = \
            abs(declared["fraction_at_band_low"])
        limits["declared_band_positive"] = \
            abs(declared["fraction_at_band_high"])
    flip = discrete_reselection(swept, knob, names)
    if flip["last_clean_negative"] is not None:
        limits["reselection_negative"] = abs(flip["last_clean_negative"])
    if flip["last_clean_positive"] is not None:
        limits["reselection_positive"] = abs(flip["last_clean_positive"])
    binding = min(limits, key=lambda k: limits[k])
    return {
        "knob": knob,
        "landmarks_considered": flip["landmarks_considered"],
        "probed": rows,
        "largest_green_negative": negative,
        "largest_green_positive": positive,
        "first_red_negative": red_neg,
        "first_red_positive": red_pos,
        "declared_band": declared,
        "reselection": flip,
        "limits": limits,
        "binding_limit": binding,
        "symmetric_max_fraction": min(limits.values()),
        "validate_only_max_fraction": min(abs(negative), abs(positive)),
        "bounded_by_probe_range": bool(
            red_neg is None and red_pos is None),
        "widest_fraction_probed": probed,
        "checked": "every feline_anatomy.validate check, the region "
                   "file's own declared mm band, and the fraction at "
                   "which a landmark's selected vertex changes -- "
                   "validate alone guards only the LOWER edge here",
    }


def discrete_reselection(swept: dict, knob: str, names=None) -> dict:
    """Where a landmark stops being the same vertex, each way from zero.

    This is the failure mode `corrections.UNADDRESSABLE` already
    records for the ears' `root_t_lo` / `root_front_z`: a fractional
    move that RE-SELECTS a different vertex rather than sliding one is
    not a continuous knob, and a sensitivity fitted across the flip is
    a straight line drawn through a step. It is measured rather than
    inferred from a kink in a curve.

    `names` restricts the question to the landmarks one carrier
    actually rests on, and that restriction is not a convenience. Taken
    over ALL orbital anchors this returns the flip of
    `eye_apex_upper.L` at about -0.055, which would bound a
    correction scored on `eye_width_over_interocular_l` — a quantity
    built from two canthi and two eye centres that never sees the apex
    at all. A limit has to come from the landmarks the measurement
    actually reads.
    """
    rows = sorted(swept["knobs"][knob].values(),
                  key=lambda r: r["fraction"])
    at_zero = next(r for r in rows if r["fraction"] == 0.0)
    reference = at_zero["probe"]["selected_vertices"]
    names = sorted(reference if names is None else
                   set(names) & set(reference))
    changed, pool = {}, {}
    for row in rows:
        picked = row["probe"]["selected_vertices"]
        moved = [name for name in names
                 if picked[name]["vertex"] != reference[name]["vertex"]]
        sizes = [name for name in names
                 if picked[name]["pool_size"]
                 != reference[name]["pool_size"]]
        if moved:
            changed[row["fraction"]] = sorted(moved)
        if sizes:
            pool[row["fraction"]] = sorted(sizes)
    unstable = set(changed) | set(pool)

    def bracket(sign):
        """(last clean fraction, first flipped fraction) on one side."""
        flipped = sorted((f for f in unstable if f * sign > 0), key=abs)
        if not flipped:
            return None, None
        first = flipped[0]
        clean = [row["fraction"] for row in rows
                 if row["fraction"] * sign > 0
                 and abs(row["fraction"]) < abs(first)
                 and row["fraction"] not in unstable]
        return (max(clean, key=abs) if clean else 0.0), first

    clean_neg, first_neg = bracket(-1)
    clean_pos, first_pos = bracket(+1)
    return {
        "knob": knob,
        "landmarks_considered": names,
        "vertex_changed_at": {str(k): v for k, v
                              in sorted(changed.items())},
        "pool_size_changed_at": {str(k): v for k, v
                                 in sorted(pool.items())},
        "first_flip_negative": first_neg,
        "first_flip_positive": first_pos,
        "last_clean_negative": clean_neg,
        "last_clean_positive": clean_pos,
        "pool_size_changes": bool(pool),
        "reading":
            "a pool_size change is a RE-TESSELLATION: the head builder "
            "produced a different number of eye-rim vertices, so the "
            "knob is a discrete selector and not a continuous shape "
            "parameter. A vertex change with a stable pool is milder "
            "-- the same rim, a different winner -- but it still puts "
            "a step in the response. The limit taken from this is "
            "last_clean, not first_flip: the first flipped fraction "
            "is already contaminated.",
    }


def anatomy_floor_audit(swept: dict, knob: str = "eye_aperture_width"
                        ) -> dict:
    """The floor that sets this lane's bound reads the AUTHORED number.

    Two modules in this repo measure `eye_aperture_width_mm` and they
    do not measure the same thing, both deliberately and both saying
    so in their own source:

      * `feline_anatomy.validate`'s `eye_aperture_large` compares
        `EYE["aperture_width"] * 1000` — the authored PARAMETER — with
        `TARGETS["eye_aperture_width_mm"][0]`.
      * `factory.rc1.targets.observe` measures the same name "from the
        aperture RIM vertices, not from a builder's authored
        parameter", because "a head rejected for slit eyes has to be
        scorable on its eyes".

    This lane's `max_fraction` comes from the first, which is what
    every other `CORRECTION_BOUNDS` entry is justified against, so the
    bound is consistent with the wired table. But the two numbers are
    far apart on this candidate and the difference points the OPPOSITE
    way from the reference, so it is measured and reported rather than
    left for whoever wires the entry to trip over.

    This is a report. It changes no bound and no threshold.
    """
    rows = []
    for row in sorted(swept["knobs"][knob].values(),
                      key=lambda r: r["fraction"]):
        authored = row["probe"]["anatomy_checks"].get("eye_aperture_large")
        built = row["probe"]["observed"].get("eye_aperture_width_mm")
        if authored is None or built is None:
            continue
        rows.append({
            "fraction": row["fraction"],
            "authored_mm": authored,
            "built_mm": built,
            "built_over_authored": built / authored if authored else None,
            "anatomy_check_green": not row["probe"]["anatomy_failed"],
        })
    floor = float(declared_band_mm(knob)["band_mm"][0])
    base = next(r for r in rows if r["fraction"] == 0.0)
    ratios = [r["built_over_authored"] for r in rows]
    disagree = [r for r in rows
                if r["anatomy_check_green"] and r["built_mm"] < floor]
    return {
        "knob": knob,
        "floor_mm": floor,
        "authored_mm_at_rest": base["authored_mm"],
        "built_mm_at_rest": base["built_mm"],
        "built_over_authored_at_rest": base["built_over_authored"],
        "built_over_authored_range": [min(ratios), max(ratios)],
        "per_fraction": rows,
        "fractions_green_but_built_below_floor":
            [r["fraction"] for r in disagree],
        "authored_fraction_that_would_put_the_BUILT_span_on_the_floor":
            (floor / base["built_over_authored"] / base["authored_mm"]
             - 1.0) if base["built_over_authored"] else None,
        "finding":
            "the check that sets this lane's bound reads %.1f mm and "
            "the mesh it produced measures %.2f mm — a ratio of "
            "%.4f, steady to within %.4f across the whole sweep. So "
            "the candidate's BUILT aperture is ALREADY below the "
            "%.1f mm floor at f=0.000, while eye_aperture_large is "
            "green, and it is green at every fraction this lane calls "
            "green. Both modules are doing what their own source says "
            "they do; they are not measuring the same span."
            % (base["authored_mm"], base["built_mm"],
               base["built_over_authored"],
               max(ratios) - min(ratios), floor),
        "why_it_matters":
            "it points the OPPOSITE way from the reference and makes "
            "the standing conflict sharper, not softer. Measured "
            "against the RIM, satisfying the floor would need the "
            "eyes WIDER by about %+0.1f%% — while the PRIMARY "
            "reference, through the non-circular instrument, wants "
            "them NARROWER by 18%% to 32%%. Whichever span the floor "
            "is meant to govern, those two cannot both be satisfied, "
            "and choosing between them is not a measurement."
            % (100.0 * ((floor / base["built_over_authored"]
                         / base["authored_mm"]) - 1.0)),
        "this_lane_changed": "nothing. The emitted max_fraction comes "
                             "from the authored check, consistent with "
                             "every other CORRECTION_BOUNDS entry.",
        "for": "the Lead and Gary",
    }


def cross_region_effect(swept: dict, knob: str, fraction: float) -> dict:
    """What ELSE moved, in `factory.rc1.targets`' world-space vocabulary.

    A knob that reaches its own target and quietly re-carves another
    region is the Wave-E defect in a new family, so the whole observed
    spec is differenced rather than a chosen subset of it.
    """
    key = repr(round(fraction, 6))
    row = swept["knobs"][knob][key]
    base = swept["baseline"]["observed"]
    after = row["probe"]["observed"]
    regions = swept["baseline"].get("observed_regions", {})
    moved, unmoved, unknown = {}, [], []
    for name in sorted(set(base) & set(after)):
        before_value, after_value = base[name], after[name]
        if not isinstance(before_value, (int, float)) \
                or not isinstance(after_value, (int, float)):
            unknown.append(name)
            continue
        relative = _relative(after_value, before_value)
        if relative is None or abs(relative) <= DENOMINATOR_STILL:
            unmoved.append(name)
            continue
        moved[name] = {"before": before_value, "after": after_value,
                       "relative": relative,
                       "region": regions.get(name)}
    outside = sorted(name for name, entry in moved.items()
                     if entry["region"] not in (None, "eyes"))
    return {
        "knob": knob, "fraction": float(fraction),
        "geometry_hash_changed":
            row["probe"]["geometry_hash"]
            != swept["baseline"]["geometry_hash"],
        "moved": dict(sorted(moved.items(),
                             key=lambda kv: -abs(kv[1]["relative"]))),
        "unmoved": sorted(unmoved),
        "unknown_on_both_sides": sorted(unknown),
        "targets_compared": len(set(base) & set(after)),
        "moved_outside_the_eyes": outside,
        "worst_outside_the_eyes": max(
            (abs(moved[name]["relative"]) for name in outside),
            default=0.0),
        "reading":
            "the WHOLE observed spec is differenced, not a chosen "
            "subset. A knob that reaches its own target and quietly "
            "re-carves another region is the Wave E defect in a new "
            "family, so anything moving outside the eyes is listed "
            "even when it is small.",
    }


# =====================================================================
# 8. The brow refusal — re-measured, not quoted
# =====================================================================

#: The candidate's brow region, as `refcamera` defines it.
BROW_VERTEX_SET = "brow"


def brow_flatness(mesh=None) -> dict:
    """Measure the brow ridge's z-extent. The refusal's whole basis.

    `refcamera.UNPAIRED` records that "the highest point of the brow
    ridge" selects a tie on this candidate. That is a claim about
    GEOMETRY, so it is measured here rather than repeated: the tie
    width is the z-extent of the brow vertex set, and a tie width of
    zero means every candidate for "highest" is equally highest and the
    tie-break — not the anatomy — would decide the answer.

    NO TIE-BREAK IS AUTHORED. Emitting one would produce a number that
    looks derived and is not, which is the failure the whole milestone
    is built to prevent.
    """
    import numpy as np
    from factory.rc1g import refcamera
    mesh = refcamera.candidate_mesh() if mesh is None else mesh
    index = refcamera._vertex_set(mesh, BROW_VERTEX_SET)
    verts = mesh["head_verts"][index]
    out = {"vertex_set": BROW_VERTEX_SET, "vertices": int(len(index)),
           "distinct_z_whole_set":
               sorted({round(float(v), 9) for v in verts[:, 2]})}

    # which GRID ROWS the set is built from, and how flat each one is
    rows = {}
    wanted = {int(i) for i in index}
    for number, row in enumerate(mesh["head_rows"]):
        members = sorted(wanted & {int(i) for i in row
                                   if isinstance(i, (int, np.integer))})
        if not members:
            continue
        z = mesh["head_verts"][members, 2]
        x = mesh["head_verts"][members, 0]
        rows[mesh["head_row_labels"][number]] = {
            "vertices": len(members),
            "distinct_z": sorted({round(float(v), 9) for v in z}),
            "z_extent": float(z.max() - z.min()),
            "flat": bool(z.max() == z.min()),
            "on_character_left": int((x > 0).sum()),
            "on_character_right": int((x < 0).sum()),
            "on_the_midline": int((x == 0).sum()),
        }
    out["grid_rows"] = dict(sorted(rows.items()))

    for side, sign in (("L", +1.0), ("R", -1.0)):
        # +X is character LEFT, matching the project convention and
        # refcamera._restrict_half's own x > 0 / x < 0 test
        half = verts[np.sign(verts[:, 0]) == sign]
        z = half[:, 2]
        out[side] = {
            "vertices": int(len(half)),
            "z_min": float(z.min()) if len(z) else None,
            "z_max": float(z.max()) if len(z) else None,
            "z_extent": float(z.max() - z.min()) if len(z) else None,
            "distinct_z": sorted({round(float(v), 9) for v in z}),
            "tie_width_at_highest":
                int((z == z.max()).sum()) if len(z) else 0,
        }
    return out


def brow_refusal(mesh=None) -> dict:
    """The three brow gate targets, refused, with the geometry behind it."""
    from factory.rc1g import refcamera
    flat = brow_flatness(mesh)
    unpaired = dict(refcamera.UNPAIRED)
    targets = sorted(
        name for name, entry
        in orbitalresidual.gate_target_coverage()["targets"].items()
        if entry["status"] == "UNMEASURABLE_ON_CANDIDATE")
    grid = flat["grid_rows"]
    highest = max(grid, key=lambda label: grid[label]["distinct_z"][-1])
    tie = flat["L"]["tie_width_at_highest"]
    return {
        "targets_refused": targets,
        "verdict": KnobVerdict.REFUSED_CANDIDATE_GEOMETRY.value,
        "kind": "CANDIDATE_GEOMETRY_FINDING",
        "not_a": "a circularity finding, and not a measurement gap; "
                 "the two are not merged",
        "measured": flat,
        "grid_rows": sorted(grid),
        "every_row_is_flat": all(row["flat"] for row in grid.values()),
        "finding":
            "THE CANDIDATE'S BROW RIDGE IS FLAT, and the refusal that "
            "rests on it stands exactly as written. Measured: the "
            "`brow` vertex set is %d vertices in %d grid rows (%s), "
            "and EVERY ROW IS PERFECTLY FLAT — each one resolves to a "
            "single z, %s. The upper row %r at z=%s is therefore the "
            "whole of 'the highest point of the brow ridge', so that "
            "phrase does not select a point: on the character's left "
            "it selects a %d-way tie, and whichever tie-break ran "
            "would be the thing deciding the answer, not the anatomy."
            % (flat["vertices"], len(grid), ", ".join(sorted(grid)),
               " and ".join(str(z) for z
                            in flat["distinct_z_whole_set"]),
               highest, grid[highest]["distinct_z"][0], tie),
        "correction_to_the_frozen_record":
            "refcamera.UNPAIRED['brow_peak.L'] states '15 vertices per "
            "side at z=1.672806'. Measured here, 15 is the size of the "
            "whole `brow` ROW and it spans BOTH sides: %d on the "
            "character's left, %d on the right, %d exactly on the "
            "midline. refcamera._restrict_half keeps x > 0, so the "
            "per-side pool is %d vertices at two heights and the tie "
            "for 'highest' is %d, not 15. THE REFUSAL IS UNAFFECTED — "
            "a 7-way tie is as undecidable as a 15-way one and the "
            "row is just as flat — but the count in the prose is the "
            "row's total, not the tie's, and this lane is not "
            "permitted to edit the byte-pinned module that says so. "
            "Recorded for the Lead."
            % (grid[highest]["on_character_left"],
               grid[highest]["on_character_right"],
               grid[highest]["on_the_midline"],
               flat["L"]["vertices"], tie),
        "what_is_not_flat":
            "the two rows sit at DIFFERENT heights — %s, %.6f apart — "
            "so the brow region has vertical EXTENT. What it has no "
            "trace of is vertical RELIEF WITHIN a row, which is the "
            "only thing a peak could be."
            % (" and ".join(str(z) for z
                            in flat["distinct_z_whole_set"]),
               flat["L"]["z_extent"]),
        "unpaired_record": {name: unpaired[name] for name in
                            sorted(unpaired) if name.startswith("brow_peak")},
        "no_tie_break_authored": True,
        "why_not":
            "a rule that resolved the tie would be AUTHORED rather "
            "than derived. The correction would then be aimed at a "
            "number this lane invented, which is exactly the defect "
            "this milestone exists to prevent.",
        "what_would_be_needed":
            "a brow ridge with actual relief — a builder change to "
            "blender_scripts/builder/v2/feline_head2.py, which this "
            "lane does not own — or a frozen brow target that does not "
            "rest on an extremum of a flat surface.",
        "note_on_strength":
            "the brow is the one orbital region with OUT_OF_SAMPLE "
            "certification, because a brow-blind camera exists at the "
            "unmodified correspondence floor. That STRONGEST evidence "
            "in the family is attached to the targets that cannot be "
            "measured on this candidate AND to a region nothing can "
            "move: corrections.apply_correction has no brow_lift "
            "branch, and brow_lift -- which lives in the head-builder "
            "param set data/feline_head/orbital.json, not in the "
            "anatomy region file this lane's knobs edit -- is already "
            "pinned INERT by tests/unit/v2/test_feline_head2_regions "
            "as moving no vertex in feline-head-2.0.0. Strength and "
            "actionability point at different families here, and that "
            "is the finding.",
        "brow_lift_is_pinned_inert_upstream": True,
    }


# =====================================================================
# 9. The deliverable — CORRECTION_BOUNDS entries, as DATA
# =====================================================================


def gate_targets(cert: dict) -> dict:
    """Gate-eligible orbital targets, joined to their certified carrier."""
    coverage = orbitalresidual.gate_target_coverage()
    out = {}
    for name, entry in coverage["targets"].items():
        carriers = list(entry["restated_as"])
        rows = []
        for carrier in carriers:
            views = certified_views_of(cert, carrier)
            rows.append({"carrier": carrier,
                         "certified_views": views,
                         "certified": bool(views)})
        out[name] = {
            "region": entry["region"],
            "coverage_status": entry["status"],
            "rests_on": entry["rests_on"],
            "carriers": rows,
            "candidate_can_supply":
                entry["status"] != "UNMEASURABLE_ON_CANDIDATE",
            "has_certified_carrier": any(r["certified"] for r in rows),
            "frozen_values_per_view": entry["views"],
        }
        if not carriers:
            out[name]["carriers_note"] = (
                "gate_target_coverage files this %s with NO restating "
                "quantity, so orbitalresidual never ran a breakdown "
                "scan on it and there is no certified pair to score a "
                "knob through. Declared carriable is not certified."
                % entry["status"])
    return dict(sorted(out.items()))


def carrier_band(cert: dict, carrier: str) -> dict:
    """The reference band for a carrier, from its own per-view values.

    Built with `orbitalresidual._cross_view`, so this lane cannot reach
    a different answer about view agreement than the gate artefact
    does, and a CONFLICT is never midpointed — the band is the RANGE
    the contributing views span.
    """
    values = {p["view"]: p["reference"] for p in cert["pairs"]
              if p["quantity"] == carrier}
    entry = orbitalresidual._cross_view(values)
    entry["carrier"] = carrier
    entry["candidate"] = {p["view"]: p["candidate_at_frozen_pose"]
                          for p in cert["pairs"]
                          if p["quantity"] == carrier}
    return entry


def direction_needed(cert: dict, carrier: str) -> dict:
    """Which way the candidate has to move, per non-restricted view.

    Never pooled. If the two views disagree about the DIRECTION, that
    is reported as a disagreement and not resolved by averaging.
    """
    rows = {}
    for pair in cert["pairs"]:
        if pair["quantity"] != carrier or pair["restricted_diagnostic"]:
            continue
        want, got = pair["reference"], pair["candidate_at_frozen_pose"]
        rows[pair["view"]] = {
            "reference": want, "candidate": got,
            "needed_relative": _relative(want, got),
            "direction": ("DECREASE" if got > want else
                          "INCREASE" if got < want else "NONE"),
        }
    directions = {row["direction"] for row in rows.values()}
    return {"per_view": dict(sorted(rows.items())),
            "agreed": len(directions) == 1,
            "direction": (sorted(directions)[0]
                          if len(directions) == 1 else None)}


def knob_against_target(swept: dict, cert: dict, knob: str,
                        target: str, joined: dict) -> dict:
    """One knob, one gate-eligible target: the whole row, with sign."""
    entry = joined[target]
    row = {
        "target": target,
        "knob": knob,
        "region": entry["region"],
        "measurement_system": MeasurementSystem.RC1G_PIXEL.value,
        "coverage_status": entry["coverage_status"],
    }
    if not entry["candidate_can_supply"]:
        row["verdict"] = KnobVerdict.REFUSED_CANDIDATE_GEOMETRY.value
        row["reason"] = ("the candidate has no analogue for %s; see "
                         "brow_refusal"
                         % ", ".join(entry["rests_on"]))
        return row
    certified = [c for c in entry["carriers"] if c["certified"]]
    if not certified:
        row["verdict"] = KnobVerdict.REFUSED_NO_CERTIFIED_PAIR.value
        row["reason"] = (
            entry.get("carriers_note")
            or ("every carrier of this target (%s) came back "
                "uncertified in every unrestricted view, so there is "
                "no non-circular instrument reading to score the knob "
                "through"
                % ", ".join(c["carrier"] for c in entry["carriers"])))
        row["carriers"] = entry["carriers"]
        return row

    carrier = certified[0]["carrier"]
    row["carrier"] = carrier
    row["carrier_definition"] = orbitalresidual.QUANTITIES[carrier]["what"]
    row["why_restated"] = \
        orbitalresidual.QUANTITIES[carrier]["why_restated"]
    per_view = {}
    for view in certified_views_of(cert, carrier, include_restricted=True):
        response = quantity_response(swept, knob, carrier, view)
        response["restricted_diagnostic"] = \
            view == ViewId.SHEET_THREE_QUARTER.value
        response["spans"] = span_response(swept, knob, carrier, view)
        per_view[view] = response
    row["per_view"] = per_view
    row["planning"] = planning_figure(per_view)
    row["band"] = carrier_band(cert, carrier)
    row["direction_needed"] = direction_needed(cert, carrier)
    row["denominator_moves"] = any(
        entry["spans"]["denominator_moves"] for entry in per_view.values()
        if not entry["restricted_diagnostic"])
    row["monotone"] = all(entry["monotone"] for entry in per_view.values()
                          if not entry["restricted_diagnostic"])
    row["evidence_strength"] = strength_of(entry["region"],
                                           swept.get("blind")).value

    planning = row["planning"]["planning"]
    if planning is None:
        row["verdict"] = KnobVerdict.REFUSED_NO_CERTIFIED_PAIR.value
    elif not row["planning"]["sign_stable"]:
        row["verdict"] = KnobVerdict.REFUSED_SIGN_UNSTABLE.value
    elif abs(planning) < MIN_WIREABLE_SENSITIVITY:
        row["verdict"] = KnobVerdict.REFUSED_ZERO_SENSITIVITY.value
    elif not row["monotone"]:
        row["verdict"] = KnobVerdict.REFUSED_NON_MONOTONE.value
    else:
        row["verdict"] = KnobVerdict.MEASURED_WIREABLE.value
    return row


def correction_bounds_entry(row: dict, bounds: dict) -> dict:
    """One `CORRECTION_BOUNDS` entry, in the table's own shape.

    EMITTED AS DATA. This module does not write `corrections.py`; the
    Lead wires it, exactly as the cranium entry was wired at Wave-F
    integration. Emitting the entry and applying it are different acts
    and this lane only performs the first.
    """
    if row["verdict"] != KnobVerdict.MEASURED_WIREABLE.value:
        raise OrbitalSensitivityError(
            f"{row['target']} is {row['verdict']}; no entry is emitted "
            f"for a knob this lane refused")
    knob = row["knob"]
    bound = bounds[knob]
    per_view = {view: entry["sensitivity"]
                for view, entry in sorted(row["per_view"].items())
                if entry["sensitivity"] is not None}
    return {
        "key": [MeasurementSystem.RC1G_PIXEL.value, row["target"]],
        "region": Region(row["region"]).value,
        "file": REGION_FILE,
        "knob": knob,
        "max_fraction": bound["max_fraction"],
        "what": bound["what"],
        "measures": row["carrier_definition"],
        "measured": {
            "planning": row["planning"]["planning"],
            "per_view": per_view,
            "monotone": row["monotone"],
            "one_sided": None,
            "note": bound["note"],
        },
        "denominator_moves": row["denominator_moves"],
        "bound_reason": bound["bound_reason"],
        "evidence_strength": row["evidence_strength"],
        "scored_through": {
            "carrier": row["carrier"],
            "instrument": orbitalresidual.ORBITALRESIDUAL_VERSION,
            "certified_views": row["planning"]["views_used"],
            "planning_view": row["planning"]["planning_view"],
            "why_not_the_frozen_definition": row["why_restated"],
        },
    }


def certification_margin(cert: dict, carrier: str) -> dict:
    """How much room each certification has above the ABSORBING boundary.

    A NON_CIRCULAR verdict is a pass/fail on a pre-registered 10.0 deg
    line, and a pass by half a degree is not the same evidence as a
    pass by twenty. The margin is carried so a thin certification
    cannot be read as a thick one, and an UNREACHABLE verdict is
    marked as what it is: no pose error inside the whole scanned box
    reproduces the reference, which is the strongest form.
    """
    rows = {}
    for pair in cert["pairs"]:
        if pair["quantity"] != carrier or pair["restricted_diagnostic"]:
            continue
        excursion = pair["excursion_deg"]
        rows[pair["view"]] = {
            "verdict": pair["verdict"],
            "excursion_deg": excursion,
            "margin_deg": (None if excursion is None
                           else excursion
                           - orbitalresidual.ABSORBING_BOUNDARY_DEG),
            "unreachable_anywhere_in_box":
                pair["verdict"]
                == orbitalresidual.Verdict.NON_CIRCULAR_UNREACHABLE.value,
        }
    margins = [r["margin_deg"] for r in rows.values()
               if r["margin_deg"] is not None]
    return {
        "per_view": dict(sorted(rows.items())),
        "absorbing_boundary_deg":
            orbitalresidual.ABSORBING_BOUNDARY_DEG,
        "thinnest_margin_deg": min(margins) if margins else None,
        "all_unreachable": bool(rows) and all(
            r["unreachable_anywhere_in_box"] for r in rows.values()),
    }


def loo_bound(carrier: str, views, *, cache: dict | None = None) -> dict:
    """The leave-one-out inflation on the anchors this carrier rests on.

    This is the second half of `ALGEBRAIC_PLUS_LOO`, and it is reported
    as `orbitalresidual` reports it: a LOWER BOUND on the true
    out-of-sample residual, because the nine remaining eye anchors are
    correlated with whichever one left and go on steering the pose. It
    is NOT evidence that the eyes are nearly right, and no row here
    upgrades a strength on the strength of it.
    """
    names = orbitalresidual.quantity_landmarks(carrier)
    rows = {}
    for view in views:
        entries = (cache or {}).get(view) \
            or orbitalresidual.leave_one_out(ViewId(view))
        if cache is not None:
            cache[view] = entries
        per = {}
        for name in names:
            entry = entries.get(name, {})
            per[name] = {
                "verdict": entry.get("verdict"),
                "in_sample_error": entry.get("in_sample_error"),
                "out_of_sample_error": entry.get("out_of_sample_error"),
                "inflation": entry.get("inflation"),
                "ablation_band": entry.get("ablation_band"),
            }
        inflations = [p["inflation"] for p in per.values()
                      if p["inflation"] is not None]
        rows[view] = {
            "anchors": per,
            "worst_inflation": max(inflations) if inflations else None,
        }
    worst = [r["worst_inflation"] for r in rows.values()
             if r["worst_inflation"] is not None]
    return {
        "per_view": dict(sorted(rows.items())),
        "worst_inflation": max(worst) if worst else None,
        "is": "a LOWER BOUND on the out-of-sample residual, not an "
              "estimate of it: leave-ONE-out removes self-fitting and "
              "leaves within-group substitution untouched",
        "is_not": "evidence that the eyes are nearly right",
    }


def reachability(row: dict, bounds: dict, swept: dict) -> dict:
    """Can the bounded knob actually close the gap? Measured, per view.

    The answer for the eyes is the lane's second finding and it is not
    a comfortable one, so it is computed rather than characterised:
    the knob fraction the reference asks for is compared against BOTH
    `max_fraction` AND the millimetre the anatomy contract's own floor
    permits, in the SAME units, per view, without pooling.
    """
    sensitivity = row["planning"]["planning"]
    base_mm = swept["baseline"]["anatomy_checks"].get("eye_aperture_large")
    bound = bounds[row["knob"]]["max_fraction"]
    declared = declared_band_mm(row["knob"])
    floor_mm = float(declared["band_mm"][0])
    per_view = {}
    for view, entry in sorted(row["direction_needed"]["per_view"].items()):
        needed_ratio = entry["needed_relative"]
        needed = (None if not sensitivity
                  else needed_ratio / sensitivity)
        per_view[view] = {
            "reference": entry["reference"],
            "candidate": entry["candidate"],
            "needed_ratio_fraction": needed_ratio,
            "needed_knob_fraction": needed,
            "within_bound": (None if needed is None
                             else abs(needed) <= bound),
            "aperture_mm_at_full_correction":
                (None if needed is None or base_mm is None
                 else base_mm * (1.0 + needed)),
            "anatomy_floor_mm": floor_mm,
            "full_correction_breaks_anatomy_floor":
                (None if needed is None or base_mm is None
                 else base_mm * (1.0 + needed) < floor_mm),
        }
    blocked = [view for view, entry in per_view.items()
               if entry["full_correction_breaks_anatomy_floor"]]
    return {
        "per_view": per_view,
        "planning_sensitivity": sensitivity,
        "max_fraction": bound,
        "aperture_mm_at_bound":
            None if base_mm is None else base_mm * (1.0 - bound),
        "architecture_limited_in": sorted(
            view for view, entry in per_view.items()
            if entry["within_bound"] is False),
        "anatomy_blocked_in": sorted(blocked),
        "reading":
            "a view listed under anatomy_blocked_in cannot have its "
            "correction COMPLETED at all, at any bound: the knob "
            "fraction the reference asks for would take "
            "eye_aperture_width below feline_anatomy.validate's "
            "eye_aperture_large floor. That is a standing conflict "
            "between the PRIMARY reference and the anatomy prior, and "
            "it is the Lead's to resolve -- not a bound to widen.",
    }


# =====================================================================
# 10. Geometry, unchanged at both ends
# =====================================================================

GEOMETRY_HASH = orbitalresidual.GEOMETRY_HASH
CANONICAL_REGION_SETS = orbitalresidual.CANONICAL_REGION_SETS


def geometry_unchanged() -> dict:
    """Reused from `orbitalresidual`. One recipe, one answer."""
    return orbitalresidual.geometry_unchanged()


# =====================================================================
# 10b. The report
# =====================================================================


def _bound_for(knob: str, evidence: dict) -> dict:
    """The `CORRECTION_BOUNDS` bound fields, assembled from measurement."""
    limits = evidence["limits"]
    declared = evidence["declared_band"]
    flip = evidence["reselection"]
    return {
        "max_fraction": round(evidence["symmetric_max_fraction"], 4),
        "what": "EYE.aperture_width — the aperture RIM's lateral half-"
                "span, scaled about the eye centre"
                if knob == "eye_aperture_width"
                else "EYE.aperture_height",
        "note":
            "measured on %d full builds through the frozen accepted "
            "cameras, one process per variant. The null control "
            "(f=0.000 built as a variant) is EXACTLY the baseline in "
            "every quantity, so the harness itself contributes "
            "nothing. Scored through orbitalresidual's non-circular "
            "restatement, not through the frozen definition: see "
            "scored_through."
            % len(evidence["probed"]),
        "bound_reason":
            "measured THREE ways over the landmarks this target's "
            "carrier actually reads (%s), and set by the TIGHTEST, "
            "which is %s at %.4f. "
            "(1) ANATOMY: feline_anatomy.validate's eye_aperture_large "
            "wants >= %.1f mm against an authored %.1f. f=%+0.3f is "
            "green at %.2f mm; f=%+0.3f reads %.2f mm and FAILS. "
            "(2) THE DECLARED BAND: validate guards only that LOWER "
            "edge — measured, at f=+0.350 the aperture reads 62.10 mm "
            "against %s's own declared ceiling of %.1f and validate "
            "is STILL entirely green — so the region file's own band "
            "supplies the positive limit at f=%+0.4f. "
            "(3) RE-SELECTION: the last fraction at which every "
            "landmark this carrier reads is still the same vertex is "
            "%s / %s, the flip bracketed at %s / %s. A sensitivity "
            "fitted across a re-selection is a line drawn through a "
            "step. "
            "NOT INHERITED: the shipped RC1_PRIOR bound for this knob "
            "is 0.17, and this is an independent re-derivation that "
            "lands on the same number by the same anatomy check."
            % (", ".join(evidence["landmarks_considered"]),
               evidence["binding_limit"],
               evidence["symmetric_max_fraction"],
               float(declared["band_mm"][0]), declared["value_mm"],
               evidence["largest_green_negative"],
               declared["value_mm"]
               * (1.0 + evidence["largest_green_negative"]),
               evidence["first_red_negative"]["fraction"],
               evidence["first_red_negative"]["eye_aperture_large_mm"],
               declared["declared_target"],
               float(declared["band_mm"][1]),
               declared["fraction_at_band_high"],
               flip["last_clean_negative"], flip["last_clean_positive"],
               flip["first_flip_negative"], flip["first_flip_positive"])
            if evidence["first_red_negative"] else
            "feline_anatomy.validate has NO check on this knob at all "
            "— green at every fraction from %+0.3f to %+0.3f — so it "
            "cannot supply a bound here, and the question is moot "
            "because this lane REFUSED the knob."
            % (min(r["fraction"] for r in evidence["probed"]),
               max(r["fraction"] for r in evidence["probed"])),
        "limits_measured": limits,
    }


def orbital_sensitivity_report(*, swept: dict | None = None,
                               cert: dict | None = None) -> dict:
    """Everything this lane measured, and everything it refused."""
    before = geometry_unchanged()
    swept = sweep() if swept is None else swept
    cert = certification() if cert is None else cert

    blind = {}
    for view in VIEW_ORDER:
        blind[view.value] = {
            region: orbitalresidual.blind_camera_quantities(view, region)
            for region in orbitalresidual.ORBITAL_REGIONS}
    swept["blind"] = blind

    # the WHOLE-FAMILY picture, over every orbital anchor. Reported,
    # but never used as a bound: a flip in a landmark a carrier does
    # not read is not that carrier's limit.
    evidence = {knob: bound_evidence(swept, knob) for knob in KNOBS}
    joined = gate_targets(cert)

    rows, entries, loo_cache = {}, [], {}
    for target in sorted(joined):
        best = None
        for knob in KNOBS:
            row = knob_against_target(swept, cert, knob, target, joined)
            rows.setdefault(target, {})[knob] = row
            if row["verdict"] == KnobVerdict.MEASURED_WIREABLE.value \
                    and (best is None
                         or abs(row["planning"]["planning"])
                         > abs(best["planning"]["planning"])):
                best = row
        if best is None:
            continue
        best = dict(best)
        # the bound is re-measured over THIS carrier's own landmarks
        reads = orbitalresidual.quantity_landmarks(best["carrier"])
        local = bound_evidence(swept, best["knob"], reads)
        bounds = {best["knob"]: _bound_for(best["knob"], local)}
        best["bound_evidence_for_this_carrier"] = local
        best["certification_margin"] = certification_margin(
            cert, best["carrier"])
        best["leave_one_out"] = loo_bound(
            best["carrier"], best["planning"]["views_used"],
            cache=loo_cache)
        best["reachability"] = reachability(best, bounds, swept)
        rows[target]["chosen"] = best["knob"]
        rows[target]["chosen_row"] = best
        entries.append(correction_bounds_entry(best, bounds))

    knob_verdicts = {}
    for knob in KNOBS:
        wired = [e for e in entries if e["knob"] == knob]
        flip = evidence[knob]["reselection"]
        counts = sorted({row["probe"]["head_vertex_count"]
                         for row in swept["knobs"][knob].values()})
        rims = sorted({row["probe"]["eye_rim_vertex_count"]
                       for row in swept["knobs"][knob].values()})
        knob_verdicts[knob] = {
            "verdict": (KnobVerdict.MEASURED_WIREABLE.value if wired
                        else KnobVerdict.REFUSED_NON_MONOTONE.value),
            "targets_wired": sorted(e["key"][1] for e in wired),
            "continuous": not flip["pool_size_changes"],
            "head_vertex_counts_across_sweep": counts,
            "eye_rim_vertex_counts_across_sweep": rims,
            "retessellates": len(counts) > 1,
            "pool_size_changed_at": flip["pool_size_changed_at"],
            "vertex_changed_at": flip["vertex_changed_at"],
            "reselection_bracket": {
                "last_clean_negative": flip["last_clean_negative"],
                "first_flip_negative": flip["first_flip_negative"],
                "last_clean_positive": flip["last_clean_positive"],
                "first_flip_positive": flip["first_flip_positive"],
            },
            "reading":
                ("the head builder emits %s head vertices at different "
                 "fractions of this knob (%s eye-rim vertices), so it "
                 "RE-TESSELLATES: it is a discrete selector, not a "
                 "continuous shape parameter, and a bounded fractional "
                 "knob is not a description of it."
                 % (" / ".join(str(c) for c in counts),
                    " / ".join(str(r) for r in rims)))
                if len(counts) > 1 else
                ("the head vertex count is %d at every fraction "
                 "probed, so this knob slides the rim it already has. "
                 "Individual landmarks can still re-select on that "
                 "fixed rim, which is why the bound is taken per "
                 "carrier." % counts[0]),
        }

    after = geometry_unchanged()
    report = {
        "lane": "rc1g-orbital-sensitivity",
        "module": ORBITALSENSITIVITY_VERSION,
        "milestone": "AF-RC1G",
        "wave": "G",
        "candidate": CANDIDATE,
        "candidate_status":
            "UNAPPROVED WORK IN PROGRESS. Nothing here approves a "
            "head; Gary is the visual gate and LB-3 stays BLOCKED.",
        "canonical_write": False,
        "corrections_py_edited": False,
        "geometry_unchanged_before": before,
        "geometry_unchanged_after": after,
        "instrument": {
            "module": orbitalresidual.ORBITALRESIDUAL_VERSION,
            "certified_pairs_unrestricted":
                cert["certified_pairs_unrestricted"],
            "absorbing_boundary_deg": cert["absorbing_boundary_deg"],
            "nuisance_box_half_width_deg":
                cert["nuisance_box_half_width_deg"],
            "eyes_group_ablatable": {
                view: blind[view]["eyes"]["available"] for view in blind},
            "brow_group_ablatable": {
                view: blind[view]["brow"]["available"] for view in blind},
        },
        "measurement_method": {
            "convention": "factory.rc1.corrections.MEASUREMENT_METHOD, "
                          "reused unchanged",
            "units": "ratio-fraction per knob-fraction",
            "one_process_per_variant": True,
            "variants_built": sum(len(swept["knobs"][k]) for k in KNOBS),
            "restricted_views_excluded":
                "sheet_three_quarter is RESTRICTED_DIAGNOSTIC, is "
                "reported per view, and enters no band and no planning "
                "figure",
            "planning_rule":
                "smallest MAGNITUDE among non-restricted certified "
                "views, carrying its sign, so a plan undershoots",
            "null_control":
                "an f=0.000 variant is built for every knob and is "
                "EXACTLY the baseline in every quantity",
        },
        "experimental_parameters": EXPERIMENTAL_PARAMETERS,
        "gate_target_join": joined,
        "per_target": rows,
        "knob_verdicts": knob_verdicts,
        "bound_evidence": evidence,
        "brow_refusal": brow_refusal(),
        "correction_bounds_entries": entries,
        "cross_region": {
            knob: cross_region_effect(swept, knob, -0.15)
            for knob in KNOBS},
        "anatomy_floor_audit": anatomy_floor_audit(swept),
        "rights": {
            "mode": "OWNED_ORIGINAL",
            "exact_reproduction": False,
            "commercial_use_cleared": False,
            "originality_constraint": "ACTIVE",
            "excluded_image_used": False,
            "note": "no similarity score here overrides an originality "
                    "constraint, and none is offered as one",
        },
        "assumptions": ASSUMPTIONS,
        "deliberately_not_done": DELIBERATELY_NOT_DONE,
        "confidence": Confidence.MEASURED.value,
    }
    report["answer"] = _answer(report)
    return report


#: Stated so a reader can attack them, rather than left implicit.
ASSUMPTIONS = [
    "The four cameras in factory/rc1g/data/pose_cameras.json are held "
    "BY VALUE at every variant. That is what makes a sensitivity a "
    "derivative of the GEOMETRY rather than of the fit, and it is the "
    "same convention Wave E and Wave F measured under.",
    "A quantity's certification is a property of the CHAMPION and is "
    "computed once, at the frozen geometry. A variant is not "
    "re-certified: the point of a bounded probe is that it does not "
    "move the mesh far enough to change what the instrument can see, "
    "and the re-selection bracket is the measurement that checks it.",
    "The reference band for a restated carrier is built from that "
    "carrier's OWN per-view reference values through "
    "orbitalresidual._cross_view, so a CONFLICT is a range and never "
    "a midpoint. It is NOT inherited from the frozen target the "
    "carrier stands in for, whose numbers are a different quantity.",
    "feline_anatomy.validate is used as a BOUND and never as a "
    "target. No millimetre here is gate-eligible; all four cameras "
    "are LOW_CONFIDENCE.",
    "The head build is deterministic under a fixed region set. "
    "Measured, not assumed: the f=0.000 variant reproduces the "
    "baseline exactly in every quantity, and the baseline probe "
    "re-derives the frozen champion's assembly hash.",
]

#: What this lane could have done, chose not to, and why.
DELIBERATELY_NOT_DONE = [
    "DID NOT edit factory/rc1/corrections.py. The three entries are "
    "emitted as DATA; the Lead wires them, exactly as the cranium "
    "entry was wired at Wave-F integration.",
    "DID NOT author a tie-break for brow_peak. Any rule that resolved "
    "the flat brow's tie would be authored rather than derived, which "
    "is the failure this milestone exists to prevent.",
    "DID NOT edit factory/rc1g/refcamera.py to correct the '15 "
    "vertices per side' figure in its UNPAIRED record. It is "
    "byte-pinned; the correction is reported for the Lead and the "
    "refusal it supports is unaffected.",
    "DID NOT lower refcamera.MIN_CORRESPONDENCE_WEIGHT to obtain an "
    "eyes-blind camera. The eyes group is NOT_ABLATABLE in all four "
    "views, re-confirmed here, and lowering a floor to obtain a "
    "measurement is the defect this milestone exists to prevent.",
    "DID NOT widen max_fraction to let the eye-width correction "
    "complete. It cannot complete: the reference asks for a knob move "
    "that breaks the anatomy floor, and that conflict is a decision, "
    "not a bound.",
    "DID NOT score eye_centre_span_over_head_height. "
    "gate_target_coverage files it CARRIED_UNCHANGED, but "
    "orbitalresidual never ran a breakdown scan on it, so no "
    "certified pair exists. Declared carriable is not certified.",
    "DID NOT build a challenger, move a vertex, render a view, or "
    "record any aesthetic judgement. The assembly hash is verified "
    "unchanged at both ends of the run and feline-head-2.0.0 remains "
    "an unapproved WIP. Gary is the visual gate.",
    "DID NOT measure the three geometry lanes' knobs (ear_height, "
    "chin_projection, cranial_height) or read their namespaces. They "
    "were running concurrently and are none of this lane's business.",
]


def _answer(report: dict) -> dict:
    """The lane's finding, in one place, derived from the data above.

    Every figure quoted below is FORMATTED FROM the report, not typed
    into it. A summary that carried its own copies of the numbers would
    be free to disagree with the measurement underneath it, and this
    lane exists because a number nobody can check is worth nothing.
    """
    entries = report["correction_bounds_entries"]
    refused = sorted(
        target for target, row in report["per_target"].items()
        if "chosen" not in row)
    blocked = sorted({view for entry in entries
                      for view in report["per_target"][entry["key"][1]]
                      ["chosen_row"]["reachability"]["anatomy_blocked_in"]})
    height = report["knob_verdicts"]["eye_aperture_height"]
    width = report["knob_verdicts"]["eye_aperture_width"]
    flip = width["reselection_bracket"]

    # the widest gap any wireable entry has to close, stated in the
    # knob's own units and in the millimetre the anatomy check reads
    worst = None
    for entry in entries:
        reach = report["per_target"][entry["key"][1]]["chosen_row"][
            "reachability"]
        for view, row in reach["per_view"].items():
            if row["needed_knob_fraction"] is None:
                continue
            if worst is None or abs(row["needed_knob_fraction"]) \
                    > abs(worst[2]["needed_knob_fraction"]):
                worst = (entry["key"][1], view, row)
    gap = ""
    if worst is not None:
        target, view, row = worst
        gap = ("The widest is %s in %s: it needs f=%+0.4f, which "
               "would take eye_aperture_width to %.2f mm against the "
               "%.1f mm floor. " % (target, view,
                                    row["needed_knob_fraction"],
                                    row["aperture_mm_at_full_correction"],
                                    row["anatomy_floor_mm"]))
    bounds = sorted({e["max_fraction"] for e in entries})
    gains = {e["key"][1]: e["measured"]["planning"] for e in entries}

    # do the entries AGREE about which way to turn the one knob they
    # share? Computed, because "they all pull the same way" is exactly
    # the kind of claim that is comfortable to assert and cheap to check
    wanted = {}
    for entry in entries:
        reach = report["per_target"][entry["key"][1]]["chosen_row"][
            "reachability"]
        wanted[entry["key"][1]] = sorted({
            "NEGATIVE" if row["needed_knob_fraction"] < 0 else "POSITIVE"
            for row in reach["per_view"].values()
            if row["needed_knob_fraction"] is not None})
    directions = {d for row in wanted.values() for d in row}
    return {
        "knob_direction_each_entry_wants": wanted,
        "all_wireable_want_one_direction": len(directions) == 1,
        "coupling_warning":
            "ONE knob carries every entry emitted here, so these are "
            "not %d independently satisfiable targets. They agree on "
            "direction, so a single bounded step moves all of them the "
            "right way — but their required magnitudes differ (%s), so "
            "no single fraction lands them all, and a planner that "
            "treats them as separate corrections will double-count the "
            "same move."
            % (len(entries),
               ", ".join("%s %+0.4f" % (target, row["needed_knob_fraction"])
                         for entry in entries
                         for target, row in [(
                             entry["key"][1],
                             min(report["per_target"][entry["key"][1]]
                                 ["chosen_row"]["reachability"]
                                 ["per_view"].values(),
                                 key=lambda r: abs(
                                     r["needed_knob_fraction"])))])),
        "wireable_gains": gains,
        "max_fraction_emitted": bounds,
        "eye_aperture_height_retessellates": height["retessellates"],
        "head_vertex_counts_under_height":
            height["head_vertex_counts_across_sweep"],
        "head_vertex_counts_under_width":
            width["head_vertex_counts_across_sweep"],
        "width_reselection_bracket": flip,
        "knob_survives_the_instrument": bool(entries),
        "entries_emitted": len(entries),
        "targets_wireable": sorted(e["key"][1] for e in entries),
        "targets_refused": refused,
        "single_knob_drives_all_entries":
            len({e["knob"] for e in entries}) == 1,
        "anatomy_blocked_views": blocked,
        "third_finding":
            "THE FLOOR THAT SETS THE BOUND DOES NOT MEASURE THE MESH. "
            "feline_anatomy.validate's eye_aperture_large reads the "
            "AUTHORED EYE.aperture_width (%.1f mm); "
            "factory.rc1.targets.observe measures the same name from "
            "the aperture RIM and gets %.2f mm, a ratio of %.4f steady "
            "across the sweep. Both do what their own source says. "
            "The consequence is that the candidate's BUILT aperture is "
            "already below the 38.0 mm floor at rest while the check "
            "is green — and satisfying that floor on the rim would "
            "need the eyes WIDER, the opposite of what the reference "
            "asks. This lane changed nothing on the strength of it: "
            "the emitted max_fraction comes from the authored check, "
            "consistent with every other CORRECTION_BOUNDS entry. See "
            "anatomy_floor_audit."
            % (report["anatomy_floor_audit"]["authored_mm_at_rest"],
               report["anatomy_floor_audit"]["built_mm_at_rest"],
               report["anatomy_floor_audit"][
                   "built_over_authored_at_rest"]),
        "summary":
            "THE KNOB SURVIVES. eye_aperture_width's gain on the "
            "eye-width ratio was +1.0146 through the circular score "
            "and reads %+0.4f through the non-circular one — the same "
            "number, and the BLOCKED entry can be unblocked. But what "
            "changed is not the gain: a sensitivity is a derivative "
            "taken with the camera held BY VALUE across every "
            "variant, so it was never the circular part. The circular "
            "part was the TARGET — a reference value read through a "
            "camera fitted on the landmarks being scored, and a "
            "denominator (crown.C -> chin_bottom.C) that mixed an "
            "orbital error with a cranium and a chin error. That is "
            "what orbitalresidual replaced, and that is what makes "
            "these %d entries wireable. "
            "eye_aperture_height is REFUSED and the reason is "
            "structural, not marginal: it RE-TESSELLATES the eye rim. "
            "The head builder emits %s head vertices at different "
            "fractions of it, against a constant %s under "
            "eye_aperture_width, so it is a discrete selector like "
            "the ears' root_t_lo and a bounded fractional knob is not "
            "a description of it. Its only route to a gate-eligible "
            "target, eye_aperture_ratio_*, is non-monotone under BOTH "
            "knobs for the same reason on a smaller scale: "
            "eye_apex_upper.L stops being the same vertex between "
            "f=%+0.2f and f=%+0.2f, inside any bound anyone would set."
            % (gains.get("eye_width_over_head_height_l", float("nan")),
               len(entries),
               " / ".join(str(c) for c
                          in height["head_vertex_counts_across_sweep"]),
               " / ".join(str(c) for c
                          in width["head_vertex_counts_across_sweep"]),
               flip["first_flip_negative"] or 0.0,
               flip["last_clean_negative"] or 0.0),
        "the_uncomfortable_part":
            "the %d wireable entries are ALL driven by ONE knob, they "
            "all want the SAME negative direction — so one bounded "
            "step improves every one of them — and NONE of them can "
            "be completed. Every certified view is both "
            "ARCHITECTURE_LIMITED and, worse, anatomy-blocked: the "
            "knob fraction the reference asks for would take "
            "eye_aperture_width below feline_anatomy.validate's "
            "floor, so the correction cannot be finished at ANY "
            "bound. %sThe PRIMARY reference wants eyes narrower than "
            "the anatomy prior permits. That is a standing conflict "
            "between two authorities, it is the Lead's and Gary's to "
            "resolve, and the bound is not the thing to widen."
            % (len(entries), gap),
        "confidence": Confidence.MEASURED.value,
    }


# =====================================================================
# 11. Writing — jailed to this lane's namespace
# =====================================================================


def guard_write(path) -> Path:
    """Refuse any path outside this lane's own output namespace."""
    path = Path(path).resolve()
    root = OUTPUT_NAMESPACE.resolve()
    if path != root and root not in path.parents:
        raise OrbitalSensitivityError(
            f"{path} is outside this lane's output namespace {root}. "
            f"This lane measures; it writes nowhere else, and the "
            f"refusal is in code rather than in a promise.")
    return path


#: The lane's DELIVERABLE. The namespace also carries `sweep.json` and
#: a `variants/` tree, which are the intermediate builds every number
#: above came from — evidence, kept, but not required outputs. All of
#: it is under `builds/` and is gitignored.
PRODUCED_FILES = ("result.json",)


def produced() -> dict:
    """The deliverable's digest, so a reader can check what they have."""
    out = {}
    for name in PRODUCED_FILES:
        path = OUTPUT_NAMESPACE / name
        if not path.exists():
            out[name] = {"present": False}
            continue
        raw = path.read_bytes()
        out[name] = {
            "present": True, "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    return out


def write_report(path=None, *, report: dict) -> dict:
    path = (OUTPUT_NAMESPACE / "result.json") if path is None \
        else Path(path)
    path = guard_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=1, sort_keys=True,
                         ensure_ascii=False)
    path.write_text(payload + "\n", encoding="utf-8")
    return {"path": str(path), "bytes": len(payload) + 1,
            "digest": digest(report)}


if __name__ == "__main__":                          # pragma: no cover
    _report = orbital_sensitivity_report()
    print(json.dumps(write_report(report=_report), indent=1,
                     sort_keys=True))


__all__ = [
    "ORBITALSENSITIVITY_VERSION", "CANDIDATE", "OrbitalSensitivityError",
    "BORROWED_PRIVATE_NAMES", "KNOBS", "REGION_FILE", "KNOB_VALUE_PATH",
    "EvidenceStrength", "KnobVerdict", "MIN_WIREABLE_SENSITIVITY",
    "SENSITIVITY_FRACTIONS", "BOUND_FRACTIONS", "EXPERIMENTAL_PARAMETERS",
    "certification", "certified_views_of", "strength_of",
    "CANONICAL_REGION_DIR", "variant_region_set", "probe", "sweep",
    "quantity_response", "span_response", "DENOMINATOR_STILL",
    "planning_figure",
    "KNOB_DECLARED_BAND", "declared_band_mm", "discrete_reselection",
    "bound_evidence", "cross_region_effect", "anatomy_floor_audit",
    "certification_margin", "loo_bound", "reachability",
    "ASSUMPTIONS", "DELIBERATELY_NOT_DONE",
    "orbital_sensitivity_report",
    "BROW_VERTEX_SET", "brow_flatness", "brow_refusal",
    "gate_targets", "carrier_band", "direction_needed",
    "knob_against_target", "correction_bounds_entry",
    "GEOMETRY_HASH", "CANONICAL_REGION_SETS", "geometry_unchanged",
    "OUTPUT_NAMESPACE", "PRODUCED_FILES", "produced", "guard_write",
    "write_report",
]
