"""The region contract, the strengthened freeze, and the shoulder root.

Three things live here because they are one thing: what the limb stages
after this lane are ALLOWED to move, how that permission is checked, and
where the region's root actually belongs.

    ZYVRAX_LIMB_MUTABLE_REGION      shoulder girdle to fingertip
    ZYVRAX_LIMB_TRANSITION_BUFFER   the declared torso seam band
    ZYVRAX_IMMUTABLE_REGION         everything else

THE CONTRACT IS DEFINED BY WEIGHTS AND BY GEOMETRY, NEVER BY INDICES.
A vertex index is a build artefact: `5.0.0-pc-chainrepair` and
`6.0.0-pc-armredesign` agree on ZERO of their 118 bone head/tail triples
and the largest disagreement is 113.024 mm, so anything pinned to a
coordinate or an ordinal is pinned to one build. Membership here is a
function of which bones drive a vertex and where it sits on the arm's
own axis, both of which survive the rebuild the contract exists to
govern.

WHY A BUFFER AT ALL. `docs/r14/z2-shoulder-root.md`: "Do not freeze the
torso so tightly that a real deltoid cannot blend into it, and do not
let the mutable region creep across the body." A hard two-way split
cannot satisfy both. The buffer is the band where a vertex is driven
BOTH by the limb and by the torso, its allowance is GRADED by how much
limb drives it, and the allowance is derived from the campaign's own
numbers rather than chosen.

THE STRENGTHENED FREEZE
-----------------------
`docs/r14/z2-shoulder-root.md` again: "Every moved vertex has some
nonzero limb-bone weight" is NOT sufficient. A torso vertex carrying a
tiny accidental shoulder weight can move substantially and still pass
it. `region_freeze.py` says the same thing about itself in its own
header, and reports `UNEXPLAINED` precisely because the dominant-weight
form "convicts the innocent".

So `verify_freeze` checks, outside the mutable region and the buffer:
positions with the MAXIMUM DISPLACEMENT AND THE EXACT VERTEX IDENTITIES,
topology, UVs, normals, materials, vertex groups, and every one of the
62 shape-key BLOCKS (61 deltas plus the Basis, which Z5 carries as
absolute coordinates precisely because it is not a delta). Weight-explainability is carried as ONE SIGNAL
beside those, never as the verdict.

`region_freeze.py` deliberately does not set its exit code from its
verdict, so a non-zero exit there means the probe crashed. The same
holds here.

Q2 -- THE SHOULDER ROOT
-----------------------
`test_shoulder_root_hypothesis` is a pre-registered causal test with its
falsification criteria written before the evidence, the way
`docs/rc1g/REFERENCE-GROUNDING-GATE.md` writes its criteria first. It
can come back NO, and a NO is the useful outcome: it would mean the
sculpting stages after this lane must not spend themselves re-rooting a
clavicle that was never the cause.

    blender --background --python region_contract.py -- \\
        --src <file.blend> --job shoulder-root --out root.json
    blender --background --python region_contract.py -- \\
        --before <a.blend> --after <b.blend> --job freeze --out freeze.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

try:                                              # pragma: no cover
    import bpy
except Exception:                                 # pragma: no cover
    bpy = None

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:                # pragma: no cover
    sys.path.insert(0, str(REPO_ROOT))

from blender_scripts.authoring.motion import limb_silhouette_probe as probe  # noqa: E402

SCHEMA = "af-region-contract/1"
CONTRACT_VERSION = "1.0.0"

MUTABLE = "ZYVRAX_LIMB_MUTABLE_REGION"
BUFFER = "ZYVRAX_LIMB_TRANSITION_BUFFER"
IMMUTABLE = "ZYVRAX_IMMUTABLE_REGION"

#: The digit stems this character has. FOUR: one opposable thumb and
#: three fingers. There is no Ring, and `factory/avatar/identity.py`
#: refuses one -- the `KeyError: 'Ring1.R'` that nearly deleted 150
#: vertices per hand came from a different character's rig.
DIGITS = ("Thumb", "Index", "Middle", "Little")
DIGIT_JOINTS = ("Proximal", "Intermediate", "Distal")

#: The bones the limb stages own. Named per side at build time.
LIMB_BONE_STEMS = ("Shoulder", "UpperArm", "LowerArm", "Hand")


def limb_bones(sides=("Left", "Right")):
    """Every bone the limb rebuild may drive, by name."""
    out = []
    for side in sides:
        for stem in LIMB_BONE_STEMS:
            out.append(side + stem)
        for digit in DIGITS:
            for joint in DIGIT_JOINTS:
                out.append(f"{side}{digit}{joint}")
    return sorted(out)


# ---------------------------------------------------------------------
# The contract's own numbers, each with the derivation that produced it.
# ---------------------------------------------------------------------

#: A vertex this fully driven by limb bones is limb geometry.
MUTABLE_LIMB_WEIGHT = 0.98

#: Below this a vertex is torso geometry that happens to carry a
#: rounding of limb weight. It is NOT in the buffer, and that is the
#: point: `region_freeze.py` records that the dominant-weight test
#: accused 1,640 torso vertices, none within 100 mm of a shoulder joint.
#: A buffer with no floor is a buffer that contains the whole body.
BUFFER_LIMB_WEIGHT_FLOOR = 0.02

#: DERIVED, not chosen. The largest per-side crest correction any live
#: target implies is the shipped master against Gary's primary target:
#: (598.646 - 534.2) / 2 = 32.223 mm. Rounded up to the next 5 mm so the
#: bound is not exactly the number it must accommodate. A vertex fully
#: in the buffer may move this far; one at the floor may move almost
#: nothing, because the allowance is graded by limb weight.
BUFFER_MAX_DISPLACEMENT_MM = 35.0

#: Matches `region_freeze.MOVE_EPS_MM` exactly, so the strengthened
#: freeze and the existing weight-explainability probe cannot disagree
#: about what "did not move" means.
IMMUTABLE_MAX_DISPLACEMENT_MM = 0.01

#: The geometric guard on creep. A vertex may only be MUTABLE if it
#: sits on the arm's own axis within these bounds; one that passes the
#: weight test and fails this is demoted to the buffer and REPORTED.
#: `s_lo` is negative because the shoulder cap is proximal of the
#: glenohumeral joint -- the deltoid crest station is a height row 135 mm
#: above it, and a mutable region starting at the joint cannot contain
#: the surface the campaign's own PASS number is taken from.
MUTABLE_GEOMETRY = {
    "s_lo_m": -0.17,
    "s_hi_m": 0.80,
    "capture_radius_m": 0.20,
}

#: Shape keys are checked one at a time. The master carries 62 and a
#: single silently-rewritten delta is a face that moves wrong only when
#: an expression fires -- which no still render would ever show.
SHAPEKEY_MAX_DELTA_MM = 0.01


def contract_document(build_label=None, subject_sha256=None):
    """The contract as a plain document, ready to hash.

    Deliberately carries no measured geometry: hashing a document that
    contained this build's coordinates would produce a contract that a
    later build could not satisfy without editing the contract, which is
    the opposite of what a contract is for.
    """
    return {
        "schema": SCHEMA,
        "contract_version": CONTRACT_VERSION,
        "avatar_id": "lord-zyvrax",
        "regions": {
            MUTABLE: {
                "meaning": "shoulder girdle to fingertip; free to author",
                "rule": (f"limb weight >= {MUTABLE_LIMB_WEIGHT} AND inside "
                         f"the arm-axis bounds"),
                "limb_weight_min": MUTABLE_LIMB_WEIGHT,
                "geometry": dict(MUTABLE_GEOMETRY),
                "max_displacement_mm": None,
            },
            BUFFER: {
                "meaning": ("the declared torso seam band where blending "
                            "is permitted and BOUNDED"),
                "rule": (f"limb weight in "
                         f"[{BUFFER_LIMB_WEIGHT_FLOOR}, "
                         f"{MUTABLE_LIMB_WEIGHT}), or limb weight above "
                         f"that but outside the arm-axis bounds"),
                "limb_weight_min": BUFFER_LIMB_WEIGHT_FLOOR,
                "limb_weight_max": MUTABLE_LIMB_WEIGHT,
                "max_displacement_mm": BUFFER_MAX_DISPLACEMENT_MM,
                "allowance_is_graded_by": "limb weight",
                "derivation": (
                    "(598.646 - 534.2) / 2 = 32.223 mm, the largest "
                    "per-side crest correction any live target implies "
                    "(sil_current against Gary's primary bideltoid "
                    "target), rounded up to the next 5 mm"),
            },
            IMMUTABLE: {
                "meaning": "everything else; frozen",
                "rule": f"limb weight < {BUFFER_LIMB_WEIGHT_FLOOR}",
                "max_displacement_mm": IMMUTABLE_MAX_DISPLACEMENT_MM,
                "derivation": ("region_freeze.MOVE_EPS_MM, so the two "
                               "instruments cannot disagree about what "
                               "did not move"),
            },
        },
        "limb_bones": limb_bones(),
        "digits": {"names": list(DIGITS), "joints": list(DIGIT_JOINTS),
                   "count_per_hand": 4,
                   "note": "one opposable thumb and three fingers; no Ring"},
        "shape_keys": {"max_delta_mm": SHAPEKEY_MAX_DELTA_MM,
                       "every_key_checked_individually": True},
        "freeze_checks": [
            "positions (max displacement AND vertex identities)",
            "topology (vertex, edge and polygon counts)",
            "uv layers and every uv coordinate",
            "vertex normals",
            "materials",
            "vertex groups (names and per-vertex weights)",
            "every shape key delta, one key at a time",
            "weight explainability (ONE SIGNAL, never the verdict)",
        ],
        "bound_to": {"build_label": build_label,
                     "subject_sha256": subject_sha256},
    }


def contract_digest(document):
    """The contract's hash, over its canonical JSON.

    Uses `factory.motion.contracts` so this hashes the same way every
    other contract in the repository does; a second digest function
    would make two contracts incomparable for no reason.
    """
    from factory.motion.contracts import digest

    return digest({k: v for k, v in document.items() if k != "bound_to"})


# ---------------------------------------------------------------------
# Classification. Pure: takes weights, returns regions.
# ---------------------------------------------------------------------


def limb_weight(vertex_weights, limb_names):
    """The share of a vertex's total weight carried by limb bones.

    NORMALISED by the vertex's own total, because a mesh whose weights
    do not sum to one would otherwise report every vertex as torso. The
    normalisation is reported so a subject with unnormalised weights is
    visible rather than silently rescaled.
    """
    total = sum(vertex_weights.values())
    if total <= 0.0:
        return 0.0, 0.0
    limb = sum(w for name, w in vertex_weights.items() if name in limb_names)
    return limb / total, total


def classify_region(limb_share, inside_geometry):
    """One vertex's region. The geometric guard can only DEMOTE."""
    if limb_share >= MUTABLE_LIMB_WEIGHT:
        return MUTABLE if inside_geometry else BUFFER
    if limb_share >= BUFFER_LIMB_WEIGHT_FLOOR:
        return BUFFER
    return IMMUTABLE


def allowed_displacement_mm(region, limb_share):
    """How far a vertex in `region` may move, in mm.

    `None` means unbounded, which only the mutable region gets. The
    buffer's allowance is graded so the seam can blend where the limb
    actually drives it and barely moves where it does not -- a flat
    buffer allowance is a 35 mm licence over the whole chest.
    """
    if region == MUTABLE:
        return None
    if region == BUFFER:
        span = MUTABLE_LIMB_WEIGHT - BUFFER_LIMB_WEIGHT_FLOOR
        frac = ((limb_share - BUFFER_LIMB_WEIGHT_FLOOR) / span) if span else 0.0
        frac = min(1.0, max(0.0, frac))
        return round(BUFFER_MAX_DISPLACEMENT_MM * frac, 6)
    return IMMUTABLE_MAX_DISPLACEMENT_MM


def region_counts(regions):
    counts = {MUTABLE: 0, BUFFER: 0, IMMUTABLE: 0}
    for region in regions:
        counts[region] = counts.get(region, 0) + 1
    return counts


# ---------------------------------------------------------------------
# The strengthened freeze. Pure: takes two captured records.
# ---------------------------------------------------------------------


def _dist_mm(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))) * 1000.0


class Tally:
    """A count that cannot be mistaken for a truncation ceiling.

    THE DEFECT THIS EXISTS TO REMOVE. `verify_freeze` reported
    `violations` as `len(list)` for a list four separate loops stopped
    filling at `max_identities`. At the default 64 the normals check
    reported exactly `64`, and Z4 -- reading that number in good faith
    -- recorded 64 turned normals. Asked again at `max_identities=4096`
    the same subject reported `82`. The first number was never a count.
    It was the limit, wearing a count's field name, and `64` reads
    exactly like a real measurement.

    Two mechanisms are separated here, because conflating them is what
    produced the defect:

      * COUNTING runs to completion, always. `total` is exact.
      * REPORTING IDENTITIES is capped at `limit`, because a report
        with ten thousand vertex records in it is not a report.

    So `identities_truncated` may be true while the count stays exact,
    and the two facts are stated separately instead of one silently
    standing in for the other.

    And if a scan ever genuinely must stop early, `stop_early()` makes
    that unmistakable: the report then carries `violations_at_least`
    and NO `violations` key at all. A consumer that reads
    `["violations"]` raises `KeyError` rather than reading a bound as a
    measurement. That is deliberate. An exception is a worse day than a
    wrong number for about ten minutes, and a better one after that.
    """

    __slots__ = ("limit", "total", "identities", "scan_complete",
                 "why_incomplete")

    def __init__(self, limit):
        self.limit = int(limit)
        self.total = 0
        self.identities = []
        self.scan_complete = True
        self.why_incomplete = None

    def add(self, identity):
        """One violation. Always counted; recorded while there is room."""
        self.total += 1
        if len(self.identities) < self.limit:
            self.identities.append(identity)
        return self

    def stop_early(self, why):
        """Declare the scan BOUNDED. No exact count exists after this."""
        self.scan_complete = False
        self.why_incomplete = why
        return self

    def __bool__(self):
        return self.total > 0

    def __len__(self):
        return self.total

    def report(self, identities_key="violating", **extra):
        """The check's dict, with the count and the cap kept apart."""
        out = dict(extra)
        out["pass"] = not self.total
        if self.scan_complete:
            out["violations"] = self.total
        else:
            # NO `violations` KEY. A bounded scan has no count to
            # report and must not appear to have one.
            out["violations_at_least"] = self.total
            out["why_incomplete"] = self.why_incomplete
        out["scan_complete"] = self.scan_complete
        out[identities_key] = list(self.identities)
        out["identities_limit"] = self.limit
        out["identities_reported"] = len(self.identities)
        out["identities_truncated"] = self.total > len(self.identities)
        return out


def verify_freeze(before, after, regions, limb_shares,
                  max_identities=64):
    """Did anything move that had no business moving?

    Eight checks, not one. `docs/r14/z2-shoulder-root.md` is explicit
    that weight explainability alone is insufficient, and
    `region_freeze.py` says the same about itself: run against a
    legitimate shoulder narrowing its dominant-weight form accused 1,640
    torso vertices across chest, hips, spine and both legs, none within
    100 mm of a shoulder joint.

    Reports the MAXIMUM DISPLACEMENT and the EXACT VERTEX IDENTITIES of
    every violation, not a count. A count says a freeze failed; an
    identity says where to look, and the difference is a day.

    `before` and `after` are capture records (see `capture_mesh`). The
    verdict is `PASS` only when every check passes. Nothing here sets an
    exit code -- a non-zero exit from this module means it crashed.

    EVERY `violations` FIELD BELOW IS AN EXACT COUNT. It was not always:
    the UV, normals and vertex-group scans each stopped filling their
    list at `max_identities` and then reported `len(list)` as the
    violation count, so the number saturated at the limit. Z4 read `64`
    turned normals at the default and `82` on the same subject at
    `max_identities=4096`; the 64 was the cap. `max_identities` now caps
    only the IDENTITY LIST, every scan runs to completion, and each
    check reports `scan_complete`, `identities_truncated`,
    `identities_reported` and `identities_limit` so that "how many"
    and "how many are named" can never be read as one number again.
    """
    checks = {}
    findings = []

    # 1. topology
    topo_ok = True
    topo = {}
    for key in ("vertices", "edges", "polygons"):
        topo[key] = {"before": before.get(key), "after": after.get(key)}
        if before.get(key) != after.get(key):
            topo_ok = False
            findings.append({
                "check": "topology", "key": key,
                "before": before.get(key), "after": after.get(key)})
    checks["topology"] = {"pass": topo_ok, "counts": topo}

    if not topo_ok:
        return {"verdict": "FAIL", "checks": checks, "findings": findings,
                "why": ("the vertex count changed, so nothing below can be "
                        "compared index for index and reporting it would "
                        "invent a correspondence")}

    n = before["vertices"]

    # 2. positions, per region, with identities
    worst = {MUTABLE: 0.0, BUFFER: 0.0, IMMUTABLE: 0.0}
    worst_vertex = {MUTABLE: None, BUFFER: None, IMMUTABLE: None}
    violations = []
    moved = {MUTABLE: 0, BUFFER: 0, IMMUTABLE: 0}
    for i in range(n):
        d = _dist_mm(before["positions"][i], after["positions"][i])
        region = regions[i]
        if d > worst[region]:
            worst[region] = d
            worst_vertex[region] = i
        if d > IMMUTABLE_MAX_DISPLACEMENT_MM:
            moved[region] += 1
        allowed = allowed_displacement_mm(region, limb_shares[i])
        if allowed is not None and d > allowed:
            violations.append({
                "vertex": i, "region": region,
                "displacement_mm": round(d, 6),
                "allowed_mm": allowed,
                "limb_weight": round(limb_shares[i], 6),
                "before": [round(c, 6) for c in before["positions"][i]],
                "after": [round(c, 6) for c in after["positions"][i]],
            })
    violations.sort(key=lambda v: -v["displacement_mm"])
    # PER REGION, and the first version was not. Sorted by displacement
    # across all regions, the 196 buffer violations at ~30 mm filled the
    # reported list and every one of the 85 IMMUTABLE violations fell off
    # the end. The immutable ones are the whole point of a freeze: a
    # 0.285 mm move in frozen torso matters more than a 31 mm move in a
    # seam band that is allowed 31.27. A truncation that hides the class
    # you are looking for is a truncation that reports nothing.
    by_region = {}
    for region in (MUTABLE, BUFFER, IMMUTABLE):
        rows = [v for v in violations if v["region"] == region]
        by_region[region] = {
            "violations": len(rows),
            "vertices": rows[:max_identities],
        }
    checks["positions"] = {
        "pass": not violations,
        "moved_over_eps": moved,
        "max_displacement_mm": {k: round(v, 6) for k, v in worst.items()},
        "max_displacement_vertex": worst_vertex,
        "violations": len(violations),
        "violations_by_region": {k: v["violations"]
                                 for k, v in by_region.items()},
        "violating_vertices_by_region": by_region,
        "violating_vertices": violations[:max_identities],
        "identities_truncated_at": max_identities,
        # This scan never broke early, so `violations` here was always
        # a real count. The three fields below say so EXPLICITLY rather
        # than leaving a reader to work out which of the eight checks
        # could be trusted -- which is exactly the work nobody did.
        "scan_complete": True,
        "identities_reported": min(len(violations), max_identities),
        "identities_truncated": len(violations) > max_identities,
        "note": ("the maximum and the identities, never only a count, and "
                 "the identities are reported PER REGION so a frozen "
                 "vertex cannot be crowded out of the list by a seam "
                 "vertex that moved further and was allowed to"),
    }
    for region in (IMMUTABLE, BUFFER, MUTABLE):
        findings.extend(by_region[region]["vertices"][:max_identities])

    # 3. UVs
    uv_bad = Tally(max_identities)
    if before.get("uv_layers") != after.get("uv_layers"):
        uv_bad.add({"layers": [before.get("uv_layers"),
                               after.get("uv_layers")]})
    else:
        for layer, rows_a in (before.get("uvs") or {}).items():
            rows_b = (after.get("uvs") or {}).get(layer) or []
            if len(rows_a) != len(rows_b):
                uv_bad.add({"layer": layer, "loops":
                            [len(rows_a), len(rows_b)]})
                continue
            for i, (ua, ub) in enumerate(zip(rows_a, rows_b)):
                if abs(ua[0] - ub[0]) > 1e-6 or abs(ua[1] - ub[1]) > 1e-6:
                    uv_bad.add({"layer": layer, "loop": i,
                                "before": ua, "after": ub})
    checks["uvs"] = uv_bad.report(identities_key="violating_loops")

    # 4. normals, outside the mutable region and buffer
    #
    # THIS IS THE SITE. The old loop broke at `max_identities` and then
    # reported the length of the list it had stopped filling. Z4 read
    # 64 at the default and 82 on the same subject at 4096. The scan
    # now runs the whole immutable set -- it is one dot product per
    # vertex over a set already walked twice above, so completing it
    # costs nothing worth a wrong number.
    normal_bad = Tally(max_identities)
    for i in range(n):
        if regions[i] != IMMUTABLE:
            continue
        na, nb = before["normals"][i], after["normals"][i]
        dot = sum(a * b for a, b in zip(na, nb))
        if dot < 1.0 - 1e-6:
            normal_bad.add({"vertex": i,
                            "angle_deg": round(math.degrees(
                                math.acos(max(-1.0, min(1.0, dot)))), 6)})
    checks["normals"] = normal_bad.report(
        identities_key="violating_vertices",
        scope=IMMUTABLE,
        scope_size=sum(1 for r in regions if r == IMMUTABLE),
        scope_note=("counted over the IMMUTABLE set of THIS "
                    "classification. A subject whose own "
                    "classification promotes vertices into the "
                    "immutable region is held to a stricter standard "
                    "over a LARGER set, so differencing two raw "
                    "totals across classifications reports a wider "
                    "scope as a worse result -- pass the reference "
                    "classification in and compare like for like"))

    # 5. materials
    same_mat = before.get("materials") == after.get("materials")
    checks["materials"] = {"pass": same_mat,
                           "before": before.get("materials"),
                           "after": after.get("materials")}

    # 6. vertex groups
    groups_a = before.get("vertex_groups") or {}
    groups_b = after.get("vertex_groups") or {}
    group_bad = Tally(max_identities)
    groups_touched = {}
    if sorted(groups_a) != sorted(groups_b):
        group_bad.add({"names": [sorted(groups_a), sorted(groups_b)]})
    else:
        for name in sorted(groups_a):
            wa, wb = groups_a[name], groups_b[name]
            if len(wa) != len(wb):
                group_bad.add({"group": name, "entries":
                               [len(wa), len(wb)]})
                groups_touched[name] = groups_touched.get(name, 0) + 1
                continue
            for vertex, (x, y) in enumerate(zip(wa, wb)):
                if abs(x - y) > 1e-6:
                    group_bad.add({"group": name, "vertex": vertex,
                                   "before": x, "after": y})
                    groups_touched[name] = groups_touched.get(name, 0) + 1
    # PER GROUP, for the same reason positions are reported per region:
    # a declared weight edit on two clavicles produces thousands of
    # rows, and the question that matters is WHICH BONES moved, which a
    # truncated flat list of the first 64 cannot answer.
    checks["vertex_groups"] = group_bad.report(
        identities_key="violating",
        violations_by_group=dict(sorted(groups_touched.items())))

    # 7. every shape key delta, one key at a time
    keys_a = before.get("shape_keys") or {}
    keys_b = after.get("shape_keys") or {}
    key_rows = []
    key_bad = []
    if sorted(keys_a) != sorted(keys_b):
        key_bad.append({"names": [sorted(keys_a), sorted(keys_b)]})
    else:
        for name in sorted(keys_a):
            da, db = keys_a[name], keys_b[name]
            worst_d, worst_i = 0.0, None
            offenders = []
            for i in range(min(len(da), len(db))):
                d = _dist_mm(da[i], db[i])
                if d > worst_d:
                    worst_d, worst_i = d, i
                if d > SHAPEKEY_MAX_DELTA_MM and regions[i] == IMMUTABLE:
                    offenders.append({"vertex": i,
                                      "delta_mm": round(d, 6)})
            row = {"key": name, "max_delta_mm": round(worst_d, 6),
                   "max_delta_vertex": worst_i,
                   # exact -- this loop never broke early
                   "immutable_offenders": len(offenders),
                   "offending_vertices": offenders[:8],
                   "offending_vertices_limit": 8,
                   "offending_vertices_truncated": len(offenders) > 8}
            key_rows.append(row)
            if offenders:
                key_bad.append(row)
    checks["shape_keys"] = {
        "pass": not key_bad,
        "keys_checked": len(key_rows),
        "violations": len(key_bad),
        "per_key": key_rows,
        "note": ("one key at a time; a single rewritten delta is a face "
                 "that moves wrong only when an expression fires, which "
                 "no still render would ever show"),
    }

    # 8. weight explainability -- ONE SIGNAL, NEVER THE VERDICT
    unexplained = [i for i in range(n)
                   if _dist_mm(before["positions"][i],
                               after["positions"][i])
                   > IMMUTABLE_MAX_DISPLACEMENT_MM
                   and limb_shares[i] <= 0.0]
    checks["weight_explainability"] = {
        "signal_only": True,
        "unexplained": len(unexplained),
        "unexplained_vertices": unexplained[:max_identities],
        "note": ("carried beside the other checks and never as the "
                 "verdict: a torso vertex with a tiny accidental "
                 "shoulder weight passes this and can still have moved "
                 "substantially"),
    }

    verdict_checks = [v for k, v in checks.items() if "pass" in v]
    return {
        "verdict": "PASS" if all(v["pass"] for v in verdict_checks) else "FAIL",
        "checks": checks,
        "findings": findings[:max_identities],
        # `findings` is a CONVENIENCE LIST and is capped. Saying so
        # here means nobody has to infer it from a length that happens
        # to equal the limit.
        "findings_total": len(findings),
        "findings_limit": max_identities,
        "findings_truncated": len(findings) > max_identities,
        "region_counts": region_counts(regions),
        "contract_version": CONTRACT_VERSION,
    }


# ---------------------------------------------------------------------
# Q2 -- THE SHOULDER ROOT. Criteria first, evidence second.
# ---------------------------------------------------------------------

#: THE HYPOTHESIS, and what would make it FALSE. Written before any
#: measurement was taken on any build, and every threshold is stated
#: here rather than inside the code that scores it.
SHOULDER_ROOT_HYPOTHESIS = {
    "hypothesis": (
        "The clavicle root (LeftShoulder.head) is CAUSAL for the "
        "low-shoulder defect: the arm chain hangs from a root a vertebra "
        "low, and re-rooting it would raise the shoulder."),
    "registered": "before any measurement was taken on any build",
    "T1_gap_is_anomalous": {
        "claim": ("the 1.43 mm between clavicle root and glenohumeral "
                  "joint is anomalous"),
        "control": ("blender_scripts/builder/v2/skeleton2.py:161-167, the "
                    "repo's own canonical vrchat-humanoid-v2, which gives "
                    "Shoulder.head and UpperArm.head the SAME z by "
                    "construction (both z_sh)"),
        "falsified_if": ("the canonical rig separates them by <= the "
                         "1.43 mm measured on Zyvrax"),
        "if_falsified": ("the 1.43 mm observation is retired as evidence; "
                         "it does not by itself refute the hypothesis"),
    },
    "T2_girdle_is_low_for_the_torso": {
        "claim": ("the shoulder sits far below where this torso's own "
                  "landmarks put it"),
        "control": ("blender_scripts/builder/v2/rings.py:136, the "
                    "canonical rule z_shoulder = z_upperchest + 0.5 * "
                    "(z_neckbase - z_upperchest) + 0.005 * s, applied to "
                    "ZYVRAX's own UpperChest and Neck heads"),
        "predicted_if_causal_deficit_mm": 50.0,
        "falsified_if": "the deficit is <= 50 mm",
        "status": ("CROSS-CHARACTER PRIOR, explicitly not proof: Zyvrax "
                   "is not a human and identity.py's own warning is that "
                   "coordinates are a version pin, never an identity"),
    },
    "T3_rig_is_low_for_its_own_mesh": {
        "claim": ("the shoulder joint sits below where this SUBJECT'S OWN "
                  "shoulder-cap surface says it should"),
        "measure": ("(cap skin top z - joint z) against the arm's own "
                    "radius at the joint, on the subject itself"),
        "predicted_if_causal": "gap > 1.5 x cap radius",
        "falsified_if": ("gap <= 1.5 x cap radius -- the rig sits where "
                         "its own geometry puts it and the root is not "
                         "misplaced"),
        "decisive_for": "misplacement",
    },
    "T4_intervention": {
        "claim": ("moving the clavicle root moves the shoulder cap; a "
                  "root that does not move the cap cannot be the cause "
                  "of a low cap"),
        "method": ("translate LeftShoulder in POSE space by +dz, evaluate "
                   "the depsgraph, measure how far the cap surface "
                   "follows. Never saved to the file."),
        "sweep_mm": [10.0, 25.0, 50.0, 100.0],
        "predicted_if_causal_follow_fraction": 0.50,
        "falsified_if": ("the cap follows by < 50% of dz -- the cap is "
                         "torso-driven and re-rooting the clavicle "
                         "cannot raise it"),
        "decisive_for": "causation",
    },
    "verdict_rule": (
        "SUPPORTED only if T3 and T4 both pass. If T4 fails the "
        "hypothesis is FALSE whatever T1-T3 say, because a root that "
        "does not move the cap is not the cause of a low cap."),
}


def canonical_v2_shoulder_z(upperchest_z, neckbase_z, s):
    """Where `vrchat-humanoid-v2` would put the shoulder, given a torso.

    Carried from `blender_scripts/builder/v2/rings.py:136` --
    `z_shoulder = z_upperchest + 0.5 * (z_neckbase - z_upperchest) +
    s * 0.005` -- so the control is the repo's own canonical rule and
    not a number this module invented.
    """
    return upperchest_z + 0.5 * (neckbase_z - upperchest_z) + s * 0.005


def score_t1(zyvrax_gap_mm, canonical_gap_mm=0.0):
    reg = SHOULDER_ROOT_HYPOTHESIS["T1_gap_is_anomalous"]
    return {
        "test": "T1_gap_is_anomalous",
        "zyvrax_gap_mm": round(zyvrax_gap_mm, 4),
        "canonical_gap_mm": canonical_gap_mm,
        "falsified": canonical_gap_mm <= zyvrax_gap_mm,
        "pass": canonical_gap_mm > zyvrax_gap_mm,
        "criterion": reg["falsified_if"],
        "control": reg["control"],
    }


def score_t2(actual_shoulder_z_mm, predicted_shoulder_z_mm):
    reg = SHOULDER_ROOT_HYPOTHESIS["T2_girdle_is_low_for_the_torso"]
    deficit = predicted_shoulder_z_mm - actual_shoulder_z_mm
    return {
        "test": "T2_girdle_is_low_for_the_torso",
        "actual_shoulder_z_mm": round(actual_shoulder_z_mm, 4),
        "canonical_rule_predicts_mm": round(predicted_shoulder_z_mm, 4),
        "deficit_mm": round(deficit, 4),
        "threshold_mm": reg["predicted_if_causal_deficit_mm"],
        "pass": deficit > reg["predicted_if_causal_deficit_mm"],
        "status": reg["status"],
    }


def score_t3(cap_top_z_mm, joint_z_mm, cap_radius_mm):
    reg = SHOULDER_ROOT_HYPOTHESIS["T3_rig_is_low_for_its_own_mesh"]
    gap = cap_top_z_mm - joint_z_mm
    limit = 1.5 * cap_radius_mm
    return {
        "test": "T3_rig_is_low_for_its_own_mesh",
        "cap_top_z_mm": round(cap_top_z_mm, 4),
        "joint_z_mm": round(joint_z_mm, 4),
        "gap_mm": round(gap, 4),
        "cap_radius_mm": round(cap_radius_mm, 4),
        "limit_mm": round(limit, 4),
        "pass": gap > limit,
        "criterion": reg["predicted_if_causal"],
        "falsified_if": reg["falsified_if"],
    }


def score_t4(sweep_rows):
    reg = SHOULDER_ROOT_HYPOTHESIS["T4_intervention"]
    need = reg["predicted_if_causal_follow_fraction"]
    rows = [dict(r, pass_=r["follow_fraction"] >= need) for r in sweep_rows]
    return {
        "test": "T4_intervention",
        "sweep": rows,
        "min_follow_fraction": (min(r["follow_fraction"] for r in rows)
                                if rows else None),
        "max_follow_fraction": (max(r["follow_fraction"] for r in rows)
                                if rows else None),
        "threshold": need,
        "pass": bool(rows) and all(r["pass_"] for r in rows),
        "falsified_if": reg["falsified_if"],
    }


def shoulder_root_verdict(t1, t2, t3, t4):
    """SUPPORTED, FALSE, or UNRESOLVED, by the pre-registered rule."""
    if not t4["pass"]:
        return {
            "verdict": "FALSE",
            "why": ("T4 failed: the shoulder cap does not follow the "
                    "clavicle root, so the root cannot be the cause of a "
                    "low cap. The pre-registered rule makes this decisive "
                    "whatever T1-T3 say."),
            "decided_by": "T4_intervention",
        }
    if t3["pass"]:
        return {"verdict": "SUPPORTED",
                "why": "T3 and T4 both passed",
                "decided_by": ["T3_rig_is_low_for_its_own_mesh",
                               "T4_intervention"]}
    return {
        "verdict": "FALSE",
        "why": ("T4 passed -- the root does move the cap -- but T3 failed: "
                "the joint sits where this subject's own shoulder-cap "
                "geometry puts it, so the root is not MISPLACED. The lever "
                "works; there is nothing wrong for it to correct."),
        "decided_by": "T3_rig_is_low_for_its_own_mesh",
    }


# ---------------------------------------------------------------------
# Blender side.
# ---------------------------------------------------------------------


def _sha256(path):                                # pragma: no cover
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _open(src):                                   # pragma: no cover
    bpy.ops.wm.open_mainfile(filepath=str(src))


def _armature():                                  # pragma: no cover
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(arms) != 1:
        raise RegionContractError(
            f"{len(arms)} armatures; this job needs exactly one")
    return arms[0]


def _identity_record(avatar_id="lord-zyvrax"):    # pragma: no cover
    """Prove WHICH CHARACTER is open before measuring anything."""
    from factory.avatar import identity

    objects = []
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            objects.append({"name": ob.name, "type": "MESH",
                            "vertices": len(ob.data.vertices),
                            "vertex_groups": [g.name
                                              for g in ob.vertex_groups]})
        elif ob.type == "ARMATURE":
            objects.append({
                "name": ob.name, "type": "ARMATURE",
                "bones": {b.name: {"parent": b.parent.name if b.parent
                                   else None} for b in ob.data.bones}})
    return identity.assert_avatar(objects, avatar_id,
                                  repo_root=str(REPO_ROOT))


def _body_mesh():                                 # pragma: no cover
    from factory.avatar import identity

    contract = identity.find_contract(str(REPO_ROOT), "lord-zyvrax")
    objects = [{"name": o.name, "type": "MESH",
                "vertices": len(o.data.vertices)}
               for o in bpy.data.objects if o.type == "MESH"]
    chosen, why = identity._body_mesh(objects, contract)
    if chosen is None:
        raise RegionContractError(f"no body mesh: {why}")
    return bpy.data.objects[chosen["name"]], why


def _vertex_weights(mesh_obj):                    # pragma: no cover
    names = {g.index: g.name for g in mesh_obj.vertex_groups}
    out = []
    for v in mesh_obj.data.vertices:
        out.append({names[g.group]: g.weight for g in v.groups
                    if g.group in names})
    return out


def _classify(mesh_obj):                          # pragma: no cover
    """Region per vertex, plus the limb share that decided it."""
    arm = _armature()
    mw = arm.matrix_world
    names = set(limb_bones()) & {b.name for b in arm.data.bones}
    weights = _vertex_weights(mesh_obj)
    shares, totals = [], []
    for row in weights:
        share, total = limb_weight(row, names)
        shares.append(share)
        totals.append(total)

    axes = {}
    for side in ("Left", "Right"):
        origin = mw @ arm.pose.bones[side + "UpperArm"].head
        distal = mw @ arm.pose.bones[side + "Hand"].head
        axes[side] = (
            (origin.x, origin.y, origin.z),
            probe.normalise(probe._sub((distal.x, distal.y, distal.z),
                                       (origin.x, origin.y, origin.z))))

    mesh_mw = mesh_obj.matrix_world
    regions, inside_flags = [], []
    for i, v in enumerate(mesh_obj.data.vertices):
        world = mesh_mw @ v.co
        point = (world.x, world.y, world.z)
        inside = False
        for origin, direction in axes.values():
            d = probe._sub(point, origin)
            s = probe._dot(d, direction)
            if not (MUTABLE_GEOMETRY["s_lo_m"] <= s
                    <= MUTABLE_GEOMETRY["s_hi_m"]):
                continue
            perp = tuple(d[k] - direction[k] * s for k in range(3))
            if math.sqrt(probe._dot(perp, perp)) <= \
                    MUTABLE_GEOMETRY["capture_radius_m"]:
                inside = True
                break
        inside_flags.append(inside)
        regions.append(classify_region(shares[i], inside))
    return regions, shares, totals, inside_flags


def capture_mesh(mesh_obj):                       # pragma: no cover
    """Everything the strengthened freeze compares, from one blend.

    Read from the BASE mesh data, not the evaluated one: this is a
    comparison of what the file CONTAINS, and evaluating it would fold
    the armature and the shape-key mixer into every number and make a
    pose change look like a geometry edit.
    """
    mesh = mesh_obj.data
    rec = {
        "object": mesh_obj.name,
        "vertices": len(mesh.vertices),
        "edges": len(mesh.edges),
        "polygons": len(mesh.polygons),
        "materials": [m.name if m else None for m in mesh.materials],
        "uv_layers": [layer.name for layer in mesh.uv_layers],
        "positions": [tuple(v.co) for v in mesh.vertices],
        "normals": [tuple(v.normal) for v in mesh.vertices],
    }
    rec["uvs"] = {layer.name: [tuple(d.uv) for d in layer.data]
                  for layer in mesh.uv_layers}
    groups = {}
    for group in mesh_obj.vertex_groups:
        groups[group.name] = [0.0] * len(mesh.vertices)
    names = {g.index: g.name for g in mesh_obj.vertex_groups}
    for i, v in enumerate(mesh.vertices):
        for element in v.groups:
            name = names.get(element.group)
            if name is not None:
                groups[name][i] = element.weight
    rec["vertex_groups"] = groups
    keys = {}
    blocks = mesh.shape_keys.key_blocks if mesh.shape_keys else []
    basis = blocks[0] if blocks else None
    # THE BASIS IS A KEY AND IS CHECKED. The inventory records 62 shape
    # keys on `Beeruz_Body`; 61 of those are deltas and one is the
    # Basis, so "all 62 deltas" is 61 deltas and a base. Storing the
    # Basis as ABSOLUTE coordinates rather than a zero delta means a
    # rewritten Basis -- which silently re-bases every one of the other
    # 61 -- shows up here instead of cancelling out of all of them.
    if basis is not None:
        keys["__BASIS__"] = [tuple(basis.data[i].co)
                             for i in range(len(mesh.vertices))]
    for block in blocks:
        if basis is not None and block.name == basis.name:
            continue
        keys[block.name] = [
            tuple(block.data[i].co[k] - basis.data[i].co[k]
                  for k in range(3))
            for i in range(len(mesh.vertices))]
    rec["shape_keys"] = keys
    rec["shape_key_count"] = len(keys)
    rec["shape_key_deltas"] = max(0, len(keys) - 1)
    return rec


def _cap_set(mesh_obj, arm, side, radius_m=0.13):  # pragma: no cover
    """The shoulder cap: mesh above the joint, near it, on one side.

    NO GLOBAL Z EXTREMUM ANYWHERE. `p1_separator.json` recorded the
    "shoulder superior" landmark AT the ear tips -- z 1900.311 equal to
    `mesh_z_max_mm` -- and the resulting stature ratio moved a gate limit
    from FAIL to PASS. A local sphere about the glenohumeral joint cannot
    reach an ear 700 mm away, and the ear groups are excluded as well.
    """
    from blender_scripts.authoring.motion import shoulder_width_probe

    ears = shoulder_width_probe.ornament_vertices(mesh_obj)
    joint = arm.matrix_world @ arm.pose.bones[side + "UpperArm"].head
    mesh_mw = mesh_obj.matrix_world
    out = []
    for i, v in enumerate(mesh_obj.data.vertices):
        if i in ears:
            continue
        world = mesh_mw @ v.co
        if world.z <= joint.z:
            continue
        if (world - joint).length > radius_m:
            continue
        out.append(i)
    return out, (joint.x, joint.y, joint.z), len(ears)


def _evaluated_positions(mesh_obj):               # pragma: no cover
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = mesh_obj.evaluated_get(dg)
    me = ev.to_mesh()
    mw = mesh_obj.matrix_world
    out = [tuple(mw @ v.co) for v in me.vertices]
    ev.to_mesh_clear()
    return out


def _intervene(arm, mesh_obj, side, cap_indices, dz_mm):  # pragma: no cover
    """Translate the clavicle root by `dz_mm` in Z and watch the cap.

    A pose bone's `location` is in its OWN rest frame, so an armature-
    space +Z is converted into that frame before it is written. This is
    the same pseudo-vector trap `rescued/p3_silhouette.py:41-45` recorded
    for its rotation: copying the components of an axis into another
    frame does not move a bone the way the components say.

    IN MEMORY ONLY. The pose is restored before returning and the file
    is never saved.
    """
    from mathutils import Vector

    bone = arm.data.bones[side + "Shoulder"]
    pb = arm.pose.bones[side + "Shoulder"]
    before = _evaluated_positions(mesh_obj)
    saved = pb.location.copy()
    local = bone.matrix_local.to_3x3().inverted() @ Vector(
        (0.0, 0.0, dz_mm / 1000.0))
    pb.location = local
    after = _evaluated_positions(mesh_obj)
    pb.location = saved
    bpy.context.evaluated_depsgraph_get().update()

    root_before = arm.matrix_world @ pb.head
    rises = [(after[i][2] - before[i][2]) * 1000.0 for i in cap_indices]
    rises.sort()
    n = len(rises)
    median = (rises[n // 2] if n % 2 else
              (rises[n // 2 - 1] + rises[n // 2]) / 2.0) if n else 0.0
    mean = (sum(rises) / n) if n else 0.0
    return {
        "dz_mm": dz_mm,
        "side": side,
        "cap_vertices": n,
        "mean_rise_mm": round(mean, 4),
        "median_rise_mm": round(median, 4),
        "min_rise_mm": round(rises[0], 4) if n else None,
        "max_rise_mm": round(rises[-1], 4) if n else None,
        "follow_fraction": round(median / dz_mm, 4) if dz_mm else None,
        "root_z_before_mm": round(root_before.z * 1000, 4),
        "pose_restored": True,
    }


def _shoulder_root_job(args):                     # pragma: no cover
    _open(args.src)
    out = {
        "schema": SCHEMA,
        "job": "shoulder-root",
        "source": str(args.src),
        "source_sha256": _sha256(args.src),
        "expected_sha256": args.expect_sha256,
        "label": args.label,
        "hypothesis": SHOULDER_ROOT_HYPOTHESIS,
        "nothing_is_written_to_the_subject": True,
    }
    out["blend_bytes_match"] = (args.expect_sha256 is None
                                or out["source_sha256"] == args.expect_sha256)
    ident = _identity_record()
    out["identity"] = {"ok": ident["ok"], "avatar_id": ident["avatar_id"],
                       "bone_count": ident["bone_count"],
                       "findings": ident["findings"],
                       "digests": ident["digests"],
                       "inspected": ident["inspected"]}

    mesh, mesh_why = _body_mesh()
    arm = _armature()
    mw = arm.matrix_world
    landmarks = {}
    for name in ("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head",
                 "LeftShoulder", "LeftUpperArm", "RightShoulder",
                 "RightUpperArm"):
        if name in arm.data.bones:
            head = mw @ arm.data.bones[name].head_local
            tail = mw @ arm.data.bones[name].tail_local
            landmarks[name] = {
                "head_mm": [round(c * 1000, 4) for c in head],
                "tail_mm": [round(c * 1000, 4) for c in tail],
                "parent": (arm.data.bones[name].parent.name
                           if arm.data.bones[name].parent else None)}
    out["landmarks"] = landmarks
    out["mesh"] = {"name": mesh.name, "chosen_by": mesh_why,
                   "vertices": len(mesh.data.vertices)}

    clav_z = landmarks["LeftShoulder"]["head_mm"][2]
    joint_z = landmarks["LeftUpperArm"]["head_mm"][2]
    upperchest_z = landmarks["UpperChest"]["head_mm"][2]
    neck_z = landmarks["Neck"]["head_mm"][2]
    chest_z = landmarks["Chest"]["head_mm"][2]

    out["derived"] = {
        "clavicle_root_z_mm": clav_z,
        "glenohumeral_z_mm": joint_z,
        "clavicle_minus_joint_mm": round(clav_z - joint_z, 4),
        "chest_head_minus_clavicle_mm": round(chest_z - clav_z, 4),
        "upperchest_head_minus_clavicle_mm": round(upperchest_z - clav_z, 4),
        "clavicle_parent": landmarks["LeftShoulder"]["parent"],
        "note": ("re-measured on THIS build; the brief's figures were "
                 "taken on the promoted master and are not inherited"),
    }

    t1 = score_t1(abs(clav_z - joint_z), canonical_gap_mm=0.0)

    stature_mm = args.stature_mm or probe.RIG_STATURE_MM
    predicted = canonical_v2_shoulder_z(upperchest_z, neck_z,
                                        stature_mm)
    t2 = score_t2(clav_z, predicted)
    t2["stature_mm_used_as_s"] = stature_mm
    t2["upperchest_head_z_mm"] = upperchest_z
    t2["neck_head_z_mm"] = neck_z

    caps = {}
    tests_t3 = {}
    sweeps = {}
    for side in ("Left", "Right"):
        indices, joint, ears = _cap_set(mesh, arm, side)
        mesh_mw = mesh.matrix_world
        pts = [tuple(mesh_mw @ mesh.data.vertices[i].co) for i in indices]
        if not pts:
            raise RegionContractError(f"no {side} cap vertices")
        top_z = max(p[2] for p in pts) * 1000.0
        radius = max(math.hypot(p[0] - joint[0], p[1] - joint[1])
                     for p in pts) * 1000.0
        caps[side] = {"vertices": len(indices), "ears_excluded": ears,
                      "joint_mm": [round(c * 1000, 4) for c in joint],
                      "cap_top_z_mm": round(top_z, 4),
                      "cap_radius_mm": round(radius, 4)}
        tests_t3[side] = score_t3(top_z, joint[2] * 1000.0, radius)
        sweeps[side] = [
            _intervene(arm, mesh, side, indices, dz)
            for dz in SHOULDER_ROOT_HYPOTHESIS["T4_intervention"]["sweep_mm"]]

    out["cap"] = caps
    t3 = tests_t3["Left"]
    t3["right_side"] = tests_t3["Right"]
    t4 = score_t4(sweeps["Left"])
    t4["right_side"] = score_t4(sweeps["Right"])

    out["tests"] = {"T1": t1, "T2": t2, "T3": t3, "T4": t4}
    out["verdict"] = shoulder_root_verdict(t1, t2, t3, t4)
    return out


def _contract_job(args):                          # pragma: no cover
    _open(args.src)
    mesh, mesh_why = _body_mesh()
    regions, shares, totals, inside = _classify(mesh)
    document = contract_document(args.label, _sha256(args.src))
    out = {
        "schema": SCHEMA,
        "job": "contract",
        "contract": document,
        "contract_digest": contract_digest(document),
        "source": str(args.src),
        "source_sha256": _sha256(args.src),
        "identity": {k: v for k, v in _identity_record().items()
                     if k in ("ok", "avatar_id", "bone_count", "findings",
                              "digests")},
        "mesh": {"name": mesh.name, "chosen_by": mesh_why,
                 "vertices": len(mesh.data.vertices)},
        "counts": region_counts(regions),
        "weight_totals": {
            "min": round(min(totals), 6), "max": round(max(totals), 6),
            "unnormalised_vertices": sum(1 for t in totals
                                         if abs(t - 1.0) > 1e-3),
            "note": ("limb share is normalised by each vertex's own "
                     "total; an unnormalised subject is reported here "
                     "rather than silently rescaled")},
        "demoted_by_geometry": sum(
            1 for i, region in enumerate(regions)
            if region == BUFFER and shares[i] >= MUTABLE_LIMB_WEIGHT),
        "allowance_examples": [
            {"limb_weight": w,
             "region": classify_region(w, True),
             "allowed_mm": allowed_displacement_mm(classify_region(w, True), w)}
            for w in (0.0, 0.01, 0.02, 0.25, 0.5, 0.75, 0.97, 0.98, 1.0)],
        "nothing_is_written_to_the_subject": True,
    }
    return out, regions, shares


def _freeze_job(args):                            # pragma: no cover
    _open(args.before)
    mesh_a, _ = _body_mesh()
    before = capture_mesh(mesh_a)
    regions, shares, _totals, _inside = _classify(mesh_a)
    ident_a = _identity_record()

    _open(args.after)
    mesh_b, _ = _body_mesh()
    after = capture_mesh(mesh_b)
    ident_b = _identity_record()

    result = verify_freeze(before, after, regions, shares)
    document = contract_document(args.label, _sha256(args.before))
    return {
        "schema": SCHEMA,
        "job": "freeze",
        "before": str(args.before),
        "before_sha256": _sha256(args.before),
        "after": str(args.after),
        "after_sha256": _sha256(args.after),
        "same_file": _sha256(args.before) == _sha256(args.after),
        "contract_digest": contract_digest(document),
        "identity_before": {"ok": ident_a["ok"],
                            "digests": ident_a["digests"]},
        "identity_after": {"ok": ident_b["ok"],
                           "digests": ident_b["digests"]},
        "shape_keys_captured": before["shape_key_count"],
        "shape_key_deltas_captured": before["shape_key_deltas"],
        "result": result,
        "exit_code_is_not_the_verdict": True,
    }


class RegionContractError(RuntimeError):
    """The contract could not be applied to this subject."""


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser(description="region contract / freeze / root")
    ap.add_argument("--job", required=True,
                    choices=("contract", "freeze", "shoulder-root"))
    ap.add_argument("--src", type=Path, default=None)
    ap.add_argument("--before", type=Path, default=None)
    ap.add_argument("--after", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--stature-mm", type=float, default=None)
    ap.add_argument("--expect-sha256", default=None)
    args = ap.parse_args(_probe_argv(argv))
    if bpy is None:
        raise RegionContractError("this job needs Blender")

    if args.job == "shoulder-root":
        out = _shoulder_root_job(args)
    elif args.job == "contract":
        out, _regions, _shares = _contract_job(args)
    else:
        out = _freeze_job(args)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True),
                        encoding="utf-8")
    print("REGION_CONTRACT_WROTE " + str(args.out))
    if args.job == "shoulder-root":
        print("SHOULDER_ROOT_VERDICT " + out["verdict"]["verdict"])
    elif args.job == "freeze":
        print("FREEZE_VERDICT " + out["result"]["verdict"])
    else:
        print("CONTRACT_DIGEST " + out["contract_digest"])
    return 0


def _probe_argv(argv):                            # pragma: no cover
    if argv is not None:
        return list(argv)
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1:]
    return sys.argv[1:]


def _run():                                       # pragma: no cover
    """Exit with a status Blender cannot swallow.

    MEASURED on this pin: `blender --background --python X` exits 0 when
    X raises an uncaught exception, and `tools/af/runner.py` faithfully
    recorded `exit_code: 0, outcome: PASSED` for a sibling probe that
    crashed and wrote nothing. Blender's exit code is not a report on
    the script. `os._exit` writes the status past that.
    """
    import os
    import traceback

    try:
        code = main()
    except BaseException:                         # noqa: BLE001
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(2)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(code or 0))


if __name__ == "__main__":                        # pragma: no cover
    _run()
