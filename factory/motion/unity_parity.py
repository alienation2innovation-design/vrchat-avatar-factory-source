"""Source against Unity: the same sweep, measured on both sides.

WHY THIS IS A SEPARATE COMPARISON FROM PLATFORM PARITY. Platform
parity asks "does the derivative move like the master". This asks
something narrower and earlier: "did the IMPORT preserve what the
source measured". A divergence here is a finding about the import
pipeline -- an importer setting, a bone the humanoid mapper silently
declined, an axis convention -- and NOT a second opinion about the
geometry. Reporting it as a mesh problem would send whoever reads it
to the wrong file.

THREE THINGS ONLY UNITY CAN ANSWER, and the factory has never asked
any of them:

  * WHICH SLOTS THE BUILT AVATAR ACTUALLY MAPPED. The manifest says
    which slots were requested. `AvatarBuilder.BuildHumanAvatar` may
    decline one, and nothing downstream notices: the prefab loads, the
    SDK is happy, and the finger does not move.

  * BONE ORDER. The retargeter reads a skeleton array. Two rigs with
    the same bones in a different order are not the same rig to it,
    and no name-based comparison can see that.

  * WHAT A POSE ACTUALLY DOES. Unity's muscle space is derived from
    the supplied rest pose. The source can compute where a wrist ought
    to go; only Unity can say where it went.

AND ONE THING THAT IS NOT A DIVERGENCE. Unity's all-zero muscle pose
is a RELAXED pose, not a T-pose -- measured across the two rest poses
this rig has had, the neutral tracks the rest at a roughly fixed ~35
degree offset. So every comparison here is made on displacement FROM
REST, never on an absolute endpoint. `RigPose.cs:19-21` records the
correction that established this, and a comparator built on the
un-corrected premise would report a divergence on every correctly
configured avatar.
"""
from __future__ import annotations

#: Default tolerances for a source/Unity comparison. Looser than the
#: platform-parity ones on purpose: an FBX round trip through two
#: different float pipelines and two different up-axes is not expected
#: to agree to the micron, and a tolerance that demanded it would
#: report noise as a finding every run.
DEFAULT_TOLERANCES = {
    "reach_m": {"absolute": 0.002},
    "wrist_travel_m": {"absolute": 0.003},
    "mirror_delta_m": {"absolute": 0.002},
}


def humanoid_sweep_samples(report: dict) -> list:
    """The Unity motion probe's rows, as sweep samples.

    WHAT THIS IS FOR. `unity.humanoid_sweep` is a REQUIRED sweep and
    it had never run, because the bridge verb that measures it was not
    reachable from the CLI -- so every Motion Certificate this factory
    could issue carried "SWEEPS THAT DID NOT RUN: unity.humanoid_sweep"
    and refused, correctly, on evidence that could not be produced.

    THE THREE THINGS ONLY UNITY CAN ANSWER travel with it: which
    Humanoid slots the built Avatar actually mapped, the order the
    retargeter sees the skeleton in, and where a muscle pose actually
    puts a wrist. The source can compute where a wrist OUGHT to go;
    only Unity can say where it went.
    """
    sweep = (report or {}).get("sweep") or {}
    # `poses` is what `MotionProbe.SweepFacts` writes, and it is also
    # the key `compare` already reads on the Unity side. Naming it
    # anything else here produced a sweep with zero samples, which
    # `which_ran` reports as `ran_but_empty` -- a sweep that ran and
    # measured nothing, which is correctly not a pass.
    rows = sweep.get("poses") or []
    samples = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        sample = dict(row)
        sample.setdefault("pose", row.get("sweep") or "unity.rest")
        samples.append(sample)
    return samples


def humanoid_sweep_facts(report: dict) -> dict:
    """The `unity.*` facts a certificate records from the probe.

    Nothing here is a gate the shipped contract requires; it is the
    evidence that the required SWEEP ran, plus the mapping and order
    findings that only exist on this side of the import.
    """
    report = report or {}
    humanoid = report.get("humanoid") or {}
    sweep = report.get("sweep") or {}
    facts = {
        "unity_version": report.get("unity_version"),
        "result": report.get("result"),
        "sweep_checked": sweep.get("checked", True),
    }
    if sweep.get("reason"):
        facts["not_checked_because"] = sweep["reason"]
    for key in ("mapped_slots", "unmapped_slots", "bone_order",
                "is_human", "avatar_valid", "human_bone_count"):
        if humanoid.get(key) is not None:
            facts[key] = humanoid[key]
    return facts


def compare(source: dict, unity: dict, tolerances=None,
            declared_unmapped=()) -> dict:
    """Source-side sweep against the Unity-side sweep.

    Fails closed on every axis: a sweep only one side ran, a slot only
    one side mapped, and a bone order that differs are all findings.
    """
    tolerances = {**DEFAULT_TOLERANCES, **(tolerances or {})}
    rows = []
    findings = []

    mapping = compare_humanoid_mapping(source, unity,
                                       declared_unmapped)
    order = compare_bone_order(source, unity)

    source_poses = {row["sweep"]: row
                    for row in (source.get("poses") or [])}
    unity_poses = {row["sweep"]: row
                   for row in (unity.get("poses") or [])}

    for name in sorted(set(source_poses) | set(unity_poses)):
        left = source_poses.get(name)
        right = unity_poses.get(name)
        if left is None:
            rows.append({"sweep": name, "verdict": "UNITY_ONLY",
                         "why": "Unity measured a pose the source did "
                                "not; there is nothing to compare it "
                                "against"})
            continue
        if right is None:
            rows.append({"sweep": name, "verdict": "SOURCE_ONLY",
                         "why": "the source measured a pose Unity did "
                                "not run; missing evidence is not "
                                "agreement"})
            continue
        for metric, tolerance in sorted(tolerances.items()):
            rows.append(_compare(name, metric, left.get(metric),
                                 right.get(metric), tolerance))

    diverged = [row for row in rows if row["verdict"] == "DIVERGED"]
    one_sided = [row for row in rows
                 if row["verdict"] in ("SOURCE_ONLY", "UNITY_ONLY")]
    if diverged:
        findings.append(
            "the import did not preserve what the source measured on "
            f"{len(diverged)} outcome(s). This is a finding about the "
            f"IMPORT -- an importer setting, an axis convention, or a "
            f"slot the humanoid mapper declined -- and not about the "
            f"mesh.")
    if one_sided:
        findings.append(
            f"{len(one_sided)} sweep(s) ran on only one side, so "
            f"nothing compares them")
    findings.extend(mapping["findings"])
    findings.extend(order["findings"])

    return {
        "schema": "af-source-unity-parity/1",
        "rows": rows,
        "diverged": diverged,
        "one_sided": one_sided,
        "humanoid_mapping": mapping,
        "bone_order": order,
        "findings": findings,
        "parity_holds": not findings,
        "measured_relative_to": (
            "displacement FROM REST on both sides. Unity's all-zero "
            "muscle pose is a RELAXED pose, not a T-pose, and a "
            "comparison of absolute endpoints would report a "
            "divergence on every correctly configured avatar."),
    }


def _compare(sweep, metric, left, right, tolerance):
    row = {"sweep": sweep, "metric": metric,
           "source": left, "unity": right}
    if left is None and right is None:
        row["verdict"] = "NOT_MEASURED"
        row["why"] = "neither side measured this outcome"
        return row
    if left is None or right is None:
        row["verdict"] = "DIVERGED"
        row["why"] = ("only one side measured this outcome; missing "
                      "evidence is not agreement")
        return row
    try:
        delta = abs(float(right) - float(left))
    except (TypeError, ValueError):
        row["verdict"] = "PASS" if left == right else "DIVERGED"
        return row
    allowed = float(tolerance["absolute"])
    row["delta"] = round(delta, 6)
    row["allowed"] = allowed
    row["verdict"] = "PASS" if delta <= allowed else "DIVERGED"
    if row["verdict"] == "DIVERGED":
        row["why"] = (f"{metric} differs by {row['delta']} between "
                      f"the source and Unity, against an allowance of "
                      f"{allowed}")
    return row


def compare_humanoid_mapping(source: dict, unity: dict,
                             declared_unmapped=()) -> dict:
    """Which slots were REQUESTED against which Unity actually mapped.

    A slot that is empty AND declared is design -- Lord Zyvrax's six
    Ring slots are empty on purpose and must never read as a defect. A
    slot that is empty and NOT declared is a bone the importer
    silently declined, and must never read as design.
    """
    requested = set(source.get("humanoid_slots") or ())
    mapped = {row["slot"] for row in (unity.get("mapped") or ())}
    declared = set(declared_unmapped)
    empty = set(unity.get("empty_slots") or ())

    declined = sorted((requested - mapped) - declared)
    undeclared_empty = sorted(
        slot for slot in (empty - declared)
        if slot in requested)
    unexpected = sorted(mapped & declared)

    findings = []
    if declined:
        findings.append(
            f"the manifest requested slots Unity did not map: "
            f"{declined}. The prefab still loads and the SDK is still "
            f"happy; those bones simply will not be driven.")
    if unexpected:
        findings.append(
            f"Unity mapped slots the contract declares INTENTIONALLY "
            f"unmapped: {unexpected}. Either a bone was invented or "
            f"the contract is out of date, and a human decides which.")
    return {"requested": sorted(requested),
            "mapped": sorted(mapped),
            "declared_unmapped": sorted(declared),
            "declined_by_unity": declined,
            "empty_and_undeclared": undeclared_empty,
            "mapped_but_declared_unmapped": unexpected,
            "findings": findings}


def compare_bone_order(source: dict, unity: dict) -> dict:
    """The order, not just the set.

    Unity's retargeter reads a skeleton array. Two rigs with the same
    bones in a different order are not the same rig to it, and this is
    the only comparison that can see it.
    """
    left = [_leaf(name) for name in (source.get("bone_paths") or ())]
    right = [_leaf(name)
             for name in (unity.get("bone_paths_in_order") or ())]
    findings = []
    if not left or not right:
        return {"comparable": False,
                "why": "one side recorded no bone order",
                "findings": ["bone order was recorded on only one "
                             "side, so it was never compared"]}

    missing = [name for name in left if name not in set(right)]
    extra = [name for name in right if name not in set(left)]
    shared_left = [name for name in left if name in set(right)]
    shared_right = [name for name in right if name in set(left)]
    reordered = shared_left != shared_right
    if missing:
        findings.append(
            f"bones the source has and Unity does not: {missing[:8]}")
    if extra:
        findings.append(
            f"bones Unity has and the source does not: {extra[:8]}")
    if reordered:
        first = next((i for i, (a, b) in enumerate(
            zip(shared_left, shared_right)) if a != b), None)
        findings.append(
            f"the shared bones are in a DIFFERENT ORDER, first "
            f"differing at position {first}: source has "
            f"{shared_left[first]!r}, Unity has "
            f"{shared_right[first]!r}. Order is part of the rig's "
            f"identity to the retargeter.")
    return {"comparable": True,
            "source_count": len(left),
            "unity_count": len(right),
            "missing_in_unity": missing,
            "extra_in_unity": extra,
            "same_order": not reordered,
            "findings": findings}


def _leaf(path: str) -> str:
    return str(path).rsplit("/", 1)[-1]
