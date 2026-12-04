"""Limb section facts, assembled from the census documents the drivers write.

WHAT THIS IS. `factory.limbs.sections` measures rings; the Blender
drivers (`limb_section_census.py`, `unity_pose_replay --census`) write
what it measured; this module reads those documents back and reduces
them to the handful of numbers a gate can address as `limbs.<key>`.
It is the witness, not the judge: nothing here compares a number to a
limit, and every reduction names the station, pose and side it came
from so a reader can go back to the ring.

WHAT EACH FACT SEES (the defect it exists to detect):

  <segment>.rest_area_ratio_vs_source_min
  <segment>.rest_depth_ratio_vs_source_min
        -- the smallest candidate/source ratio over the stations where
           BOTH censuses are VALID. Construction loss: a palm that
           transferred thinner than its approved source, a forearm
           whose wrist end is flatter than the body it was cut from.
  <segment>.rest_valid_station_fraction
        -- how much of the segment the instrument could section at all.
           An instrument that could not cut a station is not evidence
           about it, and a gate must be able to see how much it did not
           see.
  <segment>.posed_area_ratio_vs_rest_min
        -- the smallest posed/rest area ratio over every pose in a
           replay, over the stations the posed census marks VALID.
           Collapse under motion: a forearm crushed at the runtime's
           neutral, a palm that loses a quarter of its section in a
           fist.
  <segment>.posed_invalid_station_fraction_max
        -- the worst pose's fraction of stations the posed census could
           not section. A pose that turns a ring into two rings or an
           open chain is a self-intersection the ratio cannot report.
  elbow_crease_area_ratio_max
        -- the largest posed/rest area ratio at the two stations either
           side of the elbow (the distal-most station of the proximal
           segment, the proximal-most station of the distal segment),
           in the poses that bend the elbow. Bunching: a single hinge
           with no support piles the surface up beside a crease whose
           own stations are INVALID.
  helper_driven
        -- from the runtime reading: True when a helper was exercised
           and moved, False when the reader's HELPER_UNDRIVEN detector
           fired. A helper that exists and does nothing.
  runtime_control_max_disagreement_mm / runtime_control_tolerance_mm
        -- the runtime skin's worst departure from the linear-blend
           control, beside the reading's own declared noise floor. A
           runtime that does not do what the solver said it would.

SIDES ARE REPORTED SEPARATELY AND COMBINED. `limbs.sides.<side>.<...>`
carries each side; `limbs.<segment>.<fact>` is the WORST of the sides
(min of a `*_min`, max of a `*_max`) and is the key a gate reads. A
side that could not produce the fact leaves the combined key absent:
one arm's number is not both arms' number.

ABSENT IS ABSENT. A fact whose input is missing, refused, INVALID or
the wrong shape is left OUT of the dict -- never 0, never 1 -- and the
reason is written under `provenance.limbs.absent[<key>]`. The gate then
reports UNMEASURED, which is not PASS (`factory.motion.gates`). The
pattern is `factory.motion.rigpose_facts`, and the reason is the same:
a zero that nobody measured reads as a measurement.

Pure Python over the JSON the drivers write; nothing here opens a
file, a mesh or a runtime.
"""
from __future__ import annotations

from . import runtime as runtime_mod
from . import sections

#: The facts document this module emits (a section of `facts.json`).
SCHEMA = "af-limb-gate-facts/1"
#: What `limb_section_census.py` writes.
CENSUS_SCHEMA = "af-limb-section-census/1"
#: What `factory.motion.runtimemesh.compare` writes.
COMPARISON_SCHEMA = "af-runtime-surface-comparison/1"

#: The section (top-level key) the facts live under, and the dotted
#: prefix a gate addresses them by.
SECTION = "limbs"

#: The limb segments a census names, proximal to distal.
SEGMENTS = ("upper_arm", "forearm", "hand")
#: The two segments the elbow sits between.
ELBOW_NEIGHBOURS = ("upper_arm", "forearm")
#: A pose is an elbow pose when its label carries this.
ELBOW_POSE_MARKER = "elbow"
#: The replay label of the base the posed ratios are taken against.
REST_LABEL = "rest"

REST_FACTS = ("rest_area_ratio_vs_source_min",
              "rest_depth_ratio_vs_source_min",
              "rest_valid_station_fraction")
POSED_FACTS = ("posed_area_ratio_vs_rest_min",
               "posed_invalid_station_fraction_max")
#: How each per-segment fact combines across sides: the worst side.
COMBINE = {"rest_area_ratio_vs_source_min": min,
           "rest_depth_ratio_vs_source_min": min,
           "rest_valid_station_fraction": min,
           "posed_area_ratio_vs_rest_min": min,
           "posed_invalid_station_fraction_max": max}
#: Cross-segment facts, likewise.
ELBOW_FACT = "elbow_crease_area_ratio_max"
VALID_FACT = "section_valid_fraction_min"
HELPER_FACT = "helper_driven"
DISAGREEMENT_FACT = "runtime_control_max_disagreement_mm"
TOLERANCE_FACT = "runtime_control_tolerance_mm"


class LimbFactsError(ValueError):
    """A document is not the shape it claims. Raised for a structural
    fault a reader cannot read around; an absent measurement is not an
    error, it is an absence with a reason."""


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _censuses(report, what: str) -> dict:
    """`{side: {segment: census_json}}` out of a census report."""
    if not isinstance(report, dict):
        raise LimbFactsError(f"{what}: not a JSON object")
    block = report.get("censuses")
    if not isinstance(block, dict):
        raise LimbFactsError(f"{what}: no `censuses` block; is it a "
                             f"{CENSUS_SCHEMA} document?")
    out = {}
    for side, segs in block.items():
        if not isinstance(segs, dict):
            raise LimbFactsError(f"{what}: censuses[{side!r}] is not an object")
        out[str(side)] = {str(k): v for k, v in segs.items()}
    return out


def _valid_fraction(census_json) -> tuple:
    """(fraction, valid, total) counted from the stations' own status,
    not from the summary counts beside them."""
    stations = (census_json or {}).get("stations")
    if not isinstance(stations, list) or not stations:
        return None, 0, 0
    total = len(stations)
    valid = sum(1 for s in stations if (s or {}).get("status") == sections.VALID)
    return valid / total, valid, total


# --------------------------------------------------------------------------
# rest facts
# --------------------------------------------------------------------------

def rest_facts(rest_census, source_census=None) -> dict:
    """Per side, per segment: the rest form against its approved source.

    Ratios are formed here with `sections.ratios` from the two recorded
    censuses (same segment, same units, same stations, both VALID at a
    station), never read from a summary. A pair that cannot be ratioed
    -- different stations, different units, a segment one census does
    not carry -- leaves the fact absent with the `SectionError` text as
    the reason.
    """
    rest = _censuses(rest_census, "rest census")
    source = _censuses(source_census, "source census") if source_census is not None else None
    sides, absent, detail = {}, {}, {}
    for side, segs in rest.items():
        sides[side] = {}
        for seg, cj in segs.items():
            row = {}
            frac, valid, total = _valid_fraction(cj)
            if frac is None:
                absent[f"sides.{side}.{seg}.rest_valid_station_fraction"] = (
                    "the rest census carries no stations for this segment")
            else:
                row["rest_valid_station_fraction"] = frac
                detail[f"{side}.{seg}.rest_valid_stations"] = {"valid": valid, "total": total}
            if source is None:
                why = "no source census was supplied"
                absent[f"sides.{side}.{seg}.rest_area_ratio_vs_source_min"] = why
                absent[f"sides.{side}.{seg}.rest_depth_ratio_vs_source_min"] = why
            else:
                sj = (source.get(side) or {}).get(seg)
                if sj is None:
                    why = f"the source census has no {side}/{seg}"
                    absent[f"sides.{side}.{seg}.rest_area_ratio_vs_source_min"] = why
                    absent[f"sides.{side}.{seg}.rest_depth_ratio_vs_source_min"] = why
                else:
                    try:
                        cand, src = (sections.Census.from_json(cj),
                                     sections.Census.from_json(sj))
                        # THE SCALE THE TWO WERE CUT AT, beside the ratio.
                        # `ratios` checks units and stations, not that the
                        # two frames span the same limb: a source census
                        # cut at its own file's scale (a hand GLB at a
                        # sixth of the candidate's size) ratios to 0.02
                        # in "mm" with nothing else to say so. The frame
                        # length ratio is a fact a reader can see it by;
                        # nothing here judges it.
                        if src.frame.length > 0:
                            detail[f"{side}.{seg}.frame_length_ratio_candidate_over_source"] = (
                                cand.frame.length / src.frame.length)
                        rows = sections.ratios(cand, src)
                    except (sections.SectionError, KeyError, TypeError, ValueError) as exc:
                        why = f"the rest and source censuses cannot be ratioed: {exc}"
                        absent[f"sides.{side}.{seg}.rest_area_ratio_vs_source_min"] = why
                        absent[f"sides.{side}.{seg}.rest_depth_ratio_vs_source_min"] = why
                        rows = ()
                    for field, key in (("area", "rest_area_ratio_vs_source_min"),
                                       ("depth", "rest_depth_ratio_vs_source_min")):
                        best = None
                        for r in rows:
                            v = r.ratios.get(field) if r.comparable else None
                            if v is None:
                                continue
                            if best is None or v < best[0]:
                                best = (float(v), r.fraction)
                        if best is None:
                            if rows:
                                absent[f"sides.{side}.{seg}.{key}"] = (
                                    "no station is VALID on both the rest and the source "
                                    "census, so no ratio exists")
                            continue
                        row[key] = best[0]
                        detail[f"{side}.{seg}.{key}"] = {
                            "at_station": best[1],
                            "comparable_stations": sum(1 for r in rows if r.comparable),
                            "stations": len(rows)}
            sides[side][seg] = row
    return {"sides": sides, "absent": absent, "detail": detail}


# --------------------------------------------------------------------------
# posed facts
# --------------------------------------------------------------------------

def _pose_sections(entry) -> dict:
    """`{side: {segment: row}}` of one replay pose entry."""
    out = {}
    for side, sd in ((entry or {}).get("sides") or {}).items():
        secs = (sd or {}).get("sections")
        if isinstance(secs, dict):
            out[str(side)] = secs
    return out


def posed_facts(posed_replay) -> dict:
    """Per side, per segment, over every pose of a replay: the posed
    minima, the worst invalid fraction, and the elbow-crease maximum.

    The label `rest` is the base the driver ratioed against and is not a
    pose; every other label is. A station the posed census marks
    INVALID contributes nothing to a minimum -- an invalid station is
    not a small ring, it is no ring -- and is counted in the invalid
    fraction instead, which is the fact that sees it.
    """
    if not isinstance(posed_replay, dict) or not isinstance(posed_replay.get("poses"), dict):
        raise LimbFactsError("posed replay: no `poses` object")
    poses = posed_replay["poses"]
    labels = [str(k) for k in poses if k != REST_LABEL]
    mins: dict = {}        # (side, seg) -> (value, pose, station)
    inval: dict = {}       # (side, seg) -> (fraction, pose)
    seen: dict = {}        # (side, seg) -> poses that carried a census
    refused: dict = {}
    elbow: dict = {}       # side -> (value, pose, seg, station)
    elbow_seen: dict = {}  # side -> [(pose, seg, station, comparable)]
    for label in labels:
        entry = poses[label]
        if not isinstance(entry, dict) or "error" in entry:
            refused[label] = (entry or {}).get("error", "not an object")
            continue
        is_elbow = ELBOW_POSE_MARKER in label.lower()
        for side, secs in _pose_sections(entry).items():
            for seg, row in secs.items():
                if not isinstance(row, dict) or "refused" in row:
                    refused[f"{label}/{side}/{seg}"] = (row or {}).get("refused", "not an object")
                    continue
                key = (side, seg)
                seen.setdefault(key, []).append(label)
                frac, valid, total = _valid_fraction(row.get("census"))
                if frac is not None:
                    bad = 1.0 - frac
                    if key not in inval or bad > inval[key][0]:
                        inval[key] = (bad, label)
                rows = row.get("ratios_vs_rest")
                if not isinstance(rows, list):
                    continue
                comparable = [r for r in rows
                              if isinstance(r, dict) and r.get("comparable")
                              and _number((r.get("ratios") or {}).get("area"))]
                for r in comparable:
                    v = float(r["ratios"]["area"])
                    if key not in mins or v < mins[key][0]:
                        mins[key] = (v, label, float(r["fraction"]))
                if is_elbow and seg in ELBOW_NEIGHBOURS and rows:
                    # the station adjoining the elbow: the last station of
                    # the proximal segment, the first of the distal one
                    ordered = sorted((r for r in rows if isinstance(r, dict)
                                      and _number(r.get("fraction"))),
                                     key=lambda r: float(r["fraction"]))
                    if not ordered:
                        continue
                    pick = ordered[-1] if seg == ELBOW_NEIGHBOURS[0] else ordered[0]
                    ok = bool(pick.get("comparable")) and _number(
                        (pick.get("ratios") or {}).get("area"))
                    elbow_seen.setdefault(side, []).append(
                        {"pose": label, "segment": seg, "station": float(pick["fraction"]),
                         "comparable": ok,
                         "reasons": list(pick.get("reasons") or [])})
                    if ok:
                        v = float(pick["ratios"]["area"])
                        if side not in elbow or v > elbow[side][0]:
                            elbow[side] = (v, label, seg, float(pick["fraction"]))

    sides: dict = {}
    absent: dict = {}
    detail: dict = {"poses_read": labels, "rest_label": REST_LABEL,
                    "elbow_poses": [l for l in labels if ELBOW_POSE_MARKER in l.lower()],
                    "refused": refused}
    for (side, seg), poses_seen in seen.items():
        row = sides.setdefault(side, {}).setdefault(seg, {})
        if (side, seg) in mins:
            v, pose, st = mins[(side, seg)]
            row["posed_area_ratio_vs_rest_min"] = v
            detail[f"{side}.{seg}.posed_area_ratio_vs_rest_min"] = {
                "at_pose": pose, "at_station": st, "poses": poses_seen}
        else:
            absent[f"sides.{side}.{seg}.posed_area_ratio_vs_rest_min"] = (
                "no pose carries a comparable (VALID on posed and rest) station "
                "with an area ratio for this segment")
        if (side, seg) in inval:
            bad, pose = inval[(side, seg)]
            row["posed_invalid_station_fraction_max"] = bad
            detail[f"{side}.{seg}.posed_invalid_station_fraction_max"] = {"at_pose": pose}
        else:
            absent[f"sides.{side}.{seg}.posed_invalid_station_fraction_max"] = (
                "no pose carries a census with stations for this segment")
    all_sides = sorted({s for s, _ in seen} | set(elbow_seen))
    for side in all_sides:
        if side in elbow:
            v, pose, seg, st = elbow[side]
            sides.setdefault(side, {})[ELBOW_FACT] = v
            detail[f"{side}.{ELBOW_FACT}"] = {"at_pose": pose, "segment": seg,
                                              "at_station": st,
                                              "stations_read": elbow_seen.get(side, [])}
        elif not detail["elbow_poses"]:
            absent[f"sides.{side}.{ELBOW_FACT}"] = (
                f"the replay has no pose whose label contains {ELBOW_POSE_MARKER!r}")
        else:
            absent[f"sides.{side}.{ELBOW_FACT}"] = (
                "in every elbow pose the stations either side of the elbow are "
                "not comparable: " + str(elbow_seen.get(side, [])))
    if not seen and not elbow_seen:
        absent[f"{ELBOW_FACT}"] = "the replay carries no posed section census"
    return {"sides": sides, "absent": absent, "detail": detail}


# --------------------------------------------------------------------------
# runtime facts
# --------------------------------------------------------------------------

def runtime_facts(reading) -> dict:
    """`helper_driven` and the runtime-vs-control figures, or their absence.

    Two readings are understood. A raw `af-runtime-surface-dump/1` is
    verified here with `factory.limbs.runtime`; an
    `af-runtime-surface-comparison/1` (`factory.motion.runtimemesh`)
    carries a disagreement figure and no helper record. Anything else,
    and any reading the verifier marks INVALID for a reason other than
    an undriven helper, produces NO figure: an INVALID reading is not
    a small number, and the runtime figure is never filled from a
    reading whose hash chain, poses or blend shapes are wrong.
    """
    facts: dict = {}
    absent: dict = {}
    detail: dict = {}
    if reading is None:
        why = "no runtime reading was supplied"
        absent[HELPER_FACT] = why
        absent[DISAGREEMENT_FACT] = why
        absent[TOLERANCE_FACT] = why
        return {"facts": facts, "absent": absent, "detail": detail}
    schema = reading.get("schema") if isinstance(reading, dict) else None
    detail["schema"] = schema
    if schema == runtime_mod.SCHEMA:
        try:
            dump = runtime_mod.read_dump(reading)
            verdict = runtime_mod.verify(reading)
        except runtime_mod.DumpError as exc:
            why = f"the runtime dump cannot be read: {exc}"
            absent[HELPER_FACT] = why
            absent[DISAGREEMENT_FACT] = why
            absent[TOLERANCE_FACT] = why
            return {"facts": facts, "absent": absent, "detail": detail}
        findings = sorted({f.detector for f in verdict.findings})
        detail["status"] = verdict.status
        detail["findings"] = findings
        detail["poses_read"] = verdict.poses_read
        if verdict.status == runtime_mod.PASS:
            exercised = [{"pose": p["sweep"], "helper": h["name"],
                          "rotation_deg_vs_rest": h["rotation_deg_vs_rest"],
                          "source_rotation_deg": h["source_rotation_deg"]}
                         for p in dump["poses"] for h in p["helpers"]
                         if h["source_rotation_deg"] > runtime_mod.HELPER_SOURCE_DEG]
            detail["helpers_exercised"] = exercised
            if exercised:
                facts[HELPER_FACT] = True
            else:
                absent[HELPER_FACT] = (
                    "no pose rotated a helper's source bone past "
                    f"{runtime_mod.HELPER_SOURCE_DEG} degrees, so whether the helpers "
                    "drive was never exercised; a reading that tested nothing "
                    "proves nothing")
            if dump["units"] != "mm":
                absent[DISAGREEMENT_FACT] = absent[TOLERANCE_FACT] = (
                    f"the dump's units are {dump['units']!r}, and this fact is named in mm")
            elif not verdict.max_disagreement_by_pose:
                absent[DISAGREEMENT_FACT] = absent[TOLERANCE_FACT] = (
                    "the reading carries no per-pose disagreement")
            else:
                worst_pose = max(verdict.max_disagreement_by_pose,
                                 key=lambda k: verdict.max_disagreement_by_pose[k])
                facts[DISAGREEMENT_FACT] = float(verdict.max_disagreement_by_pose[worst_pose])
                facts[TOLERANCE_FACT] = float(dump["tolerance"])
                detail["disagreement"] = {
                    "at_pose": worst_pose,
                    "by_pose": dict(verdict.max_disagreement_by_pose),
                    "explained_by_mechanism": [f.to_json() for f in verdict.explained_disagreements]}
        elif findings == [runtime_mod.HELPER_UNDRIVEN]:
            # The finding IS the measurement: the helper was exercised and
            # did not move. Nothing else about the reading is filed.
            facts[HELPER_FACT] = False
            detail["undriven"] = [f.to_json() for f in verdict.findings]
            why = ("the reading is INVALID (HELPER_UNDRIVEN); no runtime figure is "
                   "filed from an INVALID reading")
            absent[DISAGREEMENT_FACT] = why
            absent[TOLERANCE_FACT] = why
        else:
            why = f"the reading is INVALID: {findings}; INVALID is never a number"
            absent[HELPER_FACT] = why
            absent[DISAGREEMENT_FACT] = why
            absent[TOLERANCE_FACT] = why
    elif schema == COMPARISON_SCHEMA:
        absent[HELPER_FACT] = "a runtime-surface comparison carries no helper record"
        frames = reading.get("frames") or {}
        not_found = sorted(path for path, f in frames.items()
                           if (f or {}).get("status") != "FOUND")
        worst = reading.get("worst_runtime_vs_control_mm")
        if not frames:
            absent[DISAGREEMENT_FACT] = "the comparison fitted no renderer frame"
        elif not_found:
            absent[DISAGREEMENT_FACT] = (
                f"no bake frame was found at rest for {not_found}; a figure through "
                "an unfound frame is not a measurement")
        elif not _number(worst):
            absent[DISAGREEMENT_FACT] = "the comparison carries no worst figure"
        else:
            facts[DISAGREEMENT_FACT] = float(worst)
            detail["disagreement"] = {"frames": {p: f.get("frame") for p, f in frames.items()}}
        absent[TOLERANCE_FACT] = ("a runtime-surface comparison declares a frame-fit "
                                  "tolerance, not a runtime noise floor; nothing here "
                                  "judges the figure (runtimemesh.compare)")
    else:
        why = f"unrecognised runtime reading schema {schema!r}"
        absent[HELPER_FACT] = why
        absent[DISAGREEMENT_FACT] = why
        absent[TOLERANCE_FACT] = why
    return {"facts": facts, "absent": absent, "detail": detail}


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------

def _combine(sides: dict, key: str, reducer, absent: dict, where: str):
    """The worst of every side, or absent when any side lacks the fact.

    `sides` maps EVERY censused side to its row for the segment, or to
    None where that side carries no such segment: a side with no census
    is a missing side, not a side to skip.
    """
    values = {}
    for side in sorted(sides):
        row = sides[side]
        if isinstance(row, dict) and key in row:
            values[side] = row[key]
    if not sides:
        absent[where] = "no side was censused"
        return None, None
    missing = sorted(s for s in sides if s not in values)
    if missing:
        absent[where] = (f"side(s) {missing} carry no {key}; the worst of both sides "
                         "cannot be formed from one side")
        return None, None
    worst_side = reducer(values, key=lambda s: values[s])
    return values[worst_side], worst_side


def facts_from_reports(rest_census, source_census=None, posed_replay=None,
                       runtime_mesh_reading=None) -> dict:
    """Assemble `{"limbs": {...}, "provenance": {"limbs": {...}}}`.

    `rest_census` is required (an `af-limb-section-census/1` of the
    candidate unposed). Each optional input that is not supplied leaves
    its facts absent, with the reason recorded, and never a default.
    """
    rest = rest_facts(rest_census, source_census)
    posed = posed_facts(posed_replay) if posed_replay is not None else None
    runtime = runtime_facts(runtime_mesh_reading)

    absent: dict = {}
    absent.update(rest["absent"])
    sides: dict = {}
    for side, segs in rest["sides"].items():
        for seg, row in segs.items():
            sides.setdefault(side, {}).setdefault(seg, {}).update(row)
    if posed is None:
        why = "no posed replay was supplied"
        for seg in SEGMENTS:
            for key in POSED_FACTS:
                absent[f"{seg}.{key}"] = why
        absent[ELBOW_FACT] = why
    else:
        absent.update(posed["absent"])
        for side, segs in posed["sides"].items():
            for seg, row in segs.items():
                if seg == ELBOW_FACT:
                    sides.setdefault(side, {})[ELBOW_FACT] = row
                else:
                    sides.setdefault(side, {}).setdefault(seg, {}).update(row)

    limbs: dict = {"sides": sides}
    combined_from: dict = {}
    segments = sorted({seg for segs in sides.values() for seg in segs if seg != ELBOW_FACT})
    for seg in segments:
        per_side = {side: segs.get(seg) for side, segs in sides.items()}
        block = {}
        for key, reducer in COMBINE.items():
            if key in POSED_FACTS and posed is None:
                continue
            if key != "rest_valid_station_fraction" and key in REST_FACTS and source_census is None:
                continue
            value, side = _combine(per_side, key, reducer, absent, f"{seg}.{key}")
            if value is not None:
                block[key] = value
                combined_from[f"{seg}.{key}"] = side
        if block:
            limbs[seg] = block
    if posed is not None:
        per_side = {side: segs for side, segs in sides.items()}
        value, side = _combine(per_side, ELBOW_FACT, max, absent, ELBOW_FACT)
        if value is not None:
            limbs[ELBOW_FACT] = value
            combined_from[ELBOW_FACT] = side
    # the least-sectioned segment of the least-sectioned side, at rest
    fractions = {}
    for side, segs in rest["sides"].items():
        for seg, row in segs.items():
            if "rest_valid_station_fraction" in row:
                fractions[f"{side}.{seg}"] = row["rest_valid_station_fraction"]
    expected = [f"{side}.{seg}" for side, segs in rest["sides"].items() for seg in segs]
    if fractions and len(fractions) == len(expected):
        worst = min(fractions, key=lambda k: fractions[k])
        limbs[VALID_FACT] = fractions[worst]
        combined_from[VALID_FACT] = worst
    else:
        absent[VALID_FACT] = ("not every censused segment carries stations: "
                              + str(sorted(set(expected) - set(fractions))))
    limbs.update(runtime["facts"])
    absent.update(runtime["absent"])

    provenance = {
        "schema": SCHEMA,
        "inputs": {
            "rest_census": _describe(rest_census),
            "source_census": _describe(source_census),
            "posed_replay": _describe(posed_replay),
            "runtime_mesh_reading": _describe(runtime_mesh_reading),
        },
        "combined_from": combined_from,
        "combine_rule": ("a *_min fact is the minimum over sides, a *_max fact the "
                         "maximum; a side that lacks the fact leaves the combined "
                         "key absent"),
        "detail": {"rest": rest["detail"],
                   "posed": posed["detail"] if posed is not None else None,
                   "runtime": runtime["detail"]},
        "absent": absent,
        "note": ("limb section facts reduced from the census documents; every "
                 "reduction names its station, pose and side. An absent fact is "
                 "UNMEASURED to the gate, never zero and never one."),
    }
    return {SECTION: limbs, "provenance": {SECTION: provenance}}


def _describe(doc) -> dict | None:
    if doc is None:
        return None
    if not isinstance(doc, dict):
        return {"shape": type(doc).__name__}
    out = {"schema": doc.get("schema")}
    inputs = doc.get("inputs")
    if isinstance(inputs, dict):
        out["inputs"] = {k: (v.get("sha256") if isinstance(v, dict) else v)
                         for k, v in inputs.items()}
    for key in ("units", "stations", "blend", "candidate", "export"):
        if key in doc:
            out[key] = doc[key]
    return out
