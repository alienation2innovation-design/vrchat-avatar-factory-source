"""Rescore the multi-axis pool with the REAL pad vertices.

`z23-pool-rescore` scored zero of 81,936 rows PASS or FAIL. Not because
the rig failed: `endpoint_surface_gap_mm` is a REQUIRED fact, it is a
minimum over PAIRS of pad vertices, and the `{side}IndexDistal` pad
coordinates did not exist outside Blender. Every row carried
`provenance_incomplete` and `STOP` was the only verdict available.

`docs/r14/evidence/z24-pad-coordinates/pad-coordinates.json` closes that
gap, so this re-runs the same scoring with the real thumb pad as `pads`
and the real index pad as the opposing `surface`.

**IT REUSES `z23`'s HELPERS RATHER THAN REIMPLEMENTING THEM.** The pool
enumeration, the ThumbDistal transforms and the motion construction are
imported from `tests/unit/motion/test_pool_rescore.py`, which is
committed. Importing a test module from a tool is awkward and it is
still the right trade: a second enumeration of the pool that agreed
today and drifted tomorrow is exactly the failure this campaign keeps
finding.

**WHAT CHANGES AND WHAT DOES NOT.** The four trajectory facts are
unchanged by using 51 vertices instead of one point, and that is not a
hope -- the centroid of a rigidly transformed set is the transform of
its centroid, and it was measured identical to every decimal `o4traj`
prints. What the real pads buy is `endpoint_surface_gap_mm`, which is a
pairwise minimum and cannot be recovered from a centroid at all.

**NOTHING HERE IS GATE-ELIGIBLE.** `gate_eligible` is the Lead's to
flip on separation evidence and it remains `false`. Every verdict this
writes is labelled `ADVISORY_NOT_GATE_ELIGIBLE`. No threshold is read
from anywhere but the committed pre-registered file, and none is tuned.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PADS_DOC = (REPO / "docs" / "r14" / "evidence" / "z24-pad-coordinates"
            / "pad-coordinates.json")
THRESHOLDS = REPO / "factory" / "motion" / "data" / "o4_thresholds.json"

#: The signed facts the ruling names, in the order it names them.
SIGNED_KEYS = ("across_palm_progress_mm", "volar_excursion_mm",
               "target_progress_mm")


def _load_helpers():
    """`z23`'s committed pool machinery, imported not rewritten."""
    path = REPO / "tests" / "unit" / "motion" / "test_pool_rescore.py"
    spec = importlib.util.spec_from_file_location("_z23_helpers", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_z23_helpers"] = mod          # dataclasses need this
    spec.loader.exec_module(mod)
    return mod


def real_pads(side: str):
    """The measured thumb pad and index pad, in palm millimetres.

    Both come from the canonical palm frame -- the same one the fixture
    carries -- so no conversion sits between the pads and the pool.
    """
    doc = json.loads(PADS_DOC.read_text(encoding="utf-8"))
    entry = doc["sides"][side]
    if "STOP" in entry:
        raise SystemExit(f"{side}: {entry['STOP']}")
    frame = entry["palm_frame"]
    if abs(frame.get("handedness_F_cross_S_dot_N", 0.0) - 1.0) > 1e-6:
        raise SystemExit(
            f"{side}: the pad document's frame is not right-handed "
            f"({frame.get('handedness_F_cross_S_dot_N')}). Refusing: a "
            "left-handed frame silently mirrors one hand.")

    def points(digit):
        return [(p["F"], p["S"], p["N"])
                for p in entry["digits"][digit]["co_palm_mm"]]

    return points("thumb"), points("index"), doc["subject"]


def pads_argument(points, side: str) -> dict:
    return {"vertices": [{"co": list(p), "weight": 1.0} for p in points],
            "weight_floor": 0.5,
            "bone": f"{side}ThumbDistal",
            "space": "palm_mm",
            "unit": "mm"}


def _pct(part, whole):
    return round(100.0 * part / whole, 4) if whole else None


def rescore_side(helpers, doc, side, thresholds, limit=None):
    from factory.motion import o4traj, cmcfixture as cf

    thumb, index, subject = real_pads(side)
    pads = pads_argument(thumb, side)
    problem = cf.problem_from_fixture(doc, side)
    frame = helpers.palm_frame_document(doc, side)
    target_point = helpers.index_tip_palm(doc, side)
    target = {"point": list(target_point),
              "surface": [list(p) for p in index],
              "space": "palm_mm", "unit": "mm"}

    verdicts: dict[str, int] = {}
    conditions_failed: dict[str, int] = {}
    conditions_stopped: dict[str, int] = {}
    sign_census = {k: {"POSITIVE": 0, "ZERO": 0, "NEGATIVE": 0}
                   for k in SIGNED_KEYS}
    gaps: list[float] = []
    best_gap = None
    all_three_positive = 0
    reached = 0
    t0 = time.time()

    for config in helpers._pool(doc, side):
        reached += 1
        if limit is not None and reached > limit:
            reached -= 1
            break
        transforms = helpers.distal_transforms(problem, config)
        facts = o4traj.sample_opposition_trajectory(
            pads, frame, helpers.path_motion(config, transforms), target,
            samples=helpers.SAMPLES,
            provenance={"candidate": helpers.CANDIDATE_SHA256})
        verdict = o4traj.evaluate(facts, thresholds)

        name = verdict.get("verdict")
        verdicts[name] = verdicts.get(name, 0) + 1
        for key, row in (verdict.get("conditions") or {}).items():
            state = row.get("verdict") if isinstance(row, dict) else row
            if state == o4traj.FAIL:
                conditions_failed[key] = conditions_failed.get(key, 0) + 1
            elif state == o4traj.STOP:
                conditions_stopped[key] = conditions_stopped.get(key, 0) + 1

        positive = 0
        for key in SIGNED_KEYS:
            value = facts.get(key)
            if value is None:
                continue
            bucket = ("POSITIVE" if value > o4traj.ZERO_MM
                      else "NEGATIVE" if value < -o4traj.ZERO_MM
                      else "ZERO")
            sign_census[key][bucket] += 1
            if bucket == "POSITIVE":
                positive += 1
        if positive == len(SIGNED_KEYS):
            all_three_positive += 1

        gap = facts.get("endpoint_surface_gap_mm")
        if gap is not None:
            gaps.append(gap)
            if best_gap is None or gap < best_gap[0]:
                best_gap = (gap, config, facts)

    elapsed = time.time() - t0
    out = {
        "side": side,
        "configurations_scored": reached,
        "seconds": round(elapsed, 3),
        "verdicts": verdicts,
        "conditions_failing": conditions_failed,
        "conditions_stopping": conditions_stopped,
        "sign_census": sign_census,
        "all_three_signs_positive": all_three_positive,
        "all_three_signs_positive_pct": _pct(all_three_positive, reached),
        "pads": {
            "thumb_vertices": len(thumb),
            "index_vertices": len(index),
            "source": str(PADS_DOC.relative_to(REPO)).replace("\\", "/"),
            "subject": subject,
        },
    }
    if gaps:
        gaps_sorted = sorted(gaps)
        out["endpoint_surface_gap_mm"] = {
            "measured_rows": len(gaps),
            "min": round(gaps_sorted[0], 6),
            "p05": round(gaps_sorted[len(gaps_sorted) // 20], 6),
            "median": round(gaps_sorted[len(gaps_sorted) // 2], 6),
            "max": round(gaps_sorted[-1], 6),
            "under_5mm": sum(1 for g in gaps if g <= 5.0),
            "why_it_matters": (
                "this is the fact every row STOPped on before the pad "
                "coordinates existed, and it is the quantity ruling 5's "
                "5 mm has always meant: pad to pad, not bone tail to "
                "bone tail"),
        }
    else:
        out["endpoint_surface_gap_mm"] = {
            "measured_rows": 0,
            "STOP": "no row produced the gap; the pads did not arrive"}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None,
                    help="score only the first N configurations per side "
                         "(smoke test; the record says so)")
    ap.add_argument("--side", choices=("Left", "Right"), action="append")
    args = ap.parse_args(argv)

    helpers = _load_helpers()
    doc = json.loads(helpers.FIXTURE.read_text(encoding="utf-8"))
    thresholds = (json.loads(THRESHOLDS.read_text(encoding="utf-8"))
                  if THRESHOLDS.exists() else None)

    report = {
        "schema": "af-pool-rescore-real-pads/1",
        "what": ("the multi-axis pool scored with the MEASURED thumb and "
                 "index pad vertices, so endpoint_surface_gap_mm is a "
                 "measurement rather than a STOP"),
        "authority": "ADVISORY_NOT_GATE_ELIGIBLE",
        "gate_eligible": bool((thresholds or {}).get("gate_eligible")),
        "thresholds_version": (thresholds or {}).get("version"),
        "producer": "tools/af/pool_rescore_real_pads.py",
        "helpers_from": ("tests/unit/motion/test_pool_rescore.py, "
                         "imported rather than reimplemented"),
        "partial": args.limit is not None,
        "sides": {},
    }
    if report["gate_eligible"]:
        raise SystemExit(
            "the thresholds file claims gate_eligible; this tool writes "
            "advisory records only and will not imply a gate")

    for side in (args.side or ["Left", "Right"]):
        report["sides"][side] = rescore_side(helpers, doc, side,
                                             thresholds, args.limit)
        row = report["sides"][side]
        sys.stderr.write(
            f"{side}: {row['configurations_scored']} rows in "
            f"{row['seconds']}s -> {row['verdicts']}\n")
        sys.stderr.flush()

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
