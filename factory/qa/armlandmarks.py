"""The six arm landmarks, DERIVED from a centreline probe -- a producer.

`docs/r14/evidence/z28-arm-divergence/source-arm-landmarks.json` feeds the
elbow joint correction and had no producer at all (FINDINGS section 12:
"no schema, no producer, no inputs block, no subject hash"); its centres
were later shown to be bit-identical to stations of the provenanced
`source-arm-centreline.json` (section 13.1). This is the picking rule
those centres were PICKED from; the historical picks themselves follow
no single rule (tested: 0 of 12 reproduce under any minima/maxima rule; the
waists sit 0-6 mm from this rule's), so this states its rule instead of
imitating them, and a new candidate's landmarks come from its own
centreline probe instead of from a hand-edited file (Replay R1,
2026-09-26):

  * the three WAISTS are the probe's own radius minima strictly inside the
    arm (END_MARGIN_MM from either end of the chord), taken in order:
    proximal, elbow, wrist -- exactly three, or it refuses;
  * each BELLY is the maximum smoothed equivalent radius between two
    consecutive waists; the DELTOID PEAK is the maximum before the
    proximal waist;
  * each landmark's `half_mm_band` is the contiguous run of stations whose
    smoothed radius stays within 0.5 mm of that extreme.

    python -m factory.qa.armlandmarks <centreline.json> --out <landmarks.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SCHEMA = "af-arm-landmarks/1"
BAND_MM = 0.5
#: A minimum within this distance of either end of the UpperArm->Hand chord is
#: the torso or the hand meeting the arm, not a waist of the arm: on the source
#: the Right carries one at along 10 mm with a 22 mm prominence (armpit contact).
END_MARGIN_MM = 30.0
ORDER = ("deltoid_peak", "proximal_waist", "upper_arm_belly", "elbow_waist",
         "forearm_belly", "wrist_waist")


class LandmarkError(ValueError):
    """The centreline cannot yield the six landmarks honestly."""


def _radius(row):
    return float(row["equivalent_radius_smoothed_mm"])


def _band(stations, k, extreme):
    """Contiguous stations around index k within BAND_MM of `extreme`."""
    lo = hi = k
    while lo - 1 >= 0 and abs(_radius(stations[lo - 1]) - extreme) <= BAND_MM:
        lo -= 1
    while hi + 1 < len(stations) and abs(_radius(stations[hi + 1]) - extreme) <= BAND_MM:
        hi += 1
    return [float(stations[lo]["along_mm"]), float(stations[hi]["along_mm"])]


def _row(stations, k):
    s = stations[k]
    return {"along_mm": float(s["along_mm"]), "arc_mm": float(s["arc_mm"]),
            "centre_mm": [float(x) for x in s["centre_mm"]],
            "eq_radius_mm": _radius(s),
            "half_mm_band": _band(stations, k, _radius(s))}


def side_landmarks(side: dict) -> dict:
    stations = sorted(side["stations"], key=lambda r: r["along_mm"])
    along = [float(s["along_mm"]) for s in stations]
    chord = float(side["axis"]["chord_mm"])
    minima = sorted(float(m["along_mm"]) for m in side.get("minima") or []
                    if END_MARGIN_MM <= float(m["along_mm"]) <= chord - END_MARGIN_MM)
    if len(minima) != 3:
        raise LandmarkError("the centreline carries %d radius minima strictly inside the arm "
                            "(%.0f mm from either end); exactly three waists (proximal, elbow, "
                            "wrist) are required and none is guessed: %s"
                            % (len(minima), END_MARGIN_MM, minima))
    waists = [along.index(a) for a in minima[:3]]
    start = next(i for i, a in enumerate(along) if a >= 0.0)

    def argmax(lo, hi):
        return max(range(lo, hi), key=lambda i: _radius(stations[i]))

    picks = {"deltoid_peak": argmax(start, waists[0]),
             "proximal_waist": waists[0],
             "upper_arm_belly": argmax(waists[0] + 1, waists[1]),
             "elbow_waist": waists[1],
             "forearm_belly": argmax(waists[1] + 1, waists[2]),
             "wrist_waist": waists[2]}
    out = {name: _row(stations, picks[name]) for name in ORDER}
    order = [out[n]["along_mm"] for n in ORDER]
    if order != sorted(order):
        raise LandmarkError("the landmarks are not in anatomical order along the arm: %s"
                            % dict(zip(ORDER, order)))
    return out


def produce(centreline_path) -> dict:
    path = Path(centreline_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    out = {side: side_landmarks(doc["sides"][side]) for side in ("Left", "Right")}
    out["_provenance"] = {
        "schema": SCHEMA, "producer": "factory/qa/armlandmarks.py",
        "centreline": {"path": path.as_posix(),
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
        "candidate": doc.get("candidate"),
        "used_by_the_elbow_correction": ["elbow_waist", "proximal_waist", "forearm_belly",
                                         "wrist_waist"],
        "deltoid_peak_note": ("the maximum before the proximal waist; on this body it sits at the "
                              "chord start, where the shoulder meets the arm, and nothing in the "
                              "elbow correction reads it"),
        "rule": ("waists = the probe's radius minima inside the arm; bellies = the maximum "
                 "between consecutive waists; deltoid peak = the maximum before the proximal "
                 "waist; half_mm_band = contiguous stations within %.1f mm" % BAND_MM),
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("centreline")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        doc = produce(a.centreline)
    except LandmarkError as exc:
        print("REFUSED: %s" % exc, file=sys.stderr)
        return 1
    Path(a.out).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({s: {k: v["along_mm"] for k, v in doc[s].items()} for s in ("Left", "Right")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
