"""Compare two arm equivalent-radius profiles on one matched grid.

`blender_scripts/qa/source_arm_centreline_probe.py` measures one mesh
and writes an `af-source-arm-centreline` document: per side, an axis
taken from the candidate's armature, and a station profile of the
EQUIVALENT RADIUS `sqrt(area/pi)` along it. This module reads two of
those documents -- conventionally the Meshy source and the shipped
candidate -- and answers two questions that a single profile cannot:

  * does the candidate's own surface carry the same landmarks the
    source does, at the same places; and
  * where does each mesh's visible elbow sit relative to the armature
    elbow that actually deforms it.

WHY THIS IS A MODULE AND NOT A SCRIPT. The comparison has one trap in
it, and it is the kind that returns a confident wrong answer.

THE DETECTOR WINDOW MUST BE DECLARED IN MILLIMETRES. Its predecessor
took a margin in STATIONS. The source was probed at a 2 mm step and
the candidate, being sixteen times coarser a mesh, at 4 mm. The same
`margin = 10` therefore meant +-20 mm on one profile and +-40 mm on
the other. An arm tapers from shoulder to wrist, so a local waist only
survives a window narrow enough not to reach the next thinner thing
downstream: at +-20 mm the candidate's elbow waist is found on both
sides, and at +-40 mm it is found on neither. The candidate's empty
minimum list was very nearly reported as "the shipped arm has no
visible elbow". It has one. The window was wrong.

So every window here is a physical length, converted to stations
against each profile's OWN step, and the two profiles are resampled
onto their common stations before either is smoothed. Two profiles
compared at different resolutions are not compared.

Nothing in this module names a landmark from a proportion, borrows one
from the other side, or mirrors one. Each side is measured on its own
numbers, and left/right agreement is reported afterwards as evidence
about the measurement rather than used as an input to it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

SCHEMA = "af-arm-profile-compare/1"
#: Centreline schemas this module can read. `/2` differs from `/1` only
#: in how the probe DECLARES its own minimum window -- millimetres
#: instead of a station count -- and in the `minima` list that window
#: produces. Neither field is read here: this module resamples the
#: `stations` onto a common grid and runs its own millimetre-windowed
#: detector over them, so a `/1` document and a `/2` document of the
#: same mesh compare identically. The version is still checked, because
#: an unrecognised schema is an unread file, not a compatible one.
CENTRELINE_SCHEMAS = ("af-source-arm-centreline/1",
                      "af-source-arm-centreline/2")
CENTRELINE_SCHEMA = CENTRELINE_SCHEMAS[-1]

#: Detector windows, in millimetres of arc along the limb.
MEDIAN_MM = 12.0
MARGIN_MM = 20.0

#: Stations whose section broke into more than one connected component
#: are not sections of one limb and are dropped rather than repaired.
MAX_COMPONENTS = 1

#: Written explicitly, because Path.write_text() emits CRLF on Windows.
NEWLINE = chr(10)


class ProfileError(ValueError):
    """A profile document cannot answer the question being asked of it."""


def load(path):
    """Read a centreline document, refusing an unrecognised schema."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    schema = doc.get("schema")
    if schema not in CENTRELINE_SCHEMAS:
        raise ProfileError(
            "expected one of %s, found %r in %s"
            % (", ".join(repr(s) for s in CENTRELINE_SCHEMAS), schema, path))
    return doc


def step_mm(doc):
    """The station spacing the document was measured at."""
    settings = doc.get("settings") or {}
    step = settings.get("step_mm")
    if not step:
        raise ProfileError("document declares no step_mm")
    return float(step)


def clean_stations(doc, side):
    """Single-component stations for one side, in along order.

    A station whose slab caught two components is not a cross-section
    of one limb -- near the shoulder the slab clips the torso, and on a
    coarse mesh a ring can shatter -- and no amount of smoothing makes
    it one.
    """
    sides = doc.get("sides") or {}
    if side not in sides:
        raise ProfileError("document has no side %r" % side)
    rows = [row for row in sides[side]["stations"]
            if row.get("components", 1) <= MAX_COMPONENTS]
    return sorted(rows, key=lambda row: row["along_mm"])


def axis(doc, side):
    """The armature axis a side's stations were measured along."""
    sides = doc.get("sides") or {}
    if side not in sides or "axis" not in sides[side]:
        raise ProfileError("document has no axis for side %r" % side)
    return sides[side]["axis"]


def running_median(values, width):
    """A running median of odd `width`, clipped at both ends.

    A median is used rather than a mean because the failure it must
    survive is a single station reading a fold or a stray vertex as a
    radius, and a mean carries a third of such a spike into each
    neighbour.
    """
    if width <= 1:
        return list(values)
    half = width // 2
    out = []
    for index in range(len(values)):
        window = sorted(values[max(0, index - half):index + half + 1])
        out.append(window[len(window) // 2])
    return out


def extrema(alongs, values, margin, sign):
    """Interior extrema, counting a plateau as ONE at its centre.

    `sign` is +1 for minima and -1 for maxima. The plateau rule is not
    a nicety: these values have been through a running median, which
    manufactures plateaus wherever the profile is flat, and a strict
    comparator discards both halves of every tie. On this arm that
    returned an empty list which was briefly read as an absence of
    waists.
    """
    scaled = [sign * value for value in values]
    out = []
    index = margin
    while index < len(scaled) - margin:
        run = index
        while run + 1 < len(scaled) and scaled[run + 1] == scaled[index]:
            run += 1
        if run >= len(scaled) - margin:
            break
        left = min(scaled[max(0, index - margin):index])
        right = min(scaled[run + 1:run + 1 + margin])
        if scaled[index] < left and scaled[index] < right:
            centre = (index + run) // 2
            out.append({
                "along_mm": alongs[centre],
                "equivalent_radius_mm": round(sign * scaled[index], 4),
                "prominence_mm": round(min(left, right) - scaled[index], 4),
                "plateau_stations": run - index + 1,
            })
        index = run + 1
    return out


def _window_stations(length_mm, step, odd):
    """A physical window as a station count on a profile of `step`."""
    count = int(round(length_mm / step))
    if odd:
        count = max(1, count | 1)
    else:
        count = max(1, count)
    return count


def profile(doc, side, along_values=None, median_mm=MEDIAN_MM):
    """One side's smoothed equivalent-radius profile.

    `along_values` restricts the profile to a shared grid so that two
    documents of different step can be compared station for station.
    """
    rows = clean_stations(doc, side)
    if along_values is not None:
        wanted = {round(value, 3) for value in along_values}
        rows = [row for row in rows if round(row["along_mm"], 3) in wanted]
    alongs = [round(row["along_mm"], 3) for row in rows]
    raw = [row["equivalent_radius_mm"] for row in rows]
    step = step_mm(doc) if along_values is None else _grid_step(alongs)
    width = _window_stations(median_mm, step, odd=True)
    return {
        "along_mm": alongs,
        "raw_mm": raw,
        "smoothed_mm": running_median(raw, width),
        "counts": [row["n"] for row in rows],
        "median_stations": width,
        "step_mm": step,
    }


def _grid_step(alongs):
    """The spacing of an already-built grid, refusing an uneven one."""
    if len(alongs) < 2:
        raise ProfileError("a profile of %d stations has no step"
                           % len(alongs))
    gaps = sorted(round(b - a, 3) for a, b in zip(alongs, alongs[1:]))
    return gaps[len(gaps) // 2]


def common_grid(first, second, side):
    """Stations present, single-component, in BOTH documents."""
    a = {round(row["along_mm"], 3) for row in clean_stations(first, side)}
    b = {round(row["along_mm"], 3) for row in clean_stations(second, side)}
    return sorted(a & b)


def landmarks(prof, margin_mm=MARGIN_MM):
    """Minima and maxima of a smoothed profile, window in millimetres."""
    margin = _window_stations(margin_mm, prof["step_mm"], odd=False)
    return {
        "margin_stations": margin,
        "margin_mm": margin_mm,
        "minima": extrema(prof["along_mm"], prof["smoothed_mm"], margin, 1),
        "maxima": extrema(prof["along_mm"], prof["smoothed_mm"], margin, -1),
    }


def elbow_waist(marks, lower_mm, upper_mm, prof=None):
    """The deepest minimum inside a declared search band, or None.

    The band is an argument and never a default, because a band is a
    claim about where an elbow might be and that claim belongs to the
    caller who can defend it.

    When the profile is supplied the waist also carries its own
    `half_mm_band`: the contiguous run of stations around the minimum
    whose smoothed radius sits within half a millimetre of it -- the
    same definition `source-arm-landmarks.json` uses for its bands. On
    a flat-waisted arm the argmin is a coin toss between stations a
    tenth of a millimetre apart (Lord Z's Right forearm is flat to 0.9
    mm from 208 to 244) and the BAND is the measurement; the gate that
    asks whether a joint sits inside the waist reads the band.
    """
    inside = [m for m in marks["minima"]
              if lower_mm <= m["along_mm"] <= upper_mm]
    if not inside:
        return None
    waist = dict(max(inside, key=lambda m: m["prominence_mm"]))
    if prof is not None:
        alongs, smoothed = prof["along_mm"], prof["smoothed_mm"]
        centre = min(range(len(alongs)),
                     key=lambda i: abs(alongs[i] - waist["along_mm"]))
        # WITHIN half a millimetre of the minimum, on both sides of it,
        # and never past the search band: a forearm tapers below its own
        # elbow radius, and a one-sided floor would have walked this band
        # to the wrist (measured: [204, 432] on Lord Z's Right).
        def inside(i):
            return (abs(smoothed[i] - smoothed[centre]) <= 0.5
                    and lower_mm <= alongs[i] <= upper_mm)
        lo = hi = centre
        while lo - 1 >= 0 and inside(lo - 1):
            lo -= 1
        while hi + 1 < len(alongs) and inside(hi + 1):
            hi += 1
        waist["half_mm_band"] = [alongs[lo], alongs[hi]]
        waist["half_mm_band_centre_mm"] = round(0.5 * (alongs[lo] + alongs[hi]), 4)
    return waist


def divergence(first, second, side, along_values=None):
    """Per-station radius difference, second minus first."""
    grid = along_values or common_grid(first, second, side)
    a = profile(first, side, grid)
    b = profile(second, side, grid)
    rows = []
    for along, one, two, n_a, n_b in zip(
            a["along_mm"], a["raw_mm"], b["raw_mm"],
            a["counts"], b["counts"]):
        rows.append({
            "along_mm": along,
            "first_mm": round(one, 4),
            "second_mm": round(two, 4),
            "delta_mm": round(two - one, 4),
            "first_n": n_a,
            "second_n": n_b,
        })
    return rows


def summarise(rows, lower_mm, upper_mm):
    """Percentiles of the divergence inside a declared band."""
    deltas = sorted(row["delta_mm"] for row in rows
                    if lower_mm <= row["along_mm"] <= upper_mm)
    if not deltas:
        return None

    def at(fraction):
        return deltas[min(len(deltas) - 1,
                          max(0, int(math.floor(fraction * len(deltas)))))]

    return {
        "band_mm": [lower_mm, upper_mm],
        "stations": len(deltas),
        "min_mm": deltas[0],
        "p10_mm": at(0.10),
        "median_mm": at(0.50),
        "p90_mm": at(0.90),
        "max_mm": deltas[-1],
    }
def project_landmarks(first, landmarks_doc, side, ax):
    """The source's own landmarks, carried onto the comparison axis.

    `arm_elbow_agrees_with_source` asks whether the armature's elbow sits
    inside the subject's measured elbow-waist band. The joint stage placed
    it at the SOURCE landmark (1.9M-triangle sculpt, 0.5 mm resolvable);
    a band re-read off the 2,700-triangle candidate's own profile is a
    coin toss between two 4 mm stations and once read 2 mm wide on a
    waist the source measures 22 mm wide (FINDINGS 20). So the landmark's
    centre and the stations that bound its half-millimetre band are
    taken from the source centreline document, moved by the registration
    offset the landmark probe recorded, and projected onto THIS axis.
    """
    offset = (first.get("registration") or {}).get("offset_mm") or [0.0, 0.0, 0.0]
    origin = ax.get("origin_source_mm")
    unit = ax.get("unit")
    if not origin or not unit:
        return None
    rows = (landmarks_doc.get(side) or {})
    stations = {round(row["along_mm"], 3): row for row in (first.get("sides") or {}).get(side, {}).get("stations", [])}

    def along_of(centre_mm):
        p = [centre_mm[i] - offset[i] for i in range(3)]
        return sum((p[i] - origin[i]) * unit[i] for i in range(3))

    out = {}
    for name, row in rows.items():
        if not isinstance(row, dict) or "centre_mm" not in row:
            continue
        rec = {"along_mm": round(along_of(row["centre_mm"]), 4),
               "source_along_mm": row.get("along_mm"), "eq_radius_mm": row.get("eq_radius_mm")}
        band = row.get("half_mm_band")
        if band and len(band) == 2:
            ends = []
            for b in band:
                st = stations.get(round(float(b), 3))
                ends.append(round(along_of(st["centre_mm"]), 4) if st else None)
            if None not in ends:
                lo, hi = sorted(ends)
                rec["half_mm_band"] = [lo, hi]
                rec["half_mm_band_centre_mm"] = round(0.5 * (lo + hi), 4)
                rec["source_half_mm_band"] = list(band)
        out[name] = rec
    return out


def compare(first_path, second_path, sides, elbow_band, median_mm=MEDIAN_MM,
            margin_mm=MARGIN_MM, landmarks_path=None):
    """The whole comparison of two centreline documents, as a document.

    `elbow_band` is required for the same reason `elbow_waist` requires
    one: a search band is a claim about where an elbow might be, and the
    caller is the only party who can defend it.
    """
    first = load(first_path)
    second = load(second_path)
    landmarks_doc = (json.loads(Path(landmarks_path).read_text(encoding="utf-8"))
                     if landmarks_path else None)
    lower, upper = elbow_band
    out = {
        "schema": SCHEMA,
        "producer": "factory/qa/armprofile.py",
        "inputs": {
            "first": {"path": str(first_path),
                      "step_mm": step_mm(first),
                      "subject": (first.get("subject") or {}).get("role")},
            "second": {"path": str(second_path),
                       "step_mm": step_mm(second),
                       "subject": (second.get("subject") or {}).get("role")},
        },
        "windows_mm": {"median": median_mm, "margin": margin_mm,
                       "elbow_band": [lower, upper]},
        "sides": {},
    }
    for side in sides:
        grid = common_grid(first, second, side)
        entry = {"axis": axis(second, side), "stations": len(grid)}
        for key, doc in (("first", first), ("second", second)):
            prof = profile(doc, side, grid, median_mm)
            marks = landmarks(prof, margin_mm)
            entry[key] = {
                "minima": marks["minima"],
                "maxima": marks["maxima"],
                "margin_stations": marks["margin_stations"],
                "median_stations": prof["median_stations"],
                "elbow_waist": elbow_waist(marks, lower, upper, prof),
            }
        if landmarks_doc is not None:
            projected = project_landmarks(first, landmarks_doc, side, entry["axis"])
            if projected:
                entry["first"]["landmarks_projected"] = projected
                out["inputs"]["landmarks"] = str(landmarks_path)
        rows = divergence(first, second, side, grid)
        entry["divergence"] = {
            "arm": summarise(rows, 0.0, 360.0),
            "distal": summarise(rows, 370.0, 1e9),
            "stations": rows,
        }
        out["sides"][side] = entry
    return out


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", required=True,
                        help="a centreline document, conventionally the "
                             "Meshy source")
    parser.add_argument("--second", required=True,
                        help="the other, conventionally the shipped "
                             "candidate; divergence is second minus first")
    parser.add_argument("--sides", default="Left,Right")
    parser.add_argument("--elbow-band", required=True,
                        help="LOWER,UPPER in millimetres along the chord. "
                             "Required: a band is a claim, not a default.")
    parser.add_argument("--median-mm", type=float, default=MEDIAN_MM)
    parser.add_argument("--margin-mm", type=float, default=MARGIN_MM)
    parser.add_argument("--landmarks",
                        help="the source arm landmarks document; its elbow "
                             "band is projected onto the comparison axis "
                             "so the elbow gate reads the band the joint "
                             "was placed from")
    parser.add_argument("--out")
    args = parser.parse_args(argv)

    band = [float(part) for part in args.elbow_band.split(",")]
    if len(band) != 2 or band[0] >= band[1]:
        raise ProfileError("--elbow-band wants LOWER,UPPER with LOWER < "
                           "UPPER, got %r" % args.elbow_band)
    doc = compare(args.first, args.second,
                  [s for s in args.sides.split(",") if s],
                  band, args.median_mm, args.margin_mm, args.landmarks)
    text = json.dumps(doc, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(
            text + NEWLINE, encoding="utf-8", newline=NEWLINE)
        print(json.dumps({"wrote": args.out, "sides": {
            side: {
                "stations": entry["stations"],
                "first_elbow_mm": (entry["first"]["elbow_waist"] or {})
                .get("along_mm"),
                "second_elbow_mm": (entry["second"]["elbow_waist"] or {})
                .get("along_mm"),
                "bone_elbow_mm": entry["axis"].get("bone_elbow_along_mm"),
            } for side, entry in doc["sides"].items()}}, indent=1))
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
