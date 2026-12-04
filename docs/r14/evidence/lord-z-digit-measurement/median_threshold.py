"""What a running median of the SOURCE perimeter profile accepts, and where
the gap between noise and crease actually sits.

Reads `source-threshold.json` -- the 240-station perimeter tables swept on
the 1.93 M triangle hand4-a source -- and runs the SHIPPED instrument's own
`_running_median` / `minima_with_prominence` / `_collapse_plateaus` over
them at a range of widths, with the prominence floor set to ZERO so that
every candidate is reported and the floor can be chosen from the data
instead of assumed.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))

from factory.handmap import landmark_record as lr   # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
GUARD = lr.PROFILE_GUARD
WIDTHS = (1, 3, 5, 7, 9, 11)
#: a crease this far along the tube or further is DISTAL of every joint a
#: finger carries; on these digits the nail begins at t ~ 0.75.
DISTAL_T = 0.72


def candidates(perims, valid, width):
    series = perims if width == 1 else lr._running_median(perims, width)
    rows = [(i, v, p) for i, v, p in lr.minima_with_prominence(series)
            if GUARD <= i < valid - GUARD]
    if width > 1:
        rows = lr._collapse_plateaus(rows, series)
    return rows


def main():
    src = json.loads((HERE / "source-threshold.json").read_text())
    stations = src["subject"]["stations"]
    out = {"subject": src["subject"], "guard": GUARD, "widths": {},
           "distal_t": DISTAL_T}

    for width in WIDTHS:
        per_digit = {}
        for digit, row in sorted(src["digits"].items()):
            source = row["source"]
            valid = source["valid_stations"]
            perims = [p for p in source["perimeter_mm"][:valid]]
            rows = candidates(perims, valid, width)
            per_digit[digit] = [
                {"station_index": i, "t": (i + 0.5) / stations,
                 "perimeter_mm": v, "prominence_mm": p}
                for i, v, p in rows]
        out["widths"][str(width)] = per_digit

    # the gap, read at each width: the deepest candidate that sits DISTAL of
    # every real joint (the fingernail artefact) against the shallowest that
    # sits proximal of it (a real waist).
    gap = {}
    for width, per_digit in out["widths"].items():
        distal = [(d, r) for d, rows in per_digit.items() for r in rows
                  if r["t"] >= DISTAL_T]
        waist = [(d, r) for d, rows in per_digit.items() for r in rows
                 if r["t"] < DISTAL_T]
        gap[width] = {
            "deepest_distal_artefact": max(
                distal, key=lambda x: x[1]["prominence_mm"], default=None),
            "shallowest_proximal_waist": min(
                waist, key=lambda x: x[1]["prominence_mm"], default=None),
            "proximal_count": len(waist), "distal_count": len(distal),
        }
    out["gap"] = gap

    (HERE / "median-threshold.json").write_text(
        json.dumps(out, indent=2, sort_keys=True), newline="\n")

    for width in WIDTHS:
        print("=== running median width %d station(s) ===" % width)
        for digit, rows in sorted(out["widths"][str(width)].items()):
            print("  %-7s %s" % (digit, "  ".join(
                "t=%.4f/%.3fmm" % (r["t"], r["prominence_mm"]) for r in rows)))
        g = out["gap"][str(width)]
        for key in ("deepest_distal_artefact", "shallowest_proximal_waist"):
            hit = g[key]
            print("  %-26s %s" % (key, "none" if hit is None else
                  "%s t=%.4f %.4f mm" % (hit[0], hit[1]["t"],
                                         hit[1]["prominence_mm"])))
    print("OK median_threshold")


main()
