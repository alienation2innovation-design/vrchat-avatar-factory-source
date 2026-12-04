"""The arm profile comparison, and the two ways it returned nothing.

Both fixtures here are NEGATIVE in the `record_not_live` sense: each is
an input that WOULD have produced a confident empty answer, asserted to
no longer produce one. A positive test ("the waist is found") passes
just as happily against a detector that finds the waist by luck at one
resolution and loses it at another, which is exactly what happened.

THE FIRST DEFECT: a window counted in STATIONS. The Meshy source was
probed at a 2 mm step and the shipped candidate, a mesh sixteen times
coarser, at 4 mm. One `margin = 10` therefore meant +-20 mm on one and
+-40 mm on the other. An arm tapers, so a local waist only survives a
window that does not reach the thinner limb downstream: the candidate's
elbow waist is there at +-20 mm and gone at +-40 mm. The empty list was
nearly reported as "the shipped arm has no visible elbow".

THE SECOND DEFECT: a strict comparator on a median-smoothed profile. A
running median manufactures plateaus, and `value < left and value <
right` discards both halves of every tie, so every real minimum deleted
itself.

Neither defect raises. Both return `[]`, which reads like a measurement.
"""

import json
import math

import pytest

from factory.qa import armprofile as ap


def _synthetic_arm(step_mm, waist_at=216.0, along_max=360.0):
    """A tapering limb with one unambiguous waist in it.

    Two muscle bellies on a linear taper, with a Gaussian notch between
    them. The notch is 2 mm deep on a limb whose radius falls 18 mm over
    its length, so it is a LOCAL feature on a globally decreasing
    profile -- which is the only shape in which the window size matters.
    """
    rows = []
    along = 0.0
    while along <= along_max + 1e-9:
        taper = 60.0 - 0.05 * along
        notch = 2.0 * math.exp(-((along - waist_at) ** 2) / (2 * 14.0 ** 2))
        rows.append({
            "along_mm": round(along, 3),
            "equivalent_radius_mm": round(taper - notch, 6),
            "components": 1,
            "n": 900,
        })
        along += step_mm
    return rows


def _document(rows, step_mm, side="Left"):
    return {
        "schema": ap.CENTRELINE_SCHEMA,
        "settings": {"step_mm": step_mm},
        "sides": {side: {
            "axis": {"bone_elbow_along_mm": 168.89, "chord_mm": 421.1182},
            "stations": rows,
        }},
    }


def test_load_refuses_an_unrecognised_schema(tmp_path):
    path = tmp_path / "not-a-profile.json"
    path.write_text(json.dumps({"schema": "af-something-else/1"}),
                    encoding="utf-8")
    with pytest.raises(ap.ProfileError) as excinfo:
        ap.load(path)
    assert "af-source-arm-centreline/1" in str(excinfo.value)
    assert "af-source-arm-centreline/2" in str(excinfo.value)


@pytest.mark.parametrize("schema", ap.CENTRELINE_SCHEMAS)
def test_both_centreline_schemas_compare_identically(tmp_path, schema):
    """The probe's own window moved to millimetres; the stations did not.

    `/2` differs from `/1` in how `source_arm_centreline_probe` declares
    its OWN minimum window and in the `minima` list that window
    produces. This module reads neither field -- it resamples the
    stations and runs its own millimetre-windowed detector -- so the two
    documents of one mesh must give the same answer, and the older one
    must keep loading. A version gate that quietly refuses last week's
    evidence is how a repaired instrument loses its own history.
    """
    rows = _synthetic_arm(2.0)
    doc = _document(rows, 2.0)
    doc["schema"] = schema
    # the field that DID change carries no weight here
    doc["settings"]["minimum_margin"] = 10
    doc["settings"]["minimum_margin_mm"] = 20.0
    path = tmp_path / ("profile-%s.json" % schema.rsplit("/", 1)[1])
    path.write_text(json.dumps(doc), encoding="utf-8")

    loaded = ap.load(path)
    assert loaded["schema"] == schema
    waist = ap.elbow_waist(ap.landmarks(ap.profile(loaded, "Left")),
                           180.0, 280.0)
    assert waist is not None
    assert waist["along_mm"] == pytest.approx(216.0, abs=4.0)


def test_the_same_waist_is_found_at_both_resolutions():
    """The negative fixture for the window-in-stations defect.

    The identical limb, sampled at 2 mm and at 4 mm, must yield the same
    landmark. A detector whose window is a station count cannot: the
    coarse profile's window is twice as wide in millimetres and reaches
    past the notch into the taper below it.
    """
    fine = _document(_synthetic_arm(2.0), 2.0)
    coarse = _document(_synthetic_arm(4.0), 4.0)

    found = {}
    for name, doc in (("fine", fine), ("coarse", coarse)):
        marks = ap.landmarks(ap.profile(doc, "Left"))
        waist = ap.elbow_waist(marks, 180.0, 280.0)
        assert waist is not None, "%s profile lost the waist" % name
        found[name] = waist["along_mm"]

    assert abs(found["fine"] - 216.0) <= 4.0
    assert abs(found["coarse"] - 216.0) <= 4.0
    assert abs(found["fine"] - found["coarse"]) <= 4.0


def test_a_station_margin_is_what_loses_the_coarse_waist():
    """The defect itself, reproduced, so the fix is not a coincidence.

    `extrema` is called directly with the old station count on both
    profiles. The fine one keeps its waist and the coarse one loses it
    -- from the same limb, differing only in how densely it was probed.
    """
    old_margin_stations = 10
    kept = {}
    for name, step in (("fine", 2.0), ("coarse", 4.0)):
        doc = _document(_synthetic_arm(step), step)
        prof = ap.profile(doc, "Left")
        marks = ap.extrema(prof["along_mm"], prof["smoothed_mm"],
                           old_margin_stations, 1)
        kept[name] = [m for m in marks if 180.0 <= m["along_mm"] <= 280.0]

    assert kept["fine"], "the defect needs the fine profile to still work"
    assert not kept["coarse"], (
        "the station-margin defect no longer reproduces; if the detector "
        "changed, this fixture must be rewritten against the new one "
        "rather than deleted")

    prof = ap.profile(_document(_synthetic_arm(4.0), 4.0), "Left")
    assert ap.elbow_waist(ap.landmarks(prof), 180.0, 280.0) is not None


def test_a_plateau_is_one_minimum_and_not_none():
    """The negative fixture for the strict-comparator defect."""
    alongs = [float(i) for i in range(11)]
    values = [9.0, 8.0, 7.0, 5.0, 5.0, 5.0, 7.0, 8.0, 9.0, 9.0, 9.0]

    strict = [i for i in range(2, len(values) - 2)
              if values[i] < values[i - 1] and values[i] < values[i + 1]]
    assert strict == [], "the defect needs a profile whose minimum ties"

    found = ap.extrema(alongs, values, 2, 1)
    assert len(found) == 1
    assert found[0]["along_mm"] == 4.0
    assert found[0]["plateau_stations"] == 3
    assert found[0]["prominence_mm"] == pytest.approx(2.0)


def test_multi_component_stations_are_dropped_not_repaired():
    rows = _synthetic_arm(4.0)
    rows[5]["components"] = 2
    rows[6]["components"] = 3
    doc = _document(rows, 4.0)
    kept = ap.clean_stations(doc, "Left")
    assert len(kept) == len(rows) - 2
    assert all(row["components"] == 1 for row in kept)


def test_a_common_grid_is_the_intersection_of_both():
    fine = _document(_synthetic_arm(2.0), 2.0)
    coarse = _document(_synthetic_arm(4.0), 4.0)
    grid = ap.common_grid(fine, coarse, "Left")
    assert grid, "the two profiles share stations at multiples of 4 mm"
    assert all(round(value % 4.0, 3) == 0.0 for value in grid)
    assert len(grid) == len(ap.clean_stations(coarse, "Left"))


def test_divergence_is_reported_second_minus_first():
    rows = _synthetic_arm(4.0)
    shifted = [dict(row, equivalent_radius_mm=row["equivalent_radius_mm"] - 1.5)
               for row in rows]
    first = _document(rows, 4.0)
    second = _document(shifted, 4.0)
    summary = ap.summarise(ap.divergence(first, second, "Left"), 0.0, 360.0)
    assert summary["median_mm"] == pytest.approx(-1.5, abs=1e-6)
    assert summary["stations"] == len(rows)


def test_an_elbow_band_must_be_supplied_by_the_caller():
    """A search band is a claim, so it has no default to fall back on."""
    with pytest.raises(TypeError):
        ap.elbow_waist({"minima": []})
def test_the_cli_refuses_a_band_that_is_not_a_band():
    """A reversed or malformed band is a caller error, not a default."""
    for bad in ("280,180", "216", "180,280,300"):
        with pytest.raises(ap.ProfileError):
            ap.main(["--first", "a", "--second", "b", "--elbow-band", bad])


def test_compare_reports_both_subjects_against_one_bone_elbow(tmp_path):
    """The documented reproduction command, end to end.

    The second document is the same limb with its waist 8 mm further
    out, so the two elbow readings must DIFFER by 8 mm while sharing one
    armature elbow. A comparison that silently used one profile for both
    would report them equal.
    """
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    out = tmp_path / "compare.json"
    first.write_text(json.dumps(_document(_synthetic_arm(2.0), 2.0)),
                     encoding="utf-8")
    second.write_text(
        json.dumps(_document(_synthetic_arm(4.0, waist_at=224.0), 4.0)),
        encoding="utf-8")

    assert ap.main(["--first", str(first), "--second", str(second),
                    "--sides", "Left", "--elbow-band", "180,280",
                    "--out", str(out)]) == 0

    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["schema"] == ap.SCHEMA
    side = doc["sides"]["Left"]
    assert side["axis"]["bone_elbow_along_mm"] == 168.89
    assert abs(side["first"]["elbow_waist"]["along_mm"] - 216.0) <= 4.0
    assert abs(side["second"]["elbow_waist"]["along_mm"] - 224.0) <= 4.0
    assert side["divergence"]["arm"]["stations"] > 0


def test_the_waist_carries_its_own_half_millimetre_band():
    """A flat waist is a band, not a station.

    On a profile flat to a tenth of a millimetre across nine stations,
    the argmin is whichever station rounded lowest; the band is the
    measurement. Its centre and half-width are what the gate reads.
    """
    alongs = [float(a) for a in range(180, 280, 4)]
    smoothed = [50.0] * len(alongs)
    for i, a in enumerate(alongs):
        if 208 <= a <= 244:
            smoothed[i] = 47.0 + (0.4 if a == 240 else (0.0 if a == 212 else 0.2))
    prof = {"along_mm": alongs, "smoothed_mm": smoothed}
    marks = {"minima": [{"along_mm": 212.0, "equivalent_radius_mm": 47.0,
                         "prominence_mm": 3.0, "plateau_stations": 1}]}
    waist = ap.elbow_waist(marks, 180.0, 280.0, prof)
    assert waist["along_mm"] == 212.0
    assert waist["half_mm_band"] == [208.0, 244.0]
    assert waist["half_mm_band_centre_mm"] == 226.0
    assert "half_mm_band" not in ap.elbow_waist(marks, 180.0, 280.0)

