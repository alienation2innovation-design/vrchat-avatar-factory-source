"""The palm-normal roll reference: fit, sign election, band, chirality,
alignment and the connector schema. Host-side, no Blender.

Proposed home: tests/unit/connector/test_palm_normal.py.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from blender_scripts.authoring.connector import palmnormal as PN
from synthetic_hand import AXIS, U, V, build, rodrigues, rotate

REPO = Path(__file__).resolve().parents[3]
ORIGIN = np.zeros(3)
STATION = 0.046


def measure(pts, tris, edges, **kw):
    return PN.measure_palm_normal(pts, tris, edges, ORIGIN, AXIS, U, V,
                                  station_lo_m=STATION, stations=120, **kw)


def angle_between_deg(a, b):
    return PN.acos_deg(PN.unit(a) @ PN.unit(b))


# ---------------------------------------------------------------- the fit
def test_primary_normal_is_palm_down_and_signed_palmar():
    pts, tris, edges = build()
    rec = measure(pts, tris, edges)
    n = np.asarray(rec["direction_world"])
    # palmar = -z on the synthetic hand (claws curl toward -z). The
    # whole-hand fit tilts ~3 deg toward the curled claws and the
    # palmar thumb -- the instrument's own band, not a defect.
    assert angle_between_deg(n, [0.0, 0.0, -1.0]) < 5.0
    assert abs(rec["axis_component"]) < 0.15   # 0.087: the curled claws tilt the fit
    assert rec["flatness_ratio_s2_over_s1"] < 0.5
    assert rec["sign"]["claw_curl_mm"] > PN.CURL_FLOOR_MM
    assert rec["sign"]["checks"]["thumb_split_side_mm"]["verdict"] in (
        "AGREES", "UNINFORMATIVE_BELOW_FLOOR")
    assert rec["sign"]["tip_lobes"] == 4
    # the distal-band mean is REPORTED beside the election, never a check
    assert "distal_band_offset_mm_not_a_check" in rec["sign"]
    assert set(rec["sign"]["checks"]) == {"thumb_split_side_mm"}
    assert rec["band_deg"] is not None and rec["band_deg"] < 5.0
    # the thumb leaves toward +y, which is -v
    assert np.asarray(rec["thumb_split"]["direction_world"]) @ np.array(
        [0.0, 1.0, 0.0]) > 0.9
    # uv angle: -z is -u, i.e. 180 deg
    assert abs(abs(rec["uv_angle_deg"]) - 180.0) < 5.0


def test_sign_follows_the_claws_not_a_default():
    pts, tris, edges = build(claw_curl_m=-0.02)   # claws curl toward +z
    rec = measure(pts, tris, edges)
    assert angle_between_deg(rec["direction_world"], [0.0, 0.0, 1.0]) < 2.0


def test_flat_fingers_refuse_a_sign():
    pts, tris, edges = build(claw_curl_m=0.0005)  # 0.5 mm: below the floor
    with pytest.raises(PN.PalmNormalRaise, match="below the .* floor"):
        measure(pts, tris, edges)


def test_disputed_sign_refuses_and_uninformative_check_does_not():
    ok = PN.check_sign(+12.0, {"thumb_split_side_mm": +1.4,
                               "finger_row_tip_curl_mm": +9.0})
    assert ok["thumb_split_side_mm"]["verdict"] == "UNINFORMATIVE_BELOW_FLOOR"
    assert ok["finger_row_tip_curl_mm"]["verdict"] == "AGREES"
    assert PN.check_sign(+12.0, {"x": None})["x"]["verdict"] == "NOT_MEASURED"
    with pytest.raises(PN.PalmNormalRaise, match="disputed"):
        PN.check_sign(+12.0, {"finger_row_tip_curl_mm": -9.0})


def test_too_few_finger_lobes_refuse_a_sign():
    # only one finger: no row of claws to elect from
    pts, tris, edges = build(finger_lengths=(0.085, 0.0, 0.0, 0.0))
    with pytest.raises(PN.PalmNormalRaise):
        measure(pts, tris, edges)


def test_extension_of_the_phalanges_does_not_elect_the_sign():
    """hand4-a's fingers extend dorsally and only the claw tips hook
    palmar (pass 1 refused on exactly this). Model it: the tube rises
    +z along its length, the last 15 % dives -z; the tips decide."""
    def curl(t):
        return (0.0, 0.012 * t - (0.15 * (t - 0.85) if t > 0.85 else 0.0))
    from synthetic_hand import tube
    import synthetic_hand as SH
    parts = [SH.tube(0.03, 0.163, (0.0, 0.0), (0.040, 0.012)),
             SH.tube(0.07, 0.14, (0.06, -0.004), (0.010, 0.008))]
    for y, L in zip((-0.030, -0.010, 0.010, 0.030), (0.065, 0.085, 0.075, 0.055)):
        parts.append(SH.tube(0.165, 0.165 + L, (y, 0.0), (0.0075, 0.006), curl=curl))
    pts, tris, base = [], [], 0
    for v, f in parts:
        pts.append(v); tris.append(f + base); base += len(v)
    pts, tris = np.vstack(pts), np.vstack(tris)
    edges = np.unique(np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]],
                                         tris[:, [2, 0]]]), axis=1), axis=0)
    rec = measure(pts, tris, edges)
    assert angle_between_deg(rec["direction_world"], [0.0, 0.0, -1.0]) < 8.0
    # the band mean reads the dorsal extension; it is reported, not obeyed
    assert rec["sign"]["distal_band_offset_mm_not_a_check"] < rec["sign"]["claw_curl_mm"]


def test_elect_sign_floor():
    n = np.array([0.0, 0.0, 1.0])
    assert np.allclose(PN.elect_sign(n, +5.0), n)
    assert np.allclose(PN.elect_sign(n, -5.0), -n)
    with pytest.raises(PN.PalmNormalRaise):
        PN.elect_sign(n, 2.9)
    with pytest.raises(PN.PalmNormalRaise):
        PN.elect_sign(n, float("nan"))


# ---------------------------------------------------------------- the band
def test_band_is_the_largest_wrapped_spread_and_never_zero_by_absence():
    assert PN.band_deg(-178.85, {"a": -177.80, "b": None, "c": -173.40}) \
        == pytest.approx(5.45)
    assert PN.band_deg(179.0, {"a": -179.0}) == pytest.approx(2.0)
    assert PN.band_deg(0.0, {"a": None}) is None


def test_iteration_2_table_reproduces_from_the_records():
    """The roll iteration 2 measured, from its own JSON, by this module's
    arithmetic: +63.04 right / -54.45 left, residual ~0 on v4."""
    roll = json.loads((REPO / "docs/r14/evidence/p1-rest-roll/ROLL-MEASUREMENT.json")
                      .read_text(encoding="utf-8"))
    for side, want in (("right", 63.04017), ("left", -54.45368)):
        r = roll["sides"][side]
        body = r["body_own_hand_palm_normal_deg"]["pca_whole_hand"]
        v3 = r["v3_attached_hand4a_palm_normal_deg"]["pca_whole_hand"]
        v4 = r["v4_attached_hand4a_palm_normal_deg"]["pca_whole_hand"]
        assert PN.wrap_deg(v3 - body) == pytest.approx(want, abs=1e-4)
        assert abs(PN.wrap_deg(v4 - body)) < 1e-3


# ---------------------------------------------------------------- units
def test_unit_scale_keeps_millimetres_meaning_millimetres():
    pts, tris, edges = build()
    ref = measure(pts, tris, edges)
    scale = 0.145493                      # hand4-a's metres per GLB unit
    rec = PN.measure_palm_normal(pts / scale, tris, edges, ORIGIN, AXIS, U, V,
                                 station_lo_m=STATION / scale, stations=120,
                                 unit_to_m=scale)
    assert rec["sign"]["claw_curl_mm"] == pytest.approx(
        ref["sign"]["claw_curl_mm"], rel=1e-6)
    assert rec["uv_angle_deg"] == pytest.approx(ref["uv_angle_deg"], abs=1e-6)
    assert rec["thumb_split"]["station_mm"] == pytest.approx(
        ref["thumb_split"]["station_mm"], rel=1e-6)


# ---------------------------------------------------------------- alignment
def test_alignment_undoes_an_arbitrary_roll():
    pts, tris, edges = build()
    body = measure(pts, tris, edges)
    for roll in (63.04017, -54.45368, 179.0, -1.0):
        R = rodrigues(AXIS, roll)
        part = measure(rotate(pts, R), tris, edges)
        rot = PN.alignment_rotation(AXIS, part["direction_world"], AXIS,
                                    body["direction_world"])
        assert abs(np.linalg.det(rot) - 1.0) < 1e-9
        placed = rot @ np.asarray(part["direction_world"])
        assert abs(PN.roll_residual_deg(placed, body["direction_world"],
                                        AXIS, U, V)) < 1e-6
        # and the rotation IS the inverse roll about the axis
        assert np.allclose(rot, R.T, atol=1e-9)


def test_alignment_with_a_tilted_part_axis():
    pts, tris, edges = build()
    body = measure(pts, tris, edges)
    R = rodrigues([0.3, 0.5, 0.8], 41.0) @ rodrigues(AXIS, 63.0)
    rpts = rotate(pts, R)
    part_axis = R @ AXIS
    part = PN.measure_palm_normal(rpts, tris, edges, ORIGIN, part_axis,
                                  R @ U, R @ V, station_lo_m=STATION,
                                  stations=120)
    rot = PN.alignment_rotation(part_axis, part["direction_world"], AXIS,
                                body["direction_world"])
    assert np.allclose(rot @ part_axis, AXIS, atol=1e-9)
    assert abs(PN.roll_residual_deg(rot @ np.asarray(part["direction_world"]),
                                    body["direction_world"], AXIS, U, V)) < 1e-6


def test_alignment_refuses_a_reflection():
    with pytest.raises(PN.PalmNormalRaise):
        PN.orthonormal_frame(AXIS, AXIS)          # secondary parallel: zero
    rot = PN.alignment_rotation(AXIS, [0, 0, -1], AXIS, [0, 0, -1])
    assert np.allclose(rot, np.eye(3))


# ---------------------------------------------------------------- chirality
def test_mirrored_hand_aligned_by_palm_normal_is_caught_by_the_thumb():
    pts, tris, edges = build()
    body = measure(pts, tris, edges)
    mpts, mtris, medges = build(mirror=True)
    part = measure(mpts, mtris, medges)
    rot = PN.alignment_rotation(AXIS, part["direction_world"], AXIS,
                                body["direction_world"])
    # the roll solution is fine ...
    assert abs(PN.roll_residual_deg(rot @ np.asarray(part["direction_world"]),
                                    body["direction_world"], AXIS, U, V)) < 1e-6
    # ... and the thumb sits on the other side
    band = body["band_deg"] + part["band_deg"]
    with pytest.raises(PN.PalmNormalRaise, match="CHIRALITY: "):
        PN.chirality_check(body["thumb_split"]["direction_world"],
                           rot @ np.asarray(part["thumb_split"]["direction_world"]),
                           body["direction_world"], AXIS, band)


def test_same_hand_passes_chirality_with_margin():
    pts, tris, edges = build()
    body = measure(pts, tris, edges)
    R = rodrigues(AXIS, 63.04)
    part = measure(rotate(pts, R), tris, edges)
    rot = PN.alignment_rotation(AXIS, part["direction_world"], AXIS,
                                body["direction_world"])
    band = body["band_deg"] + part["band_deg"]
    out = PN.chirality_check(body["thumb_split"]["direction_world"],
                             rot @ np.asarray(part["thumb_split"]["direction_world"]),
                             body["direction_world"], AXIS, band)
    assert out["same_side"] and out["margin_deg"] > 0.0
    assert out["thumb_disagreement_deg"] < 1.0
    assert out["thumb_disagreement_within_band"]


def test_thumb_inside_the_band_is_undecidable():
    palm = [0.0, 0.0, -1.0]
    radial = np.cross(AXIS, palm)
    # a thumb 4 deg off the (axis, palm) plane against a 10 deg band
    thumb = PN.unit(np.asarray(palm) * math.cos(math.radians(4.0))
                    + radial * math.sin(math.radians(4.0)))
    with pytest.raises(PN.PalmNormalRaise, match="undecidable"):
        PN.chirality_check(thumb, thumb, palm, AXIS, 10.0)
    ok = PN.chirality_check(thumb, thumb, palm, AXIS, 3.0)
    assert ok["margin_deg"] == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(PN.PalmNormalRaise):
        PN.chirality_check(thumb, thumb, palm, AXIS, None)


def test_chirality_uses_the_mesh_thumb_not_the_bone():
    """On the real body the bone thumb is 60-75 deg from the mesh thumb
    (ROLL-MEASUREMENT.json); a check against the bone would refuse the
    body's own hand. The mesh thumbs of body and v4 part agree in side."""
    roll = json.loads((REPO / "docs/r14/evidence/p1-rest-roll/ROLL-MEASUREMENT.json")
                      .read_text(encoding="utf-8"))
    for side in ("right", "left"):
        r = roll["sides"][side]
        palm = r["body_own_hand_palm_normal_deg"]["pca_whole_hand"]
        mesh_thumb = r["body_own_hand_palm_normal_deg"]["thumb_split_direction"]
        part_thumb = r["v4_attached_hand4a_palm_normal_deg"]["thumb_split_direction"]
        bone_thumb = r["body_rig"]["connector_recorded_thumb_uv_angle_deg"]

        def vec(deg):
            a = math.radians(deg)
            return U * math.cos(a) + V * math.sin(a)

        # NOTE: the record's (u, v) convention differs per side from the
        # synthetic U/V here, but a side test on a single frame is what
        # this checks, so one consistent frame is enough.
        out = PN.chirality_check(vec(mesh_thumb), vec(part_thumb), vec(palm),
                                 AXIS, 5.0)
        assert out["same_side"]
        assert abs(out["thumb_disagreement_deg"]
                   - abs(PN.wrap_deg(part_thumb - mesh_thumb))) < 1e-6
        assert abs(PN.wrap_deg(bone_thumb - mesh_thumb)) > 60.0


# ---------------------------------------------------------------- schema
def _load_schema(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _connector_with_palm_normal():
    import jsonschema  # noqa: F401
    from factory.connector import canonical as C
    base = json.loads((REPO / "docs/r14/evidence/h4-connector/connector-right.json")
                      .read_text(encoding="utf-8"))
    pts, tris, edges = build()
    rec = measure(pts, tris, edges)
    conn = json.loads(json.dumps(base))
    conn["frame"]["anatomy"]["palm_normal"] = PN.connector_field(rec)
    # REVERTED to the ratified contract. This fixture was migrated off
    # `source_body` onto a two-authority split that no approved schema
    # defines, on instructions Gary never issued
    # (`quarantine/unauthorized-m4-2026-09-16/INCIDENT.md`). The schema
    # is restored, so the fixture is too: a schema test can only
    # honestly assert the contract AS RATIFIED.
    conn["content_digest"] = C.content_digest(conn)
    return conn


def test_connector_field_validates_against_the_extended_schema():
    import jsonschema
    schema = _load_schema(REPO / "schema/af-region-connector-1.schema.json")
    jsonschema.Draft7Validator.check_schema(schema)
    conn = _connector_with_palm_normal()
    errors = list(jsonschema.Draft7Validator(schema).iter_errors(conn))
    assert errors == []
    from factory.connector import canonical as C
    assert C.refusals(conn) == []   # the gate does not refuse the new field


def test_extended_schema_refuses_a_disputed_or_bandless_record():
    import jsonschema
    schema = _load_schema(REPO / "schema/af-region-connector-1.schema.json")
    validator = jsonschema.Draft7Validator(schema)
    conn = _connector_with_palm_normal()
    pn = conn["frame"]["anatomy"]["palm_normal"]

    bad = json.loads(json.dumps(conn))
    bad["frame"]["anatomy"]["palm_normal"]["sign"]["checks"]["x"] = "DISAGREES"
    assert any("DISAGREES" in e.message for e in validator.iter_errors(bad))

    bad = json.loads(json.dumps(conn))
    del bad["frame"]["anatomy"]["palm_normal"]["band_deg"]
    assert any("band_deg" in e.message for e in validator.iter_errors(bad))

    bad = json.loads(json.dumps(conn))
    bad["frame"]["anatomy"]["palm_normal"]["sign"]["claw_curl_mm"] = 0.0
    assert list(validator.iter_errors(bad))

    bad = json.loads(json.dumps(conn))
    del bad["frame"]["anatomy"]["palm_normal"]["thumb_split"]
    assert any("thumb_split" in e.message for e in validator.iter_errors(bad))

    bad = json.loads(json.dumps(conn))
    bad["frame"]["anatomy"]["palm_normal"]["extra"] = 1
    assert list(validator.iter_errors(bad))
    assert set(pn) == set(PN.PALM_NORMAL_KEYS)


def test_the_tracked_schema_refuses_an_unchecked_palm_normal():
    """Before this extension the anatomy object had no
    additionalProperties=false, so a palm_normal record slipped through
    UNCHECKED. The tracked schema now defines the field and refuses a
    record that is not one."""
    import jsonschema
    tracked = _load_schema(REPO / "schema/af-region-connector-1.schema.json")
    assert "palm_normal" in tracked["definitions"]
    conn = _connector_with_palm_normal()
    conn["frame"]["anatomy"]["palm_normal"] = {"anything": "goes"}
    assert list(jsonschema.Draft7Validator(tracked).iter_errors(conn))
