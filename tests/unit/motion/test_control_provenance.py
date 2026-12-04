"""Negative-control PROVENANCE: which driver a control's numbers came from,
whether it can be re-measured, and what the certificate says about it.

THE PROBLEM. `no_digit_interpenetration`'s only control (pc_wave3_c15_solved,
fails_on 2) reads 0 under the anatomical finger driver; `posed_cross_digit_
aspect`'s controls come from c9_verify with no blend on disk;
`posed_deformation_spike`'s control is the REST stray-edge figure and never
fails at the posed level. The certificate reused all of them silently.

THE RULE HERE. Provenance is REPORT-ONLY. `check_negative_controls` is not
touched (test_controls.py runs it differentially against controls.py), the
provenance rides in negative-controls.json under a reserved key that `issue`
strips before evaluating, and nothing below moves `sound`, a gate verdict or
whether a certificate is satisfied.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import lb_motion  # noqa: E402
from factory.motion import certificate as cert  # noqa: E402
from factory.motion.gates import GATE_LIBRARY, GateSet  # noqa: E402

LEGACY = lb_motion.LEGACY_DRIVER
CUR = "anatomical_flexion"


def _set(*names):
    return GateSet([GATE_LIBRARY[n] for n in names])


def _rec(control, driver=LEGACY, remeasurable=False, **kw):
    return dict({"control": control, "driver": driver,
                 "remeasurable": remeasurable, "blend_present": remeasurable,
                 "driver_dependent_gates": []}, **kw)


def _prov(*records):
    return {"records": {r["control"]: r for r in records}}


FIRES_ASPECT = {"good_published": {
    "hands": {"fist_worst_cross_digit_aspect": 43.944}}}


def _demo(gates, controls, prov, driver=CUR):
    ctrl, _ = cert.split_provenance(controls)
    report = cert.check_negative_controls(_set(*gates), ctrl)
    return cert.control_demonstration(_set(*gates), report, prov, driver), \
        report


# ---------------------------------------------------- the certificate side
def test_legacy_control_without_a_blend_is_not_remeasurable():
    demo, _ = _demo(["posed_cross_digit_aspect"], FIRES_ASPECT,
                    _prov(_rec("good_published")))
    row = demo["gates"]["posed_cross_digit_aspect"]
    assert row["status"] == cert.NOT_REMEASURABLE
    assert row["driver_dependent"] and row["controls_that_fire"] == [
        "good_published"]
    assert demo["driver_dependent_gates_not_demonstrated_under_current_driver"
                ] == ["posed_cross_digit_aspect"]


def test_legacy_control_with_a_blend_on_disk_is_flagged_legacy_driver():
    demo, _ = _demo(["posed_cross_digit_aspect"], FIRES_ASPECT,
                    _prov(_rec("good_published", remeasurable=True)))
    assert demo["gates"]["posed_cross_digit_aspect"]["status"] == \
        cert.LEGACY_CONTROL


def test_a_control_measured_under_the_current_driver_demonstrates():
    demo, _ = _demo(["posed_cross_digit_aspect"], FIRES_ASPECT,
                    _prov(_rec("good_published", driver=CUR)))
    assert demo["gates"]["posed_cross_digit_aspect"]["status"] == \
        cert.DEMONSTRATED_CURRENT
    assert demo["driver_dependent_gates_not_demonstrated_under_current_driver"
                ] == []


def test_the_same_control_is_legacy_when_the_current_driver_differs():
    demo, _ = _demo(["posed_cross_digit_aspect"], FIRES_ASPECT,
                    _prov(_rec("good_published", driver=CUR,
                               remeasurable=True)), driver=LEGACY)
    # recorded under anatomical_flexion, but THIS run used the legacy driver
    assert demo["gates"]["posed_cross_digit_aspect"]["status"] == \
        cert.LEGACY_CONTROL
    demo, _ = _demo(["posed_cross_digit_aspect"], FIRES_ASPECT,
                    _prov(_rec("good_published", remeasurable=True)),
                    driver=None)
    assert demo["gates"]["posed_cross_digit_aspect"]["status"] == \
        cert.LEGACY_CONTROL


def test_a_driver_independent_gate_is_demonstrated_whatever_the_driver():
    controls = {"synthetic_webbed_index_middle": {"hands": {
        "bridge_faces": 1, "bridge_triangles_measured": 3909,
        "worst_bridge_signed_fraction": 0.38355}}}
    demo, report = _demo(["no_webbing"], controls, _prov())
    assert report["rows"]["no_webbing"]["demonstrated"]
    row = demo["gates"]["no_webbing"]
    assert row["status"] == cert.DEMONSTRATED_CURRENT
    assert not row["driver_dependent"]


def test_no_control_supplied_is_undemonstrated_and_names_the_known_one():
    prov = _prov(_rec("pc_wave3_c15_solved", supplied=False,
                      remeasurable=True,
                      driver_dependent_gates=["no_digit_interpenetration"],
                      remeasured={"no_digit_interpenetration": {
                          "fires_under_current_driver": False}}))
    demo, report = _demo(["no_digit_interpenetration"], {}, prov)
    row = demo["gates"]["no_digit_interpenetration"]
    assert row["status"] == cert.UNDEMONSTRATED
    known = row["known_controls"]["pc_wave3_c15_solved"]
    assert known["supplied"] is False and known["remeasured"]
    assert report["rows"]["no_digit_interpenetration"]["demonstrated"] \
        is False


def test_a_control_that_no_longer_fires_under_the_current_driver_is_undemonstrated():
    controls = {"pc_wave3_c15_solved": {"hands": {
        "distal_cross_digit_self_intersections": 2}}}
    prov = _prov(_rec("pc_wave3_c15_solved", remeasurable=True, remeasured={
        "no_digit_interpenetration": {
            "fires_under_current_driver": False, "evidence": "e"}}))
    demo, report = _demo(["no_digit_interpenetration"], controls, prov)
    # the RECORDED number still trips the gate -- existing semantics say
    # demonstrated -- and the provenance reading says it does not hold up
    assert report["rows"]["no_digit_interpenetration"]["demonstrated"]
    assert demo["gates"]["no_digit_interpenetration"]["status"] == \
        cert.UNDEMONSTRATED


def test_no_provenance_record_for_a_firing_dependent_control_is_flagged():
    demo, _ = _demo(["posed_cross_digit_aspect"], FIRES_ASPECT, None)
    row = demo["gates"]["posed_cross_digit_aspect"]
    assert row["status"] == cert.NOT_REMEASURABLE
    assert demo["provenance_recorded"] is False


# ----------------------------------------------------------- no verdict moves
def test_demonstration_changes_no_verdict_and_check_is_unchanged():
    controls = dict(FIRES_ASPECT)
    gs = _set("posed_cross_digit_aspect", "no_webbing")
    plain = cert.check_negative_controls(gs, controls)
    with_key = dict(controls)
    with_key[cert.PROVENANCE_KEY] = _prov(_rec("good_published"))
    stripped, prov = cert.split_provenance(with_key)
    assert prov is not None and cert.PROVENANCE_KEY not in stripped
    assert cert.check_negative_controls(gs, stripped) == plain
    assert "demonstration" not in plain
    demo = cert.control_demonstration(gs, plain, prov, CUR)
    assert demo["changes_verdict"] is False
    for key in ("sound", "vacuous", "gates_that_stopped_firing",
                "gates_whose_control_value_disagrees"):
        assert plain[key] == cert.check_negative_controls(gs, stripped)[key]


def test_split_provenance_does_not_mutate_its_input():
    src = {"a": {}, cert.PROVENANCE_KEY: {"records": {}}}
    cert.split_provenance(src)
    assert cert.PROVENANCE_KEY in src


def test_human_output_lists_flagged_gates():
    demo, _ = _demo(["posed_cross_digit_aspect"], FIRES_ASPECT,
                    _prov(_rec("good_published")))
    certificate = {"result": "MOTION_REFUSED", "avatar_id": "x",
                   "artifact": "master", "generation": "g", "gates": {},
                   "negative_controls": {"demonstration": demo}}
    text = "\n".join(cert.human(certificate))
    assert "NOT DEMONSTRATED UNDER THE CURRENT DRIVER" in text
    assert "posed_cross_digit_aspect" in text and "not re-measurable" in text


def test_driver_dependent_set_is_the_documented_four():
    assert cert.DRIVER_DEPENDENT_GATES == {
        "posed_cross_digit_aspect", "no_digit_interpenetration",
        "posed_deformation_spike", "curl_restores"}
    for name in cert.DRIVER_DEPENDENT_GATES:
        assert name in GATE_LIBRARY


# --------------------------------------------------- the lb_motion side
def _c9(tmp_path, with_blend):
    blend = tmp_path / "pc.blend"
    if with_blend:
        blend.write_bytes(b"B")
    src = tmp_path / "c9_verify.json"
    doc = {"builds": {"pc_frozen": str(blend),
                      "pc_corrected_published": str(blend)},
           "facts": {"pc_frozen": {"hands": {}},
                     "good_published": FIRES_ASPECT["good_published"],
                     "pc_corrected_published": {"hands": {}}}}
    src.write_text(json.dumps(doc), encoding="utf-8")
    return src, doc, blend


def test_collect_controls_records_provenance_beside_the_facts(
        tmp_path, monkeypatch):
    src, doc, blend = _c9(tmp_path, with_blend=True)
    monkeypatch.setattr(lb_motion, "CONTROL_SOURCE", src)
    monkeypatch.setattr(lb_motion, "SYNTHETIC_CONTROLS", ())
    out = tmp_path / "run"
    out.mkdir()
    got = lb_motion.collect_controls(out)
    written = json.loads((out / "negative-controls.json").read_text("utf-8"))
    prov = written.pop(cert.PROVENANCE_KEY)
    # the controls themselves are byte-for-byte what they always were
    assert written == {"good_published": doc["facts"]["good_published"],
                       "pc_frozen": doc["facts"]["pc_frozen"],
                       "pc_corrected_published": {"hands": {}},
                       "pc_corrected(published)": {"hands": {}}}
    assert got["provenance"] == prov
    rec = prov["records"]
    assert rec["pc_frozen"]["driver"] == LEGACY
    assert rec["pc_frozen"]["blend_present"] and rec["pc_frozen"][
        "remeasurable"]
    assert rec["pc_frozen"]["blend_sha256"] == lb_motion.sha256_file(blend)
    assert rec["pc_frozen"]["source_sha256"] == lb_motion.sha256_file(src)
    # good_published has no blend recorded at all
    assert rec["good_published"]["blend"] is None
    assert rec["good_published"]["remeasurable"] is False
    # the alias shares the c9 blend
    assert rec["pc_corrected(published)"]["blend"] == blend.as_posix()
    # the known-but-unsupplied control is listed, not silently absent
    c15 = rec["pc_wave3_c15_solved"]
    assert c15["supplied"] is False
    assert c15["driver_dependent_gates"] == ["no_digit_interpenetration"]
    assert c15["remeasured"]["no_digit_interpenetration"][
        "fires_under_current_driver"] is False
    assert "\r" not in (out / "negative-controls.json").read_text("utf-8")


def test_missing_blend_is_recorded_as_not_present(tmp_path, monkeypatch):
    src, doc, blend = _c9(tmp_path, with_blend=False)
    monkeypatch.setattr(lb_motion, "CONTROL_SOURCE", src)
    monkeypatch.setattr(lb_motion, "SYNTHETIC_CONTROLS", ())
    out = tmp_path / "run"
    out.mkdir()
    rec = lb_motion.collect_controls(out)["provenance"]["records"]
    assert rec["pc_frozen"]["blend_present"] is False
    assert rec["pc_frozen"]["remeasurable"] is False
    assert rec["pc_frozen"]["blend_sha256"] is None


def test_synthetic_fixture_is_driver_independent(tmp_path, monkeypatch):
    src, doc, blend = _c9(tmp_path, with_blend=False)
    fx = tmp_path / "fx.json"
    fx.write_text(json.dumps({
        "control_tag": "synthetic_webbed_index_middle",
        "control_facts": {"hands": {"worst_bridge_signed_fraction": 0.4}},
        "scratch_copy": "nowhere/scratch.blend",
        "scratch_copy_sha256": "ab"}), encoding="utf-8")
    monkeypatch.setattr(lb_motion, "CONTROL_SOURCE", src)
    monkeypatch.setattr(lb_motion, "SYNTHETIC_CONTROLS", (fx,))
    out = tmp_path / "run"
    out.mkdir()
    rec = lb_motion.collect_controls(out)["provenance"]["records"]
    r = rec["synthetic_webbed_index_middle"]
    assert r["kind"] == "synthetic" and r["driver"] == "driver_independent"
    assert r["blend_present"] is False and r["blend_sha256_recorded"] == "ab"


def test_end_to_end_lb_motion_record_reaches_the_certificate_reading(
        tmp_path, monkeypatch):
    src, doc, blend = _c9(tmp_path, with_blend=False)
    monkeypatch.setattr(lb_motion, "CONTROL_SOURCE", src)
    monkeypatch.setattr(lb_motion, "SYNTHETIC_CONTROLS", ())
    out = tmp_path / "run"
    out.mkdir()
    lb_motion.collect_controls(out)
    written = json.loads((out / "negative-controls.json").read_text("utf-8"))
    controls, prov = cert.split_provenance(written)
    gs = _set("posed_cross_digit_aspect", "no_digit_interpenetration")
    report = cert.check_negative_controls(gs, controls)
    demo = cert.control_demonstration(gs, report, prov, CUR)
    assert demo["gates"]["posed_cross_digit_aspect"]["status"] == \
        cert.NOT_REMEASURABLE
    assert demo["gates"]["no_digit_interpenetration"]["status"] == \
        cert.UNDEMONSTRATED
