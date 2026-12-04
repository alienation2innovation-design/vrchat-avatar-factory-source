"""The pre-human-test gate reads the limbs' structural facts from the import it is about to send a person to wear (factory.avatar.humantest.limb_reference_facts).

Through the real gate on its own miniature tree.  The reference pose is computed from the importer .meta at certify time, so it cannot be stale; the signed knee
direction is a record the ship chain writes, counted only while it names the import's current model and .meta.  Editor facts only: none of this is a runtime verdict."""
import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import humantest
from tests.unit.avatar.test_human_test_gate import _bind_reports, _certify, _refusal_text, _write, tree  # noqa: F401
from tests.unit.limbs.test_reference_pose_audit import HUMAN, _meta, _world


def _set_meta(tree, text):  # noqa: F811
    _write(tree["assets"] / "Source" / "av.fbx.meta", text.encode("utf-8"))
    _bind_reports(tree["root"], tree["manifest"], tree["evidence"])


def _leg_record(tree, ok=True, bound=True, problems=(), showthrough="NO_SHOWTHROUGH_IN_MEASURED_POSES"):  # noqa: F811
    src = tree["assets"] / "Source"
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    b = {"model_sha256": sha(src / "av.fbx"), "meta_sha256": sha(src / "av.fbx.meta")} if bound else {}
    _write(tree["root"] / "builds" / "_avatar" / "av" / "regression" / "walk" / "leg-direction.json",
           {"schema": "af-leg-direction/1", "ok": ok, "result": "PASS" if ok else "FAIL", "problems": list(problems), "bound": b})
    if showthrough is not None:                     # the chain writes both records in the same regression stage; a test that wants it absent passes None
        _show_record(tree, status=showthrough, bound=bound)


CTRL = "Assets/AvatarFactory/av/FX.controller"


def _show_record(tree, status="NO_SHOWTHROUGH_IN_MEASURED_POSES", bound=True, problems=(), receipt=True, expect=None, **change):  # noqa: F811
    """A skin-through-cloth record as the ship chain writes it (tools/phase/skin_showthrough.build_record), for the miniature tree: every required pose measured, bound
    to the model, the .meta, the shipped prefab, a controller and a completed dump run that exists on disk.  `status` FAIL puts a failing measurement into one pose;
    NOT_MEASURED drops a required pose; `bound=False` drops the inputs.  `change` edits the finished record (top-level keys) for one adverse case."""
    from tools.phase import skin_showthrough as SS
    src = tree["assets"] / "Source"
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    prefab_rel = tree["manifest"]["unity"]["prefab"]
    prefab = tree["project"] / prefab_rel
    if not prefab.is_file():
        _write(prefab, b"toy prefab: renderers, outfit, corrective bindings")
    ctrl = tree["project"] / CTRL
    if not ctrl.is_file():
        _write(ctrl, b"toy controller: contact drivers")
    run = tree["root"] / "builds" / "_avatar" / "av" / "regression" / "dump"
    poses = [p for p in SS.REQUIRED_POSES if not (status == "NOT_MEASURED" and p == "crouch_out")]
    _write(run / "garment.json", {"poses": [{"pose": "rest"}] + [{"pose": p} for p in poses]})
    _write(run / "DONE.json", {"status": "COMPLETED", "exit_code": 0, "run_id": "toy-run", "operation": "pose-dump", "candidate_sha256": sha(src / "av.fbx"), "avatar_id": "av"})
    ident = lambda rel, path: {"path": str(rel).replace(chr(92), "/"), "sha256": sha(path)}  # noqa: E731
    inputs_now = {"model": ident(src / "av.fbx", src / "av.fbx"), "meta": ident(src / "av.fbx.meta", src / "av.fbx.meta"), "prefab": ident(prefab_rel, prefab), "controller": ident(CTRL, ctrl)}
    inputs = inputs_now if bound else {}
    files = {"geometry.json": "0" * 64, "rest_driven_V.f32": "1" * 64, "rest_driven_body.f32": "2" * 64}
    for p in poses:
        files[p + "_driven_V.f32"] = "3" * 64; files[p + "_driven_body.f32"] = "4" * 64
    clean = {"through_cloth": {"triangles": 0, "surface_cm2": 0.0, "max_outside_mm": 0.0, "worst_view": None, "worst_view_projected_cm2": 0.0, "views_showing_1cm2_or_more": [], "where": {}},
             "through_an_opening_not_judged": {"triangles": 0, "surface_cm2": 0.0}}
    res = {"options": dict(SS.DEFAULTS), "covered_at_rest": {"triangles": 900, "area_cm2": 700.0}, "poses": {p: json.loads(json.dumps(clean)) for p in poses}}
    if status == "FAIL":
        res["poses"]["crouch_out"]["through_cloth"].update({"triangles": 40, "worst_view": "az090_el+00", "worst_view_projected_cm2": 41.0, "max_outside_mm": 9.0,
                                                            "views_showing_1cm2_or_more": ["az090_el+00"], "where": {"left front band3/5": {"triangles": 40, "surface_cm2": 30.0, "max_outside_mm": 9.0}}})
    if receipt:                                     # what the chain's dump step writes around its own run; `receipt=False` leaves whatever is on disk (an OLDER run's)
        SS.write_inputs_receipt(run, inputs_now, inputs_now)
    rp = run / SS.INPUTS_RECEIPT
    ev = {"dir": str(run / "dump"), "files": files, "report": {"path": str(run / "garment.json"), "sha256": sha(run / "garment.json")},
          "run_record": {"path": str(run / "DONE.json"), "sha256": sha(run / "DONE.json")}, "inputs_receipt": {"path": str(rp), "sha256": sha(rp)} if rp.is_file() else None,
          "run": {"status": "COMPLETED", "exit_code": 0, "run_id": "toy-run", "operation": "pose-dump", "candidate_sha256": sha(src / "av.fbx"), "avatar_id": "av"}, "poses_in_report": ["rest"] + poses}
    rec = SS.build_record(res, inputs=inputs, dump=ev)
    assert rec["verdict"]["status"] == (expect or ("NOT_MEASURED" if not bound else status)), rec["verdict"]
    rec.update(change)
    _write(tree["root"] / "builds" / "_avatar" / "av" / "skin-showthrough.json", rec)
    return rec


@pytest.fixture(autouse=True)
def _measured_stance(request, monkeypatch):
    """The miniature tree's FBX is toy bytes the bind reader cannot parse, so its stance is honestly UNVERIFIED and every motion scope refuses on it (review R1).  The
    tests about OTHER facts get a measured PASS here; a test marked `real_stance` keeps the production reader and meets that refusal."""
    if "real_stance" not in request.keywords:
        from factory.limbs import reference_pose_audit as RP
        monkeypatch.setattr(RP, "stance_against_model_file", lambda *a, **k: {"state": "PASS", "problems": [], "reference_over_hip_width": {"hip": 1.0, "knee": 1.2, "ankle": 1.4},
                                                                               "model_over_hip_width": {"hip": 1.0, "knee": 1.2, "ankle": 1.4}})


def test_a_correct_reference_pose_leaves_the_hands_scope_as_it_was(tree):  # noqa: F811
    before = _certify(tree, feature="floor")
    v = _certify(tree, feature="hands")
    assert v["receipt"]["limb_reference"]["reference_pose"]["state"] == "PASS"
    assert not [r for r in v["refusals"] if "reference pose" in r]
    assert "limb_reference" not in before["receipt"]                       # a scope that does not judge the limbs is not touched


def test_hands_mapped_to_the_other_side_refuse_the_hands_scope(tree):  # noqa: F811
    swap = lambda b: ("Right" + b[4:]) if b.startswith("Left") else ("Left" + b[5:]) if b.startswith("Right") else b  # noqa: E731
    human = {h: (swap(b) if any(k in b for k in ("Shoulder", "Arm", "Hand", "Proximal")) else b) for h, b in HUMAN.items()}
    _set_meta(tree, _meta(_world(), human))
    v = _certify(tree, feature="hands")
    assert v["result"] == humantest.NOT_READY and "structurally wrong" in _refusal_text(v)
    assert not [r for r in _certify(tree, feature="floor")["refusals"] if "reference pose" in r]


def test_a_hand_turned_palm_up_refuses_the_hands_scope(tree):  # noqa: F811
    _set_meta(tree, _meta(_world(index_z=-0.03)))
    v = _certify(tree, feature="hands")
    assert v["result"] == humantest.NOT_READY and "structurally wrong" in _refusal_text(v)


def test_an_import_whose_reference_pose_cannot_be_read_is_unverified_and_refused(tree):  # noqa: F811
    _set_meta(tree, "fileFormatVersion: 2\nguid: 00000000000000000000000000000000\n")
    v = _certify(tree, feature="hands")
    assert v["result"] == humantest.NOT_READY and "UNVERIFIED" in _refusal_text(v)
    assert v["receipt"]["limb_reference"]["reference_pose"]["state"] == "UNVERIFIED"


@pytest.mark.parametrize("feature", ["motion", "release"])
def test_a_failed_knee_direction_refuses_the_motion_scopes(tree, feature):  # noqa: F811
    _leg_record(tree, ok=False, problems=["pose lsit: Left knee points backward (-41 mm) at 62 degrees of flexion"])
    v = _certify(tree, feature=feature)
    assert "signed knee direction failed" in _refusal_text(v)
    assert not [r for r in _certify(tree, feature="hands")["refusals"] if "knee" in r]


@pytest.mark.parametrize("feature", ["motion", "release"])
def test_missing_stale_and_unbound_knee_evidence_refuse_and_a_valid_record_does_not(tree, feature):  # noqa: F811
    knee = lambda v: [r for r in v["refusals"] if "knee direction" in r]  # noqa: E731
    v = _certify(tree, feature=feature)                                    # no record at all
    assert v["result"] == humantest.NOT_READY and "UNVERIFIED" in knee(v)[0]
    assert v["receipt"]["limb_reference"]["leg_direction"]["state"] == "UNVERIFIED"
    _leg_record(tree, ok=True)                                             # a valid record of THIS import
    v = _certify(tree, feature=feature)
    assert not knee(v) and v["receipt"]["limb_reference"]["leg_direction"]["state"] == "PASS"
    _write(tree["assets"] / "Source" / "av.fbx.meta", _meta(_world(knee_z=0.03)).encode("utf-8"))      # the reference changed after the record was made
    _bind_reports(tree["root"], tree["manifest"], tree["evidence"])
    v = _certify(tree, feature=feature)
    assert v["result"] == humantest.NOT_READY and "another import" in knee(v)[0]
    _leg_record(tree, ok=True, bound=False)                                # a record that names no import
    v = _certify(tree, feature=feature)
    assert v["result"] == humantest.NOT_READY and "does not name the import" in knee(v)[0]
    _leg_record(tree, ok=True)                                             # measured again on the changed import
    assert not knee(_certify(tree, feature=feature))


def test_the_hands_scope_does_not_require_knee_evidence(tree):  # noqa: F811
    assert not [r for r in _certify(tree, feature="hands")["refusals"] if "knee" in r]


def test_skin_through_cloth_refuses_a_motion_judgement_and_a_missing_or_stale_record_is_not_a_pass(tree):  # noqa: F811
    """2026-11-21: a worn candidate showed skin through its trousers in a crouch and no check had measured it.  FAIL refuses; no record, a record of another import and a
    NOT_MEASURED record all refuse as UNVERIFIED; only a clean, complete record of THIS build lets the scope through on this point."""
    _leg_record(tree, ok=True, showthrough=None)
    v = _certify(tree, feature="motion")
    assert [r for r in v["refusals"] if "skin through cloth is UNVERIFIED" in r and "no skin-through-cloth record" in r]
    _show_record(tree, status="FAIL")
    v = _certify(tree, feature="motion")
    assert [r for r in v["refusals"] if "covered skin shows through the cloth" in r and "crouch_out" in r]
    assert v["receipt"]["limb_reference"]["skin_showthrough"]["state"] == "FAIL"
    _show_record(tree, status="NOT_MEASURED")
    assert [r for r in _certify(tree, feature="motion")["refusals"] if "skin through cloth is UNVERIFIED" in r and "crouch_out" in r]
    _show_record(tree, bound=False)
    assert [r for r in _certify(tree, feature="motion")["refusals"] if "does not name the model" in r]
    _show_record(tree)
    v = _certify(tree, feature="motion")
    assert not [r for r in v["refusals"] if "skin" in r] and v["receipt"]["limb_reference"]["skin_showthrough"]["state"] == "PASS"
    assert "crouch_out" in v["receipt"]["limb_reference"]["skin_showthrough"]["poses_measured"]
    _set_meta(tree, (tree["assets"] / "Source" / "av.fbx.meta").read_text(encoding="utf-8") + chr(10) + "# changed" + chr(10))
    assert [r for r in _certify(tree, feature="motion")["refusals"] if "the importer settings changed since" in r]


def _show_state(tree):  # noqa: F811
    from factory.avatar import humantest as H
    return H.limb_reference_facts(tree["root"], tree["manifest"])["skin_showthrough"]


def test_r2_an_empty_report_with_a_clean_verdict_string_is_not_a_pass(tree):  # noqa: F811
    """Codex review at f25d0cb1, reproduced case 1: `poses: {}` and a clean verdict string was accepted.  The old record shape, and a new one emptied of its poses or of
    one pose's measurement, are all UNVERIFIED; the complete record is the passing control."""
    _leg_record(tree, ok=True, showthrough=None)
    src = tree["assets"] / "Source"
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    _write(tree["root"] / "builds" / "_avatar" / "av" / "skin-showthrough.json",
           {"schema": "af-skin-showthrough/1", "poses": {}, "bound": {"model_sha256": sha(src / "av.fbx"), "meta_sha256": sha(src / "av.fbx.meta")},
            "verdict": {"status": "NO_SHOWTHROUGH_IN_MEASURED_POSES", "limit_cm2": 1.0, "problems": []}})
    st = _show_state(tree)
    assert st["state"] == "UNVERIFIED" and "measure again" in st["why"]
    rec = _show_record(tree)
    assert _show_state(tree)["state"] == "PASS"                                                    # control
    _show_record(tree, poses={})
    assert _show_state(tree)["state"] == "UNVERIFIED" and "carry no measurement" in _show_state(tree)["why"]
    one = dict(rec["poses"]); one["crouch_out"] = {"through_cloth": {}}
    _show_record(tree, poses=one)
    assert _show_state(tree)["state"] == "UNVERIFIED" and "crouch_out" in _show_state(tree)["why"]
    _show_record(tree, covered_at_rest={"triangles": 0, "area_cm2": 0.0})
    assert _show_state(tree)["state"] == "UNVERIFIED" and "no covered skin at rest" in _show_state(tree)["why"]


def test_r2_a_clean_verdict_string_over_failing_pose_data_is_a_failure(tree):  # noqa: F811
    _leg_record(tree, ok=True, showthrough=None)
    rec = _show_record(tree, status="FAIL")
    _show_record(tree, status="FAIL", verdict={"status": "NO_SHOWTHROUGH_IN_MEASURED_POSES", "limit_cm2": 1.0, "problems": []})
    st = _show_state(tree)
    assert st["state"] == "FAIL" and "crouch_out" in st["why"] and rec["verdict"]["status"] == "FAIL"


@pytest.mark.parametrize("what, words", [("prefab", "the measured prefab"), ("controller", "the controller that drives the correctives"), ("model", "model"), ("report", "is not the one that was measured")])
def test_r2_a_clean_record_stops_counting_when_what_it_measured_changes(tree, what, words):  # noqa: F811
    """Codex review at f25d0cb1, reproduced case 2: the prefab changed and the old clothing measurement still passed.  The same for the corrective controller, the model
    and the dump run's own report.  Control: untouched, the record passes."""
    _leg_record(tree, ok=True, showthrough=None)
    _show_record(tree)
    assert _show_state(tree)["state"] == "PASS"
    target = {"prefab": tree["project"] / tree["manifest"]["unity"]["prefab"], "controller": tree["project"] / CTRL, "model": tree["assets"] / "Source" / "av.fbx",
              "report": tree["root"] / "builds" / "_avatar" / "av" / "regression" / "dump" / "garment.json"}[what]
    target.write_bytes(target.read_bytes() + b" changed")
    st = _show_state(tree)
    assert st["state"] == "UNVERIFIED" and words in st["why"], st


@pytest.mark.parametrize("change, words", [({"measurement": None}, "another version of the measurement"), ({"dump_evidence": None}, "carries no inputs receipt")])
def test_r2_a_record_without_its_measurement_settings_or_its_dump_run_is_unverified(tree, change, words):  # noqa: F811
    _leg_record(tree, ok=True, showthrough=None)
    _show_record(tree, **change)
    st = _show_state(tree)
    assert st["state"] == "UNVERIFIED" and words in st["why"]


def test_r2_other_settings_or_an_incomplete_dump_run_are_unverified(tree):  # noqa: F811
    from tools.phase import skin_showthrough as SS
    _leg_record(tree, ok=True, showthrough=None)
    rec = _show_record(tree)
    m = dict(rec["measurement"]); m["options"] = dict(m["options"], hem_m=0.2)
    _show_record(tree, measurement=m)
    assert "other measurement settings" in _show_state(tree)["why"]
    ev = dict(rec["dump_evidence"]); ev["run"] = dict(ev["run"], status="FAILED", exit_code=1)
    _show_record(tree, dump_evidence=ev)
    assert "did not complete" in _show_state(tree)["why"]
    ev = dict(rec["dump_evidence"]); ev["files"] = {k: v for k, v in ev["files"].items() if not k.startswith("crouch_out")}
    _show_record(tree, dump_evidence=ev)
    assert "did not produce every required pose" in _show_state(tree)["why"] and "crouch_out" in _show_state(tree)["why"]
    assert "crouch_out" in SS.REQUIRED_POSES and "proxy_crouch_still" in SS.REQUIRED_POSES


@pytest.mark.real_stance
def test_r1_an_unreadable_model_leaves_the_stance_unverified_and_motion_refused(tree):  # noqa: F811
    """Codex review at f25d0cb1, R1, reproduced: toy FBX bytes the bind reader cannot parse left leg_reference at PASS with the stance nested UNVERIFIED and no motion
    refusal.  The stance is now its own required fact: unreadable is UNVERIFIED and refuses; leg_reference is not touched by it."""
    from factory.avatar import humantest as H
    _leg_record(tree, ok=True)
    facts = H.limb_reference_facts(tree["root"], tree["manifest"])
    assert facts["leg_stance"]["state"] == "UNVERIFIED" and "FbxError" in facts["leg_stance"]["why"] and facts["leg_reference"]["state"] == "PASS"
    refusals = H._limb_reference_refusals({}, H.FEATURES["motion"], facts)
    assert [r for r in refusals if "stance of the stored reference pose is UNVERIFIED" in r]
    assert [r for r in _certify(tree, feature="motion")["refusals"] if "stance of the stored reference pose is UNVERIFIED" in r]
    assert [r for r in _certify(tree, feature="release")["refusals"] if "stance of the stored reference pose is UNVERIFIED" in r]


@pytest.mark.parametrize("state", ["PASS", "FAIL", "UNVERIFIED", "SOMETHING_ELSE"])
def test_r1_measured_pass_fail_and_missing_stance_are_three_different_things(tree, monkeypatch, state):  # noqa: F811
    from factory.avatar import humantest as H
    from factory.limbs import reference_pose_audit as RP
    _leg_record(tree, ok=True)
    monkeypatch.setattr(RP, "stance_against_model_file", lambda *a, **k: {"state": state, "why": "toy unreadable" if state not in ("PASS", "FAIL") else None,
                                                                           "problems": ["toy narrowed stance"] if state == "FAIL" else []})
    facts = H.limb_reference_facts(tree["root"], tree["manifest"])
    refusals = [r for r in H._limb_reference_refusals({}, H.FEATURES["motion"], facts) if "stance" in r or "stand" in r]
    assert facts["leg_reference"]["state"] == "PASS"                                         # the knee-bend fact is its own fact either way
    if state == "PASS":
        assert facts["leg_stance"]["state"] == "PASS" and not refusals
    elif state == "FAIL":
        assert facts["leg_stance"]["state"] == "FAIL" and len(refusals) == 1 and "does not stand as the model is built: toy narrowed stance" in refusals[0]
    else:
        assert facts["leg_stance"]["state"] == "UNVERIFIED" and len(refusals) == 1 and "UNVERIFIED" in refusals[0] and "toy unreadable" in refusals[0]


def test_r2a_an_older_dump_cannot_be_rebound_to_a_changed_outfit(tree):  # noqa: F811
    """Codex re-check at 2b009d8e, R2a, reproduced: after the prefab changed, calling the production build_record again with the SAME pose data and dump run but the new
    prefab hash made the gate fact PASS.  The dump step's own receipt now says what that run posed: a record whose inputs are not the receipt's is NOT_MEASURED when built
    and UNVERIFIED when consumed.  Control: a NEW dump run of the changed outfit (its own receipt) passes."""
    _leg_record(tree, ok=True, showthrough=None)
    _show_record(tree)
    assert _show_state(tree)["state"] == "PASS"
    prefab = tree["project"] / tree["manifest"]["unity"]["prefab"]
    prefab.write_bytes(prefab.read_bytes() + b" changed garment renderer / corrective bindings")
    assert _show_state(tree)["state"] == "UNVERIFIED"                                              # the old record
    rec = _show_record(tree, receipt=False, expect="NOT_MEASURED")                                # same dump run and receipt, today's prefab hash
    assert "posed another prefab" in rec["verdict"]["problems"][0]
    st = _show_state(tree)
    assert st["state"] == "UNVERIFIED" and "posed another prefab" in st["why"]
    _show_record(tree, receipt=False, expect="NOT_MEASURED", verdict={"status": "NO_SHOWTHROUGH_IN_MEASURED_POSES", "limit_cm2": 1.0, "problems": []})   # and with the verdict string forced clean
    assert _show_state(tree)["state"] == "UNVERIFIED"
    _show_record(tree)                                                                             # control: dumped again, receipt of the new run
    assert _show_state(tree)["state"] == "PASS"


@pytest.mark.parametrize("what", ["controller", "meta"])
def test_r2a_the_same_holds_for_the_controller_and_the_importer_settings(tree, what):  # noqa: F811
    _leg_record(tree, ok=True, showthrough=None)
    _show_record(tree)
    target = {"controller": tree["project"] / CTRL, "meta": tree["assets"] / "Source" / "av.fbx.meta"}[what]
    target.write_bytes(target.read_bytes() + b"\n# changed\n")
    _show_record(tree, receipt=False, expect="NOT_MEASURED")
    st = _show_state(tree)
    assert st["state"] == "UNVERIFIED" and "posed another %s" % what in st["why"]


def test_r2a_a_dump_without_a_receipt_or_with_a_receipt_of_another_run_is_unverified_and_the_receipt_needs_a_clean_run(tree):  # noqa: F811
    from tools.phase import skin_showthrough as SS
    _leg_record(tree, ok=True, showthrough=None)
    rec = _show_record(tree)
    run = tree["root"] / "builds" / "_avatar" / "av" / "regression" / "dump"
    ev = dict(rec["dump_evidence"]); ev["inputs_receipt"] = None
    _show_record(tree, dump_evidence=ev)
    assert "carries no inputs receipt" in _show_state(tree)["why"]
    doc = json.loads((run / SS.INPUTS_RECEIPT).read_text(encoding="utf-8")); doc["run_record_sha256"] = "f" * 64
    (run / SS.INPUTS_RECEIPT).write_text(json.dumps(doc), encoding="utf-8")
    ev = dict(rec["dump_evidence"]); ev["inputs_receipt"] = {"path": str(run / SS.INPUTS_RECEIPT), "sha256": hashlib.sha256((run / SS.INPUTS_RECEIPT).read_bytes()).hexdigest()}
    _show_record(tree, receipt=False, expect="NOT_MEASURED", dump_evidence=ev)
    assert "belongs to another dump run" in _show_state(tree)["why"]
    good = rec["inputs"]
    with pytest.raises(ValueError, match="changed while the dump ran"):
        SS.write_inputs_receipt(run, good, dict(good, prefab={"path": "x", "sha256": "0" * 64}))
    _write(run / "DONE.json", {"status": "FAILED", "exit_code": 1})
    with pytest.raises(ValueError, match="did not complete"):
        SS.write_inputs_receipt(run, good, good)


def test_r2b_a_report_cannot_set_its_own_acceptance_limit(tree):  # noqa: F811
    """Codex re-check at 2b009d8e, R2b, reproduced: 41 cm2 FAILS at the pipeline's 1 cm2; changing only the report's `measurement.limit_cm2` to 100 made it PASS.  The
    limit is the pipeline's (skin_showthrough.LIMIT_CM2); a record with any other, missing or non-numeric limit is UNVERIFIED, and a non-finite measurement is too.
    Controls: the untouched failing record is FAIL, the untouched clean record is PASS."""
    from tools.phase import skin_showthrough as SS
    _leg_record(tree, ok=True, showthrough=None)
    rec = _show_record(tree, status="FAIL")
    assert _show_state(tree)["state"] == "FAIL" and SS.LIMIT_CM2 == 1.0
    for bad in (100, 100.0, None, "1.0", float("inf"), True, 0.999):
        _show_record(tree, status="FAIL", measurement=dict(rec["measurement"], limit_cm2=bad))
        st = _show_state(tree)
        assert st["state"] == "UNVERIFIED" and "does not set its own limit" in st["why"], (bad, st)
    _show_record(tree, status="FAIL", measurement={k: v for k, v in rec["measurement"].items() if k != "limit_cm2"})
    assert _show_state(tree)["state"] == "UNVERIFIED"
    clean = _show_record(tree)
    assert _show_state(tree)["state"] == "PASS"
    for bad in (float("nan"), -1.0, "0.0", None):
        poses = json.loads(json.dumps(clean["poses"])); poses["crouch_out"]["through_cloth"]["worst_view_projected_cm2"] = bad
        doc = dict(clean, poses=poses)
        _write(tree["root"] / "builds" / "_avatar" / "av" / "skin-showthrough.json", json.dumps(doc).encode("utf-8"))
        st = _show_state(tree)
        assert st["state"] == "UNVERIFIED" and "crouch_out" in st["why"], (bad, st)
