"""A saved full-replay summary cannot stand in for current, bound evidence."""
import hashlib
import json
from pathlib import Path

import pytest

from tools.phase import intent_plan as IP
from tools.phase import repair_bound as RB
from tools.phase import repair_launch_gate as RLG
from tools.phase import trousers_full_replay as FULL
from tests.unit.pipeline.test_postfit_replay_acceptance import _record_report
from tests.unit.pipeline.test_repair_launch_gate import _binding, _runs, SCRIPT
from tests.unit.pipeline.test_trousers_full_replay import _qualified_full_report
from tests.unit.pipeline import test_visual_review as TVR
from tests.unit.pipeline.test_visual_review import approved_references      # noqa: F401  (autouse fixture)
from tools.phase import s6t_checks as CK, visual_review as VR


@pytest.fixture
def bound_report(monkeypatch, tmp_path):
    binding = _binding(tmp_path, preconditions=(("postfit-replay-passed", "full-replay"),))
    binding["preconditions"][0]["replay_schema"] = FULL.SCHEMA
    (tmp_path / RLG.BINDING).write_text(json.dumps({"schema": RLG.SCHEMA, "bindings": [binding]}))
    disposition = tmp_path / binding["disposition"]["path"]
    document = json.loads(disposition.read_text())
    document["replay_schema"] = FULL.SCHEMA
    disposition.write_text(json.dumps(document))
    paths = {}
    for name in ("generation", "body", "body_parts", "source_binding", "allocation", "sheet_contract", "sheet_image", "intent", "component_plan", "lobe_seeds"):
        path = tmp_path / (name + ".bin")
        path.write_bytes(name.encode())
        paths[name] = path
    monkeypatch.setattr(FULL, "input_paths", lambda kw, repo_root=None: paths)
    for name in FULL.REQUIRED_CODE:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# synthetic implementation\n")
    report = json.loads(json.dumps(_qualified_full_report()).replace("a" * 64, TVR.CAND))        # the candidate whose bytes the registry fixtures know
    report.update(kind=FULL.KIND, git_head="c" * 40, authorization=FULL.authorization_snapshot(tmp_path),
                  inputs=FULL._bind(paths), code=FULL._bind(FULL.code_paths(tmp_path)))
    intent = {"path": "intent.bin", "sha256": report["inputs"]["intent"]["sha256"],
              "plan_binding": {"component_plan": "component_plan.bin", "component_plan_sha256": report["inputs"]["component_plan"]["sha256"], "intent_records": ["intent.bin"]}}
    report["parameters"] = {"piece": "trousers", "glb": str(paths["generation"]), "body_npz": str(paths["body"]),
                            "out": str(tmp_path / "never-written"), "budget": 10500, "hybrid": {"source_fit": True}, "intent": intent}
    report["invocation_sha256"] = FULL.invocation_fingerprint(report["parameters"])
    receipt = report["receipt"]
    receipt.update(piece="trousers", source_path=str(paths["generation"]), source_sha256=report["inputs"]["generation"]["sha256"], intent=intent)
    report["receipt_sha256"] = hashlib.sha256(FULL._json(receipt).encode()).hexdigest()
    report["measurements"]["candidate"].update(piece="trousers", derivation_sha256=report["receipt_sha256"])
    report["measurements"]["landmarks"] = {"z_cuff": .1, "z_crotch": .8, "leg": .7}
    current_intent = {"authority": {"source": report["inputs"]["generation"]}, "identity": {"body": report["inputs"]["body"]}}
    monkeypatch.setattr(IP, "verify_receipt_intent", lambda *a, **k: {"status": "BOUND", "intent": current_intent})
    return report


@pytest.fixture
def reviewed_report(bound_report, tmp_path, monkeypatch):
    monkeypatch.setattr(TVR, "LIN", CK.VISUAL_LINEAGE)
    for v in VR.REQUIRED_VIEWS:                                                  # the coarse visual review of exactly this candidate, recorded in the registry the gate reads
        TVR._review(tmp_path, v)
    return bound_report


_MATCHING = object()


def enforce(tmp_path, report, extra=(), invocation=_MATCHING):
    row = _record_report(tmp_path, report)
    row["logical_key"] = "full-replay"
    store = RB.AttemptStore()
    try:
        digest = FULL.invocation_fingerprint(report["parameters"]) if invocation is _MATCHING else invocation
        return RLG.enforce(SCRIPT, tmp_path, lambda: [row, *extra], store, invocation_sha256=digest)
    finally:
        assert store.read() == []


def test_current_full_replay_can_satisfy_an_explicit_full_replay_precondition(tmp_path, reviewed_report):
    result = enforce(tmp_path, reviewed_report)
    assert result["preconditions_open"] == [] and result["local_remaining"] == 2
    assert reviewed_report["measurements"]["gates"]["visual_review"] is False


def test_a_full_replay_with_every_number_green_cannot_open_the_launch_without_a_review_of_its_bytes(tmp_path, bound_report):
    with pytest.raises(RLG.LaunchRefused, match="NOT_QUALIFIED_VISUAL_UNVERIFIED"):
        enforce(tmp_path, bound_report)


@pytest.mark.record_not_live
@pytest.mark.parametrize("target", ["generation", "body", "intent", "component_plan", "lobe_seeds", "code", "binding", "disposition"])
def test_current_bytes_are_required_even_when_the_saved_summary_claims_qualified(tmp_path, bound_report, target):
    bound_report["qualification"] = {"qualified_for_attempt": True, "problems": []}
    path = {"code": tmp_path / "tools/phase/s6_profile.py", "binding": tmp_path / RLG.BINDING,
            "disposition": tmp_path / "docs/disp.json"}.get(target)
    if path is None:
        path = Path(bound_report["inputs"][target]["path"])
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(RLG.LaunchRefused, match="live bytes differ"):
        enforce(tmp_path, bound_report)


@pytest.mark.record_not_live
@pytest.mark.parametrize("change,match", [
    (lambda r: r.pop("authorization"), "disposition"),
    (lambda r: r["authorization"].update(lineage="foreign"), "lineage"),
    (lambda r: r["authorization"]["disposition"].update(path="another.json"), "disposition"),
    (lambda r: r["inputs"].pop("body"), "body"),
    (lambda r: r["code"].pop("tools/phase/garment_support.py"), "garment_support"),
    (lambda r: r["receipt"].update(source_sha256="f" * 64), "receipt"),
    (lambda r: r["parameters"].update(glb="other.glb"), "generation"),
    (lambda r: r["measurements"].update(landmarks=None), "landmarks"),
    (lambda r: r["measurements"].pop("unmeasured"), "unmeasured"),
    (lambda r: r["measurements"]["T2_cuff_rings"]["L"].update(status="UNMEASURED"), "T2_cuff_rings"),
    (lambda r: r["measurements"].update(T1_rim_census=[]), "T1_rim_census"),
    (lambda r: r.update(replay_completed=False), "incomplete"),
])
def test_missing_or_inconsistent_full_evidence_is_refused(tmp_path, bound_report, change, match):
    change(bound_report)
    bound_report["qualification"] = {"qualified_for_attempt": True, "problems": []}
    with pytest.raises(RLG.LaunchRefused, match=match):
        enforce(tmp_path, bound_report)


@pytest.mark.record_not_live
@pytest.mark.parametrize("gate", FULL.PRA.REQUIRED)
def test_fabricated_qualified_summary_cannot_replace_required_results(tmp_path, bound_report, gate):
    bound_report["measurements"].pop("T4_push" if gate == "T4_push_cap" else gate)
    bound_report["qualification"] = {"qualified_for_attempt": True, "problems": []}
    with pytest.raises(RLG.LaunchRefused, match=gate):
        enforce(tmp_path, bound_report)


@pytest.mark.record_not_live
def test_full_replay_cannot_satisfy_the_legacy_prefit_precondition_implicitly(tmp_path, bound_report):
    path = tmp_path / RLG.BINDING
    document = json.loads(path.read_text())
    document["bindings"][0]["preconditions"][0].pop("replay_schema")
    path.write_text(json.dumps(document))
    bound_report["authorization"] = FULL.authorization_snapshot(tmp_path)
    with pytest.raises(RLG.LaunchRefused, match="schema"):
        enforce(tmp_path, bound_report)


@pytest.mark.record_not_live
def test_current_disposition_must_explicitly_cover_full_upstream_replay(tmp_path, bound_report):
    path = tmp_path / "docs/disp.json"
    document = json.loads(path.read_text())
    document.pop("replay_schema")
    path.write_text(json.dumps(document))
    bound_report["authorization"] = FULL.authorization_snapshot(tmp_path)
    with pytest.raises(RLG.LaunchRefused, match="disposition.*schema"):
        enforce(tmp_path, bound_report)


def test_explicit_full_upstream_precondition_id_selects_full_evidence(tmp_path, reviewed_report):
    path = tmp_path / RLG.BINDING
    document = json.loads(path.read_text())
    precondition = document["bindings"][0]["preconditions"][0]
    precondition.update(id="full-upstream-replay-passed")
    precondition.pop("replay_schema")
    path.write_text(json.dumps(document))
    reviewed_report["authorization"] = FULL.authorization_snapshot(tmp_path)
    assert enforce(tmp_path, reviewed_report)["preconditions_open"] == []


@pytest.mark.record_not_live
def test_an_unchanged_old_copy_of_code_does_not_hide_changed_current_code(tmp_path, bound_report):
    current = tmp_path / "tools/phase/s6_profile.py"
    old = tmp_path / "old-profile.py"
    old.write_bytes(current.read_bytes())
    bound_report["code"]["tools/phase/s6_profile.py"]["path"] = str(old)
    current.write_bytes(current.read_bytes() + b"# changed\n")
    with pytest.raises(RLG.LaunchRefused, match="replay code tools/phase/s6_profile.py: live bytes differ"):
        enforce(tmp_path, bound_report)


@pytest.mark.record_not_live
def test_changed_pinned_report_cannot_authorize_a_launch(tmp_path, bound_report):
    row = _record_report(tmp_path, bound_report)
    row["logical_key"] = "full-replay"
    Path(row["subject"]["path"]).write_text("{}")
    with pytest.raises(RLG.LaunchRefused, match="replay evidence: live bytes differ"):
        RLG.enforce(SCRIPT, tmp_path, lambda: [row], RB.AttemptStore(), invocation_sha256=bound_report["invocation_sha256"])


@pytest.mark.record_not_live
def test_full_replay_note_from_an_earlier_cycle_is_not_current_authority(tmp_path, bound_report):
    binding = RLG.binding_for(SCRIPT, tmp_path)
    binding["baseline_seq"] = 2
    row = _record_report(tmp_path, bound_report)
    row["logical_key"] = "full-replay"
    status = RLG.status(binding, tmp_path, lambda: [row], RB.AttemptStore())
    assert status["preconditions_open"] == ["postfit-replay-passed"]


@pytest.mark.record_not_live
def test_current_intent_is_rechecked_not_trusted_from_measurement_status(monkeypatch, tmp_path, bound_report):
    monkeypatch.setattr(IP, "verify_receipt_intent", lambda *a, **k: {"status": "MISMATCH", "reasons": ["fixture changed plan"]})
    with pytest.raises(RLG.LaunchRefused, match="current intent"):
        enforce(tmp_path, bound_report)


@pytest.mark.record_not_live
def test_a_current_replay_does_not_add_an_attempt_or_reset_the_existing_allowance(tmp_path, bound_report):
    with pytest.raises(RLG.LaunchRefused, match="used up: 2 of 2"):
        enforce(tmp_path, bound_report, _runs(2, 3))


def test_read_only_status_checks_evidence_without_authorizing_an_invocation(tmp_path, reviewed_report):
    row = _record_report(tmp_path, reviewed_report)
    row["logical_key"] = "full-replay"
    binding = RLG.binding_for(SCRIPT, tmp_path)
    result = RLG.status(binding, tmp_path, lambda: [row], RB.AttemptStore())
    assert result["preconditions_open"] == []
    with pytest.raises(RLG.LaunchRefused, match="invocation"):
        enforce(tmp_path, reviewed_report, invocation=None)


@pytest.mark.record_not_live
@pytest.mark.parametrize("change", [
    lambda kw: kw.update(budget=10000),
    lambda kw: kw.update(profile_over={"axis_policy": "transfer_body"}),
    lambda kw: kw.update(env={"knots": [[.5, .2], [.9, .01]]}),
    lambda kw: kw.update(params={"clear_m": .0001}),
    lambda kw: kw.update(body_npz="other-body.npz"),
])
def test_changed_effective_invocation_is_refused_before_any_attempt(tmp_path, bound_report, change):
    kw = json.loads(json.dumps(bound_report["parameters"]))
    change(kw)
    with pytest.raises(RLG.LaunchRefused, match="invocation"):
        enforce(tmp_path, bound_report, invocation=FULL.invocation_fingerprint(kw))


def test_invocation_fingerprint_normalizes_arrays_defaults_and_excludes_only_output_and_execution_mode(bound_report):
    kw = bound_report["parameters"]
    first = {**kw, "env": {"knots": ((.5, .2), (.9, .01))}}
    second = {**kw, "env": {"knots": [[.5, .2], [.9, .01]]}, "out": "another-output", "dry_run": True, "preflight": False, "params": None}
    assert FULL.invocation_fingerprint(first) == FULL.invocation_fingerprint(second)


@pytest.mark.record_not_live
def test_forged_saved_invocation_digest_cannot_hide_a_changed_report_parameter(tmp_path, bound_report):
    bound_report["parameters"]["budget"] = 10000
    with pytest.raises(RLG.LaunchRefused, match="invocation"):
        enforce(tmp_path, bound_report, invocation=bound_report["invocation_sha256"])


@pytest.mark.record_not_live
@pytest.mark.parametrize("digest", [None, "f" * 64])
def test_writer_gate_passes_invocation_to_allowance_gate_before_run_started(monkeypatch, tmp_path, bound_report, digest):
    from tools.phase import writer_gate as WG
    row = _record_report(tmp_path, bound_report)
    row["logical_key"] = "full-replay"
    monkeypatch.setattr(RLG, "_events", lambda *a: lambda: [row])
    monkeypatch.setattr(RLG, "_store", lambda *a: RB.AttemptStore())
    monkeypatch.setattr(WG, "classify", lambda *a: {"class": "visible_geometry"})
    started = []
    monkeypatch.setattr(WG, "_run_started", lambda *a: started.append(a))
    with pytest.raises(WG.GateRefused, match="invocation"):
        WG.begin(SCRIPT, repo_root=tmp_path, invocation_sha256=digest,
                 derivation={"kind": "SOURCE_SURFACE_RETOPOLOGY", "source_sha256": "a" * 64})
    assert started == []
