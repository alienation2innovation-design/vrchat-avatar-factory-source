"""The Relay baseline producer's records (Option B): exact roles and the NEW record/receipt fields, the synthetic-control location rule, and the stage wrapper's refusals.

Scratch repo only (the scaffold of test_face_records_live.py): stand-in plan/writer receipts, tiny scaffold tool files, a committed-registry stand-in.  No Relay hash, no Blender, no Unity, and the real
registry stays EMPTY.  Every negative is a record that WOULD fool a reader that believed what it saw.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from factory.qa import face_assembly as FA
from factory.qa import face_producer_record as REC
from factory.qa import face_records as FR
from factory.qa import operation_ledger as OL
from tests.unit.chronicle.region_glb import NODES_COMPLETE, make_glb
from tests.unit.qa import face_fixtures as FX
from tests.unit.qa import test_face_records_live as T
from tests.unit.qa.test_face_records_live import repo  # noqa: F401  (fixture)

REGISTRATION = {"kind": "budget_to_source", "registration_id": "5" * 64, "scale": 0.9519, "matrix": [[0.9519, 0, 0, 0], [0, 0.9519, 0, 0], [0, 0, 0.9519, 0], [0, 0, 0, 1]]}
PROOF = {"identical": True, "vertices_identical": True, "faces_identical": True, "uv_identical": True, "normals_as_declared_identical": True, "window_normals_identical": True, "material_assignment_identical": True, "reconstructed_images_identical": True}
TOOL = {"name": "scaffold-producer", "version": "1", "code_sha256": "a" * 64, "code_files": ["x"], "registered": True}
BASE = "builds/_work/relay-v1"


def make_result(root, pair, *, synthetic=False, tag="cand", **over):
    """What Worker A's `produce` returns, for scaffold files in `root`."""
    root = Path(root)
    d = root / BASE / ("synthetic-control" if synthetic else "") / tag
    d.mkdir(parents=True, exist_ok=True)
    cand = d / "face.glb"
    csha = FX.scaffold_candidate(cand)
    recon = FX.scaffold_reconstruction(cand, source_sha=T.SRC, interface_sha=T.IFACE, registration_id=REGISTRATION["registration_id"], synthetic=synthetic)
    pk = {}
    for side in ("left", "right"):
        mp = d / f"{side}-index-map.npz"
        mp.write_bytes(b"index-map-" + side.encode())
        pk[side] = {"path": T._rel(root, pair[side][0]), "sha256": pair[side][1], "index_map_path": T._rel(root, mp), "index_map_sha256": hashlib.sha256(mp.read_bytes()).hexdigest()}
    res = {"candidate_path": T._rel(root, cand), "candidate_sha256": csha, "source": {"path": T.SRC_PATH, "sha256": T.SRC}, "interface_sha256": T.IFACE, "packets": pk,
           "registration": copy.deepcopy(REGISTRATION), "protected_region_proof": copy.deepcopy(PROOF), "control_set_hash": T.CTRL, "synthetic_control": synthetic,
           "result_kind": "COMPLETE_ASSEMBLY_REVIEW_REQUIRED", "appearance_authority": "MESHY_SOURCE", "interface_role": "APPROVED_DERIVATIVE_TOPOLOGY_CARRIER",
           "reconstruction": recon}
    res.update(over)
    return res


def write(root, result, *, tag="out", synthetic=None, **over):
    synthetic = result.get("synthetic_control", False) if synthetic is None else synthetic
    d = Path(root) / BASE / ("synthetic-control" if synthetic else "") / tag
    kw = dict(interface_path=T.IFACE_PATH, product="relay", lineage="relay-v1", plan_id=T.PLAN, writer_id=T.WRITER, operation_id="op-1",
              record_path=d / "op.json", invocation_path=d / "inv.json", receipt_path=d / "receipt.json", tool=TOOL)
    kw.update(over)
    return REC.write_producer_records(root, result, **kw), kw


@pytest.fixture
def good(repo):
    pair = T._accepted_pair(repo)
    result = make_result(repo, pair)
    refs, kw = write(repo, result)
    rec = json.loads((repo / refs["record"]["path"]).read_text("utf-8"))
    rcp = json.loads((repo / refs["receipt"]["path"]).read_text("utf-8"))
    return SimpleNamespace(repo=repo, pair=pair, result=result, refs=refs, kw=kw, rec=rec, rcp=rcp)


# ------------------------------------------------------------------ the positive path
def test_the_scaffold_result_writes_three_schema_valid_documents_bound_by_hash(good):
    r = good.repo
    assert FA.validate(good.rec, "af-operation-record") == [] and FA.validate(good.rcp, "face-producer-receipt") == []
    assert REC.record_problems(good.rec) == [] and REC.receipt_problems(good.rcp, good.rec) == []
    assert REC.receipt_extension_problems(r, r / good.refs["receipt"]["path"]) == []
    assert good.rec["invocation"] == good.refs["invocation"] and good.rcp["operation_record"] == good.refs["record"]
    for k in ("invocation", "record", "receipt"):
        assert hashlib.sha256((r / good.refs[k]["path"]).read_bytes()).hexdigest() == good.refs[k]["sha256"]
    assert [i["role"] for i in good.rec["inputs"]] == ["source", "left_packet", "right_packet", "interface"] and [o["role"] for o in good.rec["outputs"]] == ["candidate"]


def test_the_receipt_carries_the_option_b_binding(good):
    rcp, res = good.rcp, good.result
    assert rcp["source"] == {"path": T.SRC_PATH, "sha256": T.SRC} and rcp["source_sha256"] == T.SRC
    assert rcp["interface_sha256"] == T.IFACE and rcp["interface_role"] == "APPROVED_DERIVATIVE_TOPOLOGY_CARRIER" and rcp["appearance_authority"] == "MESHY_SOURCE"
    assert rcp["index_maps"]["left"]["sha256"] == res["packets"]["left"]["index_map_sha256"] and rcp["index_maps"]["right"]["sha256"] == res["packets"]["right"]["index_map_sha256"]
    assert rcp["registration"] == REGISTRATION and rcp["protected_region_proof"]["identical"] is True and rcp["synthetic_control"] is False
    assert good.rec["parameters"]["index_maps"]["left"]["sha256"] == rcp["index_maps"]["left"]["sha256"]


def test_the_records_are_deterministic_bytes(good):
    r, res = good.repo, good.result
    before = {k: (r / good.refs[k]["path"]).read_bytes() for k in ("invocation", "record", "receipt")}
    again, _ = write(r, res, tag="out")                                  # same inputs, same paths -> byte-identical files and identical references
    assert again == good.refs and {k: (r / again[k]["path"]).read_bytes() for k in before} == before
    assert all(b.endswith(b"\n") and b"\r" not in b for b in before.values())


def test_tool_identity_comes_from_the_registry_entry_and_fails_closed_without_files(repo):
    ident = REC.tool_identity(repo)
    assert ident["registered"] is True and ident["name"] == "scaffold-producer" and ident["code_sha256"] == OL.code_sha(repo, FR.registered_tools(repo, "producer")[0])
    T.write_registry(repo, tools=[])                                   # empty reviewed registry -> default code files, which this scratch repo does not have
    with pytest.raises(REC.RecordRefused, match="code files are missing"):
        REC.tool_identity(repo)


# ------------------------------------------------------------------ the producer result: refused BEFORE anything is written
def _refuse(repo, pair, match, **over):
    result = make_result(repo, pair, **over)
    with pytest.raises(REC.RecordRefused, match=match):
        write(repo, result, tag="neg")
    assert not (Path(repo) / BASE / "neg").exists(), "a refusal must write nothing"


@pytest.mark.parametrize("over,match", [
    (dict(registration=None), "registration is missing"),
    (dict(registration={}), "registration is missing"),
    (dict(protected_region_proof=None), "protected_region_proof is missing"),
    (dict(protected_region_proof={}), "protected_region_proof is missing"),
    (dict(protected_region_proof={"identical": False}), "identical: true"),
    (dict(protected_region_proof={"identical": False, "vertices_identical": False, "faces_identical": False}), "identical: true"),
    (dict(protected_region_proof={"identical": True, "faces_identical": False}), r"faces_identical"),
    (dict(interface_role=""), "interface_role is missing"),
    (dict(appearance_authority=None), "appearance_authority is missing"),
    (dict(source={"path": T.SRC_PATH}), "source must be"),
    (dict(source={"path": T.SRC_PATH, "sha256": T.OTHER}), "source file .* hashes|different source"),         # sha mismatch vs the bytes on disk (the reconstruction evidence names the real source too)
    (dict(interface_sha256=T.OTHER), "interface file .* hashes"),
    (dict(candidate_sha256=T.OTHER), "candidate file .* hashes"),
    (dict(control_set_hash="short"), "control_set_hash is not a full"),
])
def test_a_result_that_cannot_support_the_option_b_record_is_refused_and_writes_nothing(good, over, match):
    _refuse(good.repo, good.pair, match, **over)


@pytest.mark.parametrize("side,key", [(s, k) for s in ("left", "right") for k in ("index_map_sha256", "index_map_path")])
def test_a_missing_index_map_binding_is_refused_per_side(good, side, key):
    result = make_result(good.repo, good.pair)
    del result["packets"][side][key]
    with pytest.raises(REC.RecordRefused, match=f"packets.{side}.{key}"):
        write(good.repo, result, tag="neg")


def test_an_index_map_whose_bytes_changed_is_refused(good):
    result = make_result(good.repo, good.pair)
    (good.repo / result["packets"]["left"]["index_map_path"]).write_bytes(b"swapped")
    with pytest.raises(REC.RecordRefused, match="left index map file"):
        write(good.repo, result, tag="neg")


def test_a_result_naming_a_third_packet_side_is_refused(good):
    result = make_result(good.repo, good.pair)
    result["packets"]["middle"] = dict(result["packets"]["left"])
    with pytest.raises(REC.RecordRefused, match="exactly the sides"):
        write(good.repo, result, tag="neg")


@pytest.mark.parametrize("key", list(REC.RESULT_KEYS))
def test_every_result_key_is_required(good, key):
    result = make_result(good.repo, good.pair)
    del result[key]
    with pytest.raises(REC.RecordRefused, match=key):
        write(good.repo, result, tag="neg")


# ------------------------------------------------------------------ the operation record: EXACT roles (a mutated copy of a good record)
def _mut(good, f):
    rec = copy.deepcopy(good.rec)
    f(rec)
    return REC.record_problems(rec)


@pytest.mark.parametrize("role", ["source", "left_packet", "right_packet", "interface"])
def test_a_missing_input_role_is_refused(good, role):
    probs = _mut(good, lambda r: r["inputs"].__delitem__([i["role"] for i in r["inputs"]].index(role)))
    assert any(f"input role '{role}' is missing" in p for p in probs)


@pytest.mark.parametrize("role", ["source", "left_packet", "right_packet", "interface"])
def test_a_duplicate_input_role_is_refused(good, role):
    probs = _mut(good, lambda r: r["inputs"].append(dict(next(i for i in r["inputs"] if i["role"] == role))))
    assert any(f"input role '{role}' is duplicated" in p for p in probs)


def test_an_extra_input_role_is_refused_even_when_its_hash_is_a_real_input(good):
    probs = _mut(good, lambda r: r["inputs"].append({"role": "second_interface", "path": T.IFACE_PATH, "sha256": T.IFACE}))
    assert any("'second_interface' is not allowed" in p for p in probs)


def test_an_unexpected_output_is_refused(good):
    probs = _mut(good, lambda r: r["outputs"].append({"role": "evidence", "path": good.rec["outputs"][0]["path"], "sha256": good.rec["outputs"][0]["sha256"]}))
    assert any("output role 'evidence' is not allowed" in p for p in probs)
    probs = _mut(good, lambda r: r["outputs"].append(dict(r["outputs"][0])))
    assert any("output role 'candidate' is duplicated" in p for p in probs)


def test_a_missing_candidate_output_is_refused_by_schema_and_roles(good):
    probs = _mut(good, lambda r: r["outputs"].clear())
    assert any("schema" in p for p in probs) and any("output role 'candidate' is missing" in p for p in probs)


def test_a_record_of_another_kind_or_stage_is_refused(good):
    assert any("not 'producer'" in p for p in _mut(good, lambda r: r.update(kind="fidelity")))
    assert any("not 'relay_baseline_assemble'" in p for p in _mut(good, lambda r: r.update(stage="relay_baseline_fidelity")))


@pytest.mark.parametrize("path,match", [
    (("parameters", "index_maps", "left"), r"index_maps\.left\.sha256 is missing"),
    (("parameters", "index_maps", "right"), r"index_maps\.right\.sha256 is missing"),
    (("parameters", "registration"), "parameters.registration is missing"),
    (("parameters", "protected_region_proof"), "protected_region_proof is missing"),
    (("parameters", "interface_role"), "interface_role is missing"),
    (("parameters", "control_set_hash"), "control_set_hash is missing"),
])
def test_a_record_missing_a_new_parameter_is_refused(good, path, match):
    def drop(r):
        cur = r
        for k in path[:-1]:
            cur = cur[k]
        del cur[path[-1]]
    assert any(re_match(match, p) for p in _mut(good, drop))


def re_match(pattern, text):
    import re
    return re.search(pattern, text) is not None


def test_a_record_whose_protected_proof_has_identical_false_is_refused(good):
    probs = _mut(good, lambda r: r["parameters"]["protected_region_proof"].update(identical=False, vertices_identical=False))
    assert any("identical: true" in p for p in probs) and any("vertices_identical" in p for p in probs)


# ------------------------------------------------------------------ the receipt: schema and agreement with its record
def _rmut(good, f):
    rcp = copy.deepcopy(good.rcp)
    f(rcp)
    return REC.receipt_problems(rcp, good.rec)


@pytest.mark.parametrize("field", ["source", "index_maps", "registration", "protected_region_proof", "interface_role"])
def test_each_new_receipt_field_is_required_by_the_schema(good, field):
    probs = _rmut(good, lambda r: r.pop(field))
    assert probs and any(field in p and "required" in p for p in probs)


def test_the_schema_refuses_a_malformed_new_field(good):
    cases = [lambda r: r["index_maps"].pop("left"), lambda r: r["index_maps"]["right"].update(sha256="abc"), lambda r: r.update(registration={}), lambda r: r.update(registration=None),
             lambda r: r["protected_region_proof"].update(identical=False), lambda r: r.pop("protected_region_proof"), lambda r: r["source"].pop("path"),
             lambda r: r["source"].update(sha256="nothex"), lambda r: r.update(interface_role="")]
    for f in cases:
        assert any(p.startswith("receipt schema:") for p in _rmut(good, f)), f


def test_a_source_sha_that_differs_from_the_receipts_own_source_sha_is_refused(good):
    assert any("receipt.source.sha256 differs" in p for p in _rmut(good, lambda r: r["source"].update(sha256=T.OTHER)))


def test_a_source_that_differs_from_the_operation_records_source_input_is_refused(good):
    probs = _rmut(good, lambda r: (r.update(source_sha256=T.OTHER), r["source"].update(sha256=T.OTHER)))
    assert any("differs from the operation record's source input" in p for p in probs)
    assert any("differs from the operation record's source input" in p for p in _rmut(good, lambda r: r["source"].update(path="builds/elsewhere/model.glb")))


def test_an_index_map_hash_that_differs_from_the_operation_record_is_refused(good):
    probs = _rmut(good, lambda r: r["index_maps"]["left"].update(sha256=T.OTHER))
    assert any("left index-map hash differs" in p for p in probs)


def test_registration_proof_and_role_must_equal_the_operation_records(good):
    assert any("registration differs" in p for p in _rmut(good, lambda r: r.update(registration={"kind": "other"})))
    assert any("interface_role differs" in p for p in _rmut(good, lambda r: r.update(interface_role="APPEARANCE_AUTHORITY")))
    assert any("protected_region_proof differs" in p for p in _rmut(good, lambda r: r["protected_region_proof"].update(extra="x")))


def test_a_receipt_input_list_must_have_the_exact_roles(good):
    assert any("receipt input role 'interface' is missing" in p for p in _rmut(good, lambda r: r["inputs"].pop()))
    assert any("not allowed" in p for p in _rmut(good, lambda r: r["inputs"].append({"role": "third_packet", "sha256": T.OTHER})))
    assert any("duplicated" in p for p in _rmut(good, lambda r: r["inputs"].append(dict(r["inputs"][0]))))


def test_a_receipt_whose_record_bytes_changed_is_refused_from_disk(good):
    p = good.repo / good.refs["record"]["path"]
    p.write_bytes(p.read_bytes() + b" ")
    assert any("not the record the receipt binds" in m for m in REC.receipt_extension_problems(good.repo, good.repo / good.refs["receipt"]["path"]))


# ------------------------------------------------------------------ synthetic controls
def test_a_synthetic_control_is_written_only_under_the_synthetic_directory_and_is_labelled(good):
    r = good.repo
    result = make_result(r, good.pair, synthetic=True, tag="s1")
    refs, _ = write(r, result, tag="s1")
    rcp = json.loads((r / refs["receipt"]["path"]).read_text("utf-8"))
    assert rcp["synthetic_control"] is True and "synthetic-control" in Path(refs["receipt"]["path"]).parts
    _doc, _sha, probs = FR.producer_receipt_problems(r, "relay", r / refs["receipt"]["path"])
    assert any("synthetic control is never Relay evidence" in p for p in probs)


def test_a_synthetic_control_cannot_write_under_a_real_product_record_path(good):
    result = make_result(good.repo, good.pair, synthetic=True, tag="s2")
    with pytest.raises(REC.RecordRefused, match="outside a 'synthetic-control' directory"):
        write(good.repo, result, tag="s2", synthetic=False)
    assert not (good.repo / BASE / "s2").exists()


def test_a_real_result_cannot_hide_under_the_synthetic_directory(good):
    result = make_result(good.repo, good.pair, tag="s3")
    with pytest.raises(REC.RecordRefused, match="not a synthetic control"):
        write(good.repo, result, tag="s3", synthetic=True)


# ------------------------------------------------------------------ the ledger still refuses what the record module cannot see
def test_the_ledger_refuses_an_extra_input_whose_hash_carries_a_standing_ruling(repo):
    pair = T._accepted_pair(repo)
    extra = repo / "builds/_work/relay-v1/ruled-extra.bin"
    extra.write_bytes(b"ruled-bytes")
    esha = hashlib.sha256(b"ruled-bytes").hexdigest()
    T._rule(repo, esha)
    cand, csha = T._candidate(repo)
    with pytest.raises(OL.LedgerRefused) as ei:
        T._producer_receipt(repo, pair, cand, csha, in_mod=lambda ins: ins + [T._item(repo, "ruled_extra", extra)])
    msg = str(ei.value)
    assert "'ruled_extra' is not allowed" in msg and "standing refusal ruling" in msg


# ------------------------------------------------------------------ the stage wrapper: refusals BEFORE produce runs
@pytest.fixture
def wrapper(repo, monkeypatch):
    from blender_scripts.authoring import relay_baseline_assemble as W
    calls = []
    pair = T._accepted_pair(repo)

    def fake_produce(**kw):
        calls.append(kw)
        return make_result(repo, pair, synthetic=kw["synthetic_control"], tag="w")
    import sys
    import types
    mod = types.ModuleType("factory.qa.face_producer")
    mod.produce = fake_produce
    monkeypatch.setitem(sys.modules, "factory.qa.face_producer", mod)
    import factory.qa
    monkeypatch.setattr(factory.qa, "face_producer", mod, raising=False)
    job = repo / BASE / "job.json"
    job.write_text(json.dumps({"product": "relay", "plan_id": T.PLAN, "writer_id": T.WRITER}), encoding="utf-8")

    def args(synthetic=False, out="w", **over):
        d = f"{BASE}/{'synthetic-control/' if synthetic else ''}{out}"
        ns = dict(job=T._rel(repo, job), source=T.SRC_PATH, interface=T.IFACE_PATH, left_packet=T._rel(repo, pair["left"][0]), right_packet=T._rel(repo, pair["right"][0]),
                  out_dir=d, control_set_hash=T.CTRL, af_operation_record=f"{d}/op.json", af_operation_invocation=f"{d}/inv.json", synthetic_control=synthetic, repo_root=None)
        ns.update(over)
        return SimpleNamespace(**ns)
    return SimpleNamespace(W=W, calls=calls, pair=pair, args=args, repo=repo)


def test_a_real_run_with_accepted_packets_produces_and_records(wrapper):
    out = wrapper.W.run(wrapper.args(), repo_root=wrapper.repo, operation_id="op-w")
    assert len(wrapper.calls) == 1 and out["synthetic_control"] is False and out["operation_id"] == "op-w"
    assert REC.receipt_extension_problems(wrapper.repo, wrapper.repo / out["receipt"]["path"]) == []
    assert callable(wrapper.calls[0]["eligibility"])


def test_a_real_run_with_an_unaccepted_packet_is_refused_before_produce(wrapper):
    T._gary(wrapper.repo, FR.GATE_REGION["left"], wrapper.pair["left"][1], FR.REJECT)       # Gary's latest answer voids the acceptance
    with pytest.raises(SystemExit, match="not currently REGION_ACCEPTED"):
        wrapper.W.run(wrapper.args(), repo_root=wrapper.repo, operation_id="op-w")
    assert wrapper.calls == []


def test_a_real_run_with_a_ruled_packet_or_foreign_interface_is_refused_before_produce(wrapper):
    foreign = wrapper.repo / "builds/_work/iface/other.glb"
    foreign.write_bytes(b"a different interface")
    with pytest.raises(SystemExit, match="exact Codex-reviewed topology interface"):
        wrapper.W.run(wrapper.args(interface=T._rel(wrapper.repo, foreign)), repo_root=wrapper.repo, operation_id="op-w")
    T._rule(wrapper.repo, wrapper.pair["right"][1])
    with pytest.raises(SystemExit, match="standing refusal ruling|REGION_ACCEPTED"):
        wrapper.W.run(wrapper.args(), repo_root=wrapper.repo, operation_id="op-w")
    assert wrapper.calls == []


def test_a_synthetic_run_outside_the_synthetic_directory_is_refused_before_produce(wrapper):
    with pytest.raises(SystemExit, match="outside a 'synthetic-control' directory"):
        wrapper.W.run(wrapper.args(synthetic=True, af_operation_record=f"{BASE}/w/op.json"), repo_root=wrapper.repo, operation_id="op-w")
    assert wrapper.calls == []


def test_a_synthetic_run_claims_no_live_eligibility_and_is_labelled(wrapper):
    out = wrapper.W.run(wrapper.args(synthetic=True), repo_root=wrapper.repo, operation_id="op-w")
    assert out["synthetic_control"] is True and wrapper.calls[0]["eligibility"] is None
    assert "synthetic-control" in Path(out["receipt"]["path"]).parts


def test_a_result_that_does_not_describe_the_given_inputs_is_refused(wrapper, monkeypatch):
    import factory.qa.face_producer as FP
    real = FP.produce
    FP.produce = lambda **kw: {**real(**kw), "interface_sha256": T.OTHER}
    with pytest.raises(SystemExit, match="interface hash is not the hash of the file"):
        wrapper.W.run(wrapper.args(), repo_root=wrapper.repo, operation_id="op-w")


def test_a_result_kind_other_than_review_required_is_refused(wrapper):
    import factory.qa.face_producer as FP
    real = FP.produce
    FP.produce = lambda **kw: {**real(**kw), "result_kind": "VERIFIED_COMPLETE_BASELINE"}
    with pytest.raises(SystemExit, match="result_kind"):
        wrapper.W.run(wrapper.args(), repo_root=wrapper.repo, operation_id="op-w")


def test_the_wrapper_refuses_without_an_inherited_transaction(wrapper, monkeypatch):
    monkeypatch.delenv("AF_BLENDER_TRANSACTION", raising=False)
    from factory.supervisor.lease import LeaseError
    with pytest.raises(LeaseError):
        wrapper.W.main(["--job", "j", "--source", "s", "--interface", "i", "--left-packet", "l", "--right-packet", "r", "--out-dir", "o", "--control-set-hash", "c" * 64,
                        "--af-operation-record", "a", "--af-operation-invocation", "b"])
