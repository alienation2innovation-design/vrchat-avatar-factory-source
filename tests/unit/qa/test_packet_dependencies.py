"""Packet dependency refusals for the complete-face producer: every input the production depends on is bound by hash and re-checked, and each broken binding is a NAMED refusal.

Producer level on the SYNTHETIC world (never Relay evidence), and, where the live resolvers are involved, driven through the test_face_records_live scaffold
(a real Chronicle in tmp_path, real `region_accept` / `resolve_region_acceptance`, real `packet_guard` rulings).  Host only; no application.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from factory.chronicle.writer import Chronicle
from factory.dcc import relay_eye_author_export as X
from factory.qa import face_assembly as FA
from factory.qa import face_producer as FP
from factory.qa import face_records as FR
from tests.unit.qa import face_fixtures as FX
from tests.unit.qa import test_face_records_live as T
from tests.unit.qa.test_face_records_live import repo  # noqa: F401  (fixture)

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture()
def world(tmp_path):
    return FX.build_world(tmp_path / "repo")


def run(w, **over):
    return FP.produce(w["root"], **FX.produce_kwargs(w, **over))


def refused(w, match, **over):
    with pytest.raises(FP.ProducerRefused, match=match):
        run(w, **over)
    assert not (Path(w["out_dir"]) / FP.CANDIDATE_NAME).exists(), "a refused production must not leave a candidate"


def rule(root, sha, ruling="REJECTED", **extra):
    p = Path(root) / "avatar-projects" / "relay" / "candidate-rulings.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    cur = json.loads(p.read_text("utf-8")) if p.is_file() else {"schema": "af-relay-candidate-rulings/1", "rulings": []}
    cur["rulings"].append({"sha256": sha, "ruling": ruling, "basis": "test", "label": "t", **extra})
    p.write_text(json.dumps(cur), "utf-8")


# ------------------------------------------------------------------ the positive control and the format itself
def test_a_well_formed_packet_carries_every_binding(world):
    w = world
    for side in ("left", "right"):
        sc = json.loads(Path(w[side]).with_name(FP.SIDECAR_NAME).read_text("utf-8"))
        for k in FP.PRODUCER_FIELDS:
            assert k in sc, k
        assert sc["packet_format"] == "region-packet-index/1" and sc["interface_sha256"] == FX.sha_file(w["interface"]) and sc["source_sha256"] == w["source_sha"]
        assert sc["control_set_hash"] == w["control"] and sc["product"] == "relay" and sc["lineage"] == "relay-v1"
        marker = FP._Glb(w[side]).extras["region_packet"]
        for k in FP.PRODUCER_FIELDS:
            assert marker[k] == sc[k], k
        assert FA.validate(sc, "region-packet") == []
        assert X.index_map_binding_problems(w[side]) == []
    res = run(w)
    for side in ("left", "right"):
        p = res["packets"][side]
        assert p["index_map_content_sha256"] == json.loads(Path(w[side]).with_name(FP.SIDECAR_NAME).read_text("utf-8"))["index_map_sha256"]
        assert p["replaced_interface_faces"] == 50 and p["window_vertices"] == 36 and p["boundary_edges"] == 20


def test_the_schema_requires_the_producer_fields_only_for_the_indexed_format(world):
    sc = json.loads(Path(world["left"]).with_name(FP.SIDECAR_NAME).read_text("utf-8"))
    for k in ("index_map_sha256", "registration_id", "interface_sha256", "registration", "control_set_hash", "product", "lineage"):
        bad = {a: b for a, b in sc.items() if a != k}
        assert any(k in m for m in FA.validate(bad, "region-packet")), k
    legacy = {a: b for a, b in sc.items() if a not in FP.PRODUCER_FIELDS or a == "source_sha256"}
    assert FA.validate(legacy, "region-packet") == []                    # a v1 packet stays a valid (reviewable) region packet ...
    assert FA.validate(dict(sc, index_map_sha256="xyz"), "region-packet")


def test_a_v1_packet_without_the_indexed_format_is_not_producer_eligible(world):
    legacy = [k for k in FP.PRODUCER_FIELDS if k not in ("product", "lineage", "source_sha256", "control_set_hash")]
    sc = Path(world["left"]).with_name(FP.SIDECAR_NAME)
    doc = json.loads(sc.read_text("utf-8"))
    for k in legacy:
        doc.pop(k)
    sc.write_text(json.dumps(doc), "utf-8")
    refused(world, "packet_format")


def test_the_exporter_refuses_to_write_an_ineligible_packet_when_the_tool_demands_eligibility(world, tmp_path):
    d = FX.packet_data("left")
    face = dict(name=X.REGION_WINDOW_NODE, positions=d["pos"], normals=d["nrm"], uv=d["uv"], groups=[("budget", d["groups"]["budget"], "budget")], deltas=[d["delta"]])
    meta = dict(packet_kind=X.PACKET_KIND, authored_sides=["left"], result_kind="FOCUSED_DIAGNOSTIC_PENDING", certifiable=False, source_sha256=world["source_sha"],
                editable_regions=["left_eyeball"], protected_regions=["face_outside_window"])
    with pytest.raises(X.ExportRefused, match="producer-eligibility"):
        X.write_author_glb(tmp_path / "x.glb", face, [dict(d["eye"])], world["interface"], None, ["Blink"], "t", packet=meta, require_producer_fields=True)
    X.write_author_glb(tmp_path / "x.glb", face, [dict(d["eye"])], world["interface"], None, ["Blink"], "t", packet=meta)     # v1 callers are unchanged


def test_the_proposed_registration_record_recomputes_its_own_identity():
    rec = json.loads((REPO / "docs/afgen/relay-baseline/registration-record-proposal.json").read_text("utf-8"))
    assert rec["status"] == "PROPOSED_NOT_RATIFIED" and rec["evidence"]["gitignored"] is True
    assert FP.registration_problems(rec, source_sha256=rec["source_sha256"]) == []
    assert rec["registration_id"] == FP.registration_identity(rec["target_to_source_gltf"], source_sha256=rec["source_sha256"], target_sha256=rec["target_sha256"])
    assert rec["interface_sha256"] in {x["sha256"] for x in json.loads((REPO / FP.ASSEMBLY_CONTRACT).read_text("utf-8"))["interface_inputs"]}
    assert not (REPO / FP.REGISTRATION_RECORD).exists(), "the proposal must not be ratified by this worker"


# ------------------------------------------------------------------ missing sidecar field
@pytest.mark.parametrize("where", ["sidecar", "marker"])
@pytest.mark.parametrize("field", list(FP.PRODUCER_FIELDS))
def test_missing_sidecar_or_marker_field_is_refused_by_name(world, where, field):
    if where == "sidecar":
        sc = Path(world["right"]).with_name(FP.SIDECAR_NAME)
        doc = json.loads(sc.read_text("utf-8"))
        doc.pop(field)
        sc.write_text(json.dumps(doc), "utf-8")
    else:
        FX.rewrite_glb(world["right"], lambda js: js["asset"]["extras"]["region_packet"].pop(field))
        FX.rebind(world, "right")
    refused(world, f"right packet: the {'sidecar' if where == 'sidecar' else 'GLB marker'} lacks .*{field}")


@pytest.mark.parametrize("array", ["window_vertex_ids", "replaced_interface_faces", "boundary_directed_edges", "n_interface"])
def test_missing_declaration_array_is_refused_by_name(world, array):
    a = FX.npz_arrays(world, "left")
    a.pop(array)
    np.savez_compressed(Path(world["left"]).with_name(FP.INDEX_MAP_NAME), **a)
    FX.rebind(world, "left")
    refused(world, f"lacks the explicit declaration.*{array}")


def test_missing_index_map_or_report_file(world):
    Path(world["left"]).with_name(FP.INDEX_MAP_NAME).unlink()
    refused(world, "needs relay-eye-author.npz")
    FX.write_packet(world, "left")
    Path(world["right"]).with_name(FP.REPORT_NAME).unlink()
    refused(world, "needs relay-eye-author.npz and eye-author.json")


# ------------------------------------------------------------------ missing / stale index map
def test_stale_index_map_bytes_changed_after_the_sidecar(world):
    """The npz is rewritten with a different declaration AFTER the sidecar sealed its hash; the run report is re-bound so only the content binding is left to catch it."""
    a = FX.npz_arrays(world, "left")
    FX.rewrite_npz(world, "left", replaced_interface_faces=a["replaced_interface_faces"][:-1])
    refused(world, "stale or foreign index map")


def test_stale_index_map_vertex_order_changed_after_the_sidecar(world):
    a = FX.npz_arrays(world, "right")
    FX.rewrite_npz(world, "right", vertex_index_map=a["vertex_index_map"][::-1].copy())
    refused(world, "stale or foreign index map")


def test_stale_index_map_not_rebound_in_the_run_report(world):
    npz = Path(world["left"]).with_name(FP.INDEX_MAP_NAME)
    a = FX.npz_arrays(world, "left")
    a["window_vertex_ids"] = a["window_vertex_ids"][:-1]
    np.savez_compressed(npz, **a)                                        # bytes changed, report not re-bound
    refused(world, "index map hash mismatch")


def test_index_map_of_the_other_side_is_foreign(world):
    shutil.copyfile(Path(world["left"]).with_name(FP.INDEX_MAP_NAME), Path(world["right"]).with_name(FP.INDEX_MAP_NAME))
    FX.rebind(world, "right")
    refused(world, "right packet: .*(stale or foreign index map|index map size mismatch|rest_positions are not the packet)")


def test_exporter_binding_check_detects_a_stale_sidecar(world):
    assert X.index_map_binding_problems(world["left"]) == []
    FX.rewrite_npz(world, "left", n_interface=np.int64(FX.N + 1))
    assert X.index_map_binding_problems(world["left"])


# ------------------------------------------------------------------ explicit declarations are verified, never re-derived
def _declared(world, side, **changes):
    FX.rewrite_npz(world, side, **changes)
    FX.rebind_content(world, side)


def test_declared_replaced_faces_missing_a_window_face_leave_a_seam_hole(world):
    a = FX.npz_arrays(world, "left")
    _declared(world, "left", replaced_interface_faces=a["replaced_interface_faces"][1:])
    refused(world, "declared boundary_directed_edges are not the boundary|boundary is not the boundary of the interface faces it declares replaced")


def test_declared_boundary_that_is_not_the_boundary_of_the_declared_faces(world):
    a = FX.npz_arrays(world, "right")
    _declared(world, "right", boundary_directed_edges=a["boundary_directed_edges"][::-1][1:].copy())
    refused(world, "declared boundary_directed_edges are not the boundary of the declared replaced faces")


def test_declared_replaced_face_outside_the_declared_window(world):
    a = FX.npz_arrays(world, "left")
    far = int(FX.vid(0, 0) * 2)                                         # a face id far from the window
    ids = np.unique(np.concatenate([a["replaced_interface_faces"], [far]]))
    _declared(world, "left", replaced_interface_faces=ids)
    refused(world, "uses a vertex outside the declared window|boundary")


def test_declared_window_that_does_not_contain_the_mapped_vertices(world):
    a = FX.npz_arrays(world, "left")
    _declared(world, "left", window_vertex_ids=a["window_vertex_ids"][2:])
    refused(world, "its declared window does not contain|outside the declared window")


def test_declared_against_another_interface_vertex_count(world):
    _declared(world, "right", n_interface=np.int64(FX.N + 7))
    refused(world, "foreign interface")


@pytest.mark.parametrize("bad", ["unsorted", "duplicate", "out_of_range"])
def test_declared_ids_must_be_sorted_unique_and_in_range(world, bad):
    a = FX.npz_arrays(world, "left")
    f = a["replaced_interface_faces"]
    f = {"unsorted": f[::-1].copy(), "duplicate": np.concatenate([f, f[:1]]), "out_of_range": np.concatenate([f, [10 ** 7]])}[bad]
    _declared(world, "left", replaced_interface_faces=f)
    refused(world, "replaced_interface_faces must be sorted, unique")


def test_declares_no_replaced_faces(world):
    _declared(world, "left", replaced_interface_faces=np.zeros(0, np.int64), boundary_directed_edges=np.zeros((0, 2), np.int64))
    refused(world, "declares no replaced interface faces")


def test_a_released_window_vertex_still_used_by_a_preserved_face(world):
    """The window declares a vertex it does not map and does not replace faces around: a preserved face would use a vertex the window claims."""
    a = FX.npz_arrays(world, "left")
    outside = FX.vid(10, 6)
    _declared(world, "left", window_vertex_ids=np.sort(np.concatenate([a["window_vertex_ids"], [outside]])))
    refused(world, "released that a preserved interface face still uses")


def test_a_released_vertex_with_all_its_faces_replaced_is_allowed(world):
    """The exporter's `removed` input: interface faces the authoring deleted inside the window release their now-unused vertices."""
    names, T_if, _G, n = FP.interface_faces(world["interface"])
    assert n == FX.N and names == ["budget", "patch"]
    d = FX.packet_data("left")
    ids = X.interface_face_ids(world["interface"], T_if[:1])
    assert ids.tolist() == [0]
    decl = X.window_declaration(d["map"], world["interface"], [])
    assert decl["n_interface"] == FX.N and len(decl["replaced_interface_faces"]) == 50 and len(decl["boundary_directed_edges"]) == 20
    assert X.interface_faces_missing_from(world["interface"], T_if[1:]).tolist() == [T_if[0].tolist()]


# ------------------------------------------------------------------ foreign packets
def test_foreign_product_lineage_control_set_source_and_interface(world, tmp_path):
    FX.edit_sidecar(world, "left", product="lord-z")
    refused(world, "product is 'lord-z'")
    FX.edit_sidecar(world, "left", product="relay")
    FX.edit_marker(world, "right", lineage="relay-r1")
    refused(world, "lineage is 'relay-r1'")
    FX.edit_marker(world, "right", lineage="relay-v1")
    FX.edit_sidecar(world, "left", control_set_hash="9" * 64)
    refused(world, "another control set")
    FX.edit_sidecar(world, "left", control_set_hash=world["control"], source_sha256="8" * 64)
    refused(world, "differs from the source file")
    FX.edit_sidecar(world, "left", source_sha256=world["source_sha"], interface_sha256="7" * 64)
    refused(world, "foreign interface")


def test_a_packet_built_against_another_interface_file_is_foreign(world, tmp_path):
    other = Path(world["root"]) / "inputs" / "interface-other.glb"
    shutil.copyfile(world["interface"], other)
    FX.rewrite_glb(other, lambda js: js["asset"].__setitem__("generator", "another interface"))
    contract = Path(world["root"]) / FP.ASSEMBLY_CONTRACT
    doc = json.loads(contract.read_text("utf-8"))
    doc["interface_inputs"].append({"role": "eye_topology_interface", "sha256": FX.sha_file(other)})
    contract.write_text(json.dumps(doc), "utf-8")
    refused(world, "foreign interface", interface_path=other)


# ------------------------------------------------------------------ registration
def test_foreign_registration_packets_that_disagree(world):
    other = [list(r) for r in FX.MATRIX]
    other[0][3] = 0.5
    FX.write_packet(world, "right", registration_obj=FX.registration(world["source_sha"], matrix=other))
    refused(world, "different registration identities")


def test_registration_object_whose_identity_is_not_its_transform(world):
    reg = FX.registration(world["source_sha"])
    reg["target_to_source_gltf"] = [list(r) for r in reg["target_to_source_gltf"]]
    reg["target_to_source_gltf"][1][3] = 0.25                           # edited transform, the id still names the old one
    FX.write_packet(world, "left", registration_obj=reg, packet=dict(registration_id=reg["registration_id"]))
    refused(world, "not the hash of the transform bytes")


def test_registration_for_another_source(world):
    reg = FX.registration("5" * 64)
    FX.write_packet(world, "left", registration_obj=reg)
    FX.write_packet(world, "right", registration_obj=reg)
    refused(world, "registers another source")


def test_registration_identity_disagreeing_between_object_sidecar_and_marker(world):
    FX.edit_sidecar(world, "left", registration_id="3" * 64)
    refused(world, "registration object and registration_id disagree|disagree on registration_id")


def test_interface_glb_declaring_another_registration_is_foreign(tmp_path):
    other = [list(r) for r in FX.MATRIX]
    other[2][3] = 0.1
    w = FX.build_world(tmp_path / "w", interface_registration=FX.registration(FX.sha_file(tmp_path / "w" / "inputs" / "source.glb"), matrix=other)) if False else None
    w = FX.build_world(tmp_path / "w")
    FX.rewrite_glb(w["interface"], lambda js: js["asset"].__setitem__("extras", {"registration": FX.registration(w["source_sha"], matrix=other)}))
    contract = Path(w["root"]) / FP.ASSEMBLY_CONTRACT
    doc = json.loads(contract.read_text("utf-8"))
    doc["interface_inputs"] = [{"role": "eye_topology_interface", "sha256": FX.sha_file(w["interface"])}]
    contract.write_text(json.dumps(doc), "utf-8")
    for side in ("left", "right"):
        FX.write_packet(w, side)                                          # interface bytes changed: re-author both packets against it
    refused(w, "interface GLB declares another registration")


def _ratify(world, **over):
    rec = FX.registration(world["source_sha"])
    rec.update(over)
    p = Path(world["root"]) / FP.REGISTRATION_RECORD
    p.write_text(json.dumps(rec), "utf-8")
    return rec


def test_ratified_registration_record_must_match_the_packets(world):
    _ratify(world)
    assert "contracts/assembly/relay-registration.json" in run(world)["registration"]["origin"]
    shutil.rmtree(world["out_dir"])
    other = [list(r) for r in FX.MATRIX]
    other[0][0] = 0.9
    _ratify(world, **{k: v for k, v in FX.registration(world["source_sha"], matrix=other).items()})
    refused(world, "not the ratified record")


def test_ratified_registration_record_bound_to_another_interface(world):
    _ratify(world, interface_sha256="4" * 64)
    refused(world, "binds interface")


# ------------------------------------------------------------------ rulings (packet_guard rejection ruling on any hash the production depends on)
@pytest.mark.parametrize("what", ["packet", "index_map_file", "index_map_content", "interface", "source"])
def test_a_standing_ruling_on_any_dependency_refuses_the_production(world, what):
    w = world
    sha = {"packet": FX.sha_file(w["left"]), "index_map_file": FX.sha_file(Path(w["right"]).with_name(FP.INDEX_MAP_NAME)),
           "index_map_content": json.loads(Path(w["left"]).with_name(FP.SIDECAR_NAME).read_text("utf-8"))["index_map_sha256"],
           "interface": FX.sha_file(w["interface"]), "source": w["source_sha"]}[what]
    label = {"packet": "left packet", "index_map_file": "right index map file", "index_map_content": "left index map content", "interface": "interface", "source": "source"}[what]
    rule(w["root"], sha)
    refused(w, f"the {label} {sha[:12]} carries a standing refusal ruling")


@pytest.mark.parametrize("ruling", ["REJECTED", "SUPERSEDED", "NOT_IN_CHAIN"])
def test_every_refusing_ruling_kind_refuses(world, ruling):
    rule(world["root"], FX.sha_file(world["left"]), ruling)
    refused(world, ruling)


def test_a_justified_re_review_lifts_the_ruling_and_an_unjustified_one_does_not(world):
    sha = FX.sha_file(Path(world["left"]).with_name(FP.INDEX_MAP_NAME))
    rule(world["root"], sha)
    refused(world, "standing refusal ruling")
    rule(world["root"], sha, "RE_REVIEWED")                              # no who / why
    refused(world, "standing refusal ruling")
    rule(world["root"], sha, "RE_REVIEWED", by="Gary", reason="re-authored")
    assert run(world)["result_kind"] == "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"


# ------------------------------------------------------------------ eligibility returning problems (callable contract)
def test_eligibility_problems_are_refusals_named_by_side_and_hash(world):
    seen = []

    def elig(side, sha):
        seen.append((side, sha))
        return [f"{side} is not accepted", "second problem"] if side == "left" else []
    with pytest.raises(FP.ProducerRefused) as ei:
        run(world, eligibility=elig, synthetic_control=True)
    msg = str(ei.value)
    assert f"left packet {FX.sha_file(world['left'])[:12]} is not eligible: left is not accepted" in msg and "second problem" in msg
    assert sorted(s for s, _ in seen) == ["left", "right"]
    assert not (Path(world["out_dir"]) / FP.CANDIDATE_NAME).exists()


def test_eligibility_none_returned_is_not_a_pass_for_a_real_run(world):
    refused(world, "no eligibility resolver", synthetic_control=False, eligibility=None)


# ------------------------------------------------------------------ the LIVE resolvers (scaffold Chronicle; acceptance records; Gary's verdicts; rulings)
def _live_world(repo):
    """The synthetic producer world rooted in the scaffold repo, with the control set the accepted scaffold packets carry, plus the live eligibility resolver
    translated from the synthetic packets to the scaffold pair (the resolver is keyed by an accepted packet's hash; the synthetic packets can never be accepted)."""
    from blender_scripts.authoring import relay_baseline_assemble as W
    w = FX.build_world(repo)
    w["control"] = T.CTRL
    for side in ("left", "right"):
        FX.write_packet(w, side)
    pair = T._accepted_pair(repo)
    live = W.live_packet_eligibility(repo, "relay", T.CTRL)
    return w, pair, (lambda side, sha: live(side, pair[side][1]))


def test_live_resolver_accepts_the_accepted_pair(repo):
    w, pair, elig = _live_world(repo)
    assert elig("left", "x") == [] and elig("right", "x") == []
    assert run(w, eligibility=elig, control_set_hash=T.CTRL)["result_kind"] == "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"


def test_record_not_live__a_superseded_acceptance_voids_the_packet(repo):
    w, pair, elig = _live_world(repo)
    sha = pair["left"][1]
    ap = FR.resolve_verdict(repo, "relay", FR.GATE_REGION["left"], sha)["event_id"]
    Chronicle(repo, "relay").append("superseded", actor_type="lead", status="VERIFIED", subject={"sha256": sha}, logical_key="withdraw", supersedes=[ap])
    refused(w, "left packet .* is not eligible: the left packet .* is not currently REGION_ACCEPTED", eligibility=elig, control_set_hash=T.CTRL)


def test_record_not_live__a_later_gary_refusal_voids_the_packet(repo):
    w, pair, elig = _live_world(repo)
    T._gary(repo, FR.GATE_REGION["right"], pair["right"][1], FR.REJECT)
    refused(w, "right packet .* is not eligible: .*REJECTED", eligibility=elig, control_set_hash=T.CTRL)


def test_record_not_live__a_ruling_on_the_accepted_packet_voids_it_in_the_live_resolver(repo):
    w, pair, elig = _live_world(repo)
    T._rule(repo, pair["left"][1])
    refused(w, "left packet .* is not eligible: the left packet carries a standing refusal ruling", eligibility=elig, control_set_hash=T.CTRL)


def test_record_not_live__an_acceptance_made_for_another_control_set_is_not_this_runs(repo):
    from blender_scripts.authoring import relay_baseline_assemble as W
    w, pair, _ = _live_world(repo)
    other = W.live_packet_eligibility(repo, "relay", "e" * 64)
    refused(w, "is not eligible: the left acceptance was made against a different control set", eligibility=lambda side, sha: other(side, pair[side][1]), control_set_hash=T.CTRL)


def test_record_not_live__no_acceptance_record_at_all(repo):
    from blender_scripts.authoring import relay_baseline_assemble as W
    w, _pair, _ = _live_world(repo)
    live = W.live_packet_eligibility(repo, "relay", T.CTRL)
    refused(w, "is not currently REGION_ACCEPTED", eligibility=live, control_set_hash=T.CTRL)       # the synthetic packets have no region_accepted record
