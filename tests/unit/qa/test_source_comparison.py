"""Source comparison is current inspection evidence, never an aesthetic verdict."""
import copy
import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from factory.avatar import project as P
from factory.chronicle import iteration as IT
from factory.qa import source_comparison as SC


def save(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True).encode() if isinstance(value, (dict, list)) else value
    path.write_bytes(data)
    return {"path": name, "sha256": hashlib.sha256(data).hexdigest()}


@pytest.fixture
def packet(tmp_path):
    raw = {"id": "meshy_raw", **save(tmp_path, "raw.glb", b"raw source")}
    derivative = {"id": "remesh", **save(tmp_path, "remesh.glb", b"remesh")}
    parent = save(tmp_path, "parent.blend", b"parent")
    candidate = save(tmp_path, "candidate.blend", b"candidate")
    registration = save(tmp_path, "registration.json", {"measured": [1, 0, 0]})
    scope_doc = {"schema": SC.SCOPE_SCHEMA, "entries": [
        {"id": "lid", "source_id": "remesh", "object": "Body", "domain": "VERTEX",
         "indices": [0, 1, 2], "channels": ["position", "shape"]}]}
    scope = save(tmp_path, "scope.json", scope_doc)
    rows = [{"id": "whole", "basis": "RAW_SOURCE", "source_id": "meshy_raw",
             "coverage": "WHOLE_CHARACTER", "pose": {"name": "neutral", "state": {}},
             "view": "front", "render_mode": "textured", "landmarks": {"head": [0, 0, 0]}},
            {"id": "lid-rest", "basis": "RAW_SOURCE", "source_id": "meshy_raw",
             "coverage": "CHANGED_REGION", "pose": {"name": "neutral", "state": {}},
             "view": "oblique", "render_mode": "textured", "landmarks": {"lid": [0, 0, 0]}},
            {"id": "lid-blink", "basis": "PARENT", "source_id": "parent",
             "coverage": "CHANGED_REGION", "pose": {"name": "blink-50", "state": {"Blink": .5}},
             "view": "side", "render_mode": "clay", "landmarks": {"lid": [0, 0, 0]}}]
    obligation = {"schema": SC.OBLIGATION_SCHEMA, "product_id": "relay", "lineage_id": "relay-v1",
                  "raw_sources": [raw], "input_derivatives": [derivative], "parent": parent,
                  "registration": registration, "scope": scope, "required_rows": rows,
                  "open_defects": [{"id": "lid-gap", "observation": "Open perimeter gap.",
                                    "row_ids": ["lid-blink"], "scope_ids": ["lid"]}],
                  "parent_use": {"mode": "CORRECTIVE_DIAGNOSTIC", "defect_ids": ["lid-gap"],
                                 "scope_ids": ["lid"], "reason": "Close observed perimeter gap."}}
    proof = save(tmp_path, "compiler-proof.json", {"schema": "native-proof", "array_hashes": ["abc"]})
    inventory = {"schema": SC.INVENTORY_SCHEMA, "candidate": candidate, "parent": parent,
                 "scope_sha256": scope["sha256"], "producer": "fixture declared inventory author",
                 "proof": proof, "changes": [{"scope_id": "lid", "source_id": "remesh",
                  "object": "Body", "domain": "VERTEX", "indices": [1], "channel": "position"}],
                 "protected": [{"object": "Body", "channel": "uv", "before_sha256": "a"*64,
                                "after_sha256": "a"*64}],
                 "measurement_limits": ["Existing native postflight validates the compiled arrays."]}
    inventory_pin = save(tmp_path, "inventory.json", inventory)
    captures = []
    for row in rows:
        pair = {}
        for side, asset in (("reference", raw if row["basis"] == "RAW_SOURCE" else parent),
                            ("candidate", candidate)):
            name = row["id"] + "-" + side
            pixels = np.zeros((64, 64, 3), dtype=np.uint8)
            pixels[10:54, 10:54] = np.arange(44, dtype=np.uint8)[None, :, None] * 5 + 30
            image_path = tmp_path / (name + ".png")
            Image.fromarray(pixels).save(image_path)
            image_pin = {"path": image_path.name, "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest()}
            receipt = {"schema": SC.CAPTURE_SCHEMA, "asset": {k: asset[k] for k in ("path", "sha256")},
                       "import": {k: asset[k] for k in ("path", "sha256")}, "image": image_pin,
                       "operator": "root", "captured_utc": "2026-10-04T12:00:00Z",
                       "renderer_mode": "ORIGINAL", "registration_sha256": registration["sha256"],
                       "camera": {"type": "ORTHO", "target": [0, 0, 0], "direction": [0, 0, -1],
                                  "up": [0, 1, 0], "ortho_scale": 2, "resolution": [64, 64]},
                       "pose": row["pose"], "view": row["view"],
                       "render_state": {"mode": row["render_mode"], "lighting": "neutral-studio",
                                        "background": "black", "exposure": 0, "normal_policy": "STORED"}}
            pair[side] = save(tmp_path, name + ".json", receipt)
        captures.append({"id": row["id"], **pair, "reviewer": "root",
                         "observation": "Compared this exact pair; no additional technical discrepancy observed.",
                         "defect_ids": []})
    review = {"schema": SC.REVIEW_SCHEMA, "product_id": "relay", "lineage_id": "relay-v1",
              "obligation_digest": SC.digest(obligation), "candidate": candidate,
              "inventory": inventory_pin, "rows": captures, "new_defects": [],
              "defect_results": [{"id": "lid-gap", "status": "RESOLVED", "row_ids": ["lid-blink"],
                                  "reviewer": "root", "observation": "Exact repair compared at half blink; gap absent."}]}
    # Exercise the real native sourcegate with its bounded TARGET_AUTHORING
    # contract. No Blender/compiler execution or fabricated scene is required.
    native_job = {"avatar_id": "relay", "lineage_id": "relay-v1", "derivation": "TARGET_AUTHORING",
                  "action": "lid-repair", "operation_id": "fixture", "staging": str(tmp_path),
                  "subject": parent, "comparison_obligation": obligation,
                  "construction_source": {"sha256": raw["sha256"], "objects": ["Body"]},
                  "appearance_authority": {"sha256": "c"*64}}
    native_receipt = {"operation_id": "fixture", "action": "lid-repair", "candidate": candidate,
                      "proof": proof, "target_authoring": {
                      "components": {"sha256": raw["sha256"], "objects_used": ["Body"]},
                      "appearance_authority": {"sha256": "c"*64}, "parent": parent,
                      "operations": [{"name": "repair", "scope": "lid"}]}}
    review["native_postflight"] = {"job": save(tmp_path, "native-job.json", native_job),
                                  "receipt": save(tmp_path, "native-receipt.json", native_receipt)}
    review_pin = save(tmp_path, "review.json", review)
    return tmp_path, obligation, candidate, review, review_pin


def evaluate(packet):
    root, obligation, candidate, review, _ = packet
    return SC.evaluate(root, obligation, candidate, save(root, "review.json", review))


def test_complete_exact_review_is_technical_only(packet):
    got = evaluate(packet)
    assert got["comparison_state"] == "REVIEW_COMPLETE"
    assert got["scope_state"] == "DECLARED_ONLY"
    assert got["source_comparison_complete"] is True
    assert "production_parent_ready" not in got
    assert got["unresolved_technical_defects"] == []
    assert "visual_approved" not in got
    assert got["measurement_limits"]


def test_new_candidate_requires_review_even_with_numeric_pass(packet):
    root, obligation, candidate, *_ = packet
    got = SC.evaluate(root, obligation, candidate, None)
    assert got["comparison_state"] == "REVIEW_REQUIRED"
    assert got["unresolved_technical_defects"] == ["lid-gap"]
    assert not got["source_comparison_complete"]


@pytest.mark.record_not_live
@pytest.mark.parametrize("target", ["raw.glb", "remesh.glb", "parent.blend", "candidate.blend", "registration.json", "scope.json", "compiler-proof.json"])
def test_changed_pinned_bytes_never_authorize(packet, target):
    (packet[0] / target).write_bytes(b"changed")
    assert not evaluate(packet)["source_comparison_complete"]


@pytest.mark.record_not_live
def test_foreign_candidate_review_does_not_transfer(packet):
    packet[3]["candidate"] = packet[1]["parent"]
    assert evaluate(packet)["comparison_state"] == "REVIEW_REQUIRED"


@pytest.mark.parametrize("edit", ["blank", "pose", "camera", "lighting", "asset", "substitute", "outside", "import"])
def test_bad_capture_refuses(packet, edit):
    root, _, _, review, _ = packet
    row = review["rows"][0]
    receipt = json.loads((root / row["candidate"]["path"]).read_text())
    if edit == "blank":
        Image.new("RGB", (64, 64)).save(root / receipt["image"]["path"])
        receipt["image"]["sha256"] = hashlib.sha256((root / receipt["image"]["path"]).read_bytes()).hexdigest()
    elif edit == "pose": receipt["pose"]["name"] = "blink"
    elif edit == "camera": receipt["camera"]["ortho_scale"] = 3
    elif edit == "lighting": receipt["render_state"]["lighting"] = "other"
    elif edit == "asset": receipt["asset"] = packet[1]["parent"]
    elif edit == "substitute": receipt["renderer_mode"] = "REPLACEMENT"
    elif edit == "outside": receipt["camera"]["target"] = [100, 0, 0]
    elif edit == "import": (root / receipt["import"]["path"]).write_bytes(b"stale import")
    row["candidate"] = save(root, row["candidate"]["path"], receipt)
    assert not evaluate(packet)["source_comparison_complete"]


@pytest.mark.parametrize("field", ["reviewer", "observation"])
def test_unattributed_or_blank_observation_incomplete(packet, field):
    packet[3]["rows"][0][field] = "  "
    assert evaluate(packet)["comparison_state"] == "REVIEW_REQUIRED"


def test_unrigged_raw_source_cannot_claim_authored_pose(packet):
    packet[1]["required_rows"][0]["pose"] = {"name": "blink", "state": {"Blink": .5}}
    packet[3]["obligation_digest"] = SC.digest(packet[1])
    assert not evaluate(packet)["source_comparison_complete"]


@pytest.mark.parametrize("edit", ["channel", "indices", "object", "protected"])
def test_inventory_declaration_cannot_exceed_declared_scope(packet, edit):
    root, _, _, review, _ = packet
    inv = json.loads((root / review["inventory"]["path"]).read_text())
    if edit == "channel": inv["changes"][0]["channel"] = "normal"
    elif edit == "indices": inv["changes"][0]["indices"] = [999]
    elif edit == "object": inv["changes"][0]["object"] = "Hair"
    else: inv["protected"][0]["after_sha256"] = "b"*64
    review["inventory"] = save(root, "inventory.json", inv)
    assert not evaluate(packet)["source_comparison_complete"]


def test_numeric_pass_cannot_erase_observed_defect(packet):
    packet[3]["defect_results"][0]["status"] = "OPEN"
    packet[3]["numeric_postflight"] = "PASS"
    got = evaluate(packet)
    assert got["comparison_state"] == "REVIEW_COMPLETE"
    assert got["unresolved_technical_defects"] == ["lid-gap"]
    assert got["source_comparison_complete"]


def test_resolution_needs_matched_new_parent_comparison(packet):
    packet[3]["defect_results"][0]["row_ids"] = ["whole"]
    assert not evaluate(packet)["source_comparison_complete"]


def test_corrective_access_is_explicit_and_bounded(packet):
    root, ob, *_ = packet
    got = SC.require_parent_use(root, ob)
    assert got["mode"] == "CORRECTIVE_DIAGNOSTIC"
    assert not got["source_comparison_complete"]
    ob["parent_use"]["scope_ids"] = ["other"]
    with pytest.raises(SC.ComparisonError, match="scope"):
        SC.require_parent_use(root, ob)


def project_packet(packet):
    root, ob, *_ = packet
    raw, derivative = ob["raw_sources"][0], ob["input_derivatives"][0]
    doc = {"schema": P.SCHEMA, "product_id": "relay", "aliases": [], "lineage_id": "relay-v1",
           "source_comparison": {"raw_source_ids": [raw["id"]]},
           "sources": [{**p, "kind": "3d", "authority": "source authority", "objects": {"Body": {}}}
                       for p in (raw, derivative)],
           "writers": {"inspect": {"status": "READ_ONLY", "derivation": "READ_ONLY", "region": "eyes",
                                   "source_ids": [derivative["id"]], "comparison_raw_source_ids": [raw["id"]],
                                   "comparison_obligation": ob}}}
    save(root, "avatar-projects/relay/PROJECT.json", doc)
    job = {"avatar_id": "relay", "lineage_id": "relay-v1", "action": "inspect", "subject": ob["parent"]}
    return doc, job


def test_project_and_launch_retain_obligation(packet):
    root = packet[0]
    _, bare = project_packet(packet)
    job = IT.stamp_work(root, bare)
    assert job["comparison_obligation"] == packet[1]
    assert IT.job_expectations(root, job)["work"]["comparison_obligation"] == packet[1]
    job.pop("comparison_obligation")
    with pytest.raises(IT.IterationError, match="comparison_obligation"):
        IT.job_expectations(root, job)


@pytest.mark.record_not_live
def test_scope_edit_cannot_reuse_bound_work(packet):
    root = packet[0]
    doc, bare = project_packet(packet)
    job = IT.stamp_work(root, bare)
    doc["writers"]["inspect"]["comparison_obligation"]["required_rows"][0]["view"] = "back"
    save(root, "avatar-projects/relay/PROJECT.json", doc)
    with pytest.raises(IT.IterationError, match="comparison_obligation"):
        IT.job_expectations(root, job)


def test_registered_source_roles_and_parent_cannot_be_substituted(packet):
    root = packet[0]
    doc, bare = project_packet(packet)
    doc["source_comparison"]["raw_source_ids"] = ["remesh"]
    save(root, "avatar-projects/relay/PROJECT.json", doc)
    with pytest.raises(IT.IterationError, match="raw"):
        IT.stamp_work(root, bare)


def test_legacy_canonical_work_remains_five_fields():
    assert set(P.canonical_work({"region": "test"})) == set(P.WORK_FIELDS)


def test_relay_missing_project_cannot_fall_back_to_legacy(tmp_path):
    assert IT._has_package(tmp_path, "relay")


def production_obligation(packet):
    root, previous, candidate, review, _ = packet
    current = copy.deepcopy(previous)
    current["parent"] = candidate
    current["parent_use"] = {"mode": "PRODUCTION_PARENT",
        "obligation": save(root, "previous-obligation.json", previous),
        "review": save(root, "review.json", review)}
    return current


def test_exact_review_satisfies_finite_parent_comparison_obligation(packet):
    current = production_obligation(packet)
    got = SC.require_parent_use(packet[0], current)
    assert got["source_comparison_complete"]
    assert got["scope_state"] == "DECLARED_ONLY"
    assert "production_parent_ready" not in got


@pytest.mark.record_not_live
@pytest.mark.parametrize("edit", ["stale-candidate", "missing-review", "foreign-source", "open-defect", "scope-change"])
def test_production_parent_refuses_unjoined_review(packet, edit):
    current = production_obligation(packet)
    root = packet[0]
    if edit == "stale-candidate": current["parent"] = save(root, "other.blend", b"other")
    elif edit == "missing-review": current["parent_use"].pop("review")
    elif edit == "foreign-source":
        previous = copy.deepcopy(packet[1]); previous["product_id"] = "foreign"
        current["parent_use"]["obligation"] = save(root, "previous-obligation.json", previous)
    elif edit == "open-defect":
        packet[3]["defect_results"][0]["status"] = "OPEN"
        current["parent_use"]["review"] = save(root, "review.json", packet[3])
    else:
        previous = copy.deepcopy(packet[1]); previous["required_rows"][0]["view"] = "back"
        current["parent_use"]["obligation"] = save(root, "previous-obligation.json", previous)
    with pytest.raises(SC.ComparisonError):
        SC.require_parent_use(root, current)


def test_unrelated_import_requires_bound_original_import_receipt(packet):
    root, _, _, review, _ = packet
    row = review["rows"][0]
    cap = json.loads((root / row["candidate"]["path"]).read_text())
    cap["import"] = save(root, "review-scene.blend", b"scene containing original import")
    row["candidate"] = save(root, row["candidate"]["path"], cap)
    assert not evaluate(packet)["source_comparison_complete"]
    cap["import_binding"] = save(root, "import-binding.json", {
        "schema": "af-source-comparison-import/1", "asset": cap["asset"], "import": cap["import"],
        "operator": "root", "geometry_policy": "ORIGINAL", "objects": ["Body"]})
    row["candidate"] = save(root, row["candidate"]["path"], cap)
    assert evaluate(packet)["comparison_state"] == "REVIEW_COMPLETE"


@pytest.mark.record_not_live
def test_new_path_for_same_bytes_is_not_a_repair(packet):
    root, ob, candidate, review, _ = packet
    alias = save(root, "alias.blend", (root / candidate["path"]).read_bytes())
    ob["parent"] = alias
    review["obligation_digest"] = SC.digest(ob)
    inv = json.loads((root / review["inventory"]["path"]).read_text())
    inv["parent"] = alias
    review["inventory"] = save(root, "inventory.json", inv)
    row = review["rows"][-1]
    cap = json.loads((root / row["reference"]["path"]).read_text())
    cap["asset"] = alias; cap["import"] = alias
    row["reference"] = save(root, row["reference"]["path"], cap)
    assert not evaluate(packet)["source_comparison_complete"]


@pytest.mark.parametrize("edit", ["raw-sha", "scope", "parent-use"])
def test_malformed_registration_fails_as_bounded_comparison_error(packet, edit):
    ob = packet[1]
    if edit == "raw-sha": ob["raw_sources"][0].pop("sha256")
    elif edit == "scope": ob["scope"] = None
    else: ob["parent_use"] = None
    with pytest.raises(SC.ComparisonError):
        SC.validate_obligation(packet[0], ob)


def test_real_product_gate_refuses_before_authority_or_launch(packet, monkeypatch):
    monkeypatch.setattr("factory.avatar.carrier_baseline.stage_requires_baseline", lambda *a, **k: False)   # this test is about another gate; the baseline gate has its own tests (test_carrier_baseline_authority.py)
    from tools import lb_qa
    root, ob, *_ = packet
    current = production_obligation(packet)
    doc, bare = project_packet(packet)
    doc["writers"]["inspect"]["comparison_obligation"] = current
    save(root, "avatar-projects/relay/PROJECT.json", doc)
    bare["subject"] = current["parent"]
    job = IT.stamp_work(root, bare)
    reached = []
    monkeypatch.setattr(IT, "require_open", lambda *a, **k: reached.append(True) or {"test": "authority reached"})
    assert lb_qa.require_product_authority("fixture-stage", [], root, product="relay", job=job)
    assert reached == [True]
    reached.clear()
    (root / "review.json").write_text('{}')
    with pytest.raises(SystemExit, match="REFUSED"):
        lb_qa.require_product_authority("fixture-stage", [], root, product="relay", job=job)
    assert reached == []


def test_real_product_gate_allows_only_scoped_corrective_inspection(packet, monkeypatch):
    monkeypatch.setattr("factory.avatar.carrier_baseline.stage_requires_baseline", lambda *a, **k: False)   # this test is about another gate; the baseline gate has its own tests (test_carrier_baseline_authority.py)
    from tools import lb_qa
    root = packet[0]
    _, bare = project_packet(packet)
    job = IT.stamp_work(root, bare)
    reached = []
    monkeypatch.setattr(IT, "require_open", lambda *a, **k: reached.append(True) or {"test": "authority reached"})
    assert lb_qa.require_product_authority("fixture-stage", [], root, product="relay", job=job)
    assert reached == [True]


def test_plan_cannot_reuse_changed_obligation(packet):
    root = packet[0]
    _, bare = project_packet(packet)
    work = IT.project_work(root, "relay", "inspect", subject_sha256=bare["subject"]["sha256"])
    receipt = {"iteration_id": "fixture", "work": {"actions": {"inspect": copy.deepcopy(work)}}}
    work["comparison_obligation"]["parent_use"]["reason"] = "new correction"
    with pytest.raises(IT.IterationError, match="comparison_obligation"):
        IT._meets_work(receipt, work)


@pytest.mark.parametrize("product", ["relay", "lord-z", "new-meshy-avatar"])
@pytest.mark.parametrize("source_field", ["provider", "authority"])
def test_any_visible_meshy_writer_requires_obligation(tmp_path, product, source_field):
    from tests.unit.avatar.test_avatar_project import _package
    doc = _package(tmp_path, pid=product, aliases=[])
    doc["sources"][0][source_field] = "Meshy approved source"
    with pytest.raises(P.ProjectError, match="source-comparison obligation missing.*cuff-pilot"):
        P.work_request(doc, "cuff-pilot", repo_root=tmp_path)
    assert P.work_request(doc, "survey", repo_root=tmp_path)["derivation"] == "READ_ONLY"


def test_candidate_inputs_inherit_meshy_project_requirement(tmp_path):
    from tests.unit.avatar.test_avatar_project import _package
    doc = _package(tmp_path)
    doc["sources"].append({"id": "raw", "kind": "3d", "provider": "Meshy", "authority": "approved"})
    doc["sources"][0]["provider"] = "factory candidate"
    assert P.requires_source_comparison(doc, doc["writers"]["cuff-pilot"])
    # Explicit synthetic-only lane stays excluded, but cannot conceal a Meshy authority.
    doc["sources"][0]["provider"] = "procedural"
    assert not P.requires_source_comparison(doc, doc["writers"]["cuff-pilot"])
    doc["sources"][0]["authority"] = "derived from Meshy"
    assert P.requires_source_comparison(doc, doc["writers"]["cuff-pilot"])


@pytest.mark.parametrize("tag", [{"derivation": "SOURCE_SURFACE_TRANSFER"},
                                 {"construction_source": {"provider": "Meshy", "kind": "3d"}}])
def test_tagged_new_avatar_without_package_refuses_before_launch(tmp_path, monkeypatch, tag):
    from tools import lb_qa
    job = {"avatar_id": "new-meshy-avatar", "action": "author", **tag}
    pin = save(tmp_path, "job.json", job)
    reached = []
    monkeypatch.setattr(lb_qa, "resolve_stage", lambda *a, **k: reached.append(True))
    with pytest.raises(SystemExit, match="PROJECT.json"):
        lb_qa.run_stage("fixture", ["--job", str(tmp_path / pin["path"])], repo_root=tmp_path)
    assert reached == []


def test_tagged_meshy_job_without_product_refuses(tmp_path):
    from tools import lb_qa
    pin = save(tmp_path, "job.json", {"construction_source": {"provider": "Meshy"}})
    with pytest.raises(SystemExit, match="resolvable product"):
        lb_qa.run_stage("fixture", ["--job", str(tmp_path / pin["path"])], repo_root=tmp_path)


def test_untagged_legacy_tool_without_package_keeps_existing_route(tmp_path):
    from tools import lb_qa
    assert lb_qa.require_product_authority("fixture", [], tmp_path, product="legacy",
                                         job={"avatar_id": "legacy", "action": "probe"}) is None


def test_numeric_pass_cannot_replace_native_postflight(packet):
    packet[3].pop("native_postflight")
    packet[3]["numeric_postflight"] = "PASS"
    assert not evaluate(packet)["source_comparison_complete"]


def test_native_postflight_is_recomputed_not_trusted(packet):
    root, _, _, review, _ = packet
    pin = review["native_postflight"]["receipt"]
    receipt = json.loads((root / pin["path"]).read_text())
    receipt["target_authoring"]["operations"] = []
    review["native_postflight"]["receipt"] = save(root, pin["path"], receipt)
    got = evaluate(packet)
    assert not got["source_comparison_complete"]
    assert "native postflight refused" in str(got["refusals"])


def test_inventory_cannot_point_to_foreign_native_proof(packet):
    root, _, _, review, _ = packet
    inv = json.loads((root / review["inventory"]["path"]).read_text())
    inv["proof"] = save(root, "unrelated.json", {"PASS": True})
    review["inventory"] = save(root, "inventory.json", inv)
    assert not evaluate(packet)["source_comparison_complete"]


@pytest.mark.record_not_live
def test_declared_inventory_never_manufactures_measured_scope_or_readiness(packet):
    root, _, _, review, _ = packet
    inv = json.loads((root / review["inventory"]["path"]).read_text())
    inv["changes"] = []
    review["inventory"] = save(root, "inventory.json", inv)
    review["scope_state"] = "VERIFIED"
    review["production_parent_ready"] = True
    got = evaluate(packet)
    assert got["comparison_state"] == "REVIEW_COMPLETE"
    assert got["scope_state"] == "DECLARED_ONLY"
    assert got["source_comparison_complete"]
    assert "production_parent_ready" not in got
    assert got["mutation_coverage"] == "EXISTING_NATIVE_POSTFLIGHT_AND_ITS_MEASURED_CHECKS_ONLY"


@pytest.mark.record_not_live
@pytest.mark.parametrize("target", ["candidate.blend", "review.json", "whole-candidate.png"])
def test_evidence_changed_during_native_verification_refuses(packet, monkeypatch, target):
    from factory.qa import sourcegate
    verify = sourcegate.postflight
    def mutate(*args, **kwargs):
        result = verify(*args, **kwargs)
        (packet[0] / target).write_bytes(b"changed during native reconstruction")
        return result
    monkeypatch.setattr(sourcegate, "postflight", mutate)
    assert not evaluate(packet)["source_comparison_complete"]


def add_hand_source(packet, doc):
    raw = {"id": "meshy_hand", **save(packet[0], "raw-hand.glb", b"raw hand")}
    doc["source_comparison"]["raw_source_ids"].append(raw["id"])
    doc["sources"].append({**raw, "kind": "3d", "provider": "Meshy", "authority": "source authority"})
    return raw


def test_body_only_writer_does_not_require_unrelated_hand_role(packet):
    root, ob, *_ = packet
    doc, _ = project_packet(packet)
    add_hand_source(packet, doc)
    writer = doc["writers"]["inspect"]
    writer["source_ids"].append("meshy_raw")
    writer.pop("comparison_raw_source_ids")
    assert SC.bind_project(root, doc, writer, ob, ob["parent"]["sha256"]) == ob


def test_hand_writer_cannot_omit_body_or_hand_raw_role(packet):
    root, ob, *_ = packet
    doc, _ = project_packet(packet)
    raw_hand = add_hand_source(packet, doc)
    writer = doc["writers"]["inspect"]
    writer["source_ids"] += ["meshy_raw", "meshy_hand"]
    writer.pop("comparison_raw_source_ids")
    with pytest.raises(SC.ComparisonError, match="raw source roles"):
        SC.bind_project(root, doc, writer, ob, ob["parent"]["sha256"])
    ob["raw_sources"].append(raw_hand)
    row = copy.deepcopy(ob["required_rows"][1])
    row.update(id="hand-rest", source_id="meshy_hand")
    ob["required_rows"].append(row)
    assert SC.bind_project(root, doc, writer, ob, ob["parent"]["sha256"]) == ob
    ob["raw_sources"] = [raw_hand]
    ob["required_rows"][0]["source_id"] = "meshy_hand"
    ob["required_rows"][1]["source_id"] = "meshy_hand"
    with pytest.raises(SC.ComparisonError, match="raw source roles"):
        SC.bind_project(root, doc, writer, ob, ob["parent"]["sha256"])


def test_derived_only_scope_requires_explicit_raw_role(packet):
    root, ob, *_ = packet
    doc, _ = project_packet(packet)
    writer = doc["writers"]["inspect"]
    writer.pop("comparison_raw_source_ids")
    with pytest.raises(SC.ComparisonError, match="comparison_raw_source_ids"):
        SC.bind_project(root, doc, writer, ob, ob["parent"]["sha256"])


def test_parent_review_allows_new_raw_donor_without_transferring_its_verdict(packet):
    current = production_obligation(packet)
    doc, _ = project_packet(packet)
    raw_hand = add_hand_source(packet, doc)
    current["raw_sources"].append(raw_hand)
    row = copy.deepcopy(current["required_rows"][1])
    row.update(id="hand-rest", source_id="meshy_hand")
    current["required_rows"].append(row)
    # The old body-only parent is reviewed. The newly produced hand candidate
    # still needs its own exact new obligation and comparison of both sources.
    assert SC.require_parent_use(packet[0], current)["source_comparison_complete"]
    new_candidate = save(packet[0], "new-hand-candidate.blend", b"new hand candidate")
    assert not SC.evaluate(packet[0], current, new_candidate)["source_comparison_complete"]


@pytest.mark.record_not_live
def test_obligation_numeric_type_change_cannot_collapse_in_canonical_comparison(packet):
    root = packet[0]
    _, bare = project_packet(packet)
    job = IT.stamp_work(root, bare)
    # Python considers True == 1; exact JSON authority must not.
    job["comparison_obligation"]["required_rows"][0]["landmarks"]["head"][0] = False
    with pytest.raises(IT.IterationError, match="comparison_obligation"):
        IT.job_expectations(root, job)


def initial_import(packet):
    from tests.unit.avatar.test_avatar_project import ACCEPTANCE
    root, ob, *_ = packet
    doc, job = project_packet(packet)
    writer = doc["writers"]["inspect"]
    raw = ob["raw_sources"][0]
    ob["parent"] = SC.pin_identity(raw)
    ob["input_derivatives"] = []
    ob["open_defects"] = []
    ob["required_rows"] = [row for row in ob["required_rows"] if row["basis"] == "RAW_SOURCE"]
    ob["parent_use"] = {"mode": "INITIAL_RAW_SOURCE"}
    ob["scope"] = save(root, "initial-scope.json", {"schema": SC.SCOPE_SCHEMA, "entries": [
        {"id": "raw-import", "source_id": raw["id"], "object": "Body", "domain": "OBJECT",
         "indices": ["*"], "channels": sorted(SC.CHANNELS)}]})
    doc["sources"][0]["provider"] = "Meshy 7.1 original generation"
    writer.update(status="SCHEDULABLE", derivation="EXACT_SOURCE_EXTRACTION", source_ids=[raw["id"]],
                  objects=["Body"], appearance_source_ids=[], acceptance=copy.deepcopy(ACCEPTANCE))
    job["subject"] = ob["parent"]
    save(root, "avatar-projects/relay/PROJECT.json", doc)
    return doc, job


def test_initial_exact_raw_import_can_start_without_fabricated_defect_or_review(packet, monkeypatch):
    monkeypatch.setattr("factory.avatar.carrier_baseline.stage_requires_baseline", lambda *a, **k: False)   # this test is about another gate; the baseline gate has its own tests (test_carrier_baseline_authority.py)
    from tools import lb_qa
    root, ob, candidate, *_ = packet
    _, bare = initial_import(packet)
    job = IT.stamp_work(root, bare)
    reached = []
    monkeypatch.setattr(IT, "require_open", lambda *a, **k: reached.append(True) or {"test": "writer reached"})
    assert lb_qa.require_product_authority("relay_source_import", [], root, product="relay", job=job)
    assert reached == [True]
    work = IT.job_expectations(root, job)["work"]
    admission = SC.require_parent_use(root, ob, work=work)
    assert admission["mode"] == "INITIAL_RAW_SOURCE"
    assert admission["comparison_state"] == "REVIEW_REQUIRED"
    assert admission["unresolved_technical_defects"] == []
    assert not admission["source_comparison_complete"]
    assert SC.evaluate(root, ob, candidate)["comparison_state"] == "REVIEW_REQUIRED"


@pytest.mark.parametrize("mutation", ["remesh-parent", "foreign-parent", "derived-parent", "wrong-derivation",
                                      "wrong-object", "partial-domain", "additional-source", "forged-raw-remesh"])
def test_initial_source_admission_is_bound_to_registered_raw_construction(packet, mutation):
    root, ob, *_ = packet
    doc, bare = initial_import(packet)
    writer = doc["writers"]["inspect"]
    if mutation == "remesh-parent": ob["parent"] = SC.pin_identity(doc["sources"][1])
    elif mutation == "foreign-parent": ob["parent"] = save(root, "foreign.glb", b"foreign")
    elif mutation == "derived-parent": ob["parent"] = packet[2]
    elif mutation == "wrong-derivation": writer["derivation"] = "SOURCE_SURFACE_RETOPOLOGY"
    elif mutation in ("wrong-object", "partial-domain"):
        scope = json.loads((root / ob["scope"]["path"]).read_text())
        if mutation == "wrong-object": scope["entries"][0]["object"] = "Hair"
        else: scope["entries"][0].update(domain="VERTEX", indices=[0, 1])
        ob["scope"] = save(root, "initial-scope.json", scope)
    elif mutation == "additional-source": ob["input_derivatives"] = [SC.pin_identity(doc["sources"][1]) | {"id": "remesh"}]
    else: doc["sources"][0]["provider"] = "Meshy completed website remesh"
    bare["subject"] = ob["parent"]
    save(root, "avatar-projects/relay/PROJECT.json", doc)
    with pytest.raises(IT.IterationError):
        IT.stamp_work(root, bare)


def test_job_cannot_self_declare_initial_source_mode(packet):
    root = packet[0]
    _, bare = project_packet(packet)
    job = IT.stamp_work(root, bare)
    job["comparison_obligation"]["parent_use"] = {"mode": "INITIAL_RAW_SOURCE"}
    with pytest.raises(IT.IterationError, match="comparison_obligation"):
        IT.job_expectations(root, job)


def test_initial_admission_requires_project_derived_work(packet):
    initial_import(packet)
    with pytest.raises(SC.ComparisonError, match="PROJECT"):
        SC.require_parent_use(packet[0], packet[1])


def test_initial_mode_cannot_pose_unrigged_raw_parent(packet):
    root, ob, *_ = packet
    doc, bare = initial_import(packet)
    row = copy.deepcopy(ob["required_rows"][0])
    row.update(id="posed-raw", basis="PARENT", source_id="parent", pose={"name": "blink", "state": {"Blink": 1}})
    ob["required_rows"].append(row)
    save(root, "avatar-projects/relay/PROJECT.json", doc)
    with pytest.raises(IT.IterationError):
        IT.stamp_work(root, bare)


def test_initial_raw_admission_works_for_a_new_avatar_product(packet):
    root, ob, *_ = packet
    doc, job = initial_import(packet)
    doc["product_id"] = ob["product_id"] = job["avatar_id"] = "new-meshy-avatar"
    doc["lineage_id"] = ob["lineage_id"] = job["lineage_id"] = "new-lineage"
    # The original fixture package is now just a different product; do not
    # let it claim the new product's identity or source comparison.
    original = json.loads((root / "avatar-projects/relay/PROJECT.json").read_text())
    original["writers"] = {}
    save(root, "avatar-projects/relay/PROJECT.json", original)
    save(root, "avatar-projects/new-meshy-avatar/PROJECT.json", doc)
    stamped = IT.stamp_work(root, job)
    assert IT.job_expectations(root, stamped)["work"]["comparison_obligation"]["parent_use"]["mode"] == "INITIAL_RAW_SOURCE"


def test_initial_import_cannot_override_construction_object_scope(packet):
    root = packet[0]
    doc, job = initial_import(packet)
    with pytest.raises(P.ProjectError, match="cannot override"):
        P.work_request(doc, "inspect", repo_root=root, subject_sha256=job["subject"]["sha256"], objects=["Hair"])


def test_unregistered_exact_extraction_still_rejects_own_subject(tmp_path):
    from tests.unit.avatar.test_avatar_project import _package
    doc = _package(tmp_path)
    doc["writers"]["cuff-pilot"]["derivation"] = "EXACT_SOURCE_EXTRACTION"
    with pytest.raises(P.ProjectError, match="own subject"):
        P.work_request(doc, "cuff-pilot", repo_root=tmp_path, subject_sha256=doc["sources"][0]["sha256"])


def inherited_defect(packet):
    root, ob, _, review, _ = packet
    # Existing fixture's writable lid stands in for the owned correction;
    # an inherited defect outside that domain must not manufacture edit scope.
    ob["open_defects"].append({"id": "protected-eye-outline", "protected": True, "scope_ids": [],
        "row_ids": ["whole"], "observation": "Inherited eye outline remains outside the current correction."})
    review["obligation_digest"] = SC.digest(ob)
    review["defect_results"].append({"id": "protected-eye-outline", "status": "OPEN", "row_ids": ["whole"],
        "reviewer": "root", "observation": "Visible inherited outline persists; current correction excludes that surface."})
    review["rows"][0]["defect_ids"] = ["protected-eye-outline"]
    pin = review["native_postflight"]["job"]
    job = json.loads((root / pin["path"]).read_text())
    job["comparison_obligation"] = ob
    review["native_postflight"]["job"] = save(root, pin["path"], job)


@pytest.mark.record_not_live
def test_protected_inherited_defect_survives_scoped_repair_review_and_blocks_production(packet):
    inherited_defect(packet)
    root, ob, *_ = packet
    admission = SC.require_parent_use(root, ob)
    assert admission["mode"] == "CORRECTIVE_DIAGNOSTIC"
    assert "protected-eye-outline" in admission["unresolved_technical_defects"]
    result = evaluate(packet)
    assert result["source_comparison_complete"]
    assert result["unresolved_technical_defects"] == ["protected-eye-outline"]
    assert len(json.loads((root / ob["scope"]["path"]).read_text())["entries"]) == 1
    with pytest.raises(SC.ComparisonError, match="protected-eye-outline"):
        SC.require_parent_use(root, production_obligation(packet))


def test_protected_defect_cannot_be_selected_for_correction(packet):
    inherited_defect(packet)
    packet[1]["parent_use"]["defect_ids"].append("protected-eye-outline")
    with pytest.raises(SC.ComparisonError, match="protected"):
        SC.require_parent_use(packet[0], packet[1])


def test_protected_defect_cannot_be_resolved_by_out_of_scope_review(packet):
    inherited_defect(packet)
    packet[3]["defect_results"][-1]["status"] = "RESOLVED"
    packet[3]["rows"][0]["defect_ids"] = []
    result = evaluate(packet)
    assert not result["source_comparison_complete"]
    assert "protected-eye-outline" in result["unresolved_technical_defects"]


@pytest.mark.parametrize("protected,scope_ids", [(False, []), (True, ["lid"]), ("true", [])])
def test_empty_defect_scope_requires_explicit_protected_true(packet, protected, scope_ids):
    inherited_defect(packet)
    packet[1]["open_defects"][-1].update(protected=protected, scope_ids=scope_ids)
    with pytest.raises(SC.ComparisonError):
        SC.validate_obligation(packet[0], packet[1])
