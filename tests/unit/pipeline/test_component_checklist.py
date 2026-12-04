"""The derived per-part checklist (audit 2026-11-05): what each part has, lacks and waits on; evidence that carries to a successor only by a re-verified proof that the part and its dependencies are unchanged;
configuration binding for every kind of Unity-derived evidence; and no older PASS hiding a newer failure.

Every test is a record that WOULD have fooled a reader that believes what it sees (record_not_live)."""
import json

import pytest

from factory.avatar import coverage as CV, finish as FIN
from tests.unit.phase.test_component_digest import BODY, GARM, membership, snapshot
from tests.unit.pipeline.test_finish_loop import A, B, _close, _event
from tools.phase import component_digest as CD, component_membership as CM, evidence_binding as EB

pytestmark = pytest.mark.record_not_live

CONF = {"assembly_sha256": "1" * 64, "class_identity_version": 3, "classes": {"model": "m1", "material:skin": "s1", "material:gold": "g1", "fx_controller": "f1"}}
PARTS = [{"id": "torso", "label": "Torso", "selector": {"object": BODY, "bones": ["Spine"]}, "source": "generated body", "depends_on": [], "unity": ["model", "material:skin"]},
         {"id": "hand_left", "label": "Left hand", "selector": {"object": BODY, "bones": ["LeftHand"]}, "source": "reused hands", "depends_on": [], "unity": ["model", "material:skin"], "defect_ids": ["d-hand"]},
         {"id": "trousers", "label": "Trousers", "selector": {"object": GARM, "bones": ["Spine"]}, "source": "approved pack", "depends_on": ["torso"], "unity": ["model", "fx_controller"]},
         {"id": "cuffs", "label": "Cuffs", "selector": {"object": GARM, "toggle_key": "Toggle_cuffs_off"}, "source": "approved pack", "depends_on": ["hand_left"], "unity": ["model", "material:gold", "fx_controller"]}]
OBLIGATIONS = [{"item": "hand_rest", "kind": "appearance", "views": ["front"], "pose": "rest"}, {"item": "hand_gestures", "kind": "deformation"}, {"item": "trousers", "kind": "deformation"},
               {"item": "toggle:cuffs", "kind": "toggle"}]
OB_PARTS = {"hand_rest|appearance": ["hand_left"], "hand_gestures|deformation": ["hand_left"], "trousers|deformation": ["trousers"], "toggle:cuffs|toggle": ["cuffs"]}


def _world(tmp, obligations=OBLIGATIONS):
    p = tmp / "avatar-projects" / "p"
    (p / "ship").mkdir(parents=True, exist_ok=True)
    (p / "coverage.json").write_text(json.dumps({"require_build": False, "capture_chain": "off", "obligations": obligations,
                                                 "components": {"parts": PARTS, "obligation_parts": OB_PARTS}}), encoding="utf-8")
    _event(tmp, "open")
    _close(tmp)
    base = snapshot()
    base["blend"] = {"sha256": A}
    CM.add_pin(tmp, "p", membership(base))
    _snap(tmp, base, A)
    return tmp


def _snap(tmp, snap, sha):
    snap["blend"] = {"sha256": sha}
    d = tmp / "builds" / "_avatar" / "_component-snapshots"
    d.mkdir(parents=True, exist_ok=True)
    CD.save(snap, d / sha)


def _measure(tmp, oid, cand=A, verdict="PASS", conf=CONF, tag=""):
    f = tmp / "cov" / ("%s-%s%s.json" % (oid.replace("|", "_").replace(":", "_"), cand[:4], tag))
    f.parent.mkdir(exist_ok=True)
    doc = {"schema": "af-evidence/1", "type": "MEASUREMENT", "tool": "t", "run_utc": "2026-11-05T00:00:00Z", "subject": {"candidate_sha256": cand, "sources": {}},
           "covers": {oid: {"verdict": verdict, "measured": {"n": 1}}}}
    if conf is not None:
        doc["configuration"] = conf
    f.write_text(json.dumps(doc), encoding="utf-8")
    return CV.record(tmp, {"product": "p", "candidate_sha256": cand, "obligation": oid, "evidence": {"path": str(f), "sha256": EB.sha256_file(f)}})


def _garment_only_successor(tmp):
    b = snapshot()
    b["objects"][GARM]["verts"][0, 0] += 0.002                    # trousers only
    b["objects"][GARM]["keys"]["Basis"][0, 0] += 0.002
    _snap(tmp, b, B)
    return b


def _unverified(tmp, cand, conf=CONF):
    return {u["id"]: u["why"] for u in CV.status(tmp, "p", cand, configuration=conf)["unverified"]}


# --------------------------------------------------------------------------- applicability, ordering, configuration
def test_a_toggle_the_contract_declares_without_geometry_is_not_owed_and_a_declared_one_still_is(tmp_path):
    _world(tmp_path, [])
    c = tmp_path / "contracts" / "components" / "p"
    c.mkdir(parents=True)
    (c / "ship-toggles.json").write_text(json.dumps({"toggles": {"rear_panel": [], "cuffs": ["Cuff_L", "Cuff_R"]}}), encoding="utf-8")
    st = CV.status(tmp_path, "p", A)
    assert st["obligations"] == ["toggle:cuffs|toggle"] and [x["id"] for x in st["not_applicable"]] == ["toggle:rear_panel|toggle"]
    assert [u["id"] for u in st["unverified"]] == ["toggle:cuffs|toggle"]                 # declared geometry with no evidence is still owed


def test_a_newer_failure_of_the_same_candidate_is_not_hidden_by_an_older_pass(tmp_path):
    _world(tmp_path)
    _measure(tmp_path, "trousers|deformation")
    assert "trousers|deformation" in CV.status(tmp_path, "p", A, configuration=CONF)["covered"]
    _measure(tmp_path, "trousers|deformation", verdict="FAIL", tag="-2")
    assert _unverified(tmp_path, A)["trousers|deformation"] == "a later measurement of this candidate is FAIL"


def test_a_superseded_row_never_counts_again(tmp_path):
    _world(tmp_path)
    old = _measure(tmp_path, "trousers|deformation")
    f = tmp_path / "note.json"
    f.write_text("{}", encoding="utf-8")
    CV.record(tmp_path, {"product": "p", "candidate_sha256": A, "obligation": "trousers|deformation", "evidence": {"path": str(f), "sha256": EB.sha256_file(f)}, "supersedes": [old["id"]]})
    assert "trousers|deformation" in _unverified(tmp_path, A)


def test_every_kind_of_unity_evidence_is_bound_to_the_assets_it_depends_on(tmp_path):
    _world(tmp_path)
    _measure(tmp_path, "hand_gestures|deformation", conf=None)
    assert "trousers|deformation" not in CV.status(tmp_path, "p", A)["covered"]
    assert "hand_gestures|deformation" in CV.status(tmp_path, "p", A)["covered"]            # a caller that names no configuration gets the older behaviour
    assert _unverified(tmp_path, A)["hand_gestures|deformation"].startswith("measured, configuration unbound")
    _measure(tmp_path, "hand_gestures|deformation", tag="-bound")                           # fresh evidence that records the assembly; the unbound pass is not relabelled
    assert "hand_gestures|deformation" in CV.status(tmp_path, "p", A, configuration=CONF)["covered"]
    gold = {**CONF, "assembly_sha256": "2" * 64, "classes": {**CONF["classes"], "material:gold": "g2", "fx_controller": "f2"}}
    assert "hand_gestures|deformation" in CV.status(tmp_path, "p", A, configuration=gold)["covered"]      # an unrelated garment material / controller change does not touch the hand
    skin = {**CONF, "assembly_sha256": "3" * 64, "classes": {**CONF["classes"], "material:skin": "s2"}}
    assert "material:skin" in _unverified(tmp_path, A, skin)["hand_gestures|deformation"]


# --------------------------------------------------------------------------- inheritance by proof
def test_unchanged_hands_keep_their_evidence_across_a_garment_only_successor_and_the_changed_part_does_not(tmp_path):
    _world(tmp_path)
    _measure(tmp_path, "hand_gestures|deformation")
    _measure(tmp_path, "trousers|deformation")
    _measure(tmp_path, "toggle:cuffs|toggle")
    _garment_only_successor(tmp_path)
    assert set(_unverified(tmp_path, B)) == {o["item"] + "|" + o["kind"] for o in OBLIGATIONS}             # nothing is assumed for a new candidate
    dry = CV.carry_forward(tmp_path, "p", A, B, tmp_path / "proofs", CONF, record_rows=False)                # the same answer, and nothing written
    assert sorted(x["id"] for x in dry["inherited"]) == ["hand_gestures|deformation", "toggle:cuffs|toggle"] and not (tmp_path / "proofs").exists() and len(CV.rows(tmp_path, "p")) == 3
    got = CV.carry_forward(tmp_path, "p", A, B, tmp_path / "proofs", CONF)
    assert sorted(x["id"] for x in got["inherited"]) == ["hand_gestures|deformation", "toggle:cuffs|toggle"]
    assert {x["id"]: x["why"] for x in got["not_inherited"]}["trousers|deformation"] == "trousers changed (positions)"
    st = CV.status(tmp_path, "p", B, configuration=CONF)
    assert sorted(st["covered"]) == ["hand_gestures|deformation", "toggle:cuffs|toggle"] and st["inherited"]["hand_gestures|deformation"]["from_candidate"] == A
    rows = CV.rows(tmp_path, "p")
    assert all(r["candidate_sha256"] == A for r in rows[:3])                                                # the parent rows were not rewritten or relabelled


def test_a_changed_hand_dependency_drops_hand_motion_evidence_but_not_the_rest_form(tmp_path):
    _world(tmp_path)
    _measure(tmp_path, "hand_gestures|deformation")
    f = tmp_path / "insp.json"                                                                              # rest-form appearance: bound here by a plain equivalence check, not by an inspection run
    ob_rest = {"id": "hand_rest|appearance", "item": "hand_rest", "kind": "appearance", "needs": {"views": ["front"], "pose": "rest"}}
    ob_move = {"id": "hand_gestures|deformation", "item": "hand_gestures", "kind": "deformation", "needs": {}}
    b = snapshot()
    b["objects"][BODY]["weights"][8] = [0, 0.25, 0.75, 0]                                                   # the weights-only hand repair
    _snap(tmp_path, b, B)
    assert CV.equivalence_problems(tmp_path, "p", ob_move, A, B) == ["hand_left changed (weights)"]
    assert CV.equivalence_problems(tmp_path, "p", ob_rest, A, B) == []                                      # the rest form (positions, topology, UV, normals, materials) is the same asset
    got = CV.carry_forward(tmp_path, "p", A, B, tmp_path / "proofs", CONF)
    assert got["inherited"] == [] and "hand_left changed (weights)" in {x["id"]: x["why"] for x in got["not_inherited"]}["hand_gestures|deformation"]


def test_inheritance_is_re_verified_on_every_read(tmp_path):
    _world(tmp_path)
    _measure(tmp_path, "hand_gestures|deformation")
    _garment_only_successor(tmp_path)
    got = CV.carry_forward(tmp_path, "p", A, B, tmp_path / "proofs", CONF)
    assert "hand_gestures|deformation" in CV.status(tmp_path, "p", B, configuration=CONF)["covered"]
    # (1) the criterion / required views of the obligation change
    p = tmp_path / "avatar-projects/p/coverage.json"
    d = json.loads(p.read_text("utf-8"))
    keep = json.dumps(d)
    d["obligations"][1]["criterion"] = "no edge longer than three times its rest length"
    p.write_text(json.dumps(d), "utf-8")
    assert "criterion or required views changed" in _unverified(tmp_path, B)["hand_gestures|deformation"]
    # (2) the source authority of the part changes
    d = json.loads(keep)
    d["components"]["parts"][1]["source"] = "regenerated hands"
    p.write_text(json.dumps(d), "utf-8")
    assert "source authority" in _unverified(tmp_path, B)["hand_gestures|deformation"]
    p.write_text(keep, "utf-8")
    assert "hand_gestures|deformation" in CV.status(tmp_path, "p", B, configuration=CONF)["covered"]
    # (3) a Unity dependency of the hand changes
    skin = {**CONF, "assembly_sha256": "3" * 64, "classes": {**CONF["classes"], "material:skin": "s2"}}
    assert "material:skin" in _unverified(tmp_path, B, skin)["hand_gestures|deformation"]
    # (4) the successor's content is not what the proof was made for (the snapshot filed under B now differs in the hand)
    c = snapshot()
    c["objects"][BODY]["weights"][8] = [0, 0, 0, 1]
    _snap(tmp_path, c, B)
    assert "hand_left changed (weights)" in _unverified(tmp_path, B)["hand_gestures|deformation"]
    _garment_only_successor(tmp_path)
    # (5) a later failure measured on the successor itself decides
    _measure(tmp_path, "hand_gestures|deformation", cand=B, verdict="FAIL")
    assert _unverified(tmp_path, B)["hand_gestures|deformation"] == "a later measurement of this candidate is FAIL"
    # (6) the proof file is gone
    for row in got["inherited"]:
        pass
    (tmp_path / "proofs").rename(tmp_path / "proofs-moved")
    assert "hand_gestures|deformation" in _unverified(tmp_path, B)


def test_evidence_that_never_recorded_its_declaration_version_cannot_be_inherited(tmp_path):
    _world(tmp_path)
    f = tmp_path / "old.json"
    doc = {"schema": "af-evidence/1", "type": "MEASUREMENT", "tool": "t", "subject": {"candidate_sha256": A, "sources": {}}, "covers": {"hand_gestures|deformation": {"verdict": "PASS", "measured": {"n": 1}}},
           "configuration": CONF}
    f.write_text(json.dumps(doc), "utf-8")
    store = tmp_path / CV.STORE
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps({"schema": CV.SCHEMA, "id": "cv-0001", "product": "p", "candidate_sha256": A, "obligation": "hand_gestures|deformation",
                                 "evidence": {"path": str(f), "sha256": EB.sha256_file(f)}}) + "\n", "utf-8")       # a row written before versions were stamped
    _garment_only_successor(tmp_path)
    got = CV.carry_forward(tmp_path, "p", A, B, tmp_path / "proofs", CONF)
    assert got["inherited"] == [] and "does not record its declaration version" in {x["id"]: x["why"] for x in got["not_inherited"]}["hand_gestures|deformation"]


# --------------------------------------------------------------------------- the checklist
def test_the_checklist_says_for_each_part_what_is_verified_what_is_missing_and_why(tmp_path):
    _world(tmp_path)
    _measure(tmp_path, "hand_gestures|deformation")
    _measure(tmp_path, "toggle:cuffs|toggle")
    st = FIN.finish_status(tmp_path, "p", A)
    assert "components" in st and st["coverage"]["covered"] == ["hand_gestures|deformation", "toggle:cuffs|toggle"]      # finish_status without a tag names no configuration
    rows = {c["id"]: c for c in CV.component_status(tmp_path, "p", A, finish=st, configuration=CONF)}
    hand = rows["hand_left"]["states"]
    assert hand["mechanics"]["state"] == "VERIFIED" and hand["rest_appearance"]["state"] == "UNVERIFIED" and hand["rest_appearance"]["missing"][0]["id"] == "hand_rest|appearance"
    assert hand["unity_integration"]["state"] == "NOT_DECLARED" and hand["runtime"]["state"] == "WAITING_HUMAN"
    assert rows["trousers"]["states"]["mechanics"]["state"] == "UNVERIFIED" and rows["cuffs"]["states"]["mechanics"]["state"] == "VERIFIED"
    assert rows["torso"]["states"]["mechanics"]["state"] == "NOT_DECLARED"                                              # nothing declared, nothing claimed
    assert rows["hand_left"]["fingerprint"] and len(rows["hand_left"]["fingerprint"]["weights"]) == 12 and rows["hand_left"]["vertices"] == 6


def test_an_open_defect_on_a_part_is_never_hidden_by_a_covered_check_and_a_closed_defect_completes_nothing(tmp_path):
    _world(tmp_path)
    _measure(tmp_path, "hand_gestures|deformation")
    st = FIN.finish_status(tmp_path, "p", A)                                                                 # the fixture's one defect is CLOSED on A
    rows = {c["id"]: c for c in CV.component_status(tmp_path, "p", A, finish=st, configuration=CONF)}
    assert rows["hand_left"]["states"]["rest_appearance"]["state"] == "UNVERIFIED" and rows["hand_left"]["open_defects"] == []
    st["technical_open"].append({"defect_id": "d-hand", "status": "attempted", "component": "hands", "closure_criterion": {"metric": "x"}})
    rows = {c["id"]: c for c in CV.component_status(tmp_path, "p", A, finish=st, configuration=CONF)}
    assert rows["hand_left"]["states"]["mechanics"]["state"] == "OPEN_DEFECT" and rows["hand_left"]["states"]["mechanics"]["evidence"] == ["hand_gestures|deformation"]
    st["technical_open"][-1]["status"] = "needs_gary"
    rows = {c["id"]: c for c in CV.component_status(tmp_path, "p", A, finish=st, configuration=CONF)}
    assert rows["hand_left"]["states"]["mechanics"]["state"] == "BLOCKED"


def test_evidence_bound_under_another_definition_of_the_dependency_classes_is_re_measured_not_converted(tmp_path):
    _world(tmp_path)
    _measure(tmp_path, "hand_gestures|deformation", conf={"assembly_sha256": "1" * 64, "classes": dict(CONF["classes"])})       # recorded before the classes were normalised: no version
    assert "another definition" in _unverified(tmp_path, A)["hand_gestures|deformation"]


def test_evidence_whose_binding_lacks_or_cannot_resolve_a_class_it_needs_is_not_covered(tmp_path):
    _world(tmp_path)
    lacking = {**CONF, "classes": {k: v for k, v in CONF["classes"].items() if k != "material:skin"}}
    _measure(tmp_path, "hand_gestures|deformation", conf=lacking)
    assert "required Unity dependency missing: material:skin (not in the recorded binding)" in _unverified(tmp_path, A)["hand_gestures|deformation"]     # v2 skipped a class it could not find
    unresolved = {**CONF, "classes": {**CONF["classes"], "material:gold": "UNRESOLVED: a texture is not in the project"}}
    _measure(tmp_path, "toggle:cuffs|toggle", conf=unresolved)
    assert "could not be resolved: material:gold" in _unverified(tmp_path, A, unresolved)["toggle:cuffs|toggle"]                                          # identical text on both sides is still not "unchanged"
    _measure(tmp_path, "hand_gestures|deformation", conf=unresolved, tag="-u")
    assert "hand_gestures|deformation" in CV.status(tmp_path, "p", A, configuration=unresolved)["covered"]                                                 # a part that does not use that material is not held up by it
