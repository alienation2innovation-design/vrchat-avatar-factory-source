"""The dependency inventory is REQUIRED by what the saved file is; declaring is not what switches the check on (independent review of b91ef580, finding R1).

Before 2026-11-18 a candidate with external textures whose author declared nothing was read as if it had none: a texture changed after review and the request was still
written.  These go THROUGH the real read (`factory.qa.approval_readiness.status`) and the real request writers (the Chronicle's `visual_review_requested`, the component
request transaction, the supported capture route).  Fixture-only: temporary files; nothing here is visual evidence about any avatar."""
import json
from pathlib import Path

import pytest

from factory.avatar import candidate_dependencies as CD
from factory.qa import approval_readiness as R
from tests.unit.qa.test_approval_dependencies import PRODUCT, SCOPE, _resign, request, world
from tests.unit.qa.test_approval_readiness import check, ref, save

MISSING = "no dependency inventory is bound to this saved candidate"


def omit_everything(w):
    """the reviewed records exactly as an author who declared nothing would have left them: no packet block, no binding on the capture or on either review, no avatar declaration"""
    _resign(w["root"], w["index"], packet_block=None, capture_binding=None, review_binding=None)
    assert not R.dependency_declaration_path(w["repo"], PRODUCT, w["sha"]).exists()
    for name in ("packet", "capture", "author", "independent"):
        doc = json.loads((w["root"] / (name + ".json")).read_text())
        assert "candidate_dependencies" not in doc and "candidate_binding" not in doc


def nothing_was_requested(w):
    events, refused = request(w)
    assert events == [] and refused and "candidate dependencies" in refused
    log = w["repo"] / "chronicle" / PRODUCT / "events.jsonl"
    assert not log.exists() or log.read_text() == ""


def self_contained(tmp_path):
    """the ready fixture as it stands: a toy .blend that reads nothing, with the verified self-contained inventory the save-side helper wrote for its bytes"""
    sha, root, index, read = check(tmp_path, PRODUCT, SCOPE)
    packet = json.loads((root / "packet.json").read_text())
    return {"sha": sha, "root": root, "index": index, "read": read, "repo": tmp_path, "block": packet["candidate_dependencies"],
            "manifest": json.loads(Path(packet["candidate_dependencies"]["manifest"]["path"]).read_text())}


# ---- THE OMISSION CASE ----

@pytest.mark.parametrize("texture_changed", [True, False], ids=["texture-changed-after-review", "texture-unchanged"])
def test_omitting_every_declaration_does_not_switch_the_check_off(tmp_path, texture_changed):
    w = world(tmp_path)                                                               # a .blend with two textures of its own, one shared, a read-back: all bound
    assert w["read"]()["state"] == "READY_FOR_GARY"
    omit_everything(w)
    if texture_changed:
        Path(w["albedo"]).write_bytes(b"painted over after the reviews")
    s = w["read"]()
    assert s["state"] == "INTERNAL_REVIEW_REQUIRED" and not s["approval_request_allowed"]
    assert [p for p in s["problems"] if p.startswith("candidate dependencies: " + MISSING)], s["problems"]
    d = s["candidate_dependencies"]
    assert (d["applicable"], d["file_type"], d["inventory"], d["declared"], d["declared_by"], d["self_contained"]) == ("YES", "blend", "MISSING", False, [], False)
    assert "packet" not in s and "reviews" not in s                                   # reviews of a file with an unknown inventory are not counted
    assert sorted(r["evidence"] for r in d["invalid_evidence"]) == ["author review", "capture run", "independent review"]
    nothing_was_requested(w)
    with pytest.raises(R.NotReady, match=MISSING):
        R.require(tmp_path, PRODUCT, w["sha"], SCOPE)


def test_the_reviewers_probe_three_outcomes(tmp_path):
    """the logic of builds/_audit/codex-review-arm-a-v011-b91ef580/probe_undeclared.py, kept here as a regression: the third row used to be READY with one request"""
    seen = {}
    for case in ("bound_unchanged_control", "bound_changed_control", "undeclared_changed"):
        w = world(tmp_path / case)
        if case == "undeclared_changed":
            _resign(w["root"], w["index"], packet_block=None, capture_binding=None, review_binding=None)
        if case != "bound_unchanged_control":
            Path(w["albedo"]).write_bytes(b"toy texture changed after review")
        status = w["read"]()
        events, error = request(w)
        seen[case] = (status["state"], status["approval_request_allowed"], "candidate_dependencies" in status, len(events), error is not None)
    assert seen == {"bound_unchanged_control": ("READY_FOR_GARY", True, True, 1, False),
                    "bound_changed_control": ("INTERNAL_REVIEW_REQUIRED", False, True, 0, True),
                    "undeclared_changed": ("INTERNAL_REVIEW_REQUIRED", False, True, 0, True)}


def test_the_component_request_transaction_writes_nothing_when_the_inventory_was_omitted(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from factory.components import catalog, review
    w = world(tmp_path)
    monkeypatch.setattr(catalog, "AVATAR_ID", PRODUCT)
    omit_everything(w)
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    with pytest.raises(review.ReviewError, match=MISSING):
        review.file_visual_request(SimpleNamespace(candidate_sha256=w["sha"]), gate="test-gate", component_id=SCOPE, plan_path="plan.json", plan_sha="b" * 64, request_id="r",
                                   expected_published="published", selector_path="selector.json", out="out", result="result.json", repo_root=tmp_path)
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before


def test_evidence_without_a_binding_does_not_count_even_when_only_the_avatar_holds_the_inventory(tmp_path):
    w = world(tmp_path)
    omit_everything(w)
    save(R.dependency_declaration_path(tmp_path, PRODUCT, w["sha"]), {"schema": R.DEPENDENCY_DECLARATION, "candidate_sha256": w["sha"], **w["block"]})
    s = w["read"]()                                                                   # the inventory is found and holds; the evidence was made against nothing
    assert s["candidate_dependencies"]["inventory"] == "VERIFIED" and not s["approval_request_allowed"]
    assert all(r["problems"] == ["evidence carries no candidate and dependency binding"] for r in s["candidate_dependencies"]["invalid_evidence"]) and len(s["candidate_dependencies"]["invalid_evidence"]) == 3
    nothing_was_requested(w)


# ---- controls: a request is permitted exactly as before ----

def test_bound_owned_dependencies_alone_are_ready(tmp_path):
    sha, root, index, read = check(tmp_path, PRODUCT, SCOPE)
    deps = tmp_path / "candidate" / "deps"
    albedo = CD.write_once(CD.versioned_path(deps, "v002", "albedo.png"), b"albedo v002")["path"]
    inv = CD.write_inventory(root / "subject.blend", "v002", deps, [["A", albedo, False]])
    manifest = json.loads(Path(inv["manifest"]["path"]).read_text())
    b = CD.evidence_binding(manifest)
    _resign(root, index, packet_block={"manifest": inv["manifest"], "saved_file_references": inv["saved_file_references"]}, capture_binding=b, review_binding=b)
    s = read()
    d = s["candidate_dependencies"]
    assert s["state"] == "READY_FOR_GARY" and (d["owned"], d["shared"], d["inventory"], d["self_contained"]) == (1, 0, "VERIFIED", False), s["problems"]
    events, refused = request({"repo": tmp_path, "sha": sha})
    assert refused is None and len(events) == 1


def test_bound_owned_and_shared_dependencies_are_ready(tmp_path):
    w = world(tmp_path)
    s = w["read"]()
    d = s["candidate_dependencies"]
    assert s["state"] == "READY_FOR_GARY" and (d["applicable"], d["owned"], d["shared"], d["inventory"], d["self_contained"]) == ("YES", 2, 1, "VERIFIED", False)
    events, refused = request(w)
    assert refused is None and len(events) == 1 and events[0]["event_type"] == "visual_review_requested"


def test_a_verified_self_contained_candidate_is_ready(tmp_path):
    w = self_contained(tmp_path)
    s = w["read"]()
    d = s["candidate_dependencies"]
    assert s["state"] == "READY_FOR_GARY" and s["approval_request_allowed"] and s["problems"] == []
    assert (d["applicable"], d["inventory"], d["self_contained"], d["owned"], d["shared"]) == ("YES", "VERIFIED", True, 0, 0)
    assert w["manifest"]["dependencies"] == [] and w["manifest"]["candidate_sha256"] == w["sha"]
    readback = json.loads(Path(w["block"]["saved_file_references"]["path"]).read_text())
    assert readback["candidate_sha256"] == w["sha"] and readback["images"] == []     # affirmative: a read-back of these bytes that lists nothing
    events, refused = request(w)
    assert refused is None and len(events) == 1


# ---- "self-contained" is evidence, not a label ----

def _label_only(w):
    _resign(w["root"], w["index"], packet_block={"self_contained": True, "dependencies": []})


def _empty_manifest_without_a_read_back(w):
    _resign(w["root"], w["index"], packet_block={"manifest": w["block"]["manifest"]})


def _read_back_lists_a_reference(w):
    tex = w["repo"] / "textures" / "albedo.png"
    tex.parent.mkdir()
    tex.write_bytes(b"read by the saved file after all")
    rb = save(w["root"] / "readback-2.json", {"schema": CD.SAVED_REFERENCES, "candidate_sha256": w["sha"], "images": [["A", str(tex), False]]})
    _resign(w["root"], w["index"], packet_block=dict(w["block"], saved_file_references=rb))


def _read_back_of_another_candidate(w):
    rb = save(w["root"] / "readback-2.json", {"schema": CD.SAVED_REFERENCES, "candidate_sha256": "3" * 64, "images": []})
    _resign(w["root"], w["index"], packet_block=dict(w["block"], saved_file_references=rb))


def _read_back_with_no_reference_list(w):
    rb = save(w["root"] / "readback-2.json", {"schema": CD.SAVED_REFERENCES, "candidate_sha256": w["sha"]})
    _resign(w["root"], w["index"], packet_block=dict(w["block"], saved_file_references=rb))


def _unreadable_manifest(w):
    bad = w["root"] / "MANIFEST-unreadable.json"
    bad.write_text("{ truncated", encoding="utf-8")
    _resign(w["root"], w["index"], packet_block=dict(w["block"], manifest=ref(bad)))


def _unreadable_read_back(w):
    bad = w["root"] / "readback-unreadable.json"
    bad.write_text("{ truncated", encoding="utf-8")
    _resign(w["root"], w["index"], packet_block=dict(w["block"], saved_file_references=ref(bad)))


def _manifest_of_other_bytes(w):
    other = w["root"] / "other.blend"
    other.write_bytes(b"another saved file")
    inv = CD.write_inventory(other, "v001", w["root"] / "other-deps", [])
    b = CD.evidence_binding(json.loads(Path(inv["manifest"]["path"]).read_text()))
    _resign(w["root"], w["index"], packet_block={"manifest": inv["manifest"], "saved_file_references": inv["saved_file_references"]}, capture_binding=b, review_binding=b)


def _candidate_resaved(w):
    with (w["root"] / "subject.blend").open("ab") as f:
        f.write(b"resaved")


def _everything_omitted(w):
    omit_everything(w)


NOT_SELF_CONTAINED = [
    (_label_only, "binds no dependency manifest"),
    (_empty_manifest_without_a_read_back, "no read-back of the saved file's references is bound"),
    (_read_back_lists_a_reference, "unbound dependency"),
    (_read_back_of_another_candidate, "read from another candidate file"),
    (_read_back_with_no_reference_list, "lists no `images` read from the saved file"),
    (_unreadable_manifest, "the dependency inventory cannot be read (manifest"),
    (_unreadable_read_back, "the dependency inventory cannot be read (saved file read-back)"),
    (_manifest_of_other_bytes, "describes another candidate file"),
    (_candidate_resaved, "candidate file"),
    (_everything_omitted, MISSING),
]


@pytest.mark.parametrize("break_it, named", NOT_SELF_CONTAINED, ids=[b[0].__name__.strip("_") for b in NOT_SELF_CONTAINED])
def test_self_contained_is_shown_by_a_bound_inventory_and_read_back_or_not_at_all(tmp_path, break_it, named):
    w = self_contained(tmp_path)
    assert w["read"]()["state"] == "READY_FOR_GARY"                                   # the passing control, on this very fixture, before it is broken
    break_it(w)
    s = w["read"]()
    assert s["state"] == "INTERNAL_REVIEW_REQUIRED" and not s["approval_request_allowed"]
    assert any(named in p for p in s["problems"] if p.startswith("candidate dependencies: ")), s["problems"]
    assert not s["candidate_dependencies"]["self_contained"] and s["candidate_dependencies"]["inventory"] != "VERIFIED"
    assert "packet" not in s and "reviews" not in s
    if break_it is not _candidate_resaved:                                            # (a resaved file is a new identity: the request names the old bytes and is refused for that)
        nothing_was_requested(w)


# ---- the rest of the refusals on a candidate WITH dependencies (the other cases are in test_approval_dependencies.BAD) ----

def test_a_missing_shared_dependency_is_not_ready_and_writes_no_request(tmp_path):
    w = world(tmp_path)
    w["parent"].unlink()
    s = w["read"]()
    assert s["state"] == "INTERNAL_REVIEW_REQUIRED" and "trousers_albedo.png is missing" in str(s["problems"]) and s["candidate_dependencies"]["inventory"] == "INVALID"
    nothing_was_requested(w)


def test_a_read_back_from_another_candidate_does_not_cover_this_one(tmp_path):
    w = world(tmp_path)
    rb = save(w["root"] / "readback-2.json", {"sha256": "4" * 64, "images": [w["albedo"], w["normal"], str(w["parent"])]})
    _resign(w["root"], w["index"], packet_block=dict(w["block"], saved_file_references=rb))
    s = w["read"]()
    assert not s["approval_request_allowed"] and "read from another candidate file" in str(s["problems"])
    nothing_was_requested(w)


# ---- applicability is derived from the file ----

def test_a_scene_file_under_a_data_name_still_owes_its_inventory(tmp_path):
    disguised = tmp_path / "subject.npz"
    disguised.write_bytes(b"BLENDER-v405 a scene saved under an array name")
    sha, root, index, read = check(tmp_path, PRODUCT, SCOPE, subject=disguised, inventory=False)
    s = read()
    assert not s["approval_request_allowed"] and s["candidate_dependencies"]["applicable"] == "YES" and MISSING in str(s["problems"])


def test_a_subject_whose_file_type_cannot_be_established_is_held_as_unknown(tmp_path):
    opaque = tmp_path / "subject.bin"
    opaque.write_bytes(b"an opaque saved file")
    sha, root, index, read = check(tmp_path, PRODUCT, SCOPE, subject=opaque)         # every review clean, nothing else wrong
    s = read()
    assert s["state"] == "INTERNAL_REVIEW_REQUIRED" and not s["approval_request_allowed"]
    assert (s["candidate_dependencies"]["applicable"], s["candidate_dependencies"]["inventory"]) == ("UNKNOWN", "UNKNOWN")
    assert "candidate dependencies: the dependency inventory is unknown: the type of the saved file subject.bin" in str(s["problems"])
    events, refused = request({"repo": tmp_path, "sha": sha})
    assert events == [] and refused


def test_a_target_owes_the_inventory_of_the_geometry_it_renders(tmp_path):
    """a target manifest is a wrapper: the saved file is `rendered_subject` (here a .glb), and the inventory is bound to THOSE bytes"""
    q = dict(purpose="shape_target", kind="target")
    sha, root, index, read = check(tmp_path, PRODUCT, "sleeve", **q)
    s = read()
    geometry = ref(root / "source.glb")["sha256"]
    assert s["state"] == "READY_FOR_GARY", s["problems"]
    assert s["candidate_dependencies"]["applicable"] == "YES" and s["candidate_dependencies"]["file_type"] == "glb" and s["candidate_dependencies"]["self_contained"]
    assert json.loads(Path(s["candidate_dependencies"]["manifest"]["path"]).read_text())["candidate_sha256"] == geometry != sha
    other = tmp_path / "omitted"
    sha2, root2, index2, read2 = check(other, PRODUCT, "sleeve", inventory=False, **q)
    s2 = read2()
    assert s2["state"] == "INTERNAL_REVIEW_REQUIRED" and MISSING in str(s2["problems"]) and "glb file" in str(s2["problems"])


# ---- the capture route requires the inventory instead of offering it ----

def test_the_capture_route_refuses_a_scene_file_without_its_inventory_and_writes_nothing(tmp_path):
    from tests.unit.qa import test_approval_packet as TP
    from tools.af import approval_packet as AP
    root, kw = TP.world(tmp_path)
    with pytest.raises(SystemExit, match="a dependency inventory is required: candidate.blend is a blend file"):
        AP.capture(tmp_path, **dict(kw, dependency_manifest=None, saved_references=None))
    opaque = root / "candidate.bin"
    opaque.write_bytes(b"opaque")
    with pytest.raises(SystemExit, match="cannot be established as plain data"):
        AP.capture(tmp_path, **dict(kw, subject=str(opaque), sha256=TP._sha(opaque), dependency_manifest=None, saved_references=None))
    assert not (tmp_path / "packet").exists()
    assert AP.main(["--repo", str(tmp_path), "capture", "--product", kw["product"], "--sha256", kw["sha256"], "--scope", kw["scope"], "--subject", kw["subject"], "--native", kw["native"],
                    "--requirements", kw["requirements"], "--author", kw["author"], "--out", kw["out"], "--reference", kw["references"][0], "--view", "side=left", "--view", "detail=wrist_detail",
                    "--dependency-manifest", kw["dependency_manifest"], "--saved-references", kw["saved_references"]]) == 0      # the same call WITH the inventory is accepted


def test_the_capture_route_carries_a_self_contained_inventory_through_to_a_ready_record(tmp_path):
    from tests.unit.qa import test_approval_packet as TP
    from tools.af import approval_packet as AP
    root, kw = TP.world(tmp_path)
    alone = root / "alone.blend"
    alone.write_bytes(b"a candidate with everything packed inside")
    native = json.loads(Path(kw["native"]).read_text())
    native["body"] = {"npz": None, "blend": str(alone), "blend_sha256": TP._sha(alone), "textures": native["body"]["textures"]}
    Path(kw["native"]).write_text(json.dumps(native), encoding="utf-8")
    inv = CD.write_inventory(alone, "v001", tmp_path / "alone" / "deps", [["packed", "//inside.png", True]])
    kw.update(subject=str(alone), sha256=TP._sha(alone), dependency_manifest=inv["manifest"]["path"], saved_references=inv["saved_file_references"]["path"])
    AP.capture(tmp_path, **kw)
    AP.review(tmp_path, out=kw["out"], role="author", worker="author-session", review_file=TP._write_review(tmp_path, "a", TP._review_body()))
    AP.review(tmp_path, out=kw["out"], role="independent", worker="reviewer-session", review_file=TP._write_review(tmp_path, "i", TP._review_body()))
    s = AP.index(tmp_path, out=kw["out"])
    assert s["state"] == "READY_FOR_GARY" and s["candidate_dependencies"]["self_contained"] and s["candidate_dependencies"]["inventory"] == "VERIFIED", s["problems"]
