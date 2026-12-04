"""A candidate's external dependencies (textures) are part of what a reviewer saw: readiness and every approval request recheck them live.

These go THROUGH the real read (`factory.qa.approval_readiness.status`) and the real request writers (the Chronicle's `visual_review_requested`, the component request
transaction, the supported capture route).  Fixture-only: temporary files; nothing here is visual evidence about any avatar."""
import hashlib
import json

import pytest

from factory.avatar import candidate_dependencies as CD
from factory.qa import approval_readiness as R
from tests.unit.qa.test_approval_readiness import check, save

PRODUCT, SCOPE = "test-cat", "forearm"


def _resign(root, index, *, packet_block="keep", capture_binding="keep", review_binding="keep"):
    """rewrite capture -> packet -> reviews -> index with fresh hashes, so a negative case is about its content and never about a stale reference"""
    capture = json.loads((root / "capture.json").read_text())
    if capture_binding != "keep":
        capture.pop("candidate_binding", None)
        if capture_binding is not None:
            capture["candidate_binding"] = capture_binding
    cap_ref = save(root / "capture.json", capture)
    packet = json.loads((root / "packet.json").read_text())
    packet["capture_run"] = cap_ref
    if packet_block != "keep":
        packet.pop("candidate_dependencies", None)
        if packet_block is not None:
            packet["candidate_dependencies"] = packet_block
    packet_ref = save(root / "packet.json", packet)
    pointer = json.loads(index.read_text())
    pointer["packet"] = packet_ref
    for i, role in enumerate(("author", "independent")):
        review = json.loads((root / (role + ".json")).read_text())
        review.update(packet=packet_ref, capture_run=cap_ref)
        binding = review_binding.get(role, "keep") if isinstance(review_binding, dict) and set(review_binding) <= {"author", "independent"} and review_binding else review_binding
        if binding != "keep":
            review.pop("candidate_binding", None)
            if binding is not None:
                review["candidate_binding"] = binding
        pointer["reviews"][i] = save(root / (role + ".json"), review)
    save(index, pointer)


def world(tmp_path, *, declare_in_packet=True):
    """the READY fixture of test_approval_readiness, plus a candidate that reads two textures of its own and one shared parent texture, all bound"""
    sha, root, index, read = check(tmp_path, PRODUCT, SCOPE)
    deps = tmp_path / "candidate" / "deps"
    albedo = CD.write_once(CD.versioned_path(deps, "v001", "albedo.png"), b"albedo v001")["path"]
    normal = CD.write_once(CD.versioned_path(deps, "v001", "normal.png"), b"normal v001")["path"]
    parent = tmp_path / "parent-textures" / "trousers_albedo.png"
    parent.parent.mkdir()
    parent.write_bytes(b"the parent's garment texture")
    manifest = CD.bind(root / "subject.blend", "v001", deps, [albedo, normal], shared=[parent])
    mref = save(deps / "v001" / "MANIFEST.json", manifest)
    rref = save(root / "readback.json", {"sha256": sha, "images": [["A", albedo, False], ["N", normal, False], ["T", str(parent), False], ["P", "//packed.png", True]]})
    block = {"manifest": mref, "saved_file_references": rref}
    binding = CD.evidence_binding(manifest)
    _resign(root, index, packet_block=block if declare_in_packet else None, capture_binding=binding, review_binding=binding)
    return {"sha": sha, "root": root, "index": index, "read": read, "manifest": manifest, "deps": deps, "albedo": albedo, "normal": normal, "parent": parent,
            "block": block, "binding": binding, "repo": tmp_path}


def request(w):
    """the real request writer: a `visual_review_requested` event in the avatar's Chronicle.  Returns the events on file afterwards."""
    from factory.chronicle.event import ChronicleError
    from factory.chronicle.writer import Chronicle
    ch = Chronicle(w["repo"], PRODUCT)
    try:
        ch.append("visual_review_requested", actor_type="lead", status="REPORTED", subject={"path": "candidate", "sha256": w["sha"]}, component_id=SCOPE, admitted_by="lead")
    except ChronicleError as exc:
        return ch.read(), str(exc)
    return ch.read(), None


def remanifest(w, mutate):
    """a hand-edited manifest (something bypassed `bind`), bound consistently everywhere: only its CONTENT is wrong"""
    m = json.loads(json.dumps(w["manifest"]))
    mutate(m)
    m["dependency_digest"] = CD.digest(m["dependencies"])
    w["block"] = dict(w["block"], manifest=save(w["deps"] / "v001" / "MANIFEST-2.json", m))
    b = CD.evidence_binding(m)
    _resign(w["root"], w["index"], packet_block=w["block"], capture_binding=b, review_binding=b)


def rereadback(w, images):
    w["block"] = dict(w["block"], saved_file_references=save(w["root"] / "readback-2.json", {"sha256": w["sha"], "images": images}))
    _resign(w["root"], w["index"], packet_block=w["block"])


# ---- control ----

def test_bound_dependencies_and_bound_evidence_are_ready_and_a_request_is_written(tmp_path):
    w = world(tmp_path)
    s = w["read"]()
    assert s["state"] == "READY_FOR_GARY" and s["approval_request_allowed"] and s["problems"] == [], s["problems"]
    d = s["candidate_dependencies"]
    assert d["problems"] == [] and d["invalid_evidence"] == [] and (d["owned"], d["shared"]) == (2, 1) and d["dependency_digest"] == w["manifest"]["dependency_digest"]
    assert "packet" in s and len(s["reviews"]) == 2
    events, refused = request(w)
    assert refused is None and len(events) == 1 and events[0]["event_type"] == "visual_review_requested"


def test_a_plain_data_subject_that_declares_nothing_is_read_exactly_as_before(tmp_path):
    """NOT APPLICABLE is decided by the file: a real array package (.npz name AND zip bytes) holds numbers, not references.  (A .blend that declares nothing is no
    longer read this way: tests/unit/qa/test_approval_dependency_inventory.py.)"""
    import numpy as np
    arrays = tmp_path / "subject.npz"
    np.savez(arrays, P=np.zeros((3, 3)))
    sha, root, index, read = check(tmp_path, PRODUCT, SCOPE, subject=arrays)
    assert "candidate_dependencies" not in json.loads((root / "packet.json").read_text()) and "candidate_binding" not in json.loads((root / "capture.json").read_text())
    s = read()
    assert s["state"] == "READY_FOR_GARY" and "candidate_dependencies" not in s and "packet" in s and "reviews" in s
    events, refused = request({"repo": tmp_path, "sha": sha})
    assert refused is None and len(events) == 1


def test_the_avatar_declaration_alone_reaches_every_scope_of_that_file(tmp_path):
    """the declaration is keyed by the saved file, not by a packet an author wrote: evidence that omits the binding is caught without the packet's help"""
    w = world(tmp_path, declare_in_packet=False)
    save(R.dependency_declaration_path(tmp_path, PRODUCT, w["sha"]), {"schema": R.DEPENDENCY_DECLARATION, "candidate_sha256": w["sha"], **w["block"]})
    assert w["read"]()["state"] == "READY_FOR_GARY"
    _resign(w["root"], w["index"], capture_binding=None, review_binding=None)        # the same reviews, made without any binding
    s = w["read"]()
    assert not s["approval_request_allowed"] and "no candidate and dependency binding" in str(s["problems"])
    other = R.status(tmp_path, PRODUCT, w["sha"], "hand")                              # another scope of the same file: the manifest is still read
    assert other["candidate_dependencies"]["declared_by"] == ["avatar declaration"] and other["candidate_dependencies"]["problems"] == []


# ---- every bad dependency: not ready, named, evidence not counted, and NO request written ----

def _changed(w):
    with open(w["albedo"], "wb") as f:
        f.write(b"painted over afterwards")


def _missing(w):
    __import__("os").remove(w["normal"])


def _shared_changed(w):
    w["parent"].write_bytes(b"the parent's texture was replaced")


def _unbound(w):
    stray = w["repo"] / "textures" / "stray.png"
    stray.parent.mkdir()
    stray.write_bytes(b"read by the saved file, bound nowhere")
    rereadback(w, [w["albedo"], w["normal"], str(w["parent"]), str(stray)])


def _wrong_version_folder(w):
    common = w["repo"] / "textures" / "arm_albedo.png"                                # the old common location every version wrote to
    common.parent.mkdir()
    common.write_bytes(b"albedo v001")

    def mutate(m):
        e = next(e for e in m["dependencies"] if e["name"] == "albedo.png")
        e["path"] = str(common)
    remanifest(w, mutate)
    rereadback(w, [str(common), w["normal"], str(w["parent"])])


def _candidate_changed(w):
    with (w["root"] / "subject.blend").open("ab") as f:
        f.write(b"resaved")


def _other_digest(w):
    _resign(w["root"], w["index"], capture_binding=dict(w["binding"], dependency_digest="0" * 64))


def _other_candidate(w):
    _resign(w["root"], w["index"], review_binding={"independent": dict(w["binding"], candidate_sha256="1" * 64)})


def _review_unbound(w):
    _resign(w["root"], w["index"], review_binding={"author": None})


def _capture_unbound(w):
    _resign(w["root"], w["index"], capture_binding=None)


def _no_manifest(w):
    _resign(w["root"], w["index"], packet_block={"owned_external": True})


def _no_readback(w):
    _resign(w["root"], w["index"], packet_block={"manifest": w["block"]["manifest"]})


def _manifest_of_another_file(w):
    remanifest(w, lambda m: m.update(candidate_sha256="2" * 64))


def _manifest_edited_after_binding(w):
    with (w["deps"] / "v001" / "MANIFEST.json").open("ab") as f:
        f.write(b" ")


def _unknown_kind(w):
    remanifest(w, lambda m: m["dependencies"][0].update(kind="borrowed"))


BAD = [
    (_changed, "no longer matches its bound sha256 (the candidate's appearance has changed)"),
    (_missing, "is missing"),
    (_shared_changed, "trousers_albedo.png no longer matches its bound sha256"),
    (_unbound, "unbound dependency"),
    (_wrong_version_folder, "incorrectly versioned dependency"),
    (_candidate_changed, "candidate file"),
    (_other_digest, "evidence was made against other dependencies"),
    (_other_candidate, "evidence was made against another candidate file"),
    (_review_unbound, "author review"),
    (_capture_unbound, "capture run"),
    (_no_manifest, "binds no dependency manifest"),
    (_no_readback, "unbound dependency cannot be ruled out"),
    (_manifest_of_another_file, "describes another candidate file"),
    (_manifest_edited_after_binding, "candidate dependency manifest: stale bytes"),
    (_unknown_kind, "unknown kind"),
]


@pytest.mark.parametrize("break_it, named", BAD, ids=[b[0].__name__.strip("_") for b in BAD])
def test_a_bad_dependency_is_not_ready_and_writes_no_request(tmp_path, break_it, named):
    w = world(tmp_path)
    assert w["read"]()["state"] == "READY_FOR_GARY"                                   # the passing control, on this very fixture, before it is broken
    break_it(w)
    s = w["read"]()
    assert s["state"] == "INTERNAL_REVIEW_REQUIRED" and not s["approval_request_allowed"]
    dep = [p for p in s["problems"] if p.startswith("candidate dependencies: ")]
    assert any(named in p for p in dep), s["problems"]
    assert "packet" not in s and "reviews" not in s                                   # stale evidence is not counted, not merely warned about
    assert s["candidate_dependencies"]["invalid_evidence"]
    events, refused = request(w)
    assert events == [] and refused and "candidate dependencies" in refused
    assert not (tmp_path / "chronicle" / PRODUCT / "events.jsonl").exists() or (tmp_path / "chronicle" / PRODUCT / "events.jsonl").read_text() == ""


def test_evidence_with_no_binding_names_each_unbound_record(tmp_path):
    w = world(tmp_path)
    _resign(w["root"], w["index"], capture_binding=None, review_binding=None)
    s = w["read"]()
    rows = s["candidate_dependencies"]["invalid_evidence"]
    assert sorted(r["evidence"] for r in rows) == ["author review", "capture run", "independent review"]
    assert all(r["problems"] == ["evidence carries no candidate and dependency binding"] for r in rows)


def test_a_binding_on_evidence_with_no_manifest_anywhere_is_a_declaration_without_a_manifest(tmp_path):
    w = world(tmp_path, declare_in_packet=False)                                      # evidence says it was made against a digest; nothing binds the manifest
    s = w["read"]()
    assert not s["approval_request_allowed"] and "binds no dependency manifest" in str(s["problems"])
    assert s["candidate_dependencies"]["declared_by"] == ["evidence binding"]


def test_an_unreadable_avatar_declaration_is_not_an_absence(tmp_path):
    sha, root, index, read = check(tmp_path, PRODUCT, SCOPE)
    path = R.dependency_declaration_path(tmp_path, PRODUCT, sha)
    path.parent.mkdir(parents=True)
    path.write_text("{ truncated", encoding="utf-8")
    s = read()
    assert s["state"] == "INTERNAL_REVIEW_REQUIRED" and "dependency declaration cannot be read" in str(s["problems"])
    events, refused = request({"repo": tmp_path, "sha": sha})
    assert events == [] and refused


def test_restoring_the_exact_bytes_makes_the_same_evidence_count_again(tmp_path):
    """live state is derived on every read: nothing is latched by an earlier failed read"""
    w = world(tmp_path)
    w["parent"].write_bytes(b"replaced")
    assert not w["read"]()["approval_request_allowed"]
    w["parent"].write_bytes(b"the parent's garment texture")
    assert w["read"]()["state"] == "READY_FOR_GARY"


def test_the_component_request_transaction_writes_nothing_for_a_bad_dependency(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from factory.components import catalog, review
    w = world(tmp_path)
    monkeypatch.setattr(catalog, "AVATAR_ID", PRODUCT)
    _changed(w)
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    with pytest.raises(review.ReviewError, match="candidate dependencies"):
        review.file_visual_request(SimpleNamespace(candidate_sha256=w["sha"]), gate="test-gate", component_id=SCOPE, plan_path="plan.json", plan_sha="b" * 64, request_id="r",
                                   expected_published="published", selector_path="selector.json", out="out", result="result.json", repo_root=tmp_path)
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before


# ---- the supported capture route (tools/af/approval_packet.py) produces bound evidence, and refuses dependencies that do not hold ----

def _route(tmp_path):
    from tests.unit.qa import test_approval_packet as TP
    root, kw = TP.world(tmp_path)                                                      # its candidate reads one texture of its own, inventoried by the save-side helper
    manifest = json.loads(open(kw["dependency_manifest"], encoding="utf-8").read())
    albedo = manifest["dependencies"][0]["path"]
    return TP, root, kw, albedo, manifest


def test_the_capture_route_binds_the_packet_the_capture_and_both_reviews(tmp_path):
    from tools.af import approval_packet as AP
    TP, root, kw, albedo, manifest = _route(tmp_path)
    AP.capture(tmp_path, **kw)
    AP.review(tmp_path, out=kw["out"], role="author", worker="author-session", review_file=TP._write_review(tmp_path, "a", TP._review_body()))
    AP.review(tmp_path, out=kw["out"], role="independent", worker="reviewer-session", review_file=TP._write_review(tmp_path, "i", TP._review_body()))
    s = AP.index(tmp_path, out=kw["out"])
    assert s["state"] == "READY_FOR_GARY" and s["candidate_dependencies"]["problems"] == [], s["problems"]
    for name in ("capture", "author", "independent"):
        assert json.loads((tmp_path / "packet" / (name + ".json")).read_text())["candidate_binding"] == CD.evidence_binding(manifest)
    with open(albedo, "wb") as f:
        f.write(b"changed after the reviews")
    s = R.status(tmp_path, "test-cat", kw["sha256"], "forearm-left")
    assert s["state"] == "INTERNAL_REVIEW_REQUIRED" and len(s["candidate_dependencies"]["invalid_evidence"]) == 3


def test_the_capture_route_refuses_dependencies_that_do_not_hold_and_writes_nothing(tmp_path):
    from tools.af import approval_packet as AP
    TP, root, kw, albedo, manifest = _route(tmp_path)
    with pytest.raises(SystemExit, match="needs the read-back"):
        AP.capture(tmp_path, **dict(kw, saved_references=None))
    (root / "stray.png").write_bytes(b"read by the saved file, bound nowhere")
    save(root / "readback.json", {"sha256": kw["sha256"], "images": [["A", albedo, False], ["S", str(root / "stray.png"), False]]})
    with pytest.raises(SystemExit, match="unbound dependency"):
        AP.capture(tmp_path, **dict(kw, saved_references=str(root / "readback.json")))
    with open(albedo, "wb") as f:
        f.write(b"changed before the capture")
    with pytest.raises(SystemExit, match="appearance has changed"):
        AP.capture(tmp_path, **kw)
    assert not (tmp_path / "packet").exists()


def test_the_real_read_back_form_is_understood_and_an_unreadable_row_is_refused():
    assert R._saved_references({"images": [["a", "C:/x/a.png", False], ["p", "//p.png", True], "C:/x/b.png", {"filepath": "C:/x/c.png"}, {"path": "C:/x/d.png", "packed": True}]}) == ["C:/x/a.png", "C:/x/b.png", "C:/x/c.png"]
    for bad in ({}, {"images": "lost"}, {"images": [7]}, {"images": [["only-a-name"]]}):
        with pytest.raises(R.NotReady):
            R._saved_references(bad)


def test_the_declaration_path_is_bound_to_the_exact_bytes():
    sha = hashlib.sha256(b"x").hexdigest()
    assert R.dependency_declaration_path("repo", "lord-z", sha).as_posix() == "repo/avatar-projects/lord-z/candidate-dependencies/%s.json" % sha
    with pytest.raises(R.NotReady):
        R.dependency_declaration_path("repo", "lord-z", "not-a-hash")
