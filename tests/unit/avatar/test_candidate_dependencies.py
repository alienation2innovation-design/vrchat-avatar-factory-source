"""A later candidate version must not be able to change an earlier version's appearance, and evidence stops counting when a dependency changes."""
import pytest

from factory.avatar import candidate_dependencies as CD


def _candidate(tmp_path, version, albedo=b"albedo-" , normal=b"normal-"):
    root = tmp_path / "deps"
    a = CD.write_once(CD.versioned_path(root, version, "albedo.png"), albedo + version.encode())
    n = CD.write_once(CD.versioned_path(root, version, "normal.png"), normal + version.encode())
    blend = tmp_path / ("cand-%s.blend" % version)
    blend.write_bytes(b"blend " + version.encode())
    return root, blend, CD.bind(blend, version, root, [a["path"], n["path"]])


def test_later_version_cannot_overwrite_an_earlier_texture(tmp_path):
    root, _, m5 = _candidate(tmp_path, "v005")
    before = {e["name"]: e["sha256"] for e in m5["dependencies"]}
    with pytest.raises(CD.DependencyRefused):                          # the 2026-11-17 failure: the next version writing the same file
        CD.write_once(CD.versioned_path(root, "v005", "albedo.png"), b"albedo of the next version")
    _, _, m6 = _candidate(tmp_path, "v006")                            # its own folder: fine
    assert CD.verify(m5) == [] and CD.verify(m6) == []
    assert {e["name"]: CD.sha256_file(e["path"]) for e in m5["dependencies"]} == before
    assert CD.shared_dependency_problems([m5, m6]) == []
    assert m5["dependency_digest"] != m6["dependency_digest"]


def test_identical_rewrite_is_a_noop_and_never_touches_the_file(tmp_path):
    p = CD.versioned_path(tmp_path, "v1", "a.png")
    assert CD.write_once(p, b"x")["written"] is True
    assert CD.write_once(p, b"x")["written"] is False


def test_dependency_outside_its_version_folder_is_refused(tmp_path):
    root, blend, _ = _candidate(tmp_path, "v005")
    shared = tmp_path / "textures" / "arm_a_albedo_b2.png"             # the old shared location
    shared.parent.mkdir(); shared.write_bytes(b"shared")
    with pytest.raises(CD.DependencyRefused):
        CD.bind(blend, "v005", root, [shared])
    with pytest.raises(CD.DependencyRefused):                          # another version's file
        CD.bind(blend, "v006", root, [CD.versioned_path(root, "v005", "albedo.png")])
    with pytest.raises(CD.DependencyRefused):
        CD.versioned_path(root, "v006", "../v005/albedo.png")
    with pytest.raises(CD.DependencyRefused):
        CD.version_dir(root, "../v005")


def test_two_versions_reading_one_file_are_reported(tmp_path):
    _, _, m5 = _candidate(tmp_path, "v005")
    m6 = dict(m5, version="v006")                                      # a record that claims the same files for the next version
    assert CD.shared_dependency_problems([m5, m6])


def test_changed_dependency_invalidates_the_evidence(tmp_path):
    _, _, m = _candidate(tmp_path, "v007")
    capture = {"file": "front.png", "candidate_binding": CD.evidence_binding(m)}
    assert CD.evidence_problems(capture, m) == []
    dep = m["dependencies"][0]["path"]
    with open(dep, "wb") as f:                                         # something bypassed write_once
        f.write(b"changed afterwards")
    problems = CD.evidence_problems(capture, m)
    assert problems and any("appearance has changed" in p for p in problems)
    assert CD.verify(m)


def test_changed_candidate_file_or_missing_binding_invalidates(tmp_path):
    _, blend, m = _candidate(tmp_path, "v007")
    assert CD.evidence_problems({"file": "front.png"}, m)              # no binding never defaults to valid
    assert CD.evidence_problems({"candidate_binding": {"candidate_sha256": "0" * 64, "dependency_digest": m["dependency_digest"]}}, m)
    _, _, other = _candidate(tmp_path, "v008")
    assert CD.evidence_problems({"candidate_binding": CD.evidence_binding(other)}, m)
    ok = {"candidate_binding": CD.evidence_binding(m)}
    blend.write_bytes(b"resaved")
    assert CD.evidence_problems(ok, m)


def test_missing_dependency_is_a_problem_not_a_pass(tmp_path):
    _, _, m = _candidate(tmp_path, "v007")
    m["dependencies"][0]["path"] = str(tmp_path / "gone.png")
    assert any("missing" in p for p in CD.verify(m))
    m2 = dict(m, dependencies=m["dependencies"][:1])                   # a dependency dropped from the list
    assert any("digest" in p for p in CD.verify(m2))


# ---- explicit immutable shared bindings, unbound references and incorrectly versioned entries (2026-11-18) ----

def _shared_file(tmp_path, name="trousers_albedo.png", data=b"the parent's garment texture"):
    p = tmp_path / "parent-textures" / name
    p.parent.mkdir(exist_ok=True)
    p.write_bytes(data)
    return p


def test_a_manifest_written_before_shared_bindings_existed_still_verifies_unchanged(tmp_path):
    import hashlib
    import json
    root, blend, m = _candidate(tmp_path, "v005")
    assert all("kind" not in e for e in m["dependencies"])              # owned entries are written exactly as before: no new field
    old = hashlib.sha256(json.dumps(sorted((e["name"], e["sha256"]) for e in m["dependencies"]), separators=(",", ":")).encode("utf-8")).hexdigest()
    assert m["dependency_digest"] == old                                # and the digest of an owned-only manifest is the digest it always had
    assert set(m) == {"schema", "version", "candidate_file", "candidate_sha256", "candidate_bytes", "dependencies", "dependency_digest"}
    assert CD.verify(m) == [] and CD.versioning_problems(m) == []
    assert CD.reference_problems([e["path"] for e in m["dependencies"]], m) == []
    assert CD.evidence_problems({"candidate_binding": CD.evidence_binding(m)}, m) == []


def test_a_shared_binding_is_recorded_digested_and_verified_live_but_never_owned(tmp_path):
    root, blend, owned_only = _candidate(tmp_path, "v005")
    shared = _shared_file(tmp_path)
    own = [e["path"] for e in owned_only["dependencies"]]
    m = CD.bind(blend, "v005", root, own, shared=[shared])
    e = next(e for e in m["dependencies"] if e.get("kind") == "shared")
    assert e["path"] == str(shared.resolve()) and e["sha256"] == CD.sha256_file(shared) and e["bytes"] == shared.stat().st_size
    assert [CD.kind_of(x) for x in m["dependencies"]] == ["owned", "owned", "shared"]
    assert m["dependency_digest"] != owned_only["dependency_digest"]    # the shared file is part of what the candidate looks like
    assert CD.verify(m) == [] and CD.reference_problems(own + [str(shared)], m) == []
    assert shared.read_bytes() == b"the parent's garment texture"       # binding never writes it
    shared.write_bytes(b"replaced by its owner")
    assert any("no longer matches" in p for p in CD.verify(m))
    assert CD.evidence_problems({"candidate_binding": CD.evidence_binding(m)}, m)
    shared.unlink()
    assert any("missing" in p for p in CD.verify(m))


def test_a_shared_binding_must_exist_once_and_outside_the_versions_own_folder(tmp_path):
    root, blend, m = _candidate(tmp_path, "v005")
    own = [e["path"] for e in m["dependencies"]]
    with pytest.raises(CD.DependencyRefused, match="own file, not a shared binding"):
        CD.bind(blend, "v005", root, own[:1], shared=own[1:])
    with pytest.raises(CD.DependencyRefused, match="missing"):
        CD.bind(blend, "v005", root, own, shared=[tmp_path / "gone.png"])
    shared = _shared_file(tmp_path)
    with pytest.raises(CD.DependencyRefused, match="bound twice"):
        CD.bind(blend, "v005", root, own, shared=[shared, shared])
    with pytest.raises(CD.DependencyRefused):                          # a file outside the version folder is still never OWNED
        CD.bind(blend, "v005", root, own + [shared])
    a, b = _shared_file(tmp_path, "a.png"), tmp_path / "other" / "a.png"   # two shared files of one name in different folders are two bindings
    b.parent.mkdir()
    b.write_bytes(b"another a.png")
    assert CD.verify(CD.bind(blend, "v005", root, own, shared=[a, b])) == []


def test_a_parent_versions_file_can_be_shared_without_being_reported_as_double_ownership(tmp_path):
    root, _, m5 = _candidate(tmp_path, "v005")
    blend6 = tmp_path / "cand-v006.blend"
    blend6.write_bytes(b"blend v006")
    own6 = CD.write_once(CD.versioned_path(root, "v006", "albedo.png"), b"albedo v006")["path"]
    m6 = CD.bind(blend6, "v006", root, [own6], shared=[CD.versioned_path(root, "v005", "normal.png")])
    assert CD.verify(m6) == [] and CD.versioning_problems(m6) == []
    assert CD.shared_dependency_problems([m5, m6]) == []                # v006 reads v005's file; it does not own it and never writes it
    assert CD.shared_dependency_problems([m5, dict(m5, version="v006")])  # two OWNERS of one file are still reported


def test_a_reference_the_manifest_does_not_bind_is_an_unbound_dependency(tmp_path):
    root, blend, m = _candidate(tmp_path, "v005")
    own = [e["path"] for e in m["dependencies"]]
    stray = _shared_file(tmp_path, "panel_albedo.png")
    problems = CD.reference_problems(own + [str(stray)], m)
    assert len(problems) == 1 and "unbound dependency" in problems[0] and "panel_albedo.png" in problems[0]
    assert any("unbound dependency" in p for p in CD.reference_problems(["//textures/relative.png"], m))   # a path that cannot be matched is never taken as bound
    assert CD.reference_problems([own[0].upper() if __import__("os").name == "nt" else own[0]], m) == []    # one file, one spelling
    assert CD.reference_problems([], m) == []


def test_an_owned_entry_outside_its_version_folder_is_incorrectly_versioned(tmp_path):
    root, blend, m = _candidate(tmp_path, "v006")
    common = _shared_file(tmp_path, "arm_a_albedo.png", b"albedo-v006")  # the 2026-11-17 layout: one common file every version wrote
    bad = dict(m, dependencies=[dict(m["dependencies"][0], path=str(common)), m["dependencies"][1]])
    assert any("incorrectly versioned" in p and "arm_a_albedo.png" in p for p in CD.versioning_problems(bad))
    assert any("incorrectly versioned" in p for p in CD.reference_problems([str(common), m["dependencies"][1]["path"]], bad))
    other = dict(m, dependencies=[dict(e, path=str(CD.versioned_path(root, "v005", e["name"]))) for e in m["dependencies"]])   # bound as its own, sitting in v005
    assert len(CD.versioning_problems(other)) == 2
    hidden = dict(m, dependencies=[dict(m["dependencies"][0], kind="shared"), m["dependencies"][1]])   # the candidate's own file relabelled as shared
    assert any("bound as shared" in p for p in CD.versioning_problems(hidden))
    assert any("unknown kind" in p for p in CD.verify(dict(m, dependencies=[dict(m["dependencies"][0], kind="borrowed"), m["dependencies"][1]])))


def test_binding_problems_reads_the_record_only(tmp_path):
    _, blend, m = _candidate(tmp_path, "v007")
    ok = {"candidate_binding": CD.evidence_binding(m)}
    blend.write_bytes(b"resaved")                                       # the live file changed: the record half does not look, the full check does
    assert CD.binding_problems(ok, m) == [] and CD.evidence_problems(ok, m)
    assert CD.binding_problems({}, m) == ["evidence carries no candidate and dependency binding"] == CD.evidence_problems({}, m)
    assert CD.binding_problems({"candidate_binding": dict(ok["candidate_binding"], dependency_digest="0" * 64)}, m) == ["evidence was made against other dependencies"]


# ---- 2026-11-18: the inventory is required by what the saved file IS, and the save step writes it from the read-back ----

def test_whether_a_file_can_read_external_files_is_decided_by_the_file_not_by_a_label(tmp_path):
    import zipfile

    def made(name, data):
        p = tmp_path / name
        p.write_bytes(data)
        return p
    assert CD.external_reference_capability(made("a.blend", b"anything")) == (CD.CARRIES, "blend")
    assert CD.external_reference_capability(made("a.fbx", b"x")) == (CD.CARRIES, "fbx")
    assert CD.external_reference_capability(made("a.glb", b"x")) == (CD.CARRIES, "glb")
    assert CD.external_reference_capability(made("a.gltf", b"{}")) == (CD.CARRIES, "gltf")
    assert CD.external_reference_capability(made("renamed.npz", b"BLENDER-v405 a scene under a data name")) == (CD.CARRIES, "blend")     # the bytes outrank the name
    assert CD.external_reference_capability(made("renamed.bin", b"glTF\x02\x00\x00\x00")) == (CD.CARRIES, "glb")
    with zipfile.ZipFile(tmp_path / "arrays.npz", "w") as z:
        z.writestr("P.npy", b"\x93NUMPY")
    assert CD.external_reference_capability(tmp_path / "arrays.npz") == (CD.SELF_CONTAINED_FORMAT, "npz")
    assert CD.external_reference_capability(made("view.png", b"\x89PNG\r\n\x1a\n....")) == (CD.SELF_CONTAINED_FORMAT, "png")
    # not knowing is never "has no dependencies": a data NAME over other bytes, an unknown type, no type, a missing file
    assert CD.external_reference_capability(made("fake.npz", b"not a zip"))[0] == CD.UNESTABLISHED
    assert CD.external_reference_capability(made("subject.bin", b"opaque"))[0] == CD.UNESTABLISHED
    assert CD.external_reference_capability(made("subject", b"opaque"))[0] == CD.UNESTABLISHED
    assert CD.external_reference_capability(made("record.json", b"{}"))[0] == CD.UNESTABLISHED
    assert CD.external_reference_capability(tmp_path / "gone.blend") == (CD.UNESTABLISHED, "unreadable")


def test_the_save_side_inventory_binds_owned_and_shared_references_from_the_read_back(tmp_path):
    root, blend, m = _candidate(tmp_path, "v009")
    parent = tmp_path / "parent" / "trousers.png"
    parent.parent.mkdir(); parent.write_bytes(b"the parent's texture")
    a, n = (str(CD.versioned_path(root, "v009", x)) for x in ("albedo.png", "normal.png"))
    inv = CD.inventory(blend, "v009", root, [["A", a, False], ["A again", a, False], {"path": n}, str(parent), ["packed", "//inside.png", True]], shared=[parent])
    man, rb = inv["manifest"], inv["saved_file_references"]
    assert not inv["self_contained"] and CD.verify(man) == [] and man["candidate_sha256"] == CD.sha256_file(blend)
    assert sorted((CD.kind_of(e), e["name"]) for e in man["dependencies"]) == [("owned", "albedo.png"), ("owned", "normal.png"), ("shared", "trousers.png")]
    assert rb["schema"] == CD.SAVED_REFERENCES and rb["candidate_sha256"] == man["candidate_sha256"] and len(rb["images"]) == 5
    assert CD.reference_problems([r[1] for r in rb["images"] if not r[2]], man) == []
    assert man["dependency_digest"] != m["dependency_digest"]                                  # the shared binding is part of the identity


def test_the_save_side_inventory_refuses_what_it_cannot_bind_and_writes_nothing(tmp_path):
    root, blend, _ = _candidate(tmp_path, "v009")
    _candidate(tmp_path, "v008")
    a = str(CD.versioned_path(root, "v009", "albedo.png"))
    stray = tmp_path / "textures" / "stray.png"
    stray.parent.mkdir(); stray.write_bytes(b"stray")
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    for refs, shared, named in (([a, str(stray)], [], "unbound dependency"),                                              # read by the file, bound nowhere
                                ([a, str(CD.versioned_path(root, "v008", "albedo.png"))], [], "incorrectly versioned"),     # another version's file, not declared shared
                                ([a, "//textures/relative.png"], [], "not an absolute path"),
                                ([a, str(CD.versioned_path(root, "v009", "gone.png"))], [], "is missing"),
                                ([a], [stray], "does not read"),                                                           # a shared binding the read-back does not contain
                                ([a, 7], [], "cannot be read")):
        with pytest.raises(CD.DependencyRefused, match=named):
            CD.write_inventory(blend, "v009", root, refs, shared=shared)
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before


def test_a_candidate_that_reads_nothing_gets_the_explicit_self_contained_inventory(tmp_path):
    blend = tmp_path / "alone.blend"
    blend.write_bytes(b"everything packed inside")
    out = CD.write_inventory(blend, "v001", tmp_path / "deps", [["packed", "//inside.png", True]])
    import json
    man = json.loads(open(out["manifest"]["path"], encoding="utf-8").read())
    rb = json.loads(open(out["saved_file_references"]["path"], encoding="utf-8").read())
    assert out["self_contained"] and man["dependencies"] == [] and man["dependency_digest"] == CD.digest([]) and CD.verify(man) == []
    assert man["candidate_sha256"] == rb["candidate_sha256"] == CD.sha256_file(blend) == out["declaration"]["candidate_sha256"]
    assert out["declaration"] == {"schema": CD.DECLARATION, "candidate_sha256": man["candidate_sha256"], "manifest": out["manifest"], "saved_file_references": out["saved_file_references"]}
    assert CD.write_inventory(blend, "v001", tmp_path / "deps", [["packed", "//inside.png", True]]) == out      # the same inventory again is a no-op
    with pytest.raises(CD.DependencyRefused):                                                                     # another read-back for the same version is never written over it
        CD.write_inventory(blend, "v001", tmp_path / "deps", [])
    with open(blend, "ab") as f:
        f.write(b"resaved")
    assert CD.verify(man)                                                                                         # the inventory is of the exact bytes


def test_the_declaration_schema_is_one_value_in_both_modules():
    from factory.qa import approval_readiness as R
    assert R.DEPENDENCY_DECLARATION == CD.DECLARATION
