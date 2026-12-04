"""Audit 2026-11-12 O6, Codex's review of 4a054a91 (findings O6-R1 to R4), with the ACTUAL derivation.

test_ops_mission_cache.py stands a toy in for `active_mission.derive`; these four findings live in what the real derivation reads, so here the real `derive`,
`iteration.reference_target`, `require_current`, candidate discovery and the bridge's responses run on a tiny temporary checkout (the shape of Codex's probe world).  Only git
metadata and the canonical-root lookup are stubbed (no subprocess); a `count` wrapper around the real derivation counts calls and, where a case needs it, edits a toy file after
the real derivation has read it.  No verdict is mocked.  The sharing lock is a real Windows share-mode-0 handle.  No application and no production work is started.

    R1  an unreadable PROJECT.json (malformed, locked, wrong shape) is an UNKNOWN appearance policy and refuses; it is never an empty policy
    R2  a candidate / target that changed after the derivation read it is not published or reused as verified CURRENT
    R3  candidate-discovery and authority evidence (pointer, preview ledger, rulings, baseline policy): additions, changes and removals
    R4  a relative `gitdir:` pointer is resolved from the directory that contains `.git`
    R5  (Codex's re-check of d7f8c0b1) a shared input that changes after the last shared check and before the entry is stored: the stored signature is the evidence the
        record was derived from, so the next read derives again instead of certifying the old verdict"""
import contextlib
import ctypes
import hashlib
import json
import sys
import time

import pytest

from factory.avatar import active_mission as AM
from factory.chronicle import iteration as IT
from factory.ops import registry, service
from factory.supervisor import lease

pytestmark = pytest.mark.record_not_live

SESSION, PRODUCT = "studio-real-derive", "probe-avatar"
windows = pytest.mark.skipif(sys.platform != "win32", reason="a share-mode-0 handle is a Windows file lock")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


@contextlib.contextmanager
def no_sharing(path):
    """A real exclusive handle: os.stat still succeeds, every read fails with a sharing violation."""
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateFileW(str(path), 0x80000000, 0, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        kernel.CloseHandle(handle)


class World:
    def __init__(self, root, monkeypatch, pointer=True):
        self.root, self.calls, self.after = root, [], None
        self.candidate = root / "builds" / "source" / "candidate.blend"
        self.target = root / "assets" / "target.png"
        self.pointer = root / "builds" / "source" / "CURRENT-MASTER.json"
        self.project = root / "avatar-projects" / PRODUCT / "PROJECT.json"
        self.ledger = root / "builds" / "_preview" / PRODUCT / "ledger.jsonl"
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"not an image: tiny target fixture")
        self.candidate.parent.mkdir(parents=True)
        self.candidate.write_bytes(b"not an avatar: tiny candidate fixture")
        self.target_hash, self.candidate_hash = sha(self.target.read_bytes()), sha(self.candidate.read_bytes())
        if pointer:
            self.point()
        put(self.project, self.policy(self.target_hash))
        put(root / "contracts" / "reference" / (PRODUCT + "-final-target.json"), {"avatar_id": PRODUCT, "hierarchy": [
            {"rank": 1, "status": "CURRENT", "path": self.target.relative_to(root).as_posix(), "sha256": self.target_hash}]})
        put(root / "chronicle" / "COORDINATING_CHECKOUT.json", {"checkout": str(root), "interface": "studio", "interface_session": SESSION, "declared_by": "toy fixture only", "declared": "2026-11-13"})
        (root / "factory" / "ops").mkdir(parents=True)
        monkeypatch.setattr(AM, "git_info", lambda r: {"toplevel": str(r), "branch": "fixture", "linked_worktree": False})
        monkeypatch.setattr(lease, "canonical_root", lambda r: type(root)(r))
        monkeypatch.setenv("AF_MISSION_NO_HOST_PROBE", "1")
        live = IT.live_authority(root, PRODUCT)
        opened = {"schema": IT.OPEN_SCHEMA, "iteration_id": "plan-1", "kind": "plan", "opened_utc": "2026-11-13T00:00:00Z", "subject": "toy read-only check", "scope": "toy fixture only",
                  "source_sha256": self.candidate_hash, "lineage_id": live["lineage_id"], "mission": live["mission"], "target_sha256": live["target_sha256"], "lesson_set_digest": live["lesson_set_digest"]}
        opened["receipt_digest"] = IT.receipt_digest(opened)
        put(root / IT.ROOT / PRODUCT / "plan-1" / "open.json", opened)
        self.real = AM.derive
        monkeypatch.setattr(AM, "derive", self.count)
        self.bridge = service.Bridge(root, session=SESSION, read_only=False)

    def count(self, repo, **kw):
        """The REAL derivation, counted.  `after` (when set) runs once it has returned its verdict: the stand-in for a file edited while the derivation was running."""
        got = self.real(repo, **kw)
        self.calls.append(got.get("status"))
        if self.after:
            hook, self.after = self.after, None
            hook()
        return got

    def policy(self, motif, **extra):
        return {"product_id": PRODUCT, "appearance_policy": {"current_motif_authority": {"sha256": motif}, **extra}}

    def point(self, to=None):
        put(self.pointer, {"current_sha256": self.candidate_hash, "current": (to or self.candidate).relative_to(self.root).as_posix()})

    def read(self, fresh=False):
        return self.bridge.ownership(PRODUCT, plan=True, fresh=fresh)

    def writers_enabled(self):
        return [x["operation"] for x in self.bridge.operations(PRODUCT)["operations"] if x["enabled"] and registry.operations()[x["operation"]].mutating]


@pytest.fixture
def w(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def refused(own, word=None):
    assert own["may_mutate"] is False and own["plan"]["status"] != "CURRENT", own
    assert word is None or any(word in x for x in own["why"]), own["why"]
    return own


# --------------------------------------------------------------------------- controls
def test_control_the_real_derivation_is_current_cached_once_and_bound_to_the_files_it_read(w):
    first = w.read()
    assert first["may_mutate"] is True and first["plan"]["status"] == "CURRENT" and first["plan"]["cache"] ["verified"] is True, first
    for _ in range(4):
        again = w.read()
        assert again["may_mutate"] is True and again["plan"]["cache"]["source"] == "CACHED" and again["plan"]["cache"]["verified"] is True
    assert w.calls == ["CURRENT"] and "finish-repair" in w.writers_enabled() and w.calls == ["CURRENT"]            # one real derivation for six status reads
    read = {row["path"] for row in w.bridge._plans[PRODUCT]["record"]["checked_files"]}
    assert {str(w.candidate), str(w.pointer), str(w.target)} <= read                                                 # the candidate, the pointer that named it and the target, as read
    w.candidate.write_bytes(b"normal candidate edit")
    refused(w.read(), "re-hashes")
    assert w.writers_enabled() == []


def test_control_a_readable_package_without_an_appearance_policy_is_still_permitted(w):
    put(w.project, {"product_id": PRODUCT})
    assert AM.appearance_policy(w.project) == ({}, None)
    assert w.read(fresh=True)["may_mutate"] is True and w.read()["may_mutate"] is True and IT.reference_target(w.root, PRODUCT)["sha256"] == w.target_hash


# --------------------------------------------------------------------------- R1
def _motif(w):
    return w.policy("f" * 64)


def _forbidden(w):
    return w.policy(w.target_hash, forbidden_appearance_sources=[{"sha256": w.target_hash}])


def _legacy(w):
    return w.policy(w.target_hash, legacy_construction_bases=[{"sha256": w.target_hash}])


BROKEN = {"malformed": "{malformed json", "empty": "", "not-an-object": "[1, 2]", "policy-not-an-object": json.dumps({"product_id": PRODUCT, "appearance_policy": "none"}),
          "list-of-wrong-type": json.dumps({"product_id": PRODUCT, "appearance_policy": {"forbidden_appearance_sources": "all"}})}


@pytest.mark.parametrize("restrictive", [_motif, _forbidden, _legacy], ids=["motif", "forbidden", "legacy"])
@pytest.mark.parametrize("broken", sorted(BROKEN))
def test_r1_a_package_that_cannot_be_read_refuses_and_never_drops_the_restriction_it_held(w, restrictive, broken):
    put(w.project, restrictive(w))
    refused(w.read(fresh=True))                                                                                      # readable and restrictive: refused (the control)
    w.project.write_text(BROKEN[broken], encoding="utf-8")
    fresh = refused(w.read(fresh=True), "UNKNOWN")                                                                   # unreadable: still refused, and for the stated reason (it was CURRENT / may_mutate)
    assert "cache" not in fresh["plan"]
    with pytest.raises(AM.ActiveMissionRefused, match="UNKNOWN"):
        AM.require_current(w.root, PRODUCT)
    with pytest.raises(IT.IterationError, match="cannot be established"):
        IT.reference_target(w.root, PRODUCT)
    for _ in range(2):
        shown = refused(w.read(), "grants nothing")                                                                  # the cached display path: refused, UNVERIFIED, and not stored
        assert shown["plan"]["cache"]["verified"] is False and shown["plan"]["cache"]["source"] == "DERIVED_NOW" and "could not read evidence" in shown["plan"]["cache"]["why"]
    assert w.bridge._plans == {} and w.writers_enabled() == []
    put(w.project, restrictive(w))                                                                                   # readable again and still restrictive: refused for the restriction itself
    back = refused(w.read())
    assert not any("UNKNOWN" in x for x in back["why"]) and back["plan"]["cache"]["verified"] is True
    put(w.project, w.policy(w.target_hash))                                                                          # readable and permitting: recovered by the next read, nothing lingers
    assert w.read()["may_mutate"] is True and w.read(fresh=True)["may_mutate"] is True and "finish-repair" in w.writers_enabled()


@windows
@pytest.mark.parametrize("restrictive", [_motif, _forbidden, _legacy], ids=["motif", "forbidden", "legacy"])
def test_r1_a_sharing_locked_package_refuses_fresh_and_displayed_and_recovers_when_unlocked(w, restrictive):
    put(w.project, restrictive(w))
    refused(w.read(fresh=True))
    with no_sharing(w.project):
        assert service._stat(w.project) is not None                                                                  # the lock is invisible to stat: only the derivation can tell
        refused(w.read(fresh=True), "UNKNOWN")
        with pytest.raises(AM.ActiveMissionRefused):
            AM.require_current(w.root, PRODUCT)
        with pytest.raises(IT.IterationError):
            IT.reference_target(w.root, PRODUCT)
        shown = refused(w.read(), "grants nothing")
        assert shown["plan"]["cache"]["verified"] is False and w.bridge._plans == {} and w.writers_enabled() == []
    after = refused(w.read())                                                                                        # unlocked: the restriction is read again, with no stale record in between
    assert after["plan"]["cache"]["source"] == "DERIVED_NOW" and after["plan"]["cache"]["verified"] is True and not any("UNKNOWN" in x for x in after["why"])
    refused(w.read(fresh=True))


@windows
def test_r1_a_lock_on_a_permitting_package_refuses_new_derivations_and_recovers_immediately(w):
    assert w.read()["may_mutate"] is True
    with no_sharing(w.project):
        refused(w.read(fresh=True), "UNKNOWN")                                                                       # a mutation derives afresh and is refused while the policy cannot be read
        w.bridge._plans.clear()                                                                                      # a status read that has to derive under the lock:
        shown = refused(w.read(), "grants nothing")
        assert shown["plan"]["cache"]["verified"] is False and w.bridge._plans == {}
    ok = w.read()
    assert ok["may_mutate"] is True and ok["plan"]["cache"]["source"] == "DERIVED_NOW" and w.read(fresh=True)["may_mutate"] is True


# --------------------------------------------------------------------------- R2
@pytest.mark.parametrize("asset", ["candidate", "target", "pointer"])
def test_r2_a_file_that_changes_after_the_initial_derivation_read_it_is_not_published_or_cached_as_current(w, asset):
    w.after = lambda: getattr(w, asset).write_bytes(b"changed after hashing, before the result returned")
    first = w.read()
    assert w.calls == ["CURRENT"]                                                                                    # the real derivation did say CURRENT, about the file as it WAS
    assert first["may_mutate"] is False and first["plan"]["cache"]["verified"] is False and "changed after it was read" in first["plan"]["cache"]["why"], first
    assert any("grants nothing" in x for x in first["why"]) and w.bridge._plans == {} and w.writers_enabled() == []
    second = refused(w.read())                                                                                       # and the next read judges the file as it is
    assert w.calls == ["CURRENT", "MISMATCH"] and second["plan"]["cache"]["verified"] is (asset == "target")           # (the listing above derived it; an unfound candidate stays UNVERIFIED)
    refused(w.read(fresh=True))


@pytest.mark.parametrize("asset", ["candidate", "target", "pointer"])
def test_r2_the_same_on_a_refresh_of_an_existing_cache_entry(w, asset, monkeypatch):
    assert w.read()["may_mutate"] is True and w.read()["plan"]["cache"]["source"] == "CACHED"
    real = time.time
    monkeypatch.setattr(service.time, "time", lambda: real() + service.PLAN_TTL_S + 1.0)                             # the entry expires: a refresh
    w.after = lambda: getattr(w, asset).write_bytes(b"changed after hashing, before the result returned")
    shown = w.read()
    assert shown["may_mutate"] is False and shown["plan"]["cache"]["verified"] is False and w.bridge._plans == {} and w.calls == ["CURRENT", "CURRENT"]
    refused(w.read())


def test_r2_an_unchanged_refresh_is_still_cached_and_single_flight(w, monkeypatch):
    w.read()
    real = time.time
    monkeypatch.setattr(service.time, "time", lambda: real() + service.PLAN_TTL_S + 1.0)
    assert w.read()["plan"]["cache"]["source"] == "DERIVED_NOW"
    monkeypatch.setattr(service.time, "time", real)
    assert w.read()["plan"]["cache"]["source"] == "DERIVED_NOW"                                                      # an entry stamped in the future is not young
    assert [w.read()["plan"]["cache"]["source"] for _ in range(3)] == ["CACHED"] * 3 and len(w.calls) == 3


# --------------------------------------------------------------------------- R3
def _emptied(w):
    put(w.pointer, {})


def _deleted(w):
    w.pointer.unlink()


def _repointed(w):
    w.point(w.root / "builds" / "source" / "moved-away.blend")


def _other_hash(w):
    put(w.pointer, {"current_sha256": "0" * 64, "current": w.candidate.relative_to(w.root).as_posix()})


@pytest.mark.parametrize("change", [_emptied, _deleted, _repointed, _other_hash], ids=["emptied", "deleted", "repointed", "other-hash"])
def test_r3_removing_or_changing_the_only_candidate_pointer_is_reflected_and_no_writer_stays_enabled(w, change):
    assert w.read()["may_mutate"] is True and "finish-repair" in w.writers_enabled()
    before = service.input_signature(w.root, w.bridge._plans[PRODUCT]["record"])
    change(w)                                                                                                        # the candidate's bytes are untouched: only the evidence that finds it moved
    assert service.input_signature(w.root, w.bridge._plans[PRODUCT]["record"]) != before
    shown = refused(w.read(), "no recorded path")
    assert shown["plan"]["cache"]["verified"] is False and w.writers_enabled() == []                                 # unfound: refused AND marked unverified (new evidence is not watched)
    refused(w.read(fresh=True))


def test_r3_a_candidate_that_was_not_found_is_shown_unverified_and_a_new_pointer_is_picked_up_within_the_retry_bound(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, pointer=False)
    first = refused(w.read(), "no recorded path")
    assert first["plan"]["cache"]["verified"] is False and "not watched" in first["plan"]["cache"]["why"] and any("grants nothing" in x for x in first["why"])
    w.point()                                                                                                        # ADDITION of discovery evidence somewhere under builds/: no inventory lists it
    held = refused(w.read())
    assert held["plan"]["cache"]["source"] == "CACHED" and held["plan"]["cache"]["verified"] is False and w.writers_enabled() == [] and len(w.calls) == 1
    assert w.read(fresh=True)["may_mutate"] is True                                                                  # a fresh derivation sees it at once
    real = time.time
    monkeypatch.setattr(service.time, "time", lambda: real() + service.DISCOVERY_RETRY_S + 0.5)
    found = w.read()
    assert found["may_mutate"] is True and found["plan"]["cache"]["verified"] is True and "finish-repair" in w.writers_enabled()
    assert service.DISCOVERY_RETRY_S <= 30


def test_r3_the_live_preview_ledger_as_discovery_evidence_addition_change_and_removal(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, pointer=False)
    refused(w.read(), "no recorded path")
    row = {"preview_id": "pv-1", "event": "PREPARING", "identity": {"candidate_sha256": w.candidate_hash, "candidate_path": str(w.candidate)}}
    w.ledger.parent.mkdir(parents=True)
    w.ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")                                                    # ADDED: a listed input, so the very next read derives again
    found = w.read()
    assert found["may_mutate"] is True and found["plan"]["cache"]["source"] == "DERIVED_NOW" and found["plan"]["cache"]["verified"] is True and w.read()["plan"]["cache"]["source"] == "CACHED"
    row["identity"]["candidate_path"] = str(w.root / "builds" / "source" / "elsewhere.blend")
    w.ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")                                                    # CHANGED
    refused(w.read(), "no recorded path")
    row["identity"]["candidate_path"] = str(w.candidate)
    w.ledger.write_text(json.dumps(row) + "\n\n", encoding="utf-8")
    assert w.read()["may_mutate"] is True
    w.ledger.unlink()                                                                                                # REMOVED
    refused(w.read(), "no recorded path")
    assert w.writers_enabled() == []


def test_r3_authority_evidence_added_changed_and_removed_causes_a_new_derivation(w):
    rulings = w.root / "avatar-projects" / PRODUCT / "candidate-rulings.json"
    policy = w.root / "contracts" / "carrier-baseline-policy.json"
    w.read()
    assert w.read()["plan"]["cache"]["source"] == "CACHED" and len(w.calls) == 1
    steps = [lambda: put(rulings, {"rulings": [{"sha256": w.candidate_hash, "ruling": "REJECTED", "by": "fixture"}]}),          # added
             lambda: put(rulings, {"rulings": [{"sha256": w.candidate_hash, "ruling": "REJECTED", "by": "fixture", "note": "changed"}]}),
             rulings.unlink,                                                                                                # removed
             lambda: put(policy, {"schema": "fixture"}), policy.unlink]
    for n, step in enumerate(steps, 2):
        step()
        assert w.read()["plan"]["cache"]["source"] == "DERIVED_NOW" and len(w.calls) == n                            # each one is a re-derivation, never a reuse
        assert w.read()["plan"]["cache"]["source"] == "CACHED"
    put(rulings, {"rulings": [{"sha256": w.candidate_hash, "ruling": "REJECTED", "by": "fixture"}]})
    w.read()
    assert any("standing ruling" in x for x in w.bridge._plans[PRODUCT]["record"]["warnings"])                        # and the real derivation did join the ruling


# --------------------------------------------------------------------------- R5
def _restrictive_policy(w):
    put(w.project, w.policy("f" * 64, superseded_appearance_sources=["new explicit restriction"]))                  # an ordinary write of a different size


def _second_open_plan(w):
    doc = json.loads((w.root / IT.ROOT / PRODUCT / "plan-1" / "open.json").read_text("utf-8"))
    doc.update(iteration_id="plan-2", opened_utc="2026-11-13T01:00:00Z")
    doc.pop("receipt_digest")
    doc["receipt_digest"] = IT.receipt_digest(doc)
    put(w.root / IT.ROOT / PRODUCT / "plan-2" / "open.json", doc)                                                    # two open plans: exactly one is required


def _ledger_points_elsewhere(w):
    row = {"preview_id": "pv-1", "event": "PREPARING", "identity": {"candidate_sha256": w.candidate_hash, "candidate_path": str(w.root / "builds" / "source" / "elsewhere.blend")}}
    w.ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")


def _publication(w, monkeypatch, change, at, refresh):
    """Run one status read whose derivation is real, with `change` applied at a chosen point of the cache's publication: "after-shared-check" = right after the SECOND shared
    signature (the one that proves nothing moved during the derivation) was computed, before the entry is stored; "during-derive" = after the derivation read its inputs."""
    if refresh:
        assert w.read()["may_mutate"] is True
        w.bridge._plans[PRODUCT]["at"] -= service.PLAN_TTL_S + 1                                                    # the entry is expired: the next read is a refresh
    calls, real = [], w.bridge._signature

    def signature(record=None, recorded=False):
        got = real(record, recorded)
        if record is None:
            calls.append("shared")
            if at == "after-shared-check" and len(calls) == 2:
                change(w)
        return got
    if at == "during-derive":
        w.after = lambda: change(w)
    with monkeypatch.context() as m:
        m.setattr(w.bridge, "_signature", signature)
        first = w.read()
    assert calls == ["shared", "shared"]                                                                             # the shared inventory is sampled before and after the derivation, and not again
    return first


def _ledger_world(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, pointer=False)
    w.ledger.parent.mkdir(parents=True)
    w.ledger.write_text(json.dumps({"preview_id": "pv-1", "event": "PREPARING", "identity": {"candidate_sha256": w.candidate_hash, "candidate_path": str(w.candidate)}}) + "\n", encoding="utf-8")
    return w


@pytest.mark.parametrize("refresh", [False, True], ids=["initial", "refresh"])
@pytest.mark.parametrize("change, word", [(_restrictive_policy, "motif authority"), (_second_open_plan, "open plans"), (_ledger_points_elsewhere, "no recorded path")], ids=["policy", "plan", "discovery-ledger"])
def test_r5_a_shared_input_that_changes_after_the_last_shared_check_is_never_certified_by_the_stored_signature(tmp_path, monkeypatch, change, word, refresh):
    w = _ledger_world(tmp_path, monkeypatch)
    first = _publication(w, monkeypatch, change, "after-shared-check", refresh)
    assert first["plan"]["status"] == "CURRENT"                                                                      # this answer was computed before the change existed ...
    stored = w.bridge._plans[PRODUCT]["signature"]
    assert stored != service.input_signature(w.root, w.bridge._plans[PRODUCT]["record"], w.bridge._builds)           # ... and what was STORED is the old evidence, not the files as they are now
    second = refused(w.read(), word)                                                                                 # so the very next read derives again (it was CACHED / CURRENT / verified / may_mutate)
    assert second["plan"]["cache"]["source"] == "DERIVED_NOW" and w.calls[-1] == "MISMATCH"
    assert w.writers_enabled() == [] and refused(w.read())["plan"]["status"] == "MISMATCH" and refused(w.read(fresh=True))


@pytest.mark.parametrize("refresh", [False, True], ids=["initial", "refresh"])
@pytest.mark.parametrize("change", [_restrictive_policy, _second_open_plan, _ledger_points_elsewhere], ids=["policy", "plan", "discovery-ledger"])
def test_r5_control_the_same_change_while_the_derivation_runs_is_still_unverified_and_not_stored(tmp_path, monkeypatch, change, refresh):
    w = _ledger_world(tmp_path, monkeypatch)
    first = _publication(w, monkeypatch, change, "during-derive", refresh)
    assert first["may_mutate"] is False and first["plan"]["cache"]["verified"] is False and "changed while it was being derived" in first["plan"]["cache"]["why"] and w.bridge._plans == {}
    refused(w.read())
    assert w.writers_enabled() == []


@pytest.mark.parametrize("refresh", [False, True], ids=["initial", "refresh"])
def test_r5_control_with_no_change_the_stored_signature_is_the_current_one_and_the_entry_is_reused(tmp_path, monkeypatch, refresh):
    w = _ledger_world(tmp_path, monkeypatch)
    first = _publication(w, monkeypatch, lambda w: None, "after-shared-check", refresh)
    assert first["may_mutate"] is True and first["plan"]["cache"]["verified"] is True
    entry = w.bridge._plans[PRODUCT]
    assert entry["signature"] == service.input_signature(w.root, entry["record"], w.bridge._builds) == service.input_signature(w.root, entry["record"], w.bridge._builds, recorded=True)
    assert service.input_signature(w.root, None, w.bridge._builds) == service.shared_signature(w.root, w.bridge._builds) != entry["signature"]
    n = len(w.calls)
    assert [w.read()["plan"]["cache"]["source"] for _ in range(3)] == ["CACHED"] * 3 and len(w.calls) == n and "finish-repair" in w.writers_enabled()
    _restrictive_policy(w)                                                                                           # the earlier kind of change (after the entry exists) is still reflected by the next read
    refused(w.read(), "motif authority")


# --------------------------------------------------------------------------- R4
def _git_world(tmp_path):
    repo, admin, cwd = tmp_path / "work", tmp_path / "admin", tmp_path / "other" / "cwd"
    for p in (repo, admin, cwd):
        p.mkdir(parents=True)
    (admin / "HEAD").write_text("ref: refs/heads/fixture-a\n", encoding="utf-8")
    return repo, admin, cwd


@pytest.mark.parametrize("pointer", ["relative", "absolute"])
def test_r4_the_gitdir_pointer_is_resolved_from_the_directory_that_contains_it(tmp_path, monkeypatch, pointer):
    repo, admin, cwd = _git_world(tmp_path)
    (repo / ".git").write_text("gitdir: %s\n" % ("../admin" if pointer == "relative" else admin), encoding="utf-8")
    monkeypatch.chdir(cwd)                                                                                           # the process works somewhere else
    sampled = service.git_head(repo)
    assert sampled[0] == repo / ".git" and sampled[1].resolve() == (admin / "HEAD").resolve() and service._stat(sampled[1]) is not None
    assert service.mission_inputs(repo, tmp_path / "builds")[-2:] == sampled
    before = service.input_signature(repo, builds=tmp_path / "builds")
    (admin / "HEAD").write_text("ref: refs/heads/other-product-fixture-longer\n", encoding="utf-8")
    moved = service.input_signature(repo, builds=tmp_path / "builds")
    assert moved != before                                                                                           # the real HEAD is the one watched
    (repo / ".git").write_text("gitdir: %s\n\n" % ("../admin" if pointer == "relative" else admin), encoding="utf-8")
    assert service.input_signature(repo, builds=tmp_path / "builds") != moved                                        # and so is the pointer itself


def test_r4_a_plain_git_directory_and_a_pointer_that_names_nothing(tmp_path, w):
    repo, admin, cwd = _git_world(tmp_path / "g")
    (repo / ".git").mkdir()
    assert service.git_head(repo) == [repo / ".git", repo / ".git" / "HEAD"]
    (repo / ".git").rmdir()
    for text in ("", "gitdir:", "not a pointer"):
        (repo / ".git").write_text(text, encoding="utf-8")
        with pytest.raises(OSError):
            service.input_signature(repo, builds=tmp_path / "builds")
    assert w.read()["may_mutate"] is True
    (w.root / ".git").write_text("not a pointer", encoding="utf-8")                                                  # through the bridge: malformed metadata is not an unchanged input
    shown = w.read()
    assert shown["may_mutate"] is False and shown["plan"]["cache"]["verified"] is False and "could not be examined" in shown["plan"]["cache"]["why"] and w.bridge._plans == {}
    (w.root / ".git").unlink()
    assert w.read()["may_mutate"] is True
