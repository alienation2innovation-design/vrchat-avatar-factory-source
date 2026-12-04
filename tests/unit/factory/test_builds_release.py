"""Release of ONE worktree's own builds/ tree (tools/milestone_archive.py release-*, tools/worktree_reclaim_manifest.py, tools/worktree_reclaim.ps1).

A real, tiny git repository with worktrees under tmp_path; every measurement, the OneDrive round trip and the process list are injected.  Nothing here touches a
real builds tree, a real worktree or OneDrive.  The only removals are the tests' own: they delete fixture files to stand in for an interrupted person-run removal.
"""
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from factory import storage as S
from tools import milestone_archive as MA
from tools import worktree_reclaim_manifest as W

GBf = S.GB
FILES = {**{"_work/trial-%02d/out.bin" % i: bytes([65 + i]) * (200 + i) for i in range(9)}, "_work/trial-00/manifest.json": b'{"trial": 0}\n'}


def _git(*a, cwd):
    r = subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, (a, r.stderr)
    return r.stdout.strip()


def _m(free_gb):
    return {"free_bytes": int(free_gb * GBf), "items": {}}


def _cloud(zp, *, attrs=MA.OFFLINE, read_sha=None, timeout_s=5.0):
    """The real `verify` with every OneDrive-dependent part injected: `attrs` is what OneDrive reports for the file, `read_sha` the read of the dehydrated file."""
    return MA.verify(zp, timeout_s, onedrive_running=lambda: True, attributes=lambda p: attrs, set_online_only=lambda p: None, read_sha=read_sha, sleep=lambda s: None, poll_s=0)


def _rewrite(zp, *, drop=None, corrupt=None, add=None):
    """A VALID zip with one member dropped, one member's bytes replaced (same length) or one member added."""
    tmp = zp.with_name(zp.name + ".rewrite")
    with zipfile.ZipFile(zp) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for n in zin.namelist():
            if n == drop:
                continue
            data = zin.read(n)
            zout.writestr(n, (b"#" * len(data)) if n == corrupt else data)
        if add:
            zout.writestr(add, b"not in the inventory")
    tmp.replace(zp)


class Env:
    def __init__(self, tmp_path):
        self.tmp, self.main, self.authority, self.out, self.staging = tmp_path, tmp_path / "main", tmp_path / "authority", tmp_path / "archive", tmp_path / "staging"

    def wt(self, name, files=None):
        p = self.tmp / name
        _git("worktree", "add", "-q", "-b", "w-" + name, str(p), cwd=self.main)
        (p / (name + ".txt")).write_text("x\n", "utf-8")
        _git("add", name + ".txt", cwd=p)
        _git("commit", "-q", "-m", "work in " + name, cwd=p)
        for rel, data in (FILES if files is None else files).items():
            f = p / "builds" / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
        return p

    def release(self, p, **kw):
        kw.setdefault("measured", _m(60.0))
        kw.setdefault("cloud_verify", _cloud)
        kw.setdefault("is_online_only", lambda zp: True)
        return MA.assemble_release(p, self.out, repo=self.authority, staging_dir=self.staging, **kw)

    def revalidate(self, receipt, **kw):
        kw.setdefault("read_sha", MA.sha)
        kw.setdefault("command_lines", "")
        return MA.revalidate_release(receipt, repo=self.authority, **kw)

    def survey(self, **kw):
        kw.setdefault("command_lines", "")
        kw.setdefault("receipts", MA.load_receipts([self.out]))
        return W.survey(self.main, ["main"], [self.main], authority=self.authority, **kw)

    def written(self):
        return sorted(f.name for d in (self.out, self.staging) if d.is_dir() for f in d.iterdir())


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "root", lambda _repo: tmp_path / "_locks" / "storage")          # reservations live in the fixture, never under the real builds root
    monkeypatch.setattr(MA.tempfile, "tempdir", str(tmp_path))                              # the old restore_check extracts into a temp folder: keep it in the fixture
    e = Env(tmp_path)
    e.main.mkdir()
    e.authority.mkdir()
    _git("init", "-q", "-b", "main", cwd=e.main)
    _git("config", "user.email", "t@example.invalid", cwd=e.main)
    _git("config", "user.name", "t", cwd=e.main)
    (e.main / "a.txt").write_text("a\n", "utf-8")
    _git("add", ".", cwd=e.main)
    _git("commit", "-q", "-m", "base", cwd=e.main)
    return e


def _tree(p):
    return MA.inventory_digest(MA.inventory(p / "builds")["files"])


def test_a_full_receipt_carries_the_complete_inventory_and_every_member_is_read_back(env):
    p = env.wt("a")
    rec = env.release(p)
    assert rec["schema"] == "af-builds-release-receipt/1" and rec["status"] == MA.RELEASE_OK and MA.receipt_problems(rec) == []
    assert rec["source"] == {"worktree": str(p.resolve()), "branch": "refs/heads/w-a", "head": _git("rev-parse", "HEAD", cwd=p), "builds": str(p.resolve() / "builds")}
    inv = rec["inventory"]
    assert {r["path"]: (r["bytes"], r["sha256"]) for r in inv["files"]} == {k: (len(v), MA.hashlib.sha256(v).hexdigest()) for k, v in FILES.items()}
    assert inv["count"] == len(FILES) and inv["record_files"] == 1 and inv["sha256"] == MA.inventory_digest(inv["files"])
    ver = rec["verification"]
    assert ver["mode"] == "FULL" and ver["sampled"] is False and ver["members_checked"] == ver["members_expected"] == len(FILES) and ver["ok"] is True
    zp = Path(rec["archive"]["path"])
    assert rec["archive"]["sha256"] == MA.sha(zp) == rec["cloud"]["sha256_after_cloud_recall"] and rec["cloud"]["status"] == "CLOUD_ROUND_TRIP_VERIFIED"
    assert rec["archive"]["online_only_after_verification"] is True and "one worktree at a time" in rec["staging"]["policy"]
    assert json.loads(Path(rec["receipt_path"]).read_text("utf-8"))["status"] == MA.RELEASE_OK
    assert S.reservations(env.authority, alive=lambda *_: True)["live"] == []                 # the staging reservation was released
    assert _tree(p) == inv["sha256"]                                                          # archiving removed nothing
    ok = env.revalidate(rec["receipt_path"])
    assert ok["ok"] is True and ok["reasons"] == []


def test_a_corrupted_member_the_sampled_check_skips_is_caught_by_the_full_verification(env):
    """The old restore_check hashes rows[::step][:4].  A member outside that sample can hold any bytes and its RESTORE_VERIFIED still comes out."""
    p = env.wt("a")
    rec = env.release(p)
    zp, member = Path(rec["archive"]["path"]), rec["archive"]["manifest_member"]
    with zipfile.ZipFile(zp) as z:
        rows = json.loads(z.read(member))["files"]
    step = max(1, len(rows) // 4)
    sampled = {r["as"] for r in rows[::step][:4]}                                              # exactly what restore_check(sample=4) picks
    victim = next(r["as"] for r in rows if r["as"] not in sampled)
    assert len(rows) > 4 and victim.startswith("builds/")
    _rewrite(zp, corrupt=victim)
    old = MA.restore_check(zp, sample=4)
    assert old["status"] == "RESTORE_VERIFIED" and all(c["ok"] for c in old["sampled"]) and victim not in {c["as"] for c in old["sampled"]}   # the sampled check passes it
    full = MA.verify_release_archive(zp, rec["inventory"]["files"], member)
    assert full["ok"] is False and full["sampled"] is False and full["members_checked"] == len(FILES)
    assert [m["path"] for m in full["mismatched"]] == [victim[len("builds/"):]] and full["missing"] == [] and full["extra"] == []
    assert "sampled restore-check" in MA.receipt_problems(old)[0]                             # the sampled record is never a release receipt
    stale = env.revalidate(json.loads(Path(rec["receipt_path"]).read_text("utf-8")))
    assert stale["ok"] is False and "archive's bytes do not match the receipt" in stale["reasons"][0]
    again = MA.reverify_release(rec["receipt_path"], cloud_verify=_cloud, is_online_only=lambda zp: True, repo=env.authority, measured=_m(60.0))
    assert again["status"] == "NOT_VERIFIED" and MA.receipt_problems(again) and again["cloud"]["status"] == "NOT_ATTEMPTED"
    assert [a["status"] for a in again["attempts"]] == [MA.RELEASE_OK, "NOT_VERIFIED"]


def test_a_missing_member_an_extra_member_and_a_vanished_source_file_never_pass(env, monkeypatch):
    p = env.wt("a")
    rec = env.release(p)
    zp, member, rows = Path(rec["archive"]["path"]), rec["archive"]["manifest_member"], rec["inventory"]["files"]
    keep = zp.read_bytes()
    _rewrite(zp, drop="builds/_work/trial-05/out.bin")
    got = MA.verify_release_archive(zp, rows, member)
    assert got["ok"] is False and got["missing"] == ["_work/trial-05/out.bin"] and got["members_checked"] == len(FILES) - 1
    zp.write_bytes(keep)
    _rewrite(zp, add="builds/_work/smuggled.bin")
    got = MA.verify_release_archive(zp, rows, member)
    assert got["ok"] is False and got["extra"] == ["builds/_work/smuggled.bin"] and got["mismatched"] == []
    assert MA.reverify_release(rec["receipt_path"], cloud_verify=_cloud, is_online_only=lambda zp: True, repo=env.authority, measured=_m(60.0))["status"] == "NOT_VERIFIED"
    zp.write_bytes(b"this is not a zip")
    assert MA.verify_release_archive(zp, rows, member)["ok"] is False
    # a source file that is gone, or other bytes, by the time it is archived: refused, and the unfinished archive is removed
    before = env.written()
    real = MA.inventory
    for how, match in (("vanish", "went missing or unreadable during assembly"), ("change", "changed during assembly")):
        q = env.wt("src-" + how)

        def racing(builds, _how=how, **kw):
            inv = real(builds, **kw)
            f = Path(builds) / "_work/trial-03/out.bin"
            f.unlink() if _how == "vanish" else f.write_bytes(b"Z" * f.stat().st_size)
            return inv
        monkeypatch.setattr(MA, "inventory", racing)
        with pytest.raises(MA.ReleaseRefused, match=match):
            env.release(q)
        monkeypatch.setattr(MA, "inventory", real)
        assert env.written() == before and S.reservations(env.authority, alive=lambda *_: True)["live"] == []      # no archive, no partial, no receipt, no held space


def test_a_stale_receipt_is_refused_at_revalidation(env):
    p = env.wt("a")
    rec = env.release(p)
    doc = json.loads(Path(rec["receipt_path"]).read_text("utf-8"))
    b = p / "builds"
    assert env.revalidate(doc)["ok"] is True
    new = b / "_work" / "late.bin"
    new.write_bytes(b"written after the receipt")
    r = env.revalidate(doc)
    assert r["ok"] is False and "1 new, 0 changed, 0 missing" in r["reasons"][0]
    new.unlink()
    f = b / "_work" / "trial-02" / "out.bin"
    orig = f.read_bytes()
    f.write_bytes(b"Z" + orig[1:])                                                            # same size, other bytes: only the full re-hash sees it
    assert MA.receipt_live_problems(doc) == []
    r = env.revalidate(doc)
    assert r["ok"] is False and "0 new, 1 changed, 0 missing" in r["reasons"][0] and "_work/trial-02/out.bin" in r["reasons"][0]
    f.unlink()
    r = env.revalidate(doc)
    assert r["ok"] is False and "0 new, 0 changed, 1 missing" in r["reasons"][0] and "restorable from " + rec["archive"]["path"] in r["reasons"][0]
    f.write_bytes(orig)
    assert env.revalidate(doc)["ok"] is True
    zp = Path(rec["archive"]["path"])
    keep = zp.read_bytes()
    zp.write_bytes(b"other bytes under the same name")
    r = env.revalidate(doc)
    assert r["ok"] is False and "archive's bytes do not match the receipt" in r["reasons"][0]
    assert env.revalidate(doc, read_sha=lambda z: (_ for _ in ()).throw(OSError("cloud recall failed")))["ok"] is False
    zp.unlink()
    r = env.revalidate(doc)
    assert r["ok"] is False and "archive is not present" in r["reasons"][0]
    zp.write_bytes(keep)
    assert env.revalidate(doc)["ok"] is True
    # the tree is in use, the process list is unreadable, the worktree is locked, HEAD moved
    assert "a running process names the tree" in env.revalidate(doc, command_lines="python " + str(p).lower() + "\\tool.py")["reasons"]
    assert env.revalidate(doc, command_lines="unknown")["ok"] is False
    _git("worktree", "lock", "--reason", "agent running", str(p), cwd=env.main)
    assert any("locked (agent running)" in x for x in env.revalidate(doc)["reasons"])
    _git("worktree", "unlock", str(p), cwd=env.main)
    assert env.revalidate(doc)["ok"] is True
    (p / "more.txt").write_text("y\n", "utf-8")
    _git("add", "more.txt", cwd=p)
    _git("commit", "-q", "-m", "the worktree was used", cwd=p)
    assert any("HEAD moved since the receipt" in x for x in env.revalidate(doc)["reasons"])
    # an edited receipt: a sampled verification, or an inventory with a row taken out, is not a full receipt
    sampled = json.loads(json.dumps(doc))
    sampled["verification"].update({"mode": "SAMPLED", "sampled": True, "members_checked": 4})
    assert any("not a FULL verification" in x for x in MA.receipt_problems(sampled)) and env.revalidate(sampled)["ok"] is False
    cut = json.loads(json.dumps(doc))
    cut["inventory"]["files"].pop()
    assert any("count / digest" in x for x in MA.receipt_problems(cut))


def test_no_passing_receipt_while_the_cloud_round_trip_is_not_verified(env):
    waiting = env.release(env.wt("a"), cloud_verify=lambda zp: _cloud(zp, attrs=0, timeout_s=0.05))        # OneDrive has not dehydrated it: the upload is not finished
    assert waiting["status"] == "NOT_VERIFIED" and "did not dehydrate" in waiting["problems"][0] and waiting["verification"]["ok"] is True
    assert any("cloud round trip is not verified" in x for x in MA.receipt_problems(waiting))
    assert json.loads(Path(waiting["receipt_path"]).read_text("utf-8"))["status"] == "NOT_VERIFIED"
    assert env.revalidate(waiting["receipt_path"])["ok"] is False and env.survey()["archived_builds_candidates"] == []
    wrong = env.release(env.wt("b"), cloud_verify=lambda zp: _cloud(zp, read_sha=lambda p: "0" * 64))       # the recalled bytes are not the bytes that went up
    assert wrong["status"] == "NOT_VERIFIED" and "mismatch" in wrong["problems"][0]
    other = env.release(env.wt("c"), cloud_verify=lambda zp: {"status": "CLOUD_ROUND_TRIP_VERIFIED", "sha256_local_before": "1" * 64, "sha256_after_cloud_recall": "1" * 64})
    assert other["status"] == "NOT_VERIFIED" and "other bytes" in other["problems"][0]                     # a round trip of some other file proves nothing about this one
    silent = env.release(env.wt("d"), cloud_verify=lambda zp: None)
    assert silent["status"] == "NOT_VERIFIED"
    assert env.survey()["archived_builds_candidates"] == []
    done = MA.reverify_release(waiting["receipt_path"], cloud_verify=_cloud, is_online_only=lambda zp: True, repo=env.authority, measured=_m(60.0))   # the sync finished: no re-assembly, the same archive
    assert done["status"] == MA.RELEASE_OK and [a["status"] for a in done["attempts"]] == ["NOT_VERIFIED", MA.RELEASE_OK] and done["archive"]["path"] == waiting["archive"]["path"]
    assert [os.path.basename(c["path"]) for c in env.survey()["archived_builds_candidates"]] == ["a"]


def test_a_protected_artifact_inside_the_tree_is_never_offered(env, monkeypatch):
    ruled = FILES["_work/trial-04/out.bin"]
    rulings = env.authority / "avatar-projects" / "p" / "candidate-rulings.json"
    p = env.wt("a")
    rec = env.release(p)                                                                      # no record names anything in it yet
    assert rec["status"] == MA.RELEASE_OK and [os.path.basename(c["path"]) for c in env.survey()["archived_builds_candidates"]] == ["a"]
    rulings.parent.mkdir(parents=True)
    rulings.write_text(json.dumps({"schema": "af-candidate-rulings/1", "product": "p", "rulings": [{"sha256": MA.hashlib.sha256(ruled).hexdigest().upper(), "ruling": "REJECTED"}]}), "utf-8")
    r = env.revalidate(rec["receipt_path"])                                                   # the ruling arrived AFTER the receipt: the release is refused now
    assert r["ok"] is False and "protected artifact inside" in r["reasons"][0] and "_work/trial-04/out.bin" in r["reasons"][0] and "candidate-rulings.json" in r["reasons"][0]
    s = env.survey()
    assert s["archived_builds_candidates"] == [] and "protected artifact inside" in next(w for w in s["worktrees"] if w["path"].endswith("a"))["builds_release"]["why"]
    before = env.written()
    with pytest.raises(MA.ReleaseRefused, match="protected artifact"):
        env.release(env.wt("b"))                                                              # and a tree holding a ruled candidate is not archived for release at all
    with pytest.raises(MA.ReleaseRefused, match="protected directory '_vault'"):
        env.release(env.wt("vault", files={"_vault/generation/meshy/t1/model.glb": b"glb", "_work/x.bin": b"x"}))
    with pytest.raises(MA.ReleaseRefused, match="protected directory 'reference-pack-v2'"):
        env.release(env.wt("refs", files={"_work/reference-pack-v2/front.png": b"png"}))
    # the project the retention rule keeps (factory.storage.retention_keep: the newest retained successor), by its directory name
    from factory.recipes import learning as L
    ship = env.authority / "avatar-projects" / "p" / "ship"
    ship.mkdir()
    (ship / "SHIP-CANDIDATE-a1.json").write_text(json.dumps({"current_sha256": "1" * 64}), "utf-8")
    monkeypatch.setattr(L, "current_candidate", lambda repo, product: {"tag": "a1", "sha256": "1" * 64})
    with pytest.raises(MA.ReleaseRefused, match="kept project 'p-ship-a1'"):
        env.release(env.wt("kept", files={"_unity/p-ship-a1/Assets/a.bin": b"asset"}))
    assert env.written() == before
    monkeypatch.setattr(S, "retention_keep", lambda repo, product: (_ for _ in ()).throw(RuntimeError("no ledger")))
    assert MA.protected_members(env.authority, [{"path": "_work/x.bin", "bytes": 1, "sha256": "2" * 64}])["ok"] is False      # an unknown kept set protects everything


def test_an_interrupted_release_is_reported_as_partial_restorable_and_unmeasured(env):
    a, b, c = env.wt("a"), env.wt("b"), env.wt("c")
    recs = {n: env.release(p) for n, p in (("a", a), ("b", b), ("c", c))}
    receipts = MA.load_receipts([env.out])
    st = MA.release_status(receipts, free_bytes=30 * GBf)
    assert [t["state"] for t in st["trees"]] == ["UNTOUCHED"] * 3 and st["totals"]["measured_free_space_change_bytes"] is None
    shutil.rmtree(a / "builds")                                                               # stands in for the person-run removal: a finished, b interrupted, c not reached
    for rel in sorted(FILES)[:4]:
        (b / "builds" / rel).unlink()
    st = MA.release_status(receipts, free_bytes=30 * GBf)
    by = {os.path.basename(t["worktree"]): t for t in st["trees"]}
    assert (by["a"]["state"], by["b"]["state"], by["c"]["state"]) == ("REMOVED", "PARTIAL", "UNTOUCHED")
    assert (by["b"]["files_gone"], by["b"]["files_present"]) == (4, len(FILES) - 4)
    assert by["b"]["restorable_from"] == recs["b"]["archive"]["path"] and by["b"]["archive_present"] is True and recs["b"]["archive"]["sha256"] in by["b"]["restore"]
    assert all(t["reclaim"] == "UNMEASURED" and t["measured_free_space_change_bytes"] is None for t in st["trees"])       # nothing was measured: nothing is claimed
    assert st["totals"] == {"receipts": 3, "removed": 1, "partial": 1, "untouched": 1, "trees_measured": 0, "measured_free_space_change_bytes": None,
                            "removed_or_partial_without_measurement": 2, "free_bytes_now": 30 * GBf}
    assert not any(k for t in st["trees"] for k in t if "gb" in k.lower() or "reclaimed" in k.lower())                    # no size figure is presented as reclaim
    # the script's log: a finished removal has both readings; the interrupted one has only its start line
    log = ('2026-11-06T10:00:00Z builds-remove-start path="%s" free_bytes=1000\n2026-11-06T10:00:05Z builds-remove-end path="%s" free_bytes=1700 result=removed\n'
           '2026-11-06T10:00:06Z builds-remove-start path="%s" free_bytes=1700\n') % (a / "builds", a / "builds", b / "builds")
    st = MA.release_status(receipts, measurements=MA.parse_run_log(log), free_bytes=30 * GBf)
    by = {os.path.basename(t["worktree"]): t for t in st["trees"]}
    assert by["a"]["reclaim"] == "MEASURED" and by["a"]["measured_free_space_change_bytes"] == 700 and by["a"]["script_result"] == "removed"
    assert by["b"]["reclaim"] == "UNMEASURED" and by["b"]["measured_free_space_change_bytes"] is None and by["b"]["free_bytes_before"] == 1700
    assert st["totals"]["measured_free_space_change_bytes"] == 700 and st["totals"]["trees_measured"] == 1 and st["totals"]["removed_or_partial_without_measurement"] == 1
    # a rerun skips the partial tree and says where it can be restored from; restoring from the archive makes it whole again
    r = env.revalidate(recs["b"]["receipt_path"])
    assert r["ok"] is False and "PARTIALLY REMOVED" in r["reasons"][0] and recs["b"]["archive"]["path"] in r["reasons"][0]
    assert env.revalidate(recs["a"]["receipt_path"])["ok"] is False and env.revalidate(recs["c"]["receipt_path"])["ok"] is True
    with zipfile.ZipFile(recs["b"]["archive"]["path"]) as z:
        for n in z.namelist():
            if n.startswith("builds/") and not (b / n).exists():
                (b / n).parent.mkdir(parents=True, exist_ok=True)
                (b / n).write_bytes(z.read(n))
    assert env.revalidate(recs["b"]["receipt_path"])["ok"] is True
    assert {os.path.basename(t["worktree"]): t["state"] for t in MA.release_status(receipts, free_bytes=1)["trees"]} == {"a": "REMOVED", "b": "UNTOUCHED", "c": "UNTOUCHED"}


def test_staging_is_reserved_and_refused_when_space_is_short(env):
    p = env.wt("a")
    with pytest.raises(MA.ReleaseRefused, match="staging refused, nothing written"):
        env.release(p, measured=_m(20.0005))                                                  # half a megabyte above the floor: not enough for the archive
    assert env.written() == [] and not env.out.exists() and S.reservations(env.authority, alive=lambda *_: True)["live"] == []
    held = S.reserve(env.authority, "another job", 39.9995, measured=_m(60.0), alive=lambda *_: True)     # another running job has reserved the room: 20.0005 GB are left
    with pytest.raises(MA.ReleaseRefused, match="reserved by other running jobs"):
        env.release(p, measured=_m(60.0))
    held.release()
    assert env.written() == []
    seen = []

    def spy(repo, owner, need_gb, **kw):
        r = S.reserve(repo, owner, need_gb, **kw)
        seen.append((owner, need_gb, r.path.is_file()))
        return r
    rec = env.release(p, measured=_m(20.01), reserve=spy)
    total = sum(len(v) for v in FILES.values())
    assert rec["status"] == MA.RELEASE_OK and seen[0][0] == "builds-release:a" and seen[0][2] is True and total / GBf < seen[0][1] < 0.01
    assert rec["staging"]["need_gb"] == round(seen[0][1], 4) and S.reservations(env.authority, alive=lambda *_: True)["live"] == []


def test_one_worktree_at_a_time_and_the_batch_stops_while_an_archive_still_holds_its_space(env):
    a, b, c = env.wt("a"), env.wt("b"), env.wt("c")
    kw = dict(repo=env.authority, staging_dir=env.staging, measured=_m(60.0), cloud_verify=_cloud, sleep=lambda s: None)
    rows = MA.release_many([a, b, c], env.out, wait_s=0, is_online_only=lambda zp: False, **kw)             # verified, but never online-only again
    assert [r["status"] for r in rows] == [MA.RELEASE_OK] and "Later worktrees were not started" in rows[0]["stopped"]
    rows = MA.release_many([a, b, c], env.out, wait_s=0, is_online_only=lambda zp: True, **kw)
    assert [r["status"] for r in rows] == ["ALREADY_" + MA.RELEASE_OK, MA.RELEASE_OK, MA.RELEASE_OK]          # a is not archived twice
    assert len([n for n in env.written() if n.endswith(".zip")]) == 3


def test_planning_offers_a_builds_tree_only_with_a_valid_full_receipt_and_removes_nothing(env):
    a, b, c, d, e = (env.wt(n) for n in "abcde")
    ra = env.release(a)
    env.release(c, cloud_verify=lambda zp: _cloud(zp, attrs=0, timeout_s=0.05))               # c: archived, cloud sync not finished
    rd = env.release(d)
    old = MA.restore_check(Path(rd["archive"]["path"]), sample=4)                             # d: only the old sampled record, written where a receipt would be
    Path(rd["receipt_path"]).write_text(json.dumps(dict(old, source=rd["source"], archive=rd["archive"], inventory=rd["inventory"])), "utf-8")
    env.release(e)
    _git("worktree", "lock", "--reason", "agent running", str(e), cwd=env.main)               # e: a valid receipt, but the worktree is locked
    before = {p.name: _tree(p) for p in (a, b, c, d, e)}
    s = env.survey()
    rows = {os.path.basename(w["path"]): w for w in s["worktrees"]}
    assert all(rows[n]["class"] == "HAS_BUILDS" for n in "abcde")                              # the class does not change: the checkout itself is never offered
    assert [os.path.basename(x["path"]) for x in s["archived_builds_candidates"]] == ["a"]
    offer = s["archived_builds_candidates"][0]
    assert offer["builds"] == str(a.resolve() / "builds") and offer["receipt"] == ra["receipt_path"] and offer["archive"] == ra["archive"]["path"] and offer["files"] == len(FILES)
    assert s["inventory_bytes_in_archived_builds_candidates"] == sum(len(v) for v in FILES.values()) and "not a reclaim measurement" in s["archived_builds_note"]
    why = {n: rows[n]["builds_release"]["why"] for n in "bcde"}
    assert "no release receipt" in why["b"] and "NOT_VERIFIED" in why["c"] and "sampled restore-check" in why["d"] and "locked" in why["e"]
    assert {os.path.basename(r["path"]) for r in s["needs_decision"]} >= set("abcde") and s["removal_candidates"] == [] and s["branch_preserved_candidates"] == []
    assert env.survey(receipts=None)["archived_builds_candidates"] == [] and env.survey(receipts=[])["archived_builds_candidates"] == []
    assert env.survey(command_lines="node " + str(a).lower() + "\\server.js")["archived_builds_candidates"] == []
    assert env.survey(command_lines="unknown")["archived_builds_candidates"] == []
    (a / "builds" / "_work" / "late.bin").write_bytes(b"written after the receipt")
    assert env.survey()["archived_builds_candidates"] == []                                   # the cheap join already sees a new file
    (a / "builds" / "_work" / "late.bin").unlink()
    assert {p.name: _tree(p) for p in (a, b, c, d, e)} == before and all(p.is_dir() for p in (a, b, c, d, e))      # planning removed nothing


def test_a_link_inside_the_tree_is_never_followed_and_the_canonical_tree_is_never_released(env):
    (env.main / "builds" / "_work").mkdir(parents=True)
    (env.main / "builds" / "_work" / "runtime.bin").write_bytes(b"the runtime tree")
    with pytest.raises(MA.ReleaseRefused, match="canonical checkout"):
        env.release(env.main)
    stray = env.tmp / "not-a-worktree"
    (stray / "builds").mkdir(parents=True)
    with pytest.raises(MA.ReleaseRefused, match="not a registered git worktree"):
        env.release(stray)
    p = env.wt("a")
    target = env.tmp / "elsewhere"
    target.mkdir()
    (target / "big.bin").write_bytes(b"not this worktree's file")
    link = p / "builds" / "_unity"
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, text=True)
    if made.returncode != 0 or not link.exists():
        pytest.skip("a directory junction could not be created here")
    inv = MA.inventory(p / "builds")
    assert inv["links"] == ["_unity"] and not any("big.bin" in r["path"] for r in inv["files"]) and len(inv["files"]) == len(FILES)
    with pytest.raises(MA.ReleaseRefused, match="never followed"):
        env.release(p)
    os.rmdir(link)                                                                            # removes the junction only
    assert (target / "big.bin").is_file()
    rec = env.release(p)
    assert rec["status"] == MA.RELEASE_OK
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, text=True)
    r = env.revalidate(rec["receipt_path"])                                                   # a junction that appears after the receipt
    assert r["ok"] is False and any("link" in x for x in r["reasons"])
    os.rmdir(link)
    assert env.written() and (target / "big.bin").is_file()


def test_the_person_run_script_revalidates_each_tree_and_whatif_removes_nothing(env):
    """tools/worktree_reclaim.ps1 -IncludeArchivedBuilds -WhatIf against a fixture manifest: it calls the Python revalidation (not injected here: the real process
    list, the real registration and the checkout's own records) and lists the eligible tree; the stale one is skipped with its reason; nothing is removed."""
    if os.name != "nt" or shutil.which("powershell") is None:
        pytest.skip("Windows PowerShell is not available")
    good, stale, other = env.wt("good"), env.wt("stale"), env.wt("other")
    env.release(good)
    env.release(stale)
    (stale / "builds" / "_work" / "trial-01" / "out.bin").write_bytes(b"Z" * 201)             # same size: the planner's cheap join passes, the full revalidation does not
    man = env.survey()
    assert sorted(os.path.basename(c["path"]) for c in man["archived_builds_candidates"]) == ["good", "stale"]
    paired = next(c for c in man["archived_builds_candidates"] if c["path"].endswith("good"))
    man["archived_builds_candidates"].append(dict(paired, path=str(other.resolve()), builds=str(other.resolve() / "builds")))      # a hand-edited entry: good's receipt, another tree
    mf, log = env.tmp / "plan" / "manifest.json", env.tmp / "plan" / "run-log.txt"
    mf.parent.mkdir()
    mf.write_text(json.dumps(man, indent=1), "utf-8")
    before = {p.name: _tree(p) for p in (good, stale, other)}
    script = Path(MA.__file__).resolve().parent / "worktree_reclaim.ps1"
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-Manifest", str(mf), "-Log", str(log), "-IncludeArchivedBuilds", "-WhatIf"],
                       capture_output=True, text=True, timeout=300)
    text = log.read_text("utf-8", errors="replace") if log.is_file() else ""
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "would remove builds  " + str(good.resolve() / "builds") in text and "revalidate: ELIGIBLE" in text
    assert "builds-skip (revalidation refused, exit 1) " + str(stale.resolve() / "builds") in text and "0 new, 1 changed, 0 missing" in text
    assert "builds-skip (the revalidation did not answer ELIGIBLE for this directory) " + str(other.resolve() / "builds") in text
    assert "builds-remove-start" not in text and "builds_removed=0 builds_would_remove=1 builds_skipped=2" in text
    assert {p.name: _tree(p) for p in (good, stale, other)} == before                                # -WhatIf removed nothing


def test_a_release_removes_only_disposable_files_and_the_runs_records_stay_on_disk(tmp_path):
    """The retention rule keeps the manifests and evidence records of every run: the removal list names the inventory's non-record files only, and a tree whose
    disposable files are gone and whose records are still there is REMOVED with nothing missing."""
    builds = tmp_path / "wt" / "builds"
    files = {"run1/out.blend": b"b" * 10, "run1/render.png": b"p" * 10, "run1/manifest.json": b"{}", "run1/build.log": b"log", "run1/notes.md": b"# n", "run1/hashes.sha256": b"h", "run1/rows.jsonl": b"{}"}
    for rel, data in files.items():
        (builds / rel).parent.mkdir(parents=True, exist_ok=True)
        (builds / rel).write_bytes(data)
    doc = {"source": {"worktree": str(tmp_path / "wt"), "builds": str(builds)}, "archive": {"path": str(tmp_path / "a.zip"), "sha256": "0" * 64},
           "inventory": {"files": [{"path": rel, "size": len(data), "sha256": "x"} for rel, data in files.items()]}}
    listed = MA.removal_list(doc)
    assert sorted(os.path.relpath(p, builds).replace(os.sep, "/") for p in listed) == ["run1/out.blend", "run1/render.png"]      # no record is ever listed
    assert MA.release_status([("r.json", doc)], free_bytes=1)["trees"][0]["state"] == "UNTOUCHED"
    os.remove(listed[0])                                                    # what the person-run script does, one listed file at a time
    part = MA.release_status([("r.json", doc)], free_bytes=1)["trees"][0]
    assert part["state"] == "PARTIAL" and part["disposable_present"] == 1 and part["records_missing"] == 0
    os.remove(listed[1])
    done = MA.release_status([("r.json", doc)], free_bytes=1)["trees"][0]
    assert done["state"] == "REMOVED" and done["disposable_present"] == 0 and done["record_files"] == 5 and done["records_missing"] == 0
    assert all((builds / rel).is_file() for rel in files if MA.is_record(rel))                                                # every record is still where it was
    (builds / "run1/manifest.json").unlink()
    assert MA.release_status([("r.json", doc)], free_bytes=1)["trees"][0]["records_missing"] == 1                              # a missing record is reported, never hidden


def test_the_person_run_script_removes_only_the_disposable_files_of_an_eligible_fixture_tree(env):
    """The real script, without -WhatIf, on a FIXTURE tree under tmp_path: after its revalidation it removes the listed disposable files one by one, the record stays,
    the stale tree is untouched, and the log's free-space readings make the result MEASURED."""
    if os.name != "nt" or shutil.which("powershell") is None:
        pytest.skip("Windows PowerShell is not available")
    good, stale = env.wt("good"), env.wt("stale")
    record = good / "builds" / "_work" / "trial-01" / "manifest.json"
    record.write_text('{"fixture": true}', "utf-8")
    env.release(good)
    env.release(stale)
    (stale / "builds" / "_work" / "trial-01" / "out.bin").write_bytes(b"Z" * 201)
    stale_before = _tree(stale)
    man = env.survey()
    mf, log = env.tmp / "plan" / "manifest.json", env.tmp / "plan" / "run-log.txt"
    mf.parent.mkdir()
    mf.write_text(json.dumps(man, indent=1), "utf-8")
    script = Path(MA.__file__).resolve().parent / "worktree_reclaim.ps1"
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-Manifest", str(mf), "-Log", str(log), "-IncludeArchivedBuilds"],
                       capture_output=True, text=True, timeout=300)
    text = log.read_text("utf-8", errors="replace") if log.is_file() else ""
    assert r.returncode == 0, (r.stdout, r.stderr, text)
    assert "result=removed" in text and "builds_removed=1" in text and "builds_skipped=1" in text
    assert record.is_file() and record.read_text("utf-8") == '{"fixture": true}'                      # the run's record is still on disk
    left = [p for p in (good / "builds").rglob("*") if p.is_file()]
    assert left and all(MA.is_record(str(p)) for p in left)                                           # only records are left in the released tree
    assert _tree(stale) == stale_before                                                               # the stale tree was not touched
    st = MA.release_status(MA.load_receipts([env.out]), measurements=MA.parse_run_log(text), free_bytes=1)
    by = {os.path.basename(t["worktree"]): t for t in st["trees"]}
    assert by["good"]["state"] == "REMOVED" and by["good"]["records_missing"] == 0 and by["good"]["reclaim"] == "MEASURED" and by["stale"]["state"] == "UNTOUCHED"


def test_reading_an_online_only_archive_reserves_its_download_first_and_is_refused_without_reading(tmp_path):
    """Codex review, 2026-11-06: hashing a dehydrated archive downloads it.  The download is reserved through the shared budget BEFORE the read; when the budget refuses,
    nothing is read; the reservation is held until the file is online-only again."""
    arc = tmp_path / "a.zip"
    arc.write_bytes(b"z" * 1000)
    events = []

    class Hold:
        def release(self):
            events.append("released")

    def reserve(owner, need):
        events.append(("reserved", owner, round(need * 2 ** 30)))
        return Hold()
    got = MA._read_archive_sha(arc, reserve=reserve, is_online_only=lambda p: True, set_online_only=lambda p: events.append("online-only"), read=lambda p: events.append("read") or "abc")
    assert got == "abc" and events == [("reserved", "hydrate archive a.zip to verify it", 1000), "read", "online-only", "released"]
    events.clear()
    assert MA._read_archive_sha(arc, reserve=reserve, is_online_only=lambda p: False, read=lambda p: events.append("read") or "abc") == "abc" and events == ["read"]      # a local file needs no download

    def refuse(owner, need):
        raise RuntimeError("disk 20.4 GB free < floor 20 + 1.0")
    events.clear()
    with pytest.raises(MA.HydrationRefused, match="nothing was read"):
        MA._read_archive_sha(arc, reserve=refuse, is_online_only=lambda p: True, read=lambda p: events.append("read") or "abc")
    assert events == []                                                     # the read never started


def test_two_receipts_of_the_same_tree_count_its_measured_removal_once(tmp_path):
    builds = tmp_path / "wt" / "builds"
    builds.mkdir(parents=True)
    doc = {"source": {"worktree": str(tmp_path / "wt"), "builds": str(builds)}, "archive": {"path": str(tmp_path / "a.zip"), "sha256": "0" * 64},
           "inventory": {"files": [{"path": "run/out.bin", "size": 5, "sha256": "x"}]}}
    meas = {str(builds): {"free_bytes_before": 100, "free_bytes_after": 600, "result": "removed"}}
    st = MA.release_status([("first.json", doc), ("second.json", dict(doc))], measurements=meas, free_bytes=1)
    assert st["totals"]["measured_free_space_change_bytes"] == 500 and st["totals"]["trees_measured"] == 1                   # 500, not 1000
    assert st["trees"][1]["duplicate_of"] == "first.json" and "duplicate_of" not in st["trees"][0]


def test_the_hydration_reservation_is_taken_before_the_first_archive_read_and_one_hold_covers_every_read(env, monkeypatch):
    """Codex review of update 3.  release-reverify hashed the archive, and the standalone cloud verification took its first hash, BEFORE any reservation; the guarded
    helper was only used for a later read.  Now: with the archive online-only and the budget refusing, neither entry point reads a single byte; with the budget
    allowing, ONE reservation is taken before the first read and released after the last, and the archive is not dehydrated in between."""
    a = env.wt("a")
    rec = env.release(a)
    assert rec["status"] == MA.RELEASE_OK
    zp = Path(rec["archive"]["path"])
    events = []
    real_sha, real_zip = MA.sha, MA.zipfile.ZipFile
    monkeypatch.setattr(MA, "sha", lambda p: events.append("hash") or real_sha(p))

    class SpyZip(real_zip):
        def __init__(self, f, *aa, **kk):
            if str(f) == str(zp):
                events.append("members")
            super().__init__(f, *aa, **kk)
    monkeypatch.setattr(MA.zipfile, "ZipFile", SpyZip)
    monkeypatch.setattr(MA, "_set_online_only", lambda p: events.append("online-only"))

    class Hold:
        def release(self):
            events.append("released")

    def refuse(repo, owner, need, measured=None):
        events.append("reserve-refused")
        raise MA.S.StorageRefused("disk 20.4 GB free < floor 20 + 0.1")

    def allow(repo, owner, need, measured=None):
        events.append("reserved")
        return Hold()
    # --- refused: no read at all, through release-reverify
    got = MA.reverify_release(rec["receipt_path"], cloud_verify=_cloud, is_online_only=lambda p: True, repo=env.authority, reserve=refuse)
    assert events == ["reserve-refused"] and got["status"] == "NOT_VERIFIED" and "nothing was read" in got["problems"][0]
    # --- refused: no read at all, through the standalone cloud verification
    events.clear()
    with pytest.raises(SystemExit, match="nothing was read"):
        MA.verify(zp, 5, onedrive_running=lambda: True, attributes=lambda p: MA.RECALL_ON_DATA_ACCESS, set_online_only=lambda p: events.append("online-only"),
                  sleep=lambda s_: None, reserve=lambda owner, need: refuse(None, owner, need))
    assert events == ["reserve-refused"]
    # --- allowed: one reservation, before the first read, released after the last; no dehydration between the hash and the member pass
    events.clear()
    ok = MA.reverify_release(rec["receipt_path"], cloud_verify=_cloud, is_online_only=lambda p: True, repo=env.authority, reserve=allow)
    assert ok["status"] == MA.RELEASE_OK
    assert events[0] == "reserved" and events[-1] == "released" and events.count("reserved") == 1 and events.count("released") == 1
    first_hash, members = events.index("hash"), events.index("members")
    assert 0 < first_hash < members and "online-only" not in events[first_hash:members] and "released" not in events[:-1]
