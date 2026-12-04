"""The retention loop's missing links (2026-11-20): a manifest is refused when it no longer matches the succession, INSIDE the script that deletes; what a job's own
folders gained is recorded beside what the volume lost; receipts and job measurements appear in the storage status.

The PowerShell cases run the real person-run script on temporary fixture files only (pytest's tmp_path lies under the Temp root the script already allows): a stale
manifest must leave its listed file in place, and the same file must go once the manifest is current (the control that the refusal, not a broken script, kept it)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from factory import storage as S

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "tools" / "disk_reclaim_2026-10-14.ps1"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "root", lambda _repo: tmp_path / "builds" / "_locks" / "storage")
    return tmp_path


def _manifest(kept, paths, product="p"):
    return {"schema": "af-disk-reclaim-unity-library/1", "product": product, "made_utc": "2026-11-07T06:20:06Z", "kept": {k: "kept then" for k in kept},
            "delete": [{"path": str(p), "bytes": 3} for p in paths], "totals": {"delete_files": len(paths), "delete_gb": 0.0}}


def test_a_manifest_made_before_the_current_candidate_is_stale():
    m = _manifest(["p-ship-a1", "p-ship-a2"], ["C:/x/builds/_unity/p-ship-a0/Library/f.bin"])
    assert S.manifest_problems(".", m, keep={"p-ship-a1", "p-ship-a2"}) == []
    probs = S.manifest_problems(".", m, keep={"p-ship-a2", "p-ship-a3"})
    assert len(probs) == 1 and "before p-ship-a3 became kept" in probs[0]


def test_a_manifest_that_lists_a_file_of_a_kept_project_is_stale_whatever_it_says_it_kept():
    m = _manifest(["p-ship-a1", "p-ship-a2"], ["C:\\x\\builds\\_unity\\p-ship-a2\\Library\\f.bin", "C:/x/builds/_unity/p-ship-a0/Library/g.bin"])
    probs = S.manifest_problems(".", m, keep={"p-ship-a1", "p-ship-a2"})
    assert probs == ["lists 1 file(s) of p-ship-a2, which is kept now"]


def test_a_manifest_without_a_product_or_a_delete_list_is_not_waved_through():
    m = _manifest([], ["C:/x/builds/_unity/q-ship-b1/Library/f.bin"], product=None)
    assert S.manifest_problems(".", m, keep={"q-ship-b1"}) == ["lists 1 file(s) of q-ship-b1, which is kept now"]
    assert S.manifest_problems(".", m, keep={"q-ship-b2"}) == []
    assert "no delete list" in S.manifest_problems(".", {"product": "p"}, keep=set())[0]


def test_a_jobs_own_growth_is_separated_from_what_the_volume_lost(repo):
    sizes = {"own": 1 * S.GB}
    free = {"v": 40 * S.GB}
    d = S.JobDelta(repo, "ship-chain p-ship-a3 (build)", ["own"], free_bytes=lambda: free["v"], sizes=lambda p: sizes[p], now=100.0)
    sizes["own"] = 3 * S.GB                                                # the job wrote 2 GB
    free["v"] = 35 * S.GB                                                  # the volume lost 5 GB meanwhile
    row = d.close("finished", now=160.0)
    assert (row["own_growth_gb"], row["volume_lost_gb"], row["unattributed_gb"]) == (2.0, 5.0, 3.0)
    assert "no cause is named" in row["note"] and d.close() is row         # closed once
    assert S.job_deltas(repo)[-1]["owner"] == "ship-chain p-ship-a3 (build)"
    st = S.status(repo, measured={"free_bytes": 35 * S.GB, "items": {}}, bud={**S.DEFAULT_BUDGET})
    assert st["job_deltas"][-1]["unattributed_gb"] == 3.0 and st["reclaim"] == []


def test_status_reports_each_retention_manifest_its_freshness_and_its_receipt(repo, monkeypatch):
    d = repo / "builds" / "_preserve" / "reclaim"
    d.mkdir(parents=True)
    gone, left = repo / "gone.bin", repo / "left.bin"
    left.write_bytes(b"abc")
    f = d / "retention-p-current.json"
    f.write_text(json.dumps(_manifest(["p-ship-a1"], [gone, left])), encoding="utf-8")
    monkeypatch.setattr(S, "retention_keep", lambda _r, _p, extra=(): {"keep": {"p-ship-a1", "p-ship-a2"}, "why": {}, "rejected": []})
    row = S.reclaim_state(repo)[0]
    assert row["state"] == "STALE" and row["remaining"] == 1 and "p-ship-a2" in row["problems"][0] and "receipt" not in row
    monkeypatch.setattr(S, "retention_keep", lambda _r, _p, extra=(): {"keep": {"p-ship-a1"}, "why": {}, "rejected": []})
    assert S.reclaim_state(repo)[0]["state"] == "READY_FOR_A_PERSON"
    left.unlink()
    Path(str(f) + ".receipt.json").write_text(json.dumps(S.verify_reclaim(str(f))), encoding="utf-8")
    row = S.reclaim_state(repo)[0]
    assert row["state"] == "DONE" and row["receipt"]["complete"] is True


def _run_script(manifest, log):
    exe = shutil.which("powershell") or shutil.which("pwsh")
    if not exe:
        pytest.skip("no PowerShell on this host")
    import os
    return subprocess.run([exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT), "-Manifest", str(manifest), "-Log", str(log)],
                          capture_output=True, text=True, timeout=300, env={**os.environ, "AF_PYTHON": sys.executable})


@pytest.mark.skipif(sys.platform != "win32", reason="the person-run script is PowerShell on the factory host")
def test_the_deleting_script_itself_refuses_a_stale_manifest_and_runs_a_current_one(tmp_path):
    products = sorted(p.parent.name for p in (REPO / "avatar-projects").glob("*/PROJECT.json"))
    product = "lord-z" if "lord-z" in products else products[0]
    keep = sorted(S.retention_keep(REPO, product)["keep"])
    if not keep:
        pytest.skip("this checkout derives no kept project to be stale against")
    victim = tmp_path / "fixture-cache.bin"
    victim.write_bytes(b"abc")
    man = tmp_path / "manifest.json"
    # 1. made before the current keep set existed: the whole run stops before anything is deleted
    man.write_text(json.dumps(_manifest([], [victim], product=product)), encoding="utf-8")
    r = _run_script(man, tmp_path / "log1.txt")
    assert r.returncode != 0 and "STALE OR UNCHECKED MANIFEST" in (r.stdout + r.stderr), r.stdout + r.stderr
    assert victim.is_file() and not (tmp_path / "log1.txt").exists()
    # 2. it claims today's keep set but lists a file inside a kept project: refused as well
    inside = tmp_path / keep[0] / "Library" / "f.bin"
    inside.parent.mkdir(parents=True)
    inside.write_bytes(b"abc")
    man.write_text(json.dumps(_manifest(keep, [inside], product=product)), encoding="utf-8")
    r = _run_script(man, tmp_path / "log2.txt")
    assert r.returncode != 0 and inside.is_file(), r.stdout + r.stderr
    # 3. control: the same fixture file under a current manifest IS removed, and the receipt is written beside the manifest
    man.write_text(json.dumps(_manifest(keep, [victim], product=product)), encoding="utf-8")
    r = _run_script(man, tmp_path / "log3.txt")
    assert r.returncode == 0, r.stdout + r.stderr
    assert not victim.exists() and "manifest freshness: current" in r.stdout
    rec = json.loads(Path(str(man) + ".receipt.json").read_text(encoding="utf-8"))
    assert rec["schema"] == "af-storage-reclaim-receipt/1" and rec["complete"] is True and rec["gone"] == 1


def test_an_unjudged_successor_never_drops_the_last_retained_candidate_from_the_keep_set(monkeypatch, tmp_path):
    """Observed 2026-11-20: writing z4q's pointer made the keep set {z4q, z4p} and dropped z4m, the last candidate recorded RETAINED."""
    from factory.recipes import learning as L
    ptr = {"a1": {"succeeds_tag": None}, "a2": {"succeeds_tag": "a1"}, "a3": {"succeeds_tag": "a2"}, "a3x": {"succeeds_tag": "a2"}, "a4": {"succeeds_tag": "a3"}}
    states = {"a1": L.RETAINED, "a2": L.RETAINED}
    monkeypatch.setattr(L, "_pointers", lambda _r, _p: ptr)
    monkeypatch.setattr(L, "current_candidate", lambda _r, _p: {"tag": "a4"})
    monkeypatch.setattr(L, "disposition", lambda _r, _p, t: {"state": states.get(t), "succeeds_tag": ptr[t]["succeeds_tag"]} if t in ptr else None)
    k = S.retention_keep(tmp_path, "p")
    assert k["keep"] == {"p-ship-a4", "p-ship-a3", "p-ship-a2", "p-ship-a1"}          # head, the unjudged line, the last RETAINED, its parent; the unjudged sibling a3x is not on the line
    assert "not yet judged" in k["why"]["p-ship-a4"] and "retained" in k["why"]["p-ship-a2"]
    states["a4"] = L.RETAINED
    assert S.retention_keep(tmp_path, "p")["keep"] == {"p-ship-a4", "p-ship-a3"}      # once the head is retained: it and its rollback


@pytest.mark.record_not_live
def test_an_unjudged_successor_without_a_place_on_the_line_is_not_reclaimable(monkeypatch, tmp_path):
    """Observed 2026-11-22: z4w (pointer, descends from the current candidate through two rejected trials) and z4y / z4z (trial results only, no pointer) were listed
    as reclaimable.  Having no place on the line behind the head is not a judgement."""
    from factory.recipes import learning as L
    ptr = {"a1": {"succeeds_tag": None}, "a2": {"succeeds_tag": "a1"}, "b1": {"succeeds_tag": "a2", "not_retained": True}, "b2": {"succeeds_tag": "b1"}, "x9": {"succeeds_tag": "a1"}}
    states = {"a1": L.RETAINED, "b1": L.NOT_RETAINED}
    monkeypatch.setattr(L, "_pointers", lambda _r, _p: ptr)
    monkeypatch.setattr(L, "current_candidate", lambda _r, _p: {"tag": "a2"})
    monkeypatch.setattr(L, "disposition", lambda _r, _p, t: {"state": states.get(t)} if t in ptr else None)
    ship = tmp_path / "avatar-projects" / "p" / "ship"
    ship.mkdir(parents=True)
    (ship / "c1-trial-result.json").write_text(json.dumps({"status": "REVIEWABLE_SUCCESSOR_NOT_APPROVED"}), encoding="utf-8")
    (ship / "c2-trial-result.json").write_text(json.dumps({"status": "FAILED_TRIAL_NOT_A_REPAIR"}), encoding="utf-8")
    (ship / "c3-trial-result.json").write_text("{not json", encoding="utf-8")
    k = S.retention_keep(tmp_path, "p")
    assert k["keep"] == {"p-ship-a2", "p-ship-a1", "p-ship-b2", "p-ship-c1", "p-ship-c3"}     # not the rejected b1, the failed c2, or x9 (does not descend from the head)
    assert "unjudged successor" in k["why"]["p-ship-b2"] and "trial result" in k["why"]["p-ship-c1"] and "cannot be read" in k["why"]["p-ship-c3"]
    states["b2"] = L.NOT_RETAINED
    assert "p-ship-b2" not in S.retention_keep(tmp_path, "p")["keep"]                          # the control: once judged rejected it is no longer kept for this reason
