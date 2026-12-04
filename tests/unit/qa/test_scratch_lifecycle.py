"""A parameter sweep runs in disposable scratch: it must not leave every intermediate candidate under builds/_work."""
import json

import pytest

from tools import scratch_lifecycle as sl


def _run_trial(d, params):
    (d / "candidate.blend").write_bytes(b"x" * int(params["kb"]) * 1024)
    return {"dev_p99_mm": params["dev"], "thin_mm": params["thin"]}


def _sweep(tmp_path, trials, **kw):
    work = tmp_path / "builds" / "_work"
    scratch = tmp_path / "scratch"
    doc = sl.run_sweep("stole", trials, _run_trial, lambda ok: min(ok, key=lambda r: r["measurements"]["dev_p99_mm"])["id"],
                       lambda r: r["measurements"]["thin_mm"] < 1.5 and r["id"] != "c", work, scratch, quota_bytes=kw.pop("quota_bytes", 10 ** 6), min_free_bytes=kw.pop("min_free_bytes", 0), **kw)
    return doc, work, scratch


def test_sweep_promotes_only_the_selected_and_the_failed_boundary(tmp_path):
    trials = [(t, {"kb": 100, "dev": d, "thin": th}) for t, d, th in (("a", 14.0, 1.9), ("b", 11.9, 1.9), ("c", 13.0, 1.0), ("d", 12.5, 1.2), ("e", 15.0, 1.9))]
    doc, work, scratch = _sweep(tmp_path, trials)
    built = sorted(p.name for p in work.iterdir())
    assert built == ["stole-b", "stole-d", "stole-sweep"], built          # selected b; failed boundary d (c excluded by the predicate); a/c/e never persisted
    assert len(doc["trials"]) == 5 and all("params" in t and "measurements" in t for t in doc["trials"])
    assert json.loads((work / "stole-sweep" / "trials.json").read_text())["selected"] == "b"
    assert not any(scratch.iterdir()), "scratch must be cleaned after promotion"
    assert (work / "stole-b" / "promotion-manifest.json").is_file()


def test_over_quota_trial_is_refused_and_leaves_nothing(tmp_path):
    doc, work, scratch = _sweep(tmp_path, [("a", {"kb": 2000, "dev": 1, "thin": 2}), ("b", {"kb": 100, "dev": 2, "thin": 2})])
    assert [t["ok"] for t in doc["trials"]] == [False, True]
    assert "quota" in doc["trials"][0]["refused"]
    assert not (work / "stole-a").exists()


def test_launch_refused_without_projected_free_space(tmp_path):
    with pytest.raises(SystemExit, match="floor"):
        sl.check_launch(tmp_path / "scratch", quota_bytes=2 * sl.GB, free_bytes=21 * sl.GB)
    assert sl.check_launch(tmp_path / "scratch", quota_bytes=2 * sl.GB, free_bytes=23 * sl.GB) >= sl.MIN_FREE_BYTES


def test_scratch_root_under_builds_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="builds"):
        sl.check_launch(tmp_path / "builds" / "_work" / "s", free_bytes=10 ** 12)


def test_promotion_never_overwrites_and_cleanup_never_leaves_scratch_root(tmp_path):
    scratch = tmp_path / "scratch"
    d = scratch / "t"
    d.mkdir(parents=True)
    (d / "f").write_bytes(b"1")
    dest = tmp_path / "builds" / "_work" / "keep"
    dest.mkdir(parents=True)
    (dest / "old").write_bytes(b"old")
    with pytest.raises(SystemExit, match="immutable"):
        sl.promote(d, dest, "r", scratch)
    assert (dest / "old").read_bytes() == b"old" and d.exists()
    with pytest.raises(SystemExit, match="nothing deleted"):
        sl.cleanup(dest, scratch)
    assert (dest / "old").exists()
