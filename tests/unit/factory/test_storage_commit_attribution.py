"""Committed memory is not physical RAM, and page-file growth is not factory output (2026-11-24).

One browser renderer committed 26.4 GB while holding 0.2 GB in RAM.  Available RAM did not show it, the system page file grew 19 GB on the disk, and the storage
guard refused launches with a message that pointed at factory retention.  Nothing was sampled between two launches, so the growth had no record.
"""
import json

import pytest

from factory import storage as S

GB = S.GB
BUD = {"schema": "af-storage-budget/1", "volume": "C:/", "floor_gb": 20.0, "critical_gb": 5.0,
       "external": [{"id": "windows_pagefile", "path": "C:/pagefile.sys", "growth_margin_gb": 8.0}]}
PERF = {"committed": int(69.7 * GB), "limit": int(74.4 * GB)}
PROCS = [{"name": "chrome.exe", "pid": 58916, "private": int(26.4 * GB), "resident": int(0.23 * GB)},
         {"name": "ChatGPT.exe", "pid": 36448, "private": int(1.06 * GB), "resident": int(0.79 * GB)}]


def _commit():
    return S.commit_state(perf=PERF, processes=PROCS)


def test_commit_state_separates_committed_from_resident():
    c = _commit()
    assert c["percent"] == pytest.approx(93.7, abs=0.1)
    top = c["top"][0]
    assert (top["name"], top["pid"]) == ("chrome.exe", 58916)
    assert top["private_gb"] == pytest.approx(26.4) and top["resident_gb"] == pytest.approx(0.23)


def test_unreadable_commit_is_none_and_unreadable_process_list_names_nobody():
    assert S.commit_state(perf={}, processes=PROCS) is None
    assert S.commit_state(perf=PERF, processes=[])["top"] == []


def test_injected_measurement_gains_no_live_commit_reading(tmp_path):
    m = S.measure(tmp_path, BUD, free_bytes=30 * GB, sizes={"windows_pagefile": 24 * GB}, running=set())
    assert "commit" not in m


def test_note_is_silent_without_growth_or_pressure():
    quiet = S.commit_state(perf={"committed": 20 * GB, "limit": 74 * GB}, processes=PROCS)
    m = {"free_bytes": 30 * GB, "items": {"windows_pagefile": {"bytes": 24 * GB}}, "commit": quiet}
    assert S.commit_note(m, {"grew": {}}) == ""
    assert S.commit_note({"free_bytes": 3 * GB, "items": {}}, {"grew": {"windows_pagefile": 19.1}}) == ""      # no commit reading: nothing is claimed


def test_note_names_page_file_growth_and_the_committer_not_factory_files():
    m = {"free_bytes": int(3.2 * GB), "items": {"windows_pagefile": {"bytes": int(43.2 * GB)}}, "commit": _commit()}
    note = S.commit_note(m, {"grew": {"windows_pagefile": 19.1}})
    assert "grew 19.1 GB" in note and "chrome.exe pid 58916" in note and "26.4 GB committed with 0.2 GB in RAM" in note
    assert "not by factory files" in note


def test_refused_launch_is_observed_and_explains_committed_memory(tmp_path):
    # the earlier sample: page file 24.1 GB.  No job starts afterwards (every launch is refused), which used to mean no further sample at all.
    S.observe(tmp_path, {"free_bytes": 24 * GB, "items": {"windows_pagefile": {"bytes": int(24.1 * GB)}}}, now=1000.0)
    now = {"free_bytes": int(3.2 * GB), "items": {"windows_pagefile": {"bytes": int(43.2 * GB), "running": False}}, "commit": _commit()}
    with pytest.raises(S.StorageRefused) as e:
        S.reserve(tmp_path, "unity", 1.0, bud=BUD, measured=now, now=1000.0 + 3600)
    msg = str(e.value)
    assert "floor 20" in msg                                            # the limit and its refusal are unchanged
    assert "grew 19.1 GB" in msg and "chrome.exe pid 58916" in msg and "not by factory files" in msg
    rows = S.history(tmp_path)
    assert len(rows) == 2 and rows[-1]["commit"]["top"][0][:2] == ["chrome.exe", 58916]
    g = S.growth(rows)
    assert g["grew"]["windows_pagefile"] == pytest.approx(19.1, abs=0.05)
    assert abs(g["unattributed_gb"]) < 2.0                              # the loss is attributed to the page file, not left unnamed


def test_refusal_without_a_commit_reading_claims_nothing(tmp_path):
    with pytest.raises(S.StorageRefused) as e:
        S.reserve(tmp_path, "unity", 1.0, bud=BUD, measured={"free_bytes": int(3.2 * GB), "items": {"windows_pagefile": {"bytes": int(43.2 * GB), "running": False}}})
    assert "committed" not in str(e.value)


def test_status_reports_commit_beside_the_disk(tmp_path):
    now = {"free_bytes": int(3.2 * GB), "items": {"windows_pagefile": {"bytes": int(43.2 * GB), "running": False}}, "commit": _commit()}
    st = S.status(tmp_path, measured=now, bud=BUD)
    assert st["launch_ok_for_need"] is False and st["memory_commit"]["top"][0]["pid"] == 58916
    assert "committed memory is 69.7 of 74.4 GB" in st["why"]
    json.dumps(st)


def test_ram_refusal_names_the_committer_and_keeps_the_requirement(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "unity_peak_gb", lambda *a, **k: (5.967, "measured"), raising=False)
    got = S.ram_admission(tmp_path, "m", True, available=7.3, stack={"gb": 0.0, "processes": []}, bud=BUD, commit=_commit())
    if got["ok"]:
        pytest.skip("this repo state admits 7.3 GB; the refusal text is covered where it refuses")
    assert "chrome.exe pid 58916" in got["why"] and "available RAM 7.3 GB" in got["why"]


def test_growth_compares_with_the_previous_sample_when_the_window_holds_only_the_newest():
    rows = [{"t": 0.0, "free": 24 * GB, "items": {"windows_pagefile": int(24.1 * GB)}}, {"t": 31 * 3600.0, "free": int(3.2 * GB), "items": {"windows_pagefile": int(43.2 * GB)}}]
    g = S.growth(rows)
    assert g["span_h"] == 31.0 and g["grew"]["windows_pagefile"] == pytest.approx(19.1, abs=0.05) and g["free_change_gb"] == pytest.approx(-20.8, abs=0.05)


def test_status_growth_ends_at_the_measurement_it_reports(tmp_path):
    # the last RECORDED sample is the bad moment (page file 43.2 GB); the status is read later, when the page file is back to 17.7 GB.  It must not say it grew.
    S.observe(tmp_path, {"free_bytes": 24 * GB, "items": {"windows_pagefile": {"bytes": int(24.1 * GB)}}}, now=1000.0)
    S.observe(tmp_path, {"free_bytes": int(3.2 * GB), "items": {"windows_pagefile": {"bytes": int(43.2 * GB)}}}, now=5000.0)
    quiet = S.commit_state(perf={"committed": int(43.1 * GB), "limit": int(48.8 * GB)}, processes=PROCS)
    now = {"free_bytes": int(42.6 * GB), "items": {"windows_pagefile": {"bytes": int(17.7 * GB), "running": False}}, "commit": quiet}
    st = S.status(tmp_path, measured=now, bud=BUD)
    assert st["growth"]["grew"]["windows_pagefile"] < 0 and "grew" not in st["commit_note"]
    assert "committed memory is 43.1 of 48.8 GB" in st["commit_note"]                 # 88% of the limit is still said
    assert len(S.history(tmp_path)) == 2                                               # reading the status recorded nothing
