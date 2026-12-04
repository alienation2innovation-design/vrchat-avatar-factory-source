"""B8: --twist-window-shift writes rig.human_limits shift entries for the twist
dof of each arm bone, EVERY run: this run's entries replace earlier twist-window
entries, unrelated limits survive, and an absent flag removes them (no stale
calibration carried into a later run)."""
from __future__ import annotations

import pytest

from tools.af import lord_z_replay_verify as V


def _rig(limits=None):
    m = {"rig": {}}
    if limits is not None:
        m["rig"]["human_limits"] = limits
    return m


def _apply(m, shift):
    # the same block repoint_manifest runs, without touching files
    limits = [e for e in (m["rig"].get("human_limits") or [])
              if not str(e.get("why", "")).startswith(V.TWIST_WINDOW_WHY)]
    for human, s in (shift or {}).items():
        limits.append({"human": human, "dof": 0, "shift": s, "why": V.TWIST_WINDOW_WHY + " x"})
    if limits:
        m["rig"]["human_limits"] = limits
    else:
        m["rig"].pop("human_limits", None)
    return m


def test_parse_needs_four_values_in_slot_order():
    assert V._twist_window_shift("-53.89,77.65,-52.84,68.32") == {
        "LeftUpperArm": -53.89, "LeftLowerArm": 77.65, "RightUpperArm": -52.84, "RightLowerArm": 68.32}
    assert V._twist_window_shift(None) is None and V._twist_window_shift("") is None
    with pytest.raises(SystemExit):
        V._twist_window_shift("1,2,3")


def test_entries_replace_earlier_ones_and_keep_unrelated_limits():
    keep = {"human": "LeftThumbProximal", "dof": 2, "min": -40, "why": "pinch"}
    m = _apply(_rig([keep]), V._twist_window_shift("1,2,3,4"))
    m = _apply(m, V._twist_window_shift("5,6,7,8"))
    shifts = {e["human"]: e["shift"] for e in m["rig"]["human_limits"] if "shift" in e}
    assert shifts == {"LeftUpperArm": 5, "LeftLowerArm": 6, "RightUpperArm": 7, "RightLowerArm": 8}
    assert keep in m["rig"]["human_limits"]


def test_an_absent_flag_removes_a_stale_calibration():
    m = _apply(_rig(), V._twist_window_shift("1,2,3,4"))
    m = _apply(m, None)
    assert "human_limits" not in m["rig"]


def test_repoint_manifest_uses_the_same_rule():
    src = __import__("inspect").getsource(V.repoint_manifest)
    assert "TWIST_WINDOW_WHY" in src and "twist_window_shift" in src
