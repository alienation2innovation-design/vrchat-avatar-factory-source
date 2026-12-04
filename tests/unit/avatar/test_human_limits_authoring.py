"""`rig.human_limits`: an authored Humanoid muscle range, per bone and DOF INDEX.

Every bone used to be built with `useDefaultValues = true`. The replay's
pinch search (docs/r14/evidence/replay-r1/pinch-humanlimit-sweep.json) needed
to know whether Unity's default thumb/index ranges were what kept the pads
apart; they were not, and no range is kept -- but the capability must be
exact: only listed bones leave the defaults, unlisted dofs keep Unity's range,
and an absent max keeps the default extension."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ASSEMBLE = (REPO / "unity" / "bridge" / "Assemble.cs").read_text(encoding="utf-8")
MANIFEST_CS = (REPO / "unity" / "bridge" / "Manifest.cs").read_text(encoding="utf-8")


def test_the_default_stays_the_default_for_every_unlisted_bone():
    assert "bone.limit.useDefaultValues = true;" in ASSEMBLE
    # the ONLY place a limit leaves the defaults is AuthoredLimit
    assert ASSEMBLE.count("useDefaultValues = false") == 1
    body = ASSEMBLE[ASSEMBLE.index("private static HumanLimit? AuthoredLimit"):]
    body = body[:body.index("private static JsonObj BuildHumanoid")]
    assert "useDefaultValues = false" in body


def test_unlisted_dofs_start_from_unity_own_default_range():
    body = ASSEMBLE[ASSEMBLE.index("private static HumanLimit? AuthoredLimit"):]
    assert "HumanTrait.GetMuscleDefaultMin(m)" in body and "HumanTrait.GetMuscleDefaultMax(m)" in body
    assert "if (entry.max > 0f) max[entry.dof] = entry.max;" in body


def test_what_was_authored_is_reported():
    assert '.SetObjects("authored_limits", authoredLimits)' in ASSEMBLE


def test_the_manifest_class_carries_bone_dof_min_max_why():
    cls = MANIFEST_CS[MANIFEST_CS.index("public class MHumanLimit"):]
    for field in ("public string human;", "public int dof;", "public float min;", "public float max;", "public string why;"):
        assert field in cls
    assert re.search(r"public MHumanLimit\[\] human_limits;", MANIFEST_CS)


@pytest.fixture
def validate():
    from factory.avatar import manifest as manifest_mod
    return manifest_mod


def _with(limits, tmp_path, validate):
    m = json.loads((REPO / "manifests" / "lord-z-replay-r1.json").read_text(encoding="utf-8"))
    m["rig"]["human_limits"] = limits
    p = tmp_path / "lord-z-replay-r1.json"
    p.write_text(json.dumps(m), encoding="utf-8")
    return validate.load(p, REPO)


def test_the_schema_accepts_a_flexion_only_entry(tmp_path, validate):
    _with([{"human": "LeftThumbProximal", "dof": 2, "min": -40.0, "why": "pinch"}], tmp_path, validate)


@pytest.mark.parametrize("bad", [
    {"human": "LeftThumbProximal", "dof": 3, "min": -40.0, "why": "x"},
    {"human": "LeftThumbProximal", "dof": 2, "min": 10.0, "why": "x"},
    {"human": "LeftThumbProximal", "dof": 2, "min": -40.0},
])
def test_the_schema_refuses_a_bad_entry(tmp_path, validate, bad):
    with pytest.raises(validate.ManifestError):
        _with([bad], tmp_path, validate)
