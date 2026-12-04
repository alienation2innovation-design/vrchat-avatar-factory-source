"""B7's synthetic twist-limit experiment, read from the Lead's Unity run.

unity/tests/HumanoidRoundTrip/TwistLimitTests.cs builds the B5 synthetic
humanoid with six HumanLimit configurations per bind x reference and emits,
per side, the round-trip neutral, the zero-muscle pose, a 41-step sweep of
each twist muscle measured by an independent swing-twist decomposition, the
return to rest and a combined pose. This wrapper NEVER launches anything: it
reads the latest `python -m tools.af.unity_tests lord-z-replay-r1` receipt
(unity_port_evidence) and FAILS with PENDING when no run covers the current
sources.

ASSERTED: every declared configuration was emitted and measured, and the two
CONTROLS hold (explicit limits equal to Unity's defaults, and a centre set
under useDefaultValues = true, each equal default within 0.01 deg).

REPORTED, NOT ASSERTED: B7's pre-registered criteria 1-5
(docs/r14/evidence/replay-r1/limbs/10-calibration-package-b.md, B7), evaluated
by factory.limbs.twistlimits per configuration per side and printed as a
table. A refuted hypothesis is an honest result and leaves this reader green.
"""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import pytest

import unity_port_evidence as E
from factory.limbs import twistlimits as T

HARNESS = "humanoid_twist_limits"
SOURCE = E.REPO / "unity" / "tests" / "HumanoidRoundTrip" / "TwistLimitTests.cs"
CASE = re.compile(r'TwistLimit\("([a-z0-9_]+)","([a-z0-9_]+)","([a-z0-9_]+)"\)$')
BINDS = ("bend20_plane45", "straight_roll45_forearm60")
REFERENCES = ("tpose", "tpose_b6roll")
CONFIGS = ("default", "explicit_default", "ignored_centre", "centre_only", "range_only", "centre_range")
CONTROLS = ("explicit_default", "ignored_centre")
CONTROL_TOL_DEG = 0.01


def case_ids() -> list:
    """(bind, reference, config) for every TwistLimit TestCase the sources declare."""
    return [m.groups() for n in E.expected_for(HARNESS) for m in [CASE.search(n)] if m]


def _out() -> Path:
    receipt = E.require_passed(HARNESS)
    out = Path(receipt.get("out_dir") or "") / HARNESS
    if not out.is_dir():
        pytest.fail(E.PENDING + " (the latest run emitted no twist-limit output: %s)" % out)
    return out


def _doc(out: Path, bind, ref, cfg) -> dict:
    return json.loads((out / ("%s__%s__%s.json" % (bind, ref, cfg))).read_text(encoding="utf-8"))


def verdict_table(out: Path, measure: str = "bone") -> list:
    """One row per configuration per side: criteria 1-5 PASS/FAIL, the reachable
    signed range of each twist muscle, and the B7 verdict. Reported only."""
    rows = []
    for bind, ref, cfg in case_ids():
        ev = T.evaluate_case(_doc(out, bind, ref, cfg), measure)
        for side, sv in sorted(ev["sides"].items()):
            c = sv["criteria"]
            rng = {m: (c["2_range"][m].get("min_deg"), c["2_range"][m].get("max_deg")) for m in T.TWIST_MUSCLES}
            rows.append({
                "case": "%s/%s/%s" % (bind, ref, cfg), "side": side, "measure": measure,
                "1": c["1_neutral"]["pass"],
                "2": all(v["pass"] for v in c["2_range"].values()),
                "3": all(v["pass"] for v in c["3_continuity"].values()),
                "4": all(v["pass"] for v in c["4_return"].values()),
                "5": c["5_combined"]["pass"],
                "neutral_deg": c["1_neutral"].get("delta_deg"),
                "arm_range": rng["Arm Twist In-Out"], "forearm_range": rng["Forearm Twist In-Out"],
                "b7": sv["pass"],
            })
    return rows


def _fmt(r):
    def rg(t):
        return "   n/a   " if t[0] is None else "%+7.1f..%+6.1f" % t
    flag = lambda b: "P" if b else "F"
    nd = "  n/a " if r["neutral_deg"] is None else "%6.3f" % r["neutral_deg"]
    return "%-52s %-5s %s%s%s%s%s neutral %s arm %s fore %s  %s" % (
        r["case"], r["side"], flag(r["1"]), flag(r["2"]), flag(r["3"]), flag(r["4"]), flag(r["5"]),
        nd, rg(r["arm_range"]), rg(r["forearm_range"]), "B7 PASS" if r["b7"] else "b7 fail")


def test_every_configuration_is_declared():
    """Python-only: binds x references x configurations are all TestCases."""
    ids = case_ids()
    assert sorted(ids) == sorted(itertools.product(BINDS, REFERENCES, CONFIGS))
    source = SOURCE.read_text(encoding="utf-8")
    for bind, ref, cfg in ids:
        assert '[TestCase("%s", "%s", "%s")]' % (bind, ref, cfg) in source


def test_every_configuration_was_measured_and_the_controls_hold(capsys):
    out = _out()
    for bind, ref, cfg in case_ids():
        path = out / ("%s__%s__%s.json" % (bind, ref, cfg))
        assert path.is_file(), "the Unity run did not emit %s" % path
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["case"] == "%s__%s__%s" % (bind, ref, cfg) and doc["config"] == cfg
        assert doc["measured"] is True and doc["avatar_valid"] is True and doc["avatar_human"] is True, path.name
        assert set(doc["sides"]) == {"Left", "Right"}, path.name
        for side, s in doc["sides"].items():
            for mus in T.TWIST_MUSCLES:
                assert len(s["sweeps"][mus]["samples"]) == doc["sweep_steps"] == 41, (path.name, side, mus)
            assert "status" in s["combined"], (path.name, side)
        if cfg in CONTROLS:
            d, where = T.control_diff(_doc(out, bind, ref, "default"), doc)
            assert d <= CONTROL_TOL_DEG, "%s: control differs from default by %s deg at %s" % (path.name, d, where)
            assert doc["control"]["max_abs_diff_deg"] is not None
            assert doc["control"]["max_abs_diff_deg"] <= CONTROL_TOL_DEG, path.name

    # REPORTED, never asserted: the B7 criteria per configuration per side
    with capsys.disabled():
        for measure in T.MEASURES:
            print("\nB7 criteria 1-5 (measure: %s; P/F per criterion)" % measure)
            for r in verdict_table(out, measure):
                print(_fmt(r))
