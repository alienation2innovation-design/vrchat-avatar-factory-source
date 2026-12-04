"""The candidate-bound allowance for ONE measured SDK performance finding (factory.avatar.local_test_allowance), through the real pre-human-test gate.

Gary, 2026-11-19: allow one exact candidate's measured triangle-count finding for a Windows LOCAL_BUILD_TEST only.  Every test here uses the gate's own fixture tree;
the negative cases are the point: a mismatched candidate, another value, another finding, another platform, environment or feature must refuse exactly as before."""
import json

import pytest

from factory.avatar import humantest, local_test_allowance as LTA, local_test_exception as LTE
from tests.unit.avatar.test_human_test_gate import _bind_reports, _certify, _refusal_text, _write, tree  # noqa: F401  (the gate's complete miniature tree)

POLY = {"alert": "performance:PolyCount", "blocking": True, "metric": "PolyCount", "measured": 77404, "rating": "VeryPoor", "severity": "blocking"}


def _alerts(tree, alerts, errors=()):
    report = tree["evidence"] / "assemble-report.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    data["sdk_alerts"] = {"platform": "StandaloneWindows64", "count": len(alerts), "blocking": sum(1 for a in alerts if a.get("blocking")), "alerts": alerts}
    data["errors"] = list(errors)
    _write(report, data)
    _bind_reports(tree["root"], tree["manifest"], tree["evidence"])


def _prefab(tree):
    """the runtime prefab and one controller it references, so the allowance has real files to bind"""
    proj = tree["project"]
    ctrl = proj / "Assets" / "AvatarFactory" / "av" / "fx.controller"
    _write(ctrl, b"CONTROLLER")
    _write(ctrl.with_name("fx.controller.meta"), b"fileFormatVersion: 2\nguid: 0123456789abcdef0123456789abcdef\n")
    _write(proj / "Assets" / "AvatarFactory" / "av" / "av.prefab", b"prefab {fileID: 1, guid: 0123456789abcdef0123456789abcdef}")


def _allow(tree, **over):
    now = LTE.measure(tree["root"], tree["manifest"])
    src = json.loads((tree["work"] / "CURRENT-MASTER.json").read_text(encoding="utf-8"))["current_sha256"]
    doc = {"schema": LTA.SCHEMA, "id": "av-windows-local-build-test-polycount", "scope": {"platform": "Windows", "environment": "LOCAL_BUILD_TEST"},
           "finding": {"alert": "performance:PolyCount", "metric": "PolyCount", "rating": "VeryPoor", "measured": 77404}, "rating_stays_reported": True,
           "authority": {"by": "Gary", "recorded": "2026-11-19", "words": "allow the measured 77,404-triangle performance finding for a Windows LOCAL_BUILD_TEST only"},
           "successors_inherit": False, "forbids": sorted(LTA.REQUIRED_FORBIDS), "bound": {**now, "source_blend_sha256": src}}
    doc.update(over)
    f = tree["root"] / LTA.ALLOWANCE_DIR / "av.json"
    _write(f, doc)
    return f


@pytest.fixture
def allowed(tree):  # noqa: F811
    _prefab(tree)
    _alerts(tree, [POLY])
    _allow(tree)
    return tree


def test_without_an_allowance_the_finding_refuses(tree):  # noqa: F811
    _prefab(tree); _alerts(tree, [POLY])
    v = _certify(tree)
    assert v["result"] == humantest.NOT_READY and "1 BLOCKING" in _refusal_text(v)


def test_the_bound_candidate_with_exactly_that_finding_is_ready_and_the_rating_stays_reported(allowed):
    v = _certify(allowed)
    assert v["result"] == humantest.READY, v["refusals"]
    al = v["receipt"]["sdk_allowance"]
    assert al["applies"] and al["remaining_blocking"] == 0 and al["allowed"][0]["still_reported_as"] == "VeryPoor"
    sdk = v["receipt"]["assembly"]["sdk_validation"]
    assert sdk["blocking"] == 1 and sdk["alerts"][0]["rating"] == "VeryPoor"                       # the report is not edited
    assert any(d["defect"] == "performance:PolyCount" and d["state"] == "OPEN" for d in v["receipt"]["known_defects"])
    assert "performance:PolyCount" in json.dumps(v["test_instruction"])                                        # and the person testing is told


@pytest.mark.parametrize("alerts,errors", [
    ([{**POLY, "measured": 77405}], ()),                                                           # another measured value
    ([{**POLY, "measured": 90000}], ()),
    ([{**POLY, "alert": "performance:BoneCount", "metric": "BoneCount"}], ()),                     # another finding
    ([POLY, {**POLY, "alert": "performance:BoneCount", "metric": "BoneCount", "measured": 500}], ()),  # the allowed one AND an unrelated one
    ([POLY, dict(POLY)], ()),                                                                      # the same finding listed twice
    ([POLY], ("the descriptor is missing",)),                                                      # an SDK error beside it
])
def test_any_other_finding_value_or_error_still_refuses(allowed, alerts, errors):
    _alerts(allowed, alerts, errors)
    v = _certify(allowed)
    assert v["result"] == humantest.NOT_READY
    assert "BLOCKING" in _refusal_text(v) or "assemble error" in _refusal_text(v) or "does not apply" in _refusal_text(v)


def test_a_count_that_does_not_match_the_listed_alerts_is_not_attributed(allowed):
    report = allowed["evidence"] / "assemble-report.json"
    data = json.loads(report.read_text(encoding="utf-8")); data["sdk_alerts"]["blocking"] = 2
    _write(report, data); _bind_reports(allowed["root"], allowed["manifest"], allowed["evidence"])
    v = _certify(allowed)
    assert v["result"] == humantest.NOT_READY and "2 BLOCKING" in _refusal_text(v)


@pytest.mark.parametrize("what", ["prefab", "controller", "manifest_other_avatar", "source_blend"])
def test_a_changed_or_other_candidate_is_not_covered(allowed, what):
    proj = allowed["project"] / "Assets" / "AvatarFactory" / "av"
    f = allowed["root"] / LTA.ALLOWANCE_DIR / "av.json"
    doc = json.loads(f.read_text(encoding="utf-8"))
    if what == "prefab":
        _write(proj / "av.prefab", b"prefab EDITED {fileID: 1, guid: 0123456789abcdef0123456789abcdef}")
    elif what == "controller":
        _write(proj / "fx.controller", b"CONTROLLER EDITED")
    elif what == "manifest_other_avatar":
        doc["bound"]["manifest_sha256"] = "0" * 64; _write(f, doc)
    else:
        doc["bound"]["source_blend_sha256"] = "0" * 64; _write(f, doc)
    v = _certify(allowed)
    assert v["result"] == humantest.NOT_READY
    assert "does not apply" in _refusal_text(v) and "1 BLOCKING" in _refusal_text(v)


def test_a_successor_does_not_inherit_it(allowed):
    f = allowed["root"] / LTA.ALLOWANCE_DIR / "av.json"
    doc = json.loads(f.read_text(encoding="utf-8"))
    assert LTA.documents_for(allowed["root"], "av-successor") == []                                 # another avatar id finds no allowance at all
    doc["successors_inherit"] = True; _write(f, doc)                                               # and a file that claims inheritance is not honoured even for its own avatar
    v = _certify(allowed)
    assert v["result"] == humantest.NOT_READY and "successors_inherit" in _refusal_text(v)


@pytest.mark.parametrize("field,value", [("rating_stays_reported", False), ("forbids", ["publish"]), ("authority", {"by": "Gary"}), ("scope", {"platform": "Android", "environment": "LOCAL_BUILD_TEST"}),
                                         ("scope", {"platform": "Windows", "environment": "LIVE_SERVER"})])
def test_a_malformed_or_wider_allowance_is_not_honoured(allowed, field, value):
    f = allowed["root"] / LTA.ALLOWANCE_DIR / "av.json"
    doc = json.loads(f.read_text(encoding="utf-8")); doc[field] = value; _write(f, doc)
    v = _certify(allowed)
    assert v["result"] == humantest.NOT_READY and "does not apply" in _refusal_text(v)


def test_live_server_android_and_release_are_never_covered(allowed):
    src = "x"
    for platform, environment, feature in (("Windows", humantest.LIVE_SERVER, "floor"), ("Android", "LOCAL_BUILD_TEST", "floor"), ("Windows", "LOCAL_BUILD_TEST", "release")):
        r = LTA.evaluate(allowed["root"], allowed["manifest"], {"blocking": 1, "alerts": [POLY]}, platform=platform, environment=environment, feature=feature, source_sha256=src)
        assert not r["applies"] and r["remaining_blocking"] == 1 and r["problems"], (platform, environment, feature)
    v = _certify(allowed, environment=humantest.LIVE_SERVER)
    assert v["result"] == humantest.NOT_READY and "BLOCKING" in _refusal_text(v)
    v = _certify(allowed, feature="release")
    assert v["result"] == humantest.NOT_READY and "BLOCKING" in _refusal_text(v)


def test_unrelated_refusals_are_untouched(allowed):
    report = allowed["evidence"] / "assemble-report.json"
    data = json.loads(report.read_text(encoding="utf-8")); data["placement"] = dict(data["placement"], standing=False, problems=["the feet are under the floor"])
    _write(report, data); _bind_reports(allowed["root"], allowed["manifest"], allowed["evidence"])
    v = _certify(allowed)
    assert v["result"] == humantest.NOT_READY and "BLOCKING" not in _refusal_text(v)


def test_publishing_is_refused_while_an_allowance_exists(allowed):
    with pytest.raises(LTA.AllowanceError, match="never publish"):
        LTA.refuse_if_active(allowed["root"], "av", what="publish/upload")
    LTA.refuse_if_active(allowed["root"], "another-avatar", what="publish/upload")
