"""The append-only ledger and the staged release state machine.

THE SHAPE-OF-THE-BUG TEST lives here: a Windows ledger row at
generation N-1 beside an Android row at N must

  * fail final release certification,
  * name Windows as the stale platform, and
  * still permit a Windows publish.

All three, together. Any two of them can be got by accident; the third
is what stops the safety system from becoming the thing that prevents
the repair.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.avatar import ledger as ledger_mod
from factory.avatar import parity, release
from factory.avatar.ledger import Ledger, LedgerError

GEN1 = "1111aaaa2222"
GEN2 = "3333bbbb4444"


# --------------------------------------------------------------------
# Append-only
# --------------------------------------------------------------------

def test_rows_are_appended_and_never_rewritten(tmp_path):
    led = Ledger("av")
    led.append("generation_opened", generation=GEN1)
    led.append("platform_uploaded", platform="Windows",
               generation=GEN1)
    led.append("generation_opened", generation=GEN2)
    assert [row["sequence"] for row in led.rows] == [0, 1, 2]
    assert led.generations() == [GEN1, GEN2]
    assert led.intended_generation() == GEN2


def test_a_rollback_is_a_row_and_not_a_deletion():
    led = Ledger("av")
    led.append("generation_opened", generation=GEN1)
    led.append("generation_opened", generation=GEN2)
    led.append("rollback_to", generation=GEN1,
               rollback_to_sequence=0,
               why="the new master put the wearer under the floor")
    assert led.intended_generation() == GEN1
    # And the row that was rolled back FROM is still there.
    assert led.generations() == [GEN1, GEN2]
    assert len(led.rows) == 3


def test_an_unknown_event_is_refused():
    with pytest.raises(LedgerError):
        Ledger("av").append("quietly_fixed_it")


def test_a_rewritten_ledger_is_refused_on_load(tmp_path):
    path = ledger_mod.ledger_path(tmp_path, "av")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "schema": ledger_mod.SCHEMA, "avatar_id": "av",
        "rows": [{"sequence": 0, "event": "note", "utc": "x"},
                 {"sequence": 0, "event": "note", "utc": "y"}]}),
        encoding="utf-8")
    with pytest.raises(LedgerError) as caught:
        Ledger.load(tmp_path, "av")
    assert "append-only" in str(caught.value)


def test_a_round_trip_through_disk_keeps_every_row(tmp_path):
    led = Ledger("av")
    led.append("generation_opened", generation=GEN1)
    led.append("platform_built", platform="Android", generation=GEN1)
    led.write(tmp_path)
    again = Ledger.load(tmp_path, "av")
    assert again.rows == led.rows


def test_a_concurrent_writers_rows_are_not_clobbered(tmp_path):
    """Two publishes of one avatar are two runs of one command."""
    first = Ledger("av")
    first.append("generation_opened", generation=GEN1)
    first.write(tmp_path)

    second = Ledger.load(tmp_path, "av")
    # The first writer appends again while the second holds a copy.
    first.append("platform_uploaded", platform="Windows",
                 generation=GEN1)
    first.write(tmp_path)

    second.append("platform_uploaded", platform="Android",
                  generation=GEN1, repo_root=tmp_path)
    second.write(tmp_path)

    final = Ledger.load(tmp_path, "av")
    uploaded = {row["platform"] for row in final.rows
                if row["event"] == "platform_uploaded"}
    assert uploaded == {"Windows", "Android"}


def test_the_ledger_validates_against_its_own_schema(tmp_path):
    import jsonschema
    schema = json.loads(
        (Path(__file__).resolve().parents[3] / "schema"
         / ledger_mod.SCHEMA_FILE).read_text(encoding="utf-8"))
    led = Ledger("av")
    led.append("generation_opened", generation=GEN1,
               source_sha256="a" * 64)
    led.append("platform_uploaded", platform="Windows",
               generation=GEN1, intended_generation=GEN1,
               bundle_sha256="b" * 64, bundle_bytes=12,
               upload_started_utc="2026-09-01T02:22:51Z",
               server_binding=ledger_mod.TIMESTAMP_CORRELATION)
    jsonschema.Draft202012Validator(schema).validate(led.as_dict())


def test_a_generation_is_its_master():
    assert ledger_mod.generation_id("b8f1ac6989ab" + "0" * 52) \
        == "b8f1ac6989ab"
    with pytest.raises(LedgerError):
        ledger_mod.generation_id("short")


# --------------------------------------------------------------------
# The state machine
# --------------------------------------------------------------------

def _chain(links, generation=None, local=True):
    """A provenance chain, stated rather than measured, so the state
    machine can be tested without a filesystem."""
    made = {}
    for name in parity.LINKS:
        status = links.get(name, parity.CURRENT)
        made[name] = {"link": name, "status": status, "why": name,
                      "generation": generation}
    not_current = [name for name in parity.LINKS
                   if made[name]["status"] not in parity.SATISFIED]
    return {"links": made, "order": list(parity.LINKS),
            "generation": generation,
            "links_not_current": not_current,
            "chain_current": not not_current,
            "local_chain_current": local and all(
                made[n]["status"] in parity.SATISFIED
                for n in ("source", "fbx", "unity_import", "build"))}


GREEN_MOTION = {"satisfied": True, "required_failed": [],
                "required_unmeasured": []}
RED_MOTION = {"satisfied": False,
              "required_failed": ["elbow_fraction", "min_reach"],
              "required_unmeasured": []}


def test_a_fully_current_platform_is_physically_verified():
    led = Ledger("av")
    state = release.platform_state(
        _chain({}, GEN2), led, "Windows", GEN2, GREEN_MOTION)
    assert state["state"] == release.PLATFORM_PHYSICALLY_VERIFIED
    assert state["at_intended_generation"]
    assert not state["stale"]


def test_a_confirmed_platform_at_an_older_generation_is_stale():
    led = Ledger("av")
    state = release.platform_state(
        _chain({"physical_qa": parity.ABSENT}, GEN1),
        led, "Windows", GEN2, GREEN_MOTION)
    assert state["state"] == release.PLATFORM_STALE
    assert state["stale"]
    assert not state["blocked"]


def test_a_red_motion_gate_blocks_the_platform():
    led = Ledger("av")
    state = release.platform_state(
        _chain({}, GEN2), led, "Windows", GEN2, RED_MOTION)
    assert state["state"] == release.PLATFORM_BLOCKED
    assert state["motion_required_failed"] == [
        "elbow_fraction", "min_reach"]
    assert not state["may_publish"]


def test_no_motion_certificate_is_not_a_pass():
    led = Ledger("av")
    state = release.platform_state(
        _chain({}, GEN2), led, "Windows", GEN2, None)
    assert state["state"] == release.PLATFORM_BLOCKED
    assert not state["may_publish"]
    assert any("never a pass" in r for r in state["reasons"])


def test_a_stale_server_never_blocks_the_republish():
    """THE ANTI-DEADLOCK LINE.

    A stale platform is a platform that needs republishing, so being
    stale must never be a reason to refuse the republish.
    """
    led = Ledger("av")
    chain = _chain({"physical_qa": parity.ABSENT}, GEN1)
    state = release.platform_state(chain, led, "Windows", GEN2,
                                   GREEN_MOTION)
    assert state["state"] == release.PLATFORM_STALE
    assert state["may_publish"] is True
    decision = release.may_publish(chain, GREEN_MOTION)
    assert decision["allowed"]
    assert decision["refusals"] == []


def test_publish_refuses_on_this_platforms_own_local_chain():
    chain = _chain({"unity_import": parity.STALE}, GEN2)
    decision = release.may_publish(chain, GREEN_MOTION)
    assert not decision["allowed"]
    assert [r["link"] for r in decision["refusals"]] == ["unity_import"]


def test_publish_does_not_consult_links_five_and_six():
    """Refusing on the server would deadlock the recovery; refusing on
    the attestation would make wearing a build a precondition of
    building it."""
    chain = _chain({"server": parity.ABSENT,
                    "physical_qa": parity.ABSENT}, GEN2)
    assert release.may_publish(chain, GREEN_MOTION)["allowed"]


# --------------------------------------------------------------------
# The whole release round
# --------------------------------------------------------------------

@pytest.fixture
def two_platform_release(tmp_path, monkeypatch):
    """Windows at N-1, Android at N. The shape of the bug."""
    manifest = {"avatar": {"id": "av"},
                "platforms": ["Windows", "Android"]}
    led = Ledger("av")
    led.append("generation_opened", generation=GEN1)
    led.append("generation_opened", generation=GEN2)

    chains = {
        "Windows": _chain({"physical_qa": parity.ABSENT}, GEN1),
        "Android": _chain({}, GEN2),
    }
    monkeypatch.setattr(parity, "all_platforms",
                        lambda *a, **k: chains)
    monkeypatch.setattr(release.parity_mod, "all_platforms",
                        lambda *a, **k: chains)
    return {"root": tmp_path, "manifest": manifest, "ledger": led,
            "chains": chains}


def test_mixed_generations_fail_release_certification(
        two_platform_release):
    verdict = release.evaluate(
        two_platform_release["root"],
        two_platform_release["manifest"],
        ledger=two_platform_release["ledger"],
        master_motion=GREEN_MOTION,
        motion_by_platform={"Windows": GREEN_MOTION,
                            "Android": GREEN_MOTION},
        parity_by_platform={"Windows": {"parity_holds": True},
                            "Android": {"parity_holds": True}})
    assert verdict["result"] == release.RELEASE_INCOMPLETE


def test_the_stale_platform_is_named(two_platform_release):
    verdict = release.evaluate(
        two_platform_release["root"],
        two_platform_release["manifest"],
        ledger=two_platform_release["ledger"],
        master_motion=GREEN_MOTION,
        motion_by_platform={"Windows": GREEN_MOTION,
                            "Android": GREEN_MOTION},
        parity_by_platform={"Windows": {"parity_holds": True},
                            "Android": {"parity_holds": True}})
    assert verdict["stale_platforms"] == ["Windows"]
    assert verdict["intended_generation"] == GEN2
    assert verdict["platforms"]["Windows"]["generation"] == GEN1
    assert verdict["platforms"]["Android"]["generation"] == GEN2
    assert any("stale platform" in line
               for line in verdict["refusals"])


def test_the_stale_platform_may_still_be_recovered(
        two_platform_release):
    """The third leg, and the one that matters most."""
    verdict = release.evaluate(
        two_platform_release["root"],
        two_platform_release["manifest"],
        ledger=two_platform_release["ledger"],
        master_motion=GREEN_MOTION,
        motion_by_platform={"Windows": GREEN_MOTION,
                            "Android": GREEN_MOTION},
        parity_by_platform={"Windows": {"parity_holds": True},
                            "Android": {"parity_holds": True}})
    assert "Windows" in verdict["recovery"]["may_publish"]
    assert verdict["recovery"]["may_not_publish"] == {}
    assert "staleness never appears here" in verdict["recovery"]["why"]


def test_everything_at_the_intended_generation_certifies(
        tmp_path, monkeypatch):
    manifest = {"avatar": {"id": "av"},
                "platforms": ["Windows", "Android"]}
    led = Ledger("av")
    led.append("generation_opened", generation=GEN2)
    chains = {"Windows": _chain({}, GEN2),
              "Android": _chain({}, GEN2)}
    monkeypatch.setattr(release.parity_mod, "all_platforms",
                        lambda *a, **k: chains)
    verdict = release.evaluate(
        tmp_path, manifest, ledger=led, master_motion=GREEN_MOTION,
        motion_by_platform={"Windows": GREEN_MOTION,
                            "Android": GREEN_MOTION},
        parity_by_platform={"Windows": {"parity_holds": True},
                            "Android": {"parity_holds": True}})
    assert verdict["result"] == release.RELEASE_CERTIFIED
    assert verdict["refusals"] == []


@pytest.mark.parametrize("drop", [
    "master_motion", "derivative_motion", "behavioural_parity"])
def test_release_certification_fails_closed_on_missing_evidence(
        tmp_path, monkeypatch, drop):
    """Absence of evidence is failure, not silence."""
    manifest = {"avatar": {"id": "av"}, "platforms": ["Windows"]}
    led = Ledger("av")
    led.append("generation_opened", generation=GEN2)
    monkeypatch.setattr(release.parity_mod, "all_platforms",
                        lambda *a, **k: {"Windows": _chain({}, GEN2)})
    kwargs = {"master_motion": GREEN_MOTION,
              "motion_by_platform": {"Windows": GREEN_MOTION},
              "parity_by_platform": {"Windows": {"parity_holds": True}}}
    if drop == "master_motion":
        kwargs["master_motion"] = None
    elif drop == "derivative_motion":
        kwargs["motion_by_platform"] = {}
    else:
        kwargs["parity_by_platform"] = {}
    verdict = release.evaluate(tmp_path, manifest, ledger=led, **kwargs)
    assert verdict["result"] == release.RELEASE_INCOMPLETE
    assert verdict["refusals"]


def test_a_release_with_no_open_round_cannot_certify(tmp_path,
                                                     monkeypatch):
    manifest = {"avatar": {"id": "av"}, "platforms": ["Windows"]}
    monkeypatch.setattr(release.parity_mod, "all_platforms",
                        lambda *a, **k: {"Windows": _chain({}, GEN2)})
    verdict = release.evaluate(
        tmp_path, manifest, ledger=Ledger("av"),
        master_motion=GREEN_MOTION,
        motion_by_platform={"Windows": GREEN_MOTION},
        parity_by_platform={"Windows": {"parity_holds": True}})
    assert verdict["result"] == release.RELEASE_INCOMPLETE
    assert any("no release round is open" in line
               for line in verdict["refusals"])


def test_a_good_performance_rank_cannot_stand_in_for_parity(
        tmp_path, monkeypatch):
    """The published Quest Good tier is why this rule exists: rank
    `Good`, no SDK alerts, and decimation had eaten the hands."""
    manifest = {"avatar": {"id": "av"}, "platforms": ["Android"]}
    led = Ledger("av")
    led.append("generation_opened", generation=GEN2)
    monkeypatch.setattr(release.parity_mod, "all_platforms",
                        lambda *a, **k: {"Android": _chain({}, GEN2)})
    verdict = release.evaluate(
        tmp_path, manifest, ledger=led, master_motion=GREEN_MOTION,
        motion_by_platform={"Android": GREEN_MOTION},
        parity_by_platform={"Android": {"parity_holds": False,
                                        "performance_rank": "Good"}})
    assert verdict["result"] == release.RELEASE_INCOMPLETE
    assert any("behavioural motion parity" in line
               for line in verdict["refusals"])
