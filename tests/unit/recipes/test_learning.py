"""Continuous software learning on the existing stores (factory/recipes/learning.py): the acceptance cases of Gary's 2026-11-05 direction, and the receipt rule added after Codex showed that an adoption
whose evidence path did not exist and whose result was FAIL was accepted.  No network, no application, no spend: the inbox is a temp file."""
import json
from pathlib import Path

import pytest

from factory.recipes import learning as L

REL = {"vrchat-sdk": ["config/vrchat-environment.toml"], "meshy-api-changelog": ["factory/generation/providers/meshy/policies.py"]}
SDK_ENTRY = {"id": "sdk-3.10.6", "disposition": "qualification_needed", "why": "a documented SDK release", "smallest_test": "a project copy on 3.10.6: build, readback, toggles", "proposed": {"vrchat_sdk": "3.10.6"},
             "bounded": {"trials": 1, "isolated_copy": True, "spend": "none"}, "evidence": [], "evidence_level": None}


def _repo(tmp, sources, observations, entries=(), baseline=None):
    inbox = tmp / "WATCH-STATE.json"
    inbox.write_text(json.dumps({"sources": sources, "seen_observations": [{"id": o} for o in observations]}), "utf-8")
    (tmp / "contracts/recipes/capabilities").mkdir(parents=True, exist_ok=True)
    table = {"schema": L.SCHEMA, "inbox": {"path": str(inbox)}, "relevance": REL, "entries": [json.loads(json.dumps(e)) for e in entries]}
    if baseline:
        table["baseline"] = {"pins": baseline}
    (tmp / L.TABLE).write_text(json.dumps(table), "utf-8")
    (tmp / "config").mkdir(exist_ok=True)
    (tmp / "config/factory.toml").write_text('[blender]\nrequired_version = "4.5.12"\n[mcp]\nvendor_dir = "vendor/blender-mcp/1.8.7"\n', "utf-8")
    (tmp / "config/vrchat-environment.toml").write_text('[vrchat.unity]\nversion = "2022.3.22f1"\n', "utf-8")
    (tmp / "contracts/vrchat").mkdir(parents=True, exist_ok=True)
    (tmp / "contracts/vrchat/rules-2026-09-03.json").write_text(json.dumps({"rules": [{"rule_id": "sdk.version", "value": "3.10.4"}]}), "utf-8")
    return tmp


def _entry(repo, eid="sdk-3.10.6"):
    return next(e for e in L.load(repo)["entries"] if e["id"] == eid)


def _trial(repo, eid="sdk-3.10.6", result="PASS", lvl="exported", version="3.10.6", claims=("unity_import",), run_kind="isolated_copy", artifact="builds/_qualification/sdk/readback.json"):
    art = repo / artifact
    art.parent.mkdir(parents=True, exist_ok=True)
    art.write_text('{"result": "%s"}' % result, "utf-8")
    return L.record_qualification(repo, eid, {"run_kind": run_kind, "level": lvl, "result": result, "subject": {"component": "vrchat_sdk", "version": version}, "claims": list(claims),
                                              "scope": {"product": "p"}, "artifacts": [{"path": artifact, "sha256": L._file_sha(art)}]})


def _adopted(tmp, **kw):
    repo = _repo(tmp, [], [], entries=[SDK_ENTRY])
    rel = _trial(repo, **kw)
    L.adopt(repo, "sdk-3.10.6", claims=["unity_import"], evidence_level="exported", why="qualified on a project copy")
    return repo, rel


SDK = {"id": "vrchat-sdk", "status": "READ", "action_id": "sdk-3.10.6", "last_observed_entry": "3.10.6"}
NEWS = {"id": "some-blog", "status": "READ", "action_id": "blog-post-1", "last_observed_entry": "a post"}
BLENDER = {"id": "blender-releases", "status": "UNAVAILABLE", "error": "402"}


# --------------------------------------------------------------------------- intake
def test_a_relevant_update_makes_one_bounded_qualification_entry_and_an_unchanged_snapshot_makes_nothing(tmp_path):
    repo = _repo(tmp_path, [SDK], ["sdk-3.10.6"])
    first = L.ingest(repo)
    assert first["new"] == ["sdk-3.10.6"]
    e = L.load(repo)["entries"][0]
    assert e["disposition"] == "qualification_needed" and e["bounded"] == {"trials": 1, "isolated_copy": True, "spend": "none"} and e["affects"] == REL["vrchat-sdk"] and e["smallest_test"]
    again = L.ingest(repo)
    assert again["new"] == [] and again["known"] == ["sdk-3.10.6"] and len(L.load(repo)["entries"]) == 1          # the same snapshot: no duplicate job
    assert L.problems(L.load(repo)) == []


def test_an_unrelated_release_starts_no_qualification_and_no_avatar_work(tmp_path):
    repo = _repo(tmp_path, [NEWS], ["blog-post-1"])
    L.ingest(repo)
    e = L.load(repo)["entries"][0]
    assert e["disposition"] == "irrelevant" and e["affects"] == []
    r = L.retrieve(repo, "nobody")
    assert r["qualifications"] == [] and r["adopted"] == []


def test_an_inaccessible_source_is_unknown_never_unchanged_and_blocks_nothing(tmp_path):
    repo = _repo(tmp_path, [SDK, BLENDER], [])
    out = L.ingest(repo)
    assert out["unknown_sources"] == ["blender-releases"] and out["new"] == []
    assert any("blender-releases" in u and "unknown, not unchanged" in u for u in L.retrieve(repo, "nobody")["unknown"])
    (tmp_path / "WATCH-STATE.json").unlink()                                                                    # the whole inbox is gone: everything is unknown, nothing is assumed
    assert L.read_inbox(str(tmp_path / "WATCH-STATE.json"))["readable"] is False
    assert any("cannot be read" in u for u in L.retrieve(repo, "nobody")["unknown"])
    assert L.ingest(repo)["readable"] is False                                                                  # ...and intake neither raises nor writes
    assert L.launch_refusals(repo, {"blender": "4.5.12", "unity": "2022.3.22f1", "vrchat_sdk": "3.10.4"}) == []  # the verified baseline still launches: an unknown source refuses nothing


# --------------------------------------------------------------------------- the version gate
def test_an_unsupported_editor_upgrade_is_refused_for_the_vrchat_route_and_a_version_changes_only_by_qualification(tmp_path):
    repo = _repo(tmp_path, [SDK], [], entries=[SDK_ENTRY])
    assert L.upgrade_problems(repo, "unity", "2022.3.22f1") == []
    assert "outside the 2022.3 line" in L.upgrade_problems(repo, "unity", "6000.0.23f1")[0]
    assert L.upgrade_problems(repo, "vrchat_sdk", "3.10.6")                                                     # a release existing is not a reason
    assert L.upgrade_problems(repo, "blender", "5.0.0")
    _trial(repo)
    assert L.upgrade_problems(repo, "vrchat_sdk", "3.10.6")                                                     # a passing trial is evidence, not an adoption
    L.adopt(repo, "sdk-3.10.6", claims=["unity_import"], evidence_level="exported", why="qualified on a project copy")
    assert L.upgrade_problems(repo, "vrchat_sdk", "3.10.6") == [] and L.upgrade_problems(repo, "vrchat_sdk", "3.10.7")


def test_editing_a_pin_file_alone_upgrades_nothing_once_a_baseline_is_recorded(tmp_path):
    repo = _repo(tmp_path, [], [], baseline={"blender": "4.5.12", "blender_mcp": "1.8.7", "unity": "2022.3.22f1", "vrchat_sdk": "3.10.4"})
    assert L.launch_refusals(repo, L.blender_in_use(repo)) == []
    (repo / "config/factory.toml").write_text('[blender]\nrequired_version = "5.0.0"\n[mcp]\nvendor_dir = "vendor/blender-mcp/1.8.7"\n', "utf-8")
    assert L.blender_in_use(repo)["blender"] == "5.0.0" and "not the qualified 4.5.12" in L.launch_refusals(repo, L.blender_in_use(repo))[0]
    (repo / L.TABLE).unlink()                                                                                   # no learning record at all: the pin files are the baseline again, and the route still runs
    assert L.launch_refusals(repo, L.blender_in_use(repo)) == []


def test_a_fixture_pass_cannot_claim_exported_or_runtime_success(tmp_path):
    fixture_only = {"id": "m1", "disposition": "adopted_with_evidence", "why": "the fixture passes", "evidence_level": "exported", "evidence": [{"kind": "fixture", "level": "runtime_verified", "path": "tests/x.py"}]}
    probs = L.problems({"schema": L.SCHEMA, "entries": [fixture_only]})
    assert any("evidence reaches exercised at most" in p for p in probs)
    with pytest.raises(L.LearningError):
        L.save(tmp_path, {"schema": L.SCHEMA, "entries": [fixture_only]})                                       # an over-claiming table is never written
    repo = _repo(tmp_path, [], [], entries=[SDK_ENTRY])
    rel = _trial(repo, lvl="exported", run_kind="fixture")                                                      # a receipt of a fixture run that says "exported"
    assert any("a fixture reaches exercised at most" in p for p in L.read_receipt(repo, _entry(repo), {"path": rel, "sha256": L._file_sha(repo / rel)})[1])
    with pytest.raises(L.LearningError, match="cannot be adopted"):
        L.adopt(repo, "sdk-3.10.6", claims=["unity_import"], evidence_level="exported", why="x")
    assert L.upgrade_problems(repo, "vrchat_sdk", "3.10.6")


def test_one_observation_has_one_identity_and_one_disposition_with_a_reason():
    t = {"schema": L.SCHEMA, "entries": [{"id": "a", "disposition": "irrelevant", "why": "x"}, {"id": "a", "disposition": "irrelevant", "why": "x"}, {"id": "b", "disposition": "maybe", "why": "x"},
                                         {"id": "c", "disposition": "qualification_needed", "why": "x"}, {"id": "d", "disposition": "incompatible", "why": "x"}, {"id": "e", "disposition": "irrelevant"}]}
    probs = " | ".join(L.problems(t))
    for needle in ("'a' is missing or repeated", "b: disposition 'maybe'", "c: a qualification entry names the smallest useful test", "d: a refusal records the inputs", "e: no reason"):
        assert needle in probs, needle


def test_a_rejected_method_is_not_run_again_on_resume_without_new_evidence():
    fp = L.decided_on("mcp 2.2.7", "policy digest 327e", "port 9876, telemetry on")
    e = {"id": "upstream-package", "disposition": "incompatible", "why": "conflicts with the bridge policy", "decided_on": fp}
    assert L.may_rerun(e, fp) is False and L.may_rerun(e, None) is False
    assert L.may_rerun(e, L.decided_on("mcp 2.3.0", "policy digest 327e", "token auth added")) is True         # changed causal evidence
    assert L.may_rerun({"id": "q", "disposition": "qualification_needed"}, None) is True


# --------------------------------------------------------------------------- an adoption rests on receipts that exist, pass, match and are current
def test_the_reproduced_gap_an_adoption_citing_a_missing_file_with_a_failed_result_authorizes_nothing(tmp_path):
    forged = {"id": "sdk-3.10.6", "disposition": "adopted_with_evidence", "why": "it was released", "proposed": {"vrchat_sdk": "3.10.6"}, "evidence_level": "exported", "claims": ["unity_import"],
              "evidence": [{"kind": "unity_import", "level": "exported", "path": "builds/_qualification/nowhere/receipt.json", "sha256": "0" * 64, "result": "FAIL"}]}
    repo = _repo(tmp_path, [], [], entries=[forged])
    assert L.problems(L.load(repo)) == []                                                                       # the structural check alone is what accepted it
    assert any("evidence file missing" in p for p in L.adoption_problems(repo, forged))
    assert L.upgrade_problems(repo, "vrchat_sdk", "3.10.6")
    assert L.launch_refusals(repo, {"vrchat_sdk": "3.10.6"})
    L.save(repo, L.load(repo))                                                                                  # already on file: saving something else is not blocked by it (it authorizes nothing anyway)
    with pytest.raises(L.LearningError, match="evidence file missing"):
        L.save(repo, {**L.load(repo), "entries": [{**forged, "why": "edited"}]})                                # ...but it cannot be introduced or changed while its evidence does not hold
    r = L.retrieve(repo, "nobody")
    assert r["adopted"] == [] and [u["id"] for u in r["unsupported"]] == ["sdk-3.10.6"] and "ADOPTION NOT SUPPORTED BY ITS EVIDENCE" in L.brief(repo, "nobody")


def test_a_valid_receipt_authorizes_exactly_the_version_it_tested(tmp_path):
    repo, rel = _adopted(tmp_path)
    e = _entry(repo)
    assert L.adoption_problems(repo, e) == [] and L.supports(repo, e, "vrchat_sdk", "3.10.6")
    assert not L.supports(repo, e, "vrchat_sdk", "3.10.7") and not L.supports(repo, e, "unity", "3.10.6")
    assert L.launch_refusals(repo, {"vrchat_sdk": "3.10.6", "unity": "2022.3.22f1"}) == [] and L.launch_refusals(repo, {"vrchat_sdk": "3.10.7"})
    assert [a["id"] for a in L.retrieve(repo, "nobody")["adopted"]] == ["sdk-3.10.6"]


def test_a_failed_trial_is_recorded_and_can_never_be_adopted(tmp_path):
    repo = _repo(tmp_path, [], [], entries=[SDK_ENTRY])
    _trial(repo, result="FAIL")
    e = _entry(repo)
    assert e["failed_qualification"] is True and e["disposition"] == "qualification_needed" and e["trials"][0]["result"] == "FAIL"
    with pytest.raises(L.LearningError, match="records result FAIL, not PASS"):
        L.adopt(repo, "sdk-3.10.6", claims=["unity_import"], evidence_level="exported", why="x")
    assert L.upgrade_problems(repo, "vrchat_sdk", "3.10.6")


@pytest.mark.parametrize("break_it, needle", [
    (lambda repo, rel: (repo / rel).unlink(), "evidence file missing"),
    (lambda repo, rel: (repo / rel).write_text((repo / rel).read_text("utf-8").replace('"PASS"', '"PASS" '), "utf-8"), "changed since it was recorded"),
    (lambda repo, rel: (repo / "builds/_qualification/sdk/readback.json").unlink(), "cites an artifact that is not present"),
    (lambda repo, rel: (repo / "builds/_qualification/sdk/readback.json").write_text("{}", "utf-8"), "cites an artifact that changed since the run"),
    (lambda repo, rel: (repo / "config/factory.toml").write_text('[blender]\nrequired_version = "4.6.0"\n[mcp]\nvendor_dir = "vendor/blender-mcp/1.8.7"\n', "utf-8"), "is stale: it ran against blender 4.5.12"),
])
def test_missing_changed_or_stale_evidence_stops_authorizing(tmp_path, break_it, needle):
    repo, rel = _adopted(tmp_path)
    assert L.upgrade_problems(repo, "vrchat_sdk", "3.10.6") == []
    break_it(repo, rel)
    assert any(needle in p for p in L.adoption_problems(repo, _entry(repo))), L.adoption_problems(repo, _entry(repo))
    assert L.upgrade_problems(repo, "vrchat_sdk", "3.10.6") and L.launch_refusals(repo, {"vrchat_sdk": "3.10.6"})


def test_unrelated_evidence_does_not_authorize(tmp_path):
    repo, rel = _adopted(tmp_path)
    t = L.load(repo)
    other = {**SDK_ENTRY, "id": "sdk-3.10.7", "proposed": {"vrchat_sdk": "3.10.7"}, "disposition": "adopted_with_evidence", "evidence_level": "exported", "claims": ["unity_import"],
             "evidence": [dict(_entry(repo)["evidence"][0])]}                                                  # another entry pointing at this entry's receipt
    assert any("a receipt for another entry (sdk-3.10.6)" in p for p in L.adoption_problems(repo, other))
    e = _entry(repo)
    assert any("claim 'cloud_generation' is not covered" in p for p in L.adoption_problems(repo, {**e, "claims": ["unity_import", "cloud_generation"]}))      # the receipt exercised an import, nothing in the cloud
    t["entries"][0]["proposed"] = {"vrchat_sdk": "3.10.8"}                                                      # the entry now proposes a version its receipt never tested
    (repo / L.TABLE).write_text(json.dumps(t), "utf-8")
    assert L.upgrade_problems(repo, "vrchat_sdk", "3.10.8") and L.upgrade_problems(repo, "vrchat_sdk", "3.10.6")


def test_a_withdrawn_receipt_is_kept_and_supports_nothing(tmp_path):
    repo = _repo(tmp_path, [], [], entries=[SDK_ENTRY])
    _trial(repo, result="FAIL", artifact="builds/_qualification/sdk/first.json")
    t = L.load(repo)
    t["entries"][0]["evidence"][0]["withdrawn"] = "recording error"
    t["entries"][0]["trials"][0]["withdrawn"] = "recording error"
    t["entries"][0].pop("failed_qualification")
    t["entries"][0].pop("decided_on")
    (repo / L.TABLE).write_text(json.dumps(t), "utf-8")
    assert L.evidence_state(repo, _entry(repo)) == {"receipts": [], "problems": [], "level": -1, "claims": {}}
    with pytest.raises(L.LearningError):
        L.adopt(repo, "sdk-3.10.6", claims=["unity_import"], evidence_level="exported", why="x")              # nothing left that supports it
    _trial(repo)
    L.adopt(repo, "sdk-3.10.6", claims=["unity_import"], evidence_level="exported", why="qualified")
    assert len(_entry(repo)["evidence"]) == 2 and (repo / _entry(repo)["evidence"][0]["path"]).is_file()      # the withdrawn receipt is still on file


# --------------------------------------------------------------------------- retrieval on the real records
def test_a_new_job_retrieves_the_retained_parts_the_proven_methods_and_what_was_already_rejected():
    """On the real records: the retrieval a plan opening prints names the candidate's parts with their states, the audited methods, and the software dispositions."""
    repo = Path(__file__).resolve().parents[3]
    table = L.load(repo)
    assert L.problems(table) == []
    r = L.retrieve(repo, "lord-z", source_sha256="3e7f156e05c2e95ad836bf7bdbd0b84e2a489b8bb0c8cd7ecaa191552653b22d", regions=("hands-digits",), text="hand finger weights")
    assert "weight_rows" in r["audited_methods"] and "weight_confine" in r["audited_methods"]
    assert {e["id"] for e in r["qualifications"]} >= {"vrchat-sdk-3.10.6-assessment", "meshy-texture-model-2026-11-03"}
    mcp = next(e for e in table["entries"] if e["id"] == "mcp-for-blender-controlled-upgrade")
    assert mcp["claims"] == ["mocked_boundaries", "import_existing_asset", "receipt_reuse"] and mcp["proposed"] == {}                       # the capability is adopted; the upstream package is not
    where = "adopted" if not L.adoption_problems(repo, mcp) else "unsupported"                                # the run artifacts live in the local builds tree: absent there, the adoption is shown as unsupported
    assert "mcp-for-blender-controlled-upgrade" in {e["id"] for e in r[where]}
    assert L.upgrade_problems(repo, "blender_mcp", "2.2.7") and L.upgrade_problems(repo, "vrchat_sdk", "3.10.6") and L.upgrade_problems(repo, "unity", "6000.0.23f1")
    assert L.launch_refusals(repo, L.baseline(repo)) == []
    if r["candidate"]:                                                                                          # the builds tree is local; where it is present the parts are retrieved too
        ids = {p["id"] for p in r["retained_parts"]}
        assert {"hand_left", "hand_right", "head_face", "cuffs", "trousers"} <= ids and "hand_left" in r["relevant_parts"]
        text = L.brief(repo, "lord-z", source_sha256="3e7f156e05c2e95ad836bf7bdbd0b84e2a489b8bb0c8cd7ecaa191552653b22d", regions=("hands-digits",), text="hand finger weights")
        assert "RETAINED PARTS" in text and "protected" in text and "awaiting a bounded qualification" in text and "ADVISORY" in text and "ENFORCED at launch" in text


def test_the_current_candidate_is_the_newest_successor_in_the_recorded_chain_never_the_first_file_name(tmp_path):
    """record_not_live: z3z and z4a share one blend (z4a changed only the Unity side) and the mission ledger stopped on z4a, so the session brief described z3z while the open plan was on z4c."""
    ship = tmp_path / "avatar-projects/p/ship"
    ship.mkdir(parents=True)
    chain = [("z3z", "a" * 64, None), ("z4a", "a" * 64, "z3z"), ("z4b", "b" * 64, "z4a"), ("z4c", "c" * 64, "z4b"), ("z4d", "d" * 64, "z4c")]
    for tag, sha, prev in chain:
        (ship / ("SHIP-CANDIDATE-%s.json" % tag)).write_text(json.dumps({"current_sha256": sha, "succeeds": {"tag": prev} if prev else None}), "utf-8")
    assert L._candidate_tag(tmp_path, "p", "a" * 64) == "z4a" and L._candidate_tag(tmp_path, "p", "c" * 64) == "z4c" and L._candidate_tag(tmp_path, "p", "e" * 64) is None
    assert L.newest_successor(tmp_path, "p", "z4c") == ("z4d", ["z4d"]) and L.newest_successor(tmp_path, "p", "z4d") == ("z4d", [])
    (ship / "SHIP-CANDIDATE-z4e.json").write_text(json.dumps({"current_sha256": "e" * 64, "succeeds": {"tag": "z4c"}}), "utf-8")      # two recorded successors of z4c: a fork is not guessed through
    assert L.newest_successor(tmp_path, "p", "z4c") == ("z4c", [])
    assert L.current_candidate(tmp_path, "p") is None                                                           # no open plan: nothing is invented


def test_a_rejected_successor_is_history_and_does_not_fork_or_carry_the_succession(tmp_path):
    """record_not_live: a successor imported for verification and then rejected still has its pointer; the next retained successor of the same parent must not read as a fork, and the rejected one is never the current candidate."""
    ship = tmp_path / "avatar-projects/p/ship"
    ship.mkdir(parents=True)
    for tag, sha, prev, extra in [("z4f", "f" * 64, None, {}), ("z4g", "0" * 64, "z4f", {"lead_disposition": {"state": L.NOT_RETAINED, "reason": "new visible defect"}}), ("z4h", "1" * 64, "z4f", {})]:
        (ship / ("SHIP-CANDIDATE-%s.json" % tag)).write_text(json.dumps({"current_sha256": sha, "succeeds": {"tag": prev} if prev else None, **extra}), "utf-8")
    assert L.newest_successor(tmp_path, "p", "z4f") == ("z4h", ["z4h"])
    (ship / "SHIP-CANDIDATE-z4h.json").unlink()
    assert L.newest_successor(tmp_path, "p", "z4f") == ("z4f", [])                                              # only the rejected one exists: the parent stays the newest retained candidate
    assert L._candidate_tag(tmp_path, "p", "0" * 64) == "z4g"                                                   # its identity is still resolvable (evidence stays addressable)
