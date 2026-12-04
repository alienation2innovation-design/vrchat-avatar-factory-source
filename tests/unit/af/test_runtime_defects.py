"""Worn-session failures in the one defect store (tools/af/runtime_defects.py; factory/avatar/defect_inventory.py runtime closures).

A toy product in a temporary repository: t1 and t2 are built from the SAME source bytes (two Unity builds), t3 from other bytes and succeeds t2.  Everything goes
through the production ingest, inventory, next-action, ledger and receipt functions (factory.avatar.ledger.Ledger.load, factory.avatar.humantest.load_receipt):
  * a failure observed on t1 is open for t2 (same bytes) and carried forward to t3 (recorded successor), with its original avatar, bundle and words attached;
  * it is the Lead's non-dispatchable evidence obligation, with unknown causes and rejected methods carried;
  * a measurement, an ordinary closure, another feature's PASS, a diagnostic PASS, a FAIL, a PASS before the observation, of other bytes, another platform, a stale
    local bundle, without a receipt, with another avatar's receipt, of a predecessor or of a sibling build do not close it; a later FAIL or another bundle's PASS
    reopens it; only the latest non-diagnostic PASS of a judging feature on the avatar asked about, after the observation, closes it;
  * the runtime requirement cannot be dropped by a later open without amendment authority;
  * a later observation of the same defect amends it without losing the earlier one; an exact repeat opens nothing;
  * an observation whose bundle or source the gate receipt does not bind, or that is malformed, is refused and appends nothing; a clean one opens nothing.
Toy records only: none of this is a runtime verdict about any avatar."""
import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import defect_inventory as DI
from factory.avatar import finish as FIN
from factory.avatar import humantest as H
from factory.avatar import ledger as LG
from tools.af import runtime_defects as RD
from tools.phase import repair_cycle as RC

A, B = "a" * 64, "b" * 64
BUNDLE, OTHER_BUNDLE = "c" * 64, "d" * 64
WORDS = "the hands are wrong and the legs show through the pants"
T0 = "2026-01-01T10:00:00Z"


def _w(p, doc):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(doc if isinstance(doc, bytes) else json.dumps(doc, indent=1).encode("utf-8"))
    return p


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _cid(avatar, generation=A[:12], receipt="r1", platform="Windows"):
    rsha = hashlib.sha256(receipt.encode()).hexdigest()
    return "%s:%s:LOCAL_BUILD_TEST:%s:%s" % (avatar, platform, generation, rsha[:12]), rsha


def _receipt(repo, avatar, *, source=A, bundle=BUNDLE, receipt="r1", feature="limb_tracking", diagnostic=True, platform="Windows", receipt_avatar=None):
    """a gate receipt as the human-test store holds it (what was built and offered to be worn)"""
    cid, rsha = _cid(avatar, source[:12], receipt, platform)
    _w(H.store_dir(repo, avatar) / ("%s.json" % rsha[:12]), {"avatar_id": receipt_avatar or avatar, "candidate_id": cid, "candidate_sha256": rsha, "candidate": {"bundle_sha256": bundle},
                                                           "source": {"source_sha256": source, "generation": source[:12]}, "feature": {"name": feature, "diagnostic": diagnostic}})
    return cid, rsha


def _repo(tmp_path):
    ship = tmp_path / "avatar-projects" / "toy" / "ship"
    _w(ship / "SHIP-CANDIDATE-t1.json", {"current_sha256": A})
    _w(ship / "SHIP-CANDIDATE-t2.json", {"current_sha256": A, "succeeds": {"tag": "t1", "current_sha256": A}})
    _w(ship / "SHIP-CANDIDATE-t3.json", {"current_sha256": B, "succeeds": {"tag": "t2", "current_sha256": A}})
    _receipt(tmp_path, "toy-ship-t1")
    return tmp_path, ship


def _obs(ship, tag="t1", failures=None, when=T0, words=WORDS, source=A, **over):
    shot = _w(ship.parent / "evidence" / "shot.jpg", b"picture")
    doc = {"schema": RD.SCHEMA, "date": when[:10], "observed_utc": when, "candidate": "toy-ship-%s" % tag, "wearer": "Owner", "lineage": "toy/ship", "bundle_sha256": BUNDLE,
           "gate_candidate_id": _cid("toy-ship-%s" % tag, source[:12])[0], "gary_verbatim": [words], "screenshots": [{"path": str(shot), "sha256": _sha(shot)}],
           "failures": [{"defect_id": "toy-runtime-hands", "component": "arms_hands", "region": "wrists", "state": "reported", "words": "the hands are wrong", "symptom": "hands do not match the controllers",
                         "closing_features": ["hands", "motion", "release"], "unknown_causes": ["controller offset never recorded"],
                         "rejected_methods": ["changing the hand roll again without a measurement"], "carry_forward": ["hand design preserved"]},
                        {"defect_id": "toy-runtime-cloth", "component": "trousers", "region": "legs", "state": "visibly_demonstrated", "words": "the legs show through the pants", "symptom": "skin through cloth",
                         "closing_features": ["release"]}]
           if failures is None else failures}
    doc.update(over)
    return _w(ship / ("%s-runtime-observation.json" % tag), doc)


def _defect(repo, sha, subject, did="toy-runtime-hands"):
    inv = DI.inventory(repo, "toy", candidate_sha256=sha, runtime_subject=subject)
    return next((d for d in inv["defects"] if d["defect_id"] == did), None), inv


def _result(repo, avatar, *, result="PASS", feature="hands", diagnostic=False, utc="2026-01-02T10:00:00Z", generation=A[:12], platform="Windows", receipt="r1",
            verdict="LOCAL_TEST_CURRENT", write_receipt=True, receipt_avatar=None, row_receipt=None, built=BUNDLE):
    """one worn result as the gate records it: its receipt in the human-test store and a row in the avatar's ledger"""
    cid, rsha = _cid(avatar, generation, receipt, platform)
    if write_receipt:
        _receipt(repo, avatar, source=generation + A[12:] if generation == A[:12] else generation + B[12:], receipt=receipt, feature=feature, diagnostic=diagnostic, platform=platform, receipt_avatar=receipt_avatar)
    lp = LG.ledger_path(repo, avatar)
    doc = json.loads(lp.read_text(encoding="utf-8")) if lp.is_file() else {"schema": LG.SCHEMA, "avatar_id": avatar, "rows": []}
    doc["rows"].append({"event": "human_test_result", "sequence": len(doc["rows"]) + 1, "utc": utc, "platform": platform, "environment": "LOCAL_BUILD_TEST", "generation": generation,
                        "candidate_id": cid, "receipt_sha256": row_receipt or rsha, "human_test_feature": feature, "human_test_diagnostic": diagnostic, "human_test_result": result,
                        "local_test_verdict": verdict})
    _w(lp, doc)
    if built:
        _built(repo, avatar, built)
    return {"candidate_id": cid}


def _built(repo, avatar, bundle, utc="2026-01-01T08:00:00Z"):
    """the avatar's passing Build & Test report: what the gate's resolver says would be worn now"""
    _w(repo / "builds" / "_avatar" / avatar / "test-report.json", {"result": "PASS", "generated_utc": utc, "bundle": {"path": "nowhere.vrca", "sha256": bundle, "bytes": 1}})


def _close(repo, sha, runtime_result=None):
    ev = _w(repo / "evidence" / "any.json", {"measured": 1})
    c = {"evidence": [{"path": str(ev), "sha256": _sha(ev)}], "measured": {"x": 0.0}}
    if runtime_result:
        c["runtime_result"] = runtime_result
    RC.append_event({"event": "closure", "defect_id": "toy-runtime-hands", "product": "toy", "lineage": "toy/ship", "component": "arms_hands", "candidate_sha256": sha, "closure": c}, repo)


def _state(repo, subject="toy-ship-t2", sha=A):
    d, _ = _defect(repo, sha, subject)
    return d["status"], " | ".join(d["ignored"])


def test_an_observed_failure_is_open_for_a_same_bytes_build_and_carried_to_a_recorded_successor(tmp_path):
    repo, ship = _repo(tmp_path)
    out = RD.ingest(repo, _obs(ship))
    assert len(out["opened"]) == 2 and out["defect_ids"] == ["toy-runtime-hands", "toy-runtime-cloth"]
    d, _ = _defect(repo, A, "toy-ship-t2")                                # another Unity build of the same bytes
    assert d["status"] == "unattempted" and d["runtime"]["observed_on"]["avatar_id"] == "toy-ship-t1" and d["runtime"]["observed_on"]["bundle_sha256"] == BUNDLE
    assert d["runtime"]["cause"] == "UNKNOWN" and "the hands are wrong" in d["authority"]["citation"] and d["runtime"]["observed_on"]["observed_utc"] == T0
    d3, _ = _defect(repo, B, "toy-ship-t3")                               # other bytes, recorded successor
    assert d3["carried_forward_required"] is True and d3["status"] != "closed" and d3["runtime"]["observed_on"]["avatar_id"] == "toy-ship-t1"
    cloth, _ = _defect(repo, A, "toy-ship-t2", "toy-runtime-cloth")
    assert cloth["candidate_views"] and not d["candidate_views"]         # only a visibly demonstrated failure carries the pictures as views


def test_the_next_action_is_the_leads_evidence_obligation_and_is_never_dispatchable(tmp_path):
    repo, ship = _repo(tmp_path)
    RD.ingest(repo, _obs(ship))
    d, inv = _defect(repo, A, "toy-ship-t2")
    a = FIN._next_action(d, inv["defects"])
    assert a["action"] == "OBTAIN_RUNTIME_EVIDENCE" and a["dispatchable"] is False and "execution_command" not in a
    assert a["unknown_causes"] == ["controller offset never recorded"] and a["rejected_methods"] and a["carry_forward"] == ["hand design preserved"]
    assert a["observed_on"]["avatar_id"] == "toy-ship-t1" and "never a declaration" in a["closes_only_with"]


def test_measurements_and_a_closure_without_a_worn_result_never_close_a_runtime_defect(tmp_path):
    repo, ship = _repo(tmp_path)
    RD.ingest(repo, _obs(ship))
    RC.append_event({"event": "measure", "defect_id": "toy-runtime-hands", "product": "toy", "lineage": "toy/ship", "component": "arms_hands", "candidate_sha256": A, "measured": {"hand_roll_deg": 0.0}}, repo)
    st, why = _state(repo)
    assert st != "closed" and "does not close or satisfy a runtime defect" in why
    _close(repo, A)                                                       # an Editor-style closure: an evidence file and numbers, no worn result
    st, why = _state(repo)
    assert st == "open" and "closed only by a recorded worn PASS" in why
    _close(repo, A, {"candidate_id": "toy-ship-t2:Windows:LOCAL_BUILD_TEST:%s:feedfacecafe" % A[:12]})   # names a result that was never recorded
    st, why = _state(repo)
    assert st == "open" and "no gate receipt exists" in why


@pytest.mark.parametrize("case, kw, words", [
    ("another_feature", {"feature": "floor"}, "no worn result of a feature that judges this defect"),          # an older floor-only PASS
    ("diagnostic_scope", {"feature": "limb_tracking", "diagnostic": True}, "no worn result of a feature that judges this defect"),
    ("a_fail", {"result": "FAIL"}, "not PASS"),
    ("before_the_observation", {"utc": "2026-01-01T09:00:00Z"}, "is not later than the observation"),
    ("other_source_bytes", {"generation": B[:12]}, "other source bytes"),
    ("another_platform", {"platform": "Android"}, "the failure was observed on Windows"),
    ("local_bundle_not_current", {"verdict": "LOCAL_TEST_STALE"}, "does not prove the local bundle was the current one"),
    ("no_receipt", {"write_receipt": False, "receipt": "never-written"}, "no gate receipt exists"),
    ("receipt_of_another_avatar", {"receipt_avatar": "toy-ship-t1", "receipt": "r-foreign"}, "does not bind toy-ship-t2"),
    ("row_names_another_receipt", {"row_receipt": "9" * 64}, "does not name the gate receipt"),
    ("no_built_bundle_on_record", {"built": None}, "has no current built bundle on record"),
])
def test_a_worn_result_that_does_not_answer_the_failure_does_not_close_it(tmp_path, case, kw, words):
    """Review R1 of the first draft, as negatives through the LIVE ledger and receipt readers.  Each is one way a PASS-looking row is not an answer."""
    repo, ship = _repo(tmp_path)
    RD.ingest(repo, _obs(ship))
    _close(repo, A, _result(repo, "toy-ship-t2", **kw))
    st, why = _state(repo)
    assert st == "open" and words in why, (case, why)


def test_a_predecessors_or_a_sibling_builds_pass_is_not_inherited(tmp_path):
    repo, ship = _repo(tmp_path)
    RD.ingest(repo, _obs(ship))
    rr = _result(repo, "toy-ship-t1")                                     # the build it was observed on later passes: that is t1's result
    _close(repo, A, rr)
    st, why = _state(repo, "toy-ship-t2")
    assert st == "open" and "closed only by a recorded worn PASS of toy-ship-t2" in why
    assert _state(repo, "toy-ship-t1")[0] == "closed"                     # and it does close it for t1 itself (control)
    assert _state(repo, None)[0] == "open"                                # no built avatar named: never closed


def test_a_genuine_same_scope_pass_closes_it_and_a_later_fail_or_another_bundle_reopens_it(tmp_path):
    repo, ship = _repo(tmp_path)
    RD.ingest(repo, _obs(ship))
    good = _result(repo, "toy-ship-t2", feature="motion")
    _close(repo, A, good)
    assert _state(repo)[0] == "closed"                                    # control: current avatar, judging feature, after the observation, receipt bound
    _result(repo, "toy-ship-t2", feature="floor", result="FAIL", utc="2026-01-03T10:00:00Z", receipt="r-floor")
    assert _state(repo)[0] == "closed"                                    # a FAIL of a feature that does not judge this defect changes nothing
    _result(repo, "toy-ship-t2", feature="hands", result="FAIL", utc="2026-01-04T10:00:00Z", receipt="r2")
    st, why = _state(repo)
    assert st == "open" and "latest worn result that judges this defect is FAIL" in why      # the ledger moved on: the earlier PASS no longer answers
    _result(repo, "toy-ship-t2", feature="hands", utc="2026-01-05T10:00:00Z", receipt="r3")  # a later PASS, but of ANOTHER candidate id (another bundle under the same tag)
    st, why = _state(repo)
    assert st == "open" and "another candidate id" in why
    d3, _ = _defect(repo, B, "toy-ship-t3")
    assert d3["status"] != "closed" and d3["carried_forward_required"] is True               # the successor from other bytes is not closed by any of it


def test_r4_the_runtime_requirement_cannot_be_dropped_by_a_later_open_without_authority(tmp_path):
    """Review R4 at 1b9f0bc3: an otherwise identical later open without `requires_runtime_evidence` replaced the base, and an ordinary closure then closed the defect."""
    repo, ship = _repo(tmp_path)
    RD.ingest(repo, _obs(ship))
    rows = [json.loads(x) for x in (repo / RC.STORE).read_text(encoding="utf-8").splitlines()]
    base = next(r for r in rows if r["defect_id"] == "toy-runtime-hands")
    weaker = {k: v for k, v in base.items() if k not in ("id", "schema")}
    weaker["closure_criterion"] = {"text": base["closure_criterion"]["text"], "requires_visual_review": True}
    RC.append_event(weaker, repo)
    d, inv = _defect(repo, A, "toy-ship-t2")
    assert d["closure_criterion"].get("requires_runtime_evidence") is True and any("runtime evidence requirement was dropped" in x for x in d["ignored"])
    _close(repo, A)                                                       # the ordinary measurement closure that used to get through
    st, why = _state(repo)
    assert st == "open" and "closed only by a recorded worn PASS" in why
    assert FIN._next_action(_defect(repo, A, "toy-ship-t2")[0], inv["defects"])["action"] == "OBTAIN_RUNTIME_EVIDENCE"


def test_r3_a_later_observation_of_the_same_defect_amends_it_and_keeps_the_earlier_one(tmp_path):
    """Review R3 at 1b9f0bc3: a second ingest of the same defect was appended and then rejected by the inventory (its reference had been dropped)."""
    repo, ship = _repo(tmp_path)
    RD.ingest(repo, _obs(ship))
    _receipt(repo, "toy-ship-t2")
    later = "2026-01-06T10:00:00Z"
    out = RD.ingest(repo, _obs(ship, tag="t2", when=later, words="the hands are wrong again and the legs show through the pants",
                               failures=[{"defect_id": "toy-runtime-hands", "component": "arms_hands", "region": "wrists", "state": "reported", "words": "the hands are wrong again",
                                          "symptom": "hands still do not match the controllers", "closing_features": ["hands", "motion", "release"]}]))
    assert len(out["opened"]) == 1
    d, _ = _defect(repo, A, "toy-ship-t2")
    assert not [x for x in d["ignored"] if "amendment rejected" in x]
    assert d["runtime"]["observed_on"]["avatar_id"] == "toy-ship-t2" and d["runtime"]["observed_on"]["observed_utc"] == later            # the later failure is the live one
    assert [o["avatar_id"] for o in d["runtime"]["earlier_observations"]] == ["toy-ship-t1"] and len(d["reference_views"]) == 2          # and the earlier one is kept
    _close(repo, A, _result(repo, "toy-ship-t2", utc="2026-01-03T10:00:00Z"))                # a PASS between the two observations does not answer the later one
    st, why = _state(repo)
    assert st == "open" and "is not later than the observation" in why
    again = RD.ingest(repo, ship / "t2-runtime-observation.json")                             # the exact same record again
    assert again["opened"] == [] and again["skipped_already_opened"] == ["toy-runtime-hands"]
    doc = json.loads((ship / "t2-runtime-observation.json").read_text(encoding="utf-8")); doc["note"] = "a typo corrected"
    _w(ship / "t2-runtime-observation.json", doc)                                             # the record corrected: a new reference, the old one kept
    assert len(RD.ingest(repo, ship / "t2-runtime-observation.json")["opened"]) == 1
    d, _ = _defect(repo, A, "toy-ship-t2")
    assert len(d["reference_views"]) == 3 and not [x for x in d["ignored"] if "amendment rejected" in x]


def test_r3_a_worn_observation_does_not_rewrite_an_ordinary_defect_of_the_same_id(tmp_path):
    repo, ship = _repo(tmp_path)
    ref = _w(repo / "evidence" / "ref.png", b"ref")
    RC.append_event({"event": "open", "defect_id": "toy-runtime-hands", "product": "toy", "lineage": "toy/ship", "component": "arms_hands", "region": "wrists", "kind": "technical", "candidate_sha256": A,
                     "symptom": "an Editor finding", "owner": "Lead", "measured": {}, "hypotheses": [], "dependencies": [], "reference_views": [{"path": str(ref), "sha256": _sha(ref)}], "candidate_views": [],
                     "authority": {"scope": "s", "citation": "c"}, "closure_criterion": {"text": "ordinary"}}, repo)
    with pytest.raises(ValueError, match="is not a runtime defect"):
        RD.ingest(repo, _obs(ship))
    assert len((repo / RC.STORE).read_text(encoding="utf-8").splitlines()) == 1


@pytest.mark.parametrize("case, words", [
    ("another_builds_bundle", "not the bundle the gate receipt of that candidate id binds"),
    ("pointer_changed_later", "now names other source bytes than the worn build's receipt"),
    ("no_receipt", "no gate receipt of toy-ship-t1 exists"),
    ("no_gate_candidate", "names no gate candidate id"),
    ("receipt_without_source", "does not name the source bytes"),
])
def test_r2_an_observation_the_gate_receipt_does_not_bind_is_refused(tmp_path, case, words):
    """Review R2 at 1b9f0bc3: a 64-hex bundle and the pointer's current hash were taken on their word."""
    repo, ship = _repo(tmp_path)
    p = _obs(ship)
    doc = json.loads(p.read_text(encoding="utf-8"))
    if case == "another_builds_bundle":
        doc["bundle_sha256"] = OTHER_BUNDLE                               # a valid-looking hash of another build
        _w(p, doc)
    elif case == "pointer_changed_later":
        _w(ship / "SHIP-CANDIDATE-t1.json", {"current_sha256": B})       # the historical receipt and observation are unchanged
    elif case == "no_receipt":
        for f in H.store_dir(repo, "toy-ship-t1").glob("*.json"):
            f.unlink()
    elif case == "no_gate_candidate":
        doc.pop("gate_candidate_id"); _w(p, doc)
    elif case == "receipt_without_source":
        f = next(H.store_dir(repo, "toy-ship-t1").glob("*.json")); r = json.loads(f.read_text(encoding="utf-8")); r.pop("source"); _w(f, r)
    with pytest.raises(ValueError, match=words):
        RD.ingest(repo, p)
    assert not (repo / RC.STORE).exists()


def test_r2_a_worn_observation_with_no_completed_diagnostic_session_is_still_recorded(tmp_path):
    """Control for R2: the receipt says what was built and offered to be worn; no result row of any kind exists, and the reported failure is preserved."""
    repo, ship = _repo(tmp_path)
    assert not LG.ledger_path(repo, "toy-ship-t1").is_file()
    assert len(RD.ingest(repo, _obs(ship))["opened"]) == 2


@pytest.mark.parametrize("case, words", [
    ("schema", "not an af-runtime-observation/1"), ("no_pointer", "no gate receipt of toy-ship-t9 exists"), ("invented_quote", "not part of the wearer's recorded words"),
    ("screenshot_changed", "not the recorded bytes"), ("no_failures_list", "nothing is inferred"), ("no_bundle", "no worn bundle"), ("bad_state", "state is one of"),
    ("no_time", "needs observed_utc"), ("diagnostic_closing_feature", "closing_features must name gate features that judge it"), ("no_closing_features", "closing_features must name"),
    ("wrong_file", "not this candidate's own record"), ("not_json", "not readable JSON")])
def test_a_malformed_or_misbound_observation_is_refused_and_appends_nothing(tmp_path, case, words):
    repo, ship = _repo(tmp_path)
    p = _obs(ship)
    doc = json.loads(p.read_text(encoding="utf-8"))
    if case == "schema":
        doc["schema"] = "something/1"
    elif case == "no_pointer":
        doc["candidate"] = "toy-ship-t9"; doc["gate_candidate_id"] = _cid("toy-ship-t9")[0]
    elif case == "invented_quote":
        doc["failures"][0]["words"] = "the knees explode"
    elif case == "screenshot_changed":
        Path(doc["screenshots"][0]["path"]).write_bytes(b"another picture")
    elif case == "no_failures_list":
        doc.pop("failures")
    elif case == "no_bundle":
        doc["bundle_sha256"] = "short"
    elif case == "bad_state":
        doc["failures"][1]["state"] = "probably"
    elif case == "no_time":
        doc.pop("observed_utc")
    elif case == "diagnostic_closing_feature":
        doc["failures"][0]["closing_features"] = ["limb_tracking"]
    elif case == "no_closing_features":
        doc["failures"][0].pop("closing_features")
    if case == "no_pointer":
        p = _w(ship / "t9-runtime-observation.json", doc)               # a candidate that was never built or recorded
    elif case == "wrong_file":
        p = _w(ship / "t2-runtime-observation.json", doc)               # t1's record presented as t2's
    elif case == "not_json":
        p.write_bytes(b"{ not json")
    else:
        _w(p, doc)
    with pytest.raises(ValueError, match=words):
        RD.ingest(repo, p)
    assert not (repo / RC.STORE).exists()                                 # nothing was appended before the refusal, although the first failure is valid in most cases


def test_a_clean_observation_and_a_repeated_ingest_open_nothing(tmp_path):
    repo, ship = _repo(tmp_path)
    _receipt(repo, "toy-ship-t2")
    out = RD.ingest(repo, _obs(ship, tag="t2", failures=[]))
    assert out["opened"] == [] and not (repo / RC.STORE).exists()
    assert DI.inventory(repo, "toy", candidate_sha256=A, runtime_subject="toy-ship-t2")["present"] is False
    p = _obs(ship)
    assert len(RD.ingest(repo, p)["opened"]) == 2
    again = RD.ingest(repo, p)
    assert again["opened"] == [] and again["skipped_already_opened"] == ["toy-runtime-hands", "toy-runtime-cloth"]
    assert len((repo / RC.STORE).read_text(encoding="utf-8").splitlines()) == 2
    assert RD.ingest(repo, p, dry_run=True)["dry_run"] is True


def test_an_ordinary_defect_is_closed_and_actioned_exactly_as_before(tmp_path):
    """Control: a defect with no runtime requirement keeps the existing path (the runtime rule does not leak into it)."""
    repo, ship = _repo(tmp_path)
    RD.ingest(repo, _obs(ship))
    d, inv = _defect(repo, A, "toy-ship-t2")
    plain = dict(d, closure_criterion={"text": "an ordinary criterion"}, attempts=[], dependencies=[], ignored=[])
    a = FIN._next_action(plain, inv["defects"])
    assert a["action"] == "PREPARE_REPAIR" and "dispatchable" not in a and a["execution_command"].startswith("af-avatar finish-repair")
    assert DI.runtime_closure_problems({"closure_criterion": {"text": "ordinary"}}, {"closure": {}}, None, repo, A) == []
    base = {"closure_criterion": {"text": "x", "requires_runtime_evidence": True}, "runtime": {"observed_on": {}}}
    assert "cannot be closed from this record" in DI.runtime_closure_problems(base, {"closure": {}}, "toy-ship-t2", repo, A)[0]


def test_r1_a_rebuild_under_the_same_tag_and_source_does_not_keep_the_old_pass(tmp_path):
    """Review R1 follow-up at 1b9f0bc3: original FAIL -> a judging PASS on bundle A after it -> the avatar rebuilt as bundle B under the same tag and source, with no
    result for B.  The defect stays open for B.  Control: with bundle A still the built one, the same PASS closes it."""
    repo, ship = _repo(tmp_path)
    RD.ingest(repo, _obs(ship))
    _result(repo, "toy-ship-t2", result="FAIL", utc="2026-01-01T12:00:00Z", receipt="r-fail")
    good = _result(repo, "toy-ship-t2", utc="2026-01-02T10:00:00Z", receipt="r-pass")
    _close(repo, A, good)
    assert _state(repo)[0] == "closed"                                    # control: bundle A is what is built
    _built(repo, "toy-ship-t2", OTHER_BUNDLE, utc="2026-01-03T08:00:00Z")  # rebuilt: same tag, same source bytes, other Unity bytes
    st, why = _state(repo)
    assert st == "open" and "has been rebuilt since that result" in why and "no result exists for the current one" in why
    _built(repo, "toy-ship-t2", BUNDLE, utc="2026-01-04T08:00:00Z")       # the original bundle is the built one again
    assert _state(repo)[0] == "closed"


def _amend(repo, drop_runtime_block=False, **runtime_change):
    """append an otherwise identical later open of the hands defect with its runtime block changed (no amendment authority)"""
    rows = [json.loads(x) for x in (repo / RC.STORE).read_text(encoding="utf-8").splitlines()]
    base = [r for r in rows if r["defect_id"] == "toy-runtime-hands" and r["event"] == "open"][-1]
    ev = {k: v for k, v in base.items() if k not in ("id", "schema")}
    rt = json.loads(json.dumps(base["runtime"]))
    for k, v in runtime_change.items():
        if k == "observed_utc":
            rt["observed_on"]["observed_utc"] = v
        elif v is None:
            rt.pop(k, None)
        else:
            rt[k] = v
    ev["runtime"] = rt
    if drop_runtime_block:
        ev.pop("runtime")
    RC.append_event(ev, repo)


@pytest.mark.parametrize("case, change, words", [
    ("replaced", {"closing_features": ["floor"]}, "widened or replaced"),                       # the case reproduced in review at 882b5261
    ("widened", {"closing_features": ["hands", "motion", "release", "floor"]}, "widened or replaced"),
    ("emptied", {"closing_features": []}, "were removed"),
    ("omitted", {"closing_features": None}, "were removed"),
    ("block_dropped", {"drop_runtime_block": True}, "were removed"),
    ("observation_moved_earlier", {"observed_utc": "2025-12-01T00:00:00Z"}, "moved earlier"),
])
def test_r4_the_judging_scope_of_a_runtime_defect_cannot_be_loosened_without_authority(tmp_path, case, change, words):
    """Review R4 at 882b5261: a later otherwise-identical open kept `requires_runtime_evidence` but replaced closing_features hands / motion / release with floor; an
    exact-current-bundle floor PASS then closed the wrist defect.  Omission, widening, replacement and an earlier observation time are all loosening."""
    repo, ship = _repo(tmp_path)
    RD.ingest(repo, _obs(ship))
    _amend(repo, **change)
    d, _ = _defect(repo, A, "toy-ship-t2")
    assert d["runtime"]["closing_features"] == ["hands", "motion", "release"] and d["runtime"]["observed_on"]["observed_utc"] == T0     # the requirement in force is unchanged
    assert any("amendment rejected" in x and words in x for x in d["ignored"]), d["ignored"]
    _close(repo, A, _result(repo, "toy-ship-t2", feature="floor", utc="2026-01-02T10:00:00Z"))     # exact current bundle, receipt bound, after the observation: a floor PASS
    st, why = _state(repo)
    assert st == "open" and "no worn result of a feature that judges this defect" in why


def test_r4_narrowing_the_judging_scope_is_allowed_and_the_unchanged_scope_behaves_as_before(tmp_path):
    repo, ship = _repo(tmp_path)
    RD.ingest(repo, _obs(ship))
    _amend(repo, closing_features=["motion", "release"])                  # tighter: `hands` alone no longer answers it
    d, _ = _defect(repo, A, "toy-ship-t2")
    assert d["runtime"]["closing_features"] == ["motion", "release"] and not [x for x in d["ignored"] if "amendment rejected" in x]
    _close(repo, A, _result(repo, "toy-ship-t2", feature="hands"))
    assert _state(repo)[0] == "open"
    _close(repo, A, _result(repo, "toy-ship-t2", feature="motion", utc="2026-01-03T10:00:00Z", receipt="r-motion"))
    assert _state(repo)[0] == "closed"                                    # control: a judging PASS still closes it
    repo2, ship2 = _repo(tmp_path / "second")
    RD.ingest(repo2, _obs(ship2))
    _amend(repo2)                                                         # an identical later open: nothing loosened
    d2, _ = _defect(repo2, A, "toy-ship-t2")
    assert not [x for x in d2["ignored"] if "amendment rejected" in x]
    _close(repo2, A, _result(repo2, "toy-ship-t2", feature="floor"))
    assert _state(repo2)[0] == "open"                                     # the unchanged-scope control: a floor PASS does not close it


def test_r4_ingest_refuses_a_later_observation_that_would_widen_the_judging_scope(tmp_path):
    repo, ship = _repo(tmp_path)
    RD.ingest(repo, _obs(ship))
    _receipt(repo, "toy-ship-t2")
    wider = [{"defect_id": "toy-runtime-hands", "component": "arms_hands", "region": "wrists", "state": "reported", "words": "the hands are wrong", "symptom": "again",
              "closing_features": ["hands", "motion", "release", "floor"]}]
    before = (repo / RC.STORE).read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="widened or replaced"):
        RD.ingest(repo, _obs(ship, tag="t2", when="2026-01-06T10:00:00Z", failures=wider))
    assert (repo / RC.STORE).read_text(encoding="utf-8") == before
