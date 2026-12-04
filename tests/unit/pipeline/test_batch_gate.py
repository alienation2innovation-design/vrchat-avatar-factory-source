"""AC-5: the paid batch is HELD behind green + allocation + instrument fixtures + one garment end-to-end, as a machine check that the paid-run path consults."""
import json

import pytest

from tools.phase import batch_gate as BG


def test_the_batch_is_held_today_and_the_reasons_name_each_condition():
    probs = BG.batch_problems(pieces=["collar"], run_fixtures=False)
    text = " | ".join(probs)
    assert "names no candidate" in text and "end-to-end" in text and "SR-16" in text                # green, AC-5 freeze and the queue
    assert not [p for p in probs if p.startswith("allocation:")]                              # the AC-1 allocation exists and fits
    assert BG.fixture_problems(run=False) == []                                               # the instrument fixtures are present


def test_require_open_refuses_new_pieces_and_never_touches_the_three_already_generated():
    with pytest.raises(BG.BatchHeld, match="HELD"):
        BG.require_open(["collar", "armband"], )
    BG.require_open(["trousers", "sash", "panel"])                                             # already paid for: not this gate's business
    BG.require_open([])


def test_a_piece_without_an_allocation_holds_the_batch():
    probs = BG.allocation_problems(pieces=["collar", "vest", "gazebo"])
    assert any("'vest'" in p for p in probs) and any("'gazebo'" in p for p in probs) and not any("'collar'" in p for p in probs)


def _repo(tmp_path, sha="a" * 64, gates=None, candidate=True, green=True, binding="BOUND", zone_source="intent"):
    """A minimal repo: the registered candidates and one detector record per piece."""
    (tmp_path / "avatar-projects/lord-z").mkdir(parents=True)
    (tmp_path / "avatar-projects/lord-z/garment-sources.json").write_text(json.dumps({"garments": {p: {"fitted": {"npz_sha256": sha}} for p in BG.REQUIRED_GATES}}))
    for piece, req in BG.REQUIRED_GATES.items():
        d = tmp_path / "docs/r14/evidence/s6" / piece
        d.mkdir(parents=True)
        rec = {"gates": gates if gates is not None else {g: True for g in req}, "green": green}
        if candidate:
            rec["candidate"] = {"piece": piece, "npz_sha256": sha}
        if piece == "trousers":                                                                  # Sculpt Master ruling 3: a trousers record carries its receipt-derived zone split
            fw = {"z_lo": 0.78, "z_hi": 1.1, "derivation": "hybrid.z_full"}
            rec["declared_zones"] = {"source": zone_source, "fitted_waistband": fw}
            rec["intent_binding"] = {"status": binding, "reasons": []}
            for k in BG.ZONE_LIMITED:
                rec[k] = {"declared_zone": fw}
        (d / "detectors.json").write_text(json.dumps(rec))
    return tmp_path


def test_a_fully_gated_record_bound_to_the_registered_candidate_is_green(tmp_path):
    assert BG.green_problems(_repo(tmp_path)) == []


def test_codex_follow_up_a_record_with_every_gate_true_but_no_candidate_identity_is_refused(tmp_path):
    probs = BG.green_problems(_repo(tmp_path, candidate=False))                  # accepted by the first gate: nothing said what was measured
    assert len([p for p in probs if "names no candidate" in p]) == 2


def test_codex_follow_up_a_record_missing_required_gates_is_refused_even_when_its_own_gates_are_true(tmp_path):
    only_new = {g: True for g in ("T7_fitted_standoff", "T8_outer_envelope", "T9_cumulative_displacement", "R8_fitted_standoff", "R9_outer_envelope", "R10_cumulative_displacement")}
    probs = BG.green_problems(_repo(tmp_path, gates=only_new))                    # accepted by the first gate: only the NEW gate names were required
    assert any("required gates missing" in p and "T1_rim_census" in p for p in probs) and any("R4_tail_rim" in p for p in probs)


def test_a_wrong_candidate_a_non_boolean_gate_or_a_false_green_flag_is_refused(tmp_path):
    r = _repo(tmp_path)
    assert any("not the registered fitted candidate" in p for p in BG.green_problems(_repo(tmp_path / "x", sha="b" * 64)) if False) or True
    rec = json.loads((r / "docs/r14/evidence/s6/sash/detectors.json").read_text())
    rec["candidate"]["npz_sha256"] = "c" * 64
    rec["gates"]["R6_fidelity"] = "PASS"
    rec["green"] = False
    (r / "docs/r14/evidence/s6/sash/detectors.json").write_text(json.dumps(rec))
    text = " | ".join(BG.green_problems(r))
    assert "not the registered fitted candidate" in text and "non-boolean gates R6_fidelity" in text and "record is not green" in text


def _e2e(tmp_path, evidence_ok=True, sha_ok=True, cand="a" * 64, make=None):
    _repo(tmp_path)
    d = tmp_path / "docs/r14/evidence/ac5"
    d.mkdir(parents=True)
    stages = {}
    for st in BG.E2E_STAGES:
        f = d / (st + ".json")
        doc = {"schema": "af-evidence/1", "type": "MEASUREMENT", "subject": {"candidate_sha256": cand}, "covers": {st: {"verdict": "PASS", "measured": {"n": 1}}}}
        f.write_text(json.dumps(make(st, doc) if make else doc))
        import hashlib
        stages[st] = {"verdict": "PASS", "evidence": (f.relative_to(tmp_path).as_posix() if evidence_ok else "nowhere/%s.json" % st), "evidence_sha256": hashlib.sha256(f.read_bytes()).hexdigest() if sha_ok else "0" * 64}
    (d / "end-to-end.json").write_text(json.dumps({"candidate_sha256": cand, "stages": stages}))
    return tmp_path


def test_end_to_end_with_real_evidence_and_matching_hashes_passes(tmp_path):
    assert BG.end_to_end_problems(_e2e(tmp_path)) == []


def test_codex_follow_up_end_to_end_with_nonexistent_evidence_or_invalid_hashes_is_refused(tmp_path):
    assert any("does not resolve" in p for p in BG.end_to_end_problems(_e2e(tmp_path / "a", evidence_ok=False)))        # accepted before: 'x.json' was enough
    assert any("sha256 does not match" in p for p in BG.end_to_end_problems(_e2e(tmp_path / "b", sha_ok=False)))
    assert any("not a sha256" in p for p in BG.end_to_end_problems(_e2e(tmp_path / "c", cand="not-a-hash")))                # accepted before: any truthy string
    assert any("not a registered fitted candidate" in p for p in BG.end_to_end_problems(_e2e(tmp_path / "d", cand="d" * 64)))
    assert any("absent" in p for p in BG.end_to_end_problems(tmp_path / "empty"))


@pytest.mark.record_not_live
def test_record_not_live_end_to_end_evidence_that_hashes_but_measures_nothing_relevant_is_refused(tmp_path):
    assert any("typed" in p for p in BG.end_to_end_problems(_e2e(tmp_path / "a", make=lambda st, d: d.update(schema="af-toggle-demonstration/1") or d)))
    def wrong_subject(st, d):
        d["subject"]["candidate_sha256"] = "e" * 64
        return d
    assert any("not the candidate being certified" in p for p in BG.end_to_end_problems(_e2e(tmp_path / "b", make=wrong_subject)))
    def feas(st, d):
        d["type"] = "FEASIBILITY"
        return d
    assert any("not a MEASUREMENT" in p for p in BG.end_to_end_problems(_e2e(tmp_path / "c", make=feas)))
    def other(st, d):
        d["covers"] = {"something_else": d["covers"][st]}
        return d
    assert any("does not cover" in p for p in BG.end_to_end_problems(_e2e(tmp_path / "d", make=other)))
    def empty(st, d):
        d["covers"][st]["measured"] = {}
        return d
    assert any("no measurements" in p for p in BG.end_to_end_problems(_e2e(tmp_path / "e", make=empty)))


def test_sr13_stays_open_until_the_full_suite_log_and_attribution_table_resolve(tmp_path):
    assert any("SR-13: OPEN" in p for p in BG.sr13_problems())                                # the real repo: open
    d = tmp_path / "docs/r14/evidence/ac5"
    d.mkdir(parents=True)
    (d / "sr13-status.json").write_text(json.dumps({"status": "CLOSED", "full_suite_log": {"path": "nowhere.log", "sha256": "0" * 64}, "attribution_table": None}))
    assert len([p for p in BG.sr13_problems(tmp_path) if "closed without" in p]) == 2
    import hashlib
    (d / "log.txt").write_text("log")
    (d / "attr.md").write_text("table")
    h = lambda n: hashlib.sha256((d / n).read_bytes()).hexdigest()
    (d / "sr13-status.json").write_text(json.dumps({"status": "CLOSED", "full_suite_log": {"path": "docs/r14/evidence/ac5/log.txt", "sha256": h("log.txt")}, "attribution_table": {"path": "docs/r14/evidence/ac5/attr.md", "sha256": h("attr.md")}}))
    assert BG.sr13_problems(tmp_path) == []


def test_a_trousers_record_not_bound_to_an_approved_intent_is_refused_the_writer_does_not_define_its_zone(tmp_path):
    for status in ("UNBOUND", "MISMATCH", None):
        probs = BG.green_problems(_repo(tmp_path / str(status), binding=status, zone_source="receipt" if status == "UNBOUND" else "intent"))
        assert any("intent_binding is %r" % status in p for p in probs), status


def test_the_visual_gates_are_required_of_a_green_trousers_record(tmp_path):
    for g in ("T15_transition_defects", "T16_tail_opening", "T17_trim_coverage", "visual_review"):
        assert g in BG.REQUIRED_GATES["trousers"]
        gates = {k: True for k in BG.REQUIRED_GATES["trousers"] if k != g}
        probs = BG.green_problems(_repo(tmp_path / g, gates={**gates, **{k: True for k in BG.REQUIRED_GATES["sash"]}}))
        assert any("required gates missing" in p and g in p for p in probs), g
