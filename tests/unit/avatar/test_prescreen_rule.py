"""Part D D0: the prescreen determinism rule (per-panel verdicts keyed by render sha, majority of three on a fresh FAIL, judge_noise outside the changed region)."""
from factory.avatar import prescreen_rule as PR


def _panels(tmp_path, spec):
    out = {}
    for name, content in spec.items():
        p = tmp_path / f"{name}.png"
        p.write_bytes(content)
        out[name] = {"render": p, "image": p}
    return out


class Judge:
    def __init__(self, script):
        self.script, self.calls = script, []

    def __call__(self, names):
        self.calls.append(list(names))
        return {n: self.script(n, len([c for c in self.calls if n in c])) for n in names}


PASS = {"verdict": "PASS", "where": "", "reason": ""}


def FAIL(where):
    return {"verdict": "FAIL", "where": where, "reason": "crumple"}


def test_a_panel_whose_render_sha_was_judged_before_inherits_and_is_not_rejudged(tmp_path):
    store = {}
    a = _panels(tmp_path, {"full_front": b"A", "close_chest": b"B"})
    PR.seed_candidate_level(store, a, candidate="bakeasm", verdict="PRESCREEN_PASS")
    b = _panels(tmp_path, {"full_front": b"A", "close_chest": b"B2"})            # one panel changed
    j = Judge(lambda n, k: PASS)
    r = PR.apply_rule(b, store, j, candidate="rings")
    assert r["inherited"] == ["full_front"] and r["changed"] == ["close_chest"] and j.calls == [["close_chest"]]
    assert r["panels"]["full_front"]["source"] == "inherited" and r["verdict"] == "PRESCREEN_PASS"


def test_a_fresh_fail_is_rerun_twice_more_and_the_majority_stands(tmp_path):
    p = _panels(tmp_path, {"close_pelvis": b"X"})
    j = Judge(lambda n, k: FAIL("close_pelvis hip band") if k == 1 else PASS)     # one FAIL, then two PASS: the majority passes
    r = PR.apply_rule(p, {}, j, candidate="c")
    assert len(j.calls) == 3 and r["panels"]["close_pelvis"]["runs"] == 3 and r["panels"]["close_pelvis"]["verdict"] == "PASS" and r["verdict"] == "PRESCREEN_PASS"
    assert [x["verdict"] for x in r["panels"]["close_pelvis"]["judgements"]] == ["FAIL", "PASS", "PASS"]
    q = _panels(tmp_path, {"close_pelvis2": b"Y"})
    j2 = Judge(lambda n, k: FAIL("close_pelvis2 flat band") if k <= 2 else PASS)   # two FAILs of three stand
    r2 = PR.apply_rule(q, {}, j2, candidate="c")
    assert r2["panels"]["close_pelvis2"]["verdict"] == "FAIL" and r2["verdict"] == "PRESCREEN_FAIL" and r2["blocking"] == ["close_pelvis2"]


def test_a_fail_that_points_only_at_unchanged_panels_is_judge_noise_and_does_not_block(tmp_path):
    store = {}
    a = _panels(tmp_path, {"full_front": b"A", "close_abdomen": b"B", "close_pelvis": b"C"})
    PR.seed_candidate_level(store, {k: v for k, v in a.items() if k != "close_pelvis"}, candidate="bakeasm", verdict="PRESCREEN_PASS")
    j = Judge(lambda n, k: FAIL("the lower abdomen in close_abdomen is smoothed away"))
    r = PR.apply_rule(a, store, j, candidate="rings")
    assert r["changed"] == ["close_pelvis"] and r["panels"]["close_pelvis"]["judge_noise"] is True and r["judge_noise"] == ["close_pelvis"]
    assert r["verdict"] == "PRESCREEN_PASS" and r["panels"]["close_pelvis"]["noise_evidence"]["stated_panels"] == ["close_abdomen"]


def test_negative_control_a_real_fail_on_the_changed_panel_still_blocks(tmp_path):
    store = {}
    a = _panels(tmp_path, {"full_front": b"A", "close_pelvis": b"C"})
    PR.seed_candidate_level(store, {"full_front": a["full_front"]}, candidate="bakeasm", verdict="PRESCREEN_PASS")
    r = PR.apply_rule(a, store, Judge(lambda n, k: FAIL("close_pelvis: torn hip band")), candidate="rings")
    assert r["verdict"] == "PRESCREEN_FAIL" and r["blocking"] == ["close_pelvis"] and not r["judge_noise"]


def test_parse_panel_lines():
    got = PR.parse_panel_lines("PANEL full_front: PASS\nPANEL close_pelvis: FAIL - the hip band - crumpled\nnoise", ["full_front", "close_pelvis", "x"])
    assert got["full_front"]["verdict"] == "PASS" and got["close_pelvis"]["where"] == "the hip band" and "x" not in got
