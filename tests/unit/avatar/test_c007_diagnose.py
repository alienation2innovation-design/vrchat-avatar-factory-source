"""Diagnostic gate evaluation reports every value and permits nothing a stopped plan would not."""
import pytest

from factory.avatar import c007_diagnose as DG

ORDER = ["G4", "G2", "G3", "X2"]


def blocks(**overrides):
    base = {n: (lambda t, n=n: {"measurements": {"gate": n}, "problems": []}) for n in ORDER}
    base.update(overrides)
    return base


def red(msg):
    return lambda t: {"measurements": {"v": 1}, "problems": [msg]}


def test_every_gate_is_evaluated_after_a_red_and_the_verdict_still_names_the_first():
    seen = []

    def x2(table):
        seen.append(table["G2"]["status"])
        return {"measurements": {"ratio": 1.91}, "problems": ["ratio 1.91 > 0.5"]}
    t = DG.run_gates(ORDER, blocks(G2=red("dihedral max 148.99 > 60"), X2=x2))
    assert seen == [DG.FAIL]                                   # X2 ran, and saw that G2 had failed
    assert t["X2"]["measurements"] == {"ratio": 1.91}          # its value is reported, not hidden
    assert t["first_red"] == "G2" and t["verdict"] == "STOPPED_AT_G2" and t["launch_permitted"] is False


def test_a_later_green_never_launches_after_an_earlier_red():
    t = DG.run_gates(ORDER, blocks(G4=red("two components")))
    assert [t[n]["status"] for n in ORDER] == [DG.FAIL, DG.PASS, DG.PASS, DG.PASS]
    assert t["launch_permitted"] is False


def test_all_green_is_the_only_launch_permission():
    t = DG.run_gates(ORDER, blocks())
    assert t["verdict"] == "ALL_GREEN" and t["launch_permitted"] is True and t["first_red"] is None


def test_a_crashing_block_is_an_error_not_a_pass_and_not_skipped():
    def boom(t):
        raise RuntimeError("no measurable zone")
    t = DG.run_gates(ORDER, blocks(G3=boom))
    assert t["G3"]["status"] == DG.ERROR and "no measurable zone" in t["G3"]["problems"][0]
    assert t["X2"]["status"] == DG.PASS                        # the later gate still ran
    assert t["first_red"] == "G3" and t["launch_permitted"] is False


def test_a_substituted_input_can_fail_but_can_never_pass():
    sub = lambda t: {"measurements": {}, "problems": [], "substitute": "open edges taken from all boundary loops"}
    t = DG.run_gates(ORDER, blocks(G3=sub))
    assert t["G3"]["status"] == DG.SUBSTITUTE
    assert t["verdict"] == "NOT_ALL_GREEN_SUBSTITUTED" and t["launch_permitted"] is False
    failing = lambda t: {"measurements": {}, "problems": ["x"], "substitute": "s"}
    assert DG.run_gates(ORDER, blocks(G3=failing))["G3"]["status"] == DG.FAIL


def test_a_missing_evaluator_is_refused_rather_than_silently_skipped():
    with pytest.raises(ValueError, match="no evaluator"):
        DG.run_gates(ORDER, {k: v for k, v in blocks().items() if k != "X2"})
