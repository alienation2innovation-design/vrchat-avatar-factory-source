"""AC-2.1: the S6 host writers are registered stages of the build-order gate, and an unknown host stage refuses instead of falling through as 'not a garment stage' (Astra root cause 1)."""
import json
from pathlib import Path

from factory.avatar import build_order as BO

REPO = Path(__file__).resolve().parents[3]


def test_registered_host_writers_resolve_to_garment_families_and_are_judged():
    pj = json.loads((REPO / "avatar-projects/lord-z/PROJECT.json").read_text(encoding="utf-8"))
    contract = BO.load_contract(REPO)
    assert BO.family_of_stage("s6t_run", contract) == ("trousers",)
    assert BO.family_of_stage("s6_ring", contract) == ("sash", "stole")
    assert BO.stage_problems(REPO, pj, "s6t_run")                                  # the real project: the freeze / missing side_right views are REPORTED (previously [])
    assert any("side_right" in p for p in BO.stage_problems(REPO, pj, "s6_ring")) or any("FREEZE" in p for p in BO.stage_problems(REPO, pj, "s6_ring"))


def test_an_unregistered_s6_stage_refuses_and_a_non_host_stage_is_untouched():
    pj = json.loads((REPO / "avatar-projects/lord-z/PROJECT.json").read_text(encoding="utf-8"))
    assert any("unknown host stage" in p for p in BO.stage_problems(REPO, pj, "s6_new_writer"))
    assert BO.stage_problems(REPO, pj, "s9_unrelated") == []
