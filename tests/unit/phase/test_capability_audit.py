"""A repair method is executable only if it was AUDITED (contracts/pipeline/capability-audits.json) and mapped; an unaudited helper is an engineering task, never a silent adapter."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
METHODS = json.loads((REPO / "contracts/pipeline/repair-methods.json").read_text(encoding="utf-8"))
AUDITS = json.loads((REPO / "contracts/pipeline/capability-audits.json").read_text(encoding="utf-8"))["audits"]


def test_every_method_has_an_audit_record():
    assert set(METHODS["implemented"]) <= set(AUDITS)


def test_an_implemented_method_is_audited_and_an_unaudited_one_has_no_executor():
    for m, target in METHODS["implemented"].items():
        if target:
            assert AUDITS[m]["audited"] is True and AUDITS[m]["executor"] == target, m
        else:
            assert AUDITS[m]["audited"] is False and AUDITS[m]["disposition"].startswith("ENGINEERING_TASK_FOR_THE_LEAD"), m


def test_unaudited_candidates_say_what_is_missing():
    for m, a in AUDITS.items():
        if not a["audited"]:
            assert a["missing_before_it_is_a_repair_method"].strip()
