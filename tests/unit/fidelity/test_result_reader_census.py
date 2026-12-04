"""Every module that opens a lane result is named, with its route.

WHY A CENSUS AND NOT A CODE REVIEW. `result.json` is read directly in at
least six production modules today, and each one derives its own idea of
what the document entitles it to do. `tools/af/thumb_adoption.py` reads
it SIX times in one `evaluate()` call, with no caching and no check that
the six reads saw the same bytes -- a gate built explicitly to distrust
lane claims, trusting that the claim file is stable across its own run.
`tools/af/frontier.py:_lane_outcome` reads `outcome` and falls back to
`status`. `tools/af/ledger.py` lifts a broker `state` string and prints
it raw.

None of that is caught by any test, because there is no test that can
see "somebody added a seventh reader". So this file enumerates them.
Adding a module that opens a lane result FAILS this test until it is
declared here with a stated route -- which is a five-second edit and a
moment's thought about which route it should be using, and that moment
is the entire point.

THE REGISTER IS A LADDER, NOT A PERMIT. `ROUTES_THROUGH_THE_VALIDATOR`
is where a reader should be. `READS_RAW` is honest debt: those modules
read the document directly today and are named so the debt is countable
rather than invisible. `tests/unit/supervisor/test_blend_write_paths.py`
already makes the same distinction in its own words -- classifying a
writer is "an admission of debt, not a resolution" -- and this follows
it deliberately.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

#: Modules that consult a lane result THROUGH the shared evidence
#: validator, so their answer is the one persisted disposition rather
#: than a fresh interpretation.
ROUTES_THROUGH_THE_VALIDATOR = {
    "tools/af/broker.py": (
        "finish seals the receipt anchor after re-hashing the outputs "
        "itself; collect calls validate_evidence_binding and hash-copies "
        "the evidence durably"),
    "tools/af/wave.py": (
        "_collect_lane takes integration_ready from _lane_disposition "
        "instead of inferring it from process completion and output "
        "hashes; it also WRITES the wave run's own result.json, which is a "
        "different document"),
    "tools/af/schedule.py": (
        "verify_task asks _disposition_allows_adoption before turning a "
        "lane's own DELIVERED into ACCEPT"),
    "tools/af/thumb_adoption.py": (
        "evaluate() caps its verdict with _disposition_gate. The six "
        "uncached reads of result.json are UNCHANGED DEBT and still "
        "trust that the file is stable across the run"),
    "tools/af/qa.py": (
        "audit() records candidate_disposition as a check when the "
        "candidate filed an evidence chain, and states NOT_COVERED in the "
        "audit document when it did not"),
}

#: Honest debt. These read a lane result directly today. Each line says
#: what it does with it, so the next person can see the shape of the
#: work rather than discovering it.
READS_RAW = {
    "tools/af/laneresult.py": (
        "the canonical reader itself -- read_result/classify. It is the "
        "bottom of the stack and is where v2 dispatch lives."),
    "tools/af/frontier.py": (
        "DEBT: _lane_outcome reads `outcome` and falls back to `status`, "
        "and the blocker scan globs every builds/_agents/*/result.json. "
        "Dependency closure must go through assert_can_close_dependency."),
    "tools/af/ledger.py": (
        "DEBT: lane_row reads outcome/tests/deliverables straight out of "
        "the document, and lifts a broker `state` string it prints raw."),
    "tools/af/z36_backlog_hunks.py": (
        "writes fixture result.json variants into a scratch namespace to "
        "exercise frontier blocker counting; reads none"),
    "factory/rc1g/orbitalsensitivity.py": (
        "writes its OWN result.json as a declared output, guard-write "
        "jailed; reads no lane result"),
    "factory/rc1g/orbitalresidual.py": (
        "writes its OWN result.json as a declared output; reads no lane "
        "result"),
    "tools/af/evidenceseal.py": (
        "docstring reference only -- protects the whole builds/_agents/ "
        "evidence namespace, not this filename"),
    "tools/af/evidencebarrier.py": (
        "comment reference only, same as evidenceseal.py"),
    "factory/fidelity/dagprojection.py": (
        "prose only -- the docstring of require_frontier_authority cites "
        "the ruling that sat unread in a delivered lane's result.json"),
    "tools/af/preserve_states.py": (
        "writes Gary's states-review journal (lord-z-result.json) as its OWN "
        "declared output through factory.preserve.statesreview; reads no lane "
        "result"),
    "tools/af/preserve_template.py": (
        "names the template review's own inspect-result.json / "
        "visual-decision-result.json journals it hands to "
        "review.file_visual_request and prints for Gary's ceremony; reads no "
        "lane result"),

    # --- lanes that WRITE their own result.json as a declared output ---
    "blender_scripts/authoring/afgen_review_board.py": (
        "writes its own result.json as a declared output; reads none"),
    "blender_scripts/authoring/qa_lb2r1_compare.py": (
        "reads a REVIEW namespace's own result.json (its own prior "
        "output), not a lane evidence document"),
    "blender_scripts/authoring/qa_lb2r1_full.py": (
        "writes its own result.json as a declared output; reads none"),
    "blender_scripts/authoring/rc1g_ear_evidence.py": (
        "writes its own result.json as a declared output; reads none"),
    "blender_scripts/authoring/rc1g_render_review.py": (
        "writes its own result.json as a declared output; reads none"),

    # --- prose references only -----------------------------------------
    "blender_scripts/authoring/motion/basis_repair.py": (
        "comment only -- cites Z4's result.json as the source of a "
        "measured constant"),
    "factory/chronicle/proposal.py": (
        "docstring only"),
    "factory/generation/contracts.py": (
        "docstring only -- compares its own required-output handling to "
        "result.json's"),
    "factory/generation/providers/meshy/provider.py": (
        "docstring only"),
    "factory/rc1/cranium_control.py": (
        "comment only -- points a reader at the lane's own result.json"),
    "factory/techreg.py": (
        "comment only -- points at open_for_the_lead in a result.json"),
}

DECLARED = dict(ROUTES_THROUGH_THE_VALIDATOR)
DECLARED.update(READS_RAW)

#: Where production code lives. Tests are excluded deliberately: a test
#: that writes a fixture result.json is not a reader of live evidence,
#: and sweeping them in would bury the signal under a hundred rows.
SEARCH_ROOTS = ("tools", "factory", "blender_scripts")

_MENTION = re.compile(r"result\.json")


def _modules_mentioning_a_lane_result():
    found = {}
    for root in SEARCH_ROOTS:
        base = REPO / root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = str(path.relative_to(REPO)).replace("\\", "/")
            if "/__pycache__/" in rel:
                continue
            try:
                body = path.read_text(encoding="utf-8", errors="replace")
            except OSError:                       # pragma: no cover
                continue
            if _MENTION.search(body):
                found[rel] = body
    return found


def test_every_module_that_touches_a_lane_result_is_declared():
    """THE RATCHET. A new direct reader fails here until it says which
    route it uses -- and choosing is the point of the failure."""
    found = set(_modules_mentioning_a_lane_result())
    undeclared = sorted(found - set(DECLARED))
    assert not undeclared, (
        "these modules touch a lane result and are not in the census:\n  "
        + "\n  ".join(undeclared)
        + "\n\nAdd each to ROUTES_THROUGH_THE_VALIDATOR (it consults "
          "factory.fidelity.collectability) or to READS_RAW (it does not, "
          "yet) with one line saying what it does. Declaring is an "
          "admission of debt, not a resolution.")


def test_the_census_cannot_shrink_by_attrition():
    """The other direction. A declared module that stops mentioning a
    lane result is a real change and must be noticed, not absorbed."""
    found = set(_modules_mentioning_a_lane_result())
    vanished = sorted(set(DECLARED) - found)
    assert not vanished, (
        "these modules are declared in the census but no longer mention a "
        "lane result:\n  " + "\n  ".join(vanished)
        + "\n\nIf that is deliberate, remove the row on purpose. A census "
          "that quietly shrinks stops being a measurement.")


def test_the_broker_actually_calls_the_shared_validator():
    """A declaration is a claim. This checks the claim.

    Without it, `ROUTES_THROUGH_THE_VALIDATOR` would be a comment that a
    refactor could falsify without failing anything.
    """
    body = (REPO / "tools" / "af" / "broker.py").read_text(encoding="utf-8")
    assert "validate_evidence_binding" in body
    assert "seal_receipt_anchor" in body
    assert "read_receipt_anchor" in body


def test_no_module_decides_adoptability_from_a_raw_outcome_string():
    """A narrow, checkable form of the rule.

    `assert_adoptable` refuses anything that is not a `Disposition`, so
    the bypass would have to be a module comparing `outcome ==
    "DELIVERED"` and acting on it. This does not forbid that today --
    four modules do it and are named above -- but it pins the SET, so a
    fifth is a decision somebody makes rather than one that happens.

    MEASURED, AND IT CORRECTED ME. I expected `ledger.py` to be in this
    set and it is not: it reads `outcome` and prints it without ever
    comparing it to the literal. `z36_backlog_hunks.py` IS in it, because
    it builds fixture documents. Writing the list from memory would have
    produced a test that passed for the wrong reason.
    """
    pattern = re.compile(r'''["']DELIVERED["']''')
    offenders = sorted(
        rel for rel, body in _modules_mentioning_a_lane_result().items()
        if pattern.search(body))
    assert offenders == [
        "tools/af/frontier.py",
        "tools/af/laneresult.py",
        "tools/af/schedule.py",
        "tools/af/z36_backlog_hunks.py",
    ], (
        "the set of modules comparing against the literal 'DELIVERED' "
        "moved. Now: %r. Each one is deciding for itself what a lane "
        "result entitles it to do; the destination is "
        "factory.fidelity.collectability.assert_adoptable." % offenders)


@pytest.mark.parametrize("rel", sorted(DECLARED))
def test_every_declared_module_still_exists(rel):
    assert (REPO / rel).is_file(), (
        "%s is declared in the census and is not on disk" % rel)
