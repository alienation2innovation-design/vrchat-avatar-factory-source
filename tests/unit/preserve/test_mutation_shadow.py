# tests/unit/preserve/test_mutation_shadow.py
"""The mutation harness never touches the canonical tree and proves the
shadow module is the one imported."""
import hashlib
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_shadow_mutation_fails_the_named_test_and_leaves_canonical_untouched():
    sys.path.insert(0, str(REPO_ROOT / "tools" / "af"))
    import mutation_shadow as M
    target = "factory/preserve/refusals.py"
    before = _sha(REPO_ROOT / target)
    result = M.run(repo_root=REPO_ROOT, target=target,
                   old='    if code not in CODES:', new='    if False:',
                   tests=["tests/unit/preserve/test_refusals.py::test_unknown_code_is_itself_refused"], expect="FAIL")
    assert result["ok"] is True and result["observed"] == "FAIL"
    assert result["canonical_sha256_before"] == before == _sha(REPO_ROOT / target)
    assert not Path(result["shadow"]).exists()               # deleted in finally


@pytest.mark.record_not_live
@pytest.mark.parametrize("selector,why", [
    ("tests/unit/preserve/test_refusals.py::test_no_such_test_name_exists", "a renamed or mistyped node id"),
    ("tests/unit/preserve/test_refusals.py::test_unknown_code_is_itself_refused[no-such-param]",
     "an unparametrised id for a parametrised test"),
])
def test_a_test_that_never_RAN_is_not_a_caught_mutation(selector, why):
    """NEGATIVE FIXTURE. pytest exits 4 when a node id does not resolve, and the
    harness used to map every non-zero exit to "FAIL" -- so a selector naming a
    test that does not exist reported ok=true and certified a guard nothing had
    exercised. Plan 3 Task 12's publish check hit exactly this on 2026-09-13:
    the plan named ...::test_drafts_and_unresolved_cannot_publish[DRAFT_IN_CANDIDATE]
    while the collected id is [classes0-DRAFT_IN_CANDIDATE]."""
    sys.path.insert(0, str(REPO_ROOT / "tools" / "af"))
    import mutation_shadow as M
    target = "factory/preserve/refusals.py"
    before = _sha(REPO_ROOT / target)
    with pytest.raises(RuntimeError, match="did not run"):
        M.run(repo_root=REPO_ROOT, target=target,
              old="    if code not in CODES:", new="    if False:",
              tests=[selector], expect="FAIL")
    assert _sha(REPO_ROOT / target) == before, why


def test_shadow_refuses_an_ambiguous_mutation_and_cleans_up():
    sys.path.insert(0, str(REPO_ROOT / "tools" / "af"))
    import mutation_shadow as M
    with pytest.raises(RuntimeError, match="exactly once"):
        M.run(repo_root=REPO_ROOT, target="factory/preserve/refusals.py", old="import", new="import",
              tests=["tests/unit/preserve/test_refusals.py"], expect="FAIL")
