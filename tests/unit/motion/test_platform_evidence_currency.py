"""Platform evidence goes stale on a promotion, and it looks like a bug
in the avatar rather than a bug in the bookkeeping.

WHAT HAPPENED. The Wave-3 anatomy was promoted, `master` evidence was
re-measured, and the motion certificate then refused with nine FAIL
cells across both body conventions -- reading, in the certificate's own
output, `achieved=0.26731 required=0.35476`. 0.26731 is 431.084mm over
eye height: the arm BEFORE the correction. The promoted arm is 572.115mm
and measures 0.35476, which passes.

The avatar was never wrong. `builds/_avatar/<id>/motion/evidence/` holds
one directory per ARTIFACT -- master, Windows, Android -- and promotion
refreshes none of them. `--platform pc` reads `Windows`, which still
held the pre-correction sweep, so the matrix scored a geometry that no
longer exists and reported it as a reach failure.

That is the expensive kind of wrong: it does not look like stale
bookkeeping, it looks like the arm you just authored does not reach.
Two independent instruments appeared to disagree -- `reachcheck` said
0.0mm deficit, `ik_matrix` said nine failures -- when in fact they were
being handed different avatars.

This test asks the one question that catches it: does every artifact's
arm evidence describe the generation the master pointer currently names.

It cannot run without the build tree, which is gitignored, so it skips
in a fresh checkout rather than inventing an answer.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
POINTER = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
           / "CURRENT-PC-MASTER.json")
EVIDENCE = (REPO_ROOT / "builds" / "_avatar" / "lord-zyvrax"
            / "motion" / "evidence")

#: Artifacts whose evidence is measured from the PC master itself. The
#: Android derivative is deliberately excluded: its geometry is the
#: reduced Quest mesh, so its arm facts SHOULD differ from the master's
#: and equality would be the defect.
MASTER_DERIVED = ("master", "Windows")


def _skip_without_build_tree():
    if not POINTER.is_file():
        pytest.skip("builds/ is gitignored and absent from this checkout")


def _master_chain_mm() -> float:
    blend = json.loads(POINTER.read_text(encoding="utf-8"))["current"]
    summary = (EVIDENCE / "master" / "arm_sweep_summary.json")
    if not summary.is_file():
        pytest.skip(f"no master arm evidence yet for {blend}")
    return float(json.loads(summary.read_text(encoding="utf-8"))
                 ["facts"]["arms"]["chain_mm"])


@pytest.mark.parametrize("artifact", MASTER_DERIVED)
def test_master_derived_evidence_matches_the_promoted_arm(artifact):
    """THE CHECK THAT WOULD HAVE SAVED THE INVESTIGATION.

    An artifact measured from the master must describe the master. When
    it does not, the certificate does not say "this evidence is old" --
    it says the arm fails to reach, which sends somebody looking at the
    geometry.
    """
    _skip_without_build_tree()
    expected = _master_chain_mm()
    summary = EVIDENCE / artifact / "arm_sweep_summary.json"
    if not summary.is_file():
        pytest.skip(f"artifact {artifact} has no arm evidence")
    got = float(json.loads(summary.read_text(encoding="utf-8"))
                ["facts"]["arms"]["chain_mm"])
    assert got == pytest.approx(expected, abs=0.001), (
        f"{artifact} evidence describes a {got}mm arm chain while the "
        f"promoted master is {expected}mm. Re-measure it: "
        f"python tools/lb_motion.py measure lord-zyvrax "
        f"--artifact {artifact}"
    )


def test_the_android_derivative_is_not_required_to_match():
    """Stated so the exclusion above is a decision and not an oversight.

    Android carries the decimated Quest mesh. Its arm facts are expected
    to differ, and a test demanding equality would be demanding that the
    derivative stop being a derivative.
    """
    assert "Android" not in MASTER_DERIVED
