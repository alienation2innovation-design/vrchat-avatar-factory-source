"""A freeze verdict may not be PASS over meshes it never compared.

WHY THIS EXISTS, measured rather than hypothetical. On 2026-09-04
`z11-hand-shell` added 365 vertices to `Beeruz_Body` -- the only mesh it
touched, and it had to, because a one-vertex fingertip cannot be fixed by
moving vertices. `region_freeze` pairs objects by index, records an error
row `vertex count changed 28353 -> 28718`, and `continue`s. An errored
object contributes nothing to `total_unexplained`, so the verdict was
computed over the FIVE MESHES THAT DID NOT CHANGE and came back:

    objects_compared 5, objects_skipped 1, verdict PASS

A green freeze for a candidate whose one changed mesh was never looked at.
Every future lane that adds topology would have inherited it.

The rule this file pins: MISSING EVIDENCE IS NOT ABSENCE OF A DEFECT. A
skipped object makes the verdict UNMEASURED, and the skipped names travel
with it.
"""

from __future__ import annotations

import ast
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[3]
SOURCE = REPO / "blender_scripts" / "authoring" / "motion" / "region_freeze.py"


def _verdict_block() -> str:
    """The source of the verdict computation, read without importing.

    `region_freeze` imports bpy at module scope, so this is read as text.
    """
    text = SOURCE.read_text(encoding="utf-8")
    # From the comment that records WHY, not just the code -- a fix whose
    # reason lives only in a commit message is one somebody tidies away.
    start = text.index("AN OBJECT THIS CHECK COULD NOT COMPARE")
    end = text.index("REGION_FREEZE_JSON_BEGIN")
    return text[start:end]


def test_the_module_still_parses():
    ast.parse(SOURCE.read_text(encoding="utf-8"))


def test_a_skipped_object_cannot_produce_a_pass():
    """The guard. PASS must be unreachable while anything was skipped."""
    block = _verdict_block()
    assert "UNMEASURED" in block, (
        "region_freeze can reach a verdict without accounting for objects "
        "it could not compare; a vertex-count change would read as PASS")
    assert "objects_skipped" in block, (
        "the skipped object names must travel with the verdict, or a "
        "reader cannot tell which mesh went unchecked")
    # PASS must be guarded by the skipped check, not reachable beside it.
    pass_line = next(l for l in block.splitlines() if '"PASS"' in l)
    assert pass_line.startswith("        "), (
        "the PASS branch is not nested under the skipped-object guard; it "
        f"reads {pass_line.strip()!r}")


def test_the_skip_paths_that_caused_it_are_still_the_ones_guarded():
    """If the skip reasons change, this guard must be re-derived.

    Two `continue`s produce a skipped object: an absent mesh and a
    vertex-count change. The second is the one a topology-adding lane
    trips, and it is the reason this file exists.
    """
    text = SOURCE.read_text(encoding="utf-8")
    assert "absent from the after file" in text
    assert "vertex count changed" in text


def test_the_defect_is_described_where_the_fix_lives():
    """A fix whose reason is only in a commit message is a fix that gets
    reverted by somebody tidying up."""
    block = _verdict_block()
    for token in ("z11-hand-shell", "28353", "28718"):
        assert token in block, (
            f"the measured case that produced this fix ({token}) is no "
            "longer recorded beside it")
