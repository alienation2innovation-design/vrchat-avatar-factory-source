"""What this lane may not do, checked rather than promised.

No live call. No vendor name. No procedural carrier. No edit to a
frozen file. These are the wave's hard rules, and a rule nobody
measures is a rule that quietly stops holding.
"""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

import pytest

import afgen_textured_support as support

TR = support.TR

MODULE = Path(TR.__file__).resolve()
SOURCE = MODULE.read_text(encoding="utf-8")

#: The two frozen, forbidden, hash-bound inputs this lane imports. The
#: digests are the manifest's `input_artifact_hashes` for this task.
FROZEN_INPUTS = {
    "blender_scripts/authoring/afgen_candidate_render.py":
        "9b5e5350e07dbfe64a8524c91e8f82f3f2a692ebf18e431ad181c7fef2a9f765",
    "blender_scripts/authoring/afgen_review_board.py":
        "b18c469b557637c0074408759b0f3ded88420d60298f12c2c7e6b043329981a2",
    "factory/rc1g/data/pose_cameras.json":
        "c363f92b05fd67ac9256f92ac3b91a1026c1b68173d5d3143f5282d3a8d345a2",
}


@pytest.mark.parametrize("relative,digest", sorted(FROZEN_INPUTS.items()))
def test_the_frozen_inputs_are_bit_identical(relative, digest):
    """This lane imports them. It does not fork or edit them."""
    payload = (support.REPO_ROOT / relative).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == digest


def test_the_module_opens_no_socket():
    """There is no HTTP client here and no provider is imported."""
    for banned in ("import requests", "import httpx", "import socket",
                   "urllib.request", "http.client", "urlopen",
                   "aiohttp"):
        assert banned not in SOURCE


def test_no_vendor_is_named_anywhere_in_the_module():
    """A provider's name does not belong in a renderer.

    `luma` is deliberately NOT on this list: it is the imaging term
    this module uses correctly when explaining why the silhouette comes
    from alpha, and banning it would be a name collision rather than a
    rule.
    """
    lowered = SOURCE.lower()
    for vendor in ("meshy", "hunyuan", "tripo", "trellis", "rodin",
                   "csm.ai"):
        assert vendor not in lowered


#: Substring scanning is the wrong instrument for these two rules.
#: This module NAMES what it did not do -- "no mesh was routed through
#: feline_head2", "reference pixels have one door,
#: reference.build_pack()" -- and a text scan finds the disclaimer and
#: reports the very thing the disclaimer promises did not happen. So
#: what is checked is the CALL GRAPH: what this module actually calls
#: and actually imports.


def _dotted(node) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _called_names(text: str) -> set:
    return {_dotted(node.func) for node in ast.walk(ast.parse(text))
            if isinstance(node, ast.Call)}


def _imported_modules(text: str) -> set:
    modules = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            modules.add(base)
            modules.update(f"{base}.{alias.name}"
                           for alias in node.names)
    return modules


CALLED = _called_names(SOURCE)
IMPORTED = _imported_modules(SOURCE)


def test_no_procedural_carrier_is_on_the_render_path():
    """N4 measured that routing a candidate through the carrier
    destroys identity. That route is RETIRED."""
    assert not [name for name in CALLED
                if "feline" in name.lower()
                or "shrinkwrap" in name.lower()]
    assert not [name for name in IMPORTED
                if "builder" in name or "refcamera" in name]
    # The procedural BASELINE is still a legitimate column of its own,
    # reached through the FROZEN module, and is not a carrier for
    # anybody else's mesh.
    assert "AR.procedural_baseline" in CALLED


def test_nothing_on_the_render_path_edits_a_mesh():
    """No decimate, remesh, weld, smooth or repair, anywhere."""
    for verb in ("decimate", "remesh", "weld", "smooth", "repair",
                 "retopo", "subdivide", "triangulate"):
        assert not [name for name in CALLED if verb in name.lower()]


def test_normalize_is_never_called_on_the_render_path():
    """It refuses when its axis evidence does not decide, and a
    refusal in an unrelated resolver is not a reason nobody gets to
    look. Placement is an explicit rigid matrix instead."""
    assert not re.search(r"\bAR\.normalize\(", SOURCE)
    assert "assert_rigid" in SOURCE


def test_the_accepted_camera_file_is_read_and_never_written():
    """Reading goes through the frozen loader, which cannot write.

    The refusal itself is proved in `test_cameras.py`; what is checked
    here is that no code path in this module opens the measurement
    frame for writing or hand-rolls its own reader for it.
    """
    assert "ARB.accepted_camera_records" in CALLED
    # Every picture and every JSON this lane emits goes through the
    # namespace jail, which refuses the accepted camera path by name.
    assert "ARB.write_png" in CALLED
    assert "ARB.write_json" in CALLED
    assert "ARB.guard_write" in CALLED
    assert not re.search(r"pose_cameras[^\"']*\.write", SOURCE)
    assert not re.search(r"open\([^)]*pose_cameras", SOURCE)


def test_no_reference_pixel_is_an_input():
    """Reference art has exactly one door and this lane did not open
    it.

    The door is NAMED in the withheld-reference panel, which is the
    point of that panel, so what is checked is that it was never
    imported or called.
    """
    assert not [name for name in CALLED
                if "build_pack" in name
                or "reference_crop" in name
                or "reference_gate" in name]
    assert not [name for name in IMPORTED
                if name.endswith("reference")
                or ".reference" in name]
    # The EXCLUDED_FROM_DESIGN_TARGET image cannot be an input to
    # something that never opened the door at all.
    assert "9eac8bff" not in SOURCE


def test_the_egress_guard_refuses_a_public_host():
    """The wave's evidence that no worker made a live call.

    It is a committed artifact, not an assurance: the guard reads where
    the calling module lives and which session markers are set, so it
    refuses from a worktree without needing to be trusted.
    """
    report = TR.egress_guard()
    assert report["allowed"] is False
    assert report["refusals"]
    assert report["lane_makes_any_network_call"] is False
    assert report["task_id"] == "afgen-c1-review"
    assert report["approves"] == "NOTHING."


def test_the_egress_guard_includes_a_loopback_control():
    """A guard that refused everything would be indistinguishable from
    a guard that was simply broken."""
    checks = {entry["host"]: entry["report"]
              for entry in TR.egress_guard()["additional_checks"]}
    assert set(checks) == {"127.0.0.1", "localhost"}
    for report in checks.values():
        assert report["loopback"] is True


def test_the_lane_declares_what_it_deliberately_did_not_do():
    joined = " ".join(TR.DELIBERATELY_NOT_DONE).lower()
    for claim in ("network call", "textured beeruz", "feline_head2",
                  "retopologised", "refitted the accepted cameras",
                  "verdict", "cross-machine determinism"):
        assert claim in joined


def test_the_borrowed_names_are_declared_for_an_audit():
    """The frozen modules name what they borrow. So does this one."""
    for name in TR.BORROWED_PRIVATE_NAMES:
        module, attribute = name.rsplit(".", 1)
        target = {"afgen_candidate_render": support.AR,
                  "afgen_review_board": support.ARB}[module]
        assert hasattr(target, attribute), name
    for name in TR.REUSED_PUBLIC_NAMES:
        module, attribute = name.rsplit(".", 1)
        target = {"afgen_candidate_render": support.AR,
                  "afgen_review_board": support.ARB}[module]
        assert hasattr(target, attribute), name


def test_the_frozen_renderer_is_reused_for_the_flat_companion():
    """The flat picture is the project's existing flat picture, not a
    second implementation of one."""
    assert "ARB.render_shots(" in SOURCE
    assert "BLENDER_WORKBENCH" not in SOURCE


def test_every_write_goes_through_the_namespace_jail(tmp_path):
    with pytest.raises(support.ARB.ReviewBoardRefused):
        support.ARB.guard_write(tmp_path.parent / "escaped.png",
                                tmp_path)


def test_the_module_never_writes_a_visual_verdict():
    assert "visual_pass" in SOURCE
    assert '"PENDING"' in SOURCE
    assert "VISUAL_PASS" not in SOURCE.replace(
        "VISUAL_PASS = PENDING", "").replace(
        "TECHNICAL_PASS is not VISUAL_PASS", "")
