"""A helper that drives Blender is exempt from the registry, or proven.

`render_common.py` is the case that forced this. It renders, so the
census calls it a writer; it has no `(action, component)`, so it cannot
honestly be registered. The tempting repair was a REGISTRY entry with no
executable operation behind it -- which would have made the closed
registry stop proving anything, because an entry that dispatches nothing
is indistinguishable from an entry that dispatches the wrong thing.

So the exemption is declared in the contract and it costs four proofs.
Every test below is a NEGATIVE fixture: a helper that WOULD have slipped
through, asserted to no longer slip through. A positive-only suite
passes just as happily against a checker that believes its input.
"""
from __future__ import annotations

import json

import pytest

from factory.supervisor import census

HELPER = "blender_scripts/authoring/lord_z/render_common.py"
STAGE = "blender_scripts/authoring/lord_z/whole_character_render.py"
DISPATCHER = census.DELEGATED_DISPATCHER

CLEAN_HELPER = '''"""The shared camera rig. bpy is imported INSIDE each function."""
from __future__ import annotations

from pathlib import Path

BOARD_RESOLUTION = (900, 900)


def render_to(path, camera):
    import bpy
    bpy.context.scene.camera = camera
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.render.render(write_still=True)
'''

CLEAN_STAGE = '''"""A registered stage."""
from blender_scripts.authoring.lord_z import render_common


def run(job):
    return render_common.render_to(job["out"], job["cam"])
'''


def _repo(tmp_path, *, helper=CLEAN_HELPER, stage=CLEAN_STAGE,
          declared=(HELPER,), extra=None):
    """A throwaway tree with exactly the files a check can see."""
    files = {HELPER: helper, STAGE: stage}
    files.update(extra or {})
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    contract = tmp_path / "contracts" / "pipeline" / "blend-write-paths.json"
    contract.parent.mkdir(parents=True, exist_ok=True)
    contract.write_text(json.dumps({
        "schema": "af-blend-write-paths/1",
        "delegated_dispatch": {
            "leased_helpers": [{"path": p, "why": "test"} for p in declared]},
    }), encoding="utf-8")
    return sorted(files)


def _run(tmp_path, tracked, *, registered=(STAGE,)):
    return census.leased_helpers(tmp_path, tracked=tracked,
                                 registered=set(registered))


# --- the shape of the exemption ------------------------------------------

def test_a_clean_helper_is_exempt(tmp_path):
    tracked = _repo(tmp_path)
    report = _run(tmp_path, tracked)
    assert report["problems"] == [], report["problems"]
    assert report["helpers"][0]["exempt"] is True
    assert set(report["helpers"][0]["checks"]) == set(
        census.LEASED_HELPER_CHECKS)


def test_an_undeclared_helper_gets_no_exemption(tmp_path):
    """Silence is not a declaration."""
    tracked = _repo(tmp_path, declared=())
    report = _run(tmp_path, tracked)
    assert report["declared"] == []
    assert report["helpers"] == []


def test_a_helper_that_is_also_registered_is_refused(tmp_path):
    """It is a stage or a helper. Both is how a fake action gets in."""
    tracked = _repo(tmp_path)
    report = _run(tmp_path, tracked, registered=(STAGE, HELPER))
    assert any("one or the other" in p for p in report["problems"])


def test_a_declared_path_that_is_not_a_tracked_file_is_refused(tmp_path):
    tracked = _repo(tmp_path, declared=(HELPER, "blender_scripts/ghost.py"))
    report = _run(tmp_path, tracked)
    assert any("ghost.py" in p and "not a tracked file" in p
               for p in report["problems"])


# --- check 1: reachable only through registered stages -------------------

def test_a_helper_imported_by_an_unregistered_module_is_refused(tmp_path):
    stranger = "blender_scripts/authoring/lord_z/stranger.py"
    tracked = _repo(tmp_path, extra={
        stranger: "from blender_scripts.authoring.lord_z import render_common\n"})
    report = _run(tmp_path, tracked)
    assert any(stranger in p for p in report["problems"])
    assert report["helpers"][0]["checks"][
        "reachable_only_through_registered_stages"] is False


def test_a_helper_imported_by_the_dispatcher_itself_is_refused(tmp_path):
    """The dispatcher is not a stage. It really did import this one."""
    tracked = _repo(tmp_path, extra={
        DISPATCHER: "from blender_scripts.authoring.lord_z import "
                    "render_common  # noqa: F401\n"})
    report = _run(tmp_path, tracked)
    assert any(DISPATCHER in p for p in report["problems"])


def test_a_submodule_import_form_is_seen_too(tmp_path):
    """`import blender_scripts.authoring.lord_z.render_common` counts."""
    stranger = "blender_scripts/authoring/lord_z/stranger.py"
    tracked = _repo(tmp_path, extra={
        stranger: "import blender_scripts.authoring.lord_z.render_common\n"})
    report = _run(tmp_path, tracked)
    assert any(stranger in p for p in report["problems"])


def test_one_helper_may_import_another(tmp_path):
    second = "blender_scripts/authoring/lord_z/board_common.py"
    tracked = _repo(
        tmp_path, declared=(HELPER, second),
        extra={second: "from blender_scripts.authoring.lord_z import "
                       "render_common\n\n\ndef box():\n    import bpy\n"
                       "    bpy.ops.object.select_all()\n"})
    report = _run(tmp_path, tracked)
    assert report["problems"] == [], report["problems"]


# --- check 2: no standalone entrypoint -----------------------------------

def test_a_helper_with_a_main_guard_is_refused(tmp_path):
    tracked = _repo(tmp_path, helper=CLEAN_HELPER + '''

if __name__ == "__main__":
    render_to("x.png", None)
''')
    report = _run(tmp_path, tracked)
    assert any("standalone entrypoint" in p for p in report["problems"])


def test_a_helper_that_parses_argv_is_refused(tmp_path):
    tracked = _repo(tmp_path, helper=CLEAN_HELPER + '''

def cli():
    import argparse
    return argparse.ArgumentParser().parse_args()
''')
    report = _run(tmp_path, tracked)
    assert any("argparse" in p for p in report["problems"])


# --- check 3: cannot open or save a blend --------------------------------

@pytest.mark.parametrize("api", ["bpy.ops.wm.save_as_mainfile(filepath=p)",
                                 "bpy.ops.wm.open_mainfile(filepath=p)",
                                 "bpy.ops.export_scene.fbx(filepath=p)",
                                 "bpy.ops.wm.append(filepath=p)"])
def test_a_helper_that_touches_a_blend_file_is_refused(tmp_path, api):
    """A helper that can open a file can replace the session its caller
    leased, which is worse than an unregistered writer, not better."""
    tracked = _repo(tmp_path, helper=CLEAN_HELPER + f'''

def persist(p):
    import bpy
    {api}
''')
    report = _run(tmp_path, tracked)
    assert any("may not open or save" in p for p in report["problems"])
    assert report["helpers"][0]["checks"][
        "cannot_open_or_save_a_blend"] is False


# --- check 4: no Blender work at import time -----------------------------

def test_a_helper_that_imports_bpy_at_module_scope_is_refused(tmp_path):
    """Import happens before any lease is proven."""
    tracked = _repo(tmp_path, helper="import bpy\n\n\ndef f():\n"
                                     "    bpy.ops.render.render()\n")
    report = _run(tmp_path, tracked)
    assert any("module-scope Blender import" in p for p in report["problems"])
    assert report["helpers"][0]["checks"][
        "blender_work_runs_under_the_writer_lease"] is False


def test_a_helper_that_calls_bpy_at_import_time_is_refused(tmp_path):
    """A deferred import does not help if the CALL is at module scope.

    Nothing here touches a .blend, so only check 4 can catch it.
    """
    tracked = _repo(tmp_path, helper=CLEAN_HELPER +
                    "\n\ndef _bpy():\n    import bpy\n    return bpy\n"
                    "\n\nbpy = _bpy()\n"
                    "bpy.ops.object.select_all(action=\'DESELECT\')\n")
    report = _run(tmp_path, tracked)
    assert any("import time" in p for p in report["problems"])
    assert report["helpers"][0]["checks"][
        "cannot_open_or_save_a_blend"] is True


# --- the live tree -------------------------------------------------------

def test_the_live_render_common_is_declared_and_passes_every_check():
    # Quarantined modules are unreachable by declaration and checked to
    # be so, so their imports cannot make a helper reachable. Passing
    # them here is what `delegated_dispatch` does.
    report = census.leased_helpers(
        ".", ignore_importers=census.declared_quarantined("."))
    assert HELPER in report["declared"]
    row = next(h for h in report["helpers"] if h["path"] == HELPER)
    assert row["checks"] == {c: True for c in census.LEASED_HELPER_CHECKS}
    assert row["exempt"] is True
    assert report["problems"] == [], report["problems"]


def test_the_live_dispatcher_does_not_import_the_helper():
    """It did, unused, and that dead import was the one failing check."""
    text = (census.Path(".") / census.DELEGATED_DISPATCHER).read_text("utf-8")
    assert "import render_common" not in text


def test_the_exemption_does_not_silence_an_unregistered_real_writer():
    """The helper is exempt. Nothing else became exempt with it."""
    report = census.delegated_dispatch(".")
    assert report["problems"] == [], report["problems"]
    assert HELPER not in report["covered"]
    assert HELPER not in report["uncovered"]
    assert report["leased_helpers"]["problems"] == []


# --- quarantine ---------------------------------------------------------

def test_a_quarantined_module_is_neither_covered_nor_a_finding():
    report = census.delegated_dispatch(".")
    assert report["problems"] == [], report["problems"]
    assert "blender_scripts/authoring/lord_z/head_refit.py" in         report["quarantined"]
    for path in report["quarantined"]:
        assert path not in report["covered"]
        assert path not in report["uncovered"]


def test_a_quarantined_module_imported_by_a_REACHABLE_module_is_refused(
        tmp_path):
    """Quarantine that only lives in a comment is not quarantine."""
    import json

    stage = "blender_scripts/authoring/lord_z/whole_character_render.py"
    quarantined = "blender_scripts/authoring/lord_z/head_refit.py"
    for rel, text in (
            (stage, "from blender_scripts.authoring.lord_z import "
                    "head_refit\n"),
            (quarantined, "VALUE = 1\n")):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    contract = tmp_path / "contracts" / "pipeline" / "blend-write-paths.json"
    contract.parent.mkdir(parents=True, exist_ok=True)
    contract.write_text(json.dumps({
        "delegated_dispatch": {"quarantined": [{"path": quarantined}]}}),
        encoding="utf-8")

    kept, problems = census.quarantine_problems(
        tmp_path, [stage, quarantined], registered={stage},
        reachable=[stage])
    assert any(stage in p and "comment" in p for p in problems)


def test_a_quarantined_module_NOT_imported_by_anything_reachable_is_clean(
        tmp_path):
    import json

    stage = "blender_scripts/authoring/lord_z/whole_character_render.py"
    quarantined = "blender_scripts/authoring/lord_z/head_refit.py"
    for rel, text in ((stage, "VALUE = 1\n"),
                      (quarantined, "VALUE = 2\n")):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    contract = tmp_path / "contracts" / "pipeline" / "blend-write-paths.json"
    contract.parent.mkdir(parents=True, exist_ok=True)
    contract.write_text(json.dumps({
        "delegated_dispatch": {"quarantined": [{"path": quarantined}]}}),
        encoding="utf-8")

    kept, problems = census.quarantine_problems(
        tmp_path, [stage, quarantined], registered={stage},
        reachable=[stage])
    assert quarantined in kept and problems == []


def test_a_quarantined_module_that_is_also_registered_is_refused():
    quarantined = "blender_scripts/authoring/lord_z/head_refit.py"
    _kept, problems = census.quarantine_problems(
        ".", [quarantined], registered={quarantined}, reachable=[])
    assert any("unreachable" in p for p in problems)


def test_a_quarantined_path_that_is_not_tracked_is_refused():
    _kept, problems = census.quarantine_problems(
        ".", [], registered=set(), reachable=[])
    assert any("not a tracked file" in p for p in problems)
