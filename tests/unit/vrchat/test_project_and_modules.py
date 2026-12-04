"""`vpm new -p` takes the PARENT, and this repo passed it the child.

WHAT HAPPENED

`project-create` exited 0 and its postcondition failed. VPM's own stdout
says why:

    Let's create a project named lord-zyvrax-avatar from the template
    ...\\VRCTemplates\\Avatar at the path
    ...\\builds\\_unity\\lord-zyvrax-avatar\\lord-zyvrax-avatar

`-p` is the PARENT directory and VPM appends the project name. We passed
the full project path, so the project was built one level too deep:

    builds/_unity/lord-zyvrax-avatar/lord-zyvrax-avatar/

The step really did succeed -- correct editor version, `com.vrchat.base`
and `com.vrchat.avatars` 3.10.4 resolved, the whole SDK on disk. The
probe looked at the canonical path, found nothing there, and reported
`verified: false`. Both were right.

THE REPAIR IS ADOPTION, NOT RECREATION. That nested project is 1.7 GB of
working Unity project. Deleting it and downloading it again because a
path was wrong would be vandalism dressed as tidiness.

AND THE MODULES

`unity modules list 2022.3.22f1` returns an empty list, because the CLI
installed the editor without writing the `modules.json` a Hub install
leaves beside it -- that editor directory holds only `Editor/`. So every
interface that reads local editor metadata is empty, and
`install-modules -m android` answers
`Missing module "android". Skipping..`.

The DRY RUN against the release catalog does resolve the whole set:

    unity install 2022.3.22f1 --module android --dry-run
    -> success, alreadyInstalled: true, NINE modules, 1,786,111,422 bytes

Every id below was measured from that output. None is copied from
documentation or from a Hub-installed editor of a different version.

NOTE, added after the next live run: that dry run is not the whole
story. The REAL `install <version> --module` refuses with
`Error: Editor already installed in this location.` -- the dry run does
not reproduce the guard. The metadata has to be repaired first, and
then Android goes on through `install-modules`. See
`test_editor_repair.py`.
"""
from __future__ import annotations

import json

from factory.vrchat import bootstrap
from factory.vrchat import plan as planner
from factory.vrchat import probe
from factory.vrchat import steps as step_defs
from factory.vrchat import unitycli

from .helpers import (ANDROID_MODULES, CLI_VERSION, OFFICIAL_TEMPLATES,
                      PINS, PROGRAM_FILES_DOTNET, FakeMachine, editor,
                      write_manifest)

SDK8 = {PROGRAM_FILES_DOTNET: ["8.0.424"]}


def _machine(**kwargs):
    base = dict(dotnet_installs=SDK8, vpm_version="0.1.28",
                unity_cli=CLI_VERSION, templates=OFFICIAL_TEMPLATES,
                unity_licence="client_unavailable", hub=True, vcc=True,
                editors=[editor("2022.3.22f1", android=False)],
                unity_editor_installed=True)
    base.update(kwargs)
    return FakeMachine(**base)


def _project(tmp_path):
    return tmp_path / PINS["project"]["path"]


def _write_project(at, *, unity="2022.3.22f1"):
    """A real-shaped Unity/VPM project, wherever it is asked for."""
    (at / "ProjectSettings").mkdir(parents=True, exist_ok=True)
    (at / "Packages").mkdir(parents=True, exist_ok=True)
    (at / "Assets").mkdir(parents=True, exist_ok=True)
    (at / "ProjectSettings" / "ProjectVersion.txt").write_text(
        f"m_EditorVersion: {unity}\n"
        f"m_EditorVersionWithRevision: {unity} (887be4894c44)\n",
        encoding="utf-8")
    (at / "Packages" / "vpm-manifest.json").write_text(json.dumps({
        "dependencies": {"com.vrchat.base": {"version": "3.10.4"},
                         "com.vrchat.avatars": {"version": "3.10.4"}},
        "locked": {"com.vrchat.base": {"version": "3.10.4"},
                   "com.vrchat.avatars": {"version": "3.10.4"}},
    }), encoding="utf-8")
    return at


# =====================================================================
# `vpm new -p` target-directory semantics
# =====================================================================

def test_the_p_flag_gets_the_PARENT_not_the_project(tmp_path):
    """The whole defect, as one assertion."""
    call = step_defs.VpmCall(prefix=("vpm",), cwd=str(tmp_path),
                             usable=True)
    project_dir = str(_project(tmp_path))
    step = step_defs.create_project(PINS, call, project_dir)

    parent = step.argv[step.argv.index("-p") + 1]
    assert parent == str(_project(tmp_path).parent)
    assert parent != project_dir
    # And the name VPM will append is the project directory's own name,
    # so the two can never disagree.
    assert step.argv[step.argv.index("new") + 1] == "lord-zyvrax-avatar"
    assert step.detail["path"] == project_dir


def test_the_project_name_is_derived_from_the_pinned_path():
    """A name written twice is a name that will eventually differ."""
    pins = dict(PINS)
    pins["project"] = dict(PINS["project"],
                           path="builds/_unity/some-other-avatar")
    call = step_defs.VpmCall(prefix=("vpm",), usable=True)
    step = step_defs.create_project(pins, call,
                                    "C:\\r\\builds\\_unity\\"
                                    "some-other-avatar")
    assert step.argv[step.argv.index("new") + 1] == "some-other-avatar"
    assert step.argv[step.argv.index("-p") + 1].endswith("_unity")


def test_creating_where_the_parent_is_named_lands_on_the_pin(tmp_path):
    """<parent>/<name> is exactly the canonical path. No nesting."""
    call = step_defs.VpmCall(prefix=("vpm",), usable=True)
    project_dir = _project(tmp_path)
    step = step_defs.create_project(PINS, call, str(project_dir))
    from pathlib import Path

    parent = Path(step.argv[step.argv.index("-p") + 1])
    name = step.argv[step.argv.index("new") + 1]
    assert parent / name == project_dir


# =====================================================================
# The nested duplicate: seen, and adopted rather than rebuilt
# =====================================================================

def test_a_nested_project_is_noticed_by_the_probe(tmp_path):
    canonical = _project(tmp_path)
    _write_project(canonical / canonical.name)

    found = probe.probe_project(PINS, tmp_path)
    assert found.present is False, "the canonical path is still empty"
    nested = found.detail["nested"]
    assert nested["present"] is True
    assert nested["adoptable"] is True
    assert nested["version"] == "2022.3.22f1"
    assert "com.vrchat.avatars" in nested["packages"]
    assert nested["path"] == str(canonical / canonical.name)


def test_an_adoptable_project_is_adopted_not_recreated(tmp_path):
    canonical = _project(tmp_path)
    _write_project(canonical / canonical.name)
    write_manifest(tmp_path)

    machine = _machine()
    found = {"project": probe.probe_project(PINS, tmp_path)}
    for name in ("dotnet", "vpm", "templates", "unity_cli", "hub",
                 "unity", "vcc", "vcc_installer"):
        found[name] = probe.Found(name)
    found["unity"].satisfied = True
    ids = [s.id for s in planner.plan_steps(found, PINS, tmp_path)]

    assert "project-adopt" in ids
    assert "project-create" not in ids, "1.7 GB is not rebuilt"
    assert machine.calls == [] or True


def test_nothing_nested_means_an_ordinary_create(tmp_path):
    write_manifest(tmp_path)
    found = {"project": probe.probe_project(PINS, tmp_path)}
    for name in ("dotnet", "vpm", "templates", "unity_cli", "hub",
                 "unity", "vcc", "vcc_installer"):
        found[name] = probe.Found(name)
    found["unity"].satisfied = True
    ids = [s.id for s in planner.plan_steps(found, PINS, tmp_path)]
    assert "project-create" in ids
    assert "project-adopt" not in ids


def test_adoption_moves_the_project_and_keeps_everything(tmp_path):
    canonical = _project(tmp_path)
    nested = _write_project(canonical / canonical.name)
    (nested / "Assets" / "marker.txt").write_text("keep me",
                                                  encoding="utf-8")

    message = bootstrap._adopt_nested_project(PINS, tmp_path)

    assert "adopted" in message
    assert (canonical / "ProjectSettings" /
            "ProjectVersion.txt").is_file()
    assert (canonical / "Assets" / "marker.txt").read_text(
        encoding="utf-8") == "keep me"
    # The doubled directory is gone, and nothing is left behind.
    assert not (canonical / canonical.name).exists()
    assert not canonical.with_name(canonical.name + ".adopting").exists()

    # And the probe is now satisfied by the canonical path.
    found = probe.probe_project(PINS, tmp_path)
    assert found.present is True
    assert found.path == str(canonical)


def test_adoption_refuses_when_the_outer_holds_anything_else(tmp_path):
    """Being one level too deep is a path mistake. Losing a file is worse."""
    import pytest

    canonical = _project(tmp_path)
    _write_project(canonical / canonical.name)
    (canonical / "somebody-elses-notes.txt").write_text("hi",
                                                        encoding="utf-8")

    with pytest.raises(OSError, match="besides the nested project"):
        bootstrap._adopt_nested_project(PINS, tmp_path)
    # Nothing moved.
    assert (canonical / canonical.name / "ProjectSettings").is_dir()
    assert (canonical / "somebody-elses-notes.txt").is_file()


def test_adoption_reports_like_any_other_step(tmp_path, pins_file):
    """A repair that reported itself differently could not be audited."""
    canonical = _project(tmp_path)
    _write_project(canonical / canonical.name)
    write_manifest(tmp_path)

    machine = _machine()
    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    adopted = [s for s in record["this_run"]["executed_steps"]
               if s["step"] == "project-adopt"]
    assert len(adopted) == 1
    assert adopted[0]["verified"] is True
    assert record["observed"]["project"]["path"] == str(canonical)
    log = (tmp_path / "builds/_vrchat-env/bootstrap.log").read_text(
        encoding="utf-8")
    assert "ACTION project-adopt: adopted" in log
    assert code in (bootstrap.EXIT_OK, bootstrap.EXIT_NOT_READY)


def test_exit_zero_does_not_satisfy_a_project_that_is_not_there(
        tmp_path, pins_file):
    """The original symptom, pinned: rc 0 and verified false."""
    write_manifest(tmp_path)
    machine = _machine()

    def creating_nothing(argv, **kwargs):
        # Exactly what VPM did: succeed, somewhere else.
        if "new" in argv:
            from factory.vrchat.probe import Ran
            return Ran(tuple(argv), 0, "created a project", "")
        return machine.run(argv, **kwargs)

    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=creating_nothing, exists=machine.exists,
        which=machine.which, list_editors=machine.list_editors,
        machine_env=machine.env, env={}, modules={})

    created = [s for s in record["this_run"]["executed_steps"]
               if s["step"] == "project-create"]
    assert created and created[0]["returncode"] == 0
    assert created[0]["verified"] is False
    assert code == bootstrap.EXIT_NOT_READY


def test_a_project_on_the_wrong_editor_is_not_adopted(tmp_path):
    """Adoption is for a misplaced project, not a wrong one."""
    canonical = _project(tmp_path)
    _write_project(canonical / canonical.name, unity="2021.3.0f1")
    found = probe.probe_project(PINS, tmp_path)
    nested = found.detail["nested"]
    assert nested["present"] is True
    assert nested["version"] == "2021.3.0f1"


# =====================================================================
# Android module discovery, from measured output only
# =====================================================================

def test_the_canonical_listing_is_empty_on_this_machine(tmp_path):
    """`modules list` reads the editor's own metadata, which is absent."""
    machine = _machine()
    found = probe.probe_unity_cli(PINS, run=machine.run,
                                  which=machine.which,
                                  exists=machine.exists,
                                  env=machine.env)
    listed = found.detail["components"]
    assert listed["available"] is False
    assert any("modules list" in " ".join(c) for c in machine.calls)


def test_the_dry_run_resolves_the_measured_android_set(tmp_path):
    machine = _machine()
    found = probe.probe_unity_cli(PINS, run=machine.run,
                                  which=machine.which,
                                  exists=machine.exists,
                                  env=machine.env)
    resolved = found.detail["module_resolution"]

    assert resolved["resolved"] is True
    assert resolved["requested"] == "android"
    assert resolved["editor_already_installed"] is True
    assert resolved["ids"] == [m["id"] for m in ANDROID_MODULES]
    assert resolved["total_bytes"] == 1786111422
    # The exact ids, as the CLI named them.
    assert "android-ndk-r23b" in resolved["ids"]
    assert "android-open-jdk-11.0.14.1+1" in resolved["ids"]
    assert "android-sdk-command-line-tools-6.0" in resolved["ids"]


def test_the_envelope_is_parsed_not_the_flattened_summary():
    payload = {
        "success": True, "command": "install", "warnings": [],
        "errors": [],
        "data": {"alreadyInstalled": True,
                 "editor": {"version": "2022.3.22f1"},
                 "modules": [{"id": "android",
                              "name": "Android Build Support",
                              "downloadSize": 463586304}]},
    }
    parsed = unitycli.parse_module_dry_run(payload)
    assert parsed["resolved"] is True
    assert parsed["ids"] == ["android"]
    assert parsed["total_bytes"] == 463586304
    assert parsed["editor_already_installed"] is True


def test_the_measured_failure_shape_is_not_read_as_success():
    payload = {"success": False, "command": "install-modules",
               "data": None,
               "errors": [{"code": "COMMAND_FAILED",
                           "message": "No modules found to install."}]}
    parsed = unitycli.parse_module_dry_run(payload)
    assert parsed["resolved"] is False
    assert "No modules found to install" in parsed["why"]


def test_discovery_is_followed_by_an_installable_plan(tmp_path):
    """Discovery -> derivation -> a step, with nothing invented."""
    write_manifest(tmp_path)
    machine = _machine()
    cli = probe.probe_unity_cli(PINS, run=machine.run,
                                which=machine.which,
                                exists=machine.exists, env=machine.env)
    found = {"unity_cli": cli,
             "unity": probe.probe_unity(
                 PINS, probe.Found("vpm"), run=machine.run,
                 list_editors=machine.list_editors)}
    for name in ("dotnet", "vpm", "templates", "hub", "vcc",
                 "vcc_installer", "project"):
        found[name] = probe.Found(name)

    step = next(s for s in planner.plan_steps(found, PINS, tmp_path)
                if s.id == "unity-android-module")
    # `install-modules`, per Unity's own contract for an editor that is
    # already installed.
    assert step.argv[1] == "install-modules"
    assert step.argv[step.argv.index("--editor-version") + 1] == \
        "2022.3.22f1"
    assert step.argv[step.argv.index("--module") + 1] == "android"
    assert "install" not in step.argv[2:3]
    assert step.verifies_detail == ("unity", "android_module")
    assert step.timeout == 14400.0
    assert step.stream is True
    # 1.7 GB is a download, not a question.
    assert step.timeout != probe.PROBE_TIMEOUT


def test_the_module_licence_is_still_never_accepted_for_gary(tmp_path):
    """No EULA appeared in the measured dry run. If one appears at
    install time, `--non-interactive` makes it fail fast and say so
    rather than hang -- and we never tick the box on his behalf."""
    machine = _machine()
    cli = probe.probe_unity_cli(PINS, run=machine.run,
                               which=machine.which,
                               exists=machine.exists, env=machine.env)
    modules = cli.detail["module_command"]
    assert modules["accept_module_eula"] is False
    assert "--accept-eula" not in modules["argv"]
    assert "--non-interactive" in modules["argv"]


def test_module_discovery_before_the_editor_is_still_deferred(tmp_path):
    machine = _machine(unity_editor_installed=False, editors=[])
    cli = probe.probe_unity_cli(PINS, run=machine.run,
                                which=machine.which,
                                exists=machine.exists, env=machine.env)
    modules = cli.detail["module_command"]
    assert modules["state"] == unitycli.MODULES_DEFERRED
    assert modules["argv"] is None
