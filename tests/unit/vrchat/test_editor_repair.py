"""Unity.exe on disk is not the same as an editor Unity can manage.

WHAT HAPPENED

The editor install downloaded to 100%, reached installation, and ended:

    Access to the path
    'C:\\Program Files\\Unity\\Hub\\Editor\\2022.3.22f1\\modules.json'
    is denied.

The payload went in -- Unity.exe is 75 MB and really there -- through
the CLI's elevated installer helper. The CLI's own metadata write, from
an unelevated process, was refused by `C:\\Program Files`. Measured:

    2022.3.22f1   ['Editor']                              <- CLI
    6000.5.10f1   ['Editor', 'metadata.hub.json',
                   'modules.json']                        <- Hub

So every interface that reads that file finds nothing:

    install-modules -e 2022.3.22f1 -l          -> data: []
    install-modules -e 2022.3.22f1 -m android  -> Missing module
                                                  "android". Skipping..

and the next bootstrap, which had been using `install --module`, was
told:

    Error: Editor already installed in this location.

THREE THINGS THESE TESTS HOLD

**An existing editor takes `install-modules`.** That is Unity's own
contract, and this machine enforces it. `install <version> --module`
resolves perfectly in a DRY RUN -- `alreadyInstalled: true`, nine
modules -- and refuses for real. The dry run does not reproduce the
guard, so the dry run is not the authority on which command to use.

**A damaged management state is detected, not called healthy.** The
editor stays `satisfied` -- it is genuinely usable for building, and
marking it unsatisfied would make the planner reinstall it, which is the
reinstall loop this exists to prevent. The repair is a different step.

**Elevation is the actual fault, so the factory raises the prompt.**
Not a printed command for Gary to retype into an administrator shell,
and certainly not an ACL edit.
"""
from __future__ import annotations

from factory.vrchat import bootstrap
from factory.vrchat import plan as planner
from factory.vrchat import probe
from factory.vrchat import unitycli

from .helpers import (CLI_VERSION, OFFICIAL_TEMPLATES, PINS,
                      PROGRAM_FILES_DOTNET, FakeMachine, editor,
                      write_manifest, write_project)

SDK8 = {PROGRAM_FILES_DOTNET: ["8.0.424"]}

#: The editor as this machine really left it: present, unmanaged, and in
#: a directory this process cannot write.
BROKEN = editor("2022.3.22f1", android=False, modules_json=False,
                writable=False)
HEALTHY = editor("2022.3.22f1", android=False, modules_json=True)
COMPLETE = editor("2022.3.22f1", android=True, modules_json=True)


def _machine(editors=(BROKEN,), **kwargs):
    base = dict(dotnet_installs=SDK8, vpm_version="0.1.28",
                unity_cli=CLI_VERSION, templates=OFFICIAL_TEMPLATES,
                unity_licence="client_unavailable", hub=True, vcc=True,
                unity_editor_installed=True, editors=list(editors))
    base.update(kwargs)
    return FakeMachine(**base)


def _observed(machine, tmp_path):
    return probe.probe_all(PINS, tmp_path, run=machine.run,
                           which=machine.which, exists=machine.exists,
                           list_editors=machine.list_editors,
                           env=machine.env)


# =====================================================================
# The state is measured, not assumed from Unity.exe
# =====================================================================

def test_a_missing_modules_json_is_incomplete_not_healthy():
    management = probe.editor_management(BROKEN)
    assert management["state"] == probe.EDITOR_INCOMPLETE
    assert management["modules_json_present"] is False
    assert "no module metadata" in management["why"]
    assert "needs elevation" in management["why"]


def test_a_managed_editor_is_healthy():
    management = probe.editor_management(HEALTHY)
    assert management["state"] == probe.EDITOR_HEALTHY
    assert "why" not in management


def test_the_editor_stays_satisfied_so_it_is_never_reinstalled(
        tmp_path):
    """A damaged management state must not become a reinstall loop."""
    machine = _machine()
    found = _observed(machine, tmp_path)
    unity = found["unity"]

    assert unity.satisfied is True          # Unity.exe really is there
    assert unity.version == "2022.3.22f1"
    assert unity.detail["management"]["state"] == probe.EDITOR_INCOMPLETE
    # ...and so the editor INSTALL step is not planned at all.
    ids = [s.id for s in planner.plan_steps(found, PINS, tmp_path)]
    assert "unity-editor" not in ids


def test_the_damage_is_visible_in_the_record(tmp_path, pins_file):
    """Not silently treated as a complete installation."""
    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = _machine()
    _, record = bootstrap.run(
        "plan", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    editor_row = record["observed"]["unity_editor"]
    assert editor_row["version"] == "2022.3.22f1"
    assert editor_row["android_build_support"] is False


# =====================================================================
# Never `install <editor> --module` on an editor that exists
# =====================================================================

def test_an_existing_editor_never_uses_install_module(tmp_path):
    """`Error: Editor already installed in this location.`"""
    machine = _machine(editors=(HEALTHY,))
    found = _observed(machine, tmp_path)
    step = next(s for s in planner.plan_steps(found, PINS, tmp_path)
                if s.id == "unity-android-module")

    assert step.argv[1] == "install-modules"
    # The refused shape, spelled out so it cannot creep back.
    assert step.argv[1] != "install"
    assert not (step.argv[1] == "install" and "--module" in step.argv)


def test_the_installed_editor_module_path_is_used(tmp_path):
    machine = _machine(editors=(HEALTHY,))
    found = _observed(machine, tmp_path)
    step = next(s for s in planner.plan_steps(found, PINS, tmp_path)
                if s.id == "unity-android-module")

    assert step.argv[1:4] == ("install-modules", "--editor-version",
                              "2022.3.22f1")
    assert step.argv[step.argv.index("--module") + 1] == "android"
    assert step.argv.count("--module") == 1
    assert "--accept-eula" not in step.argv
    assert "--non-interactive" in step.argv


# =====================================================================
# The repair, and its elevation
# =====================================================================

def test_a_broken_editor_plans_a_repair_not_a_module_install(tmp_path):
    machine = _machine()
    found = _observed(machine, tmp_path)
    ids = [s.id for s in planner.plan_steps(found, PINS, tmp_path)]

    assert "unity-editor-repair" in ids
    assert "unity-android-module" not in ids
    assert "unity-editor" not in ids, "a repair is not a reinstall loop"


def test_the_repair_is_force_and_carries_android(tmp_path):
    machine = _machine()
    found = _observed(machine, tmp_path)
    step = next(s for s in planner.plan_steps(found, PINS, tmp_path)
                if s.id == "unity-editor-repair")

    unity_argv = step.detail["unity_argv"]
    assert unity_argv[0] == "install"
    assert "2022.3.22f1" in unity_argv
    # `--force` is Unity's documented way past "already installed".
    assert "--force" in unity_argv
    assert unity_argv[unity_argv.index("--module") + 1] == "android"
    assert "--accept-eula" not in unity_argv
    assert step.verifies_detail == ("unity", "android_module")
    assert step.timeout == 14400.0
    assert step.stream is True


def test_the_repair_asks_for_elevation_itself(tmp_path):
    """The factory raises the UAC prompt. Gary retypes nothing."""
    machine = _machine()
    found = _observed(machine, tmp_path)
    step = next(s for s in planner.plan_steps(found, PINS, tmp_path)
                if s.id == "unity-editor-repair")

    assert step.requires_elevation is True
    assert step.detail["elevated"] is True
    assert step.argv[0] == "powershell"
    command = step.argv[-1]
    assert "Start-Process" in command
    assert "-Verb RunAs" in command
    # -Wait so the bootstrap does not "succeed" while the install runs,
    # -PassThru so the exit code comes back at all.
    assert "-Wait" in command and "-PassThru" in command
    assert "exit $p.ExitCode" in command
    assert "2022.3.22f1" in command and "--force" in command


def test_a_writable_editor_directory_needs_no_elevation(tmp_path):
    """Elevation is for the actual fault, not a reflex."""
    machine = _machine(editors=(editor("2022.3.22f1", android=False,
                                       modules_json=False,
                                       writable=True),))
    found = _observed(machine, tmp_path)
    step = next(s for s in planner.plan_steps(found, PINS, tmp_path)
                if s.id == "unity-editor-repair")
    assert step.requires_elevation is False
    assert step.detail["elevated"] is False
    assert step.argv[0].endswith("unity.exe")


def test_the_elevated_wrapper_quotes_safely():
    argv = unitycli.elevated_argv(
        r"C:\Program Files\it's here\unity.exe",
        ("install", "2022.3.22f1", "--force"))
    command = argv[-1]
    assert argv[:3] == ("powershell", "-NoProfile", "-Command")
    # A path with an apostrophe must not end the PowerShell string.
    assert "it''s here" in command
    assert "'install', '2022.3.22f1', '--force'" in command


def test_nothing_hand_writes_unitys_modules_json():
    """Unity owns that file. A forged one would look exactly real.

    The check is on WRITE CALLS, not on the string appearing anywhere:
    this package necessarily talks about `modules.json` a great deal,
    including in a comment promising not to write one. A scan that
    tripped over its own disclaimer would prove nothing -- the same trap
    the credential grep fell into.
    """
    import ast
    from pathlib import Path

    writers = ("write_text", "write_bytes", "open", "touch",
               "writelines", "dump")
    for path in (Path(bootstrap.REPO_ROOT) / "factory" / "vrchat").glob(
            "*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = (getattr(node.func, "attr", None)
                    or getattr(node.func, "id", None) or "")
            if name not in writers:
                continue
            # Does anything reachable in this call mention the file?
            for inner in ast.walk(node):
                if (isinstance(inner, ast.Constant)
                        and isinstance(inner.value, str)):
                    assert "modules.json" not in inner.value, (
                        f"{path.name} appears to write modules.json")


# =====================================================================
# Verification is real Android support, and the flow continues
# =====================================================================

def test_android_is_verified_by_actual_android_support(tmp_path):
    machine = _machine(editors=(HEALTHY,))
    found = _observed(machine, tmp_path)
    step = next(s for s in planner.plan_steps(found, PINS, tmp_path)
                if s.id == "unity-android-module")

    assert step.verifies_detail == ("unity", "android_module")
    assert found["unity"].satisfied is True
    assert found["unity"].detail["android_module"] is False
    assert bootstrap._verified(step, _ok(), found) is False

    done = _observed(_machine(editors=(COMPLETE,)), tmp_path)
    assert done["unity"].detail["android_module"] is True
    assert bootstrap._verified(step, _ok(), done) is True


def test_a_permission_failure_never_becomes_a_reinstall_loop(
        tmp_path, pins_file):
    """The repair runs ONCE, and a failure stops rather than repeating."""
    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = _machine()

    def refusing(argv, **kwargs):
        if argv[0] == "powershell":
            from factory.vrchat.probe import Ran
            return Ran(tuple(argv), 1, "",
                       "Access to the path ... is denied.")
        return machine.run(argv, **kwargs)

    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=refusing, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    ran = [s["step"] for s in record["this_run"]["executed_steps"]]
    assert ran.count("unity-editor-repair") == 1
    assert "unity-editor" not in ran, "never a reinstall"
    assert code == bootstrap.EXIT_NOT_READY
    assert any("did not satisfy its check" in r
               for r in record["outstanding"]["blocking_reasons"])


def test_android_success_proceeds_to_project_adopt(tmp_path,
                                                   pins_file):
    """The whole point: repair, Android, then the project."""
    write_manifest(tmp_path)
    canonical = tmp_path / PINS["project"]["path"]
    nested = canonical / canonical.name
    (nested / "ProjectSettings").mkdir(parents=True)
    (nested / "Packages").mkdir(parents=True)
    (nested / "ProjectSettings" / "ProjectVersion.txt").write_text(
        "m_EditorVersion: 2022.3.22f1\n", encoding="utf-8")
    (nested / "Packages" / "vpm-manifest.json").write_text(
        '{"dependencies": {"com.vrchat.base": {"version": "3.10.4"},'
        ' "com.vrchat.avatars": {"version": "3.10.4"}},'
        ' "locked": {"com.vrchat.base": {"version": "3.10.4"},'
        ' "com.vrchat.avatars": {"version": "3.10.4"}}}',
        encoding="utf-8")

    machine = _machine()

    def repairing(argv, **kwargs):
        result = machine.run(argv, **kwargs)
        if argv[0] == "powershell" and "--force" in argv[-1]:
            # The repair worked: metadata written, Android installed.
            machine.editors = [COMPLETE]
        return result

    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=repairing, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    ran = [s["step"] for s in record["this_run"]["executed_steps"]]
    assert ran[0] == "unity-editor-repair"
    assert "project-adopt" in ran
    assert record["observed"]["unity_editor"][
        "android_build_support"] is True
    assert record["observed"]["project"]["path"] == str(canonical)
    assert code in (bootstrap.EXIT_OK, bootstrap.EXIT_NOT_READY)


def test_the_frozen_masters_artefacts_survive_all_of_this():
    frozen = bootstrap._guard_frozen(bootstrap.REPO_ROOT)
    if frozen.get("note"):
        import pytest
        pytest.skip("no frozen work directory on this machine")
    assert frozen["checked"] == 8
    assert frozen["unchanged"] is True


def _ok():
    from factory.vrchat.probe import Ran
    return Ran(("x",), 0, "", "")
