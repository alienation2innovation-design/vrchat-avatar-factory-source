"""Planning is a pure function, so the whole matrix is cheap.

Clean machine, partially built, already correct, incompatible Unity,
broken packages. Every one of these is a dict in, a list of steps out --
no subprocess, no filesystem beyond a tmp_path project, no clock.
"""
from __future__ import annotations

from factory.vrchat import plan as planner
from factory.vrchat import probe

from .helpers import (CLI_VERSION, PINS, FakeMachine, editor,
                      measured_pins, write_installer, write_project)


def observe(machine, root, *, with_installer=True, pins=None):
    """Probe a fake machine the way the orchestrator does."""
    pins = dict(PINS if pins is None else pins)
    downloads = root / "Downloads"
    if with_installer:
        write_installer(root)
    pins["vcc"] = dict(PINS["vcc"], installer_dir=str(downloads))

    dotnet = probe.probe_dotnet(pins, run=machine.run, which=machine.which,
                                exists=machine.exists, env=machine.env)
    vpm = probe.probe_vpm(pins, run=machine.run, which=machine.which,
                          exists=machine.exists, env=machine.env,
                          repo_root=root, dotnet=dotnet)
    templates = probe.probe_templates(pins, vpm, run=machine.run,
                                      exists=machine.exists)
    unity_cli = probe.probe_unity_cli(pins, run=machine.run,
                                      which=machine.which,
                                      exists=machine.exists,
                                      env=machine.env)
    hub = probe.probe_hub(pins, vpm, run=machine.run,
                          exists=lambda p: machine.hub)
    unity = probe.probe_unity(pins, vpm, run=machine.run,
                              list_editors=machine.list_editors)
    vcc = probe.probe_vcc(pins, exists=lambda p: machine.vcc)
    installer = probe.discover_vcc_installer(pins)
    if installer.present:
        installer.detail["signature"] = probe.verify_installer_signature(
            installer.path, run=machine.run)
        installer.satisfied = installer.detail["signature"]["trusted"]
    project = probe.probe_project(pins, root)
    return pins, {"dotnet": dotnet, "vpm": vpm, "templates": templates,
                  "unity_cli": unity_cli, "hub": hub, "unity": unity,
                  "vcc": vcc, "vcc_installer": installer,
                  "project": project}


def ids(steps):
    return [s.id for s in steps]


# ------------------------------------------------------------- clean

def test_a_clean_machine_plans_everything_in_dependency_order(tmp_path):
    """The state flow, and what is deliberately NOT in it.

    No `unity-hub`: Unity CLI installs editors and modules itself, so
    the Hub is no longer on the path to a built avatar.

    No `unity-editor` YET: its command is derived from
    `unity install --help`, and the CLI is not installed on a clean
    machine. The plan does not invent a command it cannot derive -- it
    defers the step and says so. Execution re-plans after every step, so
    the editor appears within the same bootstrap run once the CLI lands.
    """
    machine = FakeMachine()
    pins, found = observe(machine, tmp_path)
    steps = planner.plan_steps(found, pins, tmp_path)
    assert ids(steps) == ["dotnet-sdk", "vpm-cli", "vpm-templates",
                          "unity-cli", "vcc", "project-create",
                          "project-resolve"]
    deferred = {d["id"] for d in planner.deferred_steps(found, pins)}
    assert "unity-editor" in deferred


def test_the_unelevated_steps_come_before_the_uac_ones(tmp_path):
    """Never ask for a UAC dialog before finding out the run will stop."""
    machine = FakeMachine()
    pins, found = observe(machine, tmp_path)
    steps = planner.plan_steps(found, pins, tmp_path)
    first_elevated = next(i for i, s in enumerate(steps)
                          if s.requires_elevation)
    assert all(not s.requires_elevation for s in steps[:first_elevated])
    assert ids(steps)[:3] == ["dotnet-sdk", "vpm-cli", "vpm-templates"]


def test_the_dotnet_step_is_per_user_and_needs_no_admin(tmp_path):
    machine = FakeMachine()
    pins, found = observe(machine, tmp_path)
    step = planner.plan_steps(found, pins, tmp_path)[0]
    assert step.id == "dotnet-sdk"
    assert step.requires_elevation is False
    assert "no UAC" in step.detail["scope"]


# --------------------------------------------------------- already ready

def test_an_already_correct_machine_plans_nothing(tmp_path):
    write_project(tmp_path)
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          dotnet_sdks=["8.0.404"],
                          vpm_version="0.1.31",
                          hub=True, vcc=True,
                          editors=[editor("2022.3.22f1")])
    pins, found = observe(machine, tmp_path)
    steps = planner.plan_steps(found, pins, tmp_path)
    reasons = planner.blocking_reasons(found, pins)
    summary = planner.summarise(found, steps, reasons)
    assert steps == []
    assert reasons == []
    assert summary["ready"] is True
    assert summary["state"] == "READY"


def test_a_ready_machine_does_not_reinstall_templates(tmp_path):
    """Rerunning when READY must change nothing at all."""
    write_project(tmp_path)
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          dotnet_sdks=["8.0.404"],
                          vpm_version="0.1.31",
                          hub=True, vcc=True,
                          editors=[editor("2022.3.22f1")])
    pins, found = observe(machine, tmp_path)
    assert "vpm-templates" not in ids(planner.plan_steps(found, pins,
                                                         tmp_path))


# ------------------------------------------------------ one thing missing

def test_only_dotnet_missing(tmp_path):
    write_project(tmp_path)
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          vpm_version="0.1.31",
                          hub=True, vcc=True,
                          editors=[editor("2022.3.22f1")])
    pins, found = observe(machine, tmp_path)
    assert ids(planner.plan_steps(found, pins, tmp_path)) == ["dotnet-sdk"]


def test_only_vpm_missing(tmp_path):
    write_project(tmp_path)
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          dotnet_sdks=["8.0.404"],
                          hub=True, vcc=True,
                          editors=[editor("2022.3.22f1")])
    pins, found = observe(machine, tmp_path)
    assert ids(planner.plan_steps(found, pins, tmp_path)) == ["vpm-cli"]


def test_a_missing_hub_is_not_planned_because_it_is_not_required(
        tmp_path):
    """The Hub is off the path, and that is a decision, not an omission.

    Unity CLI installs editors and modules itself and the old Hub CLI is
    deprecated from Hub 3.18.0 onward. Keeping the Hub because the VPM
    path used to expect it would be keeping a UAC prompt and a download
    for nothing.
    """
    write_project(tmp_path)
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          dotnet_sdks=["8.0.404"], vpm_version="0.1.31",
                          hub=False, vcc=True,
                          editors=[editor("2022.3.22f1")])
    pins, found = observe(machine, tmp_path)
    assert found["hub"].satisfied is False
    assert ids(planner.plan_steps(found, pins, tmp_path)) == []


def test_the_hub_IS_planned_when_vpm_cannot_see_the_editor(tmp_path):
    """The one condition that still earns it: a repair.

    VPM finds editors through the Hub's registry. If the pinned editor
    is on disk and VPM cannot see it, installing the Hub is the actual
    fix rather than a ritual -- and it goes through the Unity CLI.
    """
    write_project(tmp_path)
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          dotnet_sdks=["8.0.404"], vpm_version="0.1.31",
                          hub=False, vcc=True,
                          editors=[editor("2022.3.22f1")])
    pins, found = observe(machine, tmp_path)
    found["unity"].detail["vpm_sees_editor"] = False
    steps = planner.plan_steps(found, pins, tmp_path)
    assert ids(steps) == ["unity-hub"]
    assert steps[0].argv[1:] == ("hub", "install")
    assert steps[0].detail["role"] == "repair only"


def test_the_editor_install_carries_NO_licence_gate(tmp_path):
    """Installing an editor needs no licence. Running one does.

    The gate used to sit on this step, and because execution stops
    before running any step that carries a gate, the machine deadlocked:
    editor absent -> licence gate -> editor absent, forever, with zero
    steps executed. On a machine whose licensing client was merely
    unreachable -- with a Personal licence already active in Unity Hub.
    """
    write_project(tmp_path)
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          dotnet_sdks=["8.0.404"], vpm_version="0.1.31",
                          hub=True, vcc=True, editors=[],
                          unity_licence="client_unavailable")
    pins, found = observe(machine, tmp_path, pins=measured_pins())
    steps = planner.plan_steps(found, pins, tmp_path)
    assert ids(steps) == ["unity-editor"]
    assert steps[0].human_gate is None
    assert steps[0].launches_editor is False
    assert steps[0].argv[1:3] == ("install", "2022.3.22f1")
    # Through the Unity CLI, with the syntax ITS OWN help described.
    assert steps[0].argv[0].endswith("unity.exe")
    assert steps[0].argv[1] == "install"
    assert "2022.3.22f1" in steps[0].argv


def test_the_editor_is_planned_without_a_changeset(tmp_path):
    """The correction: the catalog resolves it, so no changeset is asked.

    The repo's own pins still carry `changeset = ""`. That used to stop
    the editor step; now it is irrelevant, because `unity releases`
    names 2022.3.22f1 and `unity install ... --dry-run` succeeds.
    """
    write_project(tmp_path)
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          dotnet_sdks=["8.0.404"], vpm_version="0.1.31",
                          hub=True, vcc=True, editors=[])
    pins, found = observe(machine, tmp_path)      # REAL, unmeasured pins
    assert pins["unity"]["changeset"] == ""
    steps = planner.plan_steps(found, pins, tmp_path)
    assert ids(steps) == ["unity-editor"]
    assert steps[0].argv[1:3] == ("install", "2022.3.22f1")
    assert "--changeset" not in steps[0].argv
    assert planner.blocking_reasons(found, pins) == []


def test_an_unresolvable_version_still_asks_for_a_changeset(tmp_path):
    """The fallback path, kept for versions the catalog cannot resolve."""
    write_project(tmp_path)
    machine = FakeMachine(unity_cli=CLI_VERSION, unity_releases=[],
                          dotnet_sdks=["8.0.404"], vpm_version="0.1.31",
                          hub=True, vcc=True, editors=[])
    pins, found = observe(machine, tmp_path)
    assert ids(planner.plan_steps(found, pins, tmp_path)) == []
    reasons = " ".join(planner.blocking_reasons(found, pins))
    assert "--changeset" in reasons or "changeset" in reasons
    assert "unity releases" in reasons


def test_a_missing_android_module_is_planned_without_a_gate(tmp_path):
    """The editor is right, installed, and only the module is absent."""
    write_project(tmp_path)
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          unity_editor_installed=True,
                          dotnet_sdks=["8.0.404"], vpm_version="0.1.31",
                          hub=True, vcc=True,
                          editors=[editor("2022.3.22f1", android=False)])
    pins, found = observe(machine, tmp_path)
    steps = planner.plan_steps(found, pins, tmp_path)
    assert ids(steps) == ["unity-android-module"]
    assert steps[0].human_gate is None
    # An EXISTING editor takes `install-modules`. Unity refuses
    # `install <editor> --module` over one that is already there.
    assert steps[0].argv[1] == "install-modules"
    assert "--editor-version" in steps[0].argv
    assert "--module" in steps[0].argv
    assert "android" in steps[0].argv


def test_modules_are_deferred_not_blocked_before_the_editor(tmp_path):
    """`--list-components` cannot answer until the editor exists.

    That is an ordering fact, and it resolves itself one step later, so
    it must not stop the run.
    """
    write_project(tmp_path)
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          unity_editor_installed=False,
                          dotnet_sdks=["8.0.404"], vpm_version="0.1.31",
                          hub=True, vcc=True,
                          editors=[editor("2022.3.22f1", android=False)])
    pins, found = observe(machine, tmp_path)
    assert ids(planner.plan_steps(found, pins, tmp_path)) == []
    assert planner.blocking_reasons(found, pins) == []
    deferred = [d["id"] for d in planner.deferred_steps(found, pins)]
    assert deferred == ["unity-android-module"]


# ------------------------------------------------- incompatible Unity

def test_an_incompatible_unity_is_never_selected_and_never_removed(tmp_path):
    write_project(tmp_path)
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          dotnet_sdks=["8.0.404"],
                          vpm_version="0.1.31",
                          hub=True, vcc=True,
                          editors=[editor("6000.0.1f1")])
    pins, found = observe(machine, tmp_path, pins=measured_pins())
    steps = planner.plan_steps(found, pins, tmp_path)
    assert ids(steps) == ["unity-editor"]
    # It installs the pin. It does not uninstall, downgrade or touch the
    # editor that is already there.
    joined = " ".join(" ".join(s.argv) for s in steps).lower()
    assert "uninstall" not in joined
    assert "6000" not in joined
    assert found["unity"].detail["unsupported_editors_present"] == [
        "6000.0.1f1"]


# ------------------------------------------------------- broken packages

def test_missing_packages_are_repaired_by_resolving(tmp_path):
    write_project(tmp_path, packages={"com.vrchat.base": "3.7.0"})
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          dotnet_sdks=["8.0.404"],
                          vpm_version="0.1.31",
                          hub=True, vcc=True,
                          editors=[editor("2022.3.22f1")])
    pins, found = observe(machine, tmp_path)
    assert ids(planner.plan_steps(found, pins, tmp_path)) == [
        "project-resolve"]


def test_a_project_on_the_wrong_editor_blocks_rather_than_resolving(tmp_path):
    """Not a repair. Crossing editors is not a bootstrap decision."""
    write_project(tmp_path, unity="2023.2.20f1")
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          dotnet_sdks=["8.0.404"],
                          vpm_version="0.1.31",
                          hub=True, vcc=True,
                          editors=[editor("2022.3.22f1")])
    pins, found = observe(machine, tmp_path)
    steps = planner.plan_steps(found, pins, tmp_path)
    reasons = planner.blocking_reasons(found, pins)
    assert steps == []
    assert any("2023.2.20f1" in r for r in reasons)
    assert planner.summarise(found, steps, reasons)["ready"] is False


# ----------------------------------------------------- installer trouble

def test_an_untrusted_installer_blocks_and_is_never_run(tmp_path):
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          dotnet_sdks=["8.0.404"],
                          vpm_version="0.1.31",
                          hub=True, editors=[editor("2022.3.22f1")],
                          vcc=False, signature_status="HashMismatch")
    write_project(tmp_path)
    pins, found = observe(machine, tmp_path)
    steps = planner.plan_steps(found, pins, tmp_path)
    reasons = planner.blocking_reasons(found, pins)
    assert "vcc" not in ids(steps)
    assert any("HashMismatch" in r for r in reasons)


def test_no_installer_at_all_is_a_named_blocker(tmp_path):
    machine = FakeMachine(unity_cli=CLI_VERSION,
                          dotnet_sdks=["8.0.404"],
                          vpm_version="0.1.31",
                          hub=True, editors=[editor("2022.3.22f1")],
                          vcc=False)
    write_project(tmp_path)
    pins, found = observe(machine, tmp_path, with_installer=False)
    reasons = planner.blocking_reasons(found, pins)
    assert any("no installer matching" in r for r in reasons)
    # And nothing invents a download.
    assert "vcc" not in ids(planner.plan_steps(found, pins, tmp_path))

def test_the_dotnet_fallback_switches_to_winget_once_the_script_has_tried(
        tmp_path):
    """Otherwise the planner picks the same failing script forever.

    ``_needs_winget_for_dotnet`` reads a flag the probe sets when the
    per-user installer has already left a dotnet under the user profile
    without satisfying the pin. Nothing set that flag at first, which
    made the documented winget fallback unreachable code.
    """
    machine = FakeMachine()
    pins, found = observe(machine, tmp_path)
    found["dotnet"].detail["per_user_attempted"] = True
    step = planner.plan_steps(found, pins, tmp_path)[0]
    assert step.id == "dotnet-sdk"
    assert step.argv[0] == "winget"
    assert step.requires_elevation is True
    assert "Microsoft" in step.detail["publisher"]


def test_the_probe_reports_whether_the_per_user_installer_has_run(tmp_path):
    """The flag is observed, not assumed."""
    machine = FakeMachine()
    pins, found = observe(machine, tmp_path)
    assert "per_user_attempted" in found["dotnet"].detail
    assert isinstance(found["dotnet"].detail["per_user_attempted"], bool)


def test_a_satisfied_dotnet_carries_no_fallback_flag(tmp_path):
    machine = FakeMachine(unity_cli=CLI_VERSION, dotnet_sdks=["8.0.404"])
    pins, found = observe(machine, tmp_path)
    assert found["dotnet"].satisfied is True
    assert "per_user_attempted" not in found["dotnet"].detail
