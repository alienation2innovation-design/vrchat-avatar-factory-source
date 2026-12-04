"""The .NET discovery defect, one test per way it could come back.

WHAT HAPPENED, so these tests are read as the record they are.

Gary ran ``af-vrchat.cmd bootstrap``. The .NET step ran Microsoft's own
``dotnet-install.ps1``, which exited 0 and installed SDK 8.0.424 into
``C:\\Users\\developer\\AppData\\Local\\Microsoft\\dotnet\\``. The script
said so itself, in the log, including this warning:

    Adding to current process PATH: "C:\\Users\\developer\\AppData\\Local
    \\Microsoft\\dotnet\\". Note: This change will not be visible if
    PowerShell was run as a child process.

It was run as a child process. The PATH edit died with it. The reprobe
then called ``shutil.which("dotnet")``, got
``C:\\Program Files\\dotnet\\dotnet.exe`` -- a .NET 6 runtime with no
SDK at all -- asked that one executable, and reported the install had
failed. The install had in fact worked perfectly.

So the fix is two rules, and every test below holds one of them:

  1. LOOK EVERYWHERE. Not just PATH's first hit: every PATH entry,
     DOTNET_ROOT, both per-user locations, both Program Files.
  2. CHOOSE BY CAPABILITY. Ask each candidate ``--list-sdks`` and let
     the answer decide. Being first on PATH earns nothing.
"""
from __future__ import annotations

import json

from factory.vrchat import bootstrap
from factory.vrchat import plan as planner
from factory.vrchat import probe

from .helpers import (CLI_VERSION, PER_USER_DOTNET, PINS, PROFILE_DOTNET,
                      PROGRAM_FILES_DOTNET, PROGRAM_FILES_X86_DOTNET,
                      FakeMachine, editor, write_installer, write_project)


def _probe(machine):
    return probe.probe_dotnet(PINS, run=machine.run, which=machine.which,
                              exists=machine.exists, env=machine.env)


def _selected(found) -> str:
    return found.path


def _observed(**overrides):
    """A complete observation, everything absent unless overridden.

    The planner reads every component, so a dotnet-only dict would
    KeyError before it ever got to the question being asked.
    """
    names = ("dotnet", "vpm", "templates", "unity_cli", "hub",
             "unity", "vcc", "vcc_installer", "project")
    out = {name: probe.Found(name) for name in names}
    out.update(overrides)
    return out


# =====================================================================
# 1. Program Files runtime-only + a valid per-user SDK 8
#    -- the live machine, exactly
# =====================================================================

def test_program_files_runtime_does_not_shadow_the_per_user_sdk():
    machine = FakeMachine(dotnet_installs={
        PROGRAM_FILES_DOTNET: [],            # runtime 6.0.23, no SDK
        PER_USER_DOTNET: ["8.0.424"],        # what the installer made
    })
    found = _probe(machine)

    assert found.satisfied is True
    assert _selected(found) == PER_USER_DOTNET
    assert found.version == "8.0.424"

    # PATH still puts Program Files first, and which() still returns it.
    # That is the point: it was examined, and it lost on capability.
    assert machine.which("dotnet").lower() == \
        PROGRAM_FILES_DOTNET.lower()
    examined = {e["exe"].lower(): e["sdks"] for e in found.detail["examined"]}
    assert examined[PROGRAM_FILES_DOTNET.lower()] == []
    assert examined[PER_USER_DOTNET.lower()] == ["8.0.424"]
    assert "8.0.424" in found.detail["selected_because"]


# =====================================================================
# 2. The SDK exists ONLY per-user, and PATH does not mention it
# =====================================================================

def test_a_per_user_sdk_is_found_with_no_dotnet_on_path_at_all():
    machine = FakeMachine(dotnet_installs={PER_USER_DOTNET: ["8.0.424"]})
    assert machine.which("dotnet") is None      # nothing on PATH

    found = _probe(machine)
    assert found.satisfied is True
    assert _selected(found) == PER_USER_DOTNET
    assert found.detail["dotnet_root"] == \
        "C:\\Users\\test\\AppData\\Local\\Microsoft\\dotnet"


def test_the_other_per_user_location_is_searched_too():
    """%USERPROFILE%\\.dotnet -- the older layout, and still legitimate."""
    machine = FakeMachine(dotnet_installs={PROFILE_DOTNET: ["8.0.404"]})
    found = _probe(machine)
    assert found.satisfied is True
    assert _selected(found) == PROFILE_DOTNET


def test_dotnet_root_is_honoured_when_the_environment_sets_it():
    env = dict(FakeMachine().env)
    env["DOTNET_ROOT"] = "D:\\sdks\\dotnet"
    machine = FakeMachine(
        dotnet_installs={"D:\\sdks\\dotnet\\dotnet.exe": ["8.0.404"]},
        env=env)
    found = _probe(machine)
    assert _selected(found) == "D:\\sdks\\dotnet\\dotnet.exe"


# =====================================================================
# 3. Several dotnets, exactly one of which satisfies the pin
# =====================================================================

def test_only_the_executable_that_reports_sdk_8_is_selected():
    machine = FakeMachine(dotnet_installs={
        PROGRAM_FILES_DOTNET: [],                        # runtime only
        PROGRAM_FILES_X86_DOTNET: ["6.0.400"],           # wrong major
        PROFILE_DOTNET: ["9.0.100"],                     # wrong major
        PER_USER_DOTNET: ["8.0.424"],                    # the one
    })
    found = _probe(machine)
    assert found.satisfied is True
    assert _selected(found) == PER_USER_DOTNET
    # All four were asked. None was skipped for being late on PATH.
    assert len(found.detail["examined"]) == 4


def test_the_highest_patch_of_the_pinned_line_wins_across_executables():
    """The pin is a MAJOR line, so Microsoft's servicing is welcome."""
    machine = FakeMachine(dotnet_installs={
        PROGRAM_FILES_DOTNET: ["8.0.100"],
        PER_USER_DOTNET: ["8.0.424"],
    })
    found = _probe(machine)
    assert found.version == "8.0.424"
    assert _selected(found) == PER_USER_DOTNET


def test_a_candidate_that_is_not_really_there_is_never_selected():
    """exists() gates the list; a dead PATH entry must not be probed."""
    env = dict(FakeMachine().env)
    env["PATH"] = "C:\\gone\\dotnet;" + env["PATH"]
    machine = FakeMachine(dotnet_installs={PER_USER_DOTNET: ["8.0.424"]},
                          env=env)
    found = _probe(machine)
    assert "C:\\gone\\dotnet\\dotnet.exe" not in \
        found.detail["candidates_examined"]
    assert _selected(found) == PER_USER_DOTNET


# =====================================================================
# 4. The installer returns 0 and creates the SDK DURING the same run
#    -- the whole live failure, end to end
# =====================================================================

def test_a_successful_install_is_seen_immediately_in_the_same_run(
        tmp_path, pins_file):
    """Install, reprobe, and carry on -- without restarting the shell."""
    write_project(tmp_path)
    write_installer(tmp_path)
    machine = FakeMachine(
        dotnet_installs={PROGRAM_FILES_DOTNET: []},   # runtime only
        vpm_version=None, unity_cli=CLI_VERSION, hub=True, vcc=True,
        editors=[editor("2022.3.22f1")],
        # dotnet-install.ps1 exits 0 and puts the SDK here. Its PATH
        # edit does not outlive itself, and this fake does not pretend
        # otherwise -- machine.env is never touched.
        installs_dotnet_to=(PER_USER_DOTNET, "8.0.424"))

    real_run = machine.run

    def run_and_install_vpm(argv, **kwargs):
        result = real_run(argv, **kwargs)
        if "tool" in argv and "install" in argv:
            machine.vpm_version = "0.1.31"
        return result

    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=run_and_install_vpm, exists=machine.exists,
        which=machine.which, list_editors=machine.list_editors,
        machine_env=machine.env, env={}, modules={})

    assert code == bootstrap.EXIT_OK
    assert [s["step"] for s in record["this_run"]["executed_steps"]] == [
        "dotnet-sdk", "vpm-cli"]
    assert all(s["verified"] for s in record["this_run"]["executed_steps"])
    assert record["observed"]["dotnet_sdk"]["path"] == PER_USER_DOTNET
    assert record["observed"]["dotnet_sdk"]["version"] == "8.0.424"
    # PATH itself was never edited. Nothing about the machine changed
    # except that a file now exists where the installer put it.
    assert machine.env["PATH"] == \
        "C:\\Windows\\system32;C:\\Program Files\\dotnet"


# =====================================================================
# 5. Rerunning after an interrupted bootstrap must NOT reinstall .NET
# =====================================================================

def test_a_rerun_advances_to_vpm_instead_of_installing_dotnet_again(
        tmp_path, pins_file):
    """The SDK is already there; the plan starts at the next step."""
    write_project(tmp_path)
    write_installer(tmp_path)
    machine = FakeMachine(
        dotnet_installs={PROGRAM_FILES_DOTNET: [],
                         PER_USER_DOTNET: ["8.0.424"]},
        vpm_version=None, unity_cli=CLI_VERSION, hub=True, vcc=True,
        editors=[editor("2022.3.22f1")])

    code, record = bootstrap.run(
        "plan", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    planned = [s["id"] for s in record["planned_steps"]]
    assert "dotnet-sdk" not in planned
    assert planned[0] == "vpm-cli"
    assert code == bootstrap.EXIT_NOT_READY   # vpm is still missing


def test_the_state_file_is_not_what_decides_it(tmp_path, pins_file):
    """Resume re-probes. A checkpoint is never taken as proof."""
    write_project(tmp_path)
    write_installer(tmp_path)
    state_file = tmp_path / PINS["state"]["dir"] / "state.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    # A checkpoint that LIES: it claims .NET was finished. The machine
    # says otherwise, and the machine wins.
    state_file.write_text(json.dumps(
        {"history": [], "gate": None,
         "completed": ["dotnet-sdk", "vpm-cli"]}), encoding="utf-8")

    machine = FakeMachine(dotnet_installs={PROGRAM_FILES_DOTNET: []},
                          unity_cli=CLI_VERSION, hub=True, vcc=True,
                          editors=[editor("2022.3.22f1")])
    _, record = bootstrap.run(
        "plan", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    assert [s["id"] for s in record["planned_steps"]][0] == "dotnet-sdk"


# =====================================================================
# 6. No SDK 8 anywhere -- still BLOCKED, still plans the install
# =====================================================================

def test_no_sdk_eight_anywhere_stays_blocked_and_plans_the_install(
        tmp_path, pins_file):
    write_project(tmp_path)
    write_installer(tmp_path)
    machine = FakeMachine(dotnet_installs={
        PROGRAM_FILES_DOTNET: [],
        PROGRAM_FILES_X86_DOTNET: ["6.0.400"],
    },unity_cli=CLI_VERSION,
    hub=True, vcc=True, editors=[editor("2022.3.22f1")])

    code, record = bootstrap.run(
        "plan", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    assert code == bootstrap.EXIT_NOT_READY
    assert record["VRCHAT_ENVIRONMENT"] == "BLOCKED"
    assert [s["id"] for s in record["planned_steps"]][0] == "dotnet-sdk"
    assert record["observed"]["dotnet_sdk"]["satisfied"] is False


def test_a_second_failed_attempt_falls_back_to_winget(tmp_path):
    """Per-user dotnet present, still no SDK 8: stop rerunning the script.

    Without this the planner would choose the same per-user script
    forever and the winget fallback would be unreachable code.
    """
    machine = FakeMachine(dotnet_installs={PER_USER_DOTNET: ["6.0.400"]})
    found = _probe(machine)
    assert found.satisfied is False
    assert found.detail["per_user_attempted"] is True
    step = planner.plan_steps(_observed(dotnet=found), PINS,
                              tmp_path)[0]
    assert step.id == "dotnet-sdk"
    assert "winget" in step.title
    assert step.requires_elevation is True


def test_a_first_attempt_uses_the_per_user_script(tmp_path):
    machine = FakeMachine(dotnet_installs={PROGRAM_FILES_DOTNET: []})
    found = _probe(machine)
    assert found.detail["per_user_attempted"] is False
    step = planner.plan_steps(_observed(dotnet=found), PINS,
                              tmp_path)[0]
    assert step.requires_elevation is False
    assert "%LOCALAPPDATA%" in step.detail["scope"]


# =====================================================================
# 7. The VPM step uses the SELECTED executable, and its environment
# =====================================================================

def test_the_vpm_step_invokes_the_selected_dotnet_by_full_path(tmp_path):
    machine = FakeMachine(dotnet_installs={
        PROGRAM_FILES_DOTNET: [],
        PER_USER_DOTNET: ["8.0.424"],
    })
    found = _probe(machine)
    steps = planner.plan_steps(_observed(dotnet=found), PINS, tmp_path)
    vpm_step = next(s for s in steps if s.id == "vpm-cli")
    assert vpm_step.argv[0] == PER_USER_DOTNET
    assert vpm_step.argv[0] != PROGRAM_FILES_DOTNET


def test_every_executed_step_gets_the_selected_dotnets_environment(
        tmp_path, pins_file):
    write_project(tmp_path)
    write_installer(tmp_path)
    machine = FakeMachine(
        dotnet_installs={PROGRAM_FILES_DOTNET: [],
                         PER_USER_DOTNET: ["8.0.424"]},
        vpm_version=None, unity_cli=CLI_VERSION, hub=True, vcc=True,
        editors=[editor("2022.3.22f1")])

    real_run = machine.run
    seen: list = []

    def watching_run(argv, **kwargs):
        seen.append((list(argv), kwargs.get("env")))
        return real_run(argv, **kwargs)

    code, _ = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=watching_run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    assert code == bootstrap.EXIT_OK

    install = next(env for argv, env in seen
                   if argv[1:3] == ["tool", "restore"])
    root = "C:\\Users\\test\\AppData\\Local\\Microsoft\\dotnet"
    assert install["DOTNET_ROOT"] == root
    # Both the selected dotnet and the global tools directory come
    # first, so a tool installed by one step is callable by the next.
    head = install["PATH"].split(";")[:2]
    assert head == [root, "C:\\Users\\test\\.dotnet\\tools"]
    # The user's own PATH is still in there, merely no longer deciding.
    assert "C:\\Windows\\system32" in install["PATH"]


def test_the_child_environment_never_edits_the_machines_own(tmp_path):
    machine = FakeMachine(dotnet_installs={PER_USER_DOTNET: ["8.0.424"]})
    before = dict(machine.env)
    child = probe.child_environment(_probe(machine), machine.env)
    assert machine.env == before
    assert child is not machine.env
    assert child["PATH"] != before["PATH"]


def test_an_unsatisfied_dotnet_leaves_the_environment_alone():
    """Nothing was chosen, so there is nothing honest to point at."""
    machine = FakeMachine(dotnet_installs={PROGRAM_FILES_DOTNET: []})
    child = probe.child_environment(_probe(machine), machine.env)
    assert "DOTNET_ROOT" not in child
    assert child["PATH"] == machine.env["PATH"]


def test_a_later_step_uses_the_path_the_previous_step_created(
        tmp_path, pins_file):
    """The same defect, one step further on -- and it must not recur.

    Installing the VPM CLI puts vpm in the dotnet global tools
    directory, which is NOT on this shell's PATH. A plan derived before
    that install would hand the next step the bare name "vpm". Steps are
    re-planned after every step precisely so the next one gets the
    absolute path the fresh observation proved.
    """
    # No project yet, so the templates step is planned -- it is the
    # step that would have received the bare name "vpm".
    write_installer(tmp_path)
    machine = FakeMachine(
        dotnet_installs={PROGRAM_FILES_DOTNET: [],
                         PER_USER_DOTNET: ["8.0.424"]},
        vpm_version=None,
        vpm_on_path=False,          # installed, but the shell predates it
unity_cli=CLI_VERSION,
        hub=True, vcc=True, editors=[editor("2022.3.22f1")])

    real_run = machine.run
    seen: list = []

    def watching_run(argv, **kwargs):
        seen.append((list(argv), kwargs.get("cwd")))
        return real_run(argv, **kwargs)

    _, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=watching_run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    ran = [s["step"] for s in record["this_run"]["executed_steps"]]
    assert ran[:2] == ["vpm-cli", "vpm-templates"]

    # The restore used the selected dotnet by absolute path...
    restore, restore_cwd = next(
        (argv, cwd) for argv, cwd in seen if argv[1:3] == ["tool",
                                                          "restore"])
    assert restore[0] == PER_USER_DOTNET
    assert restore_cwd == str(tmp_path)    # where the manifest is

    # ...and the step AFTER it runs through that same dotnet, by
    # absolute path, using the local tool the restore just created.
    # Nothing anywhere is the bare name `vpm`.
    templates, cwd = next(
        (argv, cwd) for argv, cwd in seen
        if argv[-2:] == ["install", "templates"])
    assert templates[:4] == [PER_USER_DOTNET, "tool", "run", "vpm"]
    assert cwd == str(tmp_path)
    assert templates[0] != "vpm"


def test_a_step_that_verifies_but_stays_outstanding_stops_the_run(
        tmp_path, pins_file):
    """Re-planning must not become a way to spin forever."""
    write_project(tmp_path)
    write_installer(tmp_path)
    machine = FakeMachine(
        dotnet_installs={PER_USER_DOTNET: ["8.0.424"]},
        vpm_version=None, unity_cli=CLI_VERSION, hub=True, vcc=True,
        editors=[editor("2022.3.22f1")])

    real_plan = planner.plan_steps
    calls = {"n": 0}

    def always_wants_vpm(found, pins, repo_root, **kwargs):
        # A planner that disagrees with its own verification: vpm gets
        # installed and verified, and it still asks for it.
        calls["n"] += 1
        steps = real_plan(found, pins, repo_root)
        if calls["n"] > 1 and not steps:
            return real_plan({**found, "vpm": probe.Found("vpm")},
                             pins, repo_root)
        return steps

    real_run = machine.run

    def run_and_install_vpm(argv, **kwargs):
        result = real_run(argv, **kwargs)
        if "tool" in argv and "install" in argv:
            machine.vpm_version = "0.1.31"
        return result

    original = bootstrap.planner.plan_steps
    bootstrap.planner.plan_steps = always_wants_vpm
    try:
        code, record = bootstrap.run(
            "bootstrap", pins_path=pins_file, repo_root=tmp_path,
            runner=run_and_install_vpm, exists=machine.exists,
            which=machine.which, list_editors=machine.list_editors,
            machine_env=machine.env, env={}, modules={})
    finally:
        bootstrap.planner.plan_steps = original

    assert code == bootstrap.EXIT_NOT_READY
    ran = [s["step"] for s in record["this_run"]["executed_steps"]]
    assert ran.count("vpm-cli") == 1        # exactly once, never a loop
    assert any("refusing to repeat" in reason
               for reason in record["outstanding"]["blocking_reasons"])
