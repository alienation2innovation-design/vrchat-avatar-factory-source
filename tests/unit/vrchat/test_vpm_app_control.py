"""Windows refused to run VPM, and that must be a result, not a crash.

WHAT HAPPENED

`dotnet tool install --global vrchat.vpm.cli` succeeded on Gary's
machine: exit 0, version 0.1.28, log line and all. The very next thing
the bootstrap did was verify it by running `vpm.exe --version`, and
Windows App Control refused the launch:

    Code Integrity event 3077
    Process:      python.exe
    Blocked file: C:\\Users\\developer\\.dotnet\\tools\\vpm.exe
    Reason:       did not meet Enterprise signing level requirements or
                  violated Code Integrity policy
    Policy ID:    {0283ac0f-fff1-49ae-ada1-8a933130cad6}

`subprocess.run` raised `OSError [WinError 4551]`, which nothing caught.
It went straight through the probe, out of the orchestrator, and printed
a Python traceback at Gary -- losing the log line, the checkpoint, and
any chance of saying what had actually happened.

TWO THINGS ARE UNDER TEST HERE

**A refusal is evidence.** It is caught, shaped, and reported: which
executable, which argv, which working directory, which Windows error,
and where to see the policy's own record of the decision.

**The global shim is not authoritative.** A `vpm.exe` on disk is not
proof that vpm can run, because on this machine it demonstrably is not.
Every route is tried; the one that answers wins.

Nothing here weakens, edits or works around the policy, and no test
installs anything.
"""
from __future__ import annotations

import json

from factory.vrchat import bootstrap
from factory.vrchat import plan as planner
from factory.vrchat import probe
from factory.vrchat import vpm as vpm_mod

from .helpers import (CLI_VERSION, GLOBAL_SHIM, PINS, PROGRAM_FILES_DOTNET,
                      VPM_DLL, FakeMachine, editor, write_manifest,
                      write_project)

SDK8 = {PROGRAM_FILES_DOTNET: ["8.0.424"]}


def _dotnet(machine):
    return probe.probe_dotnet(PINS, run=machine.run, which=machine.which,
                              exists=machine.exists, env=machine.env)


def _vpm(machine, repo_root):
    return probe.probe_vpm(PINS, run=machine.run, which=machine.which,
                           exists=machine.exists, env=machine.env,
                           repo_root=repo_root, dotnet=_dotnet(machine))


# =====================================================================
# The global shim, usable and unusable
# =====================================================================

def test_a_usable_global_shim_is_still_reported(tmp_path):
    """Nothing here is anti-shim. It is anti-*assumption*."""
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28",
                          vpm_restored=False)
    found = _vpm(machine, tmp_path)          # no manifest in tmp_path
    assert found.satisfied is True
    assert found.version == "0.1.28"
    assert found.detail["mode"] == vpm_mod.MODE_GLOBAL_SHIM
    assert found.detail.get("policy_blocked") is not True


def test_a_blocked_global_shim_is_not_usable_and_does_not_raise(tmp_path):
    """Installed and runnable are different questions. This is the gap."""
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28",
                          vpm_restored=False,
                          vpm_blocked_modes=("global-shim",))
    found = _vpm(machine, tmp_path)          # no manifest, no local tool

    assert found.present is True             # the file is there
    assert found.satisfied is False          # and it cannot be run
    assert found.detail["policy_blocked"] is True

    route = found.detail["blocked_routes"][0]
    assert route["blocked"] is True
    assert route["attempted"] == GLOBAL_SHIM
    assert route["winerror"] == 4551
    assert route["policy_recognised"] is True
    assert "4551" in route["winerror_meaning"] or \
        "App Control" in route["winerror_meaning"]
    assert "CodeIntegrity" in route["guidance"]
    assert vpm_mod.MODE_GLOBAL_SHIM in route["source"]


def test_the_blocked_shim_never_becomes_the_planned_command(tmp_path):
    """A refused executable must not end up in anybody's argv."""
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28",
                          vpm_restored=False,
                          vpm_blocked_modes=("global-shim",))
    found = {"dotnet": _dotnet(machine), "vpm": _vpm(machine, tmp_path)}
    for name in ("templates", "unity_cli", "hub", "unity", "vcc",
                 "vcc_installer", "project"):
        found[name] = probe.Found(name)
    steps = planner.plan_steps(found, PINS, tmp_path)
    for step in steps:
        assert GLOBAL_SHIM not in step.argv
    # And the first thing planned is the repo-owned restore.
    assert steps[0].id == "vpm-cli"
    assert steps[0].argv[1:3] == ("tool", "restore")


# =====================================================================
# The repo-owned local tool
# =====================================================================

def test_the_local_tool_is_preferred_over_a_working_shim(tmp_path):
    """Even when the shim works, the pinned repo-owned route wins.

    Not a stylistic preference: the local tool is the one whose version
    this repo controls and whose execution creates no apphost.
    """
    write_manifest(tmp_path)
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28")
    found = _vpm(machine, tmp_path)
    assert found.satisfied is True
    assert found.detail["mode"] == vpm_mod.MODE_LOCAL_TOOL
    assert probe.vpm_prefix(found) == (
        PROGRAM_FILES_DOTNET, "tool", "run", "vpm")


def test_the_local_tool_runs_from_the_directory_holding_the_manifest(
        tmp_path):
    """cwd is load-bearing: the SDK finds the manifest by walking UP."""
    write_manifest(tmp_path)
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28")
    found = _vpm(machine, tmp_path)
    assert probe.vpm_cwd(found) == str(tmp_path)
    call = [c for c in machine.calls if c[1:4] == ["tool", "run", "vpm"]]
    assert call, "the local tool was never actually tried"
    assert machine.cwds[machine.calls.index(call[0])] == str(tmp_path)


def test_the_local_tool_survives_a_blocked_shim(tmp_path):
    """The whole point: the apphost is refused, the DLL route is not."""
    write_manifest(tmp_path)
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28",
                          vpm_blocked_modes=("global-shim",))
    found = _vpm(machine, tmp_path)
    assert found.satisfied is True
    assert found.detail["mode"] == vpm_mod.MODE_LOCAL_TOOL
    # And the blocked apphost was never launched at all. Preferring the
    # local tool is not merely a tidier answer -- it means the refused
    # executable is not run once per probe to rediscover that Windows
    # still refuses it.
    assert not any(c[0].lower().endswith("vpm.exe")
                   for c in machine.calls)


def test_a_refusal_survives_a_later_working_route(tmp_path):
    """A route that works must not erase a finding that is still true.

    Here the local tool is refused and the DLL route answers. The run
    succeeds -- and the refusal stays on the record, because "vpm works"
    and "App Control refused something" are both facts and Gary needs
    the second one.
    """
    write_manifest(tmp_path)
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28",
                          vpm_blocked_modes=("local-tool",))
    found = _vpm(machine, tmp_path)
    assert found.satisfied is True
    assert found.detail["mode"] == vpm_mod.MODE_DOTNET_DLL
    blocked = found.detail["blocked_routes"]
    assert len(blocked) == 1
    assert blocked[0]["invocation"]["mode"] == vpm_mod.MODE_LOCAL_TOOL
    assert blocked[0]["winerror"] == 4551


def test_the_manifest_pins_the_exact_version(tmp_path):
    manifest = vpm_mod.read_manifest(write_manifest(tmp_path).parent.parent)
    assert manifest["present"] is True
    assert manifest["package_id"] == "vrchat.vpm.cli"
    assert manifest["version"] == "0.1.28"
    assert manifest["commands"] == ["vpm"]
    assert len(manifest["sha256"]) == 64
    assert vpm_mod.manifest_matches_pin(manifest, PINS) is True


def test_a_manifest_that_disagrees_with_the_pin_is_named_not_used(
        tmp_path):
    """Floating to a version nobody chose is what pinning rules out."""
    write_manifest(tmp_path, version="0.1.99")
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28")
    found = _vpm(machine, tmp_path)
    assert "0.1.99" in found.detail["manifest_mismatch"]
    assert "0.1.28" in found.detail["manifest_mismatch"]


def test_the_repos_own_manifest_matches_the_repos_own_pin():
    """The checked-in file and the checked-in pin, against each other."""
    import tomllib
    from pathlib import Path

    root = Path(bootstrap.REPO_ROOT)
    pins = tomllib.loads(
        (root / "config" / "vrchat-environment.toml").read_text(
            encoding="utf-8"))["vrchat"]
    manifest = vpm_mod.read_manifest(root)
    assert manifest["present"] is True, "the repo has no .config manifest"
    assert vpm_mod.manifest_matches_pin(manifest, pins) is True
    # Byte-for-byte what the code would write, so the recorded sha256 is
    # reproducible rather than a property of one checkout.
    expected = vpm_mod.manifest_bytes(pins["vpm"]["package_id"],
                                      pins["vpm"]["version"])
    assert vpm_mod.manifest_path(root).read_bytes() == expected


# =====================================================================
# Everything blocked
# =====================================================================

def test_both_routes_blocked_is_structured_not_a_traceback(tmp_path):
    write_manifest(tmp_path)
    machine = FakeMachine(
        dotnet_installs=SDK8, vpm_version="0.1.28",
        vpm_blocked_modes=("global-shim", "local-tool", "dotnet-dll"))
    found = _vpm(machine, tmp_path)

    assert found.satisfied is False
    assert found.detail["policy_blocked"] is True
    modes = {r["invocation"]["mode"] for r in found.detail["blocked_routes"]}
    assert modes == {"local-tool", "dotnet-dll", "global-shim"}
    for route in found.detail["blocked_routes"]:
        assert route["winerror"] == 4551
        assert route["argv"]
        assert route["guidance"]
    # Every refusal names WHICH executable, so "vpm is blocked" can
    # never be confused with "the dotnet host is blocked".
    attempted = {r["attempted"] for r in found.detail["blocked_routes"]}
    assert GLOBAL_SHIM in attempted
    assert PROGRAM_FILES_DOTNET in attempted


def test_the_record_is_json_serialisable_when_everything_is_blocked(
        tmp_path, pins_file):
    """Evidence Gary cannot read is not evidence."""
    write_project(tmp_path)
    machine = FakeMachine(
        dotnet_installs=SDK8, vpm_version="0.1.28",unity_cli=CLI_VERSION,
        hub=True, vcc=True,
        editors=[editor("2022.3.22f1")],
        vpm_blocked_modes=("global-shim", "local-tool", "dotnet-dll"))
    code, record = bootstrap.run(
        "status", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    assert code == bootstrap.EXIT_NOT_READY
    text = json.dumps(record)
    assert "4551" in text
    assert record["observed"]["vpm_cli"]["policy_blocked"] is True
    from factory.vrchat import report as reporting
    lines = "\n".join(reporting.human_lines(record))
    assert "BLOCKED by App Control" in lines
    assert "WinError 4551" in lines


def test_no_oserror_escapes_the_runner():
    """The exact failure mode that reached Gary as a traceback."""
    def refusing_run(argv, *, timeout=300.0, env=None, cwd=None):
        import subprocess
        real = subprocess.run
        try:
            subprocess.run = _raise_4551
            return probe.run_command(argv, timeout=timeout, env=env,
                                     cwd=cwd)
        finally:
            subprocess.run = real

    ran = refusing_run(["C:\\nope\\vpm.exe", "--version"], cwd="C:\\x")
    assert ran.returncode == probe.BLOCKED_RETURNCODE
    assert ran.blocked["winerror"] == 4551
    assert ran.blocked["attempted"] == "C:\\nope\\vpm.exe"
    assert ran.blocked["cwd"] == "C:\\x"
    assert ran.blocked["policy_recognised"] is True
    assert "CodeIntegrity" in ran.blocked["guidance"]


def _raise_4551(*args, **kwargs):
    err = OSError("[WinError 4551] The file could not be run")
    err.winerror = 4551
    raise err


def test_a_child_refused_through_stderr_is_also_caught(tmp_path):
    """When `dotnet` is the one refused a child, all we get is text."""
    assert vpm_mod.looks_policy_blocked(
        "Program 'vpm.dll' failed: violated Code Integrity policy")
    assert vpm_mod.looks_policy_blocked(
        "Windows cannot verify the digital signature for this file")
    assert not vpm_mod.looks_policy_blocked("error NU1101: package not found")


# =====================================================================
# The fallback, and what it does and does not solve
# =====================================================================

def test_the_dll_route_is_used_when_the_sdk_runner_is_refused(tmp_path):
    write_manifest(tmp_path)
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28",
                          vpm_blocked_modes=("local-tool",))
    found = _vpm(machine, tmp_path)
    assert found.satisfied is True
    assert found.detail["mode"] == vpm_mod.MODE_DOTNET_DLL
    assert probe.vpm_prefix(found) == (PROGRAM_FILES_DOTNET, VPM_DLL)


def test_the_dll_route_is_pinned_to_the_exact_version(tmp_path):
    """It resolves the pinned version's DLL, never whatever is around."""
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28")
    dll = vpm_mod.find_tool_dll(PINS, machine.env, exists=machine.exists)
    assert dll["found"] is True
    assert dll["version"] == "0.1.28"
    assert "0.1.28" in dll["path"]
    for candidate in dll["searched"]:
        assert "0.1.28" in candidate
        # Never a temp directory, never a copy this code made.
        assert "\\Temp\\" not in candidate


def test_an_unrestored_package_offers_no_dll_route(tmp_path):
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version=None,
                          vpm_global_installed=False, vpm_restored=False)
    dll = vpm_mod.find_tool_dll(PINS, machine.env, exists=machine.exists)
    assert dll["found"] is False
    assert "tool restore" in dll["why"]


# =====================================================================
# The live probe Gary runs
# =====================================================================

def test_vpm_check_refuses_from_a_session(tmp_path, pins_file):
    """It restores a package, so it is execution, not observation."""
    write_project(tmp_path)
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28")
    code, record = bootstrap.vpm_check(
        pins_path=pins_file, repo_root=tmp_path, runner=machine.run,
        exists=machine.exists, which=machine.which,
        machine_env=machine.env, env={"CLAUDECODE": "1"}, modules={})
    assert code == bootstrap.EXIT_NOT_READY
    assert record["VPM_EXECUTION"] == "REFUSED"
    assert any("may not install software" in r for r in record["refusals"])
    assert machine.calls == [] or all(
        c[1:3] != ["tool", "restore"] for c in machine.calls)


def test_vpm_check_proves_the_three_steps_in_order(tmp_path, pins_file):
    write_manifest(tmp_path)
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version=None,
                          vpm_global_installed=False, vpm_restored=False)
    code, record = bootstrap.vpm_check(
        pins_path=pins_file, repo_root=tmp_path, runner=machine.run,
        exists=machine.exists, which=machine.which,
        machine_env=machine.env, env={}, modules={})

    assert code == bootstrap.EXIT_OK
    assert record["VPM_EXECUTION"] == "USABLE"
    assert [c["check"] for c in record["checks"]] == [
        "dotnet-host", "tool-restore", "tool-run-vpm"]
    assert all(c["ok"] for c in record["checks"])
    assert record["mode"] == vpm_mod.MODE_LOCAL_TOOL
    assert record["pinned"]["version"] == "0.1.28"
    assert len(record["manifest"]["sha256"]) == 64
    # Every check ran through the selected dotnet, from the repo root.
    for check in record["checks"]:
        assert check["argv"][0] == PROGRAM_FILES_DOTNET
        assert check["cwd"] == str(tmp_path)
    assert record["frozen_masters"]["unchanged_through_check"] is True


def test_vpm_check_reports_a_block_without_a_traceback(tmp_path,
                                                       pins_file):
    write_manifest(tmp_path)
    machine = FakeMachine(
        dotnet_installs=SDK8, vpm_version=None, vpm_global_installed=False,
        vpm_restored=False, vpm_blocked_modes=("local-tool",))
    code, record = bootstrap.vpm_check(
        pins_path=pins_file, repo_root=tmp_path, runner=machine.run,
        exists=machine.exists, which=machine.which,
        machine_env=machine.env, env={}, modules={})

    assert code == bootstrap.EXIT_NOT_READY
    assert record["VPM_EXECUTION"] == "BLOCKED"
    run_check = record["checks"][-1]
    assert run_check["check"] == "tool-run-vpm"
    assert run_check["ok"] is False
    assert run_check["blocked"]["winerror"] == 4551
    assert run_check["blocked"]["argv"][:4] == [
        PROGRAM_FILES_DOTNET, "tool", "run", "vpm"]
    # The fallback is analysed and reported, never silently attempted.
    assert record["fallback"]["considered"] == "dotnet <vpm.dll>"
    assert record["fallback"]["official"] is True
    assert "policy" in record["next_action"]
    assert "0283ac0f" in record["next_action"]
    json.dumps(record)                       # readable, not a traceback


def test_vpm_check_refuses_a_manifest_that_disagrees_with_the_pin(
        tmp_path, pins_file):
    write_manifest(tmp_path, version="0.1.99")
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28")
    code, record = bootstrap.vpm_check(
        pins_path=pins_file, repo_root=tmp_path, runner=machine.run,
        exists=machine.exists, which=machine.which,
        machine_env=machine.env, env={}, modules={})
    assert code == bootstrap.EXIT_NOT_READY
    assert record["VPM_EXECUTION"] == "BLOCKED"
    assert "0.1.99" in record["why"]
    assert not any(c[1:3] == ["tool", "restore"] for c in machine.calls)


def test_vpm_check_stops_before_unity(tmp_path, pins_file):
    """A vpm that cannot run makes every later step meaningless."""
    write_manifest(tmp_path)
    machine = FakeMachine(
        dotnet_installs=SDK8, vpm_version=None, vpm_global_installed=False,
        vpm_restored=False, vpm_blocked_modes=("local-tool",))
    bootstrap.vpm_check(
        pins_path=pins_file, repo_root=tmp_path, runner=machine.run,
        exists=machine.exists, which=machine.which,
        machine_env=machine.env, env={}, modules={})
    joined = [" ".join(c) for c in machine.calls]
    assert not any("install unity" in c for c in joined)
    assert not any("install hub" in c for c in joined)
    # `winget list` is a read-only question and the Unity CLI probe asks
    # it. What must never happen here is a winget INSTALL.
    assert not any(c[:2] == ["winget", "install"] for c in machine.calls)


# =====================================================================
# Rerun and resume
# =====================================================================

def test_a_rerun_after_a_successful_restore_does_not_restore_again(
        tmp_path, pins_file):
    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28",
                          unity_cli=CLI_VERSION, hub=True, vcc=True,
                          editors=[editor("2022.3.22f1")])
    code, record = bootstrap.run(
        "plan", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    assert code == bootstrap.EXIT_OK
    assert record["planned_steps"] == []
    assert record["observed"]["vpm_cli"]["mode"] == vpm_mod.MODE_LOCAL_TOOL


def test_an_interrupted_run_resumes_at_the_restore(tmp_path, pins_file):
    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version=None,
                          vpm_global_installed=False, vpm_restored=False,
                          unity_cli=CLI_VERSION, hub=True, vcc=True,
                          editors=[editor("2022.3.22f1")])
    _, record = bootstrap.run(
        "plan", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    assert [s["id"] for s in record["planned_steps"]][0] == "vpm-cli"
    step = record["planned_steps"][0]
    assert step["argv"][1:3] == ["tool", "restore"]
    assert step["cwd"] == str(tmp_path)
    assert step["detail"]["version"] == "0.1.28"


def test_the_bootstrap_stops_when_a_step_is_refused_by_policy(
        tmp_path, pins_file):
    """Blocked is not "failed" -- it never started, and Unity is not next."""
    write_manifest(tmp_path)
    machine = FakeMachine(
        dotnet_installs=SDK8, vpm_version="0.1.28",
        vpm_blocked_modes=("local-tool", "dotnet-dll", "global-shim"),
        hub=False, vcc=True, editors=[])
    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    assert code == bootstrap.EXIT_NOT_READY
    assert record["observed"]["vpm_cli"]["policy_blocked"] is True
    joined = [" ".join(c) for c in machine.calls]
    assert not any("install unity" in c for c in joined)


# =====================================================================
# Security: nothing here touches policy
# =====================================================================

def test_no_source_file_tries_to_change_windows_policy():
    """A grep, deliberately: the strongest guarantee is not writing it."""
    from pathlib import Path

    forbidden = ("Set-RuleOption", "ConvertFrom-CIPolicy", "CiTool",
                 "signtool", "bcdedit", "HKEY_LOCAL_MACHINE",
                 "SiPolicy", "testsigning", "DeviceGuard")
    for path in (Path(bootstrap.REPO_ROOT) / "factory" / "vrchat").glob(
            "*.py"):
        text = path.read_text(encoding="utf-8")
        for needle in forbidden:
            assert needle not in text, f"{path.name} mentions {needle}"


def test_the_pinned_package_source_is_official():
    import tomllib
    from pathlib import Path

    pins = tomllib.loads(
        (Path(bootstrap.REPO_ROOT) / "config" /
         "vrchat-environment.toml").read_text(encoding="utf-8"))["vrchat"]
    assert pins["vpm"]["package_source"] == \
        "https://api.nuget.org/v3/index.json"
    assert pins["vpm"]["package_id"] == "vrchat.vpm.cli"


# =====================================================================
# `vpm check hub` exits 0 either way -- measured, not assumed
# =====================================================================

def test_vpm_check_hub_exits_zero_when_the_hub_is_missing(tmp_path):
    """The live finding, pinned so it cannot come back.

        > vpm check hub
        [INF] Could not find Unity Hub, please install it.
        exit 0

    Reading the exit code reported a Unity Hub that does not exist,
    which would have skipped the Hub install and then failed at the
    editor step with something unrelated-looking.
    """
    write_manifest(tmp_path)
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28",
                          hub=False)
    vpm = _vpm(machine, tmp_path)
    ran = machine.run(probe.vpm_argv(vpm, "check", "hub"))
    assert ran.returncode == 0                       # exit code says fine
    assert "could not find unity hub" in ran.stdout.lower()

    found = probe.probe_hub(PINS, vpm, run=machine.run,
                            exists=machine.exists)
    assert found.satisfied is False                  # the OUTPUT decides
    assert "reported the hub missing" in found.detail["why"]


def test_a_hub_vpm_does_not_deny_is_still_checked_on_disk(tmp_path):
    """Fail closed: the CLI can report absence, never conjure presence."""
    write_manifest(tmp_path)
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28",
                          hub=False)
    vpm = _vpm(machine, tmp_path)

    def silent_run(argv, **kwargs):
        if "check" in argv and "hub" in argv:
            # Exit 0, and says nothing either way.
            from factory.vrchat.probe import Ran
            return Ran(tuple(argv), 0, "\n", "")
        return machine.run(argv, **kwargs)

    found = probe.probe_hub(PINS, vpm, run=silent_run,
                            exists=machine.exists)
    assert found.satisfied is False
    assert "no Unity Hub executable" in found.detail["why"]


def test_a_hub_that_is_really_there_is_reported(tmp_path):
    write_manifest(tmp_path)
    machine = FakeMachine(dotnet_installs=SDK8, vpm_version="0.1.28",
                          hub=True)
    vpm = _vpm(machine, tmp_path)
    found = probe.probe_hub(PINS, vpm, run=machine.run,
                            exists=machine.exists)
    assert found.satisfied is True
    assert "Unity Hub" in found.path
