"""A probe budget was applied to a 2.8 GB download, twice.

WHAT HAPPENED

`bootstrap.log`, 2026-08-31::

    [09:18:40Z] RUN  unity-editor: ...unity.exe install 2022.3.22f1
                                   --non-interactive --yes
    [09:23:40Z] EXIT unity-editor: 124          <- exactly 300s
    [09:48:00Z] RUN  unity-editor: ...
    [09:53:00Z] EXIT unity-editor: 124          <- exactly 300s

The editor is 2,812,392,448 bytes, measured by
`unity install 2022.3.22f1 --dry-run`. It cannot arrive in five minutes
on any ordinary connection. Both attempts were killed by this repo's own
wrapper.

THE CAUSE, IN ONE LINE

`run_command(argv, *, timeout=300.0, ...)` was the ONLY timeout in the
package, and `_execute` ran every step through it without passing one.
Five minutes is right for `winget list` and `vpm --version`. It is
catastrophic for a download, and nothing distinguished the two.

WHAT THESE TESTS HOLD

A question and a download do not get the same clock. Probes stay short
and bounded; installs get a budget of their own and stream their
progress so silence is never mistaken for a hang. An interruption
resumes rather than restarting. And a second bootstrap cannot start a
rival installer against a machine that is already busy.
"""
from __future__ import annotations

import json
import os
import sys
import time

from factory.vrchat import bootstrap
from factory.vrchat import plan as planner
from factory.vrchat import probe
from factory.vrchat import steps as step_defs
from factory.vrchat import unitycli
from factory.vrchat.state import RunLock

from .helpers import (CLI_VERSION, OFFICIAL_TEMPLATES, PINS,
                      PROGRAM_FILES_DOTNET, FakeMachine, editor,
                      write_manifest, write_project)

SDK8 = {PROGRAM_FILES_DOTNET: ["8.0.424"]}

#: What the pins say, and what the tests hold them to.
INSTALL_BUDGET = 14400.0
STEP_BUDGET = 900.0


def _machine(**kwargs):
    base = dict(dotnet_installs=SDK8, vpm_version="0.1.28",
                unity_cli=CLI_VERSION, templates=OFFICIAL_TEMPLATES,
                unity_licence="client_unavailable", hub=True, vcc=True)
    base.update(kwargs)
    return FakeMachine(**base)


def _observed(machine, tmp_path, pins=None):
    pins = pins or PINS
    dotnet = probe.probe_dotnet(pins, run=machine.run,
                                which=machine.which,
                                exists=machine.exists, env=machine.env)
    vpm = probe.probe_vpm(pins, run=machine.run, which=machine.which,
                          exists=machine.exists, env=machine.env,
                          repo_root=tmp_path, dotnet=dotnet)
    found = {
        "dotnet": dotnet, "vpm": vpm,
        "templates": probe.probe_templates(pins, vpm, run=machine.run,
                                           exists=machine.exists),
        "unity_cli": probe.probe_unity_cli(
            pins, run=machine.run, which=machine.which,
            exists=machine.exists, env=machine.env),
        "hub": probe.probe_hub(pins, vpm, run=machine.run,
                               exists=machine.exists),
        "unity": probe.probe_unity(pins, vpm, run=machine.run,
                                   list_editors=machine.list_editors),
    }
    for name in ("vcc", "vcc_installer", "project"):
        found[name] = probe.Found(name)
    return found


# =====================================================================
# The budget is on the step, and the step is not a probe
# =====================================================================

def test_the_pins_carry_the_budgets():
    import tomllib
    from pathlib import Path

    pins = tomllib.loads(
        (Path(bootstrap.REPO_ROOT) / "config" /
         "vrchat-environment.toml").read_text(encoding="utf-8"))["vrchat"]
    timeouts = pins["timeouts"]
    assert timeouts["probe_seconds"] == 300
    assert timeouts["step_seconds"] == 900
    assert timeouts["install_seconds"] == 14400
    assert timeouts["heartbeat_seconds"] == 30
    # The install budget must be far more than the five minutes that
    # killed it. Anything less is the same bug with a bigger number.
    assert timeouts["install_seconds"] > 20 * timeouts["probe_seconds"]


def test_the_editor_step_is_not_given_the_probe_budget(tmp_path):
    """The whole defect, as one assertion."""
    write_manifest(tmp_path)
    machine = _machine(editors=[])
    found = _observed(machine, tmp_path)
    step = next(s for s in planner.plan_steps(found, PINS, tmp_path)
                if s.id == "unity-editor")

    assert step.timeout == INSTALL_BUDGET
    assert step.timeout != probe.PROBE_TIMEOUT
    assert step.stream is True


def test_the_editor_step_really_receives_that_budget(tmp_path,
                                                     pins_file):
    """Declaring it is not enough -- the runner has to be handed it."""
    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = _machine(editors=[])
    bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    index = next(i for i, c in enumerate(machine.calls)
                 if c[1:3] == ["install", "2022.3.22f1"])
    assert machine.timeouts[index] == INSTALL_BUDGET
    assert machine.timeouts[index] != 300.0


def test_every_downloading_step_gets_the_install_budget():
    downloads = {
        "dotnet-sdk": step_defs.install_dotnet_sdk(PINS,
                                                   use_winget=False),
        "unity-cli": step_defs.install_unity_cli(PINS),
        "vcc": step_defs.install_vcc(PINS, "C:\\x\\setup.exe"),
    }
    for name, step in downloads.items():
        assert step.timeout == INSTALL_BUDGET, name
        assert step.stream is True, name


def test_ordinary_steps_get_the_ordinary_budget():
    call = step_defs.VpmCall(prefix=("vpm",), cwd="C:\\repo", usable=True)
    for step in (step_defs.install_templates(PINS, call),
                 step_defs.resolve_project(PINS, call, "C:\\p")):
        assert step.timeout == STEP_BUDGET
        assert step.stream is False


def test_quick_probes_keep_a_bounded_timeout(tmp_path):
    """Bounded, and short. A probe that hangs is a fault, not a wait."""
    assert probe.PROBE_TIMEOUT == 300.0

    write_manifest(tmp_path)
    machine = _machine(editors=[])
    _observed(machine, tmp_path)
    # Every probe call went out on the default -- none of them was
    # handed a four-hour budget by accident.
    assert machine.timeouts, "the probes did run"
    assert all(t is None for t in machine.timeouts)
    assert machine.streamed == []


# =====================================================================
# Streaming, so a long step is never silent
# =====================================================================

def test_a_long_step_streams_and_heartbeats(tmp_path, pins_file):
    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = _machine(editors=[])
    lines: list = []
    bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        writer=lines.append, env={}, modules={})

    assert any(c[1:3] == ["install", "2022.3.22f1"]
               for c in machine.streamed), "the editor step streamed"
    index = machine.calls.index(next(
        c for c in machine.calls if c[1:3] == ["install", "2022.3.22f1"]))
    assert machine.heartbeats[index] == 30.0
    # And the operator saw something.
    assert any("[fake] running" in line for line in lines)


def test_the_log_records_the_budget_it_used(tmp_path, pins_file):
    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = _machine(editors=[])
    bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    log = (tmp_path / "builds/_vrchat-env/bootstrap.log").read_text(
        encoding="utf-8")
    assert "BUDGET unity-editor: 14400s" in log
    assert "heartbeat 30s" in log


# =====================================================================
# The real runner: streams, bounds, and keeps its evidence apart
# =====================================================================

def test_the_streaming_runner_delivers_lines_as_they_arrive():
    seen: list = []
    script = "\n".join([
        "import sys,time",
        "for i in range(3):",
        "    print('out', i, flush=True)",
        "    print('err', i, file=sys.stderr, flush=True)",
        "    time.sleep(0.2)",
    ])
    started = time.monotonic()
    ran = probe.run_command(
        [sys.executable, "-c", script],
        on_line=lambda stream, text: seen.append(
            (time.monotonic() - started, stream, text)))

    assert ran.returncode == 0
    assert seen and seen[0][0] < 1.0, "the first line was not waited for"
    # stdout and stderr are kept APART. Merging them would have been a
    # third of the code and would have destroyed every piece of evidence
    # this repo builds on the difference.
    assert "out 0" in ran.stdout and "out 0" not in ran.stderr
    assert "err 0" in ran.stderr and "err 0" not in ran.stdout


def test_the_streaming_runner_heartbeats_through_silence():
    beats: list = []
    ran = probe.run_command(
        [sys.executable, "-c", "import time; time.sleep(1.5)"],
        heartbeat=0.3,
        on_line=lambda stream, text: beats.append((stream, text)))
    assert ran.returncode == 0
    heartbeats = [t for stream, t in beats if stream == "heartbeat"]
    assert len(heartbeats) >= 2
    assert "still running" in heartbeats[0]


def test_a_genuinely_hung_child_is_still_bounded():
    """No idle-kill, but not unbounded either."""
    started = time.monotonic()
    ran = probe.run_command(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        timeout=1.0, heartbeat=0.3, on_line=lambda s, t: None)
    assert ran.returncode == probe.TIMEOUT_RETURNCODE
    assert time.monotonic() - started < 15
    assert "timed out after 1.0s" in ran.stderr


def test_the_non_streaming_path_is_unchanged():
    ran = probe.run_command([sys.executable, "-c", "print('plain')"])
    assert ran.returncode == 0 and ran.stdout.strip() == "plain"
    ran = probe.run_command(
        [sys.executable, "-c", "import time; time.sleep(9)"], timeout=0.5)
    assert ran.returncode == probe.TIMEOUT_RETURNCODE


def test_a_missing_executable_is_127_on_both_paths():
    assert probe.run_command(["no-such-program-here"]).returncode == 127
    assert probe.run_command(["no-such-program-here"],
                             on_line=lambda s, t: None).returncode == 127


# =====================================================================
# Resume, so two killed attempts are not thrown away
# =====================================================================

def test_a_first_attempt_does_not_ask_to_resume(tmp_path):
    write_manifest(tmp_path)
    found = _observed(_machine(editors=[]), tmp_path)
    step = next(s for s in planner.plan_steps(found, PINS, tmp_path)
                if s.id == "unity-editor")
    assert "--resume" not in step.argv


def test_an_interrupted_attempt_resumes(tmp_path):
    """The CLI's own help offers it; two partial downloads deserve it."""
    write_manifest(tmp_path)
    machine = _machine(editors=[])
    dotnet = probe.probe_dotnet(PINS, run=machine.run,
                                which=machine.which,
                                exists=machine.exists, env=machine.env)
    found = _observed(machine, tmp_path)
    found["unity_cli"] = probe.probe_unity_cli(
        PINS, run=machine.run, which=machine.which,
        exists=machine.exists, env=machine.env, interrupted=True)
    assert dotnet.satisfied

    derived = found["unity_cli"].detail["editor_command"]
    assert "--resume" in derived["argv"]
    assert derived["resuming"] is True
    step = next(s for s in planner.plan_steps(found, PINS, tmp_path)
                if s.id == "unity-editor")
    assert "--resume" in step.argv
    # Still the exact pin, still unattended.
    assert "2022.3.22f1" in step.argv
    assert "--non-interactive" in step.argv


def test_history_decides_what_counts_as_interrupted():
    timeout = probe.TIMEOUT_RETURNCODE
    interrupted = [{"step": "unity-editor", "returncode": timeout}]
    assert unitycli.was_interrupted(interrupted, "unity-editor",
                                    timeout) is True
    # A clean failure has nothing to resume.
    assert unitycli.was_interrupted(
        [{"step": "unity-editor", "returncode": 1}],
        "unity-editor", timeout) is False
    # A success has nothing to resume either -- and only the LATEST
    # attempt counts, or a machine would resume forever.
    assert unitycli.was_interrupted(
        [{"step": "unity-editor", "returncode": timeout},
         {"step": "unity-editor", "returncode": 0}],
        "unity-editor", timeout) is False
    assert unitycli.was_interrupted([], "unity-editor", timeout) is False


def test_resume_is_only_offered_when_the_help_lists_it():
    caps = {"root": {"commands": ["install"]},
            "install": {"options": ["--yes"], "arguments": ["version"],
                        "global_options": ["--non-interactive"]}}
    derived = unitycli.derive_editor_argv(
        caps, PINS, interrupted=True,
        catalog=[{"version": "2022.3.22f1"}],
        dry_run={"success": True, "data": {"version": "2022.3.22f1"}})
    assert "--resume" not in derived["argv"]


def test_the_real_bootstrap_resumes_after_a_recorded_timeout(
        tmp_path, pins_file):
    """End to end: a 124 in history becomes `--resume` on the next run."""
    write_project(tmp_path)
    write_manifest(tmp_path)
    state_path = tmp_path / "builds/_vrchat-env/state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({
        "schema": "lb-env1-bootstrap-state/1", "gate": None,
        "history": [{"step": "unity-editor",
                     "returncode": probe.TIMEOUT_RETURNCODE,
                     "verified": False, "at_utc": "2026-08-31T09:23:40Z"}],
    }), encoding="utf-8")

    machine = _machine(editors=[])
    _, record = bootstrap.run(
        "plan", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    step = next(s for s in record["planned_steps"]
                if s["id"] == "unity-editor")
    assert "--resume" in step["argv"]
    assert step["timeout"] == INSTALL_BUDGET


# =====================================================================
# After an interruption: probe reality, do not blindly relaunch
# =====================================================================

def test_a_timeout_reprobes_and_stops_rather_than_relaunching(
        tmp_path, pins_file):
    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = _machine(editors=[])
    real_run = machine.run

    def timing_out(argv, **kwargs):
        if list(argv[1:3]) == ["install", "2022.3.22f1"]:
            if kwargs.get("on_line"):
                kwargs["on_line"]("stdout", "downloading...")
            from factory.vrchat.probe import Ran
            return Ran(tuple(argv), probe.TIMEOUT_RETURNCODE, "",
                       "timed out after 14400.0s")
        return real_run(argv, **kwargs)

    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=timing_out, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    assert code == bootstrap.EXIT_NOT_READY
    attempts = [s for s in record["this_run"]["executed_steps"]
                if s["step"] == "unity-editor"]
    assert len(attempts) == 1, "it must not relaunch inside one run"
    assert attempts[0]["verified"] is False
    # A fresh observation happened after the timeout -- the editor is
    # reported absent from the machine, not from the exit code.
    assert record["observed"]["unity_editor"]["version"] is None
    log = (tmp_path / "builds/_vrchat-env/bootstrap.log").read_text(
        encoding="utf-8")
    assert "TIMEOUT unity-editor" in log


# =====================================================================
# One installer at a time
# =====================================================================

def test_a_live_run_lock_refuses_a_second_bootstrap(tmp_path,
                                                    pins_file):
    write_project(tmp_path)
    write_manifest(tmp_path)
    lock_path = tmp_path / "builds/_vrchat-env/run.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(
        {"pid": os.getpid(), "mode": "bootstrap",
         "since_utc": "2026-08-31T09:18:40Z"}), encoding="utf-8")

    machine = _machine(editors=[])
    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    assert code == bootstrap.EXIT_NOT_READY
    assert record["this_run"]["executed_steps"] == []
    assert not any(c[1:3] == ["install", "2022.3.22f1"]
                   for c in machine.calls)
    assert any("another bootstrap is already running" in r
               for r in record["outstanding"]["blocking_reasons"])


def test_a_stale_run_lock_does_not_block_anything(tmp_path, pins_file):
    write_project(tmp_path)
    write_manifest(tmp_path)
    lock_path = tmp_path / "builds/_vrchat-env/run.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps({"pid": 999999, "mode": "bootstrap"}),
                         encoding="utf-8")

    machine = _machine(editors=[])
    _, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    assert record["this_run"]["executed_steps"]
    assert not any("already running" in r
                   for r in record["outstanding"]["blocking_reasons"])


def test_the_lock_is_released_even_when_a_step_explodes(tmp_path,
                                                        pins_file):
    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = _machine(editors=[])

    def exploding(argv, **kwargs):
        if list(argv[1:3]) == ["install", "2022.3.22f1"]:
            raise RuntimeError("boom")
        return machine.run(argv, **kwargs)

    try:
        bootstrap.run(
            "bootstrap", pins_path=pins_file, repo_root=tmp_path,
            runner=exploding, exists=machine.exists,
            which=machine.which, list_editors=machine.list_editors,
            machine_env=machine.env, env={}, modules={})
    except RuntimeError:
        pass
    assert not (tmp_path / "builds/_vrchat-env/run.lock").exists()
    assert RunLock(tmp_path / "builds/_vrchat-env/run.lock").holder() \
        is None


# =====================================================================
# The postcondition one step further on
# =====================================================================

def test_the_android_step_verifies_the_MODULE_not_the_editor(tmp_path):
    """`verifies="unity"` would report success for doing nothing.

    The editor is already satisfied when this step runs; only the module
    is missing. Checking the component would mark it verified, get it
    re-planned, and trip the loop guard -- the `vpm-templates` defect
    one step further on.
    """
    write_manifest(tmp_path)
    machine = _machine(unity_editor_installed=True,
                       editors=[editor("2022.3.22f1", android=False)])
    found = _observed(machine, tmp_path)
    step = next(s for s in planner.plan_steps(found, PINS, tmp_path)
                if s.id == "unity-android-module")

    assert step.verifies_detail == ("unity", "android_module")
    assert found["unity"].satisfied is True          # already true
    assert found["unity"].detail["android_module"] is False
    # So the finer check is the one that decides.
    assert bootstrap._verified(step, _ok(), found) is False


def test_the_android_step_is_verified_once_the_module_is_there(tmp_path):
    write_manifest(tmp_path)
    machine = _machine(unity_editor_installed=True,
                       editors=[editor("2022.3.22f1", android=False)])
    found = _observed(machine, tmp_path)
    step = next(s for s in planner.plan_steps(found, PINS, tmp_path)
                if s.id == "unity-android-module")

    installed = _machine(unity_editor_installed=True,
                         editors=[editor("2022.3.22f1", android=True)])
    after = _observed(installed, tmp_path)
    assert bootstrap._verified(step, _ok(), after) is True


def test_a_step_without_a_detail_check_is_unchanged(tmp_path):
    write_manifest(tmp_path)
    found = _observed(_machine(editors=[]), tmp_path)
    editor_step = next(s for s in planner.plan_steps(found, PINS,
                                                     tmp_path)
                       if s.id == "unity-editor")
    assert editor_step.verifies_detail is None
    assert bootstrap._verified(editor_step, _ok(), found) is False


def _ok():
    from factory.vrchat.probe import Ran
    return Ran(("x",), 0, "", "")


# =====================================================================
# The transition the fix exists to reach
# =====================================================================

def test_a_successful_editor_install_advances_to_module_discovery(
        tmp_path, pins_file):
    """Editor lands -> the CLI can be asked -> Android is derivable."""
    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = _machine(editors=[])
    real_run = machine.run

    def installing(argv, **kwargs):
        result = real_run(argv, **kwargs)
        if list(argv[1:3]) == ["install", "2022.3.22f1"]:
            # The editor now exists, without its Android module.
            machine.unity_editor_installed = True
            machine.editors = [editor("2022.3.22f1", android=False)]
        return result

    _, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=installing, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    ran = [s["step"] for s in record["this_run"]["executed_steps"]]
    assert "unity-editor" in ran
    assert ran.count("unity-editor") == 1
    assert record["observed"]["unity_editor"]["version"] == "2022.3.22f1"
    # And module discovery became possible in the same run.
    modules = record["observed"]["unity_cli"]["module_command"]
    assert modules["state"] == unitycli.MODULES_READY
    assert "--module" in modules["argv"]
