"""The orchestrator: refusals, gates, resume, idempotence, provenance.

Nothing here installs anything. The runner is a fake, and the one test
that proves execution is refused under pytest relies on the refusal
itself rather than on nobody having wired a real runner in.
"""
from __future__ import annotations

import json

import pytest

from factory.vrchat import bootstrap
from factory.vrchat import plan as planner
from factory.vrchat import report as reporting
from factory.vrchat.state import BootstrapState
from factory.vrchat.steps import GATE_UNITY_LICENCE

from .helpers import (CLI_VERSION, FakeMachine, editor,
                      launching_step, write_project)


def ready_machine():
    return FakeMachine(dotnet_sdks=["8.0.404"], vpm_version="0.1.31",
                       unity_cli=CLI_VERSION, hub=True, vcc=True,
                       editors=[editor("2022.3.22f1")])


# ------------------------------------------------------------ refusals

def test_execution_is_refused_when_a_session_is_driving():
    reasons = bootstrap.execution_refusals(
        env={"CLAUDECODE": "1"}, modules={})
    assert reasons
    assert "may not install software" in reasons[0]
    assert "ordinary PowerShell" in reasons[0]


def test_execution_is_refused_under_pytest():
    reasons = bootstrap.execution_refusals(
        env={}, modules={"pytest": object()})
    assert any("test session" in r for r in reasons)


def test_an_ordinary_shell_is_allowed():
    assert bootstrap.execution_refusals(env={}, modules={}) == []


def test_bootstrap_under_a_session_reports_blocked_and_runs_nothing(
        tmp_path, pins_file):
    machine = FakeMachine()
    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors,
        env={'CLAUDECODE': '1'}, modules={})
    assert code == bootstrap.EXIT_NOT_READY
    assert record["VRCHAT_ENVIRONMENT"] == "BLOCKED"
    assert any("may not install software" in r
               for r in record["outstanding"]["blocking_reasons"])
    # Probing is allowed; installing is not. Only read-only commands ran.
    assert not any("install" in " ".join(c) for c in machine.calls)


def test_status_is_allowed_even_under_a_session(tmp_path, pins_file):
    machine = ready_machine()
    write_project(tmp_path)
    code, record = bootstrap.run(
        "status", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors,
        env={'CLAUDECODE': '1'}, modules={})
    assert code == bootstrap.EXIT_OK
    assert record["VRCHAT_ENVIRONMENT"] == "READY"


# ------------------------------------------------------- already ready

def test_a_ready_machine_reports_ready_and_changes_nothing(
        tmp_path, pins_file):
    machine = ready_machine()
    write_project(tmp_path)
    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors,
        env={}, modules={})
    assert code == bootstrap.EXIT_OK
    assert record["VRCHAT_ENVIRONMENT"] == "READY"
    assert record["this_run"]["executed_steps"] == []
    # Nothing was INSTALLED. Note that the Unity CLI probe does run
    # `unity install --help` to derive syntax -- reading a help page is
    # not an install, and the difference is what this asserts.
    for call in machine.calls:
        assert call[:2] != ["winget", "install"]
        assert call[1:3] != ["tool", "install"]
        # `unity install <v> --dry-run` and `--list-components` are
        # questions, not installs, and so is a help page. What must
        # never appear is a bare install.
        if "install" in call:
            assert ("--help" in call or "--dry-run" in call
                    or "--list-components" in call), call


def test_rerunning_a_ready_machine_gives_the_same_state(
        tmp_path, pins_file):
    machine = ready_machine()
    write_project(tmp_path)
    first = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors,
        env={}, modules={})[1]
    second = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors,
        env={}, modules={})[1]
    assert first["VRCHAT_ENVIRONMENT"] == second["VRCHAT_ENVIRONMENT"]
    assert first["observed"] == second["observed"]


# --------------------------------------------------------- human gates

def _plan_with_a_launch(found, pins, repo_root, **kwargs):
    """A plan whose only step actually starts the Editor.

    No bootstrap step launches Unity today, so the gate machinery is
    exercised against the kind of step the gate is FOR. This calls the
    real `_apply_licence_gate`, so what is under test is the planner's
    decision, not a hand-written gate.
    """
    return planner._apply_licence_gate([launching_step()], found)


def _run_with_a_launch(machine, tmp_path, pins_file, command="bootstrap"):
    original = bootstrap.planner.plan_steps
    bootstrap.planner.plan_steps = _plan_with_a_launch
    try:
        return bootstrap.run(
            command, pins_path=pins_file, repo_root=tmp_path,
            runner=machine.run, exists=machine.exists,
            which=machine.which, list_editors=machine.list_editors,
            machine_env=machine.env, env={}, modules={})
    finally:
        bootstrap.planner.plan_steps = original


def test_the_run_stops_at_the_licence_gate_with_the_checkpoint_written(
        tmp_path, pins_file):
    """The checkpoint must exist BEFORE the stop, not after it."""
    write_project(tmp_path)
    machine = FakeMachine(dotnet_sdks=["8.0.404"], vpm_version="0.1.31",
                          unity_cli=CLI_VERSION, hub=True, vcc=True,
                          unity_licence="no_license",
                          editors=[editor("2022.3.22f1")])
    code, record = _run_with_a_launch(machine, tmp_path, pins_file)

    assert code == bootstrap.EXIT_NOT_READY
    gate = record["outstanding"]["current_gate"]
    assert gate["gate"] == GATE_UNITY_LICENCE
    assert "Unity Hub" in gate["action"]

    state = BootstrapState(tmp_path / "builds/_vrchat-env/state.json")
    assert state.gate is not None
    assert state.gate["step"] == "unity-launch"
    # It stopped rather than running the gated command.
    assert not any(c[:2] == ["unity", "open"] for c in machine.calls)


def test_the_report_offers_exactly_one_action(tmp_path, pins_file):
    write_project(tmp_path)
    machine = FakeMachine(dotnet_sdks=["8.0.404"], vpm_version="0.1.31",
                          unity_cli=CLI_VERSION, hub=True, vcc=True,
                          unity_licence="no_license",
                          editors=[editor("2022.3.22f1")])
    record = _run_with_a_launch(machine, tmp_path, pins_file)[1]
    lines = reporting.human_lines(record)
    assert sum(1 for line in lines if "ONE THING TO DO" in line) == 1
    assert any("run the same command again" in line.lower()
               for line in lines)


def test_the_gate_clears_once_the_human_has_done_the_thing(
        tmp_path, pins_file):
    """Resume is by re-probing, not by trusting the checkpoint."""
    write_project(tmp_path)
    blocked = FakeMachine(dotnet_sdks=["8.0.404"], vpm_version="0.1.31",
                          unity_cli=CLI_VERSION, hub=True, vcc=True,
                          unity_licence="no_license",
                          editors=[editor("2022.3.22f1")])
    _run_with_a_launch(blocked, tmp_path, pins_file)
    state = BootstrapState(tmp_path / "builds/_vrchat-env/state.json")
    assert state.gate is not None

    # Gary activates the licence. The next run re-probes and carries on.
    licensed = FakeMachine(dotnet_sdks=["8.0.404"],
                           vpm_version="0.1.31",
                           unity_cli=CLI_VERSION, hub=True, vcc=True,
                           unity_licence="valid",
                           editors=[editor("2022.3.22f1")])
    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=licensed.run, exists=licensed.exists,
        which=licensed.which, list_editors=licensed.list_editors,
        machine_env=licensed.env, env={}, modules={})
    assert code == bootstrap.EXIT_OK
    assert record["VRCHAT_ENVIRONMENT"] == "READY"
    assert BootstrapState(
        tmp_path / "builds/_vrchat-env/state.json").gate is None


def test_a_stale_gate_clears_on_replan_without_touching_state_json(
        tmp_path, pins_file):
    """The deadlock's other half.

    A gate written by an earlier, wrong design used to survive every
    rerun -- the old code only cleared one when the plan was completely
    empty. So `unity_licence` sat in state.json telling Gary to activate
    a licence he had already activated, with no way out but deleting the
    file by hand.
    """
    import json

    state_path = tmp_path / "builds/_vrchat-env/state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({
        "schema": "lb-env1-bootstrap-state/1", "history": [],
        "gate": {"step": "unity-editor", "gate": "unity_licence",
                 "action": "Open Unity Hub, sign in, and activate...",
                 "since_utc": "2026-08-31T04:00:00Z"}}),
        encoding="utf-8")
    assert BootstrapState(state_path).gate is not None

    write_project(tmp_path)
    # A machine that still has no editor -- so the plan is NOT empty.
    machine = FakeMachine(dotnet_sdks=["8.0.404"], vpm_version="0.1.31",
                          unity_cli=CLI_VERSION, hub=True, vcc=True,
                          editors=[])
    code, record = bootstrap.run(
        "plan", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    assert record["planned_steps"], "the plan is not empty"
    assert BootstrapState(state_path).gate is None
    assert record["outstanding"]["current_gate"] is None


# ------------------------------------------------------ interrupted run

def test_an_interrupted_run_resumes_from_the_machine_not_the_file(
        tmp_path, pins_file):
    """A checkpoint claiming success cannot make an absent thing present."""
    state_path = tmp_path / "builds/_vrchat-env/state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = BootstrapState(state_path)
    state.data["history"] = [
        {"step": "unity-editor", "verified": True, "at_utc": "x"}]
    state.save()

    write_project(tmp_path)
    machine = FakeMachine(dotnet_sdks=["8.0.404"], vpm_version="0.1.31",
                          unity_cli=CLI_VERSION, hub=True,
                          vcc=True, editors=[])   # no editor
    record = bootstrap.run(
        "status", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors,
        env={}, modules={})[1]
    assert record["VRCHAT_ENVIRONMENT"] == "BLOCKED"
    assert "unity-editor" in record["outstanding"]["steps"]


def test_a_corrupt_checkpoint_does_not_stop_the_run(tmp_path, pins_file):
    state_path = tmp_path / "builds/_vrchat-env/state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text("{not json", encoding="utf-8")
    write_project(tmp_path)
    _m = ready_machine()
    code, record = bootstrap.run(
        "status", pins_path=pins_file, repo_root=tmp_path,
        runner=_m.run, exists=_m.exists, which=_m.which,
        list_editors=_m.list_editors,
        env={}, modules={})
    assert code == bootstrap.EXIT_OK
    assert record["VRCHAT_ENVIRONMENT"] == "READY"


# ------------------------------------------------------------ execution

def test_a_successful_run_executes_and_verifies_each_step(
        tmp_path, pins_file):
    """Only vpm is missing, and restoring it makes the fake report it."""
    write_project(tmp_path)
    machine = FakeMachine(dotnet_sdks=["8.0.404"], vpm_version=None,
                          vpm_global_installed=False, vpm_restored=False,
                          unity_cli=CLI_VERSION, hub=True, vcc=True,
                          editors=[editor("2022.3.22f1")])

    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists,
        which=machine.which, list_editors=machine.list_editors,
        machine_env=machine.env, env={}, modules={})
    assert code == bootstrap.EXIT_OK
    assert record["VRCHAT_ENVIRONMENT"] == "READY"
    assert record["this_run"]["executed_steps"] == [
        {"step": "vpm-cli", "returncode": 0, "verified": True}]
    assert record["observed"]["vpm_cli"]["version"] == "0.1.28"
    # Restored, not installed globally: no apphost was created, which is
    # the whole reason this step changed shape.
    restore = next(argv for argv in machine.calls
                   if argv[1:3] == ["tool", "restore"])
    assert restore[0] == "C:\\Program Files\\dotnet\\dotnet.exe"
    assert not any("--global" in argv for argv in machine.calls)


def test_a_step_that_does_not_take_effect_stops_and_says_so(
        tmp_path, pins_file):
    """Exit code 0 is not proof. The probe is."""
    write_project(tmp_path)
    machine = FakeMachine(dotnet_sdks=["8.0.404"], vpm_version=None,
                          vpm_global_installed=False, vpm_restored=False,
                          restore_effective=False,   # exits 0, does nothing
                          unity_cli=CLI_VERSION, hub=True, vcc=True,
                          editors=[editor("2022.3.22f1")])
    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    assert code == bootstrap.EXIT_NOT_READY
    assert any("did not satisfy its check" in r
               for r in record["outstanding"]["blocking_reasons"])


# ------------------------------------------------- frozen Beeruz safety

def test_the_frozen_artefacts_are_checked_before_and_after(
        tmp_path, pins_file):
    write_project(tmp_path)
    _m = ready_machine()
    record = bootstrap.run(
        "status", pins_path=pins_file, repo_root=tmp_path,
        runner=_m.run, exists=_m.exists, which=_m.which,
        list_editors=_m.list_editors,
        env={}, modules={})[1]
    frozen = record["frozen_masters"]
    assert "before" in frozen and "after" in frozen
    assert frozen["unchanged_through_bootstrap"] is True


def test_the_real_frozen_masters_artefacts_are_unchanged():
    """Against the actual repo, not a tmp_path."""
    frozen = bootstrap._guard_frozen(bootstrap.REPO_ROOT)
    if frozen.get("note"):
        pytest.skip("no frozen work directory on this machine")
    assert frozen["checked"] == 8
    assert frozen["unchanged"] is True


# ----------------------------------------------------------- provenance

def test_the_report_never_carries_a_credential(tmp_path, pins_file):
    write_project(tmp_path)
    _m = ready_machine()
    record = bootstrap.run(
        "status", pins_path=pins_file, repo_root=tmp_path,
        runner=_m.run, exists=_m.exists, which=_m.which,
        list_editors=_m.list_editors,
        env={}, modules={})[1]
    blob = json.dumps(record)
    assert "password" not in blob.lower()

    # The detector is shape-based, so these are the shapes a bootstrap
    # could actually leak: a signed download URL and a bearer header.
    scrubbed = reporting.scrub({
        "signed": "https://cdn.example.com/unity.exe?sig=abc&exp=123",
        "auth": "Bearer aGVsbG8td29ybGQtdG9rZW4xMjM0",
        "fine": "2022.3.22f1",
    })
    assert scrubbed["signed"].startswith("<dropped:")
    assert scrubbed["auth"].startswith("<dropped:")
    assert scrubbed["fine"] == "2022.3.22f1"


def test_a_credential_inside_a_list_is_dropped_too():
    """argv arrays and stdout tails are lists, and this record is full
    of both. Checking only dict values missed every one of them."""
    scrubbed = reporting.scrub({
        "argv": ["powershell", "-Command",
                 "iwr 'https://x.example/i.ps1?token=abc' -OutFile z"],
        "nested": [{"stdout": "Bearer aGVsbG8td29ybGQtdG9rZW4xMjM0"}],
    })
    assert scrubbed["argv"][2].startswith("<dropped:")
    assert scrubbed["argv"][0] == "powershell"
    assert scrubbed["nested"][0]["stdout"].startswith("<dropped:")


def test_scrubbing_a_bare_credential_string_works():
    dropped = reporting.scrub("Bearer aGVsbG8td29ybGQtdG9rZW4xMjM0")
    assert dropped.startswith("<dropped:")
    assert reporting.scrub("2022.3.22f1") == "2022.3.22f1"


def test_observed_versions_are_not_copied_from_the_pins(tmp_path,
                                                        pins_file):
    """A pin echoed back as an observation would be a tautology."""
    write_project(tmp_path, unity="2022.3.22f1")
    machine = ready_machine()
    record = bootstrap.run(
        "status", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors,
        env={}, modules={})[1]
    assert record["pins"]["unity"] == "2022.3.22f1"
    assert record["observed"]["unity_editor"]["version"] == "2022.3.22f1"
    # Now break the machine: the pin must not change, the observation must.
    machine.editors = []
    record2 = bootstrap.run(
        "status", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors,
        env={}, modules={})[1]
    assert record2["pins"]["unity"] == "2022.3.22f1"
    assert record2["observed"]["unity_editor"]["version"] is None


def test_the_report_and_checkpoint_are_written_where_it_says(
        tmp_path, pins_file):
    write_project(tmp_path)
    _m = ready_machine()
    record = bootstrap.run(
        "status", pins_path=pins_file, repo_root=tmp_path,
        runner=_m.run, exists=_m.exists, which=_m.which,
        list_editors=_m.list_editors,
        env={}, modules={})[1]
    evidence = record["evidence"]
    from pathlib import Path
    assert Path(evidence["report"]).is_file()
    written = json.loads(Path(evidence["report"]).read_text(
        encoding="utf-8"))
    assert written["VRCHAT_ENVIRONMENT"] == "READY"


# ----------------------------------------------------------------- pins

def test_a_missing_pins_file_is_refused_not_guessed(tmp_path):
    with pytest.raises(bootstrap.BootstrapRefused, match="cannot read"):
        bootstrap.load_pins(tmp_path / "nope.toml")


def test_an_incomplete_pins_file_is_refused(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text('[vrchat]\nverified_utc = "x"\n', encoding="utf-8")
    with pytest.raises(bootstrap.BootstrapRefused, match="missing"):
        bootstrap.load_pins(path)


def test_the_shipped_pins_load_and_pin_the_supported_unity():
    pins = bootstrap.load_pins()
    assert pins["unity"]["version"] == "2022.3.22f1"
    assert pins["dotnet"]["sdk_major"] == 8
    assert set(pins["project"]["required_packages"]) == {
        "com.vrchat.base", "com.vrchat.avatars"}
    assert pins["unity"]["source"].startswith("https://creators.vrchat.com")


def test_the_pins_carry_their_provenance():
    """A pin with no source is a guess that has been written down."""
    pins = bootstrap.load_pins()
    assert pins["verified_utc"]
    assert pins["verified_by"]
    for section in ("unity", "dotnet", "vpm"):
        assert pins[section]["source"].startswith("https://")
