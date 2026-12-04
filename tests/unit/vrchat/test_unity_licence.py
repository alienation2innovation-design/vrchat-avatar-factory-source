"""The licence gate was in the wrong place, and it deadlocked the machine.

WHAT THE MACHINE SAID

    unity --format json --no-banner auth status
    {"success":true,"loggedIn":true,"sessionState":"fresh",
     "mode":"oauth"}

    unity --format json --no-banner license status
    {"success":false,"code":"LICENSING_CLIENT_UNAVAILABLE",
     "message":"Can't reach the Unity licensing client. Check your
      connection and try again."}

**with a Unity Personal licence already activated through Unity Hub.**

WHAT THE BOOTSTRAP DID WITH THAT

The editor install step carried `human_gate=GATE_UNITY_LICENCE`, and
`_execute` stops before running any step that carries a gate. So:

    editor absent -> plan `unity-editor` -> it has a gate -> write the
    gate, stop, execute ZERO steps -> editor still absent -> ...

forever. And the persisted gate could not clear itself, because the old
code only cleared one when the plan was completely empty -- which it
never was, since the editor was never installed. The instruction printed
each time was "activate a Unity licence", which Gary had already done.

THE TWO MISTAKES, NAMED

**A licence is not a precondition for a download.** Unity's CLI installs
editors on its own; a licence is what the Editor needs when it RUNS. The
gate belongs in front of the first operation that launches one.

**"I cannot reach the licensing client" is not "you have no licence".**
Collapsing those two told Gary to redo something that was already done,
and hid the real fault.
"""
from __future__ import annotations

from factory.vrchat import bootstrap
from factory.vrchat import plan as planner
from factory.vrchat import probe
from factory.vrchat import unitycli
from factory.vrchat.state import BootstrapState
from factory.vrchat.steps import (GATE_UNITY_ACCOUNT, GATE_UNITY_LICENCE,
                                  GATE_UNITY_LICENSING_CLIENT)

from .helpers import (CLI_VERSION, OFFICIAL_TEMPLATES, PINS,
                      PROGRAM_FILES_DOTNET, FakeMachine, editor,
                      launching_step, measured_pins, write_manifest,
                      write_project)

SDK8 = {PROGRAM_FILES_DOTNET: ["8.0.424"]}


def _machine(**kwargs):
    base = dict(dotnet_installs=SDK8, vpm_version="0.1.28",
                unity_cli=CLI_VERSION, templates=OFFICIAL_TEMPLATES)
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


def _licence(machine):
    found = probe.probe_unity_cli(PINS, run=machine.run,
                                  which=machine.which,
                                  exists=machine.exists,
                                  env=machine.env)
    return found.detail["licence"]


# =====================================================================
# Six states, and one of them is never the other
# =====================================================================

def test_client_unavailable_is_never_labelled_no_license():
    """The whole defect in one assertion."""
    verdict = _licence(_machine(unity_licence="client_unavailable"))
    assert verdict["state"] == unitycli.LICENCE_CLIENT_UNAVAILABLE
    assert verdict["state"] != unitycli.LICENCE_NONE
    assert verdict["code"] == "LICENSING_CLIENT_UNAVAILABLE"
    assert "NOT that a licence is missing" in verdict["why"]


def test_a_valid_licence():
    verdict = _licence(_machine(unity_licence="valid"))
    assert verdict["state"] == unitycli.LICENCE_VALID
    assert verdict["licences"]


def test_a_genuinely_absent_licence():
    verdict = _licence(_machine(unity_licence="no_license"))
    assert verdict["state"] == unitycli.LICENCE_NONE
    assert "reported no licence" in verdict["why"]


def test_not_signed_in():
    verdict = _licence(_machine(unity_licence="unauthenticated"))
    assert verdict["state"] == unitycli.LICENCE_UNAUTHENTICATED
    assert "not signed in" in verdict["why"]


def test_a_cli_that_cannot_answer_at_all():
    verdict = _licence(_machine(unity_licence="unsupported"))
    assert verdict["state"] == unitycli.LICENCE_UNSUPPORTED
    assert "not observable" in verdict["why"]


def test_an_unreadable_answer_is_unknown_not_absent():
    verdict = unitycli.classify_licence({"loggedIn": True}, None)
    assert verdict["state"] == unitycli.LICENCE_UNKNOWN
    assert verdict["state"] != unitycli.LICENCE_NONE


def test_every_client_unavailable_code_is_recognised():
    for code in unitycli.CLIENT_UNAVAILABLE_CODES:
        verdict = unitycli.classify_licence(
            {"loggedIn": True}, {"success": False, "code": code})
        assert verdict["state"] == unitycli.LICENCE_CLIENT_UNAVAILABLE


# =====================================================================
# Installing is not gated. That is the fix.
# =====================================================================

def test_the_editor_installs_while_the_licensing_client_is_unreachable(
        tmp_path):
    """The exact live machine: signed in, client unreachable, no editor."""
    write_manifest(tmp_path)
    machine = _machine(unity_licence="client_unavailable", editors=[],
                       hub=True, vcc=True)
    found = _observed(machine, tmp_path)
    assert found["unity_cli"].detail["licence"]["state"] == \
        unitycli.LICENCE_CLIENT_UNAVAILABLE

    steps = planner.plan_steps(found, PINS, tmp_path)
    editor_step = next(s for s in steps if s.id == "unity-editor")
    assert editor_step.human_gate is None
    assert editor_step.argv[1:3] == ("install", "2022.3.22f1")
    assert "--non-interactive" in editor_step.argv


def test_no_licence_at_all_still_does_not_block_the_download(tmp_path):
    write_manifest(tmp_path)
    machine = _machine(unity_licence="no_license", editors=[], hub=True)
    found = _observed(machine, tmp_path)
    editor_step = next(s for s in planner.plan_steps(found, PINS, tmp_path)
                       if s.id == "unity-editor")
    assert editor_step.human_gate is None


def test_module_discovery_and_android_come_before_any_launch_gate(
        tmp_path):
    """Android support is installed, not launched. No gate belongs on it."""
    write_manifest(tmp_path)
    machine = _machine(unity_licence="no_license",
                       unity_editor_installed=True, hub=True,
                       editors=[editor("2022.3.22f1", android=False)])
    found = _observed(machine, tmp_path)
    steps = planner.plan_steps(found, PINS, tmp_path)
    android = next(s for s in steps if s.id == "unity-android-module")
    assert android.human_gate is None
    assert android.launches_editor is False
    assert android.argv[1] == "install-modules"
    assert "--module" in android.argv


def test_the_whole_run_executes_steps_instead_of_gating(
        tmp_path, pins_file):
    """ZERO steps executed was the symptom. This is the counter-proof."""
    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = _machine(unity_licence="client_unavailable", hub=True,
                       vcc=True, editors=[])
    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    executed = [s["step"] for s in record["this_run"]["executed_steps"]]
    assert "unity-editor" in executed
    assert record["outstanding"]["current_gate"] is None
    assert any(c[1:3] == ["install", "2022.3.22f1"]
               for c in machine.calls)
    assert code in (bootstrap.EXIT_OK, bootstrap.EXIT_NOT_READY)


# =====================================================================
# The gate's new home: the first step that LAUNCHES the Editor
# =====================================================================

def test_a_valid_licence_lets_a_launch_proceed(tmp_path):
    write_manifest(tmp_path)
    found = _observed(_machine(unity_licence="valid"), tmp_path)
    gate, why = planner.licence_gate(found)
    assert gate is None
    gated = planner._apply_licence_gate([launching_step()], found)
    assert gated[0].human_gate is None


def test_no_licence_gates_a_launch(tmp_path):
    write_manifest(tmp_path)
    found = _observed(_machine(unity_licence="no_license"), tmp_path)
    assert planner.licence_gate(found)[0] == GATE_UNITY_LICENCE
    gated = planner._apply_licence_gate([launching_step()], found)
    assert gated[0].human_gate == GATE_UNITY_LICENCE
    assert gated[0].detail["licence_gate_why"]


def test_an_unreachable_client_gates_a_launch_DIFFERENTLY(tmp_path):
    """Not "activate your licence". That instruction was already done."""
    write_manifest(tmp_path)
    found = _observed(_machine(unity_licence="client_unavailable"),
                      tmp_path)
    gate, _ = planner.licence_gate(found)
    assert gate == GATE_UNITY_LICENSING_CLIENT
    assert gate != GATE_UNITY_LICENCE

    from factory.vrchat.steps import GATE_ACTIONS
    action = GATE_ACTIONS[gate]
    assert "not a missing licence" in action
    assert "still there" in action


def test_being_signed_out_gates_a_launch_as_an_account_problem(tmp_path):
    write_manifest(tmp_path)
    found = _observed(_machine(unity_licence="unauthenticated"),
                      tmp_path)
    assert planner.licence_gate(found)[0] == GATE_UNITY_ACCOUNT


def test_an_unobservable_licence_does_not_invent_a_gate(tmp_path):
    """The Editor is a better messenger than a guess."""
    write_manifest(tmp_path)
    for state in ("unsupported", "unknown"):
        found = _observed(_machine(unity_licence=state), tmp_path)
        assert planner.licence_gate(found)[0] is None


def test_only_launching_steps_get_the_gate(tmp_path):
    write_manifest(tmp_path)
    found = _observed(_machine(unity_licence="no_license", editors=[]),
                      tmp_path)
    steps = planner.plan_steps(found, PINS, tmp_path)
    for step in steps:
        assert step.human_gate is None, step.id
        assert step.launches_editor is False, step.id


def test_no_bootstrap_step_launches_the_editor_yet(tmp_path):
    """Stated as a test, so adding one is a deliberate act.

    Creating and resolving a VPM project copies a template and resolves
    packages; neither starts Unity. The first step that will is the FBX
    import in LB-UNITY1, and it inherits the gate by setting
    `launches_editor=True` and nothing else.
    """
    write_manifest(tmp_path)
    found = _observed(_machine(unity_licence="valid", editors=[]),
                      tmp_path, measured_pins())
    steps = planner.plan_steps(found, measured_pins(), tmp_path)
    assert steps, "there is a plan to inspect"
    assert not any(s.launches_editor for s in steps)


# =====================================================================
# Diagnostics for the real fault
# =====================================================================

def test_the_licensing_logs_are_named_when_the_client_is_unreachable():
    verdict = _licence(_machine(unity_licence="client_unavailable"))
    diagnostics = verdict["diagnostics"]
    paths = [entry["path"] for entry in diagnostics["logs"]]
    assert any(p.endswith("Unity.Licensing.Client.log") for p in paths)
    assert any(p.endswith("Unity.Entitlements.Audit.log") for p in paths)
    assert any(p.endswith("info-log.json") for p in paths)
    assert "not a missing licence" in diagnostics["guidance"]
    assert "Nothing here changes licensing configuration" in \
        diagnostics["guidance"]


def test_the_diagnostics_report_metadata_never_log_contents():
    """Unity's logs can carry account detail; the record is shared."""
    env = {"LOCALAPPDATA": "C:\\u\\local", "APPDATA": "C:\\u\\roaming"}
    diagnostics = unitycli.licensing_diagnostics(
        env, stat=lambda p: {"exists": True, "bytes": 1234,
                             "modified_utc": "2026-08-31T04:00:00Z"})
    for entry in diagnostics["logs"]:
        assert set(entry) <= {"path", "exists", "bytes",
                              "modified_utc"}
        assert "contents" not in entry
        assert "tail" not in entry


def test_a_valid_licence_carries_no_diagnostics():
    assert "diagnostics" not in _licence(_machine(unity_licence="valid"))


def test_nothing_modifies_licensing_configuration():
    """A grep of the argv-building code, not of its prose."""
    import ast
    from pathlib import Path

    forbidden = ("license activate", "--serial", "license return",
                 "activate-license", "manualLicenseFile",
                 "createManualActivationFile")
    for path in (Path(bootstrap.REPO_ROOT) / "factory" / "vrchat").glob(
            "*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = set()
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if (isinstance(node, (ast.Module, ast.ClassDef,
                                  ast.FunctionDef))
                    and body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                docstrings.add(id(body[0].value))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and id(node) not in docstrings):
                for needle in forbidden:
                    assert needle not in node.value.lower(), \
                        f"{path.name}: {needle}"


# =====================================================================
# Resume stays one command
# =====================================================================

def test_a_stale_licence_gate_clears_itself_on_replan(
        tmp_path, pins_file):
    import json

    state_path = tmp_path / "builds/_vrchat-env/state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({
        "schema": "lb-env1-bootstrap-state/1", "history": [],
        "gate": {"step": "unity-editor", "gate": "unity_licence",
                 "action": "Open Unity Hub...",
                 "since_utc": "2026-08-31T04:00:00Z"}}),
        encoding="utf-8")

    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = _machine(unity_licence="client_unavailable", hub=True,
                       vcc=True, editors=[])
    _, record = bootstrap.run(
        "plan", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    assert record["planned_steps"]
    assert record["planned_steps"][0]["id"] == "unity-editor"
    assert BootstrapState(state_path).gate is None


def test_resume_is_still_the_same_single_command(tmp_path, pins_file):
    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = _machine(unity_licence="client_unavailable", hub=True,
                       vcc=True, editors=[])
    first = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})[1]
    assert first["this_run"]["executed_steps"]

    second = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})[1]
    # Nothing is repeated, and nothing new is demanded of Gary.
    assert second["outstanding"]["current_gate"] is None


# =====================================================================
# The JSON envelope -- the shape the CLI really returns
# =====================================================================

def test_the_real_envelope_is_unwrapped():
    """Measured on the machine, and it is nested, not flat::

        {"success": false, "command": "license", "data": null,
         "errors": [{"code": "LICENSING_CLIENT_UNAVAILABLE",
                     "message": "Can't reach the Unity licensing
                                 client. ..."}],
         "warnings": []}

    A human writing this down flattens it. The code has to survive the
    real thing -- and reading the flat shape silently broke more than
    the licence: `install --dry-run` reports its version,
    `alreadyInstalled` and `downloadSize` inside `data` too.
    """
    payload = {
        "success": False, "command": "license", "data": None,
        "errors": [{"code": "LICENSING_CLIENT_UNAVAILABLE",
                    "message": "Can't reach the Unity licensing "
                               "client."}],
        "warnings": [],
    }
    body, codes, messages = unitycli.unwrap(payload)
    assert codes == ["LICENSING_CLIENT_UNAVAILABLE"]
    assert messages and "licensing client" in messages[0]
    assert body["success"] is False

    verdict = unitycli.classify_licence({"data": {"loggedIn": True}},
                                        payload)
    assert verdict["state"] == unitycli.LICENCE_CLIENT_UNAVAILABLE


def test_a_flat_payload_still_works():
    """The summary shape must not stop being readable."""
    verdict = unitycli.classify_licence(
        {"loggedIn": True},
        {"success": False, "code": "LICENSING_CLIENT_UNAVAILABLE",
         "message": "Can't reach the Unity licensing client."})
    assert verdict["state"] == unitycli.LICENCE_CLIENT_UNAVAILABLE


def test_the_dry_run_is_read_through_the_envelope():
    """`alreadyInstalled` and `downloadSize` live in `data`."""
    caps = {"root": {"commands": ["install", "install-modules"]},
            "install": {"options": ["--changeset"],
                        "arguments": ["version"],
                        "global_options": ["--non-interactive"]}}
    catalog = [{"version": "2022.3.22f1", "revisionHash": None}]
    dry_run = {"success": True, "command": "install", "errors": [],
               "data": {"version": "2022.3.22f1",
                        "alreadyInstalled": False,
                        "downloadSize": 2812392448}}
    derived = unitycli.derive_editor_argv(
        caps, PINS, catalog=catalog, dry_run=dry_run)
    assert derived["argv"][:2] == ("install", "2022.3.22f1")
    assert derived["resolution"]["download_size"] == 2812392448
    assert derived["resolution"]["resolvable"] is True


def test_an_enveloped_component_list_is_read():
    payload = {"success": True, "command": "install", "errors": [],
               "data": {"components": ["android", "ios"]}}
    parsed = unitycli.parse_components(payload)
    assert parsed["available"] is True
    assert parsed["ids"] == ["android", "ios"]


def test_an_enveloped_component_refusal_is_still_a_deferral():
    payload = {"success": False, "command": "install", "data": None,
               "errors": [{"code": "EDITOR_NOT_INSTALLED",
                           "message": "Editor 2022.3.22f1 is not "
                                      "installed."}]}
    parsed = unitycli.parse_components(payload)
    assert parsed["available"] is False
    assert parsed["editor_missing"] is True
    derived = unitycli.derive_module_argv({}, PINS, components=parsed)
    assert derived["state"] == unitycli.MODULES_DEFERRED
