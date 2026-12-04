"""A step whose result nothing observes can never finish.

WHAT HAPPENED

`.\\af-vrchat.cmd bootstrap` ran the templates step. It worked:

    RUN  vpm-templates: ...dotnet.exe tool run vpm install templates
    CWD  vpm-templates: C:\\Projects\\vrchat-avatar-factory
    EXIT vpm-templates: 0
    [02:39:17 INF] Installed VRChat templates to
        C:\\Users\\developer\\AppData\\Local\\VRChatCreatorCompanion\\VRCTemplates

    step: vpm-templates   returncode: 0   verified: true

And the very next plan still said:

    Still to do: vpm-templates, unity-hub, unity-editor, vcc, ...

    step `vpm-templates` ran and verified but is still outstanding;
    refusing to repeat it.

TWO FAULTS, AND THE LOOP GUARD CAUGHT NEITHER OF THEM -- IT ONLY
STOPPED THE BLEEDING.

**The step declared no postcondition.** `verifies=""` made "verified"
mean "exit code 0", so nothing ever looked at the machine.

**The gate was somebody else's state.** The planner asked for templates
`if not project.present` -- and installing templates does not create a
project, so the condition it was gated on could never become false.

The fix is not a checkpoint flag. It is `probe_templates`, which reads
the state VPM itself owns, and a gate on that state.

WHAT VPM 0.1.28 ACTUALLY SAYS, measured, not assumed::

    $ vpm list templates
    [INF] Official Templates:
    [INF] Avatar: ...\\VRCTemplates\\Avatar
    [INF] Avatar 2019: ...\\VRCTemplates\\Avatar 2019
    [INF] Base: ...   World: ...   World 2019: ...

    $ vpm check template Avatar
    [INF] Found com.vrchat.template.avatar version 1.2.0 at ...

    $ vpm check template Avatars      <- what the pin used to say
    [ERR] Cannot find dir Avatars for Manifest
    [ERR] Template at Avatars does not exist
    exit 0

That last one exits **0** while denying the template exists, exactly as
`vpm check hub` does. Nothing here reads a return code as proof.
"""
from __future__ import annotations

from factory.vrchat import bootstrap
from factory.vrchat import plan as planner
from factory.vrchat import probe

from .helpers import (CLI_VERSION, OFFICIAL_TEMPLATES, PINS,
                      PROGRAM_FILES_DOTNET,
                      TEMPLATE_ROOT, FakeMachine, editor, write_manifest,
                      write_project)

SDK8 = {PROGRAM_FILES_DOTNET: ["8.0.424"]}


def _machine(**kwargs):
    base = dict(dotnet_installs=SDK8, vpm_version="0.1.28")
    base.update(kwargs)
    return FakeMachine(**base)


def _vpm(machine, root):
    dotnet = probe.probe_dotnet(PINS, run=machine.run,
                               which=machine.which,
                               exists=machine.exists, env=machine.env)
    return probe.probe_vpm(PINS, run=machine.run, which=machine.which,
                           exists=machine.exists, env=machine.env,
                           repo_root=root, dotnet=dotnet)


def _templates(machine, root):
    return probe.probe_templates(PINS, _vpm(machine, root),
                                 run=machine.run, exists=machine.exists)


# =====================================================================
# The five states, because "absent" and "cannot tell" are not the same
# =====================================================================

def test_templates_absent(tmp_path):
    write_manifest(tmp_path)
    found = _templates(_machine(templates=()), tmp_path)
    assert found.satisfied is False
    assert found.detail["state"] == probe.TEMPLATES_NOT_INSTALLED
    assert found.present is False


def test_templates_installed_and_valid(tmp_path):
    write_manifest(tmp_path)
    found = _templates(_machine(templates=OFFICIAL_TEMPLATES), tmp_path)
    assert found.satisfied is True
    assert found.detail["state"] == probe.TEMPLATES_INSTALLED
    assert found.detail["package_id"] == "com.vrchat.template.avatar"
    assert found.version == "1.2.0"
    assert found.path == f"{TEMPLATE_ROOT}\\Avatar"
    assert sorted(found.detail["installed_templates"]) == \
        sorted(OFFICIAL_TEMPLATES)


def test_templates_present_but_the_pinned_one_is_not(tmp_path):
    """How a wrong template pin shows up -- named, not as a mystery."""
    write_manifest(tmp_path)
    found = _templates(_machine(templates=("World", "Base")), tmp_path)
    assert found.satisfied is False
    assert found.detail["state"] == probe.TEMPLATES_INCOMPLETE
    assert "Avatar" in found.detail["why"]
    assert "does not exist" in found.detail["why"]


def test_templates_listed_but_incomplete_on_disk(tmp_path):
    """A listing cannot see a half-extracted directory. package.json can."""
    write_manifest(tmp_path)
    machine = _machine(templates=OFFICIAL_TEMPLATES,
                       templates_complete=False)
    found = _templates(machine, tmp_path)
    assert found.satisfied is False
    assert found.detail["state"] == probe.TEMPLATES_INCOMPLETE
    assert "package.json is not there" in found.detail["why"]


def test_a_vpm_that_does_not_know_the_command(tmp_path):
    """Version mismatch is a KNOWN unknown, not a missing template."""
    write_manifest(tmp_path)
    machine = _machine(templates=OFFICIAL_TEMPLATES,
                       templates_unsupported=True)
    found = _templates(machine, tmp_path)
    assert found.satisfied is False
    assert found.detail["state"] == probe.TEMPLATES_UNSUPPORTED
    assert "does not understand" in found.detail["why"]


def test_templates_unknown_while_vpm_is_unusable(tmp_path):
    machine = _machine(vpm_version=None, vpm_global_installed=False,
                       vpm_restored=False)
    found = _templates(machine, tmp_path)
    assert found.satisfied is False
    assert found.detail["state"] == probe.TEMPLATES_UNKNOWN
    assert "not usable yet" in found.detail["why"]


def test_a_blocked_vpm_leaves_template_state_unknown(tmp_path):
    write_manifest(tmp_path)
    machine = _machine(vpm_blocked_modes=("local-tool", "dotnet-dll",
                                          "global-shim"))
    found = _templates(machine, tmp_path)
    assert found.detail["state"] == probe.TEMPLATES_UNKNOWN


# =====================================================================
# Exit code 0 is not proof
# =====================================================================

def test_check_template_exits_zero_while_denying_the_template(tmp_path):
    """The measured trap, pinned."""
    write_manifest(tmp_path)
    machine = _machine(templates=OFFICIAL_TEMPLATES)
    vpm = _vpm(machine, tmp_path)
    ran = machine.run(probe.vpm_argv(vpm, "check", "template", "Avatars"))
    assert ran.returncode == 0                     # exit code says fine
    assert "does not exist" in ran.stdout          # the output does not


def test_an_install_that_exits_zero_and_changes_nothing_is_not_believed(
        tmp_path, pins_file):
    """Requirement in one test: rc 0 with no observable state -> stop."""
    write_manifest(tmp_path)
    machine = _machine(templates=(), template_install_effective=False,
                       unity_cli=CLI_VERSION, hub=True, vcc=True,
                       editors=[editor("2022.3.22f1")])
    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    assert code == bootstrap.EXIT_NOT_READY
    step = record["this_run"]["executed_steps"][-1]
    assert step["step"] == "vpm-templates"
    assert step["returncode"] == 0                 # it "succeeded"
    assert step["verified"] is False               # and proved nothing
    assert any("did not satisfy its check" in r
               for r in record["outstanding"]["blocking_reasons"])
    assert record["observed"]["vpm_templates"]["state"] == \
        probe.TEMPLATES_NOT_INSTALLED
    # And it did NOT loop: one attempt, then it stopped.
    assert [s["step"] for s in
            record["this_run"]["executed_steps"]].count(
                "vpm-templates") == 1


# =====================================================================
# The defect itself: install once, then it is gone from the plan
# =====================================================================

def test_absent_templates_are_planned(tmp_path):
    write_manifest(tmp_path)
    machine = _machine(templates=())
    found = {"dotnet": probe.probe_dotnet(
        PINS, run=machine.run, which=machine.which,
        exists=machine.exists, env=machine.env),
        "vpm": _vpm(machine, tmp_path),
        "templates": _templates(machine, tmp_path)}
    for name in ("unity_cli", "hub", "unity", "vcc",
                 "vcc_installer", "project"):
        found[name] = probe.Found(name)
    ids = [s.id for s in planner.plan_steps(found, PINS, tmp_path)]
    assert "vpm-templates" in ids


def test_install_succeeds_then_a_FRESH_probe_sees_them(
        tmp_path, pins_file):
    """The exact live failure, end to end, now finishing."""
    write_manifest(tmp_path)
    machine = _machine(templates=(), unity_cli=CLI_VERSION, hub=True, vcc=True,
                       editors=[editor("2022.3.22f1")])
    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    ran = [s for s in record["this_run"]["executed_steps"]
           if s["step"] == "vpm-templates"]
    assert len(ran) == 1                       # installed exactly once
    assert ran[0]["verified"] is True
    # Verified because a fresh probe SAW them, not because rc was 0.
    templates = record["observed"]["vpm_templates"]
    assert templates["state"] == probe.TEMPLATES_INSTALLED
    assert templates["package_id"] == "com.vrchat.template.avatar"
    assert templates["version"] == "1.2.0"
    assert "vpm-templates" not in record["outstanding"]["steps"]
    assert code in (bootstrap.EXIT_OK, bootstrap.EXIT_NOT_READY)


def test_a_second_run_plans_no_template_step(tmp_path, pins_file):
    write_manifest(tmp_path)
    machine = _machine(templates=OFFICIAL_TEMPLATES,
                       unity_cli=CLI_VERSION, hub=True, vcc=True,
                       editors=[editor("2022.3.22f1")])
    code, record = bootstrap.run(
        "plan", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    ids = [s["id"] for s in record["planned_steps"]]
    assert "vpm-templates" not in ids
    assert code == bootstrap.EXIT_NOT_READY   # the project is still absent
    assert record["observed"]["vpm_templates"]["satisfied"] is True


def test_once_templates_are_proven_the_plan_continues_to_unity_cli(
        tmp_path, pins_file):
    """The transition the live run never reached.

    And it is `unity-cli`, not `unity-hub`: Unity infrastructure now
    goes through Unity's own CLI, and the Hub is only a repair.
    """
    write_manifest(tmp_path)
    machine = _machine(templates=OFFICIAL_TEMPLATES, hub=False,
                       vcc=True, editors=[])
    _, record = bootstrap.run(
        "plan", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    ids = [s["id"] for s in record["planned_steps"]]
    assert ids[0] == "unity-cli"
    assert "vpm-templates" not in ids
    assert "unity-hub" not in ids


def test_an_interrupted_run_reprobes_rather_than_trusting_the_state(
        tmp_path, pins_file):
    """Resume proves template state from reality, not from a flag."""
    import json

    state_file = tmp_path / PINS["state"]["dir"] / "state.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    # A checkpoint claiming templates are done. The machine says no.
    state_file.write_text(json.dumps(
        {"history": [{"step": "vpm-templates", "returncode": 0,
                      "verified": True}],
         "gate": None, "completed": ["vpm-templates"]}), encoding="utf-8")

    write_manifest(tmp_path)
    machine = _machine(templates=(), unity_cli=CLI_VERSION, hub=True, vcc=True,
                       editors=[editor("2022.3.22f1")])
    _, record = bootstrap.run(
        "plan", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    ids = [s["id"] for s in record["planned_steps"]]
    assert "vpm-templates" in ids     # the checkpoint does not decide


def test_a_ready_machine_still_does_not_reinstall_templates(
        tmp_path, pins_file):
    """The original reason for the project guard, kept."""
    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = _machine(templates=(), unity_cli=CLI_VERSION, hub=True, vcc=True,
                       editors=[editor("2022.3.22f1")])
    code, record = bootstrap.run(
        "plan", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    assert code == bootstrap.EXIT_OK
    assert record["planned_steps"] == []


# =====================================================================
# The corrected template name
# =====================================================================

def test_the_pin_names_a_template_that_actually_exists():
    """It said "Avatars". `vpm list templates` names none such."""
    import tomllib
    from pathlib import Path

    pins = tomllib.loads(
        (Path(bootstrap.REPO_ROOT) / "config" /
         "vrchat-environment.toml").read_text(encoding="utf-8"))["vrchat"]
    assert pins["project"]["template"] == "Avatar"
    assert pins["project"]["template"] in OFFICIAL_TEMPLATES
    assert pins["project"]["template_package_id"] == \
        "com.vrchat.template.avatar"


def test_the_project_step_uses_the_corrected_template_name(tmp_path):
    write_manifest(tmp_path)
    machine = _machine(templates=OFFICIAL_TEMPLATES)
    found = {"dotnet": probe.probe_dotnet(
        PINS, run=machine.run, which=machine.which,
        exists=machine.exists, env=machine.env),
        "vpm": _vpm(machine, tmp_path),
        "templates": _templates(machine, tmp_path)}
    for name in ("unity_cli", "hub", "unity", "vcc",
                 "vcc_installer", "project"):
        found[name] = probe.Found(name)
    steps = planner.plan_steps(found, PINS, tmp_path)
    create = next(s for s in steps if s.id == "project-create")
    assert "Avatar" in create.argv
    assert "Avatars" not in create.argv
    # `vpm new <projectName> <template> -p <path>`, per `vpm new --help`.
    assert create.argv[create.argv.index("new") + 1] == \
        "lord-zyvrax-avatar"
    assert create.argv[create.argv.index("new") + 2] == "Avatar"
    assert "-p" in create.argv


# =====================================================================
# The parser, against real captured output
# =====================================================================

def test_the_listing_parser_handles_names_with_spaces_and_drive_colons():
    """Split on the first ": ", never the first ":".

    Template names contain spaces ("Avatar 2019") and the paths that
    follow contain a drive colon ("C:\\Users"). Splitting on the first
    colon would give the name "C" and lose every entry.
    """
    from factory.vrchat.probe import Ran

    stdout = (
        "[02:49:26 INF] Official Templates:\n"
        "[02:49:26 INF] Avatar: C:\\Users\\a\\VRCTemplates\\Avatar\n"
        "[02:49:26 INF] Avatar 2019: C:\\Users\\a\\VRCTemplates"
        "\\Avatar 2019\n")
    parsed = probe.parse_template_listing(
        Ran(("vpm", "list", "templates"), 0, stdout, ""))
    assert parsed == {
        "Avatar": "C:\\Users\\a\\VRCTemplates\\Avatar",
        "Avatar 2019": "C:\\Users\\a\\VRCTemplates\\Avatar 2019",
    }


def test_the_listing_parser_ignores_lines_before_the_heading():
    from factory.vrchat.probe import Ran

    stdout = ("[02:49:26 INF] Loading: something: else\n"
              "[02:49:26 INF] Official Templates:\n"
              "[02:49:26 INF] Base: C:\\t\\Base\n")
    parsed = probe.parse_template_listing(
        Ran(("vpm", "list", "templates"), 0, stdout, ""))
    assert parsed == {"Base": "C:\\t\\Base"}


def test_the_listing_parser_ignores_error_lines():
    from factory.vrchat.probe import Ran

    stdout = ("[02:49:26 INF] Official Templates:\n"
              "[02:49:26 ERR] Broken: not a template\n"
              "[02:49:26 INF] Base: C:\\t\\Base\n")
    parsed = probe.parse_template_listing(
        Ran(("vpm", "list", "templates"), 0, stdout, ""))
    assert parsed == {"Base": "C:\\t\\Base"}
