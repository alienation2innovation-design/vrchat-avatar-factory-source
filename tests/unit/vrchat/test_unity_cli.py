"""Unity CLI: pinned, found without PATH, and never guessed at.

THE DIVISION OF LABOUR

VPM keeps everything VRChat-specific -- templates, project creation and
registration, ``com.vrchat.base`` / ``com.vrchat.avatars``, resolution.
Unity CLI takes Unity *infrastructure* -- editors and modules. Neither
tool is asked to do the other's job, and Unity Hub is off the path
entirely unless it is needed as a repair.

THE RULE THESE TESTS ENFORCE

The CLI is **experimental**. This repo does not carry a table of beta.6
flags copied out of documentation written for another release. It runs
the CLI's own ``--help`` and derives commands from what it says -- and
when the help does not answer, it produces **no command** and names the
gap.

So the tests come in pairs: *given this help page, that command*, and
*given a page that does not say, nothing and a reason*. The help text in
`helpers.UNITY_CLI_HELP` is the fake's own, not a transcript of beta.6:
nobody has run it here, and pretending otherwise is exactly what is
being tested against.

MEASURED LIVE, read-only, 2026-08-31::

    winget --version                -> v1.29.290
    winget list --id Unity.CLI -e   -> rc 2316632084
                                       "No installed package found"
    which("unity")                  -> None
"""
from __future__ import annotations

import json

from factory.vrchat import bootstrap
from factory.vrchat import plan as planner
from factory.vrchat import probe
from factory.vrchat import unitycli

from .helpers import (CLI_VERSION, PINS, PROGRAM_FILES_DOTNET,
                      UNITY_CLI_EXE, UNITY_CLI_HELP, FakeMachine, editor,
                      measured_pins, write_manifest, write_project)

SDK8 = {PROGRAM_FILES_DOTNET: ["8.0.424"]}


def _machine(**kwargs):
    base = dict(dotnet_installs=SDK8, vpm_version="0.1.28")
    base.update(kwargs)
    return FakeMachine(**base)


def _probe(machine, pins=None, management=None):
    return probe.probe_unity_cli(pins or PINS, run=machine.run,
                                 which=machine.which,
                                 exists=machine.exists, env=machine.env,
                                 management=management)


# =====================================================================
# Discovery -- and it does not start at PATH
# =====================================================================

def test_absent_is_a_fact_not_an_error():
    machine = _machine(unity_cli=None)
    found = _probe(machine)
    assert found.satisfied is False
    assert found.detail["state"] == probe.CLI_NOT_INSTALLED
    assert found.detail["candidates_examined"] == []
    assert "app execution alias" in found.detail["why"]
    assert "winget agrees" in found.detail["why"]


def test_it_is_found_through_the_app_execution_alias(monkeypatch):
    """An MSIX publishes an alias; it does not add a PATH entry.

    The alias directory is where `winget.EXE` itself lives on the real
    machine, which is why it is looked in first rather than trusted to
    turn up on PATH.
    """
    machine = _machine(unity_cli=CLI_VERSION)
    # PATH does not mention it at all.
    assert "windowsapps" not in machine.env["PATH"].lower()
    candidates = unitycli.executable_candidates(machine.env, which=None)
    assert UNITY_CLI_EXE in candidates
    found = _probe(machine)
    assert found.satisfied is True
    assert found.path == UNITY_CLI_EXE


def test_winget_is_read_by_TEXT_not_by_return_code():
    """`winget list` answers "not installed" with rc 2316632084."""
    machine = _machine(unity_cli=None)
    found = _probe(machine)
    winget = found.detail["winget"]
    assert winget["returncode"] == 2316632084     # not 0, not 1
    assert winget["installed"] is False


def test_winget_believing_it_is_installed_does_not_override_reality():
    """The package can be registered with no working alias."""
    machine = _machine(unity_cli=None, winget_knows_cli=True)
    found = _probe(machine)
    assert found.satisfied is False
    assert found.detail["winget"]["installed"] is True
    assert "no working alias" in found.detail["why"]


def test_a_blocked_cli_is_evidence_not_a_traceback():
    machine = _machine(unity_cli=CLI_VERSION, unity_cli_blocked=True)
    found = _probe(machine)
    assert found.detail["state"] == probe.CLI_BLOCKED
    assert found.detail["blocked"]["winerror"] == 4551
    assert found.detail["blocked"]["attempted"] == UNITY_CLI_EXE
    assert "App Control" in found.detail["why"]


def test_a_blocked_cli_is_a_named_blocking_reason(tmp_path):
    machine = _machine(unity_cli=CLI_VERSION, unity_cli_blocked=True)
    found = {"unity_cli": _probe(machine)}
    for name in ("dotnet", "vpm", "templates", "hub", "unity", "vcc",
                 "vcc_installer", "project"):
        found[name] = probe.Found(name)
    reasons = " ".join(planner.blocking_reasons(found, PINS))
    assert "App Control refused to run the Unity CLI" in reasons
    assert "will not weaken the policy" in reasons


# =====================================================================
# The pin -- an experimental dependency is never floated
# =====================================================================

def test_the_pinned_build_is_accepted():
    found = _probe(_machine(unity_cli=CLI_VERSION))
    assert found.satisfied is True
    assert found.version == "1.0.0-beta.6"
    assert found.detail["state"] == probe.CLI_INSTALLED


def test_a_different_build_is_a_refusal_not_an_upgrade():
    """Present and wrong is a refusal. Every derived flag depends on it."""
    found = _probe(_machine(unity_cli="1.0.0-beta.9"))
    assert found.satisfied is False
    assert found.detail["state"] == probe.CLI_VERSION_MISMATCH
    assert "1.0.0-beta.9" in found.detail["why"]
    assert "1.0.0-beta.6" in found.detail["why"]
    assert "Refusing to derive commands" in found.detail["why"]


def test_the_install_command_is_exact_pinned_and_noninteractive():
    argv = unitycli.install_argv(PINS)
    assert argv[:2] == ("winget", "install")
    assert "--exact" in argv
    assert argv[argv.index("--id") + 1] == "Unity.CLI"
    assert argv[argv.index("--version") + 1] == "1.0.0.20006"
    assert "--accept-package-agreements" in argv
    assert "--accept-source-agreements" in argv
    assert "--disable-interactivity" in argv
    assert argv[argv.index("--source") + 1] == "winget"


def test_the_repo_pin_matches_what_was_measured():
    import tomllib
    from pathlib import Path

    pins = tomllib.loads(
        (Path(bootstrap.REPO_ROOT) / "config" /
         "vrchat-environment.toml").read_text(encoding="utf-8"))["vrchat"]
    cli = pins["unity_cli"]
    assert cli["package_id"] == "Unity.CLI"
    assert cli["winget_version"] == "1.0.0.20006"
    assert cli["cli_version"] == "1.0.0-beta.6"
    assert cli["publisher"] == "Unity Technologies Inc."
    assert cli["installer_type"] == "msix"
    assert cli["installer_sha256"] == (
        "ee7292bed6b25edf5a3e06b2f94a97a4"
        "d1c56b6fd2dc31815c8a58f88cb9c33d")
    assert cli["installer_url"].endswith("unity-windows-x64.msix")
    assert "1.0.0-beta.6" in cli["installer_url"]
    assert cli["experimental"] is True


def test_the_step_carries_the_whole_provenance():
    step = __import__("factory.vrchat.steps", fromlist=["x"]) \
        .install_unity_cli(PINS)
    prov = step.detail["provenance"]
    assert prov["package_id"] == "Unity.CLI"
    assert prov["winget_version"] == "1.0.0.20006"
    assert prov["cli_version"] == "1.0.0-beta.6"
    assert prov["publisher"] == "Unity Technologies Inc."
    assert prov["installer_type"] == "msix"
    assert prov["installer_sha256"].startswith("ee7292be")
    assert prov["installer_url"].startswith("https://")
    assert prov["experimental"] is True
    assert step.verifies == "unity_cli"


# =====================================================================
# Capabilities -- derived from the CLI's own help, or not at all
# =====================================================================

def test_the_help_pages_are_actually_run_and_kept():
    machine = _machine(unity_cli=CLI_VERSION)
    found = _probe(machine)
    caps = found.detail["capabilities"]
    assert set(caps) == {"root", "hub", "install", "install-modules",
                         "releases"}
    assert "install" in caps["root"]["commands"]
    assert "install-modules" in caps["root"]["commands"]
    assert "--changeset" in caps["install"]["options"]
    assert "--module" in caps["install-modules"]["options"]
    # The raw page is kept beside the parse, so a wrong parse is visible.
    assert "Usage:" in caps["install"]["raw"]
    asked = [c for c in machine.calls if c[-1:] == ["--help"]]
    assert len(asked) == 5


def test_the_editor_command_is_derived_from_catalog_and_dry_run():
    """Measured: the catalog resolves it and the dry run accepts it.

        releases --lts --since 2022
        {"version":"2022.3.22f1", ..., "revisionHash":null}

        install 2022.3.22f1 --dry-run
        {"success":true, "alreadyInstalled":false,
         "downloadSize":2812392448, "errors":[]}

    So the command is just `install <version>`. Nothing else is added.
    """
    machine = _machine(unity_cli=CLI_VERSION)
    found = _probe(machine)
    derived = found.detail["editor_command"]
    assert derived["argv"] == ("install", "2022.3.22f1",
                               "--non-interactive", "--yes")
    assert derived["changeset_required"] is False
    assert "--changeset" not in derived["argv"]
    assert found.detail["can_install_editor"] is True

    resolution = derived["resolution"]
    assert resolution["resolvable"] is True
    assert resolution["revision_hash"] is None
    assert resolution["download_size"] == 2812392448
    assert "no changeset needed" in resolution["why"]


def test_a_null_revision_hash_does_not_mean_a_changeset_is_needed():
    """The correction, stated as a test.

    `revisionHash: null` was the thing that used to look like a missing
    changeset. It is not: the catalog row plus a successful dry run is
    the CLI saying it can install this version by itself.
    """
    machine = _machine(unity_cli=CLI_VERSION)
    found = _probe(machine)                       # changeset pin is ""
    assert PINS["unity"]["changeset"] == ""
    argv = found.detail["editor_command"]["argv"]
    assert argv[:2] == ("install", "2022.3.22f1")
    assert "--changeset" not in argv
    # ...even though this build DOES offer the flag.
    caps = found.detail["capabilities"]
    assert "--changeset" in caps["install"]["options"]


def test_the_exact_pinned_version_is_used_never_an_alias():
    machine = _machine(unity_cli=CLI_VERSION)
    argv = _probe(machine).detail["editor_command"]["argv"]
    assert "2022.3.22f1" in argv
    for alias in ("latest", "lts", "LTS", "2022", "2022.3"):
        assert alias not in argv


def test_a_version_the_catalog_cannot_resolve_still_needs_a_changeset():
    """The changeset path survives as a FALLBACK, not a precondition."""
    machine = _machine(unity_cli=CLI_VERSION, unity_releases=[])
    found = _probe(machine)
    derived = found.detail["editor_command"]
    assert derived["argv"] is None
    assert derived["changeset_required"] is True
    assert "no exactly matching row" in derived["resolution"]["why"]
    assert "unity releases" in derived["why"]
    assert "recalled from memory" in derived["why"]


def test_an_unresolved_version_with_a_measured_changeset_is_derivable():
    machine = _machine(unity_cli=CLI_VERSION, unity_releases=[])
    found = _probe(machine, measured_pins())
    assert found.detail["editor_command"]["argv"][:4] == (
        "install", "2022.3.22f1", "--changeset", "testchangeset")


def test_a_failing_dry_run_is_not_treated_as_resolvable():
    """A catalog row alone is a listing, not an installability claim."""
    machine = _machine(unity_cli=CLI_VERSION,
                       unity_dry_run={"success": False,
                                      "version": "2022.3.22f1",
                                      "errors": ["no such build"]})
    found = _probe(machine)
    resolution = found.detail["editor_command"]["resolution"]
    assert resolution["resolvable"] is False
    assert "did not succeed" in resolution["why"]


def test_a_dry_run_answering_for_another_version_is_rejected():
    machine = _machine(unity_cli=CLI_VERSION,
                       unity_dry_run={"success": True,
                                      "version": "2022.3.62f1"})
    found = _probe(machine)
    resolution = found.detail["editor_command"]["resolution"]
    assert resolution["resolvable"] is False
    assert "2022.3.62f1" in resolution["why"]


def test_a_cli_without_an_install_command_yields_no_command():
    help_pages = dict(UNITY_CLI_HELP)
    help_pages["root"] = ("Usage:\n  unity [command]\n\n"
                          "Commands:\n  projects\n  releases\n")
    machine = _machine(unity_cli=CLI_VERSION, unity_cli_help=help_pages)
    found = _probe(machine, measured_pins())
    assert found.detail["editor_command"]["argv"] is None
    assert "is not among them" in found.detail["editor_command"]["why"]


# =====================================================================
# Modules: DEFERRED until the editor exists, then derived from its list
# =====================================================================

def test_module_discovery_before_the_editor_is_deferred_not_fatal():
    """Measured:

        install 2022.3.22f1 --list-components
        {"success": false,
         "message": "Editor 2022.3.22f1 is not installed."}

    That is an ordering fact. It resolves itself one step later, so it
    must not stop a bootstrap that is working perfectly.
    """
    machine = _machine(unity_cli=CLI_VERSION,
                       unity_editor_installed=False)
    found = _probe(machine)
    modules = found.detail["module_command"]
    assert modules["argv"] is None
    assert modules["state"] == unitycli.MODULES_DEFERRED
    assert "until the editor is installed" in modules["why"]
    assert "asked again straight after" in modules["why"]
    # And the components probe was not even attempted, because the CLI
    # had already told us the editor is absent.
    assert found.detail["components"]["editor_missing"] is True


def test_a_deferred_module_step_is_not_a_blocking_reason(tmp_path):
    machine = _machine(unity_cli=CLI_VERSION,
                       unity_editor_installed=False,
                       editors=[editor("2022.3.22f1", android=False)])
    found = _observed(machine, tmp_path)
    reasons = " ".join(planner.blocking_reasons(found, PINS))
    assert "Android" not in reasons
    deferred = [d["id"] for d in planner.deferred_steps(found, PINS)]
    assert "unity-android-module" in deferred


def test_the_module_set_is_resolved_once_the_editor_exists():
    """`modules list` is empty here; the dry run is what resolves.

    Measured: the CLI installed the editor without writing a
    `modules.json`, so every listing that reads local metadata comes
    back empty. Asking the release catalog through
    `install <v> --module android --dry-run` works, and returns the
    whole dependency set.
    """
    machine = _machine(unity_cli=CLI_VERSION,
                       unity_editor_installed=True)
    found = _probe(machine)

    assert found.detail["components"]["available"] is False
    resolved = found.detail["module_resolution"]
    assert resolved["resolved"] is True
    assert "android" in resolved["ids"]
    assert len(resolved["ids"]) == 9
    assert resolved["total_bytes"] == 1786111422
    joined = [" ".join(c) for c in machine.calls]
    assert any("modules list" in c for c in joined)
    assert any("--module android --dry-run" in c for c in joined)


def test_an_existing_editor_takes_install_modules():
    """Unity's contract, and this machine enforces it.

        install 2022.3.22f1 --module android
            -> Error: Editor already installed in this location.

    even though its own dry run reports `alreadyInstalled: true` and
    resolves nine modules. `install` installs an editor;
    `install-modules` adds modules to one that is already there.
    """
    machine = _machine(unity_cli=CLI_VERSION,
                       unity_editor_installed=True,
                       editors=[editor("2022.3.22f1", android=False)])
    found = _probe(machine, management={"state": "healthy"})
    modules = found.detail["module_command"]

    assert modules["state"] == unitycli.MODULES_READY
    assert modules["argv"][0] == "install-modules"
    assert modules["argv"][1:3] == ("--editor-version", "2022.3.22f1")
    # ONLY the parent is requested; the CLI expands the children.
    assert modules["argv"].count("--module") == 1
    assert modules["requested"] == "android"
    assert modules["android"]["parent"] == "android"
    assert "android-ndk-r23b" in modules["android"]["children"]
    assert "--non-interactive" in modules["argv"]


def test_android_named_differently_is_still_found():
    machine = _machine(
        unity_cli=CLI_VERSION, unity_editor_installed=True,
        unity_module_resolution=[
            {"id": "android-build-support", "downloadSize": 1},
            {"id": "android-ndk", "downloadSize": 2}])
    found = _probe(machine)
    android = found.detail["module_command"]["android"]
    assert android["parent"] == "android-build-support"
    assert android["children"] == ["android-ndk"]


def test_a_resolution_with_no_android_is_blocked_not_deferred():
    machine = _machine(
        unity_cli=CLI_VERSION, unity_editor_installed=True,
        unity_module_resolution=[{"id": "ios", "downloadSize": 1},
                                 {"id": "webgl", "downloadSize": 2}])
    found = _probe(machine)
    modules = found.detail["module_command"]
    assert modules["state"] == unitycli.MODULES_BLOCKED
    assert "none of which is an Android component" in modules["why"]


def test_a_cli_that_will_not_resolve_the_module_is_blocked():
    """Measured failure shape: "No modules found to install." """
    machine = _machine(unity_cli=CLI_VERSION,
                       unity_editor_installed=True,
                       unity_module_resolution=False)
    found = _probe(machine)
    modules = found.detail["module_command"]
    assert modules["state"] == unitycli.MODULES_BLOCKED
    assert "No modules found to install" in modules["why"]


def test_an_unrecognisable_component_payload_is_never_read_as_empty():
    """The success shape was never measured, so a surprise must refuse."""
    parsed = unitycli.parse_components({"ok": True, "stuff": 3})
    assert parsed["available"] is False
    assert "recognisable list" in parsed["why"]
    assert "ok" in parsed["raw_keys"] and "stuff" in parsed["raw_keys"]


def test_a_help_page_with_no_module_option_yields_no_command():
    help_pages = dict(UNITY_CLI_HELP)
    help_pages["install-modules"] = (
        "Usage: unity install-modules|im [options]\n\n"
        "Options:\n  -e, --editor-version <version>  The editor\n")
    machine = _machine(unity_cli=CLI_VERSION, unity_cli_help=help_pages,
                       unity_editor_installed=True)
    found = _probe(machine, management={"state": "healthy"})
    modules = found.detail["module_command"]
    assert modules["argv"] is None
    assert modules["state"] == unitycli.MODULES_BLOCKED
    assert "no `--module` option" in modules["why"]


# =====================================================================
# A session does not make the live calls
# =====================================================================

def test_a_session_does_not_consult_the_catalog():
    """`releases` and `--dry-run` reach Unity's servers."""
    machine = _machine(unity_cli=CLI_VERSION)
    found = probe.probe_unity_cli(PINS, run=machine.run,
                                  which=machine.which,
                                  exists=machine.exists,
                                  env=machine.env, network=False)
    assert found.satisfied is True
    assert found.detail["catalog"]["asked"] is False
    assert "not consulted on Gary's behalf" in \
        found.detail["catalog"]["why"]
    assert not any("releases" in " ".join(c) and "--help" not in c
                   for c in machine.calls)
    assert not any("--dry-run" in c for c in machine.calls)


# =====================================================================
# The state flow
# =====================================================================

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
        "unity_cli": _probe(machine, pins),
        "hub": probe.probe_hub(pins, vpm, run=machine.run,
                               exists=machine.exists),
        "unity": probe.probe_unity(pins, vpm, run=machine.run,
                                   list_editors=machine.list_editors),
    }
    for name in ("vcc", "vcc_installer", "project"):
        found[name] = probe.Found(name)
    return found


def test_the_cli_sits_between_templates_and_the_editor(tmp_path):
    """The state flow: .NET -> VPM -> templates -> Unity CLI -> editor."""
    write_manifest(tmp_path)
    from .helpers import OFFICIAL_TEMPLATES
    machine = _machine(templates=OFFICIAL_TEMPLATES, unity_cli=None,
                       hub=False, editors=[])
    found = _observed(machine, tmp_path)
    ids = [s.id for s in planner.plan_steps(found, PINS, tmp_path)]
    assert ids[0] == "unity-cli"
    assert "unity-hub" not in ids


def test_the_editor_appears_only_once_the_cli_can_describe_it(tmp_path):
    write_manifest(tmp_path)
    from .helpers import OFFICIAL_TEMPLATES
    pins = measured_pins()
    machine = _machine(templates=OFFICIAL_TEMPLATES,
                       unity_cli=CLI_VERSION, hub=False, editors=[])
    found = _observed(machine, tmp_path, pins)
    ids = [s.id for s in planner.plan_steps(found, pins, tmp_path)]
    assert "unity-editor" in ids
    assert "unity-cli" not in ids


def test_a_deferred_editor_is_visible_rather_than_silently_absent(
        tmp_path):
    """Not planned is not the same as not needed."""
    write_manifest(tmp_path)
    machine = _machine(unity_cli=None, editors=[])
    found = _observed(machine, tmp_path)
    deferred = planner.deferred_steps(found, PINS)
    assert [d["id"] for d in deferred] == ["unity-editor"]
    assert "not installed yet" in deferred[0]["why"]


def test_install_then_reprobe_within_one_run(tmp_path, pins_file):
    """Exit code alone is not proof: the fresh probe decides."""
    write_project(tmp_path)
    write_manifest(tmp_path)
    from .helpers import OFFICIAL_TEMPLATES
    machine = _machine(templates=OFFICIAL_TEMPLATES, unity_cli=None,
                       hub=True, vcc=True,
                       editors=[editor("2022.3.22f1")])
    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    ran = [s for s in record["this_run"]["executed_steps"]
           if s["step"] == "unity-cli"]
    assert len(ran) == 1
    assert ran[0]["verified"] is True
    assert record["observed"]["unity_cli"]["version"] == "1.0.0-beta.6"
    assert code == bootstrap.EXIT_OK


def test_an_install_that_changes_nothing_is_not_believed(
        tmp_path, pins_file):
    write_project(tmp_path)
    write_manifest(tmp_path)
    from .helpers import OFFICIAL_TEMPLATES
    machine = _machine(templates=OFFICIAL_TEMPLATES, unity_cli=None,
                       install_cli_effective=False, hub=True, vcc=True,
                       editors=[editor("2022.3.22f1")])
    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    assert code == bootstrap.EXIT_NOT_READY
    step = record["this_run"]["executed_steps"][-1]
    assert step["step"] == "unity-cli"
    assert step["returncode"] == 0
    assert step["verified"] is False
    assert [s["step"] for s in
            record["this_run"]["executed_steps"]].count("unity-cli") == 1


def test_a_second_run_does_not_reinstall_the_cli(tmp_path, pins_file):
    write_project(tmp_path)
    write_manifest(tmp_path)
    from .helpers import OFFICIAL_TEMPLATES
    machine = _machine(templates=OFFICIAL_TEMPLATES,
                       unity_cli=CLI_VERSION, hub=True, vcc=True,
                       editors=[editor("2022.3.22f1")])
    code, record = bootstrap.run(
        "plan", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    assert code == bootstrap.EXIT_OK
    assert record["planned_steps"] == []
    assert not any(c[:2] == ["winget", "install"] for c in machine.calls)


# =====================================================================
# Unity Hub: off the path, unless it is a repair
# =====================================================================

def test_the_hub_is_not_required_by_default():
    import tomllib
    from pathlib import Path

    pins = tomllib.loads(
        (Path(bootstrap.REPO_ROOT) / "config" /
         "vrchat-environment.toml").read_text(encoding="utf-8"))["vrchat"]
    assert pins["hub"]["required"] is False
    assert "deprecated" in pins["hub"]["required_rationale"]


def test_vpm_seeing_the_editor_is_measured_from_output(tmp_path):
    """`vpm check unity` exits 0 either way; the output decides."""
    write_manifest(tmp_path)
    machine = _machine(editors=[editor("2022.3.22f1")])
    found = _observed(machine, tmp_path)
    assert found["unity"].detail["vpm_sees_editor"] is True

    blind = _machine(editors=[])
    found = _observed(blind, tmp_path)
    assert found["unity"].detail["vpm_sees_editor"] is False


def test_the_hub_repair_goes_through_the_unity_cli(tmp_path):
    write_manifest(tmp_path)
    machine = _machine(unity_cli=CLI_VERSION, hub=False,
                       editors=[editor("2022.3.22f1")])
    found = _observed(machine, tmp_path)
    found["unity"].detail["vpm_sees_editor"] = False
    steps = planner.plan_steps(found, PINS, tmp_path)
    hub = next(s for s in steps if s.id == "unity-hub")
    assert hub.argv == (UNITY_CLI_EXE, "hub", "install")
    assert hub.detail["role"] == "repair only"


# =====================================================================
# Gates, and what is never stored
# =====================================================================

def test_the_editor_step_carries_no_licence_gate(tmp_path):
    """The deadlock, inverted into a guarantee."""
    write_manifest(tmp_path)
    pins = measured_pins()
    machine = _machine(unity_cli=CLI_VERSION, editors=[],
                       unity_licence="client_unavailable")
    found = _observed(machine, tmp_path, pins)
    step = next(s for s in planner.plan_steps(found, pins, tmp_path)
                if s.id == "unity-editor")
    assert step.human_gate is None
    assert step.launches_editor is False


def test_no_credential_shaped_value_reaches_the_record(
        tmp_path, pins_file):
    from factory.vrchat import report as reporting

    write_project(tmp_path)
    write_manifest(tmp_path)
    machine = _machine(unity_cli=CLI_VERSION, hub=True, vcc=True,
                       editors=[editor("2022.3.22f1")])
    _, record = bootstrap.run(
        "status", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})
    reporting.write_report(record, tmp_path / "environment.json")
    text = json.dumps(record)
    # The whole machine environment must never travel with the record.
    assert "DOTNET_ROOT" not in text or "runtime_env" not in text
    assert "password" not in text.lower()
    assert "token" not in text.lower()


def test_nothing_asks_for_or_stores_a_credential():
    """No code path prompts for a secret or puts one in an argv.

    By AST, not by grep. A substring scan of this package finds the
    credential SCRUB's own documentation -- the module whose whole job
    is to keep secrets out of the record explains itself using the word
    "password". A scan that trips over its own disclaimer proves
    nothing, so this reads the code: real calls, and string literals
    that are not docstrings.
    """
    import ast
    from pathlib import Path

    prompts = {"input", "getpass"}
    flags = ("--password", "--username", "--token", "--api-key")

    for path in (Path(bootstrap.REPO_ROOT) / "factory" / "vrchat").glob(
            "*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))

        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef,
                                 ast.FunctionDef, ast.AsyncFunctionDef)):
                body = getattr(node, "body", None)
                if (body and isinstance(body[0], ast.Expr)
                        and isinstance(body[0].value, ast.Constant)
                        and isinstance(body[0].value.value, str)):
                    docstrings.add(id(body[0].value))

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "id", None) or getattr(
                    node.func, "attr", None)
                assert name not in prompts, \
                    f"{path.name} calls {name}()"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "getpass", \
                        f"{path.name} imports getpass"
            if isinstance(node, ast.ImportFrom):
                assert node.module != "getpass", \
                    f"{path.name} imports from getpass"
            # String literals that are not docstrings: an argv is built
            # out of these, and a credential flag has no business here.
            if (isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and id(node) not in docstrings):
                low = node.value.lower()
                for flag in flags:
                    assert flag not in low, \
                        f"{path.name} has a literal {flag}"


def test_the_version_is_positional_never_the_global_version_flag():
    """`--version` prints the CLI's own version and installs nothing.

    Measured: `unity install|i [options] [version]` takes the version
    positionally, and `-V, --version` lives under Global Options on
    every page. Preferring the option would have produced a command that
    succeeds, prints "1.0.0-beta.6", and leaves the machine unchanged.
    """
    machine = _machine(unity_cli=CLI_VERSION)
    found = _probe(machine)
    caps = found.detail["capabilities"]
    assert "--version" in caps["install"]["global_options"]
    assert "--version" not in caps["install"]["options"]
    assert "version" in caps["install"]["arguments"]

    argv = found.detail["editor_command"]["argv"]
    assert argv[1] == "2022.3.22f1"
    assert "--version" not in argv


def test_command_aliases_do_not_hide_the_install_command():
    """The root page lists `install|i`, not `install`.

    Taking the token whole made `install` "not among them" and the
    editor step vanished from a machine that was perfectly capable.
    """
    machine = _machine(unity_cli=CLI_VERSION)
    caps = _probe(machine).detail["capabilities"]
    assert "install" in caps["root"]["commands"]
    assert "i" in caps["root"]["commands"]
    assert "install-modules" in caps["root"]["commands"]
    assert "im" in caps["root"]["commands"]


def test_an_unattended_step_cannot_hang_on_a_prompt():
    """A captured subprocess with no stdin does not prompt -- it hangs."""
    machine = _machine(unity_cli=CLI_VERSION,
                       unity_editor_installed=True)
    found = _probe(machine)
    for key in ("editor_command", "module_command"):
        argv = found.detail[key]["argv"]
        assert "--non-interactive" in argv, key
        assert "--yes" in argv, key


def test_a_module_licence_is_never_accepted_on_garys_behalf():
    """--accept-eula is a legal acceptance, not a convenience flag."""
    machine = _machine(unity_cli=CLI_VERSION,
                       unity_editor_installed=True)
    found = _probe(machine)
    modules = found.detail["module_command"]
    assert modules["accept_module_eula"] is False
    assert "--accept-eula" not in modules["argv"]

    # It is available, and only an explicit recorded choice turns it on.
    opted_in = measured_pins()
    opted_in["unity"] = dict(opted_in["unity"], accept_module_eula=True)
    found = _probe(machine, opted_in)
    assert "--accept-eula" in found.detail["module_command"]["argv"]


def test_the_repo_does_not_opt_into_accepting_licences():
    import tomllib
    from pathlib import Path

    pins = tomllib.loads(
        (Path(bootstrap.REPO_ROOT) / "config" /
         "vrchat-environment.toml").read_text(encoding="utf-8"))["vrchat"]
    assert pins["unity"]["accept_module_eula"] is False
