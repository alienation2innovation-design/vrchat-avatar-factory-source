"""`rc 6` with nothing attached to it, and the licence gate behind it.

WHAT HAPPENED

    [11:11:11Z] RUN  unity-editor-repair: powershell ... -Verb RunAs ...
    [11:11:18Z] EXIT unity-editor-repair: 6
    --- stdout ---        (empty)
    --- stderr ---        (empty)

Seven seconds, and no reason. `Start-Process -Verb RunAs` opens a NEW
console, so the child's streams never came back through our pipes. The
factory knew the repair had failed and could not say why.

Unity keeps its own log. `unity doctor --tail 300` had the record for
that exact process -- pid 46052, 11:11:17.637:

    CLI command completed with an expected non-success state
    { command: 'install', code: 'COMMAND_FAILED',
      message: 'One or more modules require license acceptance.
                Pass --accept-eula to accept all module license terms
                and proceed.' }

So rc 6 was NOT an elevation failure. The repair got past UAC and past
`Error: Editor already installed in this location.` -- `--force` works --
and stopped at the Android SDK/NDK/OpenJDK licence terms, because
`accept_module_eula` is false and `--non-interactive` makes it fail fast
instead of hanging. That is the designed behaviour. The defect was that
the reason was invisible.

WHAT THESE TESTS HOLD

**An elevated step reports like any other.** Its stdout, stderr, argv and
exit code reach the log and the record.

**A failure asks Unity what happened**, and the account block is dropped
before anything is written down.

**A licence requirement becomes a gate, not another refused install.**

**Consent is Gary's, per-run, and never assumed.**
"""
from __future__ import annotations

import json

from factory.vrchat import bootstrap
from factory.vrchat import plan as planner
from factory.vrchat import probe
from factory.vrchat import unitycli
from factory.vrchat.probe import Ran
from factory.vrchat.state import BootstrapState
from factory.vrchat.steps import GATE_UNITY_MODULE_EULA

from .helpers import (ANDROID_MODULES, CLI_VERSION, OFFICIAL_TEMPLATES,
                      PINS, PROGRAM_FILES_DOTNET, FakeMachine, editor,
                      write_manifest)

SDK8 = {PROGRAM_FILES_DOTNET: ["8.0.424"]}

#: Unity's real message, verbatim.
UNITY_EULA_MESSAGE = (
    "One or more modules require license acceptance. Pass "
    "--accept-eula to accept all module license terms and proceed.")

BROKEN = editor("2022.3.22f1", android=False, modules_json=False,
                writable=False)


def _machine(editors=(BROKEN,), **kwargs):
    base = dict(dotnet_installs=SDK8, vpm_version="0.1.28",
                unity_cli=CLI_VERSION, templates=OFFICIAL_TEMPLATES,
                unity_licence="client_unavailable", hub=True, vcc=True,
                unity_editor_installed=True, editors=list(editors))
    base.update(kwargs)
    return FakeMachine(**base)


# =====================================================================
# The evidence gap
# =====================================================================

def test_the_wrapper_redirects_through_an_inner_powershell():
    """`-Verb RunAs` cannot redirect, so the elevated process is a shell.

    ShellExecute has no stream redirection -- combining `-Verb` with
    `-RedirectStandardOutput` is not even a valid parameter set. So the
    thing that gets elevated is PowerShell, which runs Unity and
    redirects into files this process owns.
    """
    argv = unitycli.elevated_argv(
        r"C:\u\unity.exe", ("install", "2022.3.22f1", "--force"),
        stdout_path=r"C:\ev\r.out", stderr_path=r"C:\ev\r.err")
    command = argv[-1]

    assert argv[:3] == ("powershell", "-NoProfile", "-Command")
    assert "-FilePath 'powershell'" in command
    assert "-Verb RunAs" in command
    assert "-Wait" in command and "-PassThru" in command
    assert "1> " in command and "2> " in command
    assert "r.out" in command and "r.err" in command
    assert "exit $p.ExitCode" in command
    # RunAs and redirection are never combined on the same call.
    assert "-RedirectStandardOutput" not in command


def test_captured_output_survives_powershells_utf16():
    r"""PowerShell's `1>` writes UTF-16LE with a BOM, not UTF-8.

    Measured: the bytes come back `\xff\xfe` then wide characters, and a
    plain UTF-8 read raises -- which would have replaced one silent
    evidence gap with another.
    """
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp())
    utf16 = tmp / "a.out"
    utf16.write_bytes(b"\xff\xfe" + "Unity says hi".encode("utf-16-le"))
    assert unitycli.read_captured(utf16) == "Unity says hi"

    plain = tmp / "b.out"
    plain.write_text("plain utf-8", encoding="utf-8")
    assert unitycli.read_captured(plain) == "plain utf-8"

    bom = tmp / "c.out"
    bom.write_text("with bom", encoding="utf-8-sig")
    assert unitycli.read_captured(bom) == "with bom"

    # Never raises -- this is the code that explains failures.
    assert unitycli.read_captured(tmp / "nope.out") == ""


def test_an_elevated_step_reports_its_streams(tmp_path, pins_file):
    """The whole defect, inverted: rc 6 arrives WITH its reason."""
    write_manifest(tmp_path)
    evidence = tmp_path / "builds/_vrchat-env/elevated"
    # DELIBERATELY NOT CREATED HERE. This test used to mkdir it, which
    # is exactly why it stayed green while the live run failed: nothing
    # in the factory created it, PowerShell could not open the
    # redirection, and the repair exited 0 without running Unity.
    machine = _machine()

    def refusing(argv, **kwargs):
        if argv[0] == "powershell" and "-Verb Run" + "As" in " ".join(argv):
            # The elevated shell wrote its files and exited 6.
            (evidence / "unity-editor-repair.out").write_bytes(
                b"\xff\xfe" + UNITY_EULA_MESSAGE.encode("utf-16-le"))
            (evidence / "unity-editor-repair.err").write_text(
                "", encoding="utf-8")
            return Ran(tuple(argv), 6, "", "")
        return machine.run(argv, **kwargs)

    _, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=refusing, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    log = (tmp_path / "builds/_vrchat-env/bootstrap.log").read_text(
        encoding="utf-8")
    assert "EXIT unity-editor-repair: 6" in log
    # ...and this time the reason is right there with it.
    assert "require license acceptance" in log
    assert "MODULE-EULA unity-editor-repair" in log
    assert record["this_run"]["executed_steps"][-1]["returncode"] == 6

    # And THIS run -- the one that discovered it -- already explains
    # the licence, rather than making Gary run again to find out.
    from factory.vrchat import report as reporting
    assert (record["module_eula_required"]["message"]
            == UNITY_EULA_MESSAGE)
    shown = "\n".join(reporting.module_eula_lines(record))
    assert "UNITY MODULE LICENCE TERMS" in shown
    assert "android-ndk-r23b" in shown


def test_the_capture_directory_is_made_by_the_factory(tmp_path,
                                                      pins_file):
    """The live defect. Nobody created it, so nothing could be written.

    PowerShell will not create a redirection target's directory. When it
    is missing the native command never runs, `$LASTEXITCODE` is never
    set, and `exit $null` exits ZERO -- a repair that never started,
    recorded as a success.
    """
    write_manifest(tmp_path)
    evidence = tmp_path / "builds/_vrchat-env/elevated"
    machine = _machine()
    seen = {}

    def watching(argv, **kwargs):
        if argv[0] == "powershell" and "-Verb Run" + "As" in " ".join(argv):
            seen["existed"] = evidence.is_dir()
            return Ran(tuple(argv), 6, "", "")
        return machine.run(argv, **kwargs)

    bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=watching, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    assert seen.get("existed") is True, (
        "the elevated step ran with nowhere to write its evidence")


def test_exit_zero_that_fails_its_check_is_still_diagnosed(tmp_path,
                                                           pins_file):
    """rc 0 + verified false is a failure, and needs the same answer.

    Live, the repair returned 0 without running Unity. Because the
    diagnosis hung off the exit code alone, nothing asked Unity what
    had happened and no licence gate appeared.
    """
    write_manifest(tmp_path)
    machine = _machine()

    def silently_succeeding(argv, **kwargs):
        if argv[0] == "powershell" and "-Verb Run" + "As" in " ".join(argv):
            return Ran(tuple(argv), 0, "", "")
        if "doctor" in argv and "--tail" in argv:
            machine.calls.append(tuple(argv))
            return Ran(tuple(argv), 0,
                       "recentLog.282 { command: 'install', "
                       "code: 'COMMAND_FAILED', message: '"
                       + UNITY_EULA_MESSAGE + "' }", "")
        return machine.run(argv, **kwargs)

    _, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=silently_succeeding, exists=machine.exists,
        which=machine.which, list_editors=machine.list_editors,
        machine_env=machine.env, env={}, modules={})

    step = record["this_run"]["executed_steps"][-1]
    assert step["returncode"] == 0
    assert step["verified"] is False

    asked = [c for c in machine.calls if "doctor" in c and "--tail" in c]
    assert asked, (
        "a step that failed its postcondition never asked Unity why")

    # And a licence answer still raises the gate, even at rc 0.
    log = (tmp_path / "builds/_vrchat-env/bootstrap.log").read_text(
        encoding="utf-8")
    assert "MODULE-EULA unity-editor-repair" in log
    assert record["module_eula_required"]["message"] == UNITY_EULA_MESSAGE


def test_a_failure_asks_unity_what_happened(tmp_path, pins_file):
    """`unity doctor --tail` is how the real cause was found."""
    write_manifest(tmp_path)
    machine = _machine()

    def failing(argv, **kwargs):
        if argv[0] == "powershell":
            return Ran(tuple(argv), 6, "", "")
        return machine.run(argv, **kwargs)

    bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=failing, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    asked = [c for c in machine.calls
             if "doctor" in c and "--tail" in c]
    assert asked, "Unity's own log was never consulted"


def test_the_account_block_is_dropped_before_anything_is_written():
    """Gary's name and email have no business in a shared record."""
    doctor = "\n".join([
        "platform\twin32",
        "cliVersion\t1.0.0-beta.6",
        "auth.loggedIn\ttrue",
        "auth.name\tGary Barrios",
        "auth.email\tdeveloper@example.invalid",
        "auth.serviceAccountClientId\t",
        'recentLog.1\t{"msg":"something useful"}',
    ])
    kept = unitycli.redact_doctor(doctor)
    joined = "\n".join(kept)

    assert "Gary Barrios" not in joined
    assert "developer@example.invalid" not in joined
    assert "auth.name" not in joined
    assert "auth.email" not in joined
    # The diagnostic value survives.
    assert any("something useful" in line for line in kept)
    assert any("cliVersion" in line for line in kept)
    # loggedIn is a fact, not an identity.
    assert any("auth.loggedIn" in line for line in kept)


# =====================================================================
# Recognising Unity's licence requirement
# =====================================================================

def test_the_real_message_is_recognised():
    assert unitycli.needs_module_eula(UNITY_EULA_MESSAGE) is True
    assert unitycli.eula_message(UNITY_EULA_MESSAGE) == \
        UNITY_EULA_MESSAGE


def test_it_is_found_inside_the_log_line_it_really_arrived_in():
    line = ('{"level":"warn","moduleName":"cli","msg":"CLI command '
            "completed with an expected non-success state { command: "
            "'install', code: 'COMMAND_FAILED', message: '"
            + UNITY_EULA_MESSAGE + "' }\"}")
    assert unitycli.needs_module_eula(line) is True
    assert unitycli.eula_message(line).startswith("One or more modules")


def test_unrelated_failures_are_not_mistaken_for_a_licence(tmp_path):
    for other in ("Editor already installed in this location.",
                  "No modules found to install.",
                  "Editor 2022.3.62f1 is not installed.",
                  "Access to the path '...' is denied."):
        assert unitycli.needs_module_eula(other) is False


def test_what_acceptance_covers_is_measured_never_invented():
    """Unity exposes no licence text, so none is written here."""
    subject = unitycli.eula_subject(
        {"modules": [{"id": m["id"], "name": m["name"],
                      "bytes": m["downloadSize"]}
                     for m in ANDROID_MODULES],
         "total_bytes": 1786111422})

    assert subject["module_ids"][0] == "android"
    assert "android-ndk-r23b" in subject["module_ids"]
    assert len(subject["modules"]) == 9
    assert subject["total_bytes"] == 1786111422
    # No licence name, no summary of terms, no URL -- because the CLI
    # gives none, and a plausible-sounding one would be worse than none.
    assert subject["licence_text_available"] is False
    assert "exposes no licence identity" in subject["note"]


# =====================================================================
# The gate, and consent
# =====================================================================

def _recorded(tmp_path):
    state = BootstrapState(
        tmp_path / "builds/_vrchat-env" / "state.json")
    state.note_module_eula({
        "message": UNITY_EULA_MESSAGE,
        "subject": unitycli.eula_subject(
            {"modules": [{"id": m["id"], "name": m["name"],
                          "bytes": m["downloadSize"]}
                         for m in ANDROID_MODULES],
             "total_bytes": 1786111422}),
        "step": "unity-editor-repair"})
    return state


def test_a_recorded_requirement_becomes_a_gate(tmp_path):
    write_manifest(tmp_path)
    machine = _machine()
    found = probe.probe_all(PINS, tmp_path, run=machine.run,
                            which=machine.which, exists=machine.exists,
                            list_editors=machine.list_editors,
                            env=machine.env)
    state = _recorded(tmp_path)

    steps = planner.plan_steps(found, PINS, tmp_path,
                               module_eula=state.module_eula)
    repair = next(s for s in steps if s.id == "unity-editor-repair")
    assert repair.human_gate == GATE_UNITY_MODULE_EULA
    assert repair.detail["module_eula"]["message"] == UNITY_EULA_MESSAGE


def test_the_gate_stops_the_run_instead_of_installing_again(
        tmp_path, pins_file):
    """Not another refused install. Unity already told us."""
    write_manifest(tmp_path)
    _recorded(tmp_path)
    machine = _machine()

    code, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    assert code == bootstrap.EXIT_NOT_READY
    gate = record["outstanding"]["current_gate"]
    assert gate["gate"] == GATE_UNITY_MODULE_EULA
    assert "--accept-module-eula" in gate["action"]
    # Nothing was run again. (The probe's own PowerShell signature
    # check is not an install; the elevated repair is what must not
    # have happened.)
    assert not any("-Verb RunAs" in " ".join(c) for c in machine.calls)
    assert record["this_run"]["executed_steps"] == []


def test_the_gate_explains_exactly_what_is_covered(tmp_path,
                                                   pins_file):
    from factory.vrchat import report as reporting

    write_manifest(tmp_path)
    _recorded(tmp_path)
    machine = _machine()
    _, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={})

    lines = "\n".join(reporting.module_eula_lines(record))
    assert UNITY_EULA_MESSAGE in lines
    assert "android-ndk-r23b" in lines
    assert "9 modules" in lines
    assert "1703 MB" in lines or "1704 MB" in lines
    assert "exposes no licence identity" in lines


def test_without_consent_accept_eula_is_never_passed(tmp_path):
    write_manifest(tmp_path)
    machine = _machine(editors=(editor("2022.3.22f1", android=False,
                                       modules_json=True),))
    found = probe.probe_all(PINS, tmp_path, run=machine.run,
                            which=machine.which, exists=machine.exists,
                            list_editors=machine.list_editors,
                            env=machine.env)
    step = next(s for s in planner.plan_steps(found, PINS, tmp_path)
                if s.id == "unity-android-module")
    assert "--accept-eula" not in step.argv
    assert PINS["unity"]["accept_module_eula"] is False


def test_consent_passes_accept_eula_exactly_once(tmp_path, pins_file):
    write_manifest(tmp_path)
    _recorded(tmp_path)
    machine = _machine(editors=(editor("2022.3.22f1", android=False,
                                       modules_json=True),))

    _, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={}, accept_module_eula=True)

    # Real installs, not the `--help` pages the probe reads.
    installs = [c for c in machine.calls
                if ("install-modules" in c or "--force" in c)
                and "--help" not in c and "--dry-run" not in c
                and "-l" not in c]
    assert installs, "the install did run"
    for call in installs:
        assert call.count("--accept-eula") == 1, call

    consent = record["consent"]
    assert consent["module_eula"] is True
    assert "this run only" in consent["given_by"]
    assert consent["pin_unchanged"] is True
    # No account information rode along with the consent.
    text = json.dumps(consent).lower()
    assert "@" not in text and "gary" not in text


def test_consent_does_not_touch_the_pin_on_disk(tmp_path, pins_file):
    write_manifest(tmp_path)
    _recorded(tmp_path)
    before = pins_file.read_text(encoding="utf-8")
    machine = _machine()

    bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={}, accept_module_eula=True)

    assert pins_file.read_text(encoding="utf-8") == before
    assert "accept_module_eula = false" in before


def test_the_repo_pin_is_still_false():
    import tomllib
    from pathlib import Path

    pins = tomllib.loads(
        (Path(bootstrap.REPO_ROOT) / "config" /
         "vrchat-environment.toml").read_text(encoding="utf-8"))["vrchat"]
    assert pins["unity"]["accept_module_eula"] is False


def test_consent_lifts_the_gate_and_clears_the_record(tmp_path,
                                                      pins_file):
    write_manifest(tmp_path)
    _recorded(tmp_path)
    machine = _machine(editors=(editor("2022.3.22f1", android=False,
                                       modules_json=True),))

    _, record = bootstrap.run(
        "bootstrap", pins_path=pins_file, repo_root=tmp_path,
        runner=machine.run, exists=machine.exists, which=machine.which,
        list_editors=machine.list_editors, machine_env=machine.env,
        env={}, modules={}, accept_module_eula=True)

    assert record["outstanding"]["current_gate"] is None
    state = BootstrapState(
        tmp_path / "builds/_vrchat-env" / "state.json")
    assert state.module_eula is None
    assert record["observed"]["unity_editor"][
        "android_build_support"] is True


def test_the_frozen_masters_artefacts_are_untouched():
    frozen = bootstrap._guard_frozen(bootstrap.REPO_ROOT)
    if frozen.get("note"):
        import pytest
        pytest.skip("no frozen work directory on this machine")
    assert frozen["checked"] == 8
    assert frozen["unchanged"] is True
