"""Detection: absent is a fact, present-and-wrong is a refusal.

None of these launch an installer, read the real registry or touch the
network. Every probe takes its runner, and the runner is a fake.
"""
from __future__ import annotations

from factory.vrchat import probe

from .helpers import PINS, FakeMachine, editor, write_installer, write_project


# ------------------------------------------------------------ .NET SDK

def test_a_runtime_without_an_sdk_is_not_satisfied():
    """The exact state of this machine, and the one that fooled us.

    "present" and "satisfied" say different things here, and they have
    to. A dotnet executable IS on the machine -- Program Files has one,
    PATH finds it, it runs. It simply has no SDK, so it cannot run
    "dotnet tool install". Reporting it absent would be a lie that
    happens to reach the right conclusion.
    """
    machine = FakeMachine(dotnet_sdks=[])
    found = probe.probe_dotnet(PINS, run=machine.run, which=machine.which,
                               exists=machine.exists, env=machine.env)
    assert found.present is True
    assert found.satisfied is False
    assert found.detail["any_sdk_anywhere"] is False
    assert "runtime cannot run" in found.detail["why"]


def test_the_pinned_major_line_is_satisfied_by_any_patch():
    machine = FakeMachine(dotnet_sdks=["8.0.404"])
    found = probe.probe_dotnet(PINS, run=machine.run, which=machine.which,
                               exists=machine.exists, env=machine.env)
    assert found.satisfied is True
    assert found.version == "8.0.404"


def test_the_highest_patch_of_the_pinned_line_wins():
    machine = FakeMachine(dotnet_sdks=["8.0.100", "8.0.404", "8.0.99"])
    found = probe.probe_dotnet(PINS, run=machine.run, which=machine.which,
                               exists=machine.exists, env=machine.env)
    assert found.version == "8.0.404"


def test_a_different_major_does_not_satisfy_the_pin():
    machine = FakeMachine(dotnet_sdks=["6.0.400", "9.0.100"])
    found = probe.probe_dotnet(PINS, run=machine.run, which=machine.which,
                               exists=machine.exists, env=machine.env)
    assert found.present is True
    assert found.satisfied is False
    assert "no .NET 8.x SDK" in found.detail["why"]


def test_no_dotnet_at_all():
    machine = FakeMachine()
    found = probe.probe_dotnet(PINS, run=machine.run,
                               which=lambda name: None,
                               exists=machine.exists, env=machine.env)
    assert found.present is False
    assert "no dotnet executable" in found.detail["why"]


# ---------------------------------------------------------------- vpm

def test_vpm_absent():
    machine = FakeMachine(vpm_version=None)
    found = probe.probe_vpm(PINS, run=machine.run, which=machine.which,
                            exists=machine.exists, env=machine.env)
    assert found.satisfied is False


def test_vpm_reports_its_version():
    machine = FakeMachine(vpm_version="0.1.31")
    found = probe.probe_vpm(PINS, run=machine.run, which=machine.which,
                            exists=machine.exists, env=machine.env)
    assert found.satisfied is True
    assert found.version == "0.1.31"


# ------------------------------------------------------- Unity editors

def test_the_pinned_editor_with_android_is_satisfied():
    machine = FakeMachine(vpm_version="0.1.31",
                          editors=[editor("2022.3.22f1", android=True)])
    vpm = probe.probe_vpm(PINS, run=machine.run, which=machine.which,
                          exists=machine.exists, env=machine.env)
    found = probe.probe_unity(PINS, vpm, run=machine.run,
                              list_editors=machine.list_editors)
    assert found.satisfied is True
    assert found.version == "2022.3.22f1"
    assert found.detail["android_module"] is True


def test_the_pinned_editor_without_android_is_still_satisfied_but_noted():
    """Android is for the Quest pipeline, not for PC readiness."""
    machine = FakeMachine(vpm_version="0.1.31",
                          editors=[editor("2022.3.22f1", android=False)])
    vpm = probe.probe_vpm(PINS, run=machine.run, which=machine.which,
                          exists=machine.exists, env=machine.env)
    found = probe.probe_unity(PINS, vpm, run=machine.run,
                              list_editors=machine.list_editors)
    assert found.satisfied is True
    assert found.detail["android_module"] is False
    assert "Android" in found.detail["why_partial"]


def test_a_newer_unity_is_never_a_candidate():
    """The refusal VRChat's own docs ask for, in code."""
    machine = FakeMachine(vpm_version="0.1.31",
                          editors=[editor("2023.2.20f1"),
                                   editor("6000.0.1f1")])
    vpm = probe.probe_vpm(PINS, run=machine.run, which=machine.which,
                          exists=machine.exists, env=machine.env)
    found = probe.probe_unity(PINS, vpm, run=machine.run,
                              list_editors=machine.list_editors)
    assert found.present is True          # editors exist
    assert found.satisfied is False       # none of them is the pin
    assert found.version is None          # and none is nominated
    assert found.detail["unsupported_editors_present"] == [
        "2023.2.20f1", "6000.0.1f1"]
    assert "will not load" in found.detail["why"]


def test_the_pin_is_chosen_even_when_a_newer_editor_sits_beside_it():
    machine = FakeMachine(vpm_version="0.1.31",
                          editors=[editor("6000.0.1f1"),
                                   editor("2022.3.22f1")])
    vpm = probe.probe_vpm(PINS, run=machine.run, which=machine.which,
                          exists=machine.exists, env=machine.env)
    found = probe.probe_unity(PINS, vpm, run=machine.run,
                              list_editors=machine.list_editors)
    assert found.satisfied is True
    assert found.version == "2022.3.22f1"


# ------------------------------------------------------------- project

def test_a_missing_project_is_reported_calmly(tmp_path):
    found = probe.probe_project(PINS, tmp_path)
    assert found.present is False
    assert found.satisfied is False
    assert "no Unity project" in found.detail["why"]


def test_a_complete_project_is_satisfied(tmp_path):
    write_project(tmp_path)
    found = probe.probe_project(PINS, tmp_path)
    assert found.satisfied is True
    assert found.detail["packages"]["com.vrchat.avatars"] == "3.7.0"
    assert found.detail["missing_packages"] == []


def test_a_project_missing_a_required_package_is_not_satisfied(tmp_path):
    write_project(tmp_path, packages={"com.vrchat.base": "3.7.0"})
    found = probe.probe_project(PINS, tmp_path)
    assert found.present is True
    assert found.satisfied is False
    assert found.detail["missing_packages"] == ["com.vrchat.avatars"]


def test_a_project_on_the_wrong_editor_is_not_satisfied(tmp_path):
    write_project(tmp_path, unity="2023.2.20f1")
    found = probe.probe_project(PINS, tmp_path)
    assert found.satisfied is False
    assert "not the pinned" in found.detail["why"]


def test_a_corrupt_manifest_is_a_reason_not_a_crash(tmp_path):
    project = write_project(tmp_path)
    (project / "Packages" / "vpm-manifest.json").write_text(
        "{not json", encoding="utf-8")
    found = probe.probe_project(PINS, tmp_path)
    assert found.satisfied is False
    assert "cannot read vpm-manifest.json" in found.detail["why"]


# ----------------------------------------------------- the VCC installer

def test_the_installer_is_found_by_glob_and_hashed(tmp_path):
    installer = write_installer(tmp_path)
    pins = dict(PINS)
    pins["vcc"] = dict(PINS["vcc"], installer_dir=str(tmp_path / "Downloads"))
    found = probe.discover_vcc_installer(pins)
    assert found.satisfied is True
    assert found.path == str(installer)
    assert len(found.detail["sha256"]) == 64
    assert found.detail["bytes"] == installer.stat().st_size


def test_no_installer_is_a_stated_absence(tmp_path):
    pins = dict(PINS)
    pins["vcc"] = dict(PINS["vcc"], installer_dir=str(tmp_path / "nope"))
    found = probe.discover_vcc_installer(pins)
    assert found.present is False
    assert "no file matching" in found.detail["why"]


def test_the_signature_is_read_from_the_file_not_the_filename(tmp_path):
    machine = FakeMachine()
    fields = probe.verify_installer_signature("X.exe", run=machine.run)
    assert fields["trusted"] is True
    assert fields["ProductVersion"] == "2.4.5"
    assert "VRCHAT INC" in fields["Subject"]


def test_an_untrusted_signature_is_not_trusted(tmp_path):
    machine = FakeMachine(signature_status="HashMismatch")
    fields = probe.verify_installer_signature("X.exe", run=machine.run)
    assert fields["trusted"] is False
    assert fields["Status"] == "HashMismatch"
