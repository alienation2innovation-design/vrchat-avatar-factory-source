"""Live fire. These touch the real machine and are skipped by default.

They run only when someone deliberately sets ``AF_LIVE_INSTALL=1``,
the same shape as the Blender integration tests: an environment test
that silently installed Unity the first time somebody typed ``pytest``
would be a worse bug than anything it could catch.

Even sanctioned, these do not INSTALL. They exercise the read-only half
against the real machine -- the probes, the pins, the signature check --
because that is the half a fake can get wrong without anyone noticing.
Installation is Gary running `af-vrchat.cmd bootstrap`, once, with the
UAC prompts that implies.
"""
from __future__ import annotations

import pytest

from factory.vrchat import bootstrap, probe

pytestmark = pytest.mark.live_install


def test_the_real_machine_can_be_probed_without_changing_it():
    pins = bootstrap.load_pins()
    found = bootstrap.observe(pins, bootstrap.REPO_ROOT)
    assert set(found) == {"dotnet", "vpm", "hub", "unity", "vcc",
                          "vcc_installer", "project"}
    for name, component in found.items():
        assert isinstance(component.present, bool), name


def test_the_downloaded_installer_is_signed_by_vrchat():
    """The filename says 2.4.5; the file itself has to agree."""
    pins = bootstrap.load_pins()
    installer = probe.discover_vcc_installer(pins)
    if not installer.present:
        pytest.skip("no VCC installer downloaded on this machine")
    signature = probe.verify_installer_signature(installer.path)
    assert signature["Status"] == "Valid", signature
    assert "VRCHAT INC" in signature["Subject"].upper()
    assert signature["ProductName"] == "VRChat Creator Companion"
    assert signature["ProductVersion"]


def test_status_against_the_real_machine_produces_a_report():
    code, record = bootstrap.run("status")
    assert record["VRCHAT_ENVIRONMENT"] in {"READY", "BLOCKED"}
    assert code in {bootstrap.EXIT_OK, bootstrap.EXIT_NOT_READY}
    assert record["frozen_masters"]["unchanged_through_bootstrap"] is True
