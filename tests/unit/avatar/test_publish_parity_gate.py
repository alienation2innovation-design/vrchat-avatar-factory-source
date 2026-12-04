"""The SOURCE_PARITY publish gate.

It refuses on links 1-4 for THIS platform and on nothing else. That
narrowness is the design: a stale server package is the reason to
publish, and an attestation cannot precede the build it attests, so a
gate that consulted either would deadlock the staged recovery this
whole layer exists to permit.
"""
from __future__ import annotations

from factory.avatar import publish as publish_mod


def preflight():
    return {"authentication": {"state": "authenticated",
                               "can_publish_avatars": True},
            "visibility": {"allowed": True,
                           "release_status": "private"},
            "thumbnail": {"rendered": True}}


def evidence(parity, platform="pc"):
    return {"assembled": True, "build_tested": True,
            "licensing_ok": True, "platform": platform,
            "source_parity": parity,
            # These tests are about the PARITY gate, so the motion
            # certificate is stated as satisfied. It has its own file.
            "motion_certificate": {"satisfied": True,
                                   "certificate_id": "cert-x",
                                   "required_failed": [],
                                   "required_unmeasured": []}}


CURRENT = {"local_chain_current": True, "links_not_current": []}


def _stale_import(platform="pc"):
    return {
        "local_chain_current": False,
        "links_not_current": ["unity_import", "build"],
        "links": {
            "unity_import": {
                "status": "STALE",
                "why": "the imported model is not the FBX the "
                       "manifest names: 63622271a44c against "
                       "42231129850a"},
            "build": {"status": "UNPROVEN",
                      "why": "the assemble report records asset "
                             "FILENAMES and no digests"}}}


def test_a_stale_unity_import_stops_the_publish():
    decision = publish_mod.evaluate(
        preflight(),
        {"rights_confirmed": True, "upload_approved": True},
        evidence(_stale_import()))
    assert decision["may_upload"] is False
    assert decision["gate"]["gate"] == publish_mod.GATE_SOURCE_PARITY
    assert "source_parity" in decision["missing"]
    assert "source_parity" in decision["blocked_by"]


def test_the_gate_says_which_link_and_what_it_measured():
    """An operator who is told only 'parity failed' has to go and
    find out what for."""
    decision = publish_mod.evaluate(
        preflight(),
        {"rights_confirmed": True, "upload_approved": True},
        evidence(_stale_import()))
    why = decision["gate"]["why"]
    assert "unity_import: STALE" in why
    assert "63622271a44c" in why
    assert "build: UNPROVEN" in why


def test_source_parity_is_checked_before_the_human_gates():
    """Asking a person to confirm rights on a bundle the factory
    already knows is stale wastes the one thing gates are for."""
    decision = publish_mod.evaluate(
        preflight(),
        {"rights_confirmed": False, "upload_approved": False},
        evidence(_stale_import()))
    assert decision["gate"]["gate"] == publish_mod.GATE_SOURCE_PARITY


def test_an_unmeasured_chain_is_not_a_passing_chain():
    """Absence of evidence is failure. A publish that could not
    measure the chain must not proceed as though it were fine."""
    decision = publish_mod.evaluate(
        preflight(),
        {"rights_confirmed": True, "upload_approved": True},
        {"assembled": True, "build_tested": True,
         "licensing_ok": True})
    assert decision["may_upload"] is False
    assert decision["gate"]["gate"] == publish_mod.GATE_SOURCE_PARITY


def test_a_current_chain_lets_the_run_reach_the_human_gates():
    decision = publish_mod.evaluate(
        preflight(),
        {"rights_confirmed": False, "upload_approved": False},
        evidence(CURRENT))
    assert decision["gate"]["gate"] == publish_mod.GATE_RIGHTS


def test_a_current_chain_and_every_approval_permits_the_upload():
    decision = publish_mod.evaluate(
        preflight(),
        {"rights_confirmed": True, "upload_approved": True},
        evidence(CURRENT))
    assert decision["may_upload"] is True
    assert decision["gate"] is None


def test_the_gate_names_this_platforms_command_not_the_other_ones():
    """A gate that prints the wrong platform's command is worse than
    no gate: it was obeyed exactly once and published PC."""
    decision = publish_mod.evaluate(
        preflight(),
        {"rights_confirmed": True, "upload_approved": True},
        evidence(_stale_import("android"), platform="android"))
    assert "--platform android" in decision["gate"]["one_action"]


def test_the_gate_sends_the_operator_to_assemble_not_to_publish():
    """The fix for a stale import is to import again. Telling an
    operator to re-run publish would loop them."""
    decision = publish_mod.evaluate(
        preflight(),
        {"rights_confirmed": True, "upload_approved": True},
        evidence(_stale_import()))
    assert decision["gate"]["one_action"].startswith(
        "af-avatar.cmd assemble ")


def test_source_parity_is_a_required_condition():
    assert "source_parity" in publish_mod.REQUIRED
