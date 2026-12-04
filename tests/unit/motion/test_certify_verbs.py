"""The four verbs, and the one instruction they each have to get right.

    open-generation   opens a release round at the current master
    certify-motion    issues a Motion Certificate, or refuses
    certify-release   every advertised platform at one generation
    attest            records that a PERSON wore it

None of them transmits anything, all of them fail closed, and every
gate they print has to name a command the CLI actually accepts -- a
gate that names a command the CLI then rejects is worse than silence,
which this project learned once already when AUTO4 printed
`publish <id> --login` and the CLI refused it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.avatar import certify as certify_mod
from factory.avatar import cli as cli_mod
from factory.avatar import ledger as ledger_mod
from factory.avatar import parity as parity_mod
from factory.avatar import publish as publish_mod
from factory.avatar import release as release_mod
from factory.motion import store as store_mod

REPO_ROOT = Path(__file__).resolve().parents[3]

# THE HERMETIC / LIVE BOUNDARY.
#
# Two tests below drive the real `manifests/lord-zyvrax.json`, which
# cites paths under `builds/_work/` and `builds/_unity/`. `builds/` is
# gitignored, so a git worktree has NO builds/ directory at all and both
# tests raise ManifestError there -- while passing in the main checkout.
#
# Every F1 lane whose required_tests named `tests/unit/motion` therefore
# reported exit 1 for a reason that had nothing to do with the lane, and
# `laneresult` refuses DELIVERED alongside a non-zero exit code. Lane A
# and Lane D both filed PARTIAL for exactly this and said so.
#
# The rule this settles: a freshly-created worktree must be able to run
# its declared UNIT contract without artifacts git deliberately does not
# carry. These are LIVE INTEGRATION checks against real build output, so
# they are marked and skipped when that output is absent -- never
# deselected by hand, and never faked as passing. `-m "not live_evidence"`
# selects them out explicitly; the marker is registered in
# tests/conftest.py.
_LIVE_BUILDS = (REPO_ROOT / "builds" / "_work").is_dir() and \
    (REPO_ROOT / "builds" / "_unity").is_dir()
_live_only = pytest.mark.skipif(
    not _LIVE_BUILDS,
    reason="builds/_work and builds/_unity are gitignored and absent from "
           "this checkout; manifests/lord-zyvrax.json cites paths inside "
           "them, so this is a live integration check, not a unit test")


# --------------------------------------------------------------------
# The MOTION_CERTIFICATE publish gate
# --------------------------------------------------------------------

def _preflight():
    return {"authentication": {"state": "authenticated",
                               "can_publish_avatars": True},
            "visibility": {"allowed": True,
                           "release_status": "private"},
            "thumbnail": {"rendered": True}}


def _evidence(certificate, platform="pc"):
    return {"assembled": True, "build_tested": True,
            "licensing_ok": True, "platform": platform,
            "source_parity": {"local_chain_current": True,
                              "links_not_current": []},
            "motion_certificate": certificate}


def _approved():
    return {"rights_confirmed": True, "upload_approved": True}


def test_no_certificate_is_never_a_pass():
    """A publish with no certificate is a publish of an artefact
    nobody measured."""
    decision = publish_mod.evaluate(
        _preflight(), _approved(), _evidence(None))
    assert decision["may_upload"] is False
    assert decision["gate"]["gate"] == \
        publish_mod.GATE_MOTION_CERTIFICATE
    assert "never measured" in decision["gate"]["why"]


def test_a_red_certificate_stops_the_publish_and_names_the_gates():
    decision = publish_mod.evaluate(
        _preflight(), _approved(), _evidence({
            "satisfied": False,
            "required_failed": ["elbow_fraction", "min_reach"],
            "required_unmeasured": []}))
    assert decision["may_upload"] is False
    why = decision["gate"]["why"]
    assert "elbow_fraction" in why and "min_reach" in why
    assert "waiving a red gate" in why


def test_an_unmeasured_certificate_says_so_separately():
    """'the reach is short' and 'nobody measured the reach' want
    different actions from a human."""
    decision = publish_mod.evaluate(
        _preflight(), _approved(), _evidence({
            "satisfied": False, "required_failed": [],
            "required_unmeasured": ["curl_restores"]}))
    assert "NO EVIDENCE (never a pass)" in decision["gate"]["why"]


def test_a_satisfied_certificate_lets_the_run_continue():
    decision = publish_mod.evaluate(
        _preflight(), _approved(), _evidence({
            "satisfied": True, "required_failed": [],
            "required_unmeasured": []}))
    assert decision["may_upload"] is True


def test_the_certificate_gate_is_checked_before_the_human_ones():
    decision = publish_mod.evaluate(
        _preflight(),
        {"rights_confirmed": False, "upload_approved": False},
        _evidence(None))
    assert decision["gate"]["gate"] == \
        publish_mod.GATE_MOTION_CERTIFICATE


def test_every_gate_names_a_command_the_cli_accepts():
    """A gate that names a command the CLI then rejects is worse than
    no instruction at all. AUTO4 printed `publish <id> --login` and
    the CLI refused it, which is why this rule exists.
    """
    parser_commands = _cli_commands()
    for evidence, approvals in (
            (_evidence(None), _approved()),
            (_evidence({"satisfied": True, "required_failed": [],
                        "required_unmeasured": []}),
             {"rights_confirmed": False, "upload_approved": False}),
            (_evidence({"satisfied": True, "required_failed": [],
                        "required_unmeasured": []}),
             {"rights_confirmed": True, "upload_approved": False}),
            ({"assembled": True, "build_tested": True,
              "licensing_ok": True}, _approved()),
    ):
        decision = publish_mod.evaluate(_preflight(), approvals,
                                        evidence)
        action = decision["gate"]["one_action"]
        assert action.startswith("af-avatar.cmd "), action
        verb = action.split()[1]
        assert verb in parser_commands, (verb, action)
        # And a publish action must carry `--private`, because the CLI
        # refuses a publish without it.
        if verb == "publish":
            assert "--private" in action, action


def _cli_commands():
    import argparse

    found = set()
    original = argparse.ArgumentParser.parse_args

    def capture(self, args=None, namespace=None):
        for action in self._actions:
            if isinstance(action, argparse._SubParsersAction):
                found.update(action.choices)
        raise SystemExit(0)

    argparse.ArgumentParser.parse_args = capture
    try:
        cli_mod.main(["--help"])
    except SystemExit:
        pass
    finally:
        argparse.ArgumentParser.parse_args = original
    return found


def test_the_new_verbs_are_registered():
    commands = _cli_commands()
    for verb in ("certify-motion", "certify-release", "attest",
                 "open-generation"):
        assert verb in commands, verb


# --------------------------------------------------------------------
# open-generation
# --------------------------------------------------------------------

@pytest.fixture
def tree(tmp_path):
    """A small avatar with a real master pointer on disk."""
    root = tmp_path
    work = root / "builds" / "_work" / "av"
    work.mkdir(parents=True)
    master = work / "master.blend"
    master.write_bytes(b"MASTER-BYTES")
    sha = parity_mod.sha256_file(master)
    (work / "CURRENT-MASTER.json").write_text(json.dumps({
        "current": "builds/_work/av/master.blend",
        "current_sha256": sha,
        "promoted_utc": "2026-09-01T13:56:53Z"}), encoding="utf-8")
    manifest = {"avatar": {"id": "av"},
                "platforms": ["Windows", "Android"],
                "provenance": {
                    "master_pointer":
                        "builds/_work/av/CURRENT-MASTER.json"}}
    return {"root": root, "manifest": manifest, "sha": sha,
            "generation": ledger_mod.generation_id(sha)}


def test_opening_a_generation_appends_one_row(tree):
    result = certify_mod.open_generation(tree["root"],
                                         tree["manifest"])
    assert result["opened"] is True
    assert result["generation"] == tree["generation"]
    led = ledger_mod.Ledger.load(tree["root"], "av")
    assert led.intended_generation() == tree["generation"]
    assert len(led.rows) == 1


def test_opening_the_same_generation_twice_appends_nothing(tree):
    """The ledger is append-only, and a duplicate row every time
    somebody runs a verb would make its own history unreadable."""
    certify_mod.open_generation(tree["root"], tree["manifest"])
    again = certify_mod.open_generation(tree["root"],
                                        tree["manifest"])
    assert again["opened"] is False
    assert len(ledger_mod.Ledger.load(tree["root"], "av").rows) == 1


def test_a_master_that_does_not_resolve_refuses(tree):
    (tree["root"] / "builds" / "_work" / "av"
     / "CURRENT-MASTER.json").write_text("{}", encoding="utf-8")
    with pytest.raises(certify_mod.CertifyError):
        certify_mod.open_generation(tree["root"], tree["manifest"])


# --------------------------------------------------------------------
# attest
# --------------------------------------------------------------------

def test_an_attestation_refuses_on_a_stale_chain(tree):
    """Recording one against a chain that is not current would
    back-date it onto a build nobody wore, and the physical layer is
    worth exactly as much as that never happening."""
    certify_mod.open_generation(tree["root"], tree["manifest"])
    record = certify_mod.attest(tree["root"], tree["manifest"],
                               "Windows", worn=True)
    assert record["recorded"] is False
    assert any("link" in line for line in record["refusals"])
    # And nothing was written.
    led = ledger_mod.Ledger.load(tree["root"], "av")
    assert not [row for row in led.rows
                if row["event"] == "platform_attested"]


def test_an_attestation_without_worn_records_nothing(tree):
    """A person either wore it or this verb has nothing to record."""
    record = certify_mod.attest(tree["root"], tree["manifest"],
                               "Windows", worn=False)
    assert record["recorded"] is False
    assert any("Pass --worn" in line for line in record["refusals"])


def test_an_attestation_needs_a_current_motion_certificate(tree,
                                                            monkeypatch):
    """An attestation of an uncertified build records an opinion about
    nothing measurable."""
    certify_mod.open_generation(tree["root"], tree["manifest"])
    monkeypatch.setattr(
        certify_mod.parity_mod, "chain",
        lambda *a, **k: _green_chain(tree["generation"]))
    record = certify_mod.attest(tree["root"], tree["manifest"],
                               "Windows", worn=True)
    assert record["recorded"] is False
    assert any("no Motion Certificate is current" in line
               for line in record["refusals"])


def _green_chain(generation):
    links = {name: {"link": name, "status": parity_mod.CURRENT,
                    "why": "stated by the test"}
             for name in parity_mod.LINKS}
    links["physical_qa"] = {"link": "physical_qa",
                            "status": parity_mod.ABSENT,
                            "why": "nobody has worn it yet"}
    return {"links": links, "generation": generation,
            "links_not_current": ["physical_qa"],
            "chain_current": False, "local_chain_current": True}


def test_a_recorded_attestation_binds_to_the_certificate(tree,
                                                          monkeypatch):
    certify_mod.open_generation(tree["root"], tree["manifest"])
    monkeypatch.setattr(
        certify_mod.parity_mod, "chain",
        lambda *a, **k: _green_chain(tree["generation"]))
    store_mod.write(tree["root"], {
        "avatar_id": "av", "artifact": "master",
        "generation": tree["generation"],
        "certificate_sha256": "c" * 64,
        "certificate_id": "av:master:x:cccccccccccc",
        "motion_fingerprint": "f" * 64,
        "result": "MOTION_CERTIFIED", "at_utc": "2026-09-01T00:00:00Z"})

    record = certify_mod.attest(
        tree["root"], tree["manifest"], "Windows", worn=True,
        notes="worn on a Quest 3, arms tracked", recorded_by="Gary")
    assert record["recorded"] is True
    assert record["motion_certificate_id"] == \
        "av:master:x:cccccccccccc"
    assert record["motion_fingerprint"] == "f" * 64

    led = ledger_mod.Ledger.load(tree["root"], "av")
    assert led.attestation("Windows", tree["generation"]) is not None


# --------------------------------------------------------------------
# Invalidation
# --------------------------------------------------------------------

def test_a_texture_change_carries_the_attestation_forward(tree,
                                                           monkeypatch):
    _attested(tree, monkeypatch)
    result = certify_mod.invalidate_attestations(
        tree["root"], tree["manifest"], "f" * 64, "f" * 64,
        viewpoint_before=[0, 1.6, 0.1], viewpoint_after=[0, 1.6, 0.1])
    assert result["invalidated"] == []
    led = ledger_mod.Ledger.load(tree["root"], "av")
    assert led.attestation("Windows", tree["generation"]) is not None


def test_a_moved_fingerprint_invalidates_the_attestation(tree,
                                                          monkeypatch):
    _attested(tree, monkeypatch)
    result = certify_mod.invalidate_attestations(
        tree["root"], tree["manifest"], "f" * 64, "e" * 64)
    assert result["invalidated"] == [
        {"platform": "Windows", "generation": tree["generation"]}]
    led = ledger_mod.Ledger.load(tree["root"], "av")
    assert led.attestation("Windows", tree["generation"]) is None


def test_a_moved_viewpoint_invalidates_even_with_identical_geometry(
        tree, monkeypatch):
    """VRChat scales a wearer from the viewpoint, so it is a motion
    input no amount of unchanged mesh can vouch for."""
    _attested(tree, monkeypatch)
    result = certify_mod.invalidate_attestations(
        tree["root"], tree["manifest"], "f" * 64, "f" * 64,
        viewpoint_before=[0, 1.6, 0.1],
        viewpoint_after=[0, -0.106327, 1.613712])
    assert result["invalidated"]
    assert any("viewpoint" in reason
               for reason in result["decision"]["reasons"])


def _attested(tree, monkeypatch):
    certify_mod.open_generation(tree["root"], tree["manifest"])
    monkeypatch.setattr(
        certify_mod.parity_mod, "chain",
        lambda *a, **k: _green_chain(tree["generation"]))
    store_mod.write(tree["root"], {
        "avatar_id": "av", "artifact": "master",
        "generation": tree["generation"],
        "certificate_sha256": "c" * 64,
        "certificate_id": "av:master:x:cccccccccccc",
        "motion_fingerprint": "f" * 64,
        "result": "MOTION_CERTIFIED", "at_utc": "2026-09-01T00:00:00Z"})
    record = certify_mod.attest(tree["root"], tree["manifest"],
                               "Windows", worn=True)
    assert record["recorded"] is True


# --------------------------------------------------------------------
# The certificate store never mutates
# --------------------------------------------------------------------

def test_a_superseded_certificate_is_kept_exactly_as_issued(tmp_path):
    """It is the record of what was true when, which is what makes
    'who shipped the broken build' answerable."""
    first = {"avatar_id": "av", "artifact": "master",
             "generation": "gen1", "certificate_sha256": "a" * 64,
             "certificate_id": "av:master:gen1:aaaaaaaaaaaa",
             "result": "MOTION_REFUSED", "at_utc": "t1"}
    second = dict(first, generation="gen2",
                  certificate_sha256="b" * 64,
                  certificate_id="av:master:gen2:bbbbbbbbbbbb",
                  result="MOTION_CERTIFIED", at_utc="t2")
    store_mod.write(tmp_path, first)
    before = (store_mod.certificate_path(
        tmp_path, "av", "master", "gen1", "a" * 64).read_bytes())
    store_mod.write(tmp_path, second)

    after = (store_mod.certificate_path(
        tmp_path, "av", "master", "gen1", "a" * 64).read_bytes())
    assert after == before
    assert len(store_mod.history(tmp_path, "av")) == 2
    assert store_mod.current(tmp_path, "av", "master")[
        "generation"] == "gen2"


def test_a_certificate_for_another_generation_is_not_current(tmp_path):
    """Stale evidence never satisfies a newer generation."""
    store_mod.write(tmp_path, {
        "avatar_id": "av", "artifact": "master", "generation": "gen1",
        "certificate_sha256": "a" * 64, "certificate_id": "x",
        "result": "MOTION_CERTIFIED", "at_utc": "t1"})
    assert store_mod.current(tmp_path, "av", "master",
                             "gen1") is not None
    assert store_mod.current(tmp_path, "av", "master",
                             "gen2") is None


# --------------------------------------------------------------------
# certify-release, against the live tree
# --------------------------------------------------------------------

@pytest.mark.live_evidence
@_live_only
def test_certify_release_refuses_the_current_tree_and_says_why():
    """Every refusal at once, because a verdict that reveals its
    faults one run at a time costs an operator four round trips."""
    manifest = certify_mod.load_manifest(REPO_ROOT, "lord-zyvrax")
    verdict = certify_mod.certify_release(REPO_ROOT, manifest)
    assert verdict["result"] == release_mod.RELEASE_INCOMPLETE
    joined = " ".join(verdict["refusals"])

    # ASSERTED AS INVARIANTS, not as the sentences today's tree
    # happens to produce. Every phrase this test used to pin was true
    # only until the recovery wave fixed the thing it described --
    # "no release round is open" until one was opened, "the master
    # holds no Motion Certificate" until the sweeps were run -- and a
    # test that fails on a repair teaches whoever hits it to delete
    # it. What must hold at EVERY stage of a staged recovery is that
    # the release is incomplete, that it says why, and that the two
    # links no factory can establish on its own are among the reasons.
    assert verdict["refusals"], "an incomplete release must say why"
    assert "provenance links not current" in joined
    for link in ("server", "physical_qa"):
        assert link in joined, link
    assert "Motion Certificate" in joined


def test_certify_release_transmits_nothing():
    """A verb that could change the thing it is judging would be a
    verb nobody should trust."""
    source = (REPO_ROOT / "factory" / "avatar"
              / "certify.py").read_text(encoding="utf-8")
    for forbidden in ("BuildAndUpload", "bridge_mod.run(",
                      "subprocess"):
        assert forbidden not in source, forbidden


# --------------------------------------------------------------------
# Stature comes from the contract, and the crown ratio is computed
# --------------------------------------------------------------------

@pytest.mark.live_evidence
@_live_only
def test_the_crown_reaches_the_gate_through_certify_motion(
        tmp_path, monkeypatch):
    """The whole corrected path, on the numbers Blender measured.

    `c9_verify` emits `biacromial_mm` and a `skull_top_m` that is an
    EAR TIP. The contract declares the crown, `certify-motion` folds
    it in, and the shoulder ratio comes out at 0.29495 -- FAIL --
    where dividing by the mesh top gives 0.27028 and a PASS.
    """
    import json as _json

    from factory.motion import contracts as contracts_mod

    root = REPO_ROOT
    manifest = certify_mod.load_manifest(root, "lord-zyvrax")
    anatomy, _ = contracts_mod.load_pair(root, "lord-zyvrax")
    assert anatomy.stature_m() == pytest.approx(1.74138)

    facts = {"arms": {"biacromial_mm": 513.621,
                      "skull_top_m": 1.90031,
                      "eye_height_m": 1.6127},
             # bound to the pointer's generation: a facts file that names no
             # subject is no longer admitted on its directory alone
             "generation": certify_mod.source_generation(root, manifest)["generation"]}
    directory = certify_mod.motion_evidence_dir(
        tmp_path, "lord-zyvrax", "master")
    directory.mkdir(parents=True)
    (directory / "facts.json").write_text(_json.dumps(facts),
                                          encoding="utf-8")

    # The evidence lives under tmp_path; the contracts and profiles
    # live in the repo. Point the loader at each in turn.
    monkeypatch.setattr(
        certify_mod, "motion_evidence_dir",
        lambda repo_root, avatar_id, artifact="master": (
            certify_mod.Path(tmp_path) / "builds" / "_avatar"
            / avatar_id / "motion" / "evidence" / artifact))

    loaded = certify_mod.load_facts(root, "lord-zyvrax", "master")
    assert loaded["arms"]["biacromial_mm"] == 513.621

    certificate = certify_mod.certify_motion(
        root, manifest, "master", write=False)

    arms = certificate["ratios"]
    assert arms["_stature_datum"] == "crown"
    assert arms["_stature_m"] == pytest.approx(1.74138)
    assert arms["_mesh_top_m"] == pytest.approx(1.90031)
    # THE CORRECTED RATIO, and the one it replaces, side by side.
    assert arms["shoulder_width_over_stature"] == pytest.approx(
        0.29495, abs=1e-4)
    assert 513.621 / 1900.31 == pytest.approx(0.27028, abs=1e-4)

    row = certificate["gates"]["shoulder_width_over_crown"]
    assert row["status"] == "FAIL"
    assert row["measured"] == pytest.approx(0.29495, abs=1e-4)
    assert certificate["gates"][
        "stature_datum_declared"]["status"] == "PASS"


def test_an_avatar_with_no_stature_block_is_measured_to_its_ornament(
        tmp_path):
    """The default is the bounding box, and it says so rather than
    pretending it knows where the head stops."""
    from factory.motion import contracts as contracts_mod

    anatomy = contracts_mod.AnatomyContract(
        {"contract_id": "x", "version": "1.0.0", "avatar_id": "x",
         "kind": "humanoid", "motion_archetype": "y",
         "hands": {"sides": ["Left"], "symmetry": "mirrored",
                   "digits": []},
         "coordinate_system": {"source_space": "blender", "up": "Z",
                               "forward": "-Y", "units": "m"},
         "rest_pose": {"space": "t_pose", "tolerance_deg": 5.0},
         "arm_chains": [],
         "unmapped_slots": {"cite": "x#/a", "why": "y" * 20,
                            "expected_count": 0}})
    stature = anatomy.stature()
    assert stature["declared"] is False
    assert stature["datum"] == "mesh_top"
    assert "ears, horns or a crest" in stature["why"]
    assert anatomy.stature_m() is None


# --------------------------------------------------------------------
# A candidate is certified as ITSELF, never as the master
# --------------------------------------------------------------------

def test_a_candidate_certificate_binds_to_the_candidate_and_withholds_promotion(
        tmp_path, monkeypatch):
    """Gary (2026-09-15): build the Motion Certificate from the exact
    final descendant, and do not move CURRENT-PC-MASTER.json before
    the promotion decision. So the candidate path never reads the
    pointer: the generation is the candidate's own sha256, the
    evidence comes from the directory named for that hash, the
    artifact is `candidate-<sha12>`, and the certificate says
    promotion is withheld."""
    import json as _json

    root = REPO_ROOT
    manifest = certify_mod.load_manifest(root, "lord-z")
    candidate = tmp_path / "candidate.blend"
    candidate.write_bytes(b"CANDIDATE-BYTES-NOT-THE-MASTER")
    sha = parity_mod.sha256_file(candidate)

    monkeypatch.setattr(
        certify_mod, "motion_evidence_dir",
        lambda repo_root, avatar_id, artifact="master": (
            certify_mod.Path(tmp_path) / "builds" / "_avatar"
            / avatar_id / "motion" / "evidence" / artifact))
    # the pointer must not be consulted: make consulting it explode
    monkeypatch.setattr(
        certify_mod, "source_generation",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError(
            "the candidate path read the master pointer")))

    directory = certify_mod.candidate_evidence_dir(root, "lord-z", sha)
    assert directory.name == f"master-{sha[:12]}"
    assert directory.parent.name == "_adhoc"
    directory.mkdir(parents=True)
    (directory / "facts.json").write_text(
        _json.dumps({"generation": ledger_mod.generation_id(sha),
                     "arms": {"biacromial_mm": 547.46,
                              "skull_top_m": 1.90031,
                              "eye_height_m": 1.6127}}),
        encoding="utf-8")

    certificate = certify_mod.certify_motion(
        root, manifest, "master", write=False, candidate=candidate)

    assert certificate["artifact"] == f"candidate-{sha[:12]}"
    assert certificate["generation"] == ledger_mod.generation_id(sha)
    assert certificate["candidate"]["sha256"] == sha
    assert "WITHHELD" in certificate["candidate"]["promotion"]
    # nothing was measured, so nothing is satisfied: a refusal, not a pass
    assert certificate["satisfied"] is False
    # and the crown reached the ratio the same way it does for the master
    assert certificate["ratios"]["_stature_datum"] == "crown"
    assert certificate["ratios"]["shoulder_width_over_stature"] == pytest.approx(
        547.46 / 1741.38, abs=1e-4)
