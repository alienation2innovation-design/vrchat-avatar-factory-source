"""A manifest's `avatar.id` is not the anatomy contract's name.

Found 2026-09-27: `factory.cli avatar certify-motion lord-z-replay-r1
--candidate <sha>` was BLOCKED with "no anatomy contract at
contracts/anatomy/lord-z-replay-r1.json". The lineage manifest is a
verification build of PRODUCT lord-z, whose contract exists, whose
identity contract (`contracts/identity/lord-z.json`) joins every name of
the product, and whose manifest already declares
`rig.anatomy_contract: contracts/anatomy/lord-z.json` -- the field the
manifest schema documents as how "a lineage that is not its own product
(a replay candidate) names its product's contract". The Unity hand probe
read that declaration; `certify_motion` resolved the id literally.

`resolve_anatomy_id` now joins a token to its contract in the order
`identity.find_contract` uses -- the literal file first, then the identity
contract -- and `load_anatomy` compares the contract's own `avatar_id`
against the RESOLVED product. Every fixture below that names the defect
is negative: a token or manifest that WOULD have been read wrong,
asserted to be read right.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from factory.avatar import certify as certify_mod
from factory.avatar import cli as cli_mod
from factory.avatar import parity as parity_mod
from factory.motion import contracts as C

REPO = Path(__file__).resolve().parents[3]
REPLAY = "lord-z-replay-r1"


def _replay_manifest() -> dict:
    """The committed lineage manifest, read as JSON (not through
    `manifest.load`, which requires every declared path under `builds/`
    to exist and so would pass or fail on the checkout, not the code)."""
    return json.loads((REPO / "manifests" / f"{REPLAY}.json").read_text(encoding="utf-8"))


@pytest.fixture
def claimed_root(tmp_path):
    """A repo root whose identity contract CLAIMS `lord-z-replay-r1` as a
    release variant of product lord-z. The committed identity contract
    does not (it lists `lord-z-v1`, `lord-zythrax`, `lord-beerus`), and
    this test does not edit it: changing its bytes would invalidate every
    candidate binding that names its sha256."""
    root = tmp_path / "repo"
    for rel in ("schema", "contracts/anatomy", "contracts/motion",
                "contracts/bodies", "contracts/identity"):
        shutil.copytree(REPO / rel, root / rel)
    (root / "manifests").mkdir()
    shutil.copy2(REPO / "manifests" / "lord-z.json", root / "manifests" / "lord-z.json")
    path = root / "contracts" / "identity" / "lord-z.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["product_resolution"]["release_variants"].append({
        "id": REPLAY,
        "why": "Replay R1 verification build (manifests/lord-z-replay-r1.json): a "
               "verification variant of product lord-z, not a product, not a lineage.",
        "manifest_path": f"manifests/{REPLAY}.json"})
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return root


# --------------------------------------------------------------------
# resolution order: literal file, then the identity contract
# --------------------------------------------------------------------

def test_a_literal_contract_wins_over_the_identity_join():
    """`lord-zyvrax` is an alias the identity contract joins to lord-z AND
    has its own four-digit contract. The literal file must keep winning
    or the Zyvrax archetype would silently load five digits."""
    found = C.resolve_anatomy_id(REPO, "lord-zyvrax")
    assert found["matched_as"] == "literal"
    assert found["avatar_id"] == "lord-zyvrax"
    anatomy = C.load_anatomy(REPO, "lord-zyvrax")
    assert anatomy.avatar_id == "lord-zyvrax"
    assert len(anatomy.digits()) == 4
    assert anatomy.resolution["matched_as"] == "literal"


@pytest.mark.parametrize("token, kind", [
    ("lord-z-v1", "release_variant"),       # the committed release variant
    ("lord-zythrax", "spelling_variant"),   # a committed misspelling
    ("Lord Beeruz", "slug"),                # a predecessor name with no contract of its own
])
def test_a_name_the_identity_contract_claims_loads_the_products_contract(token, kind):
    """No anatomy contract is named `lord-z-v1`; the identity contract
    says it is product lord-z. Before, this refused with "no anatomy
    contract at contracts/anatomy/lord-z-v1.json"."""
    found = C.resolve_anatomy_id(REPO, token)
    assert found["avatar_id"] == "lord-z"
    assert found["matched_as"] == kind
    assert found["path"] == REPO / "contracts" / "anatomy" / "lord-z.json"
    assert C.anatomy_path(REPO, token) == found["path"]
    anatomy = C.load_anatomy(REPO, token)
    assert anatomy.avatar_id == "lord-z"          # compared against the RESOLVED product
    assert anatomy.contract_id == "lord-z"


def test_a_lineage_token_the_identity_contract_claims_resolves_to_the_product(claimed_root):
    found = C.resolve_anatomy_id(claimed_root, REPLAY)
    assert found["avatar_id"] == "lord-z"
    assert found["matched_as"] == "release_variant"
    anatomy, motion = C.load_pair(claimed_root, REPLAY)
    assert anatomy.avatar_id == "lord-z"
    assert motion.contract_id == "vrchat-humanoid-hand-5"


# --------------------------------------------------------------------
# refusals
# --------------------------------------------------------------------

def test_an_unknown_token_still_refuses_with_the_existing_message():
    found = C.resolve_anatomy_id(REPO, "an-avatar-nobody-authored")
    assert found["avatar_id"] is None and found["matched_as"] == "unclaimed"
    with pytest.raises(C.ContractError) as caught:
        C.load_anatomy(REPO, "an-avatar-nobody-authored")
    assert "no anatomy contract at" in str(caught.value)
    assert "five-finger" in str(caught.value)


def test_a_not_an_avatar_id_token_stays_refused():
    """`lord-z-full-rebuild-v1` is a LINEAGE id the identity contract lists
    under `not_an_avatar_id`; it may not select a product there and may
    not select an anatomy here."""
    found = C.resolve_anatomy_id(REPO, "lord-z-full-rebuild-v1")
    assert found["avatar_id"] is None and found["matched_as"] == "refused"
    with pytest.raises(C.ContractError) as caught:
        C.load_anatomy(REPO, "lord-z-full-rebuild-v1")
    assert "no anatomy contract at" in str(caught.value)
    assert "not_an_avatar_id" in str(caught.value)


def test_a_contract_declaring_another_product_refuses(claimed_root):
    """The identity contract says the token is lord-z; the file at
    lord-z's path declares kairo. Agreement is with the RESOLVED product,
    and this is not agreement."""
    kairo = (REPO / "contracts" / "anatomy" / "kairo.json").read_text(encoding="utf-8")
    (claimed_root / "contracts" / "anatomy" / "lord-z.json").write_text(kairo, encoding="utf-8")
    with pytest.raises(C.ContractError) as caught:
        C.load_anatomy(claimed_root, REPLAY)
    message = str(caught.value)
    assert "declares avatar_id 'kairo'" in message
    assert f"loaded as {REPLAY!r}" in message
    assert "resolves to product 'lord-z'" in message


def test_a_declared_path_is_cross_checked_against_the_resolved_product():
    """An explicit path does not switch the check off when the token
    resolves: lord-zyvrax's contract is lord-zyvrax.json, not lord-z.json."""
    with pytest.raises(C.ContractError, match="declares avatar_id 'lord-z'"):
        C.load_anatomy(REPO, "lord-zyvrax", path=REPO / "contracts" / "anatomy" / "lord-z.json")


def test_the_literal_check_is_unchanged_for_a_contract_of_its_own_name():
    """A token with its own file compares against itself, as before."""
    for avatar_id in ("kairo", "gumbo-gator", "lord-z", "lord-zyvrax"):
        assert C.load_anatomy(REPO, avatar_id).avatar_id == avatar_id


# --------------------------------------------------------------------
# the replay manifest: declared anatomy, and the certify path
# --------------------------------------------------------------------

def test_the_replay_manifest_declares_its_products_anatomy():
    """The committed manifest names contracts/anatomy/lord-z.json, and the
    manifest schema documents that field as the join for a lineage that
    is not its own product. `load_pair` reads it."""
    manifest = _replay_manifest()
    assert manifest["rig"]["anatomy_contract"] == "contracts/anatomy/lord-z.json"
    declared = certify_mod.declared_anatomy(REPO, manifest)
    assert declared == REPO / "contracts" / "anatomy" / "lord-z.json"
    anatomy, motion = C.load_pair(REPO, REPLAY, declared_path=declared)
    assert anatomy.avatar_id == "lord-z"
    assert anatomy.resolution["matched_as"] == "unclaimed"   # the declaration was the join
    assert motion.contract_id == "vrchat-humanoid-hand-5"


def _candidate_evidence(tmp_path, monkeypatch, avatar_id):
    """A candidate blend and a facts.json in the directory certify_motion
    reads for it, with the evidence tree redirected under tmp_path."""
    candidate = tmp_path / "prepared" / "candidate.blend"
    candidate.parent.mkdir()
    candidate.write_bytes(b"REPLAY-R1-PREPARED-CANDIDATE")
    sha = parity_mod.sha256_file(candidate)
    monkeypatch.setattr(
        certify_mod, "motion_evidence_dir",
        lambda repo_root, avatar_id, artifact="master": (
            tmp_path / "builds" / "_avatar" / avatar_id / "motion" / "evidence" / artifact))
    directory = certify_mod.candidate_evidence_dir(REPO, avatar_id, sha)
    directory.mkdir(parents=True)
    (directory / "facts.json").write_text(json.dumps(
        {"generation": sha[:12],
         "arms": {"rest_worst_from_horizontal_deg": 46.718,
                  "rest_twist_consumed_fraction": 1.3611}}), encoding="utf-8")
    return candidate, sha


@pytest.mark.record_not_live
def test_avatar_id_read_as_the_anatomy_contract_name__certify_motion_reaches_the_evidence(
        tmp_path, monkeypatch):
    """THE NEGATIVE FIXTURE. The committed lineage manifest, whose
    `avatar.id` names no contract, certified as a candidate: before, this
    raised ContractError at `load_pair` and never looked at the evidence
    directory; now it loads the evidence and issues (or refuses) a
    certificate for the candidate on the existing gates."""
    manifest = _replay_manifest()
    assert not (REPO / "contracts" / "anatomy" / f"{REPLAY}.json").exists()
    candidate, sha = _candidate_evidence(tmp_path, monkeypatch, REPLAY)

    certificate = certify_mod.certify_motion(REPO, manifest, "master", write=False,
                                             candidate=candidate)

    assert certificate["candidate"]["sha256"] == sha
    assert certificate["artifact"] == f"candidate-{sha[:12]}"
    assert certificate["contracts"]["anatomy_contract"]["id"] == "lord-z"
    # the evidence WAS read: the two Unity rest facts reached their gates
    assert certificate["gates"]["rest_is_t_pose"]["measured"] == 46.718
    assert certificate["gates"]["twist_consumed_at_rest"]["measured"] == 1.3611
    # and the certificate says how the manifest id reached this anatomy
    resolution = certificate["anatomy_resolution"]
    assert resolution["manifest_avatar_id"] == REPLAY
    assert resolution["declared_in_manifest"] == "contracts/anatomy/lord-z.json"
    assert resolution["contract_avatar_id"] == "lord-z"


def test_the_cli_verb_is_not_blocked_for_the_replay_lineage(tmp_path, monkeypatch, capsys):
    """`_certify` is what prints `{"result": "BLOCKED"}`; the same call
    that was BLOCKED on 2026-09-27 now prints a certificate."""
    manifest = _replay_manifest()
    candidate, sha = _candidate_evidence(tmp_path, monkeypatch, REPLAY)
    args = SimpleNamespace(platform=None, no_write=True, candidate=str(candidate), json=True)
    rc = cli_mod._certify(REPO, manifest, args)
    printed = json.loads(capsys.readouterr().out)
    assert printed.get("result") != "BLOCKED", printed.get("why")
    assert "satisfied" in printed
    assert printed["candidate"]["sha256"] == sha
    # not satisfied is a real refusal on real gates, and exits 1 -- never 2, never BLOCKED
    assert rc == (0 if printed["satisfied"] else 1)


def test_a_manifest_without_a_declaration_or_a_claim_is_still_blocked(tmp_path, monkeypatch):
    """Nothing here invents an anatomy: a lineage manifest that neither
    declares `rig.anatomy_contract` nor is claimed by an identity contract
    refuses exactly as before."""
    manifest = _replay_manifest()
    del manifest["rig"]["anatomy_contract"]
    candidate, _ = _candidate_evidence(tmp_path, monkeypatch, REPLAY)
    with pytest.raises(C.ContractError, match="no anatomy contract at"):
        certify_mod.certify_motion(REPO, manifest, "master", write=False, candidate=candidate)
