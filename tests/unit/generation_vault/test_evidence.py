"""The lane's required outputs are produced by tracked code, and checked.

``builds/`` is gitignored, so an evidence generator that lived beside its
outputs would not survive the commit. It lives under ``tests/`` and runs
here, which also means the artifacts cannot drift from what the suite
asserts: regenerating them IS running the tests.
"""

from __future__ import annotations

import json

import pytest

from factory.generation import netguard

from . import evidence

REQUIRED = (
    "vault_layout.json",
    "download_discipline.json",
    "glb_validation_report.json",
    "provenance_example.json",
    "redaction_evidence.json",
    "egress_guard.json",
)


@pytest.fixture(scope="module", autouse=True)
def generated(tmp_path_factory) -> dict:
    """Generate once, into a TEMP namespace, so every test below reads
    the SAME run and no test in this file depends on another having run
    first.

    It used to generate into `evidence.OUTPUT_DIR`, the real
    `builds/_agents/afgen-c1-vault/` -- and `_poisoned_run` **rmtree**s
    the fixture vault inside it before rebuilding. So an ordinary
    `pytest` run deleted and rewrote a finished, accepted lane's
    evidence every time, and `builds/` being gitignored meant nothing
    could report it.

    `OUTPUT_DIR` is patched for the module rather than every assertion
    below being rewritten: the tests are asserting on "the run this
    module produced", which is exactly what the patched attribute now
    names. A deliberate regeneration still calls `evidence.generate()`
    with its real default.
    """
    out = tmp_path_factory.mktemp("afgen-c1-vault-evidence")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evidence, "OUTPUT_DIR", out)
        yield evidence.generate(out, vault_root=out / "_evidence_vault")


def test_the_required_outputs_are_written_to_the_lane_namespace(generated):
    digests = generated
    assert set(digests) == set(REQUIRED)
    for name in REQUIRED:
        path = evidence.OUTPUT_DIR / name
        assert path.is_file(), path
        assert len(digests[name]) == 64
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload, name
        assert b"\r\n" not in path.read_bytes()


def test_the_provenance_example_is_a_real_record_that_validates():
    from factory.generation import provenance as P

    payload = json.loads(
        (evidence.OUTPUT_DIR / "provenance_example.json"
         ).read_text(encoding="utf-8"))
    assert P.validate_provenance(payload) == []
    assert payload["review"]["visual_pass"] == "PENDING"
    assert payload["rights"]["commercial_use_cleared"] is False
    assert payload["cost"]["consumed_credits"] is None
    assert payload["approves"] == P.APPROVES
    # 10 downloaded artifacts plus the GLB validation report the vault
    # wrote itself: the record covers exactly what checksums.json does.
    assert len(payload["artifacts"]["files"]) == 11
    assert sum(1 for f in payload["artifacts"]["files"]
               if "source_url" in f) == 10


def test_the_redaction_evidence_is_clean_and_its_control_fired():
    payload = json.loads(
        (evidence.OUTPUT_DIR / "redaction_evidence.json"
         ).read_text(encoding="utf-8"))
    assert payload["vault_tree"]["hits"] == []
    assert payload["vault_tree"]["scanned_files"] >= 10
    assert payload["vault_tree"]["scanned_bytes"] > 1000
    assert payload["outcome_object"]["api_key_present"] is False
    assert payload["outcome_object"]["url_signature_present"] is False
    # A scanner that cannot find a planted needle proves nothing.
    assert payload["positive_control"]["found"] is True
    assert payload["clean"] is True
    # The needles themselves are not in the artifact.
    from .test_redaction import INJECTED_KEY, INJECTED_SIGNATURE
    raw = (evidence.OUTPUT_DIR / "redaction_evidence.json").read_bytes()
    assert INJECTED_KEY.encode() not in raw
    assert INJECTED_SIGNATURE.encode() not in raw


def test_the_egress_guard_records_that_this_lane_could_not_call_out():
    payload = json.loads(
        (evidence.OUTPUT_DIR / "egress_guard.json"
         ).read_text(encoding="utf-8"))
    assert payload["remote"]["allowed"] is False
    assert payload["remote"]["refusals"], "the guard must say WHY"
    # `in_worktree` is deliberately NOT asserted. It was True while this
    # lane ran in its own worktree and is False now that the code lives
    # in the main repo -- an environment fact that legitimately changed
    # at integration, not a property. What must never change is that the
    # call is refused and the guard says why, which is asserted above.
    assert payload["remote"]["under_pytest"] is True
    assert payload["live_calls_made"] == 0
    assert payload["credits_spent"] == 0
    # Loopback stays allowed, which is what makes the mock server work.
    assert payload["loopback"]["allowed"] is True
    assert payload["loopback"]["loopback"] is True


def test_the_guard_would_refuse_this_process_more_than_one_way():
    """Belt and braces. Each is checked independently so that losing one
    is a failure and not a silent downgrade.

    The worker-lane refusal is asserted SEPARATELY below rather than
    here, because whether this code sits in a worktree depends on where
    it is run from -- true in the lane, false after integration. The two
    refusals asserted here hold in both places, and either one alone is
    sufficient to stop a paid call.
    """
    reasons = netguard.egress_refusals(evidence.PROBE_HOST)
    joined = " ".join(reasons)
    assert "test session" in joined
    assert "assistant session" in joined
    assert len(reasons) >= 2


def test_the_worker_lane_refusal_still_fires_for_a_worker():
    """The refusal that DID depend on the environment, pinned properly.

    Lane F measured this one being defeated by PYTHONPATH import order,
    so it is now driven by three independent signals (module, cwd,
    argv0) and any one of them refuses. Injected, so the assertion means
    the same thing wherever the suite runs.
    """
    worker = (r"C:\Projects\vrchat-avatar-factory\worktrees"
              r"\afgen-c1-vault\factory\generation\netguard.py")
    reasons = netguard.egress_refusals(evidence.PROBE_HOST,
                                       module_file=worker)
    assert any("worker lane" in r for r in reasons)


def test_the_glb_report_covers_a_good_file_and_every_named_corruption():
    payload = json.loads(
        (evidence.OUTPUT_DIR / "glb_validation_report.json"
         ).read_text(encoding="utf-8"))
    labels = {case["case"] for case in payload["cases"]}
    assert any("committed fixture" in label for label in labels)
    assert "wrong magic" in labels
    assert "glTF version 1" in labels
    assert "no JSON chunk" in labels
    valid = {c["case"] for c in payload["cases"] if c["report"]["valid"]}
    invalid = {c["case"] for c in payload["cases"]
               if not c["report"]["valid"]}
    assert len(valid) >= 5 and len(invalid) >= 6
    # A non-triangle primitive is reported, and the file still reads.
    mixed = next(c for c in payload["cases"]
                 if c["case"].startswith("non-triangle"))
    assert mixed["report"]["valid"] is True
    assert mixed["report"]["all_primitives_triangles"] is False
    assert mixed["report"]["dropped_primitives"]


def test_the_layout_artifact_describes_the_tree_that_was_produced():
    payload = json.loads(
        (evidence.OUTPUT_DIR / "vault_layout.json"
         ).read_text(encoding="utf-8"))
    files = payload["measured_run"]["files"]
    assert "model.glb" in files
    assert "provenance.json" in files
    assert "checksums.json" in files
    assert sum(1 for f in files if f.startswith("textures/")) == 5
    assert sum(1 for f in files if f.startswith("thumbnails/")) == 4
    assert not any(f.endswith(".part") for f in files)
    assert payload["measured_run"]["state"] == "VAULTED"


def test_the_discipline_artifact_lists_all_six_steps_in_order():
    payload = json.loads(
        (evidence.OUTPUT_DIR / "download_discipline.json"
         ).read_text(encoding="utf-8"))
    assert [step["step"] for step in payload["steps"]] == [1, 2, 3, 4, 5, 6]
    assert all(step["proved_by"] for step in payload["steps"])
    assert payload["re_download"]["self_loops"] is True
    assert payload["re_download"]["costs"] == "nothing"
    assert payload["retrieve_before_download"]["measured_retrieve_calls"] == 1
    assert len(payload["measured_platform_findings"]) == 3
