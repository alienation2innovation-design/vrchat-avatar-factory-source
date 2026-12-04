"""The one command — and everything it refuses to do.

The invariant every test in this file serves:

    SUBMISSION COUNT PER CANDIDATE SLOT MUST NEVER EXCEED 1.

So the interesting assertions are all counts and refusals, not happy
paths. A test that only proved the command works would prove the least
important thing about it.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import jsonschema
import pytest

import campaign as CLI
from factory.generation.remote_contract import PreflightReport, RemoteState

FIXTURE_ARGS = ["--provider", "fixture", "--reason",
                "lane A has not landed; the committed stand-in"]


def run(argv, root, monkeypatch=None, driver=None):
    if driver is not None:
        monkeypatch.setattr(CLI, "resolve_driver",
                            lambda *a, **k: driver)
    return CLI.main(["--repo-root", str(root)] + argv)


def slot_record(state_root: Path, slot_id="live1-a") -> dict:
    path = (state_root / "beeruz-meshy-7-live1" / "slots" / f"{slot_id}.json")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _pack(cached_pack_builder):
    """Every CLI test serves the session-built pack unless it names the
    ``real_pack_builder`` fixture. Rebuilding one deterministic pack
    twenty-five times measures nothing and costs two minutes."""
    return cached_pack_builder


@pytest.fixture
def state_root(tmp_path) -> Path:
    return tmp_path / "state"


@pytest.fixture
def out_dir(tmp_path) -> Path:
    return tmp_path / "out"


def base(state_root, out_dir):
    # --vault-root is pointed at the temp tree too. A vault directory is
    # immutable once complete, so without this every test after the
    # first would collide with the first one's artifacts AND the suite
    # would write into the real repository vault.
    return ["--state-root", str(state_root), "--out-dir", str(out_dir),
            "--vault-root", str(Path(state_root).parent / "vault")]


# ---------------------------------------------------------------------
# The published contract
# ---------------------------------------------------------------------


def test_the_cli_contract_covers_every_subcommand(repo_root, capsys):
    assert run(["cli-contract"], repo_root) == CLI.EXIT_OK
    contract = json.loads(capsys.readouterr().out)
    names = {c["name"] for c in contract["commands"]}
    assert names == {"preflight", "refs", "run", "resume", "status",
                     "report", "live1"}
    assert contract["exit_codes"]["2"] == "usage error"
    assert "run" in contract["the_only_command_that_can_spend"]


def test_only_run_and_its_alias_are_marked_as_spending(repo_root, capsys):
    run(["cli-contract"], repo_root)
    contract = json.loads(capsys.readouterr().out)
    spenders = {c["name"] for c in contract["commands"] if c["spends"]}
    assert spenders == {"run", "live1"}


def test_the_contract_cannot_drift_from_the_parser():
    """One table drives both, so a subcommand cannot exist in one and
    not the other."""
    parser = CLI.build_parser()
    action = next(a for a in parser._actions if a.dest == "command")
    declared = {c["name"] for c in CLI.COMMANDS} | {"cli-contract"}
    assert set(action.choices) == declared
    for flag in CLI.FLAGS:
        for command in flag["applies_to"]:
            sub = action.choices[command]
            assert any(flag["flag"] in a.option_strings
                       for a in sub._actions), (command, flag["flag"])


def test_resume_is_documented_as_structurally_free(repo_root, capsys):
    run(["cli-contract"], repo_root)
    contract = json.loads(capsys.readouterr().out)
    assert "unreachable" in contract["resume_is_free"]
    assert "--provider" in contract["no_silent_fallback"]


def test_the_alias_gary_types_resolves(repo_root):
    assert CLI.CAMPAIGN_ALIASES["lord-beeruz"] == "beeruz-meshy-7-live1"


# ---------------------------------------------------------------------
# No silent fallback
# ---------------------------------------------------------------------


def test_an_unresolvable_provider_ends_the_run_with_no_substitution(
        repo_root, state_root, out_dir, capsys):
    """The campaign names a provider that has not landed. The correct
    outcome is a named refusal, not another generator."""
    code = run(["run", "lord-beeruz", *base(state_root, out_dir),
                "--dry-run"], repo_root)
    out = capsys.readouterr().out
    assert code == CLI.EXIT_REFUSED
    assert "REFUSED" in out
    assert "--provider <name> --reason" in out
    assert not (state_root / "beeruz-meshy-7-live1" / "slots").exists()


def test_a_provider_that_reports_itself_unusable_ends_the_run(
        repo_root, state_root, out_dir, monkeypatch, capsys):
    class Dead:
        provider_name = "dead"
        api_host = None

        def preflight(self):
            return PreflightReport(provider="dead", reachable=False,
                                   authenticated=False,
                                   notes=("the endpoint did not answer",))

    code = run(["run", "lord-beeruz", *base(state_root, out_dir),
                "--dry-run"], repo_root, monkeypatch, driver=Dead())
    out = capsys.readouterr().out
    assert code == CLI.EXIT_REFUSED
    assert "not usable" in out
    assert "--provider <name> --reason" in out


@pytest.mark.parametrize("command", ["run", "resume", "preflight"])
def test_provider_substitution_requires_a_written_reason(
        repo_root, state_root, out_dir, capsys, command):
    argv = [command, "lord-beeruz", "--state-root", str(state_root),
            "--out-dir", str(out_dir), "--provider", "fixture"]
    code = run(argv, repo_root)
    assert code == CLI.EXIT_USAGE
    assert "requires --reason" in capsys.readouterr().out


def test_a_recorded_substitution_names_who_decided_and_why(
        repo_root, state_root, out_dir, capsys):
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--dry-run"], repo_root)
    capsys.readouterr()
    example = json.loads((out_dir / "dry_run_example.json")
                         .read_text(encoding="utf-8"))
    substitution = example["provider_substitution"]
    assert substitution["campaign_provider"] == "meshy"
    assert substitution["substituted_provider"] == "fixture"
    assert "lane A" in substitution["reason"]
    assert substitution["decided_by"]


# ---------------------------------------------------------------------
# Free commands
# ---------------------------------------------------------------------


def test_preflight_generates_nothing_and_spends_nothing(
        repo_root, state_root, out_dir, capsys):
    code = run(["preflight", "lord-beeruz", "--state-root", str(state_root),
                "--out-dir", str(out_dir), *FIXTURE_ARGS], repo_root)
    report = json.loads(capsys.readouterr().out)
    assert code == CLI.EXIT_OK
    assert report["generated_any_asset"] is False
    assert report["credits_spent"] == 0
    assert report["credit_balance"] is None, "UNKNOWN is never 0"


def test_refs_writes_the_pack_the_order_and_the_sheet(
        repo_root, state_root, out_dir, capsys, real_pack_builder):
    """This one drives the REAL builder: the CLI must rebuild the crops
    it is about to pin, not read a pack somebody left lying about."""
    code = run(["refs", "lord-beeruz", "--out-dir", str(out_dir)], repo_root)
    out = capsys.readouterr().out
    assert code == CLI.EXIT_OK
    assert (out_dir / "reference_pack" / "reference_pack.json").is_file()
    assert (out_dir / "reference_contact_sheet.png").is_file()
    assert (out_dir / "reference_order.json").is_file()
    assert "LOOK AT THE SHEET" in out
    order = json.loads((out_dir / "reference_order.json")
                       .read_text(encoding="utf-8"))
    assert order["ordered_view_ids"] == [
        "figure_front", "figure_profile", "figure_three_quarter",
        "figure_back"]


def test_refs_refuses_a_campaign_whose_pins_no_longer_match(
        repo_root, out_dir, tmp_path, live1_campaign, capsys,
        real_pack_builder):
    broken = copy.deepcopy(live1_campaign)
    broken.pop("_source_path", None)
    broken["reference"]["expected_view_digests"]["figure_front"] = "0" * 64
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    code = run(["refs", str(path), "--out-dir", str(out_dir)], repo_root)
    out = capsys.readouterr().out
    assert code == CLI.EXIT_REFUSED
    assert "REFUSING" in out


def test_the_egress_guard_artifact_records_the_refusal(
        repo_root, out_dir, capsys):
    run(["refs", "lord-beeruz", "--out-dir", str(out_dir)], repo_root)
    capsys.readouterr()
    guard = json.loads((out_dir / "egress_guard.json")
                       .read_text(encoding="utf-8"))
    assert guard["allowed"] is False
    assert guard["refusals"], "the guard must say WHY"
    assert guard["loopback_control"]["allowed"] is True, (
        "a guard that refused loopback too would be broken, not strict")
    assert guard["approves"] == "NOTHING."


# ---------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------


def test_dry_run_submits_nothing(repo_root, state_root, out_dir, capsys):
    code = run(["run", "lord-beeruz", *base(state_root, out_dir),
                *FIXTURE_ARGS, "--dry-run"], repo_root)
    capsys.readouterr()
    assert code == CLI.EXIT_OK
    record = slot_record(state_root)
    assert record["state"] == RemoteState.PREPARED.value
    assert record["submit_attempts"] == 0
    assert record["remote_task_id"] is None


def test_dry_run_prints_image_identities_and_never_image_bytes(
        repo_root, state_root, out_dir, capsys):
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--dry-run"], repo_root)
    out = capsys.readouterr().out
    assert "<figure_front sha256:98010477" in out
    assert "439413 bytes>" in out
    # A PNG signature or a base64 run would mean bytes reached a
    # terminal that a human is going to scroll past.
    assert "\x89PNG" not in out
    assert "iVBORw0" not in out
    assert len(max(out.split(), key=len)) < 200


def test_the_dry_run_artifact_carries_no_image_bytes(
        repo_root, state_root, out_dir, capsys):
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--dry-run"], repo_root)
    capsys.readouterr()
    blob = (out_dir / "dry_run_example.json").read_text(encoding="utf-8")
    example = json.loads(blob)
    assert example["slots"][0]["submitted"] is False
    assert example["slots"][0]["credits_spent"] == 0
    assert "iVBORw0" not in blob and "\\u0089PNG" not in blob
    assert example["slots"][0]["image_bytes_total"] == 1_619_064
    assert len(example["slots"][0]["images"]) == 4
    assert all(line.startswith("<") and line.endswith(">")
               for line in example["slots"][0]["images"])


def test_the_dry_run_shows_what_the_paid_gate_would_say(
        repo_root, state_root, out_dir, capsys):
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--dry-run"], repo_root)
    out = capsys.readouterr().out
    assert "the paid path would refuse" in out
    assert "--confirm-spend was not supplied" in out


def test_the_dry_run_records_the_shared_defect_rather_than_hiding_it(
        repo_root, state_root, out_dir, capsys):
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--dry-run"], repo_root)
    out = capsys.readouterr().out
    assert "SHARED_DEFECT" in out
    record = slot_record(state_root)
    assert record["policy_id"] == "MESHY_MULTI_IMAGE_HIGH_QUALITY_FULL_FIGURE"


# ---------------------------------------------------------------------
# The spend gate
# ---------------------------------------------------------------------


def test_a_missing_confirm_spend_refuses(repo_root, state_root, out_dir,
                                         capsys):
    code = run(["run", "lord-beeruz", *base(state_root, out_dir),
                *FIXTURE_ARGS], repo_root)
    out = capsys.readouterr().out
    assert code == CLI.EXIT_REFUSED
    assert "--confirm-spend was not supplied" in out
    assert "MESHY-LIVE-1" in out, "it must print what was needed"
    assert slot_record(state_root)["submit_attempts"] == 0


def test_a_wrong_confirm_spend_refuses(repo_root, state_root, out_dir,
                                       capsys):
    code = run(["run", "lord-beeruz", *base(state_root, out_dir),
                *FIXTURE_ARGS, "--confirm-spend", "MESHY-LIVE-2"], repo_root)
    out = capsys.readouterr().out
    assert code == CLI.EXIT_REFUSED
    assert "token does not match" in out
    assert slot_record(state_root)["submit_attempts"] == 0
    assert slot_record(state_root)["state"] == RemoteState.PREPARED.value


def test_the_token_is_never_written_to_the_record(repo_root, state_root,
                                                  out_dir, capsys):
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--confirm-spend", "MESHY-LIVE-1"], repo_root)
    capsys.readouterr()
    blob = (state_root / "beeruz-meshy-7-live1" / "slots" / "live1-a.json"
            ).read_text(encoding="utf-8")
    assert "MESHY-LIVE-1" not in blob
    record = json.loads(blob)
    assert record["spend_authorization"]["confirm_token_supplied"] is True


def test_the_batch_ceiling_is_read_from_disk_and_binds(
        repo_root, state_root, out_dir, live1_campaign, capsys):
    """A ceiling that only counted this process would not be a ceiling.
    A slot submitted by an earlier run still counts."""
    ghost = state_root / "beeruz-meshy-7-live1" / "slots"
    ghost.mkdir(parents=True)
    (ghost / "ghost-a.json").write_text(json.dumps({
        "slot_id": "ghost-a", "state": "SUBMITTED", "submit_attempts": 1,
        "revision": 3, "remote_task_id": "earlier-run"}), encoding="utf-8")
    code = run(["run", "lord-beeruz", *base(state_root, out_dir),
                *FIXTURE_ARGS, "--confirm-spend", "MESHY-LIVE-1"], repo_root)
    out = capsys.readouterr().out
    assert code == CLI.EXIT_REFUSED
    assert "batch limit of 1" in out
    assert slot_record(state_root)["submit_attempts"] == 0


# ---------------------------------------------------------------------
# End to end against the committed fixture provider
# ---------------------------------------------------------------------


def test_end_to_end_submits_exactly_once_and_produces_a_report(
        repo_root, state_root, out_dir, capsys):
    code = run(["run", "lord-beeruz", *base(state_root, out_dir),
                *FIXTURE_ARGS, "--confirm-spend", "MESHY-LIVE-1"], repo_root)
    capsys.readouterr()
    assert code == CLI.EXIT_OK
    record = slot_record(state_root)
    assert record["submit_attempts"] == 1
    # VAULTED, not SUCCEEDED_DOWNLOAD_PENDING: the vault is wired in
    # at integration, so remote success really does become local
    # completion. The invariants this test exists for -- one submit,
    # one task id -- are unchanged.
    assert record["state"] == RemoteState.VAULTED.value
    assert record["remote_task_id"]
    assert record["vault_dir"], "VAULTED must name where the bytes are"
    assert [h["state"] for h in record["state_history"]] == [
        "PREPARED", "AUTHORIZED", "SUBMITTING", "SUBMITTED",
        "SUCCEEDED_REMOTE", "VAULTED"]

    assert run(["report", "lord-beeruz", "--state-root", str(state_root)],
               repo_root) == CLI.EXIT_OK
    report = json.loads(capsys.readouterr().out)
    assert report["submit_count"] == 1
    assert report["batch_limit"] == 1
    assert report["rights"]["commercial_use_cleared"] is False
    assert "TECHNICAL_PASS is not VISUAL_PASS" in report["approves"]


def test_the_durable_record_validates_against_the_committed_schema(
        repo_root, state_root, out_dir, capsys):
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--confirm-spend", "MESHY-LIVE-1"], repo_root)
    capsys.readouterr()
    schema = json.loads((repo_root / "schema"
                         / "ledger-record-0.1.0.schema.json")
                        .read_text(encoding="utf-8"))
    errors = list(jsonschema.Draft202012Validator(schema).iter_errors(
        slot_record(state_root)))
    assert errors == [], [e.message for e in errors]


def test_the_record_is_written_before_the_socket(repo_root, state_root,
                                                 out_dir, monkeypatch,
                                                 capsys):
    """The whole recovery story depends on this ordering."""
    seen = {}

    class Watcher(CLI.LocalProviderDriver):
        def submit(self, plan):
            seen["record"] = json.loads(
                (state_root / "beeruz-meshy-7-live1" / "slots"
                 / "live1-a.json").read_text(encoding="utf-8"))
            return super().submit(plan)

    driver = Watcher("fixture", state_root / "remote")
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--confirm-spend", "MESHY-LIVE-1"], repo_root, monkeypatch, driver)
    capsys.readouterr()
    assert seen["record"]["state"] == RemoteState.SUBMITTING.value
    assert seen["record"]["submit_attempts"] == 1


def test_remote_success_is_not_local_completion(repo_root, state_root,
                                                out_dir, capsys):
    """The distinction survives the vault being wired in.

    Before integration this was proved by the run STOPPING short of
    VAULTED, because nothing could honestly write it. Now the vault is
    wired in, so it is proved the other way round: the record still
    passes through SUCCEEDED_REMOTE as its own state, and VAULTED is
    only written once the bytes are on OUR disk with a checksum
    manifest and a provenance record beside them.

    That is the same claim. What would break it is a run that jumped
    straight to VAULTED, or one that claimed VAULTED with nothing
    behind it -- both of which this test would now catch.
    """
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--confirm-spend", "MESHY-LIVE-1"], repo_root)
    capsys.readouterr()
    record = slot_record(state_root)

    states = [h["state"] for h in record["state_history"]]
    assert RemoteState.SUCCEEDED_REMOTE.value in states
    assert states.index(RemoteState.SUCCEEDED_REMOTE.value) < \
        states.index(RemoteState.VAULTED.value)

    assert record["downloads"][0]["kind"] == "mesh"
    assert record["downloads"][0]["url_path_sha256"]

    # VAULTED is a claim about OUR disk, so check our disk.
    vault_dir = Path(record["vault_dir"])
    assert vault_dir.is_dir()
    assert (vault_dir / "model.glb").is_file()
    assert (vault_dir / "checksums.json").is_file()
    assert (vault_dir / "provenance.json").is_file()
    fetched = record["downloads"][0]
    assert fetched["state"] == "verified"
    assert fetched["sha256"]
    assert fetched["bytes"] == (vault_dir / "model.glb").stat().st_size


def test_consumed_credits_stays_unknown_and_never_becomes_zero(
        repo_root, state_root, out_dir, capsys):
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--confirm-spend", "MESHY-LIVE-1"], repo_root)
    capsys.readouterr()
    assert slot_record(state_root)["consumed_credits"] is None


# ---------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------


def test_resume_after_an_interruption_submits_nothing_new(
        repo_root, state_root, out_dir, capsys):
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--confirm-spend", "MESHY-LIVE-1"], repo_root)
    capsys.readouterr()
    before = slot_record(state_root)

    for _ in range(3):
        assert run(["resume", "lord-beeruz", *base(state_root, out_dir),
                    *FIXTURE_ARGS], repo_root) == CLI.EXIT_OK
        capsys.readouterr()
    after = slot_record(state_root)
    assert after["submit_attempts"] == before["submit_attempts"] == 1
    assert after["remote_task_id"] == before["remote_task_id"]


def test_resume_from_a_hard_interruption_mid_run(repo_root, state_root,
                                                 out_dir, capsys):
    """Simulate the window that matters: the record says SUBMITTED and
    the process died before it polled."""
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--confirm-spend", "MESHY-LIVE-1"], repo_root)
    capsys.readouterr()
    path = state_root / "beeruz-meshy-7-live1" / "slots" / "live1-a.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    task_id = record["remote_task_id"]
    record["state"] = RemoteState.SUBMITTED.value
    record["downloads"] = []
    path.write_text(json.dumps(record), encoding="utf-8")

    assert run(["resume", "lord-beeruz", *base(state_root, out_dir),
                *FIXTURE_ARGS], repo_root) == CLI.EXIT_OK
    capsys.readouterr()
    after = slot_record(state_root)
    assert after["submit_attempts"] == 1
    assert after["remote_task_id"] == task_id
    # Resume finishes the job now that the vault is wired in, and
    # still spends nothing: the task id is the same one.
    assert after["state"] == RemoteState.VAULTED.value


def test_a_second_run_with_the_right_token_does_not_resubmit(
        repo_root, state_root, out_dir, capsys):
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--confirm-spend", "MESHY-LIVE-1"], repo_root)
    capsys.readouterr()
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--confirm-spend", "MESHY-LIVE-1"], repo_root)
    out = capsys.readouterr().out
    assert "a retry is not a new generation" in out
    assert slot_record(state_root)["submit_attempts"] == 1


def test_resume_never_reaches_the_submit_path(repo_root, state_root,
                                              out_dir, monkeypatch, capsys):
    """Structural, not promised: with allow_submit False the branch is
    unreachable even when a token is somehow present."""
    class Explodes(CLI.LocalProviderDriver):
        def submit(self, plan):                       # pragma: no cover
            raise AssertionError("resume must never submit")

    driver = Explodes("fixture", state_root / "remote")
    code = run(["resume", "lord-beeruz", *base(state_root, out_dir),
                *FIXTURE_ARGS], repo_root, monkeypatch, driver)
    capsys.readouterr()
    assert code == CLI.EXIT_OK
    assert slot_record(state_root)["submit_attempts"] == 0
