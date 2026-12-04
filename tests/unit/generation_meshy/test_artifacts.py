"""The lane's committed evidence — written by the suite, not beside it.

Six of this lane's seven required outputs are GENERATED from the code
they describe, following the pattern the neutrality grep established:
an evidence file written by hand next to the thing it documents is a
file that drifts, and nobody notices until the wave after next.

``result.json`` is the seventh and is written by hand, because it
records what a person decided, assumed and deliberately did not do —
which is not derivable from the code.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from factory.generation.providers.meshy import errors, licence, policies
from factory.generation.providers.meshy.endpoints import DOCS_VERSION
from factory.generation.providers.meshy.provider import MeshyProvider
from factory.generation.providers.meshy.transport import (
    MAX_RESPONSE_BYTES,
    Transport,
    TransportConfig,
)

from .test_discipline import (
    FACTORY,
    PACKAGE,
    REPO,
    reveal_call_sites,
    reveal_prose_mentions,
)

#: The lane's real output namespace. It is the destination for a
#: DELIBERATE regeneration only; every test below writes to a temp
#: directory instead, via the autouse fixture.
OUT = REPO / "builds" / "_agents" / "afgen-c1-transport"
FIXTURE_DIR = REPO / "tests" / "fixtures" / "meshy"

_THIS_MODULE = sys.modules[__name__]


@pytest.fixture(scope="module", autouse=True)
def _write_to_a_temp_namespace(tmp_path_factory):
    """Redirect `OUT` so no test rewrites finished lane evidence.

    Seven tests in this file wrote straight into
    `builds/_agents/afgen-c1-transport/` on every `pytest` run. That
    lane is finished, accepted and integrated, and its `result.json`
    cites those exact files by sha256 -- so the suite was overwriting
    the evidence its own lane record was pointing at. `builds/` is
    gitignored, so git could not notice and nothing else was looking.

    `_write` resolves the module-level `OUT` at call time, so patching
    the attribute redirects every writer without touching a single
    assertion: what each test proves is that the PAYLOAD is right, and
    where the bytes land is irrelevant to that.

    MODULE-scoped, not function-scoped, because one test asserts on a
    file an earlier test in this module wrote. That ordering dependency
    is pre-existing and is not this repair's to change -- a per-test
    temp directory would have silently broken it, so the isolation is
    drawn at exactly the boundary the module already assumed.
    """
    out = tmp_path_factory.mktemp("afgen-c1-transport-artifacts")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_THIS_MODULE, "OUT", out / "afgen-c1-transport")
        yield


def _write(name: str, payload: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n",
                    encoding="utf-8")
    return path


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------


def test_policy_records_are_written():
    payload = policies.policy_records()
    path = _write("policy_records.json", payload)
    assert path.is_file()
    assert len(payload["policies"]) == 10
    assert payload["policies"][policies.LIVE1_POLICY_ID][
        "fields_sent"]["should_remesh"] is False
    assert payload["docs_version"] == DOCS_VERSION


def test_capability_probes_are_written_and_all_still_open():
    payload = policies.probe_records()
    path = _write("capability_probes.json", payload)
    assert path.is_file()
    assert payload["counts"]["OBSERVED"] == 0
    assert "this lane made no live call" in payload["why_nothing_is_observed"]


def test_the_error_map_is_written():
    payload = errors.error_map()
    payload["docs_version"] = DOCS_VERSION
    path = _write("error_map.json", payload)
    assert path.is_file()
    assert payload["rate_limit_429"]["NoMoreConcurrentTasks"][
        "is_an_error"] is False


def test_the_fixture_index_is_written_with_a_digest_per_file():
    entries = []
    for path in sorted(FIXTURE_DIR.iterdir()):
        if not path.is_file():
            continue
        entries.append({
            "path": path.relative_to(REPO).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        })
    payload = {
        "what": "every response body this lane's tests are proved "
                "against, with a digest per file",
        "docs_version": DOCS_VERSION,
        "provenance": "HAND-BUILT FROM docs/afgen/C1-API-EVIDENCE.md. Not "
                      "one of these was captured from a live call, and no "
                      "credit was spent to produce any of them.",
        "hosts_used": "asset URLs point at *.invalid, a reserved "
                      "non-resolving TLD; doc_url values point at the "
                      "vendor's public documentation and are never "
                      "fetched",
        "count": len(entries),
        "files": entries,
        "approves": "NOTHING.",
    }
    path = _write("fixture_index.json", payload)
    assert path.is_file()
    assert payload["count"] >= 20
    assert all(len(entry["sha256"]) == 64 for entry in entries)


def test_the_secret_discipline_audit_is_written_and_passes():
    calls = reveal_call_sites()
    package_files = sorted(p.name for p in PACKAGE.glob("*.py"))
    payload = {
        "what": "where the API key can exist in plaintext, and how many "
                "places unwrap it",
        "env_var": "MESHY_API_KEY",
        "key_type": "factory.generation.remote_contract.Secret",
        "secret_refuses": ["str", "repr", "format", "f-string", "json.dumps"],
        "reveal_call_sites": calls,
        "reveal_call_site_count": len(calls),
        "reveal_call_site_count_expected": 1,
        "audit_method": "the package is PARSED (ast), not grepped: "
                        "secret.py discusses .reveal() in prose several "
                        "times and a textual count would report those as "
                        "call sites",
        "reveal_mentioned_in_prose_at": reveal_prose_mentions(),
        "the_one_legal_site": "secret.authorization_header(), which builds "
                              "the Authorization header and returns a "
                              "redactor closed over the same plaintext",
        "why_the_redactor_lives_there": "the transport records vendor "
                                        "error bodies verbatim, and a "
                                        "vendor that echoed our header "
                                        "into one would put the key in a "
                                        "committed file. Building the "
                                        "redactor anywhere else would "
                                        "have cost a SECOND reveal() call "
                                        "site for no extra safety",
        "plaintext_lifetime": "one local variable inside "
                              "authorization_header(), plus the closure "
                              "it returns. It is never stored on an "
                              "object, logged, or placed in an exception",
        "redaction_applied_to": ["vendor {\"message\": ...} bodies",
                                 "every response header value",
                                 "parse errors",
                                 "transport exception text"],
        "signed_urls": "wrapped in RedactedUrl at the PARSE boundary, so "
                       "a signed asset URL is never a bare str "
                       "downstream. json.dumps of a snapshot's assets "
                       "raises TypeError rather than writing a live "
                       "credential to disk",
        "package_files_audited": package_files,
        "refuses_before_any_network_call_or_file_write": True,
        "refusal_never_quotes_the_value": True,
        "approves": "NOTHING.",
    }
    path = _write("secret_discipline.json", payload)
    assert path.is_file()
    assert payload["reveal_call_site_count"] == 1


def test_the_egress_guard_evidence_is_written_and_says_refused():
    report = MeshyProvider().egress_guard()
    report["what_this_proves"] = (
        "this lane could not have made a live provider call. The refusal "
        "is structural: netguard reads where the calling module LIVES, "
        "which is inside worktrees/, and no environment variable can "
        "change that")
    report["mock_server"] = ("every HTTP behaviour in this lane is proved "
                             "against http.server on 127.0.0.1, which is "
                             "exempt from all three refusals")
    report["credits_spent_by_this_lane"] = 0
    path = _write("egress_guard.json", report)
    assert path.is_file()
    assert report["allowed"] is False
    assert report["refusals"], "the guard must say why"
    # NOT asserted after integration: which of the independent
    # refusals fired. The worker-lane refusal is true in a lane and
    # false in the main repo -- an environment fact, not a property.
    # The property (refused, with reasons) is asserted above.


def test_the_transport_record_is_serialisable_without_a_key():
    """Not a required output, but the same discipline, asserted."""
    from factory.generation.remote_contract import Secret

    from .conftest import FAKE_KEY

    record = Transport(config=TransportConfig(),
                       api_key=Secret(FAKE_KEY)).record()
    blob = json.dumps(record)
    assert FAKE_KEY not in blob
    assert record["max_response_bytes"] == MAX_RESPONSE_BYTES


def test_the_licence_record_is_written_into_the_policy_artifact():
    """Rights travel with the policies, not in a file nobody opens."""
    entry = licence.ledger_entry(
        date="2026-08-29",
        verified_from=["docs/afgen/C1-API-EVIDENCE.md"],
        clause_verification=licence.verify_against(
            REPO / licence.EVIDENCE_FILE))
    payload = policies.policy_records()
    payload["licence"] = entry
    _write("policy_records.json", payload)
    assert entry["clause_verification"]["verified"] is True
    assert entry["usable_as_training_data"] is False
    assert entry["commercial_use"]["cleared_for_this_project"] is False


def test_the_factory_tree_the_artifacts_describe_is_the_one_on_disk():
    assert PACKAGE.is_dir()
    assert FACTORY.name == "factory"
    assert (OUT / "policy_records.json").is_file()
