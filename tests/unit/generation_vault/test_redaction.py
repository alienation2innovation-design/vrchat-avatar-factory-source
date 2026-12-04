"""An injected secret and an injected signed URL survive into ZERO bytes.

The claim this lane has to be able to make is not "we were careful". It
is: *we injected a key and a signed URL into a real run, then read every
byte the run produced, and neither is there.* So the run below is a
complete vault, the scan is byte-level and multi-encoding, and the
scanner is proved to work by planting the same needles somewhere it can
find them.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from factory.generation import provenance as P
from factory.generation import vault as V
from factory.generation.remote_contract import RemoteState, Secret

from .provenance_support import default_rights, make_provenance_factory
from .support import RecordingDriver, Served, item, loopback_server, snapshot

#: Long, unique and unmistakable. If any of these appears in the tree,
#: it got there from this test and nowhere else.
INJECTED_KEY = "INJECTEDKEY-4f2a9c81b7e3d05a6f1c8b2e9d40a7c3"
INJECTED_SIGNATURE = "SIGNATURE-8b41ff0c2d76ae95c3187e6a0b52d9f4"
INJECTED_QUERY = (f"?X-Amz-Signature={INJECTED_SIGNATURE}"
                  f"&X-Amz-Credential={INJECTED_KEY}")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def poisoned_run(layout, fetcher, mesh_glb):
    """A complete, successful vault whose every URL carries a signature
    and whose rights block was handed a live Secret."""
    routes = {"/model.glb": Served(mesh_glb),
              "/base_color.png": Served(b"px" * 100),
              "/front.png": Served(b"th" * 100)}
    with loopback_server(routes) as base:
        plan = [
            item(base, "/model.glb", name="candidate.glb", kind="mesh",
                 expected_sha256=_sha(mesh_glb), query=INJECTED_QUERY),
            item(base, "/base_color.png", name="base_color.png", kind="pbr",
                 expected_sha256=_sha(b"px" * 100), query=INJECTED_QUERY),
            item(base, "/front.png", name="front.png", kind="thumbnail",
                 expected_sha256=_sha(b"th" * 100), query=INJECTED_QUERY),
        ]
        driver = RecordingDriver(snapshots=[snapshot()], plans=[plan])
        factory = make_provenance_factory(rights={
            **default_rights(),
            "api_key_fingerprint": Secret(INJECTED_KEY, label="api-key"),
        })
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, provenance_factory=factory)
    assert outcome.state is RemoteState.VAULTED, outcome.reasons
    return outcome


def test_neither_needle_appears_in_any_byte_of_the_vault(poisoned_run,
                                                         layout):
    report = P.scan_tree_for_needles(
        layout.vault_dir,
        {"api_key": INJECTED_KEY, "url_signature": INJECTED_SIGNATURE})
    assert report["hits"] == [], report["hits"]
    assert report["clean"] is True
    # A scanner that walked nothing would also report no hits.
    assert report["scanned_files"] >= 5
    assert report["scanned_bytes"] > 1000
    assert report["unreadable"] == []


def test_neither_needle_appears_in_the_STAGING_tree_either(poisoned_run,
                                                           layout):
    """The .part files are outside the vault, so a scan of the vault
    alone would not have looked at them. It looks at them here."""
    if not layout.incoming_dir.exists():
        pytest.skip("a clean run consumed every .part; nothing to scan")
    report = P.scan_tree_for_needles(
        layout.incoming_dir,
        {"api_key": INJECTED_KEY, "url_signature": INJECTED_SIGNATURE})
    assert report["hits"] == []


def test_neither_needle_appears_in_the_OUTCOME_a_caller_would_log(
        poisoned_run):
    """An outcome ends up in a lane report, a ledger record and a log
    line. It is as much of an output as a file."""
    rendered = json.dumps(poisoned_run.to_dict())
    assert INJECTED_KEY not in rendered
    assert INJECTED_SIGNATURE not in rendered
    assert repr(poisoned_run).find(INJECTED_SIGNATURE) == -1
    for download in poisoned_run.downloads:
        assert download.source_url["query_present"] is True
        assert INJECTED_SIGNATURE not in json.dumps(download.to_dict())


def test_what_IS_recorded_about_the_url_is_the_shape(poisoned_run, layout):
    record = json.loads(layout.provenance_path.read_text(encoding="utf-8"))
    downloaded = [e for e in record["artifacts"]["files"] if "source_url" in e]
    assert len(downloaded) == 3
    for entry in downloaded:
        url = entry["source_url"]
        assert set(url) == {"host", "path_sha256", "query_present"}
        assert url["host"].startswith("127.0.0.1")
        assert len(url["path_sha256"]) == 64
        assert url["query_present"] is True
    # The file the vault wrote itself was never fetched, so it truthfully
    # carries no source URL rather than a plausible one.
    assert any("source_url" not in e for e in record["artifacts"]["files"])


def test_the_key_is_recorded_as_a_fingerprint_that_does_not_reverse(
        poisoned_run, layout):
    record = json.loads(layout.provenance_path.read_text(encoding="utf-8"))
    fingerprint = record["rights"]["api_key_fingerprint"]
    assert fingerprint == Secret(INJECTED_KEY).fingerprint()
    assert len(fingerprint) == 12
    assert INJECTED_KEY not in fingerprint
    # Enough to tell two keys apart in an audit...
    assert Secret("a-different-key").fingerprint() != fingerprint


# ---------------------------------------------------------------------
# The scanner is proved to work
# ---------------------------------------------------------------------


@pytest.mark.parametrize("planted", [
    INJECTED_KEY,
    f"prefix {INJECTED_KEY} suffix",
])
def test_the_scanner_finds_a_planted_needle(tmp_path, planted):
    (tmp_path / "leak.txt").write_text(planted, encoding="utf-8")
    report = P.scan_tree_for_needles(tmp_path, {"api_key": INJECTED_KEY})
    assert [h["needle"] for h in report["hits"]] == ["api_key"]
    assert report["hits"][0]["form"] == "raw"
    assert report["clean"] is False


def test_the_scanner_finds_a_needle_hidden_by_json_escaping(tmp_path):
    needle = 'a"b\\c-' + INJECTED_KEY
    (tmp_path / "record.json").write_bytes(
        json.dumps({"leaked": needle}).encode("utf-8"))
    report = P.scan_tree_for_needles(tmp_path, {"n": needle})
    assert [h["form"] for h in report["hits"]] == ["json_escaped"]


def test_the_scanner_finds_a_percent_encoded_needle(tmp_path):
    from urllib.parse import quote
    (tmp_path / "u.txt").write_bytes(quote(INJECTED_QUERY, safe="").encode())
    report = P.scan_tree_for_needles(tmp_path, {"q": INJECTED_QUERY})
    assert report["hits"], "a percent-encoded needle slipped past the scan"


def test_the_scanner_reads_binary_files_too(tmp_path):
    (tmp_path / "blob.bin").write_bytes(
        b"\x00\x01" + INJECTED_KEY.encode("utf-8") + b"\xff")
    report = P.scan_tree_for_needles(tmp_path, {"api_key": INJECTED_KEY})
    assert report["hits"][0]["path"] == "blob.bin"


def test_an_empty_tree_is_NOT_clean_it_is_unproven(tmp_path):
    """Zero hits over zero files is the shape of a scanner that walked
    nothing, and it must not read as a clean bill of health."""
    empty = tmp_path / "nothing"
    empty.mkdir()
    report = P.scan_tree_for_needles(empty, {"api_key": INJECTED_KEY})
    assert report["hits"] == []
    assert report["scanned_files"] == 0
    assert report["clean"] is False
