"""The secret sweep, and the controls that make its verdict mean
something.

Wave N1's neutrality scan established the rule the hard way: a scan that
silently walked nothing passes every assertion. So the first tests here
are about the sweep's ability to FAIL, and only then about what it found.
"""

from __future__ import annotations

import json

import pytest

from factory.generation.remote_contract import RedactedUrl, Secret
from tools.af import chaos

CANARY = "sk-CANARY-unit-0011223344556677"
SIG = "SIGCANARY-unit-99887766"


# ---------------------------------------------------------------------
# can the sweep see anything at all?
# ---------------------------------------------------------------------


def test_the_sweep_finds_a_canary_it_planted(tmp_path):
    (tmp_path / "plain.txt").write_text(f"key={CANARY}", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "deep.json").write_text(
        json.dumps({"url": f"https://x/y?sig={SIG}"}), encoding="utf-8")
    result = chaos.sweep_tree([tmp_path], {"key": CANARY, "sig": SIG})
    assert result["scanned_files"] == 2
    assert result["hit_count"] == 2
    assert result["verdict"] == "LEAKED"


def test_the_sweep_reads_bytes_not_text(tmp_path):
    """A sweep that decodes as UTF-8 and gives up on a decode error has
    skipped exactly the file a leak would hide in."""
    (tmp_path / "binary.glb").write_bytes(
        b"\x00\xff\xfe" + CANARY.encode("utf-8") + b"\x80\x81")
    result = chaos.sweep_tree([tmp_path], {"key": CANARY})
    assert result["scanned_files"] == 1
    assert result["hit_count"] == 1


def test_the_sweep_reports_zero_when_it_walked_nothing(tmp_path):
    """The vacuous pass, made visible. A caller must treat
    scanned_files == 0 as a failure, and it can only do that if the
    count is reported."""
    result = chaos.sweep_tree([tmp_path / "does-not-exist"], {"key": CANARY})
    assert result["scanned_files"] == 0
    assert result["hit_count"] == 0
    assert result["verdict"] == "CLEAN"          # clean AND worthless


def test_the_sweep_counts_extensions_so_coverage_is_inspectable(tmp_path):
    (tmp_path / "a.json").write_text("{}", encoding="utf-8")
    (tmp_path / "b.part").write_bytes(b"partial")
    (tmp_path / "c").write_bytes(b"no suffix")
    result = chaos.sweep_tree([tmp_path], {"key": CANARY})
    assert result["scanned_extensions"] == {"<none>": 1, ".json": 1,
                                            ".part": 1}


# ---------------------------------------------------------------------
# the types that are supposed to make leaking hard
# ---------------------------------------------------------------------


@pytest.mark.parametrize("render", [
    str, repr, lambda s: f"{s}", lambda s: "{}".format(s),      # noqa: P101
    lambda s: json.dumps(s, default=str),
])
def test_a_secret_refuses_every_rendering_path(render):
    secret = Secret(CANARY, label="api-key")
    assert CANARY not in render(secret)
    assert Secret.MASK in render(secret)


def test_a_secrets_dict_projection_carries_no_value():
    blob = json.dumps(Secret(CANARY, label="api-key").to_dict())
    assert CANARY not in blob
    assert "fingerprint" in blob


def test_a_redacted_url_records_shape_and_never_signature():
    url = RedactedUrl(f"https://assets.example.invalid/a/b.glb?sig={SIG}")
    blob = json.dumps(url.to_dict()) + str(url) + repr(url)
    assert SIG not in blob
    assert url.to_dict()["query_present"] is True


# ---------------------------------------------------------------------
# the .reveal() audit
# ---------------------------------------------------------------------


def test_the_reveal_audit_does_not_count_prose(tmp_path):
    """The first version of this audit grepped, and reported five call
    sites in a file that has two — three of them were docstrings and
    report strings. An AST walk cannot make that mistake."""
    module = tmp_path / "prose.py"
    module.write_text(
        '"""A docstring mentioning .reveal() twice: .reveal()."""\n'
        "# a comment about .reveal()\n"
        "MESSAGE = 'exactly one .reveal() call site per provider'\n"
        "def f(key):\n"
        "    return key.reveal()\n",
        encoding="utf-8")
    audit = chaos.audit_reveal_call_sites([tmp_path])
    package = audit["packages"][0]
    assert package["reveal_call_sites"] == 1
    assert package["secret_sites"] == 1
    assert package["sites"][0]["receiver"] == "key"


def test_the_reveal_audit_separates_urls_from_secrets(tmp_path):
    module = tmp_path / "mixed.py"
    module.write_text(
        "def f(key, item):\n"
        "    a = key.reveal()\n"
        "    b = item.url.reveal()\n"
        "    return a, b\n",
        encoding="utf-8")
    package = chaos.audit_reveal_call_sites([tmp_path])["packages"][0]
    assert package["secret_sites"] == 1
    assert package["url_sites"] == 1


def test_an_unclassifiable_receiver_counts_as_a_secret(tmp_path):
    """The failure direction of an audit must be to over-report."""
    module = tmp_path / "odd.py"
    module.write_text("def f(x):\n    return x.whatever.reveal()\n",
                      encoding="utf-8")
    package = chaos.audit_reveal_call_sites([tmp_path])["packages"][0]
    assert package["secret_sites"] == 1


def test_this_lanes_transport_has_exactly_one_secret_reveal_site():
    audit = chaos.audit_reveal_call_sites([chaos.Path(chaos.__file__)])
    package = audit["packages"][0]
    assert package["secret_sites"] == 1, package["sites"]
    site = [s for s in package["sites"] if s["kind"] == "secret"][0]
    assert "Authorization" in site["text"]


def test_the_committed_local_providers_unwrap_nothing():
    """They are local generators. A local provider that unwraps a
    credential is a question, not a detail."""
    audit = chaos.audit_reveal_call_sites([
        chaos.REPO_ROOT / "factory" / "generation" / "providers" / "fixture",
        chaos.REPO_ROOT / "factory" / "generation" / "providers" / "hunyuan",
    ])
    assert audit["total_files_scanned"] > 0
    for package in audit["packages"]:
        assert package["reveal_call_sites"] == 0
        assert package["parse_errors"] == []


# ---------------------------------------------------------------------
# tracebacks
# ---------------------------------------------------------------------


def test_the_traceback_probe_can_detect_a_leak():
    """Its negative controls must go red, or its green means nothing."""
    probe = chaos.traceback_leak_probe(CANARY)
    assert probe["probe_is_capable"] is True
    assert probe["control_raw_string_local"]["clean"] is False
    assert probe["control_named_header_local"]["clean"] is False


def test_the_subject_arm_is_clean_in_every_rendering():
    probe = chaos.traceback_leak_probe(CANARY)
    subject = probe["subject_wrapped_secret"]
    assert subject["clean"] is True
    for name, rendering in subject["renderings"].items():
        assert rendering["contains_canary"] is False, name
    assert subject["renderings"]["str"]["contains_mask"] is True


def test_notes_and_the_exception_chain_carry_no_value():
    probe = chaos.traceback_leak_probe(CANARY)
    subject = probe["subject_wrapped_secret"]
    assert CANARY not in subject["notes"]
    assert subject["renderings"]["format_exception_chain"][
        "contains_canary"] is False


def test_a_real_transport_failure_is_clean_with_frame_locals():
    """The strongest available rendering, through a genuine socket
    failure with the Authorization header on the stack."""
    probe = chaos.transport_traceback_probe(CANARY)
    assert probe["clean"] is True
    assert int(probe["frames"]) >= 2
    assert probe["renderings"]["capture_locals"]["contains_canary"] is False


# ---------------------------------------------------------------------
# what a run actually produces
# ---------------------------------------------------------------------


def test_a_full_campaigns_output_contains_no_canary(tmp_path):
    run = chaos.run_chaos_campaign(tmp_path / "produced", seed=4321,
                                   rate=0.6, slots=2, canary_key=CANARY,
                                   canary_sig=SIG)
    (tmp_path / "produced" / "transcript.json").write_text(
        json.dumps(run["transcript"], indent=2), encoding="utf-8")
    result = chaos.sweep_tree([tmp_path / "produced"],
                              {"key": CANARY, "sig": SIG})
    assert result["scanned_files"] > 0, "a sweep that walked nothing"
    assert result["hits"] == []
