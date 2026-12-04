"""A receipt cannot hash itself, so the envelope is a second file.

Every test here is a forgery that a weaker design would have accepted:
a tampered receipt, a fabricated digest, a fact replayed from another
run, an instrument nobody registered, a path that climbs out of the
repository, an envelope that names itself. `verify` reads the bytes.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from factory.qa import measuredfacts as M

OP = "lord-z-phase1-run-1"


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "docs/r14/evidence").mkdir(parents=True)
    (tmp_path / "builds").mkdir()
    (tmp_path / "builds/candidate.blend").write_bytes(b"candidate bytes")
    (tmp_path / "builds/master.blend").write_bytes(b"master bytes")
    return tmp_path


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(repo, *, measurement=None, name="instances.json", **over):
    _, digest = M.write_receipt(
        repo / "docs/r14/evidence" / name,
        measurement=measurement or {"instances": 1},
        instrument="instance_census", instrument_version="1",
        operation_id=OP)
    env = M.envelope(
        receipt_path=f"docs/r14/evidence/{name}", receipt_sha256=digest,
        candidate_path="builds/candidate.blend",
        candidate_sha256=sha(repo / "builds/candidate.blend"),
        input_geometry_path="builds/master.blend",
        input_geometry_sha256=sha(repo / "builds/master.blend"),
        instrument="instance_census", instrument_version="1",
        operation_id=OP)
    env.update(over)
    return env


def check(repo, env, **kw):
    kw.setdefault("operation_id", OP)
    kw.setdefault("candidate_sha256", sha(repo / "builds/candidate.blend"))
    return M.verify(env, repo_root=repo, **kw)


# --- the circularity this module exists to break ----------------------

def test_a_receipt_never_contains_its_own_digest(repo):
    path = repo / "docs/r14/evidence/r.json"
    _, digest = M.write_receipt(path, measurement={"x": 1},
                                instrument="instance_census",
                                instrument_version="1", operation_id=OP)
    body = path.read_text(encoding="utf-8")
    assert digest not in body
    assert "receipt_sha256" not in json.loads(body)


def test_a_receipt_is_written_once_and_refuses_to_be_overwritten(repo):
    path = repo / "docs/r14/evidence/once.json"
    M.write_receipt(path, measurement={"x": 1}, instrument="instance_census",
                    instrument_version="1", operation_id=OP)
    with pytest.raises(M.FactError):
        M.write_receipt(path, measurement={"x": 2},
                        instrument="instance_census",
                        instrument_version="1", operation_id=OP)


def test_a_verified_envelope_passes(repo):
    assert check(repo, make(repo)) == []


# --- forgeries --------------------------------------------------------

def test_a_tampered_receipt_is_caught(repo):
    env = make(repo)
    path = repo / "docs/r14/evidence/instances.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["measurement"]["instances"] = 1000
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8",
                    newline="\n")
    assert any("recomputed" in p for p in check(repo, env))


def test_a_missing_receipt_file_is_caught(repo):
    env = make(repo)
    (repo / "docs/r14/evidence/instances.json").unlink()
    assert any("does not exist" in p for p in check(repo, env))


def test_a_fabricated_digest_is_caught(repo):
    env = make(repo, receipt_sha256="0" * 64)
    assert any("recomputed" in p for p in check(repo, env))


def test_a_wrong_candidate_digest_is_caught(repo):
    env = make(repo, candidate_sha256="1" * 64)
    assert any("candidate" in p
               for p in check(repo, env, candidate_sha256="1" * 64))


def test_a_fact_measured_on_another_candidate_is_refused(repo):
    assert any("current operation is building" in p
               for p in check(repo, make(repo), candidate_sha256="2" * 64))


def test_a_wrong_input_geometry_digest_is_caught(repo):
    env = make(repo, input_geometry_sha256="3" * 64)
    assert any("input geometry" in p for p in check(repo, env))


def test_a_stale_operation_is_refused(repo):
    assert any("stale" in p
               for p in check(repo, make(repo), operation_id="another-run"))


def test_an_unknown_instrument_is_refused(repo):
    env = make(repo, instrument="my_helpful_script")
    assert any("instrument" in p for p in check(repo, env))


def test_an_unknown_instrument_version_is_refused(repo):
    env = make(repo, instrument_version="99")
    assert any("version" in p for p in check(repo, env))


def test_a_self_referential_envelope_is_refused(repo):
    env = make(repo)
    env["envelope_path"] = env["receipt_path"]
    assert any("self-referential" in p for p in check(repo, env))


def test_a_path_escaping_the_repository_is_refused(repo):
    env = make(repo, receipt_path="../outside.json")
    assert any("inside the repository" in p for p in check(repo, env))


def test_a_malformed_receipt_is_refused(repo):
    env = make(repo)
    (repo / "docs/r14/evidence/instances.json").write_bytes(b"{not json")
    assert check(repo, env)


def test_a_receipt_disagreeing_with_its_envelope_is_refused(repo):
    """The receipt says instance_census; the envelope says master_regions.
    Both are registered instruments, so only the cross-check catches it."""
    env = make(repo, instrument="master_regions")
    assert any("receipt" in p for p in check(repo, env))


def test_a_bare_dict_is_refused(repo):
    problems = check(repo, {"counted_by": "ray_crossings", "instances": 1})
    assert any("envelope" in p for p in problems)


# --- the only route to a number ---------------------------------------

def test_measurement_of_returns_the_receipts_numbers(repo):
    env = make(repo, measurement={"instances": 1, "method": "ray_crossings"})
    got = M.measurement_of(env, repo_root=repo, operation_id=OP,
                           candidate_sha256=sha(repo / "builds/candidate.blend"))
    assert got == {"instances": 1, "method": "ray_crossings"}


def test_measurement_of_refuses_to_return_numbers_from_a_bad_envelope(repo):
    env = make(repo, receipt_sha256="0" * 64)
    with pytest.raises(M.FactError):
        M.measurement_of(env, repo_root=repo, operation_id=OP,
                         candidate_sha256=sha(repo / "builds/candidate.blend"))
