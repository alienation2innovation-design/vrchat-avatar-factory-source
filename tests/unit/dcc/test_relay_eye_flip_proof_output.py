"""A flip-proof rerun must never modify an existing (immutable) build directory."""
import hashlib
from pathlib import Path

import pytest

from tools import relay_eye_flip_proof as P


def _tree_hash(root):
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def test_refuses_an_existing_evidence_dir(tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    out = tmp_path / "evidence"
    out.mkdir()
    with pytest.raises(P.ProofOutputRefused, match="already exists"):
        P.fresh_evidence_dir(build, out)


def test_refuses_output_inside_the_inspected_build_dir(tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    with pytest.raises(P.ProofOutputRefused, match="immutable build"):
        P.fresh_evidence_dir(build, build / "proof")
    assert not (build / "proof").exists()


def test_refuses_output_inside_builds_work(tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    with pytest.raises(P.ProofOutputRefused, match="immutable build"):
        P.fresh_evidence_dir(build, P.ROOT / "builds/_work/relay-v1/should-never-exist-proof")
    assert not (P.ROOT / "builds/_work/relay-v1/should-never-exist-proof").exists()


def test_default_evidence_dir_is_fresh_and_outside_builds_work(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ROOT", tmp_path)
    build = tmp_path / "builds/_work/relay-v1/eye-topology-x"
    build.mkdir(parents=True)
    out = P.fresh_evidence_dir(build)
    assert out.is_dir() and "builds/_evidence" in out.as_posix() and "_work" not in out.relative_to(tmp_path).parts


def test_main_refuses_and_leaves_the_build_dir_byte_identical(tmp_path, capsys, monkeypatch):
    # isolate from the LIVE plan/writer: this test is about the proof-output refusal, not authority
    from factory.chronicle import iteration as IT
    monkeypatch.setattr(IT, "cli_gate", lambda *a, **k: {})
    build = tmp_path / "build"
    build.mkdir()
    (build / "flip-diff.json").write_text("{}")
    (build / "repaired-working-mesh.glb").write_bytes(b"glb")
    before = _tree_hash(build)
    rc = P.main(["--old", str(tmp_path / "old"), "--new", str(build), "--out", str(build / "proof")])
    assert rc == 2 and "REFUSED" in capsys.readouterr().out
    assert _tree_hash(build) == before


def test_a_refused_invocation_leaves_no_new_or_changed_content(tmp_path, monkeypatch):
    """An authority refusal (no authorised invocation) happens before ANY write: the build dir and the
    evidence namespace are byte-identical and nothing new exists."""
    from factory.chronicle import iteration as IT
    build = tmp_path / "build"
    build.mkdir()
    (build / "flip-diff.json").write_text("{}")
    (build / "repaired-working-mesh.glb").write_bytes(b"glb")
    before, listing = _tree_hash(build), sorted(p.name for p in tmp_path.rglob("*"))

    def refuse(*a, **k):
        raise SystemExit("REFUSED: no authorised invocation")
    monkeypatch.setattr(IT, "cli_gate", refuse)
    with pytest.raises(SystemExit, match="REFUSED"):
        P.main(["--old", str(tmp_path / "old"), "--new", str(build), "--out", str(tmp_path / "evidence")])
    assert _tree_hash(build) == before
    assert sorted(p.name for p in tmp_path.rglob("*")) == listing
    assert not (tmp_path / "evidence").exists()
