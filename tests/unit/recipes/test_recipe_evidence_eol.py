"""Recipe evidence hashes must not depend on the checkout's line endings (a CRLF working copy vs a clean LF checkout)."""
import hashlib

from factory import recipes as R


def test_text_evidence_hash_ignores_crlf(tmp_path):
    lf, crlf = tmp_path / "a.json", tmp_path / "b.json"
    lf.write_bytes(b'{"x": 1,\n "y": 2}\n')
    crlf.write_bytes(b'{"x": 1,\r\n "y": 2}\r\n')
    assert R.evidence_sha256(lf) == R.evidence_sha256(crlf) == hashlib.sha256(lf.read_bytes()).hexdigest()


def test_binary_evidence_is_hashed_byte_for_byte(tmp_path):
    b = tmp_path / "x.glb"
    b.write_bytes(b"\x00\r\n\x01")
    assert R.evidence_sha256(b) == hashlib.sha256(b"\x00\r\n\x01").hexdigest()


def test_evidence_problem_accepts_the_same_content_in_either_line_ending(tmp_path):
    (tmp_path / "docs").mkdir()
    body = b'{"k": 1,\n "v": 2}\n'
    for name, data in (("lf.json", body), ("crlf.json", body.replace(b"\n", b"\r\n"))):
        (tmp_path / "docs" / name).write_bytes(data)
        ev = {"path": f"docs/{name}", "sha256": hashlib.sha256(body).hexdigest()}
        assert R.evidence_problem(tmp_path, ev) is None


def test_evidence_problem_still_refuses_changed_content(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "e.json").write_bytes(b'{"k": 2}\n')
    ev = {"path": "docs/e.json", "sha256": hashlib.sha256(b'{"k": 1}\n').hexdigest()}
    assert "hashes" in R.evidence_problem(tmp_path, ev)


def test_evidence_problem_accepts_a_recipe_that_cites_the_raw_crlf_bytes(tmp_path):
    """A recipe written on a CRLF host cites the raw-byte hash; the EOL-independent rule must not turn that into a refusal to open any plan."""
    (tmp_path / "docs").mkdir()
    raw = b'{"k": 1,\r\n "v": 2}\r\n'
    (tmp_path / "docs" / "raw.json").write_bytes(raw)
    ev = {"path": "docs/raw.json", "sha256": hashlib.sha256(raw).hexdigest()}
    assert R.evidence_problem(tmp_path, ev) is None
    other = {"path": "docs/raw.json", "sha256": hashlib.sha256(b"different").hexdigest()}
    assert "hashes" in R.evidence_problem(tmp_path, other)
