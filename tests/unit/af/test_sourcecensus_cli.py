"""`tools.af.sourcecensus verify` reports its findings as JSON.

A verify with any observation at all (a mutable package that drifted,
which the live tree always has) crashed with
`'SourceFinding' object has no attribute '__dict__'`: the finding is a
slots dataclass. The verdict never printed, and the exit code was the
traceback's.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af"),
          str(REPO_ROOT / "tests" / "unit" / "avatar")):
    if p not in sys.path:
        sys.path.insert(0, p)

import sourcecensus as CLI  # noqa: E402
from factory.components import sourcecensus as SC  # noqa: E402
from test_source_census import synthetic_census  # noqa: E402


def test_verify_prints_every_finding_and_exits_by_its_refusals(tmp_path, capsys):
    census = synthetic_census(tmp_path)
    root = tmp_path / "root"
    (root / "vault" / "body" / "model.glb").write_bytes(b"CHANGED")
    rc = CLI.main(["verify", "--evidence-root", str(root),
                   "--census", str(tmp_path / "census.json")])
    doc = json.loads(capsys.readouterr().out)
    assert rc == 1 and doc["result"] == "REFUSED"
    codes = {f["code"] for f in doc["refusals"]}
    assert SC.MEMBER_DIGEST_MISMATCH in codes
    assert all(isinstance(f, dict) and "code" in f and "message" in f
               for f in doc["refusals"] + doc["observations"])


def test_verify_of_an_intact_root_is_verified(tmp_path, capsys):
    census = synthetic_census(tmp_path)
    rc = CLI.main(["verify", "--evidence-root", str(tmp_path / "root"),
                   "--census", str(tmp_path / "census.json")])
    doc = json.loads(capsys.readouterr().out)
    assert rc == 0 and doc["result"] == "VERIFIED" and doc["refusals"] == []
