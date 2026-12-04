"""Milestone archive: inventory/manifest/restore-check logic on a synthetic tree (no OneDrive, no Unity)."""
import json
import zipfile
from pathlib import Path

import pytest

from tools import milestone_archive as MA


def test_walk_skips_library_and_restore_check_verifies(tmp_path):
    root = tmp_path / "proj"
    (root / "Assets").mkdir(parents=True)
    (root / "Library").mkdir()
    (root / "Assets" / "a.txt").write_text("alpha")
    (root / "Assets" / "a.txt.meta").write_text("meta")
    (root / "Library" / "cache.bin").write_text("cache")
    pairs = list(MA._walk(root, "unity"))
    names = [arc for _, arc in pairs]
    assert "unity/Assets/a.txt" in names and "unity/Assets/a.txt.meta" in names
    assert not any("Library" in n for n in names)
    rows = []
    zp = tmp_path / "m.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for p, arc in pairs:
            rows.append({"as": arc, "original": str(p), "sha256": MA.sha(p), "bytes": p.stat().st_size})
            z.write(p, arc)
        z.writestr("m.manifest.json", json.dumps({"schema": "af-milestone-archive/1", "files": rows}))
    rec = MA.restore_check(zp, sample=2)
    assert rec["status"] == "RESTORE_VERIFIED" and all(c["ok"] for c in rec["sampled"])
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as z:
        bad = dict(rows[0], sha256="0" * 64)
        z.write(pairs[0][0], pairs[0][1])
        z.writestr("bad.manifest.json", json.dumps({"files": [bad]}))
    with pytest.raises(SystemExit):
        MA.restore_check(tmp_path / "bad.zip", sample=1)
