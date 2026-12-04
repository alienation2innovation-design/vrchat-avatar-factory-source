"""One current candidate in the active test folder: superseded bundles are archived with hashes, other avatars are untouched."""
import hashlib
import json

import pytest

from factory.avatar import localtest


def _w(d, name, data=b"x"):
    (d / name).write_bytes(data)


def test_superseded_bundles_move_out_with_hashes_and_other_avatars_stay(tmp_path):
    act, arc = tmp_path / "Avatars", tmp_path / "archive"
    act.mkdir()
    for tag in ("z2g", "z2q", "z2rn"):
        _w(act, "lord-z-ship-%s.vrca" % tag, tag.encode())
        _w(act, "lord-z-ship-%s.vrca.af-status.json" % tag, b"{}")
    _w(act, "lord-z-astral-diamond.vrca", b"other")
    r = localtest.archive_superseded("lord-z-ship", "z2rn", directory=act, archive_dir=arc, manifest_path=tmp_path / "m.json")
    assert r["archived"] == ["z2g", "z2q"]
    assert r["active"] == ["lord-z-astral-diamond.vrca", "lord-z-ship-z2rn.vrca", "lord-z-ship-z2rn.vrca.af-status.json"]
    m = json.loads((tmp_path / "m.json").read_text())
    assert m["entries"]["z2q"]["sha256"] == hashlib.sha256(b"z2q").hexdigest()
    assert (arc / "lord-z-ship-z2q.vrca").read_bytes() == b"z2q" and (arc / "lord-z-ship-z2q.vrca.af-status.json").exists()


def test_a_missing_current_bundle_archives_nothing(tmp_path):
    act = tmp_path / "Avatars"
    act.mkdir()
    _w(act, "lord-z-ship-z2g.vrca")
    with pytest.raises(ValueError):
        localtest.archive_superseded("lord-z-ship", "z2rn", directory=act, archive_dir=tmp_path / "a", manifest_path=tmp_path / "m.json")
    assert (act / "lord-z-ship-z2g.vrca").exists()
