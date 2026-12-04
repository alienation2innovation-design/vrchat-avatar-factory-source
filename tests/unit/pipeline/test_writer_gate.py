"""STOP S1/S1b: the Chronicle + derivation gate at the Blender lock."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tools.phase import writer_gate as WG

REPO = Path(__file__).resolve().parents[3]
REG = json.loads((REPO / "contracts/pipeline/writer-gate.json").read_text(encoding="utf-8"))
BPY = re.compile(r"^\s*(import bpy|from bpy)", re.M)


def _bpy_files(root):
    for p in (REPO / root).rglob("*.py"):
        if "__pycache__" in p.parts or ".claude" in p.parts:
            continue
        if BPY.search(p.read_text(encoding="utf-8", errors="replace")):
            yield p.relative_to(REPO).as_posix()


def test_every_bpy_script_in_tools_and_factory_is_classified():
    known = set(REG["scripts"]) | set(REG["legacy_not_gated_here"])
    missing = [f for r in ("tools", "factory") for f in _bpy_files(r) if f not in known]
    assert not missing, "bpy scripts outside the writer-gate registry: %s" % missing


def test_blender_scripts_bpy_count_is_a_ratchet():
    n = len(list(_bpy_files("blender_scripts")))
    assert n <= REG["blender_scripts_bpy_baseline"], "a new bpy file under blender_scripts/ (%d > %d): classify it, do not add a back door" % (n, REG["blender_scripts_bpy_baseline"])


def test_garment_family_writers_are_all_classified():
    for p in (REPO / "tools/phase").glob("*.py"):
        if re.match(r"(y4_|j5|garment_|harem_|refit_)", p.name):
            assert ("tools/phase/" + p.name) in REG["scripts"], p.name


def test_retired_shell_writers_refuse_to_run(monkeypatch):
    monkeypatch.delenv("AF_PROXY_TOOL", raising=False)
    for n in ("y4_build", "y4_garments", "y4_cloth", "y4_jewelry", "y4_trouser_rings", "j5_bands", "j5c_ornaments"):
        with pytest.raises(WG.GateRefused):
            WG.begin("tools/phase/%s.py" % n)


def test_y4_build_exits_nonzero_before_doing_anything(tmp_path):
    r = subprocess.run([sys.executable, "-m", "tools.phase.y4_build", str(tmp_path / "o")], cwd=REPO, capture_output=True, text=True)
    assert r.returncode != 0 and "GATE REFUSED" in (r.stdout + r.stderr)
    assert not (tmp_path / "o").exists()


def test_unclassified_script_does_not_reach_blender(monkeypatch):
    from factory.avatar import blender_lock as BL
    called = []
    monkeypatch.setattr(BL.subprocess, "Popen", lambda *a, **k: called.append(1))
    cmd = ["blender", "-b", "--python", str(REPO / "tools/phase/not_registered_zzz.py"), "--", "x.json"]
    with pytest.raises(WG.GateRefused):
        BL.run_registered(cmd, "t")
    assert not called


def test_visible_geometry_needs_a_derivation(tmp_path):
    spec = tmp_path / "lord-z-spec.json"
    spec.write_text(json.dumps({"out": "lord-z-x"}), encoding="utf-8")
    cmd = ["blender", "--python", str(REPO / "tools/phase/z2_reproportion.py"), "--", str(spec)]
    with pytest.raises(WG.GateRefused, match="derivation"):
        WG.grant(cmd)


def _piece(tmp_path, p95=0.3, tamper=False, proxy=False):
    npz = tmp_path / "trousers.npz"
    np.savez(npz, V=np.zeros((3, 3)), F=np.array([0, 1, 2]))
    r = {"schema": "af-derivation-receipt/1", "kind": "SOURCE_SURFACE_RETOPOLOGY", "source_sha256": "a" * 64, "npz_sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
         "correspondence": {"p95_mm": p95, "tolerance_mm": 0.5, "vertices": 3}}
    if proxy:
        r["proxy"] = True
    (tmp_path / "trousers.derivation.json").write_text(json.dumps(r), encoding="utf-8")
    if tamper:
        np.savez(npz, V=np.ones((3, 3)), F=np.array([0, 1, 2]))
    return npz


def test_piece_receipt_verified_and_refused(tmp_path):
    assert WG.verify_piece(_piece(tmp_path)) == []
    assert any("exceeds tolerance" in x for x in WG.verify_piece(_piece(tmp_path, p95=2.0)))
    assert any("changed after" in x for x in WG.verify_piece(_piece(tmp_path, tamper=True)))
    assert any("proxy" in x for x in WG.verify_piece(_piece(tmp_path, proxy=True)))
    bare = tmp_path / "x"
    bare.mkdir()
    np.savez(bare / "a.npz", V=np.zeros((1, 3)))
    assert any("no derivation receipt" in x for x in WG.verify_piece(bare / "a.npz"))


def test_assemble_refuses_pieces_without_receipts(tmp_path):
    bare = tmp_path / "a.npz"
    np.savez(bare, V=np.zeros((1, 3)))
    spec = tmp_path / "lord-z-assemble.json"
    spec.write_text(json.dumps({"tag": "t", "pieces": [{"name": "a", "npz": str(bare), "material": "m"}]}), encoding="utf-8")
    cmd = ["blender", "--python", str(REPO / "tools/phase/s8_assemble.py"), "--", str(spec)]
    with pytest.raises(WG.GateRefused, match="no derivation receipt"):
        WG.grant(cmd)


def test_decisions_block_of_a_garment_run_carries_seq_47_and_55():
    from factory.chronicle.run_record import decisions_for
    for region in ("garments-lower", "garments-upper", "items-jewellery", "trousers"):
        seqs = {d["seq"] for d in decisions_for(REPO, "lord-z", region) if d["avatar"] == "lord-z"}
        assert {47, 55} <= {int(s) for s in seqs}, (region, sorted(map(int, seqs)))


def test_run_started_is_appended_and_read_back(tmp_path):
    from factory.chronicle.writer import Chronicle
    c = Chronicle(tmp_path, "lord-z")
    rr = WG.begin("tools/phase/s4_rig.py", region="garments-lower", candidate="t", repo_root=REPO, chronicle=c, authority_resolver=lambda *a, **k: {"stub": True})
    assert rr["read_back"] and rr["event"]["event_type"] == "run_started"
    assert any(e["event_type"] == "run_started" for e in c.read())


def test_ship_chain_runs_only_production_scripts():
    t = (REPO / "tools/phase/ship_chain.py").read_text(encoding="utf-8")
    assert ".claude/worktrees" in t and "relative_to" in t
