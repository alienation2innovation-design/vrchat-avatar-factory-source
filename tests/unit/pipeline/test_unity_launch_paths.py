"""The Unity launch-path audit, enforced: every file that can start Unity on a project is registered with the protections it really applies (contracts/pipeline/unity-launch-paths.json), and the shared
protections' guard behaves.  A new launcher that is not registered fails here, so a protection cannot exist only in an optional helper."""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
REG = json.loads((ROOT / "contracts" / "pipeline" / "unity-launch-paths.json").read_text(encoding="utf-8"))
LAUNCH = re.compile(r"""["']-executeMethod["']|["']-batchmode["']|Unity\.exe""")


def _py_files():
    for top in ("factory", "tools"):
        for f in (ROOT / top).rglob("*.py"):
            if "__pycache__" not in f.parts:
                yield f


def test_every_file_that_can_launch_unity_is_registered():
    found = {str(f.relative_to(ROOT)).replace("\\", "/") for f in _py_files() if LAUNCH.search(f.read_text(encoding="utf-8", errors="replace"))}
    known = set(REG["launch_paths"]) | set(REG["not_project_jobs"])
    assert not (found - known), "unregistered Unity launch site(s): %s -- register them with the protections they apply" % sorted(found - known)


def test_each_registered_launcher_really_uses_what_it_claims():
    for rel, e in REG["launch_paths"].items():
        text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
        for needle in e.get("must_contain", []):
            assert needle in text, "%s claims the protections but does not contain %r" % (rel, needle)
        assert set(e["uses"]) <= set(REG["protections"]), rel
        missing = set(REG["protections"]) - set(e["uses"])
        assert all(any(p in g for g in e["gaps"]) for p in missing), "%s lacks %s without stating it as a gap" % (rel, sorted(missing))


def test_the_production_bridge_holds_the_unity_lease_across_a_verified_compile_before_launching(monkeypatch, tmp_path):
    from factory.avatar import bridge
    from factory.supervisor import lease as L
    from tools.runtime_probe import unity_run
    events = []

    class Lease:
        def __init__(self, *a, **kw): events.append(("lease-init", kw.get("resource")))
        def __enter__(self): events.append("lease-enter"); return self
        def __exit__(self, *a): events.append("lease-exit"); return False
    monkeypatch.setattr(L, "WriterLease", Lease)
    monkeypatch.setattr(unity_run, "preflight", lambda *a, **k: events.append("preflight") or {"status": "COMPILE_ERROR", "errors": ["Assets/A.cs(1,1): error CS0001: x"]})
    g = bridge._unity_guard(tmp_path, "assemble", tmp_path / "proj", {"path": "Unity.exe"}, tmp_path, enabled=True)
    with g as pre:
        events.append("body")
    assert pre["blocked"]["status"] == "COMPILE_ERROR"
    assert events == [("lease-init", "unity"), "lease-enter", "preflight", "body", "lease-exit"]            # the lease first, the preflight inside it, the lease released after
    with bridge._unity_guard(tmp_path, "assemble", tmp_path / "proj", {"path": "Unity.exe"}, tmp_path, enabled=False) as off:
        assert off == {}                                                                                     # an injected runner (tests, tools) never takes the lease or starts Unity


def test_the_controller_only_clone_cannot_become_a_preview_or_humanoid_evidence():
    from factory.avatar import livepreview as lp
    ident = {"product": "p", "lineage": "l", "app": "UNITY", "kind": "DIAGNOSTIC", "unity_prefab": "Assets/X/AF_CONTROLLER_ONLY_SIMULATION_CLONE__NOT_THE_AVATAR.prefab", "candidate_path": "x", "candidate_sha256": "0" * 64,
             "source_path": "y", "source_sha256": "1" * 64, "stage": "s", "operation_id": "o", "app_project_path": "p"}
    with pytest.raises(lp.PreviewRefused, match="CONTROLLER-ONLY"):
        lp.publish(ROOT, ident, launcher=lambda c: None, busy=lambda r, a: False)
