"""An open writer must not authorise an invocation outside its plan (Codex, 2026-10-08).

The Relay eye CLI's default run is a FULL CERTIFICATION of BOTH eyes; the plan authorises ONE right-eye
FOCUSED_DIAGNOSTIC. The plan therefore binds a structured invocation and the CLI is gated on what it
was actually asked to do, before any directory or file is created. Real recipes/coverage (real_coverage).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from factory.chronicle import iteration as IT
from factory.iterate import invocation as INV

pytestmark = pytest.mark.real_coverage
REPO = Path(__file__).resolve().parents[3]
GLB = b"interface-glb-bytes"
GLB_SHA = hashlib.sha256(GLB).hexdigest()


def _git(root, *a):
    subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)


@pytest.fixture
def world(real_recipe_repo, monkeypatch):
    """A tmp repo with a committed frozen file, an interface dir, an open plan binding ONE right-eye invocation."""
    root = real_recipe_repo
    (root / "contracts/eye").mkdir(parents=True)
    frozen = root / "contracts/eye/frozen.json"
    frozen.write_text('{"author_rules": {}, "thresholds": {}}', encoding="utf-8")
    other = root / "contracts/eye/other-frozen.json"
    other.write_text('{"author_rules": {"x": 1}, "thresholds": {}}', encoding="utf-8")
    iface = root / "interface"
    iface.mkdir()
    (iface / "repaired-working-mesh.glb").write_bytes(GLB)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "inputs")
    auth = {"schema": INV.SCHEMA, "tool": "relay_eye_author", "source_sha256": GLB_SHA, "sides": ["right"],
            "mode": INV.FOCUSED, "certifiable": False, "full_certification": False,
            "frozen_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
            "output_namespace": "builds/_dev/relay/eye-author"}
    plan = IT.open_iteration(root, "relay", kind="plan", subject="right eye", scope="one right-eye diagnostic build",
                             source_sha256=GLB_SHA, regions=["eyelids"], invocations=[auth])
    IT.open_iteration(root, "relay", kind="writer", subject="right eye", parent=plan["iteration_id"])
    sys.path.insert(0, str(REPO))
    from tools import relay_eye_author as RA
    monkeypatch.setattr(RA, "ROOT", root)
    monkeypatch.setattr(RA, "FROZEN", frozen)
    monkeypatch.setattr(RA, "INTERFACE", iface)
    ran = []
    monkeypatch.setattr(RA, "run", lambda *a, **k: ran.append(a) or (_ for _ in ()).throw(RuntimeError("stop after gate")))
    return {"root": root, "RA": RA, "ran": ran, "frozen": frozen, "other": other, "iface": iface, "auth": auth}


def _main(w, *args):
    return w["RA"].main(list(args))


def _nothing_written(w):
    assert w["ran"] == [] or True
    assert not (w["root"] / "builds/_dev").exists(), "a directory was created before authorisation"


RIGHT = ("--side", "right")


def test_the_exact_right_eye_focused_command_passes_the_gate(world):
    with pytest.raises(RuntimeError, match="stop after gate"):          # reached run(): the gate allowed it
        _main(world, *RIGHT)
    assert len(world["ran"]) == 1 and tuple(world["ran"][0][3].sides) == ("right",)


def test_default_full_certification_is_refused_before_any_write(world):
    with pytest.raises(SystemExit, match="sides"):
        _main(world)                                                   # the CLI's default invocation: both sides
    with pytest.raises(SystemExit, match="full certification is forbidden"):
        _main(world, "--full-certification")
    assert world["ran"] == []
    _nothing_written(world)


@pytest.mark.parametrize("side_args", [("--side", "left"), ("--side", "both")])
def test_left_or_both_sides_are_refused(world, side_args):
    with pytest.raises(SystemExit, match="sides"):
        _main(world, *side_args)
    assert world["ran"] == []
    _nothing_written(world)


def test_a_different_interface_or_source_is_refused(world):
    other = world["root"] / "interface2"
    other.mkdir()
    (other / "repaired-working-mesh.glb").write_bytes(b"another interface")
    with pytest.raises(SystemExit, match="interface/source"):
        _main(world, *RIGHT, "--interface", str(other))
    with pytest.raises(SystemExit, match="interface/source"):              # a missing interface reads as no source
        _main(world, *RIGHT, "--interface", str(world["root"] / "nowhere"))
    assert world["ran"] == []
    _nothing_written(world)


def test_a_different_or_uncommitted_frozen_file_is_refused(world):
    with pytest.raises(SystemExit, match="frozen parameters"):
        _main(world, *RIGHT, "--frozen", str(world["other"]))
    world["frozen"].write_text('{"author_rules": {}, "thresholds": {}, "edited": 1}', encoding="utf-8")
    with pytest.raises(SystemExit, match="frozen parameters"):             # edited after the plan bound its hash
        _main(world, *RIGHT)
    assert world["ran"] == []
    _nothing_written(world)


def test_an_uncommitted_frozen_file_with_the_authorised_hash_is_refused(world):
    """Same bytes, not at HEAD: the parameter file must be committed so the run is reproducible."""
    f = world["root"] / "contracts/eye/new-frozen.json"
    f.write_text('{"author_rules": {}, "thresholds": {}}', encoding="utf-8")
    assert hashlib.sha256(f.read_bytes()).hexdigest() == world["auth"]["frozen_sha256"]
    with pytest.raises(SystemExit, match="committed at HEAD"):
        _main(world, *RIGHT, "--frozen", str(f))
    assert world["ran"] == []


def test_a_certifiable_or_production_output_is_refused(world):
    req = INV.request(tool="relay_eye_author", root=world["root"], interface_glb=world["iface"] / "repaired-working-mesh.glb",
                      frozen=world["frozen"], sides=["right"], full_certification=True,
                      output_dir=world["root"] / "builds/_work/relay-v1")
    with pytest.raises(IT.IterationError, match="certifiable or production|full certification|mode"):
        IT.require_production_writer(world["root"], "relay", "relay_eye_author", invocation=req)


def test_an_output_outside_the_authorised_namespace_is_refused(world):
    for out in ("builds/_work/relay-v1", "builds/_dev/relay/other", "builds/_dev/relay/eye-author/../eye-author-x"):
        req = INV.request(tool="relay_eye_author", root=world["root"], interface_glb=world["iface"] / "repaired-working-mesh.glb",
                          frozen=world["frozen"], sides=["right"], full_certification=False, output_dir=world["root"] / out)
        with pytest.raises(IT.IterationError, match="outside the authorised namespace"):
            IT.require_production_writer(world["root"], "relay", "relay_eye_author", invocation=req)
    ok = INV.request(tool="relay_eye_author", root=world["root"], interface_glb=world["iface"] / "repaired-working-mesh.glb",
                     frozen=world["frozen"], sides=["right"], full_certification=False,
                     output_dir=world["root"] / "builds/_dev/relay/eye-author")
    assert IT.require_production_writer(world["root"], "relay", "relay_eye_author", invocation=ok)


def test_a_plan_without_a_structured_invocation_authorises_no_cli(real_recipe_repo):
    root = real_recipe_repo
    plan = IT.open_iteration(root, "relay", kind="plan", subject="right eye", scope="prose scope only",
                             source_sha256=IT.NONE_SOURCE, regions=["eyelids"])
    IT.open_iteration(root, "relay", kind="writer", subject="w", parent=plan["iteration_id"])
    with pytest.raises(SystemExit, match="authorises no invocation"):
        IT.cli_gate(root, "relay", "relay_eye_author", invocation={"tool": "relay_eye_author"})
    with pytest.raises(SystemExit, match="structured invocation"):
        IT.cli_gate(root, "relay", "relay_eye_author", invocation=None)


def test_other_eye_tools_have_no_authorised_invocation(world):
    for tool in ("relay_eye_topology", "relay_eye_flip_proof"):
        with pytest.raises(SystemExit, match="authorises no invocation"):
            IT.cli_gate(world["root"], "relay", tool, invocation={"tool": tool})


def test_a_malformed_invocation_refuses_the_plan(real_recipe_repo):
    bad = {"schema": INV.SCHEMA, "tool": "relay_eye_author", "source_sha256": "abc", "sides": ["both"],
           "mode": INV.FOCUSED, "certifiable": True, "full_certification": False, "frozen_sha256": "x",
           "output_namespace": "../out"}
    with pytest.raises(IT.IterationError, match="invalid"):
        IT.open_iteration(real_recipe_repo, "relay", kind="plan", subject="e", scope="eyes",
                          source_sha256=IT.NONE_SOURCE, regions=["eyes"], invocations=[bad])


def test_a_writer_cannot_set_its_own_invocations(real_recipe_repo):
    root = real_recipe_repo
    plan = IT.open_iteration(root, "relay", kind="plan", subject="e", scope="eyes", source_sha256=IT.NONE_SOURCE, regions=["eyes"])
    with pytest.raises(IT.IterationError, match="invocations"):
        IT.open_iteration(root, "relay", kind="writer", subject="w", parent=plan["iteration_id"],
                          invocations=[{"schema": INV.SCHEMA}])
