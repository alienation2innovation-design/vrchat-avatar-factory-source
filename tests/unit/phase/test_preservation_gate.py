"""The preservation gate at the Blender lock (audit 2026-11-05 finding 1): a writer on a retained candidate needs a declared scope before it starts, and what it changed is recomputed after it ends.

No Blender is launched: the process is a fake and the snapshots are synthetic (tests/unit/phase/test_component_digest.py).

A job whose scope names appearance data (TROUSER_JOB: positions, shape_keys) is appearance work, so it must also name its region and that region needs a reference package
(factory.avatar.reference_package.writer_gate_problems).  The `world` fixture therefore installs a complete package for the made-up product's `trousers`, and the trouser jobs
declare TROUSER_CHANGE; the weights-only hand jobs declare nothing and need nothing."""
import json

import pytest

from factory.avatar import blender_lock as BL
from tools.phase import component_membership as CM
from tools.phase import plan_gate, preservation_gate as PG, writer_gate
from tools.phase import writer_invariants as W
from tests.unit.avatar import reference_fixtures as RF
from tests.unit.phase.test_component_digest import BODY, GARM, HAND_WEIGHT_JOB, TROUSER_JOB, membership, snapshot

WRITER = "tools/phase/fake_garment_writer.py"
RIG = "tools/phase/fake_rig.py"
TROUSER_CHANGE = {"region": "trousers", "scope": ["trouser_shape"], "depends_on": [], "recipe_id": "segment-surface"}   # the recipe the job will run (the fixture package's demonstrated one)


class FakeProc:
    pid = 4242
    returncode = 0

    def communicate(self):
        return b"", b""


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("AF_BLENDER_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(plan_gate, "check", lambda *a, **k: None)
    monkeypatch.setattr(writer_gate, "grant", lambda *a, **k: None)
    reg = {WRITER: {"class": "non_visible"}, RIG: {"class": "non_visible", "operation": "initial_rig"}}
    monkeypatch.setattr(writer_gate, "classify", lambda script, repo_root=None: reg.get(str(script).replace("\\", "/")))
    (tmp_path / "avatar-projects/p").mkdir(parents=True)
    (tmp_path / "avatar-projects/p/coverage.json").write_text(json.dumps({"obligations": [], "components": {"parts": [{"id": c} for c in ("torso", "hand_left", "trousers", "cuffs")]}}), "utf-8")
    base = snapshot()
    CM.add_pin(tmp_path, "p", membership(base))
    src, out = tmp_path / "candidate.blend", tmp_path / "successor.blend"
    src.write_bytes(b"candidate")
    snaps = {src.name: (base, "a" * 64)}
    monkeypatch.setattr(PG, "snapshot_of", lambda blend, repo_root=None: snaps[str(blend).replace("\\", "/").rsplit("/", 1)[-1]])
    launched = []

    def popen(cmd, **kw):
        launched.append(cmd)
        out.write_bytes(b"successor")
        return FakeProc()
    monkeypatch.setattr(BL.subprocess, "Popen", popen)

    def run(script, after=None, **spec):
        if after is not None:
            snaps[out.name] = (after, "b" * 64)
        sp = tmp_path / "spec.json"
        sp.write_text(json.dumps({"product": "p", "blend": str(src), "out_blend": str(out), "report": str(tmp_path / "report.json"), **spec}), "utf-8")
        return BL.run_registered(["blender", "-b", "--python", script, "--", str(sp)], "t", repo_root=tmp_path)
    package = RF.install(tmp_path, "p", "trousers", "a" * 64)        # the reference package an appearance-altering trouser job needs (complete: these jobs are not defect-bound)
    return {"run": run, "launched": launched, "out": out, "tmp": tmp_path, "snaps": snaps, "package": package}


def test_a_writer_on_a_retained_candidate_without_a_declared_scope_never_starts(world):
    with pytest.raises(writer_gate.GateRefused, match="without a declared mutable_scope"):
        world["run"](WRITER)
    assert world["launched"] == [] and not world["out"].exists()


def test_a_whole_body_rig_is_refused_on_a_retained_assembled_candidate(world):
    with pytest.raises(writer_gate.GateRefused, match="initial rig"):
        world["run"](RIG)
    with pytest.raises(writer_gate.GateRefused, match="initial rig"):          # a scope alone does not turn a rebind into a repair
        world["run"](RIG, mutable_scope=[{"component": "hand_left", "data_types": ["weights"], "rows": "all"}])
    with pytest.raises(writer_gate.GateRefused, match="initial rig"):          # ...nor does an authorization that names no existing record
        world["run"](RIG, mutable_scope=TROUSER_JOB, rebind_authorization={"by": "Lead", "record": "docs/none.md"})
    assert world["launched"] == []


def test_a_scoped_clothing_job_that_changes_hand_weights_is_refused_after_the_run(world):
    after = snapshot()
    after["objects"][GARM]["verts"][0, 0] += 0.001
    after["objects"][GARM]["keys"]["Basis"][0, 0] += 0.001
    after["objects"][BODY]["weights"][8] = [0, 0, 0, 1]
    with pytest.raises(W.InvariantRefused, match="hand_left: weights changed outside the authorized scope"):
        world["run"](WRITER, after, mutable_scope=TROUSER_JOB, region_change=TROUSER_CHANGE)
    rec = json.loads((world["tmp"] / "successor.blend.preservation.json").read_text("utf-8"))
    assert rec["ok"] is False and ["hand_left", "weights", 1] in rec["changed"]


def test_the_same_clothing_job_passes_when_only_its_own_part_changed_and_the_record_says_what_changed(world):
    after = snapshot()
    after["objects"][GARM]["verts"][0, 0] += 0.001
    after["objects"][GARM]["keys"]["Basis"][0, 0] += 0.001
    world["run"](WRITER, after, mutable_scope=TROUSER_JOB, region_change=TROUSER_CHANGE)
    rec = json.loads((world["tmp"] / "successor.blend.preservation.json").read_text("utf-8"))
    assert rec["ok"] is True and rec["changed"] == [["trousers", "positions", 1]] and rec["input"]["sha256"] == "a" * 64 and rec["output"]["sha256"] == "b" * 64


def test_a_weights_only_hand_job_in_which_a_hand_vertex_moves_is_refused(world):
    after = snapshot()
    after["objects"][BODY]["weights"][8] = [0, 0.25, 0.75, 0]
    after["objects"][BODY]["verts"][8, 1] += 0.0005
    with pytest.raises(W.InvariantRefused, match="hand_left: positions changed outside the authorized scope"):
        world["run"](WRITER, after, mutable_scope=HAND_WEIGHT_JOB)


def test_a_scope_naming_an_unknown_part_or_data_type_is_refused_before_the_run(world):
    with pytest.raises(writer_gate.GateRefused, match="unknown component"):
        world["run"](WRITER, mutable_scope=[{"component": "hands", "data_types": ["weights"], "rows": "all"}])
    with pytest.raises(writer_gate.GateRefused, match="data_types"):
        world["run"](WRITER, mutable_scope=[{"component": "hand_left", "data_types": ["everything"], "rows": "all"}])
    assert world["launched"] == []


def test_an_input_that_is_not_a_pinned_candidate_and_a_product_without_components_are_not_gated(world):
    other = snapshot()
    other["objects"][BODY]["loop_vert"] = other["objects"][BODY]["loop_vert"][::-1].copy()      # another topology: not a retained assembled candidate of this product
    world["snaps"]["candidate.blend"] = (other, "c" * 64)
    world["run"](WRITER)
    assert len(world["launched"]) == 1
    (world["tmp"] / "avatar-projects/p/coverage.json").write_text(json.dumps({"obligations": []}), "utf-8")
    world["snaps"]["candidate.blend"] = (snapshot(), "a" * 64)
    world["out"].unlink()
    world["run"](WRITER)
    assert len(world["launched"]) == 2


def test_a_job_that_writes_no_blend_makes_no_successor_and_is_not_asked_for_a_scope(world):
    """Found on the real chain (2026-11-05): the FBX export of a repaired blend was refused for having no mutable_scope.  An export reads the candidate and writes an FBX; it cannot change a part."""
    sp = world["tmp"] / "export.spec.json"
    sp.write_text(json.dumps({"product": "p", "blend": str(world["tmp"] / "candidate.blend"), "out_fbx": str(world["tmp"] / "x.fbx"), "report": str(world["tmp"] / "export.json")}), "utf-8")
    BL.run_registered(["blender", "-b", "--python", WRITER, "--", str(sp)], "t", repo_root=world["tmp"])
    assert len(world["launched"]) == 1
    with pytest.raises(writer_gate.GateRefused, match="initial rig"):                                      # the rig stage declares a blend output and is still refused
        world["run"](RIG)


# ---- region records (factory.avatar.region_mechanics): the same preflight protects a candidate's retained REGIONS for every registered Blender writer ----------------
def _region_record(world, text=None):
    import shutil
    from pathlib import Path
    from factory.avatar import region_mechanics as RM
    tmp = world["tmp"]
    (tmp / "contracts/workflow").mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).resolve().parents[3] / RM.CONTRACT, tmp / RM.CONTRACT)
    p = RM.record_path(tmp, "p", "hand-left")
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"schema": RM.SCHEMA, "product_id": "p", "region": "hand-left", "candidate": {"id": "c", "sha256": "a" * 64}, "structure": {"kind": "bone_chain", "human_mechanics": True},
           "subject": {"assets": [{"role": "candidate", "path": "candidate.blend", "sha256": "a" * 64}]},
           "retained": {"components": [{"name": "hand_weights", "kind": "weights", "fingerprint": "w", "component": "hand_left", "data_type": "weights", "rows": {BODY: [8, 9]}}]}}
    p.write_text(text if text is not None else json.dumps(rec), "utf-8")


def test_a_writer_on_a_candidate_with_a_retained_region_must_declare_its_region_change(world):
    _region_record(world)
    with pytest.raises(writer_gate.GateRefused, match="must declare region_change"):
        world["run"](WRITER, mutable_scope=TROUSER_JOB)
    assert world["launched"] == []


def test_a_writer_whose_scope_reaches_a_retained_region_row_never_starts(world):
    _region_record(world)
    with pytest.raises(writer_gate.GateRefused, match="reaches 2 retained row\(s\) of 'hand_weights'"):
        world["run"](WRITER, mutable_scope=HAND_WEIGHT_JOB, region_change=TROUSER_CHANGE)
    assert world["launched"] == []


def test_an_unreadable_region_record_refuses_every_writer_on_that_product(world):
    _region_record(world, text="{ truncated")
    with pytest.raises(writer_gate.GateRefused, match="hand-left.json cannot be read"):
        world["run"](WRITER, mutable_scope=TROUSER_JOB, region_change=TROUSER_CHANGE)
    assert world["launched"] == []


def test_a_declared_region_change_that_leaves_the_retained_region_alone_runs_and_is_still_compared(world):
    _region_record(world)
    after = snapshot()
    after["objects"][GARM]["verts"][0, 0] += 0.001
    after["objects"][GARM]["keys"]["Basis"][0, 0] += 0.001
    world["run"](WRITER, after, mutable_scope=TROUSER_JOB, region_change=TROUSER_CHANGE)
    rec = json.loads((world["tmp"] / "successor.blend.preservation.json").read_text("utf-8"))
    assert rec["ok"] is True and len(world["launched"]) == 1
