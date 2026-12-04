"""AF-A0C acceptance: three finished A/B/C-style candidates audited
CONCURRENTLY by three independent clean-room QA tasks — each audit
rebuilding its candidate twice from pristine checkouts of the audited
COMMIT with the pinned Blender, comparing normalized fingerprints,
running the existing mesh/deformation check batteries plus the pinned
Trimesh layer, and producing the standardized premium review pack —
with zero namespace collisions and canonical byte-identity throughout.

Like the AF-A0B acceptance this runs against a full-fidelity LOCAL
CLONE (committed state only); the QA binaries under test are THIS
checkout's tools/af/ + blender_scripts/qa/, pointed at the clone via
--repo-root. No LB-1D geometry: the candidates build a small
deterministic rigged fixture, which exercises every stage of the QA
pipeline without touching the body lane.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from factory.gitenv import git_env

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BROKER = REPO_ROOT / "tools" / "af" / "broker.py"
QA = REPO_ROOT / "tools" / "af" / "qa.py"

CANDIDATES = {
    "lb1d-fixture-a": ("A", 1.00),
    "lb1d-fixture-b": ("B", 1.10),
    "lb1d-fixture-c": ("C", 0.92),
}
REVIEW_ROOT = "builds/_review/af-a0c-fixture/"
WITNESSES = (
    "blender_scripts/builder/v2/data/production_base/provenance.json",
    "blender_scripts/builder/v2/data/production_base/base_body.json",
    "config/factory.toml",
)
REQUIRED_VIEWS = (
    "front", "front_threequarter", "side", "back",
    "front_silhouette", "side_silhouette",
    "front_wireframe", "threequarter_wireframe",
)

# Deterministic rigged fixture: a pure-array UV sphere (from_pydata,
# never bpy.ops primitives — the ops sphere was MEASURED to emit a
# process-dependent face order, which the replay gate correctly
# refused) with a 2-bone rig and a smooth weight blend — enough
# surface for every QA stage (fingerprint, mesh battery, deformation
# pose, renders) with zero LB-1D geometry.
BUILD_TEMPLATE = '''\
import math

import bpy

SCALE = {scale}
SEGMENTS = 16
RINGS = 8
RADIUS = 0.5

verts = [(0.0, 0.0, RADIUS)]
for i in range(1, RINGS):
    theta = math.pi * i / RINGS
    z = RADIUS * math.cos(theta)
    ring_radius = RADIUS * math.sin(theta)
    for j in range(SEGMENTS):
        phi = 2.0 * math.pi * j / SEGMENTS
        verts.append((ring_radius * math.cos(phi) * SCALE,
                      ring_radius * math.sin(phi) * SCALE, z))
verts.append((0.0, 0.0, -RADIUS))
bottom = len(verts) - 1

def ring(i, j):
    return 1 + (i - 1) * SEGMENTS + (j % SEGMENTS)

faces = []
for j in range(SEGMENTS):
    faces.append((0, ring(1, j), ring(1, j + 1)))
for i in range(1, RINGS - 1):
    for j in range(SEGMENTS):
        faces.append((ring(i, j), ring(i + 1, j),
                      ring(i + 1, j + 1), ring(i, j + 1)))
for j in range(SEGMENTS):
    faces.append((bottom, ring(RINGS - 1, j + 1), ring(RINGS - 1, j)))

for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)

mesh_data = bpy.data.meshes.new("QAFixtureMesh")
mesh_data.from_pydata(verts, [], faces)
mesh_data.update()
mesh_obj = bpy.data.objects.new("QAFixture", mesh_data)
bpy.context.collection.objects.link(mesh_obj)
bpy.context.view_layer.objects.active = mesh_obj

arm_data = bpy.data.armatures.new("QARigData")
arm_obj = bpy.data.objects.new("QARig", arm_data)
bpy.context.collection.objects.link(arm_obj)
bpy.context.view_layer.objects.active = arm_obj
bpy.ops.object.mode_set(mode="EDIT")
root = arm_data.edit_bones.new("Root")
root.head, root.tail = (0.0, 0.0, -0.5), (0.0, 0.0, 0.0)
upper = arm_data.edit_bones.new("Upper")
upper.head, upper.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 0.5)
upper.parent = root
upper.use_connect = True
bpy.ops.object.mode_set(mode="OBJECT")

root_group = mesh_obj.vertex_groups.new(name="Root")
upper_group = mesh_obj.vertex_groups.new(name="Upper")
for vert in mesh_obj.data.vertices:
    blend = min(max(vert.co.z + 0.5, 0.0), 1.0)
    if blend < 1.0:
        root_group.add([vert.index], 1.0 - blend, "REPLACE")
    if blend > 0.0:
        upper_group.add([vert.index], blend, "REPLACE")

mesh_obj.parent = arm_obj
modifier = mesh_obj.modifiers.new("Armature", "ARMATURE")
modifier.object = arm_obj
'''


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(repo: Path, *args: str,
         cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(cwd or repo),
                           "-c", "user.name=af-test",
                           "-c", "user.email=af@test", *args],
                          capture_output=True, text=True, timeout=300,
                          env=git_env())


def broker_cli(clone: Path, *args: str,
               timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(BROKER), "--repo-root", str(clone), *args],
        capture_output=True, text=True, timeout=timeout)


def qa_cli(clone: Path, *args: str,
           timeout: int = 1800) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(QA), "--repo-root", str(clone), *args],
        capture_output=True, text=True, timeout=timeout)


def qa_popen(clone: Path, *args: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, str(QA), "--repo-root", str(clone), *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


@pytest.fixture(scope="module")
def clone(tmp_path_factory):
    root = tmp_path_factory.mktemp("af-a0c") / "clone"
    proc = _git(REPO_ROOT, "clone", "--local", "--quiet",
                str(REPO_ROOT), str(root))
    assert proc.returncode == 0, proc.stderr
    return root


def write_manifest(clone: Path, m: dict) -> None:
    tasks = clone / "agents" / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    (tasks / f"{m['task_id']}.json").write_text(
        json.dumps(m, indent=2) + "\n", encoding="utf-8")


def candidate_manifest(clone: Path, task_id: str, letter: str,
                       base: str) -> dict:
    ns = f"{REVIEW_ROOT}{letter}/"
    return {
        "schema_version": "af-task-0.1.0",
        "task_id": task_id,
        "milestone": "AF-A0C",
        "role": "candidate-worker",
        "status": "assigned",
        "base_sha": base,
        "branch": f"agents/{task_id}",
        "worktree_path": f"worktrees/{task_id}",
        "owned_paths": [ns, f"agents/candidates/{task_id}/"],
        "forbidden_paths": [f"{REVIEW_ROOT}compare/"],
        "input_artifact_hashes": {
            WITNESSES[0]: _sha256(clone / WITNESSES[0]),
        },
        "output_namespace": ns,
        "required_outputs": [f"{ns}result.json"],
        "required_tests": [],
        "canonical_write": False,
        "completion_commit": None,
        "created_resources": [],
        "qa_status": "pending",
        "integration_status": "pending",
        "notes": "AF-A0C acceptance fixture candidate (no LB-1D "
                 "geometry).",
    }


def qa_manifest(clone: Path, qa_id: str, letter: str, base: str) -> dict:
    ns = f"{REVIEW_ROOT}qa/{letter}/"
    return {
        "schema_version": "af-task-0.1.0",
        "task_id": qa_id,
        "milestone": "AF-A0C",
        "role": "qa-auditor",
        "status": "assigned",
        "base_sha": base,
        "branch": f"agents/{qa_id}",
        "worktree_path": f"worktrees/{qa_id}",
        "owned_paths": [ns],
        "forbidden_paths": [],
        "input_artifact_hashes": {},
        "output_namespace": ns,
        "required_outputs": [f"{ns}audit.json"],
        "required_tests": [],
        "canonical_write": False,
        "completion_commit": None,
        "created_resources": [],
        "qa_status": "pending",
        "integration_status": "pending",
        "notes": "AF-A0C acceptance clean-room audit task.",
    }


def recipe_doc(task_id: str) -> dict:
    return {
        "recipe_version": "af-qa-recipe-0.1.0",
        "task_id": task_id,
        "build": {"kind": "blender",
                  "script": f"agents/candidates/{task_id}/build.py",
                  "args": []},
        "mesh_object": "QAFixture",
        "armature_object": "QARig",
        "poses": [
            {"name": "bend",
             "rotations": [["Upper", [1.0, 0.0, 0.0], 30.0]]},
        ],
        "checks": {"expected_boundary_edges": 0,
                   "expect_watertight": True},
    }


def finish_candidate(clone: Path, task_id: str, letter: str,
                     scale: float) -> str:
    proc = broker_cli(clone, "prepare", task_id)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    worktree = clone / "worktrees" / task_id
    src = worktree / "agents" / "candidates" / task_id
    src.mkdir(parents=True)
    (src / "qa.recipe.json").write_text(
        json.dumps(recipe_doc(task_id), indent=2) + "\n", encoding="utf-8")
    (src / "build.py").write_text(BUILD_TEMPLATE.format(scale=scale),
                                  encoding="utf-8")
    assert _git(clone, "add", "-A", cwd=worktree).returncode == 0
    assert _git(clone, "commit", "-q", "-m",
                f"{task_id}: fixture candidate {letter}",
                cwd=worktree).returncode == 0
    ns = clone / REVIEW_ROOT / letter
    ns.mkdir(parents=True, exist_ok=True)
    (ns / "result.json").write_text(
        json.dumps({"candidate": letter, "scale": scale}) + "\n",
        encoding="utf-8")
    proc = broker_cli(clone, "finish", task_id)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return _git(clone, "rev-parse",
                f"refs/heads/agents/{task_id}").stdout.strip()


@pytest.mark.blender
def test_three_concurrent_clean_room_audits(clone):
    base = _git(clone, "rev-parse", "HEAD").stdout.strip()
    witness_before = {w: _sha256(clone / w) for w in WITNESSES}

    for task_id, (letter, scale) in CANDIDATES.items():
        write_manifest(clone, candidate_manifest(clone, task_id, letter,
                                                 base))
    commits = {}
    for task_id, (letter, scale) in CANDIDATES.items():
        commits[task_id] = finish_candidate(clone, task_id, letter, scale)
    assert len(set(commits.values())) == 3  # three distinct candidates

    for task_id, (letter, _scale) in CANDIDATES.items():
        write_manifest(clone, qa_manifest(clone, f"qa-{task_id}", letter,
                                          base))

    # a colliding 4th audit manifest is refused before any mutation
    rogue = qa_manifest(clone, "qa-rogue", "A", base)
    write_manifest(clone, rogue)
    proc = qa_cli(clone, "audit", "qa-rogue",
                  "--candidate", "lb1d-fixture-a", timeout=300)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "REFUSED" in proc.stderr
    assert not (clone / REVIEW_ROOT / "qa" / "A" / "qa.state.json"
                ).exists()
    (clone / "agents/tasks/qa-rogue.json").unlink()

    # ---- three audits, concurrently ----------------------------------
    procs = {}
    for task_id in CANDIDATES:
        procs[task_id] = qa_popen(clone, "audit", f"qa-{task_id}",
                                  "--candidate", task_id)
        # Stagger the git-worktree claims, but stay well inside the audit's
        # own runtime: the overlap assertion below needs the LAST launch
        # (2 x this sleep) to land before the FIRST audit ends. At 3s the
        # third launch fell at T+6s against a 5s audit, so the check could
        # never pass -- it failed on the stagger, not on the concurrency.
        time.sleep(1)
    for task_id, proc in procs.items():
        out, err = proc.communicate(timeout=1800)
        assert proc.returncode == 0, f"{task_id}:\n{out}\n{err}"
        assert "ELIGIBLE_FOR_VISUAL_GATE" in out

    audits = {}
    for task_id, (letter, _scale) in CANDIDATES.items():
        doc = json.loads((clone / REVIEW_ROOT / "qa" / letter
                          / "audit.json").read_text(encoding="utf-8"))
        audits[task_id] = doc
        assert doc["verdict"] == "ELIGIBLE_FOR_VISUAL_GATE"
        assert doc["base_sha"] == base
        assert doc["candidate_sha"] == commits[task_id]
        statuses = {c["check"]: c["status"] for c in doc["checks"]}
        assert set(statuses.values()) == {"pass"}, statuses

        # two-build determinism: normalized fingerprints equal
        fps = doc["rebuild_fingerprints"]
        assert fps["rebuild1"] == fps["rebuild2"] and fps["rebuild1"]

        # pinned toolchain recorded in provenance
        assert doc["versions"]["blender"].startswith("4.5.12")
        assert doc["versions"]["trimesh_numpy"]["rebuild1"]["trimesh"] \
            == "4.12.2"
        assert doc["versions"]["trimesh_numpy"]["rebuild1"]["numpy"] \
            == "2.2.6"

        # the premium review pack is complete: 8 standard views + the
        # deformation-pose evidence the fixture supports
        pack = json.loads(
            (clone / REVIEW_ROOT / "qa" / letter / "review"
             / "review-pack.json").read_text(encoding="utf-8"))
        for view in REQUIRED_VIEWS + ("pose_bend",):
            assert view in pack["views"], view
            png = clone / REVIEW_ROOT / "qa" / letter / "review" \
                / pack["views"][view]["file"]
            assert png.is_file() and png.stat().st_size > 0, view
        assert len(doc["outputs"]["render_paths"]) \
            == len(REQUIRED_VIEWS) + 1

        # the existing check batteries ran in both rebuilds
        battery = next(c["detail"] for c in doc["checks"]
                       if c["check"] == "blender_checks")
        for r in ("rebuild1", "rebuild2"):
            assert battery[r]["mesh_checks"] >= 9
            assert battery[r]["pose_checks"] == 1
            assert battery[r]["failed"] == []

    # distinct candidates produced distinct fingerprints (the audits
    # did not cross-contaminate)
    digests = {audits[t]["rebuild_fingerprints"]["rebuild1"]
               for t in CANDIDATES}
    assert len(digests) == 3

    # concurrency: all three audits were in flight simultaneously
    starts = [audits[t]["started_utc"] for t in CANDIDATES]
    ends = [audits[t]["finished_utc"] for t in CANDIDATES]
    assert max(starts) < min(ends), (starts, ends)

    # canonical identity + isolation: witnesses byte-identical, main
    # checkout untouched (untracked manifests only)
    assert {w: _sha256(clone / w) for w in WITNESSES} == witness_before
    porcelain = _git(clone, "status", "--porcelain").stdout.splitlines()
    assert all(line.startswith("??") for line in porcelain), porcelain

    # teardown: each audit cleans only its own checkouts; evidence and
    # review packs survive
    for task_id, (letter, _scale) in CANDIDATES.items():
        proc = qa_cli(clone, "cleanup", f"qa-{task_id}", timeout=300)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        qa_ns = clone / REVIEW_ROOT / "qa" / letter
        assert not (qa_ns / "rebuild1" / "checkout").exists()
        assert (qa_ns / "audit.json").is_file()
        assert (qa_ns / "review" / "review-pack.json").is_file()
    for task_id in CANDIDATES:
        assert broker_cli(clone, "cleanup", task_id).returncode == 0
    assert {w: _sha256(clone / w) for w in WITNESSES} == witness_before
