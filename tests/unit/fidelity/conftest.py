"""Repository fixtures for the E0 quarantine tests.

WHY THESE BUILD A REPOSITORY RATHER THAN PASSING A DICT. The whole point
of the repair is that a lane's E0 obligation is derived from the
COMMITTED manifest and not from anything the lane wrote. A test that
handed the classifier a manifest dict would be testing the opposite
claim -- it would prove the classifier reads whatever it is given, which
is what the defect looked like.

So every fixture here puts the manifest where production reads it from,
under `agents/tasks/`, beside a real `contracts/legacy/` cutoff. The
lane's own documents are the FROZEN chains, copied in unmodified.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.unit.fidelity import e0fixtures

REPO = Path(__file__).resolve().parents[3]

TASK_V1 = e0fixtures.TASK_V1
TASK_V2 = e0fixtures.TASK_V2
NS_V1 = e0fixtures.NS_V1
NS_V2 = e0fixtures.NS_V2
ARTEFACT = "the artefact\n"

BASE_COMMIT = "2be8e37fdb1bb6d7edb38c2618f555fae8ea0ae1"


# --------------------------------------------------------------------
# the frozen records, as plain fixtures
# --------------------------------------------------------------------

@pytest.fixture
def MANIFEST_V1() -> dict:
    return e0fixtures.manifest_v1()


@pytest.fixture
def MANIFEST_V2() -> dict:
    return e0fixtures.manifest_v2()


@pytest.fixture
def v1_chain() -> tuple:
    return e0fixtures.v1_chain()


@pytest.fixture
def v2_chain() -> tuple:
    return e0fixtures.v2_chain()


# --------------------------------------------------------------------
# repository shapes
# --------------------------------------------------------------------

def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True),
                    encoding="utf-8", newline="\n")


def install_manifest(root: Path, manifest: dict) -> Path:
    """Put a manifest where production reads it from."""
    path = root / "agents" / "tasks" / ("%s.json" % manifest["task_id"])
    _write_json(path, manifest)
    return path


def write_cutoff(root: Path, task_ids) -> None:
    """A cutoff naming exactly `task_ids`, hashed from what is on disk."""
    tasks = {}
    for task_id in task_ids:
        path = root / "agents" / "tasks" / ("%s.json" % task_id)
        tasks[task_id] = {
            "manifest_path": "agents/tasks/%s.json" % task_id,
            "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    _write_json(root / "contracts" / "legacy" / "tranche-1-cutoff.json",
                {"schema": "af-legacy-cutoff/1", "base_commit": BASE_COMMIT,
                 "task_count": len(tasks), "tasks": tasks})


def publish_chain(root: Path, namespace: str, chain: tuple) -> Path:
    """Write a lane's own documents into its namespace, unmodified."""
    certificate, receipt, result, anchor = chain
    ns = root / namespace
    ns.mkdir(parents=True, exist_ok=True)
    _write_json(ns / "result.json", result)
    _write_json(ns / "receipt.json", receipt)
    _write_json(ns / "certificate.json", certificate)
    _write_json(ns / "task.state.json",
                {"status": "finished", "expected_receipt_digest": anchor})
    (ns / "thing.txt").write_text(ARTEFACT, encoding="utf-8", newline="\n")
    return ns


@pytest.fixture
def legacy_repo(tmp_path: Path) -> Path:
    """A 0.1.0 lane that IS in the frozen cutoff."""
    root = tmp_path / "repo"
    install_manifest(root, e0fixtures.manifest_v1())
    write_cutoff(root, [TASK_V1])
    return root


@pytest.fixture
def unbound_legacy_repo(tmp_path: Path) -> Path:
    """A 0.1.0 lane that is NOT in the cutoff: written after the fact.

    This is the downgrade path. Declaring the pre-E0 schema version in a
    new manifest must not buy the pre-E0 reading.
    """
    root = tmp_path / "repo"
    install_manifest(root, e0fixtures.manifest_v1())
    write_cutoff(root, [])
    return root


@pytest.fixture
def e0_repo(tmp_path: Path) -> Path:
    """A 0.2.0 lane. Nothing is in the cutoff, because 0.2.0 postdates it."""
    root = tmp_path / "repo"
    install_manifest(root, e0fixtures.manifest_v2())
    write_cutoff(root, [])
    return root


@pytest.fixture
def mixed_repo(tmp_path: Path) -> Path:
    """A 0.2.0 manifest whose lane filed a /1 result: relabelled."""
    root = tmp_path / "repo"
    install_manifest(root, e0fixtures.manifest_v2())
    write_cutoff(root, [])
    publish_chain(root, NS_V2, e0fixtures.v1_chain())
    return root


@pytest.fixture
def repo_with_v2_result(e0_repo: Path) -> Path:
    publish_chain(e0_repo, NS_V2, e0fixtures.v2_chain())
    return e0_repo


@pytest.fixture
def repo_with_v1_result(legacy_repo: Path) -> Path:
    publish_chain(legacy_repo, NS_V1, e0fixtures.v1_chain())
    return legacy_repo


@pytest.fixture
def repo_with_unbound_v1_result(unbound_legacy_repo: Path) -> Path:
    publish_chain(unbound_legacy_repo, NS_V1, e0fixtures.v1_chain())
    return unbound_legacy_repo


# --------------------------------------------------------------------
# a real git repository, for the broker and wave seams
# --------------------------------------------------------------------

def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=str(root), check=True,
                          capture_output=True, text=True).stdout.strip()


def _git_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir(parents=True, exist_ok=True)
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "lane@example.invalid")
    git(root, "config", "user.name", "Synthetic Lane")
    git(root, "config", "commit.gpgsign", "false")
    (root / ".gitignore").write_text("builds/\nruntime/\nworktrees/\n",
                                     encoding="utf-8", newline="\n")
    (root / "AGENTS.md").write_text("protocol\n", encoding="utf-8",
                                    newline="\n")
    (root / "README.md").write_text("synthetic\n", encoding="utf-8",
                                    newline="\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "base")
    return root


def _install_and_rebase(root: Path, manifest: dict) -> dict:
    """Commit the manifest, then point base_sha at the commit holding it.

    The FROZEN base_sha belongs to the generator's world and means
    nothing here, so it is replaced rather than reused: a base_sha naming
    a commit this repository has never heard of would make every later
    failure ambiguous.
    """
    manifest = dict(manifest)
    manifest["base_sha"] = git(root, "rev-parse", "HEAD")
    install_manifest(root, manifest)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "manifest %s" % manifest["task_id"])
    manifest["base_sha"] = git(root, "rev-parse", "HEAD")
    install_manifest(root, manifest)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "rebase %s" % manifest["task_id"])
    return manifest


@pytest.fixture
def e0_git_repo(tmp_path: Path) -> Path:
    """A real git repository holding the committed 0.2.0 manifest."""
    root = _git_repo(tmp_path)
    _install_and_rebase(root, e0fixtures.manifest_v2())
    write_cutoff(root, [])
    git(root, "add", "-A")
    git(root, "commit", "-qm", "cutoff")
    return root


@pytest.fixture
def legacy_git_repo(tmp_path: Path) -> Path:
    """A real git repository holding the committed 0.1.0 manifest."""
    root = _git_repo(tmp_path)
    _install_and_rebase(root, e0fixtures.manifest_v1())
    write_cutoff(root, [TASK_V1])
    git(root, "add", "-A")
    git(root, "commit", "-qm", "cutoff")
    return root


@pytest.fixture
def e0_repo_prepared(e0_git_repo: Path) -> Path:
    """A 0.2.0 lane that is OTHERWISE FULLY LAUNCHABLE.

    Registered worktree, branch, prepared broker state whose
    manifest_sha256 matches the committed manifest, and the lane's own
    documents present. E0 must therefore be the ONLY reason anything
    refuses -- a test that passed because the brief or the worktree was
    missing would be a false positive dressed as a working guard.
    """
    manifest_path = e0_git_repo / "agents" / "tasks" / ("%s.json" % TASK_V2)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    git(e0_git_repo, "worktree", "add", "-q", "-b", manifest["branch"],
        manifest["worktree_path"], manifest["base_sha"])
    worktree = e0_git_repo / manifest["worktree_path"]
    publish_chain(worktree, NS_V2, e0fixtures.v2_chain())

    _write_json(e0_git_repo / NS_V2 / "task.state.json", {
        "state_version": "af-broker-0.1.0",
        "task_id": TASK_V2,
        "manifest_path": "agents/tasks/%s.json" % TASK_V2,
        "manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()).hexdigest(),
        "base_sha": manifest["base_sha"],
        "status": "prepared",
        "lifecycle": [], "jobs": [], "sightings": [],
        "completion": {},
        # EXACTLY WHAT `prepare` WOULD HAVE RECORDED. cleanup only
        # removes resources this task's own state claims, so a fixture
        # with an empty list makes cleanup a no-op that still returns
        # successfully -- and a test asserting the worktree survives
        # cleanup would then be asserting nothing at all.
        "resources": [
            {"type": "output_namespace", "path": NS_V2,
             "created_utc": "2026-09-10T00:00:00Z"},
            {"type": "worktree", "path": manifest["worktree_path"],
             "created_utc": "2026-09-10T00:00:00Z"},
            {"type": "branch", "name": manifest["branch"],
             "created_utc": "2026-09-10T00:00:00Z"},
        ],
    })
    return e0_git_repo


class V2Lane:
    """A prepared 0.2.0 lane, addressable by its parts.

    Bundled rather than passed as six fixtures because every evidence
    test needs the same six things and a test that assembled them itself
    would be asserting against its own assembly.
    """

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self.task_id = TASK_V2
        self.namespace = NS_V2
        self.manifest = json.loads(
            (repo / "agents" / "tasks" / ("%s.json" % TASK_V2))
            .read_text(encoding="utf-8"))
        (self.certificate, self.receipt,
         self.result, self.anchor) = e0fixtures.v2_chain()
        self.worktree = repo / self.manifest["worktree_path"]
        self.source = self.worktree / NS_V2


@pytest.fixture
def v2_lane(e0_repo_prepared: Path) -> "V2Lane":
    return V2Lane(e0_repo_prepared)
