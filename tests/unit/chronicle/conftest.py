"""Shared fixture: a private git repository carrying the REAL contracts
that product resolution and iteration authority read -- identity,
lessons overlay, the Lord Z final-target reference -- and the schemas.
Nothing a test does here touches this checkout's chronicles or builds/.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

AUTHORITY_TREES = ("contracts/identity", "contracts/lessons",
                   "contracts/reference", "schema")


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True,
                   capture_output=True)


def make_authority_repo(root: Path) -> Path:
    for rel in AUTHORITY_TREES:
        shutil.copytree(REPO / rel, root / rel)
    (root / ".gitignore").write_text("builds/\n", encoding="utf-8")
    git(root, "init", "-q")
    git(root, "config", "user.email", "t@t")
    git(root, "config", "user.name", "t")
    git(root, "config", "core.autocrlf", "false")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    return root


@pytest.fixture
def authority_repo(tmp_path):
    return make_authority_repo(tmp_path / "repo")


import hashlib  # noqa: E402
import json  # noqa: E402

D45 = "d45eec0c6493f864aa63cb0468d119d2f6cb4f42f1e491674f440e811696ef19"


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _git(repo, *args):
    git(repo, *args)


def write_read_only_package(root: Path, actions) -> Path:
    """A minimal Lord Z package registering `actions` as READ_ONLY writers,
    for tests that grant the lesson gates by stub (they have their own
    tests) but drive a REAL job builder -- which stamps the package's work
    into the job and needs a package to stamp from. No git, no sources."""
    doc = {"schema": "af-avatar-project/1", "product_id": "lord-z",
           "aliases": ["lord-zyvrax", "lord-beeruz"], "sources": [],
           "targets": [], "candidates": {"parent": D45, "refused": [], "rollback": []},
           "writers": {a: {"region": "whole-character", "derivation": "READ_ONLY",
                           "status": "READ_ONLY"} for a in actions},
           "open_defects": []}
    path = Path(root) / "avatar-projects" / "lord-z" / "PROJECT.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def fixture_acceptance():
    """The acceptance every fixture geometry writer binds: the Lead's real
    meaning and thresholds, with a small face-interior sample floor so a
    test proof stays a few hundred numbers."""
    from tests.unit.qa.proof_fixture import ACCEPTANCE
    return json.loads(json.dumps(ACCEPTANCE))


def make_lord_z_package(root: Path, *, transfer_status="SCHEDULABLE", separate_status="SCHEDULABLE"):
    """A Lord Z package in the OLD world: both cuff routes schedulable, so the
    test proves the ACTION binding, not the REFUSED status."""
    acc = fixture_acceptance()
    src = root / "sources" / "arm-source.blend"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"arm source")
    master = root / "sources" / "master.blend"
    master.write_bytes(b"master")
    other = root / "sources" / "other.blend"
    other.write_bytes(b"another source")
    doc = {
        "schema": "af-avatar-project/1", "product_id": "lord-z",
        "aliases": ["lord-beeruz", "lord-zyvrax"],
        "sources": [
            {"id": "arm", "kind": "3d", "provider": "fixture", "path": "sources/arm-source.blend",
             "sha256": _sha(b"arm source"), "authority": "fixture",
             "applicable_regions": ["forearms-wrists"],
             "objects": {"MeshyCuff_Left": {"faces": 1}, "MeshyCuff_Right": {"faces": 1}}},
            {"id": "master", "kind": "3d", "provider": "fixture", "path": "sources/master.blend",
             "sha256": _sha(b"master"), "authority": "fixture", "applicable_regions": ["whole-character"],
             "objects": {"Mesh_0": {}}},
            {"id": "other", "kind": "3d", "provider": "fixture", "path": "sources/other.blend",
             "sha256": _sha(b"another source"), "authority": "fixture",
             "applicable_regions": ["upper-arms-elbows"], "objects": {"Band": {}}},
        ],
        "targets": [], "candidates": {"parent": D45, "refused": [], "rollback": []},
        "writers": {
            "meshy-cuff-transfer": {"region": "forearms-wrists", "derivation": "SOURCE_SURFACE_TRANSFER",
                                    "status": transfer_status, "source_ids": ["arm"],
                                    "objects": ["MeshyCuff_Left", "MeshyCuff_Right"],
                                    "appearance_source_ids": ["master"], "why": "fixture",
                                    "acceptance": acc},
            "wrist-separate-cuff": {"region": "forearms-wrists", "derivation": "SOURCE_SURFACE_TRANSFER",
                                    "status": separate_status, "source_ids": ["arm"],
                                    "objects": ["MeshyCuff_Left", "MeshyCuff_Right"],
                                    "appearance_source_ids": ["master"], "why": "fixture",
                                    "acceptance": acc},
            "cuff-source-pilot": {"region": "forearms-wrists", "derivation": "SOURCE_SURFACE_RETOPOLOGY",
                                  "status": "SCHEDULABLE", "source_ids": ["arm"],
                                  "objects": ["MeshyCuff_Left", "MeshyCuff_Right"],
                                  "appearance_source_ids": ["master"], "acceptance": acc},
            "band-writer": {"region": "upper-arms-elbows", "derivation": "SOURCE_SURFACE_TRANSFER",
                            "status": "SCHEDULABLE", "source_ids": ["other"], "objects": ["Band"],
                            "acceptance": acc},
            "pose-crossing-audit": {"region": "whole-character", "derivation": "READ_ONLY",
                                    "status": "READ_ONLY"},
            "forearm-connector": {"region": "whole-character", "derivation": "READ_ONLY",
                                  "status": "READ_ONLY"},
            "fixture-read": {"region": "whole-character", "derivation": "READ_ONLY",
                             "status": "READ_ONLY"},
        },
        "open_defects": [],
    }
    path = root / "avatar-projects" / "lord-z" / "PROJECT.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "package")
    return doc


def carry_recipes(root: Path) -> None:
    """The REAL recipes + recipe-coverage contract, with every executable/evidence file they cite."""
    import json
    for rel in ("contracts/recipes", "contracts/coverage"):
        shutil.copytree(REPO / rel, root / rel, dirs_exist_ok=True)
    for rp in (REPO / "contracts/recipes").glob("*.json"):
        doc = json.loads(rp.read_text("utf-8"))
        paths = [(s.get("executable") or {}).get("path") for s in doc.get("steps", [])]
        paths += [f.get("evidence") for f in doc.get("known_failures", [])]
        paths += [v.get("evidence") for v in doc.get("verdicts", [])]
        for s in doc.get("steps", []):
            paths += [p.get("evidence") for p in s.get("parameters", [])]
        for ev in paths:
            rel = ev if isinstance(ev, str) else (ev or {}).get("path")
            if rel and not rel.startswith("builds/") and (REPO / rel).is_file():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(REPO / rel, root / rel)


@pytest.fixture
def real_recipe_repo(authority_repo):
    carry_recipes(authority_repo)
    git(authority_repo, "add", "-A")
    git(authority_repo, "commit", "-q", "-m", "recipes")
    return authority_repo
