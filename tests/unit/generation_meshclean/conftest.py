"""Shared meshes for the lane C tests.

Everything here is built from the TRACKED fixture, or synthesised in
memory. No test in this directory reads `builds/`, needs a GPU, or
needs Blender: the lane must reach done against the fixture alone.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "afgen" / "fixture_head.glb"

# `meshclean` puts `blender_scripts/authoring` on the path as a side
# effect of importing; doing it here too means a test file that imports
# the importer FIRST does not depend on that ordering.
import sys  # noqa: E402
for _p in (str(REPO_ROOT), str(REPO_ROOT / "blender_scripts" / "authoring")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

#: Recorded in `tests/fixtures/afgen/fixture_head.json`. A test that
#: silently starts measuring a DIFFERENT fixture is a test that proves
#: nothing, so the identity is pinned here.
FIXTURE_SHA256 = ("51678d017b7d893d072d08798053032d1"
                  "2d96fdd4007b30ed84340b02c665e28")
FIXTURE_VERTICES = 684
FIXTURE_FACES = 1352
FIXTURE_COMPONENTS = 4

#: The fixture's ear plates are 12 mm thick by construction
#: (`deliberate_properties` gives the ears as 86 mm and 68 mm long on a
#: 0.012 m plate). The wall-thickness measure must recover that.
FIXTURE_EAR_PLATE_M = 0.012


@pytest.fixture(scope="session")
def fixture_path() -> Path:
    assert FIXTURE.exists(), f"tracked fixture missing: {FIXTURE}"
    return FIXTURE


@pytest.fixture(scope="session")
def fixture_mesh(fixture_path):
    import afgen_candidate_render as acr
    return acr.load_candidate(fixture_path)


@pytest.fixture
def fixture_verts_faces(fixture_mesh):
    return (np.array(fixture_mesh["verts"], dtype=np.float64),
            np.array(fixture_mesh["faces"], dtype=np.int64))


def unit_box(centre, size) -> tuple:
    """A closed axis-aligned box: 8 verts, 12 triangles, coherent."""
    centre = np.asarray(centre, dtype=np.float64)
    size = np.asarray(size, dtype=np.float64)
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1)
                      for z in (-1, 1)], dtype=np.float64)
    verts = centre + 0.5 * size * signs
    faces = np.array([
        [0, 1, 3], [0, 3, 2],      # x-
        [4, 6, 7], [4, 7, 5],      # x+
        [0, 4, 5], [0, 5, 1],      # y-
        [2, 3, 7], [2, 7, 6],      # y+
        [0, 2, 6], [0, 6, 4],      # z-
        [1, 5, 7], [1, 7, 3],      # z+
    ], dtype=np.int64)
    return verts, faces


def join(*meshes) -> tuple:
    """Concatenate meshes, offsetting indices. Shares no vertex."""
    verts_parts, faces_parts, base = [], [], 0
    for verts, faces in meshes:
        verts_parts.append(np.asarray(verts, dtype=np.float64))
        faces_parts.append(np.asarray(faces, dtype=np.int64) + base)
        base += len(verts)
    return (np.concatenate(verts_parts, axis=0),
            np.concatenate(faces_parts, axis=0))
