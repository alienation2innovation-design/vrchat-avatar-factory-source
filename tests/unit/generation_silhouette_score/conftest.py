"""Shared inputs for the lane D tests.

Everything here comes from TRACKED code and TRACKED assets: the
committed AF-RC1G masks and cameras, the procedurally-built head, and
`tests/fixtures/afgen/fixture_head.glb`. No test in this directory
reads `builds/`, needs a GPU, needs torch, needs weights, or needs
Blender. Lane D reaches done without lane A, and these tests are where
that is enforced rather than promised.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "blender_scripts" / "authoring")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FIXTURE = REPO_ROOT / "tests" / "fixtures" / "afgen" / "fixture_head.glb"

#: Recorded in `tests/fixtures/afgen/fixture_head.json`. A test that
#: silently starts measuring a DIFFERENT fixture proves nothing.
FIXTURE_SHA256 = ("51678d017b7d893d072d08798053032d1"
                  "2d96fdd4007b30ed84340b02c665e28")

#: The fixture is authored ALREADY in the factory world frame
#: ("+Z up, -Y front"), so it must be read RAW. Reading it BLENDER
#: applies the glTF +Y-up conversion a second time and `normalize`
#: then correctly refuses the operator-stated axes as conflicting with
#: what it measures. Real provider output IS Y-up and does need
#: BLENDER. The distinction is recorded here because getting it
#: backwards produces a plausible-looking wrong answer.
FIXTURE_AXIS_CONVENTION = "RAW"


@pytest.fixture(scope="session")
def camera_data():
    from factory.rc1g import posecamera
    return posecamera.load_pose_cameras()


@pytest.fixture(scope="session")
def procedural():
    from factory.generation import silhouette_score as ss
    return ss.procedural_baseline()


@pytest.fixture(scope="session")
def fixture_mesh():
    from factory.generation import silhouette_score as ss
    return ss.load_mesh(FIXTURE, label="FIXTURE",
                        axis_convention=FIXTURE_AXIS_CONVENTION,
                        stated_front="-Y", stated_up="+Z")
