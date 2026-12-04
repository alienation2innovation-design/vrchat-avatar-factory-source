"""Synthetic heads whose zones are known before the code runs.

`derive_zones` reads VERTEX POSITIONS and component labels; it never
needs faces, because a silhouette profile is a property of a point set.
That is why the heads below are point clouds: they let a test state
"the snout protrudes 60 mm and the ears start at z = 1.72" as a
construction rather than as a measurement of something opaque, so a
failing assertion points at the zone rule and not at a mesh.

Coordinates are already in the head WORLD frame:
    up = +z,  front = -y,  lateral = x,  +X = CHARACTER LEFT.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "afgen" / "fixture_head.glb"

for _p in (str(REPO_ROOT),
           str(REPO_ROOT / "blender_scripts" / "authoring")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

#: Pinned exactly as the meshclean suite pins it: a test that silently
#: starts measuring a DIFFERENT fixture proves nothing.
FIXTURE_SHA256 = ("51678d017b7d893d072d08798053032d1"
                  "2d96fdd4007b30ed84340b02c665e28")

#: The procedural head datum this project places every candidate
#: against, so the synthetic heads sit where a real one would.
NECK_Z = 1.450455
CROWN_Z = 1.911609
HEAD_H = CROWN_Z - NECK_Z


#: Sample spacing for the synthetic parts. It must be FINER than one
#: profile slice (a 461 mm head over 48 slices is 9.6 mm) or a part
#: leaves gaps between slices and the run-detection reads them as the
#: end of the feature. 3 mm is comfortably under that.
SAMPLE_SPACING = 0.003


def box_points(centre, size, spacing: float = SAMPLE_SPACING
               ) -> np.ndarray:
    """Points on the SURFACE of a box, at roughly `spacing` apart.

    A surface, not a filled lattice: a mesh is a surface, the profiles
    only ever read extremes, and a filled 300 mm cube at 3 mm would be
    a million points for no extra evidence.
    """
    centre = np.asarray(centre, dtype=np.float64)
    size = np.asarray(size, dtype=np.float64)
    counts = [max(3, int(round(float(s) / spacing)) + 1) for s in size]
    axes = [np.linspace(-0.5, 0.5, n) * s
            for n, s in zip(counts, size)]
    faces = []
    for axis in range(3):
        others = [i for i in range(3) if i != axis]
        grid = np.stack(np.meshgrid(axes[others[0]], axes[others[1]],
                                    indexing="ij"), axis=-1)
        flat = grid.reshape(-1, 2)
        for end in (0, -1):
            points = np.zeros((len(flat), 3), dtype=np.float64)
            points[:, others[0]] = flat[:, 0]
            points[:, others[1]] = flat[:, 1]
            points[:, axis] = axes[axis][end]
            faces.append(points)
    return np.concatenate(faces, axis=0) + centre


def sphere_points(centre, radius, rings: int = 24) -> np.ndarray:
    centre = np.asarray(centre, dtype=np.float64)
    theta = np.linspace(0.0, np.pi, rings)
    phi = np.linspace(0.0, 2 * np.pi, 2 * rings, endpoint=False)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    points = np.stack([np.sin(t) * np.cos(p),
                       np.sin(t) * np.sin(p),
                       np.cos(t)], axis=-1).reshape(-1, 3)
    return centre + radius * points


def synthetic_head(*, snout: bool = True, ears: str = "both",
                   neck: str = "flat") -> tuple:
    """A head built out of stated parts, as ONE component.

    Returns `(points, labels)`. `labels` is all zeros: everything here
    belongs to the bulk, so a test that adds a fragment can prove the
    fragment changed nothing.

    Geometry, all stated:
        cranium   x +/-0.150   y +/-0.130   z 1.560 .. 1.860
        neck stub x +/-0.070   y +/-0.070   z 1.450 .. 1.565  (flat cut)
        snout     x +/-0.050   y -0.250 .. -0.110   z 1.540 .. 1.640
        ear       x  0.190 .. 0.250   z 1.700 .. 1.912

    `neck` is `"flat"` (a sawn stub), `"taper"` (a shrinking stack) or
    `"none"`. With `neck="none"` and `ears="none"` the cranium's sides
    run straight from the mesh floor to its crown, which is the case a
    lateral-flare rule must refuse rather than name.
    """
    parts = [box_points((0.0, 0.0, 1.71), (0.30, 0.26, 0.30))]
    if neck == "flat":
        parts.append(box_points((0.0, 0.0, 1.5075),
                                (0.14, 0.14, 0.115)))
    elif neck == "taper":
        for share in np.linspace(0.0, 1.0, 40):
            width = 0.14 * (1.0 - share) ** 2 + 0.002
            parts.append(box_points(
                (0.0, 0.0, 1.565 - 0.115 * share),
                (width, width, 0.001)))
    elif neck != "none":
        raise ValueError(f"unknown neck {neck!r}")
    if snout:
        parts.append(box_points((0.0, -0.18, 1.59), (0.10, 0.14, 0.10)))
    for sign in (1.0, -1.0):
        if ears == "none":
            continue
        if ears == "left_only" and sign < 0:
            continue
        parts.append(box_points((sign * 0.22, 0.02, 1.806),
                                (0.06, 0.06, 0.212)))
    points = np.concatenate(parts, axis=0)
    return points, np.zeros(len(points), dtype=np.int64)


def with_fragment(points: np.ndarray, labels: np.ndarray,
                  centre, size=(0.01, 0.01, 0.01)) -> tuple:
    """Add a detached component. It gets its own label, so the bulk is
    unchanged and any zone anchor that moves has been contaminated."""
    fragment = box_points(centre, size, spacing=0.004)
    return (np.concatenate([points, fragment], axis=0),
            np.concatenate([labels,
                            np.full(len(fragment),
                                    int(labels.max()) + 1,
                                    dtype=np.int64)], axis=0))


@pytest.fixture(scope="session")
def fixture_path() -> Path:
    assert FIXTURE.exists(), f"tracked fixture missing: {FIXTURE}"
    return FIXTURE


@pytest.fixture(scope="session")
def fixture_outcome(fixture_path):
    """`defect_map` on the tracked fixture, measured ONCE per session.

    The fixture measures its own axes (front -z, up -y), so no axis is
    stated here; stating one would be refused by the importer, and
    correctly.
    """
    from factory.generation import defectmap as dm
    return dm.defect_map(fixture_path, label="FIXTURE")


@pytest.fixture(scope="session")
def fixture_record(fixture_outcome):
    return fixture_outcome["record"]
