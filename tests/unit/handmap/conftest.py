"""Fixtures for the handmap tests, and nothing else.

Adopted 2026-09-11 from the L2b proposal (contracts/components/lord-z/
handmap-adoption.json). The producer helper moved to
`handmap_support.py`: a bare `from conftest import ...` resolves to
whichever directory's conftest was imported first in a multi-directory
run, so the helper lives under a name nothing else can claim. The repo
root is found by walking up to the contract file rather than by a fixed
number of parents.
"""
from __future__ import annotations

from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent

CONTRACT_REL = Path("contracts") / "hand-landmarks" / "zyvrax-hand-5.json"


def repo_root() -> Path:
    for candidate in [HERE] + list(HERE.parents):
        if (candidate / CONTRACT_REL).is_file():
            return candidate
    raise RuntimeError("repo root with %s not found above %s" % (CONTRACT_REL, HERE))


@pytest.fixture(scope="session")
def contract():
    from factory.handmap import load_contract
    return load_contract(repo_root() / CONTRACT_REL)


def _produce(design, side):
    from handmap_support import produce
    return produce(design, side)


@pytest.fixture(scope="session")
def right_hand():
    import synthetic_hand5 as sh
    return _produce(sh.right_hand_design(), "Right")


@pytest.fixture(scope="session")
def left_hand():
    import synthetic_hand5 as sh
    return _produce(sh.mirror_design(sh.right_hand_design()), "Left")


@pytest.fixture(scope="session")
def bilateral_record(right_hand, left_hand):
    """One record for both sides. The two synthetic meshes are separate
    files in the Blender workflow too (L2 §1.2); the record schema has
    ONE subject digest (contracts.py:182), so the digest here is the
    ONE candidate carrying both hands -- for the tests, a digest over
    both meshes -- and each side is produced citing it."""
    import hashlib
    from factory.handmap import landmark_record as lr
    import synthetic_hand5 as sh
    r_hand, _ = right_hand
    l_hand, _ = left_hand
    digest = hashlib.sha256(r_hand.mesh_sha256.encode() + l_hand.mesh_sha256.encode()).hexdigest()
    sides = {}
    for hand, side in ((l_hand, "Left"), (r_hand, "Right")):
        frame = lr.PalmFrame(tuple(hand.frame_origin), tuple(hand.frame_axis),
                             tuple(hand.frame_normal))
        sides[side] = lr.produce_side(hand.points, hand.triangles, hand.edges,
                                      frame, hand.wrist_ring, side=side,
                                      mesh_sha256=digest,
                                      wrist_source_kind="ANATOMY")
    return lr.produce_record(sides, mesh_sha256=digest)
