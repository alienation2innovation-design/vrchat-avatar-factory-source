"""Shared producer helper for the handmap tests, under a name nothing
else can claim.

WHY THIS IS NOT IN `conftest.py`. Several test directories in this repo
each have a `conftest.py`, and `from conftest import ...` resolves to
whichever one was imported first when more than one directory is
collected in the same run (`tests/unit/generation_render/
afgen_render_support.py` records the same finding). The adopted
`test_landmark_record.py` did exactly that and failed the moment it was
collected beside `tests/unit/af/`; the helper now lives here and the
conftest holds fixtures only.
"""
from __future__ import annotations


def produce(design, side):
    from factory.handmap import landmark_record as lr
    import synthetic_hand5 as sh
    hand = sh.build_mesh(design)
    frame = lr.PalmFrame(tuple(hand.frame_origin), tuple(hand.frame_axis),
                         tuple(hand.frame_normal))
    block = lr.produce_side(hand.points, hand.triangles, hand.edges, frame,
                            hand.wrist_ring, side=side,
                            mesh_sha256=hand.mesh_sha256,
                            wrist_source_kind="ANATOMY")
    return hand, block


def produce_for(design, side="Right"):
    return produce(design, side)


def produce_with(design, side="Right", *, subject=None, **options):
    """`produce`, plus the caller-supplied measurement options.

    `subject` builds the mesh the producer MEASURES while `design` is
    still the answer key -- that is how a flattened subject is measured
    against its own creased source without either one being implied by
    the other.
    """
    from factory.handmap import landmark_record as lr
    import synthetic_hand5 as sh
    hand = sh.build_mesh(subject if subject is not None else design)
    frame = lr.PalmFrame(tuple(hand.frame_origin), tuple(hand.frame_axis),
                         tuple(hand.frame_normal))
    block = lr.produce_side(hand.points, hand.triangles, hand.edges, frame,
                            hand.wrist_ring, side=side,
                            mesh_sha256=hand.mesh_sha256,
                            wrist_source_kind="ANATOMY", **options)
    return hand, block


def mesh_of(design):
    """(points, triangles) of a design, ready to pass as `profile_mesh`."""
    import synthetic_hand5 as sh
    hand = sh.build_mesh(design)
    return hand.points, hand.triangles
