"""AFGEN N3 lane C — the zone instrument's own tests.

Nothing here reads `builds/`, needs a GPU, or needs a neural model. The
zone derivation is exercised on synthetic point sets whose answer is
known by construction, and on the TRACKED fixture. The three N3 lanes
that are not the mesher sweep must reach done without it, and this
suite is part of proving that.
"""
