"""AF-R14 matched visual QA — the permanent picture packet.

Host-side only. Nothing in this package imports `bpy`, launches Blender
or writes a `.blend`; Z3 holds the capacity-1 lease for this wave and is
the only canonical geometry author. What this package does is have the
whole job ready — cameras, poses, region map, reference gaps, board
composition and the packet validator — so rendering starts the moment
the lease is released and the result is a thing a human can look at.

    python -m factory.visualqa plan    --out <dir>
    python -m factory.visualqa boards  --out <dir>
    python -m factory.visualqa packet  --out <dir>
    python -m factory.visualqa check
"""

from __future__ import annotations

VISUALQA_VERSION = "af-visualqa-0.1.0"

__all__ = ["VISUALQA_VERSION"]
