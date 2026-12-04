"""AF-RC1 — the reference-conditioned avatar convergence engine.

AF-RC1 turns the factory's visual loop from

    reference -> interpretation -> geometry -> technical QA
              -> Gary discovers the mismatch

into

    reference -> MEASURED TARGETS -> geometry -> calibrated renders
              -> deterministic comparison -> regional error map
              -> bounded correction tasks -> rebuild -> compare
              -> regression detection -> repeat
              -> Gary, once machine convergence is credible

Two things it deliberately is NOT:

  - It is NOT the technical QA system. Manifoldness, weld exactness,
    weight limits and determinism stay where they are. AF-RC1 measures
    whether a head LOOKS like the authorised art direction; it never
    reinterprets whether a mesh is sound.
  - It is NOT an approval authority. The controller may measure,
    compare, rank and propose. It may not promote a production asset,
    record Gary's visual approval, or write canonical state. Gary
    remains the final visual gate.

`factory.rc1.contracts` is the frozen common vocabulary every AF-RC1
module shares; `factory.rc1.pngio` is the frozen deterministic image
layer. Both are interface, not implementation: they are frozen before
the worker modules are written so that independently-owned modules can
be developed concurrently without editing each other.
"""

from __future__ import annotations

RC1_VERSION = "af-rc1-0.1.0"
