"""AF-R14 Z14 — the 90-panel review compositor, built before the geometry.

Host-side only. Nothing here imports `bpy`, launches Blender, writes a
`.blend`, or renders a final packet: `z11-hand-shell` holds the
capacity-1 lease and is the canonical writer, and `z14-review-packet`
renders under it. What this package does is have the WHOLE 90-panel job
composed, labelled and refusing correctly, so that the moment three
finished subjects exist the only thing left to change is pixels.

    python -m factory.packet matrix
    python -m factory.packet cameras
    python -m factory.packet dry-run --out <ABSOLUTE dir>

WHY 90 AND NOT 16

Gary named sixteen things. They are not sixteen pictures. Four are body
camera VIEWS, five are body POSES, two are hand VIEWS and five are hand
POSES, and a view and a pose are orthogonal axes:

    (4 body views x 5 body poses) + (2 hand views x 5 hand poses)
        = 30 cells per leg, x 3 legs (ORIGINAL / REJECTED / NEW)
        = 90 panels

`factory.motion.deformharness` already holds that decomposition and this
package does not re-derive it. Reading the list as sixteen renders
under-plans the job by a factor of five.

WHAT THIS PACKAGE OWNS, WHICH IS THE REFUSALS

The composition itself is arithmetic. The load-bearing part is the set
of things the sheet must decline to show as a comparison, and every one
of them is built in rather than bolted on:

  * the approved ORIGINAL has `armatures: 0` and cannot be posed at all.
    It appears in EVERY cell, in its own `as_authored` pose, labelled
    POSE_CONFOUNDED and carrying its measured 44.433 / 44.192 deg of
    abduction and 15.397 / 14.582 deg of elbow flexion. Shown and
    labelled beats absent.
  * three of the ten poses ARE the rest frame on this rig — `tpose`,
    `abduction_90` and `open_hand` — so a deformation ratio taken on
    them is 1.000 BY CONSTRUCTION and not by quality.
  * three of the ten need an axis no contract declares — `arms_down`,
    `pinch` and `opposition` — and are BLOCKED_CONTRACT.
  * there is no single "the rejected build". Three artefacts were
    rejected for three different defects in three different regions, so
    the rejected column is routed by REGION and REFUSES rather than
    guessing.
  * the Z2-R cameras are SUBJECT-ATTACHED. They are reused as a RECIPE
    anchored per pose and never world-locked onto the original.

WHAT IT NEVER DOES

It renders nothing, promotes nothing, approves nothing, records no
visual sign-off and asks for no headset test. Gary is the visual gate.
"""

from __future__ import annotations

PACKET_DRIVER_VERSION = "af-packet-driver-0.1.0"

__all__ = ["PACKET_DRIVER_VERSION"]
