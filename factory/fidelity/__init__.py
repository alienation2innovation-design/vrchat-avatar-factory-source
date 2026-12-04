"""The source-fidelity spine: what a candidate inherited, and what it lost.

The envelope travels with every candidate through every stage. It is the
factory's trust spine, not an optional report.

Pure by discipline: stdlib, numpy and `factory` only. No `bpy`, no
`bmesh`, no `mathutils` -- a Blender probe hands these modules a plain
description of a scene, so there is ONE implementation of each number
rather than two, and every one of them is testable without launching
Blender.
"""
