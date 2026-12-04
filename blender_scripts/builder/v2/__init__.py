"""v0.2.x deterministic build library (M1A+).

Pure-math modules (rings, skeleton2, cage, subdivide, weights,
mesh_checks, body_mesh) are importable host-side for unit tests — the
M0 `skeleton.py` pattern. Only assemble/pose_check/preview/inspect2
touch bpy. Never imports the host-side `factory` package.

The frozen v0.1.0 modules in `builder/` are untouched; entry.py picks
the pipeline by spec_version.
"""

SPEC_VERSION_V2 = "0.2.0"
