"""Pure-math joint flexion angle convention, factored out of
blender_scripts/authoring/limb/hinge_align_z4a.py so it can be unit-tested
without importing a Blender writer module (which asserts an inherited
Blender-lease transaction at import time).

Convention (0 at full extension, increasing with bend -- the common
biomechanics "flexion angle", not the interior/included joint angle which
runs the other way): 0 degrees when the distal segment continues the
proximal segment in a straight line, 90 degrees at a right-angle bend,
180 degrees at a fully folded-back hairpin.
"""
from __future__ import annotations

import numpy as np


def joint_flexion_deg(proximal_dir, distal_dir) -> float:
    a = np.asarray(proximal_dir, dtype=float)
    b = np.asarray(distal_dir, dtype=float)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))
