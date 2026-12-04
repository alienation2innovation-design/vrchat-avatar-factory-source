"""z-blender-1 STEP 1: shoulder joint corrected OFF the acromion.

This runs the MAIN-REPO c12_arm_structure, unmodified, so `guard_output`
resolves FROZEN_DIRS from the real repo root and is actually armed.

The one thing it changes is the module constant the arm spec's patch P2
names:

    SHOULDER_WIDTH_OVER_EYE_TARGET  0.25479 -> 0.21084

`blender_scripts/` is outside this lane's owned_paths, so the patch is
applied at RUNTIME rather than to the file. It is not a hidden edit:
c12 writes `targets.shoulder_width_over_eye_height` into its own report
from this same constant, so the report records the value that ran.

NOTHING ELSE IS TOUCHED. In particular MAX_SHOULDER_SHIFT_FRACTION is
left at 0.15 -- it is the guard that refuses this move from the ORIGINAL
master, and the arm spec's P3 says to satisfy it by running from the
CURRENT master, not by widening it.
"""
import sys
from pathlib import Path

REPO = Path(r"C:\Projects\vrchat-avatar-factory")
sys.path.insert(0, str(REPO))

from blender_scripts.authoring.lb_correct import c12_arm_structure as c12

# arm spec P2: 340.0mm joint separation / 1612.7mm eye height
NEW_TARGET = 0.21084
print(f"[z-blender-1] SHOULDER_WIDTH_OVER_EYE_TARGET "
      f"{c12.SHOULDER_WIDTH_OVER_EYE_TARGET} -> {NEW_TARGET}")
c12.SHOULDER_WIDTH_OVER_EYE_TARGET = NEW_TARGET
print(f"[z-blender-1] MAX_SHOULDER_SHIFT_FRACTION left at "
      f"{c12.MAX_SHOULDER_SHIFT_FRACTION} (untouched guard)")

c12.main()
