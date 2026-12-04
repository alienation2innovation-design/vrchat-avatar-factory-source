"""Unit tests for the pure-math v2 builder modules.

blender_scripts is not an installed package (it runs inside Blender);
tests import it the same way entry.py does — via sys.path.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
BLENDER_SCRIPTS = REPO_ROOT / "blender_scripts"
if str(BLENDER_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(BLENDER_SCRIPTS))
