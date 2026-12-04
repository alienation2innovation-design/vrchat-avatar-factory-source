"""Unit tests for the AF-A0A agent-task primitives (pure logic).

tools/af/ is not an installed package; tests import its modules the way
the probe scripts do — via sys.path.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
TOOLS_AF = REPO_ROOT / "tools" / "af"
for p in (str(REPO_ROOT), str(TOOLS_AF)):
    if p not in sys.path:
        sys.path.insert(0, p)
