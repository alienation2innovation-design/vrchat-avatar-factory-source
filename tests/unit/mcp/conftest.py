"""Unit tests for the Blender MCP wrapper (pure logic, no Blender).

tools/mcp/ is not an installed package; tests import its modules the way
the wrapper does — via sys.path.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
TOOLS_MCP = REPO_ROOT / "tools" / "mcp"
for p in (str(REPO_ROOT), str(TOOLS_MCP)):
    if p not in sys.path:
        sys.path.insert(0, p)
