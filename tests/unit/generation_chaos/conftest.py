"""AF-C1 lane F unit tests.

``tools/af/`` is not an installed package; these tests import it the way
the broker and the wave launcher do — via ``sys.path`` from the repo
root. The root is derived from THIS file's location, so a run from a
worktree tests the worktree's copy and a run from the main repo tests
the main repo's. That distinction matters here: an editable install
pointing at the main repo would otherwise silently make a lane's test
suite grade somebody else's code.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
