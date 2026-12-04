"""AF-C1 integration tests: whole campaigns, real subprocesses, real
kills.

Everything here is loopback. ``tests/conftest.py`` blocks every
non-loopback socket for the session and
``factory.generation.netguard`` refuses a live host from a worktree, so
these tests cannot reach a provider even if somebody later points them
at one.

The child processes spawned by the kill harness run OUTSIDE pytest, so
the conftest socket guard does not cover them. The netguard does: their
``factory/`` resolves inside ``worktrees/`` exactly as this one's does,
and the assistant-session markers are inherited through the environment.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
