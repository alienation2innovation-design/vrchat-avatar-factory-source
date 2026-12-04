"""``git_env`` under the name tools/af/ modules import things by.

The implementation lives in ``factory/gitenv.py`` and there is exactly
one of it. It is placed in the packaged library rather than here because
the dependency direction is already settled: several modules in this
directory import ``factory`` (campaign, chaos, pipelinecontracts,
techregschema), nothing in ``factory`` imports ``tools/af``, and an
installed factory has no ``tools/`` beside it. A second copy of the
repair logic in this directory is how the two would drift.

What this file buys is the basename import (``import gitenv``) that
every other module in ``tools/af`` already uses, plus a repo-root
bootstrap for a script invoked from somewhere other than the repo root,
where ``factory`` would not otherwise be importable.

Read ``factory/gitenv.py`` for the defect, the repair, and -- most
importantly -- why the keys are SUPPLIED and never deleted.
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from factory.gitenv import COUNT, KEY, VALUE, git_env
except ImportError:                                          # pragma: no cover
    _REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    from factory.gitenv import COUNT, KEY, VALUE, git_env

__all__ = ["git_env", "COUNT", "KEY", "VALUE"]
