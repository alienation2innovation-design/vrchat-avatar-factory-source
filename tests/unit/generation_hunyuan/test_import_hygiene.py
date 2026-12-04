"""Are we even testing this worktree's code?

An editable install of `factory` pointing at the MAIN repository is
present in this environment, and it is live: running from the worktree's
cwd wins the import race, but a script invoked BY PATH puts its own
directory on `sys.path[0]` instead and `import factory` then silently
resolves outside the worktree.

Measured in this tree while building this lane: a script under
`builds/_agents/afgen-runtime-hunyuan/logs/` imports
`C:\\Projects\\vrchat-avatar-factory\\factory`, not this worktree's.
A suite that ran that way would be a perfectly green report about
somebody else's code, which is the most expensive kind of wrong.
"""

from __future__ import annotations

import sys
from pathlib import Path

import factory
import factory.generation.providers.hunyuan as package

WORKTREE = Path(__file__).resolve().parents[3]


def test_the_factory_under_test_is_this_worktrees_factory():
    resolved = Path(factory.__file__).resolve()
    assert WORKTREE in resolved.parents, (
        f"factory resolved to {resolved}, outside this worktree "
        f"({WORKTREE}). Run pytest from the worktree root.")


def test_the_provider_under_test_is_this_worktrees_provider():
    resolved = Path(package.__file__).resolve()
    assert WORKTREE in resolved.parents, resolved


def test_the_package_works_without_the_shared_lanes_init_files():
    """The provider must import before the shared lane has landed.

    `factory/generation/` and `factory/generation/providers/` are the
    shared lane's files. Stubbing them to make this import succeed would
    convert four independent lanes into a chain, so this package relies
    on namespace packages instead -- and the real `__init__.py` files
    drop in at integration without changing anything here.
    """
    generation = WORKTREE / "factory" / "generation"
    for missing in (generation / "__init__.py",
                    generation / "providers" / "__init__.py"):
        if missing.exists():
            continue  # the shared lane landed; nothing to prove
        assert package.PROVIDER_NAME == "hunyuan"


def test_importing_the_package_pulls_in_no_heavy_dependency():
    """Import must stay cheap: no torch, and no submodule side effects."""
    for heavy in ("torch", "diffusers", "transformers", "hy3dgen"):
        assert heavy not in sys.modules, heavy


def test_submodules_are_reachable_lazily():
    assert package.weights.LOCK_VERSION
    assert package.licence.LICENCE_KEY
    assert package.runtime_env.REQUIRED_CAPABILITY == (12, 0)
