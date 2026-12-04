"""A test file that passes alone and breaks the whole suite.

pytest imports a test module by its BASENAME when its directory has no
`__init__.py`. Two files called `test_contracts.py` in different
folders then collide -- and each one passes perfectly when run on its
own, so the failure appears only in a full run, which is the run
nobody does while iterating.

This wave hit it: `tests/unit/motion/test_contracts.py` collided with
`tests/unit/rc1g/test_contracts.py` and the entire collection aborted.
The repo already carries the two escapes -- `tests/unit/rc1/` and
`tests/unit/generation/` have `__init__.py`, which qualifies their
module names -- so a new basename only has to avoid the folders that
do not.

This test is the guard. It is scoped to the MOTION package's own files
rather than to the whole tree, because the pre-existing clashes
elsewhere are already resolved by those `__init__.py` files and
failing on them would be reporting somebody else's solved problem as
this wave's bug.
"""
from __future__ import annotations

import collections
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TESTS = REPO_ROOT / "tests"
HERE = Path(__file__).resolve().parent


def _is_package(directory: Path) -> bool:
    return (directory / "__init__.py").is_file()


def test_no_motion_test_module_can_collide_at_collection_time():
    by_name = collections.defaultdict(list)
    for path in TESTS.rglob("test_*.py"):
        if _is_package(path.parent):
            # A package-qualified module name cannot collide with a
            # bare one.
            continue
        by_name[path.name].append(path)

    mine = sorted(path.name for path in HERE.glob("test_*.py"))
    clashing = {name: [str(p.relative_to(REPO_ROOT)).replace("\\", "/")
                       for p in paths]
                for name, paths in by_name.items()
                if name in mine and len(paths) > 1}
    assert clashing == {}, (
        "these motion test modules share a basename with another "
        "unpackaged test module, so pytest will abort collection on a "
        f"full run while each passes alone: {clashing}")
