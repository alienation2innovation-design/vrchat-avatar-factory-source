"""Makes this directory a test PACKAGE, which it has to be.

`tests/unit/rc1g/test_contracts.py` is not in a package, so it owns the
bare module name `test_contracts` for the whole run. A second
non-package `test_contracts.py` anywhere in the tree makes pytest abort
COLLECTION of the entire suite with an "import file mismatch" — not a
failure in the new file, a refusal to collect anything.

`tests/unit/rc1/` and `tests/unit/generation/` already carry this file
for the same reason. Measured here: without it,
`pytest tests/unit/` exits 2 with 1 collection error, while
`pytest tests/unit/limbref/` alone passes — which is exactly the shape
of defect that ships.
"""
