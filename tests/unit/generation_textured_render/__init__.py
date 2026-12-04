"""Package marker for the AF-C1 lane E textured-render tests.

Without it, `test_boards.py` here and `test_boards.py` in
`tests/unit/generation_render/` are both imported as the bare module
`test_boards`, and collecting both directories in one run fails with an
import-file mismatch. Running either directory ALONE would still pass,
which is what makes the collision easy to ship.

`tests/unit/generation_review_board/` carries the same marker for the
same reason -- it also holds a `test_render.py` and a
`test_module_hygiene.py` whose basenames exist elsewhere in the suite.
"""
