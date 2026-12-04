"""Reusable avatar QA gates.

The gates are PURE FUNCTIONS over measured facts, with no Blender in
them, so the same rule that a Blender stage applies to a real mesh can
be exercised by a unit test against a dictionary. A gate that only
exists inside a 3D application is a gate nobody can test.
"""
from factory.qa.zyvrax_gates import (  # noqa: F401
    GATES,
    evaluate,
    summarise,
)
