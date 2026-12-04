"""Package marker.

Two AFGEN lanes independently created a test_reference_gate.py, and
without this file pytest derives module names from the basename
alone, so the second one refuses to collect. tests/unit/rc1/ and
tests/unit/generation/ already carry this marker for the same
reason (three test_contracts.py coexist that way).
"""
