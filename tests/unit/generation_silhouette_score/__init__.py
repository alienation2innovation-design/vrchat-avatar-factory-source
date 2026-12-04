"""Package marker.

Two N1 lanes both created a `test_reference_gate.py` at different
paths and, with no package marker, pytest's rootdir-relative module
naming collided and the WHOLE run aborted -- not the two files, the
run. Every lane's test directory carries an `__init__.py` for that
reason.
"""
