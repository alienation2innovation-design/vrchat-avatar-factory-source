"""Unit tests for the hosted provider package.

Everything in here runs against a mock HTTP server on ``127.0.0.1`` and
recorded fixtures. Nothing in here reaches the vendor, and nothing in
here can: ``netguard`` refuses egress from a worktree, from a test
session and from an assistant session, and the root ``conftest.py``
blocks every non-loopback socket for the whole run.
"""
