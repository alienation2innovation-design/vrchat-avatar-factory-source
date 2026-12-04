# factory/preserve/__init__.py
"""Source-preserving component pipeline (host side).

Spec: docs/superpowers/specs/2026-09-12-source-preserving-component-pipeline-design.md
Every public function here consumes exact hashes or arrays and returns an
immutable result or raises `factory.preserve.refusals.Refused`.
"""
