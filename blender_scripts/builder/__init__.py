"""Deterministic in-Blender build steps (stdlib + bpy only).

This package runs under Blender's bundled Python and must never import
the host-side `factory` package.
"""


class BuilderError(Exception):
    """A deterministic build step could not complete."""


class InjectedFault(BuilderError):
    """Deliberate test-hook failure (AT-7b); never raised in real builds."""
