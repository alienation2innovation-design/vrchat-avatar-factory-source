"""External DCC interchange: contracts, probes, packages, ingest.

DELIBERATELY EMPTY OF IMPORTS. Every task in this package adds a module,
and a re-export here would turn this file into a shared edit point that
every one of them has to touch. It stays a docstring.

Nothing in this package may import `bpy` or write a `.blend`. The only
Blender-side member of this capability is
`blender_scripts/authoring/dcc_ingest.py`, which runs inside the
existing capacity-one writer lease.
"""
