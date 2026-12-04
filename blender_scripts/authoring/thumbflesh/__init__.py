"""z12-thumb-flesh: author the thumb that has never been in the mesh.

`z12-thumb-solver` measured that `{side}ThumbDistal` carries ZERO
vertices at the 0.5 pad weight floor and that no mesh vertex lies
within 40 mm of the thumb's own axis past 61.6 mm of a 112.0 mm chain
-- on EVERY build in this lineage, including the short 49.34 mm one.
The thumb is a bone chain in open air.

This package models one. `fleshgeom` is the arithmetic and has no
`bpy`; `thumbsite` measures where a thumb would have to attach;
`thumbshell` writes the candidate; `fleshverify` proves the freeze the
repaired `region_freeze` cannot; `fleshboards` renders.
"""
