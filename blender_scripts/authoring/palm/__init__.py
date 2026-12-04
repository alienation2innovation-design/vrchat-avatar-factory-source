"""The Zyvrax palm shell: transverse arch, depth, and the loops they need.

`palmgeom` is the pure-geometry half and imports no `bpy`; `palmprobe`,
`palmshell`, `palmverify` and `palmboards` are the Blender drivers. The
split is the one `limb_shell_probe` established and `hand/handgeom`
inherited, so the arithmetic is unit tested off Blender.

Item 10 of the build-mode objective. Owned by lane `z11-palm-shell`.
`blender_scripts/authoring/hand/` belongs permanently to `z11-hand-shell`
and is READ from here, never written.
"""
