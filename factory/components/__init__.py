"""The Lord Z component pipeline: shared foundation, twelve components,
immutable iterations, final assembly.

Everything here is HOST-SIDE. No module in this package imports `bpy`;
the Blender-side authoring lives under `blender_scripts/authoring/lord_z/`
and is reached only through the closed dispatcher
`blender_scripts/authoring/lord_z_component_stage.py`, which the
capacity-1 launcher `tools.lb_qa.run_stage` owns.

`mission` -- the direct-Lead execution graph and the immutable Task 0
intake resolver. It deliberately grants no spawn, adoption,
dependency-closure or refill authority while new worker manifests are
E0-quarantined.
"""
