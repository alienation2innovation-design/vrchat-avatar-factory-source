"""The Zyvrax limb author — shoulder line to wrist, items 1 through 9.

THE SPLIT, kept the same way round as `authoring/motion`. Everything
that decides a SHAPE lives in `limbfield.py` as pure functions over
plain floats, so the whole design is unit-testable without Blender.
`limbjob.py` is the bpy driver: it opens the subject, reads geometry,
applies a field `limbfield` computed, and writes evidence. `solve.py`
is host-side and never opens Blender at all — it replays the rig's own
linear blend skinning over a survey dump so a candidate can be
measured, rejected and refined in milliseconds instead of minutes.

WHAT IS DELIBERATELY NOT HERE. The hand (palm, Index, Middle, Little,
thumb) is a different authoring problem on a shell that cannot
currently carry a measurement, and weights and correctives come after
geometry. This package stops at the wrist.

`rest_form_restore.py` (2026-09-27) is the one exception and is a
SEPARATE, generic production stage: coordinates-only restoration of a
region towards its registered source (design R1-R6 in
`docs/r14/evidence/replay-r1/limbs/03-rest-form-plan.md`), with its
pure half in `factory.limbs.restore`. It shares nothing with the limb
author above.
"""
