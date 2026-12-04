"""Blender-side motion sweeps.

THE SPLIT, and why it is the way round it is. These modules POSE the
rig and READ numbers off it. Everything that turns those numbers into
a verdict lives in `factory.motion`, as pure functions over dicts,
because a rule that only exists inside a 3D application is a rule
nobody can test.

So a harness here is deliberately thin: resolve the anatomy from the
contract, drive the poses, sample, hand the samples to
`factory.motion.sweep`, write the report. Nothing here decides whether
anything passed.

ANATOMY COMES FROM THE CONTRACT. `lb_correct/common.py` hard-codes
`DIGITS = ("Thumb", "Index", "Middle", "Little")` with a comment
saying no correction adds a fifth. That comment is right about Lord
Zyvrax and useless about the next avatar. Here the digits, the joints,
the sides, the arm chains and the elbow flexion axis are all read from
`contracts/anatomy/<avatar-id>.json`.
"""
