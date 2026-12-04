"""Generic, Blender-free measurement core for limb construction and deformation.

WHAT THIS PACKAGE IS. Pure numpy over plain data: bone head/tail
positions, triangle lists, ordered rings, runtime dumps. Nothing here
imports `bpy`, names a product, a character, a build output directory,
or a millimetre constant. A Blender driver
(`blender_scripts/qa/limb_section_census.py`) feeds it and writes what
it returns; a unit test feeds it an analytic cylinder and checks the
answer against pi.

WHAT IT MEASURES, module by module:

  * `anatomy`   -- which bones make which segments and joints, read from
                   an anatomy contract dict, per side.
  * `frames`    -- a per-segment anatomical frame (origin, limb axis,
                   flexion axis, depth axis) from a rig, from rigless
                   source landmarks, or from a hand registration.
  * `sections`  -- one plane cut of a triangle list, chained into rings;
                   the ring that encloses the limb axis; its width,
                   depth, area, perimeter, aspect and PCA ellipse; why
                   a station is INVALID; ratios against a reference and
                   against rest.
  * `joints`    -- joint-centre cues from independent instruments, an
                   agreement report, and the anatomical uncertainty the
                   CALLER derives from the source.
  * `runtime`   -- a reader for a Unity runtime-surface dump and four
                   detectors whose finding is INVALID, never PASS.
  * `evidence`  -- an evidence record with three status lines that
                   each have their own source of truth.
  * `restore`   -- rest-form restoration towards a registered source:
                   region core and hop margin, the derived move cap, the
                   move plan with its refusals, and the freeze proofs.
  * `proofs`    -- per-attribute digests and a UV census over a host
                   mesh by duck type, so a stage can name WHAT changed.
  * `budget`    -- the whole-file triangle budget from MEASURED per-object
                   counts against a ceiling, and the closed-form projection
                   of a one-cut subdivision.
  * `subdivision` -- the transfer rule of a subdivision (new vertices and
                   corners are the mean of their parents, weights
                   normalised) and the proofs a driver runs against it.
  * `limbfacts` -- the census documents the drivers write, reduced to
                   the `limbs.*` facts a gate can address; absent when
                   unmeasured, never zero.
  * `gates`     -- PROVISIONAL section gates over those facts. Their
                   limits are the instrument's resolution around what a
                   rigid copy measures, declared placeholders, refused
                   as release requirements; the acceptance figure is
                   Gary's and is not set here.

WHAT IT REFUSES TO DO. No module here sets an ACCEPTANCE threshold.
The only numbers in the core are validity and noise tolerances taken
from the analytic controls in `tests/unit/limbs/` (a closed ring needs
at least twelve crossings; a ring centred more than 0.4 of its depth
off the axis is not a section of the limb the axis names). Whether an
area ratio of 0.93 is acceptable is a question for the caller's contract
and, for appearance, for Gary.

Every metric's docstring names the DEFECT it exists to see, because an
instrument that reports more than it measured is the recorded failure
class of this repository (CLAUDE.md, "four instruments report more than
they measured").
"""
