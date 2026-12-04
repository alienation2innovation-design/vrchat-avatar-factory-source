"""LB-ENV1 -- the VRChat creator environment as a factory capability.

One command inspects the machine, bootstraps or repairs the supported
VRChat creator toolchain, resolves the Lord Beeruz Avatar project, and
hands the next stage a proven-ready Unity.

Four layers, kept apart on purpose:

  VCC GUI    the official human-facing manager. Installed because it is
             the official tool, never driven by this code.
  VPM CLI    the automation interface. Every operation goes through it.
  Unity      invoked only after readiness is proven.
  this       policy, state, checkpoints, provenance, stop/report.

``probe`` observes, ``plan`` decides, ``steps`` describes, ``state``
remembers, ``report`` says what is true, ``bootstrap`` ties them
together. Observation never changes anything, planning is a pure
function of what was observed, and nothing is executed by a session
that cannot mint its own authority.
"""

VRCHAT_ENV_VERSION = "lb-env1-0.1.0"
