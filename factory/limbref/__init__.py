"""AF-R14 Z1-C — REFERENCE AUTHORITY BELOW THE NECK.

`factory.rc1g` established that a design reference can be addressed,
graded and gated pixel by pixel — but only for the head. The mask class
`sheet_*_below_neck.png` literally names the rest of the character "not
my subject", so from the neck down the Factory has been running on
authored bands with no picture behind them.

This package is the sibling that extends the same mechanism to the
limbs. It is a SIBLING and not an edit: `factory/rc1g/` is byte-pinned
in completed waves' `input_artifact_hashes`, its head-side results are
accepted evidence, and its `Region` enum cannot be extended from
outside anyway. So the vocabulary here is its own — `LimbRegion`,
`LimbViewId` — while the RULES are imported or mirrored exactly:

  * `Authority`  PRIMARY / SUPPORTING / RESTRICTED_DIAGNOSTIC, meaning
    permission to speak, orthogonal to numeric quality.
  * `Origin`     REFERENCE_PIXEL / ANATOMY_PRIOR / DERIVED, and
    `weakest_origin` deciding, not this package's optimism.
  * `gate_eligible` — same four refusals as `rc1g._gate_eligible`,
    including the load-bearing one: *a value that touched a prior or a
    LOW_CONFIDENCE camera is not a reference pixel.*

WHAT THIS PACKAGE MEASURES, AND WHAT IT REFUSES TO

It measures WHERE the reference is and WHAT IT CAN SEE. It authors no
geometry, moves no vertex, promotes nothing, launches no Blender job
and records no visual approval. Gary is the visual gate.

The honest headline of the first pass is in `features.py`: run the
grounding rule against the limb specs the Factory is already building
from, and most of them are `ANATOMY_PRIOR` or `DERIVED`. That is the
correct result and it is reported rather than repaired — a prior
quietly relabelled `REFERENCE_PIXEL` to make a coverage table look
complete is precisely the failure criterion 7 of
`docs/rc1g/REFERENCE-GROUNDING-GATE.md` exists to catch.

PACKAGING NOTE — READ BEFORE INTEGRATING

`[tool.setuptools] packages` in `pyproject.toml` is explicit, and
`factory.limbref` is NOT in it. `pyproject.toml` is outside this lane's
`owned_paths`, so the lane could not add it. Until the Lead adds the
one line, `tests/unit/test_packaging.py::test_every_real_package_is_
declared` fails and an installed build would silently omit this
package — the exact `factory.generation` defect that test was written
for. See `docs/r14/ZYVRAX-REFERENCE-AUTHORITY.md`.
"""

from __future__ import annotations

LIMBREF_VERSION = "af-limbref-0.1.0"

#: The one line the Lead must add to `[tool.setuptools] packages`.
REQUIRED_PYPROJECT_PACKAGE = "factory.limbref"

__all__ = ["LIMBREF_VERSION", "REQUIRED_PYPROJECT_PACKAGE"]
