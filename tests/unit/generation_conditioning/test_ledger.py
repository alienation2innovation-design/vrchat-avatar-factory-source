"""The sweep ledger: provider-neutral, no hidden aggregate, no guesses.

The ledger is how the Lead attributes every visible difference on the
board to a cause. A ledger that quietly carried a blended score, or a
plausible default in place of a missing measurement, would make that
attribution wrong in a way a picture cannot correct.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from factory.generation import conditioning as C

MODULE = Path(C.__file__)

#: The generators the factory must not name outside a provider package.
#: Mirrors `tests/unit/generation/neutrality.PROVIDER_PATTERNS`; kept as
#: a direct check here so this lane's own file is covered by its own
#: suite as well as by the tree-wide scan.
PROVIDER_PATTERNS = {
    "hunyuan": r"hunyuan",
    "trellis": r"trellis",
    "sf3d": r"sf3d",
    "tencent": r"tencent",
    "stability_vendor": r"stability[\s._\-]*ai|stable[\s._\-]*fast[\s._\-]*3d",
}


def _recipe(recipe_id="R2-hires-mv", authority=C.PRIMARY):
    return {
        "recipe_id": recipe_id,
        "recipe_digest": "a" * 64,
        "reference_authority": authority,
        "may_auto_promote": False,
        "isolates": "resolution",
        "alpha_cut": True,
        "images": {"front": {"sha256": "b" * 64},
                   "left": {"sha256": "c" * 64}},
    }


def test_conditioning_module_names_no_provider():
    text = MODULE.read_text(encoding="utf-8")
    for name, pattern in PROVIDER_PATTERNS.items():
        found = re.search(pattern, text, re.IGNORECASE)
        assert found is None, (
            f"{MODULE.name} names {name!r} at offset {found.start()}: "
            f"{text[max(0, found.start() - 60):found.end() + 60]!r}")


def test_the_neutrality_patterns_are_not_a_scan_that_matches_nothing():
    """A pattern that matches nothing would pass this file forever."""
    controls = {
        "hunyuan": "MODEL = 'Hunyuan3D-2mv'",
        "trellis": "MODEL = 'TRELLIS.2'",
        "sf3d": "MODEL = 'SF3D'",
        "tencent": "REPO = 'tencent/some-model'",
        "stability_vendor": "VENDOR = 'Stability AI'",
    }
    for name, pattern in PROVIDER_PATTERNS.items():
        assert re.search(pattern, controls[name], re.IGNORECASE)
    # and the bare English noun must NOT trip the vendor pattern
    assert not re.search(PROVIDER_PATTERNS["stability_vendor"],
                         "the alpha stability floor", re.IGNORECASE)


def test_ledger_row_carries_the_authority_fields():
    record = {"ok": True, "mesh_sha256": "d" * 64, "mesh": {"vertices": 10}}
    row = C.ledger_row("N2-F", _recipe("R4-portrait",
                                       C.SECONDARY_EXPERIMENT),
                       record, seed=20260829)
    assert row["reference_authority"] == C.SECONDARY_EXPERIMENT
    assert row["may_auto_promote"] is False
    assert row["deterministic"] is False


def test_ledger_row_records_absence_as_none_not_as_a_default():
    """Absence of evidence is not success. A row for a run that produced
    no mesh must not invent a vertex count."""
    row = C.ledger_row("N2-X", _recipe(), {"ok": False, "error": "boom"},
                       seed=1)
    assert row["ok"] is False
    assert row["error"] == "boom"
    for field in ("mesh_sha256", "vertices", "faces", "components",
                  "is_watertight", "extents", "generate_seconds"):
        assert row[field] is None


def test_ledger_row_names_no_provider():
    row = C.ledger_row("N2-A", _recipe(),
                       {"ok": True, "generator_params_digest": "e" * 64,
                        "mesh": {"vertices": 1, "faces": 2}},
                       seed=1)
    text = json.dumps(row)
    for pattern in PROVIDER_PATTERNS.values():
        assert re.search(pattern, text, re.IGNORECASE) is None


def test_the_ledger_has_no_hidden_aggregate(tmp_path):
    rows = [C.ledger_row("N2-A", _recipe(), {"ok": True, "mesh": {}},
                         seed=1)]
    document = C.write_sweep_ledger(
        tmp_path / "ledger.json", rows,
        held_fixed={"steps": 50}, recipes={"R2-hires-mv": _recipe()},
        notes={"n": "x"})
    text = json.dumps(document).lower()
    # the only occurrences of these words are the sentences that FORBID
    # them, which is the point
    assert "no blended similarity score" in text
    for row in document["rows"]:
        assert not any(k in row for k in ("score", "similarity", "rank",
                                          "pass", "verdict", "grade"))


def test_the_ledger_states_what_was_held_fixed(tmp_path):
    """Without this, a difference between two rows cannot be attributed
    to conditioning at all."""
    document = C.write_sweep_ledger(
        tmp_path / "ledger.json", [],
        held_fixed={"steps": 50, "guidance_scale": 5.0,
                    "octree_resolution": 380, "num_chunks": 20000,
                    "mc_algo": "mc"},
        recipes={}, notes={})
    assert document["held_fixed"]["octree_resolution"] == 380
    assert document["one_variable_per_row"] is True
    assert "originality" in document
    assert "NEVER overrides" in document["originality"]


def test_conditioning_spec_hands_over_rgba_with_no_separate_mask(tmp_path):
    recipe = {"images": {"front": {"path": "a.png"},
                         "left": {"path": "b.png"}}}
    spec = C.conditioning_spec(recipe, tmp_path)
    assert sorted(spec) == ["front", "left"]
    for entry in spec.values():
        assert entry["mask"] is None
        assert entry["image"].endswith(".png")


@pytest.mark.parametrize("slot", C.SLOTS)
def test_every_slot_has_an_absence_reason(slot):
    assert C.SLOT_ABSENCE_REASONS[slot]
