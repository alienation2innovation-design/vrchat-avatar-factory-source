"""The core is generic: no product, no character, no build path, no
millimetre constant, no Blender import. Checked by reading the source,
because a docstring promise is not a property."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

import factory.limbs as pkg

PKG = Path(pkg.__file__).resolve().parent
MODULES = sorted(PKG.glob("*.py"))

FORBIDDEN = ("beeruz", "zyvrax", "lord-z", "lord_z", "lordz", "builds/",
             "builds\\", "manifests/", "contracts/anatomy/lord")


def _code_only(module: Path) -> str:
    """Source with docstrings and comments stripped."""
    text = re.sub(r'"""[\s\S]*?"""', "", module.read_text(encoding="utf-8"))
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


#: armdiagnostic is the wall that keeps an UNAPPROVED diagnostic-review candidate out of every build path. It is
#: repo-layout-aware by nature (it must know where the review tree's receipts live and which manifests a shared
#: FBX may be checked against), so it alone may name the generic layout paths. It still may not name a product or
#: character (the product-name tokens below stay forbidden for it too).
LAYOUT_PATH_TOKENS = ("builds/", "builds\\", "manifests/")
LAYOUT_AWARE = {"armdiagnostic.py"}


@pytest.mark.parametrize("module", MODULES, ids=lambda p: p.name)
def test_no_product_names_or_build_paths(module):
    text = module.read_text(encoding="utf-8").lower()
    for tok in FORBIDDEN:
        if module.name in LAYOUT_AWARE and tok in LAYOUT_PATH_TOKENS:
            continue
        assert tok not in text, f"{module.name} mentions {tok!r}"


@pytest.mark.parametrize("module", MODULES, ids=lambda p: p.name)
def test_no_blender_import(module):
    text = module.read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+(bpy|bmesh|mathutils)\b", text,
                         re.M), f"{module.name} imports Blender"


@pytest.mark.parametrize("module", MODULES, ids=lambda p: p.name)
def test_no_millimetre_constants(module):
    """A numeric literal glued to a unit is a hard-coded measurement.
    Docstrings may quote worked examples in prose; code may not."""
    code = _code_only(module)
    assert not re.search(r"\b\d+(\.\d+)?\s*_?mm\b", code, re.I), \
        f"{module.name} carries a millimetre constant in code"
    assert not re.search(r"\b[A-Z_]*_MM\s*=", code), \
        f"{module.name} declares a *_MM constant"


def test_package_declares_no_acceptance_threshold():
    """No identifier in CODE names a ratio threshold or limit. The only
    numeric floors are validity/noise (MIN_CROSSINGS, OFF_AXIS_FRACTION,
    MIN_BEND_DEG, HELPER_*_DEG, BLENDSHAPE_ZERO, MAX_AXIS_ALIGNMENT)."""
    for m in MODULES:
        hits = re.findall(r"\b\w*(?:THRESHOLD|LIMIT|MIN_RATIO|MAX_RATIO|"
                          r"ACCEPTABLE)\w*\s*=", _code_only(m))
        assert not hits, f"{m.name} sets {hits}"
