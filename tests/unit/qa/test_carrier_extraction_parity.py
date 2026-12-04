"""The neutral factory/carrier modules are AST-identical to the Relay-named originals they were extracted from (so the two cannot drift), and the generic tool imports no relay_* module."""
import ast
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def defs(path, names):
    t = ast.parse((ROOT / path).read_text("utf-8"))
    return {n.name: ast.dump(n) for n in t.body if getattr(n, "name", None) in names}


def test_geometry_helpers_are_ast_identical_to_the_originals():
    names = ["source_mesh", "colour_border_locks", "crease_locks", "colour_check", "island_census", "shading_check"]
    assert defs("factory/carrier/source_geometry.py", names) == defs("tools/relay_fidelity_wholebody.py", names)
    assert defs("factory/carrier/source_geometry.py", ["islands"]) == defs("tools/relay_source_semantics.py", ["islands"])


def test_glb_model_and_helpers_are_ast_identical():
    names = ["Model", "decode_rgba", "encode_png", "canon", "sha_file", "sha_bytes"]
    assert defs("factory/carrier/glb_model.py", names) == defs("tools/relay_fidelity_calibrate.py", names)


def test_the_policy_constants_equal_the_declared_amendment_6_values():
    from factory.carrier import source_geometry as G
    from tools import relay_fidelity_wholebody as WB
    assert (G.BORDER_SAMPLES, G.CREASE_DEG, G.SHADE_NB_MM, G.SHADE_DEG, G.EPS_MM) == (WB.BORDER_SAMPLES, WB.CREASE_DEG, WB.SHADE_NB_MM, WB.SHADE_DEG, WB.EPS_MM)


def test_the_qem_copy_matches_the_original_apart_from_its_header_comment():
    a = (ROOT / "tools/relay_qem.py").read_text("utf-8")
    b = (ROOT / "factory/carrier/qem.py").read_text("utf-8")
    assert [ast.dump(n) for n in ast.parse(a).body] == [ast.dump(n) for n in ast.parse(b).body]


def test_the_generic_tool_imports_no_relay_named_module():
    src = (ROOT / "tools/source_preserving_carrier.py").read_text("utf-8")
    assert "relay_" not in src.replace("Relay", "").replace("relay-", "") or all("import relay_" not in l and "from tools import relay_" not in l for l in src.splitlines())
    assert "from tools import relay" not in src and "import relay_" not in src
