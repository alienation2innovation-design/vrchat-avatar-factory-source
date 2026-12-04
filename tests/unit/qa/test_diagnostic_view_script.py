"""The self-driving Blender viewer script must LOAD: a module-level use-before-define (the FEAS_HEAD bug) left the first cuff preview window blank for minutes."""
import ast
import builtins
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
VIEW = ROOT / "blender_scripts/qa/lordz_diagnostic_view.py"


def _targets(node):
    if isinstance(node, ast.Name):
        yield node.id
    elif isinstance(node, (ast.Tuple, ast.List)):
        for e in node.elts:
            yield from _targets(e)


def _defined_by(stmt):
    out = set()
    for n in ast.walk(stmt):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.Import):
            out |= {(a.asname or a.name).split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            out |= {a.asname or a.name for a in n.names}
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                out |= set(_targets(t))
        elif isinstance(n, (ast.AugAssign, ast.AnnAssign)):
            out |= set(_targets(n.target))
        elif isinstance(n, (ast.For, ast.comprehension)):
            out |= set(_targets(n.target))
        elif isinstance(n, ast.With):
            for it in n.items:
                if it.optional_vars is not None:
                    out |= set(_targets(it.optional_vars))
    return out


def module_level_use_before_define(source: str) -> list[str]:
    """Names read by a module-level statement (outside any def/class body) that no EARLIER statement defines."""
    tree = ast.parse(source)
    defined = set(dir(builtins)) | {"__name__", "__file__"}
    problems = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
            defined.add(stmt.name)
            continue
        scoped = [n for n in ast.walk(stmt) if isinstance(n, (ast.FunctionDef, ast.Lambda, ast.ClassDef, ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp))]
        inner = {id(x) for s in scoped for x in ast.walk(s)}
        local = _defined_by(stmt)
        for n in ast.walk(stmt):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and id(n) not in inner and n.id not in defined and n.id not in local:
                problems.append(f"line {n.lineno}: {n.id!r} is used before it is defined")
        defined |= local
    return problems


def test_the_viewer_script_has_no_module_level_use_before_define():
    assert module_level_use_before_define(VIEW.read_text("utf-8")) == []


def test_the_use_before_define_check_catches_the_feas_head_bug():
    broken = 'BANNER = (FEAS_HEAD if TOUR_MODE == "x" else [])\nTOUR_MODE = "x"\n'
    probs = module_level_use_before_define(broken)
    assert any("'FEAS_HEAD'" in p for p in probs) and any("'TOUR_MODE'" in p for p in probs)
    assert module_level_use_before_define('TOUR_MODE = "x"\nFEAS_HEAD = []\nBANNER = (FEAS_HEAD if TOUR_MODE == "x" else [])\n') == []


def test_every_tour_mode_head_is_defined_before_the_banner_is_chosen():
    src = VIEW.read_text("utf-8")
    assert src.index("FEAS_HEAD = [") < src.index("BANNER = (")
    for head in ("LEGACY_HEAD", "CANDIDATE04_HEAD", "COMBINED_HEAD", "GARMENT_HEAD"):
        assert src.index(f"{head} = ") < src.index("BANNER = (")


@pytest.mark.blender
def test_the_viewer_script_builds_its_tour_headless(tmp_path):
    """Needs the pinned Blender and a scene: skipped otherwise.  Runs tools/lordz_view_selftest.py, which loads the script and builds the tour items."""
    exe = Path(r"C:\Tools\Blender\4.5.12\blender.exe")
    scenes = sorted((ROOT.parent.parent / "builds/_work/lord-z-sale").glob("cuff-fit-*/diag-fit.blend"))
    if not exe.is_file() or not scenes:
        pytest.skip("pinned Blender or a cuff scene is absent")
    r = subprocess.run([str(exe), "-b", str(scenes[-1]), "--python", str(ROOT / "tools/lordz_view_selftest.py"), "--", "cuff_feasibility"], capture_output=True, text=True, timeout=600)
    assert "SELFTEST_OK" in r.stdout, (r.stdout + r.stderr)[-1500:]
