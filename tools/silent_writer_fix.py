"""H4: give every SILENT blend writer a stage report: after each `save_as_mainfile(...)` statement insert `stage_report.write_stage_report(<path>, stage=<stem>)`, import the helper at the top, and py_compile the
result.   python -m tools.silent_writer_fix <list.txt> [--apply]"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def plan(rel: str):
    p = REPO / rel
    src = p.read_text("utf-8")
    tree = ast.parse(src)
    lines = src.split("\n")
    sites = []
    for st in ast.walk(tree):
        if not isinstance(st, ast.stmt):
            continue
        for call in ast.walk(st):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "save_as_mainfile":
                # the innermost statement containing the call whose body does not itself contain it
                if any(isinstance(c, ast.stmt) and c is not st and any(x is call for x in ast.walk(c)) for c in ast.walk(st)):
                    continue
                arg = next((k.value for k in call.keywords if k.arg == "filepath"), call.args[0] if call.args else None)
                if arg is None:
                    return None, "save_as_mainfile without a filepath"
                sites.append((st.end_lineno, st.col_offset, ast.get_source_segment(src, arg), st))
    if not sites:
        return None, "no save_as_mainfile statement found"
    dedup = {}
    for end, col, expr, st in sites:
        dedup[end] = (end, col, expr, st)
    return (src, tree, lines, sorted(dedup.values(), key=lambda t: -t[0])), None


def apply(rel: str, write: bool):
    pl, why = plan(rel)
    if pl is None:
        return False, why
    src, tree, lines, sites = pl
    stem = Path(rel).stem
    depth = len(Path(rel).parts) - 1
    for end, col, expr, st in sites:
        if isinstance(st, (ast.If, ast.For, ast.While, ast.With, ast.Try, ast.FunctionDef)):
            return False, "save_as_mainfile sits in a compound statement header"
        lines.insert(end, " " * col + f"_sr_stage_report.write_stage_report(_SRPath({expr}), stage={stem!r})")
    # imports after the last leading top-level import
    last = 0
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) or (isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant)):
            last = node.end_lineno
        elif last:
            break
    block = ["import sys as _sr_sys", "from pathlib import Path as _SRPath",
             f"_SR_REPO = _SRPath(__file__).resolve().parents[{depth}]",
             "if str(_SR_REPO) not in _sr_sys.path:", "    _sr_sys.path.insert(0, str(_SR_REPO))",
             "from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402"]
    lines[last:last] = block
    out = "\n".join(lines)
    compile(out, rel, "exec")
    if write:
        (REPO / rel).write_text(out, "utf-8", newline="\n")
    return True, f"{len(sites)} save site(s)"


if __name__ == "__main__":
    names = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    ok = 0
    for n in names:
        res, msg = apply(n, "--apply" in sys.argv)
        ok += bool(res)
        print("OK  " if res else "SKIP", n, msg)
    print(ok, "of", len(names))
