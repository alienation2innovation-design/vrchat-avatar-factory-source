"""SR-15 detector: a new tools/phase module whose name says rig / weights / joints / skin must open with a `supersedes:` header naming the existing stage it replaces and why that stage cannot run (the 2026-10-20 night rebuilt
rigging from zero beside blender_scripts/authoring/lb_rig and a recorded elbow lesson, and reproduced the recorded defect)."""
import re
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[3] / "tools" / "phase"
NAME = re.compile(r"(^|_)(rig|weights|joints|skin)(_|\.)", re.I)
EXEMPT = ("probe", "gate", "render", "check", "measure")      # read-only instruments are not stages


def missing_header(text: str) -> bool:
    return "supersedes:" not in text[:2500]


def offenders(root=TOOLS):
    out = []
    for p in sorted(root.glob("*.py")):
        if NAME.search(p.name) and not any(x in p.name for x in EXEMPT) and missing_header(p.read_text(encoding="utf-8", errors="replace")):
            out.append(p.name)
    return out


def test_every_rig_stage_names_what_it_supersedes():
    assert offenders() == []


def test_synthetic_module_without_a_header_is_caught(tmp_path):
    (tmp_path / "new_rig_builder.py").write_text('"""A fresh rig from zero."""\n', encoding="utf-8")
    (tmp_path / "ok_weights.py").write_text('"""supersedes: lb_rig/g2_weights.py because the shell attributes are absent."""\n', encoding="utf-8")
    (tmp_path / "s4_pose_render.py").write_text('"""render"""\n', encoding="utf-8")
    assert offenders(tmp_path) == ["new_rig_builder.py"]
