"""Every unity/bridge/*.cs file is compiled into ONE Unity assembly, most of
them as `partial class Bridge` in namespace AvatarFactory. A nested type
declared in two files is a compile error (CS0102) that no per-file C#
harness sees: 2026-09-28, TPoseReference.cs and MotionProbe.cs each added a
`LocalSnapshot` from separate lanes, each lane's harness compiled green,
and the integrated Unity project refused to compile -- the Unity re-verify
of e98e90a6 died at `assemble` with "The type 'Bridge' already contains a
definition for 'LocalSnapshot'".
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

BRIDGE = Path(__file__).resolve().parents[3] / "unity" / "bridge"
DECL = re.compile(r"^\s*(?:(?:public|private|internal|protected|static|sealed|abstract|readonly|partial)\s+)*"
                  r"(?:class|struct|enum|interface)\s+(\w+)", re.M)


def _declared(text):
    # comments can mention types; strip // and /* */ first
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return set(DECL.findall(text)) - {"Bridge"}      # Bridge itself is partial by design


def duplicates(files):
    where = defaultdict(list)
    for f in files:
        for name in _declared(f.read_text(encoding="utf-8-sig")):
            where[name].append(f.name)
    return {n: fs for n, fs in where.items() if len(fs) > 1}


def test_no_type_name_is_declared_in_two_bridge_files():
    files = sorted(BRIDGE.glob("*.cs"))
    assert files
    assert duplicates(files) == {}


def test_the_checker_catches_the_2026_09_28_collision(tmp_path):
    a = tmp_path / "A.cs"
    b = tmp_path / "B.cs"
    a.write_text("namespace AvatarFactory { public static partial class Bridge {\n"
                 "    private sealed class LocalSnapshot { } } }\n", encoding="utf-8")
    b.write_text("namespace AvatarFactory { public static partial class Bridge {\n"
                 "    private struct LocalSnapshot { } } }\n", encoding="utf-8")
    assert duplicates([a, b]) == {"LocalSnapshot": ["A.cs", "B.cs"]}
