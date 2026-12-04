"""Derive unity/tests/EXPECTED-TESTS.txt from the test sources.

    python -m tools.af.unity_expected_tests           write it
    python -m tools.af.unity_expected_tests --check   exit 1 if it is stale

`tools.af.unity_tests.judge` passes a run only when every line of
EXPECTED-TESTS.txt is present and Passed in Unity's NUnit XML, so the list
must be the NUnit FULLNAMES exactly: `Namespace.Class.Method` for [Test] and
`Namespace.Class.Method("a","b")` for [TestCase] (NUnit 3 joins the
arguments with "," and quotes strings). Only simple string-literal TestCase
arguments are supported, on purpose: they make the fullnames predictable.

Convention the parser relies on (and refuses when broken): a test fixture is
declared `public class Name` (helpers are `sealed`/`static`), one namespace
per file region, every test method `public void Name(...)` preceded by its
[Test] / [TestCase(...)] attributes.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TESTS = REPO_ROOT / "unity" / "tests"
EXPECTED = TESTS / "EXPECTED-TESTS.txt"

NS = re.compile(r"^\s*namespace\s+([\w.]+)")
FIXTURE = re.compile(r"^\s*public\s+class\s+(\w+)")
ATTR_TEST = re.compile(r"\[Test\]")
ATTR_CASE = re.compile(r"\[TestCase\(([^)]*)\)\]")
METHOD = re.compile(r"^\s*public\s+void\s+(\w+)\s*\(")
STRING_ARGS = re.compile(r'^\s*"[^"\\]*"(\s*,\s*"[^"\\]*")*\s*$')

HEADER = """# The NUnit fullname of EVERY test in AvatarFactory.Bridge.Tests, as Unity
# reports it in the results XML. tools.af.unity_tests.judge passes a run only
# when each line here is present and Passed. GENERATED from the sources by
# `python -m tools.af.unity_expected_tests`; pytest fails when it is stale.
# The harness each group replaces: unity/tests/PORT-INVENTORY.md.
"""


def fullnames(tests_root: Path = TESTS) -> list:
    names = []
    for path in sorted(tests_root.rglob("*.cs")):
        ns, fixture, pending = None, None, []
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = NS.match(line)
            if m:
                ns, fixture = m.group(1), None
                continue
            m = FIXTURE.match(line)
            if m:
                fixture = m.group(1)
                continue
            if ATTR_TEST.search(line):
                pending.append(None)
            for args in ATTR_CASE.findall(line):
                if not STRING_ARGS.match(args):
                    raise SystemExit("%s:%d: only string-literal TestCase arguments are supported: %s" % (path, n, args))
                pending.append(",".join(a.strip() for a in args.split(",")))
            m = METHOD.match(line)
            if m and pending:
                if fixture is None:
                    raise SystemExit("%s:%d: test method %s outside a `public class` fixture" % (path, n, m.group(1)))
                base = ".".join(x for x in (ns, fixture, m.group(1)) if x)
                names += [base if a is None else "%s(%s)" % (base, a) for a in pending]
                pending = []
    dupes = sorted({x for x in names if names.count(x) > 1})
    if dupes:
        raise SystemExit("duplicate test fullnames: %s" % dupes)
    return names


def render(names: list) -> str:
    return HEADER + "".join(n + "\n" for n in names)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    text = render(fullnames())
    current = EXPECTED.read_text(encoding="utf-8").replace("\r\n", "\n") if EXPECTED.is_file() else None
    if "--check" in argv:
        if current != text:
            print("STALE: regenerate with python -m tools.af.unity_expected_tests")
            return 1
        print("EXPECTED-TESTS.txt is current (%d tests)" % len(fullnames()))
        return 0
    EXPECTED.write_text(text, encoding="utf-8", newline="\n")
    print("wrote %d test fullnames to %s" % (len(fullnames()), EXPECTED.relative_to(REPO_ROOT).as_posix()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
