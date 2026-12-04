"""VRChat rank numbers come from the dated contract, never from a literal (rules-register SR-12, learning-loop E7).

Scans factory/ and tools/ for a rank budget literal (32000, 70000, 7500, 10000, 15000, 20000) as a code number on a line in a
rank context (triangle / poly / poor / medium / excellent / quest / mobile / ceiling / budget).  Heuristic: a literal on a line
with none of those words (e.g. wholecharacter.py's `or 70000`) is not caught.  The contract
file itself and docs are exempt.  Pre-existing offenders are frozen in LEGACY_OFFENDERS by (file, count): that ledger
may only SHRINK; a new offender, or a legacy file gaining one, fails.
"""
import io
import json
import re
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONTRACT = ROOT / "contracts" / "vrchat" / "performance-ranks-2026-04-21.json"
LITERAL = re.compile(r"^(32_?000|70_?000|7_?500|10_?000|15_?000|20_?000)$")
CONTEXT = re.compile(r"triang|\btris\b|poly|\bpoor\b|medium|excellent|\bquest\b|mobile|ceiling|budget", re.I)

#: pre-existing hardcoded rank literals (found 2026-10-20 when this detector landed); migrate to the contract and delete entries.
LEGACY_OFFENDERS = {
    "factory/components/budget.py": 1,
    "factory/components/foundation.py": 1,
    "factory/components/interfacecontract.py": 1,
    "factory/motion/gates.py": 2,
    "factory/qa/repaireligibility.py": 1,
}


def scan_text(text: str):
    """NUMBER tokens only, so docstrings, comments and prose strings never match; context is the token's source line."""
    lines = text.splitlines()
    hits = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.NUMBER and LITERAL.match(tok.string):
                line = lines[tok.start[0] - 1]
                if CONTEXT.search(line):
                    hits.append((tok.start[0], line.strip()))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return hits


def scan_tree(roots, base=ROOT):
    found = {}
    for r in roots:
        for p in sorted((base / r).rglob("*.py")):
            hits = scan_text(p.read_text(encoding="utf-8", errors="replace"))
            if hits:
                found[p.relative_to(base).as_posix()] = hits
    return found


def test_contract_has_dated_pc_and_mobile_tables():
    c = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert c["source_url"].startswith("https://creators.vrchat.com/") and c["page_dated"] == "2026-04-21" and c["verified"] == "2026-10-20"
    assert c["pc"]["triangles"] == [32000, 70000, 70000, 70000]
    assert c["mobile"]["triangles"] == [7500, 10000, 15000, 20000]


def test_no_new_hardcoded_rank_literals_outside_the_contract():
    found = scan_tree(["factory", "tools"])
    new = {f: h for f, h in found.items() if len(h) > LEGACY_OFFENDERS.get(f, 0)}
    assert not new, "hardcoded VRChat rank literals (read contracts/vrchat/performance-ranks-*.json instead): " + json.dumps(new, indent=1)
    stale = [f for f, n in LEGACY_OFFENDERS.items() if len(found.get(f, [])) < n]
    assert not stale, f"legacy ledger is stale, shrink it: {stale}"


def test_synthetic_hardcoded_70000_rank_gate_fails(tmp_path):
    (tmp_path / "factory").mkdir()
    (tmp_path / "factory" / "bad_gate.py").write_text("def gate(tris):\n    return tris <= 70000  # PC Poor triangle rank\n", encoding="utf-8")
    (tmp_path / "factory" / "ok_gate.py").write_text("def gate(tris, c):\n    return tris <= c['pc']['triangles'][3]\n", encoding="utf-8")
    found = scan_tree(["factory"], base=tmp_path)
    assert list(found) == ["factory/bad_gate.py"]
