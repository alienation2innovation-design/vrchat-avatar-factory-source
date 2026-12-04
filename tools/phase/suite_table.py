"""K5.1: the ours-vs-pre-existing attribution table from two COMPLETED, no-maxfail full-suite runs (HEAD snapshot and base-commit snapshot).  pytest -rfE output is parsed for FAILED/ERROR node ids and the summary line;
a node that fails on HEAD and also on the base commit is PRE-EXISTING; one that fails only on HEAD is OURS (or an interaction with the snapshot environment, which is stated); one that fails only on base was fixed.

    python -m tools.phase.suite_table <head.txt> <base.txt> <out.md> [--head-sha X --base-sha Y]
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

_SUM = re.compile(r"=+ (?:(\d+) failed, )?(?:(\d+) passed)?(?:, )?(?:(\d+) skipped)?(?:, )?(?:(\d+) xfailed)?(?:, )?(?:\d+ warnings?)?(?:, )?(?:(\d+) errors?)? in ([\d.]+)s \(([\d:]+)\) =+")


def parse(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    fails = {}
    for line in text.splitlines():
        m = re.match(r"^(FAILED|ERROR) (\S+?)(?: - .*)?$", line)
        if m:
            fails[m.group(2)] = m.group(1)
    summary = None
    for line in reversed(text.splitlines()):
        if " in " in line and ("passed" in line or "failed" in line) and line.strip().startswith("=") or re.search(r"\d+ (passed|failed).* in [\d.]+s", line):
            summary = line.strip("= ").strip()
            break
    return fails, summary


def table(head, base, head_sha="HEAD", base_sha="base"):
    hf, hs = parse(head)
    bf, bs = parse(base)
    pre = sorted(set(hf) & set(bf))
    ours = sorted(set(hf) - set(bf))
    fixed = sorted(set(bf) - set(hf))
    top = lambda ids: Counter(i.split("::")[0] for i in ids).most_common(12)
    out = [f"# Suite attribution (K5.1)", "", f"| run | commit | result |", "|---|---|---|", f"| HEAD snapshot | {head_sha} | {hs} |", f"| base snapshot | {base_sha} | {bs} |", "",
           f"| class | count |", "|---|---|", f"| failing on HEAD and on base (pre-existing) | {len(pre)} |", f"| failing on HEAD only (OURS or snapshot-environment interaction) | {len(ours)} |", f"| failing on base only (fixed since) | {len(fixed)} |", ""]
    for title, ids in (("OURS (HEAD only)", ours), ("Fixed (base only)", fixed)):
        out += [f"## {title}", ""] + ([f"- `{i}` ({hf.get(i) or bf.get(i)})" for i in ids[:60]] or ["- none"]) + ([f"- ... and {len(ids) - 60} more"] if len(ids) > 60 else []) + [""]
    out += ["## Pre-existing failures by file (top 12)", ""] + [f"- {f}: {n}" for f, n in top(pre)] + [""]
    return "\n".join(out), {"pre": pre, "ours": ours, "fixed": fixed}


if __name__ == "__main__":
    a = sys.argv
    hs = a[a.index("--head-sha") + 1] if "--head-sha" in a else "HEAD"
    bs = a[a.index("--base-sha") + 1] if "--base-sha" in a else "base"
    md, _ = table(a[1], a[2], hs, bs)
    Path(a[3]).write_text(md, encoding="utf-8")
    print(md[:1500])
