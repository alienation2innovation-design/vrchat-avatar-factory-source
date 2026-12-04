"""Merge the third-party skill harvest groups into ONE validated matrix (Mission B-2; documentation/specification only).

Reads the research agents' group files (`af-skill-harvest/1`), validates every document and row against schema/af-skill-harvest-1.schema.json, applies the completeness
rules below, and writes docs/afgen/third-party-skill-harvest.json and .md. It installs nothing, executes no upstream content and enables no skill.

Completeness rules (each refused, never warned):
  * every repo pins a full 40-hex commit SHA, names an SPDX licence and says whether copying is permitted;
  * every row's commit_sha equals its repo's pinned commit_sha, and its repo_url is a pinned repo;
  * an ADAPT row names a receiving internal skill, at least one test required before it becomes canonical, and a repo whose licence permits adaptation
    (an unlicensed or no-copy repo can only be RESEARCH_ONLY or REJECT);
  * a RESEARCH_ONLY or REJECT row carries a reason;
  * a row whose conflicts include unrestricted_execution, remote_acquisition, publishing_boundary or default_ports cannot be ADAPT unless it states what is
    removed in the adaptation (the conflict is then recorded as `removed_in_adaptation`).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCHEMA = REPO / "schema" / "af-skill-harvest-1.schema.json"
HARD_CONFLICTS = {"unrestricted_execution", "remote_acquisition", "publishing_boundary", "default_ports"}


class HarvestRefused(Exception):
    pass


def apply_overrides(doc: dict, overrides: dict) -> list:
    """Attach the Lead's `removed_in_adaptation` to the rows they name. Returns problems: an override that matches no row, or two, is refused."""
    out = []
    for o in overrides.get("overrides", []):
        hits = [r for r in doc["rows"] if r.get("repo_url") == o.get("repo_url") and r.get("upstream_skill") == o.get("upstream_skill")]
        if len(hits) != 1:
            out.append("override for %r / %r matches %d rows (must match exactly 1)" % (o.get("repo_url"), o.get("upstream_skill"), len(hits)))
            continue
        hits[0]["removed_in_adaptation"] = o.get("removed_in_adaptation")
    return out


def merge(groups: list) -> dict:
    repos, rows = [], []
    for g in groups:
        repos += g.get("repos") or []
        rows += g.get("rows") or []
    return {"schema": "af-skill-harvest/1", "repos": repos, "rows": rows}


def problems(doc: dict) -> list:
    from jsonschema import Draft202012Validator
    out = []
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    for e in sorted(Draft202012Validator(schema).iter_errors(doc), key=lambda e: list(e.path)):
        out.append("schema: %s: %s" % ("/".join(map(str, e.path)) or "<root>", e.message))
    pinned = {r["repo_url"]: r for r in doc.get("repos", []) if isinstance(r, dict) and r.get("repo_url")}
    for i, r in enumerate(doc.get("rows", [])):
        where = f"rows[{i}] ({r.get('repo_url', '?').rsplit('/', 1)[-1]}:{r.get('upstream_skill', '?')})"
        repo = pinned.get(r.get("repo_url"))
        if repo is None:
            out.append(f"{where}: repo_url is not a pinned repo")
            continue
        if r.get("commit_sha") != repo.get("commit_sha"):
            out.append(f"{where}: commit_sha differs from the repo's pinned commit")
        disp = r.get("disposition")
        if disp in ("RESEARCH_ONLY", "REJECT") and len(str(r.get("disposition_reason") or "").strip()) < 8:
            out.append(f"{where}: {disp} needs a reason")
        if disp == "ADAPT":
            if not r.get("receiving_skill"):
                out.append(f"{where}: ADAPT names no receiving skill")
            if not r.get("tests_required_before_canonical"):
                out.append(f"{where}: ADAPT names no tests required before canonical")
            if repo.get("license_spdx") in (None, "", "NONE", "NOASSERTION", "UNLICENSED") or repo.get("copy_permitted") is False:
                out.append(f"{where}: ADAPT from a repo whose licence does not permit copying/adaptation")
            hard = sorted({c.get("conflicts_with") for c in r.get("conflicting_assumptions", [])} & HARD_CONFLICTS)
            if hard and not r.get("removed_in_adaptation"):
                out.append(f"{where}: ADAPT carries hard conflicts {hard} without `removed_in_adaptation` saying what the adaptation drops")
    return out


def markdown(doc: dict) -> str:
    rows = doc["rows"]
    c = Counter(r["disposition"] for r in rows)
    L = ["# Third-party skill harvest -- integration matrix (Lead; DOCUMENTATION ONLY)", "",
         "Nothing here installs, enables or executes any upstream skill. Upstream content is untrusted data; every method is restated, no command is copied. "
         "Reviewed by Codex before any skill is enabled.", "",
         f"Rows: {len(rows)}  |  ADAPT {c.get('ADAPT', 0)}  |  RESEARCH_ONLY {c.get('RESEARCH_ONLY', 0)}  |  REJECT {c.get('REJECT', 0)}", "",
         "## Pinned repositories", "", "| repo | commit | licence | attribution | copy permitted | files reviewed |", "|---|---|---|---|---|---|"]
    for r in doc["repos"]:
        L.append(f"| {r['repo_url']} | `{r['commit_sha']}` | {r['license_spdx']} | {'required' if r['attribution_required'] else 'no'} | "
                 f"{'yes' if r['copy_permitted'] else 'NO'} | {len(r['files_reviewed'])} |")
    L += ["", "## Rows", "", "| disposition | upstream skill | repo | receiving skill | conflicts | reason | tests required |", "|---|---|---|---|---|---|---|"]
    order = {"ADAPT": 0, "RESEARCH_ONLY": 1, "REJECT": 2}
    for r in sorted(rows, key=lambda r: (order[r["disposition"]], r["repo_url"], r["upstream_skill"])):
        conf = ", ".join(sorted({x["conflicts_with"] for x in r["conflicting_assumptions"]})) or "-"
        tests = "; ".join(r["tests_required_before_canonical"]) or "-"
        reason = str(r["disposition_reason"]).replace("|", "/")
        if r.get("removed_in_adaptation"):
            reason += " **Dropped in adaptation:** " + str(r["removed_in_adaptation"]).replace("|", "/")
        L.append("| %s | %s | %s | %s | %s | %s | %s |" % (r["disposition"], r["upstream_skill"], r["repo_url"].rsplit("/", 1)[-1], r.get("receiving_skill") or "-",
                                                         conf, reason, tests.replace("|", "/")))
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("groups", nargs="+", help="group JSON files written by the research agents")
    ap.add_argument("--out-dir", default=str(REPO / "docs" / "afgen"))
    ap.add_argument("--overrides", help="Lead overrides file (af-harvest-overrides/1) naming what an ADAPT row with a hard conflict drops")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    doc = merge([json.loads(Path(p).read_text(encoding="utf-8")) for p in a.groups])
    bad = apply_overrides(doc, json.loads(Path(a.overrides).read_text(encoding="utf-8"))) if a.overrides else []
    bad += problems(doc)
    if bad:
        print("REFUSED: the harvest matrix has %d problem(s):" % len(bad), file=sys.stderr)
        for b in bad:
            print("  - " + b, file=sys.stderr)
        return 1
    if a.check_only:
        print(json.dumps({"ok": True, "rows": len(doc["rows"]), "repos": len(doc["repos"])}))
        return 0
    out = Path(a.out_dir)
    (out / "third-party-skill-harvest.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "third-party-skill-harvest.md").write_text(markdown(doc), encoding="utf-8")
    print(json.dumps({"ok": True, "rows": len(doc["rows"]), "repos": len(doc["repos"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
