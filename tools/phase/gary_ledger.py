"""The Gary-decisions ledger (contracts/pipeline/gary-decisions.json -> docs/GARY-DECISIONS.md).

  load / problems       the ledger grammar: classes, dates, plain words, evidence that exists, delegation cited
  open_rows             AWAITING_GARY rows and DECIDED_WITHOUT_AUTHORITY rows (those wait for his retroactive bless-or-change)
  stale_rows            an open row whose newest of since / resurfaced is older than 7 days (the REGION-AUTHORING-STANDARD failure mode)
  uncovered_markers     a PENDING_GARY-style marker in a scanned contract with no ledger row covering the file
  policy_problems       a spend / network policy file whose pinned hash differs from the row that declares it
  surfacing_section     the text every report and plan brief prints: open count, per class, the three oldest
  report_format_problems  a report from the effective date on that omits the section
  CLI                   python -m tools.phase.gary_ledger surface | resurface --where X | render | pin | check
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "contracts" / "pipeline" / "gary-decisions.json"
DOC = ROOT / "docs" / "GARY-DECISIONS.md"
CLASSES = ("AWAITING_GARY", "DECIDED_UNDER_DELEGATION", "DECIDED_WITHOUT_AUTHORITY")
OPEN_CLASSES = ("AWAITING_GARY", "DECIDED_WITHOUT_AUTHORITY")
SECTION_HEADER = "## Awaiting Gary"
REPORT_EFFECTIVE = date(2026, 10, 22)
REPORT_GLOBS = ("docs/handoffs/*REPORT*.md", "docs/handoffs/*report*.md", "docs/handoffs/*MORNING*.md")


def load(path: Path = LEDGER) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _d(s) -> date:
    return date.fromisoformat(s)


def last_touch(row: dict) -> date:
    days = [_d(row["since"])] + [_d(r["date"]) for r in row.get("resurfaced", [])]
    return max(days)


def open_rows(led: dict) -> list:
    return [r for r in led["rows"] if r["class"] in OPEN_CLASSES and not r.get("resolved")]


def problems(led: dict, root: Path = ROOT) -> list:
    out, seen = [], set()
    for r in led["rows"]:
        rid = r.get("id", "?")
        if rid in seen:
            out.append(f"{rid}: duplicate id")
        seen.add(rid)
        if r.get("class") not in CLASSES:
            out.append(f"{rid}: class {r.get('class')!r} is not one of {CLASSES}")
            continue
        for k in ("title", "plain", "since", "evidence"):
            if not r.get(k):
                out.append(f"{rid}: missing {k}")
        try:
            _d(r["since"])
        except Exception:  # noqa: BLE001
            out.append(f"{rid}: since is not an ISO date")
        if r["class"] == "AWAITING_GARY" and not (r.get("if_yes") and r.get("if_no")):
            out.append(f"{rid}: an AWAITING_GARY row says what yes and what no changes (if_yes, if_no)")
        if r["class"] == "DECIDED_UNDER_DELEGATION" and not r.get("delegation"):
            out.append(f"{rid}: DECIDED_UNDER_DELEGATION cites its grant (delegation)")
        if r["class"] == "DECIDED_WITHOUT_AUTHORITY" and not (r.get("bless_or_change") and r.get("if_yes") and r.get("if_no")):
            out.append(f"{rid}: DECIDED_WITHOUT_AUTHORITY says what to bless or change, and what yes and no do")
        if r.get("resolved") and not (r["resolved"].get("resolution") and r["resolved"].get("text") and r["resolved"].get("date")):
            out.append(f"{rid}: a resolved row records resolution, text and date")
        for e in r.get("evidence", []):
            if e.startswith("chronicle:") or re.fullmatch(r"[0-9a-f]{7,40}", e):
                continue
            if not (root / e).exists():
                out.append(f"{rid}: evidence {e} does not exist")
        for g in r.get("covers", []):
            if not (root / g).exists():
                out.append(f"{rid}: covers {g} which does not exist")
    return out


def stale_rows(led: dict, today: date = None) -> list:
    today = today or date.today()
    n = led.get("staleness_days", 7)
    return [(r["id"], (today - last_touch(r)).days) for r in open_rows(led) if (today - last_touch(r)).days > n]


def uncovered_markers(led: dict, root: Path = ROOT) -> list:
    cfg = led["marker_scan"]
    covered = {g for r in led["rows"] for g in r.get("covers", [])}
    waived = {w["file"] for w in cfg.get("waivers", [])}
    pat = re.compile("|".join(re.escape(t) for t in cfg["tokens"]))
    out = []
    for base in cfg["roots"]:
        for p in sorted((root / base).rglob("*.json")):
            rel = p.relative_to(root).as_posix()
            if any(part in rel for part in cfg.get("skip_path_parts", [])):
                continue
            if rel in covered or rel in waived or any(fnmatch.fnmatch(rel, c) for c in covered):
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except Exception:  # noqa: BLE001
                continue
            if pat.search(text):
                out.append(rel)
    return out


def policy_hash(path: Path) -> str:
    """Hash of the policy VALUES (caps, hosts, standing authorisations), not of the prose."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    canon = json.dumps({"providers": doc.get("providers", doc), "authorisations": doc.get("authorisations", [])}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()


def policy_problems(led: dict, root: Path = ROOT) -> list:
    out = []
    pinned = {}
    for r in led["rows"]:
        pin = r.get("policy_pin")
        if pin and r["class"] in ("DECIDED_UNDER_DELEGATION", "DECIDED_WITHOUT_AUTHORITY"):
            pinned.setdefault(pin["file"], []).append((r["id"], pin["sha256"]))
    for f in led.get("policy_files", []):
        if f not in pinned:
            out.append(f"{f}: a spend/network policy file needs a DECIDED_* ledger row with a policy_pin")
            continue
        cur = policy_hash(root / f)
        for rid, sha in pinned[f]:
            if sha != cur:
                out.append(f"{f}: policy values changed (now {cur[:12]}, row {rid} pins {sha[:12]}); add or update the delegation row in the same commit")
    return out


def surfacing_section(led: dict = None, today: date = None) -> str:
    led = led or load()
    today = today or date.today()
    rows = open_rows(led)
    by = {c: sum(1 for r in rows if r["class"] == c) for c in OPEN_CLASSES}
    flagged = sorted((r for r in rows if r["class"] == "DECIDED_WITHOUT_AUTHORITY"), key=lambda r: r["since"])
    waiting = sorted((r for r in rows if r["class"] == "AWAITING_GARY"), key=lambda r: r["since"])
    lines = [f"{SECTION_HEADER} (docs/GARY-DECISIONS.md)",
             f"{len(rows)} open: {by['AWAITING_GARY']} awaiting your word, {by['DECIDED_WITHOUT_AUTHORITY']} decided without your authority (bless or change, listed first)."]
    for r in (flagged + waiting)[:3]:
        flag = "FLAGGED " if r["class"] == "DECIDED_WITHOUT_AUTHORITY" else ""
        lines.append(f"  - {flag}{r['id']} since {r['since']} ({(today - _d(r['since'])).days} d): {r['title']}")
    return "\n".join(lines)


def report_format_problems(text: str) -> list:
    if SECTION_HEADER not in text:
        return [f"report omits the '{SECTION_HEADER}' section (count + three oldest open ledger rows)"]
    body = text.split(SECTION_HEADER, 1)[1]
    if not re.search(r"\b\d+ open\b", body):
        return ["the Awaiting Gary section carries no open count"]
    return []


def report_files(root: Path = ROOT) -> list:
    out = []
    for g in REPORT_GLOBS:
        for p in root.glob(g):
            m = re.search(r"(\d{4})-(\d{2})-(\d{2})", p.name)
            if m and date(int(m[1]), int(m[2]), int(m[3])) >= REPORT_EFFECTIVE:
                out.append(p)
    return sorted(set(out))


def render_md(led: dict) -> str:
    L = ["# Gary decisions ledger", "",
         "Rendered from `contracts/pipeline/gary-decisions.json` by `python -m tools.phase.gary_ledger render`; edit the JSON, never this file.",
         "Created 2026-10-21 on Gary's words: \"we implemented all of this without no one telling me to approve anything. there must be a ton to this automation that you left unapproved by me.\"", "",
         "## Rules",
         "- Every morning report, session report and plan brief prints the open rows (count and the three oldest). A report dated 2026-10-22 or later without the section fails `tests/unit/pipeline/test_gary_ledger.py`.",
         "- An open row not touched (created or re-surfaced) for more than 7 days fails the register test. `python -m tools.phase.gary_ledger resurface --where <report>` records the re-surface.",
         "- Anything new that needs Gary's word gets its row in the same commit that creates the wait. A PENDING_GARY-style marker in a scanned contract with no row fails the test.",
         "- A spend, network or publishing policy value set under delegation gets a DECIDED_* row with a `policy_pin` in the same commit; changing contracts/spend.json without updating the row fails the test.", ""]
    rows = led["rows"]
    counts = {c: sum(1 for r in rows if r["class"] == c) for c in CLASSES}
    L += ["## Counts", "", "| class | rows |", "|---|---|"] + [f"| {c} | {counts[c]} |" for c in CLASSES] + [f"| total | {len(rows)} |", "", f"Open now: {len(open_rows(led))}; closed by resolution: {sum(1 for x in rows if x.get('resolved'))}.", ""]
    closed = [x for x in rows if x.get("resolved")]
    titles = {"DECIDED_WITHOUT_AUTHORITY": "Decided without authority (bless or change first)", "AWAITING_GARY": "Awaiting Gary", "DECIDED_UNDER_DELEGATION": "Decided under delegation (visible, not waiting)"}
    for c in ("DECIDED_WITHOUT_AUTHORITY", "AWAITING_GARY", "DECIDED_UNDER_DELEGATION"):
        L += [f"## {titles[c]}", ""]
        for r in sorted((x for x in rows if x["class"] == c and not x.get("resolved")), key=lambda x: (x["since"], x["id"])):
            L.append(f"### {r['id']} {r['title']}")
            L.append(f"- **What it is:** {r['plain']}")
            if r.get("if_yes"):
                L.append(f"- **Yes changes:** {r['if_yes']}")
            if r.get("if_no"):
                L.append(f"- **No changes:** {r['if_no']}")
            if r.get("on_garys_clock"):
                L.append(f"- **Clock:** {r['on_garys_clock']}")
            if r.get("bless_or_change"):
                L.append(f"- **Your call:** {r['bless_or_change']}")
            if r.get("delegation"):
                L.append(f"- **Delegation:** {r['delegation']}")
            L.append(f"- **Waiting since:** {r['since']}")
            for rs in r.get("resurfaced", []):
                L.append(f"- **Re-surfaced:** {rs['date']} in {rs['where']}")
            L.append("- **Evidence:** " + "; ".join(f"`{e}`" for e in r["evidence"]))
            L.append("")
    L += ["## Closed by Gary's adoption (2026-10-21, Chronicle lord-z seq 450)", ""]
    for r in sorted(closed, key=lambda x: x["id"]):
        z = r["resolved"]
        L.append(f"- **{r['id']} {r['title']}** -- {z['resolution']}: {z['text']}")
    L.append("")
    return "\n".join(L).rstrip() + "\n"


def brief() -> str:
    try:
        return surfacing_section()
    except Exception as exc:  # noqa: BLE001 -- the brief must speak
        return f"{SECTION_HEADER}: LEDGER UNREADABLE ({type(exc).__name__}: {exc})"


STANDARD = ROOT / "docs" / "REGION-AUTHORING-STANDARD.md"


def standard_line() -> str:
    """The ratified production process, printed at the plan gate for every domain and avatar."""
    try:
        head = STANDARD.read_text(encoding="utf-8")[:600]
        status = "RATIFIED" if "status: RATIFIED" in head else "NOT RATIFIED"
    except OSError:
        status = "UNREADABLE"
    return (f"PROCESS (docs/REGION-AUTHORING-STANDARD.md, {status}): authority binding -> domain recipe -> hard checks -> fidelity vs authority "
            "-> fit/integration -> bakes -> full-size judge -> empty-deviation queue.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gary_ledger")
    ap.add_argument("verb", choices=("surface", "resurface", "render", "pin", "check"))
    ap.add_argument("--where", default="")
    a = ap.parse_args(argv)
    led = load()
    if a.verb == "surface":
        print(surfacing_section(led))
    elif a.verb == "resurface":
        if not a.where:
            print("resurface needs --where <report or brief>")
            return 2
        for r in open_rows(led):
            r.setdefault("resurfaced", []).append({"date": date.today().isoformat(), "where": a.where})
        LEDGER.write_text(json.dumps(led, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        DOC.write_text(render_md(led), encoding="utf-8", newline="\n")
        print(surfacing_section(led))
    elif a.verb == "render":
        DOC.write_text(render_md(led), encoding="utf-8", newline="\n")
        print(f"wrote {DOC}")
    elif a.verb == "pin":
        h = policy_hash(ROOT / "contracts" / "spend.json")
        for r in led["rows"]:
            if r.get("policy_pin"):
                r["policy_pin"]["sha256"] = h
        LEDGER.write_text(json.dumps(led, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(h)
    else:
        probs = problems(led) + [f"stale: {s}" for s in stale_rows(led)] + [f"uncovered marker: {m}" for m in uncovered_markers(led)] + policy_problems(led)
        print("\n".join(probs) or "ledger OK")
        return 1 if probs else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
