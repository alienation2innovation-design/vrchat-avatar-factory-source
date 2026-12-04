"""The AF lane ledger, derived from evidence rather than from reports.

WHY THIS IS GENERATED AND NOT WRITTEN. A hand-maintained ledger records
what the Lead BELIEVED about a lane, and the belief is usually sourced
from the lane's own report -- which is the one thing that must not be
the evidence. Everything below comes from the manifest, the filesystem,
`result.json`'s machine-readable fields, and git.

WHAT EACH COLUMN IS MEASURED FROM, so a reader can distrust the right
thing:

  assignment    the manifest's own owned_paths and required_outputs.
  state         `builds/_agents/<id>/task.state.json`, the broker's
                record, plus whether the required outputs are on disk.
  deliverables  the files themselves, hashed here, NOT the `deliverables`
                map a lane wrote about itself. A hash that disagrees with
                the lane's claim is reported as a DISAGREEMENT rather
                than silently preferring either one.
  verification  the `tests` array's exit codes. An exit code of 0 that a
                lane recorded is still the lane's claim; it is labelled
                CLAIMED for that reason. What is not a claim is whether
                the Lead's own integration run passed, and that lives in
                the commit trail.
  integration   whether the lane's content is reachable from HEAD. NOTE:
                a cherry-pick makes the CONTENT present while leaving the
                lane's own commit unreachable, so `git merge-base
                --is-ancestor` alone reports a false OPEN. Both signals
                are shown and neither is collapsed into the other.

Usage:
    python -m tools.af.ledger [--milestone AF-R14] [--out <path>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _git(*args: str) -> tuple[int, str]:
    r = subprocess.run(["git", "-C", str(REPO), *args],
                       capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def _sha256(p: Path) -> str | None:
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return None


def _manifests(milestone: str | None):
    for f in sorted((REPO / "agents" / "tasks").glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "owned_paths" not in d:          # not a lane manifest
            continue
        if milestone and d.get("milestone") != milestone:
            continue
        yield d


def lane_row(m: dict) -> dict:
    tid = m.get("task_id") or "?"
    ns = REPO / "builds" / "_agents" / tid

    broker = None
    try:
        broker = json.loads(
            (ns / "task.state.json").read_text(encoding="utf-8")).get("state")
    except Exception:
        pass

    required = list(m.get("required_outputs") or [])
    present = [p for p in required if (REPO / p).exists()]
    missing = [p for p in required if not (REPO / p).exists()]

    result, tests, outcome, claimed = None, [], None, {}
    rp = ns / "result.json"
    if rp.exists():
        try:
            result = json.loads(rp.read_text(encoding="utf-8"))
            outcome = result.get("outcome")
            tests = result.get("tests") or []
            claimed = result.get("deliverables") or {}
        except Exception:
            outcome = "UNREADABLE result.json"

    # Deliverables: hash them ourselves and compare with the lane's claim.
    deliverables = []
    for path, claim in sorted(claimed.items()):
        actual = _sha256(REPO / path)
        if actual is None:
            verdict = "ABSENT"
        elif actual == claim:
            verdict = "MATCH"
        else:
            verdict = "DISAGREEMENT"
        deliverables.append({"path": path, "verdict": verdict,
                             "claimed": claim, "actual": actual})

    # Verification: the lane's own recorded exit codes, labelled as claims.
    #
    # `tests` is not one shape across the campaign. Some lanes record a
    # list of objects carrying `exit_code`; older ones record a list of
    # bare command STRINGS, which assert nothing about how they exited.
    # Those two must not render alike -- a string entry is a command
    # somebody says they ran, and treating it as a green run would be
    # exactly the worker-claim-as-evidence this file exists to avoid.
    structured = [t for t in tests if isinstance(t, dict)]
    unstructured = [t for t in tests if not isinstance(t, dict)]
    red = [t for t in structured if t.get("exit_code") not in (0, None)]
    if not tests:
        verification = "no tests recorded"
    elif unstructured and not structured:
        verification = (f"{len(unstructured)} command(s) NAMED, no exit code "
                        f"recorded — NOT EVIDENCE")
    else:
        verification = (f"{len(structured)} run(s), all exit 0 (CLAIMED)"
                        if not red else
                        f"{len(structured)} run(s), {len(red)} NON-ZERO EXIT "
                        f"(CLAIMED)")
        if unstructured:
            verification += f" + {len(unstructured)} un-coded"

    branch = m.get("branch")
    branch_ancestor = False
    branch_head = None
    if branch:
        rc, out = _git("rev-parse", "--verify", f"{branch}^{{commit}}")
        if rc == 0:
            branch_head = out[:12]
            branch_ancestor = _git("merge-base", "--is-ancestor",
                                   branch, "HEAD")[0] == 0

    # A cherry-pick leaves the branch unreachable but the content in.
    cherry = False
    if branch_head:
        rc, out = _git("log", "--oneline", "--grep",
                       f"cherry picked from commit {branch_head}", "-1")
        if rc == 0 and out.strip():
            cherry = True
    if not cherry and branch_head:
        rc, out = _git("log", "--all", "--oneline", "-1",
                       f"--grep=cherry picked from commit {branch_head}")
        cherry = bool(out.strip())

    # A lane that has not committed yet has branch == base, and base is
    # an ancestor of HEAD by construction -- so `--is-ancestor` says
    # MERGED for a lane that has produced nothing. That is the same
    # false-green shape this file exists to avoid, so the no-commit case
    # is separated before the ancestry question is asked at all.
    base_short = (m.get("base_sha") or "")[:12]
    if branch_head and branch_head == base_short:
        integration = "NO COMMIT YET"
    elif branch_ancestor:
        integration = "MERGED"
    elif cherry:
        integration = "CHERRY-PICKED"
    else:
        integration = "NOT IN HEAD"

    return {
        "task_id": tid,
        "milestone": m.get("milestone"),
        "base_sha": (m.get("base_sha") or "")[:12],
        "branch_head": branch_head,
        "broker_state": broker or "-",
        "outcome": outcome or "-",
        "required_present": f"{len(present)}/{len(required)}",
        "missing_outputs": missing,
        "owned_paths": list(m.get("owned_paths") or []),
        "verification": verification,
        "deliverables": deliverables,
        "integration": integration,
    }


def render(rows: list[dict], milestone: str | None) -> str:
    out = [f"# AF lane ledger — {milestone or 'all milestones'}",
           "",
           "Generated by `python -m tools.af.ledger`. Every column is read from",
           "the manifest, the filesystem, git, or `result.json`'s machine-readable",
           "fields — never from a lane's prose. Deliverable hashes are recomputed",
           "here and compared against what the lane claimed, so a DISAGREEMENT is",
           "visible rather than resolved in the lane's favour.",
           "",
           "A DISAGREEMENT means the file on disk no longer hashes to what the",
           "lane recorded. That is not by itself an accusation: a later lane or",
           "the Lead may have legitimately edited the file since. It says only",
           "that the lane's hash no longer describes the tree, which is exactly",
           "what you need to know before quoting one.",
           "",
           "`CLAIMED` on verification means the exit code is the lane's own record.",
           "The Lead's integration runs are in the commit trail, not here.",
           "",
           "| lane | broker | outcome | outputs | verification | integration |",
           "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        out.append(f"| `{r['task_id']}` | {r['broker_state']} | {r['outcome']} "
                   f"| {r['required_present']} | {r['verification']} "
                   f"| {r['integration']} |")

    problems = [r for r in rows
                if r["missing_outputs"]
                or any(d["verdict"] != "MATCH" for d in r["deliverables"])]
    out += ["", "## Anything that is not clean", ""]
    if not problems:
        out.append("Nothing: every required output is present and every claimed "
                   "deliverable hash matches the file on disk.")
    for r in problems:
        out.append(f"### `{r['task_id']}`")
        for p in r["missing_outputs"]:
            out.append(f"- MISSING required output `{p}`")
        for d in r["deliverables"]:
            if d["verdict"] == "MATCH":
                continue
            out.append(f"- {d['verdict']} on `{d['path']}` — "
                       f"claimed `{(d['claimed'] or '')[:12]}`, "
                       f"actual `{(d['actual'] or 'absent')[:12]}`")
        out.append("")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("af-ledger")
    ap.add_argument("--milestone", default="AF-R14")
    ap.add_argument("--out")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    ms = None if a.milestone.lower() == "all" else a.milestone
    rows = [lane_row(m) for m in _manifests(ms)]
    rows.sort(key=lambda r: r["task_id"])

    if a.json:
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 0

    text = render(rows, ms)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {a.out} ({len(rows)} lanes)")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
