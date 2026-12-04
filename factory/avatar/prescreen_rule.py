"""Part D D0 (M8): the prescreen determinism rule.

A verdict that changes on bytes that did not change is judge noise, not a candidate red.  So:

  1. verdicts are recorded PER PANEL and keyed by the sha256 of the panel's candidate-row render; a panel whose sha is already in the store inherits that verdict and is not re-judged;
  2. a fresh FAIL on a changed panel is re-run twice more (three judgements in all); the majority stands and all three are recorded with their stated locations;
  3. a FAIL whose stated location falls outside the changed region (it names only panels that did not change, or no panel of this candidate at all) is recorded as `judge_noise`, with the evidence,
     and does not block.

`apply_rule` is judge-agnostic: `judge(names) -> {name: {"verdict": "PASS"|"FAIL", "where": str, "reason": str}}` is injected (the real one is `claude_panel_judge`).  The store is a JSON file of
{render_sha256: {verdict, candidate, panel, origin, where, reason, judgements}}."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

RUNS_ON_FAIL = 3


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def render_sha(p) -> str:
    """The panel's RENDER sha: sha256 of the decoded RGBA pixels and size (PNG container bytes carry encoder metadata that is not the render).  A file that is not an image hashes its bytes."""
    try:
        from PIL import Image
        import numpy as np
        im = Image.open(p).convert("RGBA")
        return hashlib.sha256(str(im.size).encode() + np.asarray(im).tobytes()).hexdigest()
    except Exception:                                                         # noqa: BLE001
        return sha256_file(p)


def load_store(path) -> dict:
    try:
        return json.loads(Path(path).read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def save_store(path, store) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(store, indent=1, sort_keys=True), "utf-8")


def seed_candidate_level(store, panels: dict, *, candidate, verdict, origin="candidate-level verdict seeded onto its judged panels") -> int:
    """Record an earlier candidate's whole-board verdict on every panel it judged (their render shas).  Used once, to give a control its baseline; a panel already recorded is not overwritten."""
    n = 0
    for name, pn in panels.items():
        key = render_sha(pn["render"])
        if key not in store:
            store[key] = {"verdict": "PASS" if verdict == "PRESCREEN_PASS" else "FAIL", "candidate": candidate, "panel": name, "origin": origin, "where": None, "reason": None, "judgements": []}
            n += 1
    return n


def _mentions(where: str, names) -> set:
    w = (where or "").lower()
    return {n for n in names if n.lower() in w}


def apply_rule(panels: dict, store: dict, judge, *, candidate, runs=RUNS_ON_FAIL) -> dict:
    """panels = {name: {"render": path of the candidate-row render, "image": path shown to the judge}}.  Mutates `store`.  Returns {verdict, panels: {name: {...}}, changed, inherited, noise}."""
    shas = {n: render_sha(p["render"]) for n, p in panels.items()}
    inherited = {n: store[s] for n, s in shas.items() if s in store}
    changed = [n for n in panels if n not in inherited]
    out = {n: {"sha256": shas[n], "source": "inherited", "verdict": inherited[n]["verdict"], "from": inherited[n].get("candidate"), "origin": inherited[n].get("origin")} for n in inherited}
    first = judge(changed) if changed else {}
    for n in changed:
        j1 = first.get(n) or {"verdict": "FAIL", "where": "no verdict returned", "reason": "the judge returned no line for this panel"}
        judgements = [j1]
        if j1["verdict"] == "FAIL":                                           # re-run the failing panel twice more: three in all
            for _ in range(runs - 1):
                judgements.append((judge([n]) or {}).get(n) or {"verdict": "FAIL", "where": "no verdict returned", "reason": "no line"})
        fails = sum(1 for j in judgements if j["verdict"] == "FAIL")
        verdict = "FAIL" if fails * 2 > len(judgements) else "PASS"
        rec = {"sha256": shas[n], "source": "judged", "verdict": verdict, "judgements": judgements, "runs": len(judgements)}
        if verdict == "FAIL":
            unchanged = [m for m in panels if m not in changed]
            named = set().union(*[_mentions(j.get("where", ""), panels) for j in judgements if j["verdict"] == "FAIL"]) if judgements else set()
            outside = named and named <= set(unchanged)                       # it points only at panels whose bytes did not change
            if outside:
                rec.update(verdict="PASS", judge_noise=True, noise_evidence={"stated_panels": sorted(named), "all_unchanged": True, "judgements": judgements})
        store[shas[n]] = {"verdict": rec["verdict"], "candidate": candidate, "panel": n, "origin": "judged" + (" (judge_noise)" if rec.get("judge_noise") else ""),
                          "where": judgements[0].get("where"), "reason": judgements[0].get("reason"), "judgements": judgements}
        out[n] = rec
    blocking = [n for n, r in out.items() if r["verdict"] == "FAIL"]
    return {"verdict": "PRESCREEN_FAIL" if blocking else "PRESCREEN_PASS", "panels": out, "changed": changed, "inherited": sorted(inherited), "blocking": blocking,
            "judge_noise": sorted(n for n, r in out.items() if r.get("judge_noise"))}


PANEL_LINE = re.compile(r"^\s*PANEL\s+(?P<name>[\w.-]+)\s*:\s*(?P<verdict>PASS|FAIL)\b\s*[-:]?\s*(?P<rest>.*)$", re.I)


def parse_panel_lines(text: str, names) -> dict:
    out = {}
    for ln in (text or "").splitlines():
        m = PANEL_LINE.match(ln)
        if m and m["name"] in names:
            rest = m["rest"].strip()
            where, _, reason = rest.partition(" - ")
            out[m["name"]] = {"verdict": m["verdict"].upper(), "where": where.strip() or rest, "reason": (reason or rest).strip()}
    return out


def claude_panel_judge(header: str, images: dict, *, cwd, add_dir, timeout=1200):
    """Real judge: one `claude -p` call over the named panel images; returns the judge function."""
    def judge(names):
        files = {n: images[n] for n in names}
        prompt = (header + "\nFor EACH file below output exactly one line `PANEL <name>: PASS` or `PANEL <name>: FAIL - <where in that panel> - <what is wrong>`, where <name> is the file's base name without .png. "
                  "Name only that panel in <where>. Files:\n" + "\n".join(f"{n}: {p}" for n, p in files.items()))
        if not shutil.which("claude"):
            return {n: {"verdict": "FAIL", "where": "judge unavailable", "reason": "claude CLI not found"} for n in names}
        try:
            r = subprocess.run(["claude", "-p", prompt, "--allowedTools", "Read", "--add-dir", str(add_dir), "--output-format", "text"], capture_output=True, text=True, timeout=timeout, cwd=str(cwd), stdin=subprocess.DEVNULL)
            text = (r.stdout or "") or (r.stderr or "")
        except Exception as exc:                                              # noqa: BLE001
            text = f"unavailable: {exc}"
        got = parse_panel_lines(text, list(files))
        return {n: got.get(n) or {"verdict": "FAIL", "where": "no verdict returned", "reason": "no PANEL line for this file; raw tail: " + text.strip()[-200:]} for n in names}
    return judge
