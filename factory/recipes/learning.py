"""Continuous software learning, on the stores that already exist (Gary, 2026-11-05; docs/sculpt-master/learning-loop.md; research-adoption order R4: ONE method-state system).

    discover -> assess against the current project -> bounded qualification -> retain the method and its limits -> retrieve it on later jobs -> retire it if evidence refutes it

What this module is:
  * a READER of the external research inbox (the Codex release watch's WATCH-STATE.json): observations and source cursors.  An unreadable inbox or an unavailable source is UNKNOWN, never "unchanged".
  * the software capability table `contracts/recipes/capabilities/software-capabilities.json`, a capability table beside the recipes like the garment table: each observation has ONE stable id and ONE
    disposition (already_covered | qualification_needed | adopted_with_evidence | incompatible | irrelevant | superseded), the installed and proposed versions, what it affects, the smallest useful test,
    the evidence and the evidence LEVEL reached (source_present < exercised < exported < runtime_verified).  A fixture can reach `exercised` at most; nothing claims a level its evidence does not reach.
  * a version gate: a proposed tool version is checked against the factory's pins and the route's supported combination; anything else is refused for that route until an entry adopted with exported
    evidence names that exact version.
  * the RETRIEVAL printed at every plan opening and session start: the retained parts of the current candidate (the derived per-part checklist), the audited methods, the rejected attempts on the parts the
    plan touches, the pending qualifications, and what is unknown.
What it is not: a mission controller, a completion ledger, an installer or a spender.  It never changes a pin, launches an application or reaches a network.

ADVISORY (never blocks a job):  `retrieve` / `brief` at plan opening and session start; `ingest` of the research inbox (an unreadable inbox or source is UNKNOWN and blocks nothing).
ENFORCED (a refusal before an application starts), called by the launchers themselves:
  * `launch_refusals`  factory/avatar/blender_lock.run_registered (every Blender job) and tools/runtime_probe/unity_run.run_project_job (every Unity job): the versions IN USE must be the qualified
                       baseline, or adopted on VALIDATED exported evidence, or the job must be a qualification trial of exactly that version on a marked isolated copy.
  * `production_refusals`  the chain's adoption, the successor records and the human-test gate: a qualification copy is diagnostic evidence and never a candidate, a test-menu bundle or a promotion.
  * `adoption_problems`  an adoption authorizes something only while its receipts exist, hash to what was recorded, say PASS for this entry, this version and this scope, and are not stale."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

TABLE = "contracts/recipes/capabilities/software-capabilities.json"
SCHEMA = "af-software-capabilities/1"
DISPOSITIONS = ("already_covered", "qualification_needed", "adopted_with_evidence", "incompatible", "irrelevant", "superseded")
LEVELS = ("source_present", "exercised", "exported", "runtime_verified")
FIXTURE_CAP = "exercised"
RECEIPT_SCHEMA = "af-capability-qualification/1"
RECEIPTS = "contracts/recipes/capabilities/receipts"
COPY_MARK = "QUALIFICATION.json"                                  # at the root of an isolated copy a qualification trial runs on
COPY_SCHEMA = "af-qualification-copy/1"
QUALIFICATION_ENV = "AF_QUALIFICATION"                            # a launch that is a qualification trial names its entry here


class LearningError(Exception):
    pass


def _jload(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load(repo):
    t = _jload(Path(repo) / TABLE)
    return t if isinstance(t, dict) else {"schema": SCHEMA, "inbox": None, "relevance": {}, "entries": []}


def save(repo, table):
    """Write the table.  Refused when it is structurally invalid, or when it would INTRODUCE OR CHANGE an adoption whose evidence does not hold.  An adoption already on file whose evidence has since
    gone missing is not a reason to refuse recording something else: it simply authorizes nothing (`supports`, `adoption_problems`) and is shown as unsupported."""
    probs = problems(table)
    before = {e.get("id"): e for e in load(repo).get("entries") or []}
    for e in table.get("entries") or []:
        if e.get("disposition") == "adopted_with_evidence" and before.get(e.get("id")) != e:
            probs += ["%s: %s" % (e.get("id"), x) for x in adoption_problems(repo, e)]
    if probs:
        raise LearningError("the software capability table is not valid: " + "; ".join(probs))
    p = Path(repo) / TABLE
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8", newline="\n")


def level(name):
    return LEVELS.index(name) if name in LEVELS else -1


def evidence_cap(entry):
    """The highest level an entry's evidence can support: the best `level` among its evidence items, with a fixture capped at `exercised` whatever it says."""
    best = -1
    for e in entry.get("evidence") or []:
        lv = level(e.get("level"))
        if e.get("kind") == "fixture":
            lv = min(lv, level(FIXTURE_CAP))
        best = max(best, lv)
    return best


def problems(table):
    """What is wrong with a capability table ([] when valid).  One id, one disposition; an adoption has evidence; no entry claims a level above its evidence; a refusal records what it was decided on."""
    out = []
    if table.get("schema") != SCHEMA:
        out.append("schema is not %s" % SCHEMA)
    seen = set()
    for e in table.get("entries") or []:
        eid = e.get("id")
        if not eid or eid in seen:
            out.append("entry id %r is missing or repeated (one observation, one identity)" % eid)
            continue
        seen.add(eid)
        if e.get("disposition") not in DISPOSITIONS:
            out.append("%s: disposition %r is not one of %s" % (eid, e.get("disposition"), ", ".join(DISPOSITIONS)))
        if not str(e.get("why") or "").strip():
            out.append("%s: no reason is recorded for its disposition" % eid)
        cap = evidence_cap(e)
        if e.get("evidence_level") is not None:
            if e["evidence_level"] not in LEVELS:
                out.append("%s: evidence_level %r is not one of %s" % (eid, e["evidence_level"], ", ".join(LEVELS)))
            elif level(e["evidence_level"]) > cap:
                out.append("%s: claims %s, but its evidence reaches %s at most (a fixture pass is not an exported or runtime result)" % (eid, e["evidence_level"], LEVELS[cap] if cap >= 0 else "nothing"))
        if e.get("disposition") == "adopted_with_evidence" and (cap < level("exercised") or not e.get("evidence_level")):
            out.append("%s: adopted without evidence of at least an exercised run" % eid)
        if e.get("disposition") == "qualification_needed" and not str(e.get("smallest_test") or "").strip():
            out.append("%s: a qualification entry names the smallest useful test" % eid)
        if e.get("disposition") in ("incompatible", "superseded") and not e.get("decided_on"):
            out.append("%s: a refusal records the inputs it was decided on (decided_on), so it is not re-run without new evidence" % eid)
    return out


# --------------------------------------------------------------------------- qualification receipts: what an adoption actually rests on
def _at(repo, path):
    p = Path(str(path))
    return p if p.is_absolute() else Path(repo) / p


def _file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def policy_sha256(repo):
    p = Path(repo) / "tools" / "mcp" / "policy.json"
    return _file_sha(p) if p.is_file() else None


def read_receipt(repo, entry, item):
    """(receipt | None, problems[]) for one evidence item of an entry.  The item names a receipt file and the sha256 it had when it was recorded; the receipt (RECEIPT_SCHEMA) states which entry, which
    component and version, what was exercised, against which versions, with which result, and the artifacts the run left.  Anything missing, changed, failed, stale or about something else is a problem,
    and a receipt with a problem supports nothing."""
    path = item.get("path")
    if not path:
        return None, ["an evidence item names no file"]
    f = _at(repo, path)
    if not f.is_file():
        return None, ["evidence file missing: %s" % path]
    if not item.get("sha256"):
        return None, ["evidence %s records no sha256, so it cannot be told from a later file of the same name" % path]
    if _file_sha(f) != item["sha256"]:
        return None, ["evidence %s changed since it was recorded" % path]
    r = _jload(f)
    if not isinstance(r, dict) or r.get("schema") != RECEIPT_SCHEMA:
        return None, ["%s is not a qualification receipt (%s)" % (path, RECEIPT_SCHEMA)]
    probs = []
    if r.get("entry") != entry.get("id"):
        probs.append("%s is a receipt for another entry (%s)" % (path, r.get("entry")))
    if r.get("result") != "PASS":
        probs.append("%s records result %s, not PASS" % (path, r.get("result")))
    if r.get("level") not in LEVELS:
        probs.append("%s records no evidence level" % path)
    elif r.get("run_kind") == "fixture" and level(r["level"]) > level(FIXTURE_CAP):
        probs.append("%s is a fixture run claiming %s: a fixture reaches %s at most" % (path, r["level"], FIXTURE_CAP))
    subject = r.get("subject") or {}
    if not subject.get("component") or subject.get("version") in (None, ""):
        probs.append("%s does not say which component and version it tested" % path)
    arts = r.get("artifacts") or []
    for a in arts:
        af = _at(repo, a.get("path") or "")
        if not a.get("path") or not af.is_file():
            probs.append("%s cites an artifact that is not present: %s" % (path, a.get("path")))
        elif a.get("sha256") and _file_sha(af) != a["sha256"]:
            probs.append("%s cites an artifact that changed since the run: %s" % (path, a.get("path")))
    if r.get("level") in LEVELS and level(r["level"]) >= level("exported") and not arts:
        probs.append("%s claims %s and cites no artifact of the run" % (path, r["level"]))
    against = r.get("against") or {}
    now = pins(repo)
    for k, v in sorted((against.get("pins") or {}).items()):
        if k != subject.get("component") and now.get(k) != v:
            probs.append("%s is stale: it ran against %s %s and the factory is on %s" % (path, k, v, now.get(k)))
    if against.get("policy_sha256") and against["policy_sha256"] != policy_sha256(repo):
        probs.append("%s is stale: the bridge policy changed since the run" % path)
    return (r if not probs else None), probs


def evidence_state(repo, entry):
    """{receipts[valid], problems[], level (index into LEVELS, -1 none), claims{claim: level index}}: what an entry's evidence supports NOW, re-read from the files.  A documentation item (something was
    read) supports `source_present` and nothing more; every other item must be a valid receipt."""
    out = {"receipts": [], "problems": [], "level": -1, "claims": {}}
    for item in entry.get("evidence") or []:
        if item.get("withdrawn"):                                 # a receipt withdrawn with a recorded reason: kept as history, supports nothing, proves nothing either way
            continue
        if item.get("kind") == "documentation":
            if item.get("url") or item.get("path"):
                out["level"] = max(out["level"], level("source_present"))
            continue
        r, probs = read_receipt(repo, entry, item)
        out["problems"] += probs
        if r is None:
            continue
        out["receipts"].append(r)
        lv = level(r["level"])
        out["level"] = max(out["level"], lv)
        for c in r.get("claims") or []:
            out["claims"][c] = max(out["claims"].get(c, -1), lv)
    return out


def adoption_problems(repo, entry):
    """Why an entry marked adopted authorizes NOTHING right now ([] when its evidence holds): every evidence item valid, the claimed level reached by a valid receipt, and every stated claim covered at
    that level by a receipt that actually exercised it (an offline import does not cover a claim about cloud generation)."""
    st = evidence_state(repo, entry)
    probs = list(st["problems"])
    claimed = level(entry.get("evidence_level"))
    if claimed < level("exercised"):
        probs.append("no evidence level of at least `exercised` is claimed")
    elif st["level"] < claimed:
        probs.append("claims %s and no valid receipt reaches it" % entry.get("evidence_level"))
    claims = entry.get("claims") or []
    if not claims:
        probs.append("an adoption states what it claims (claims[]), so its receipts can be checked against it")
    for c in claims:
        if st["claims"].get(c, -1) < max(claimed, level("exercised")):
            probs.append("claim %r is not covered by a valid receipt at %s" % (c, entry.get("evidence_level")))
    return probs


def supports(repo, entry, component, version, at_least="exported"):
    """True when `entry` is an adoption whose evidence holds AND a valid receipt tested exactly this component and version at `at_least` or above."""
    if entry.get("disposition") != "adopted_with_evidence" or problems({"schema": SCHEMA, "entries": [entry]}) or adoption_problems(repo, entry):
        return False
    return any((r.get("subject") or {}).get("component") == component and str((r.get("subject") or {}).get("version")) == str(version) and level(r["level"]) >= level(at_least)
               for r in evidence_state(repo, entry)["receipts"])


def record_qualification(repo, entry_id, receipt):
    """Write one trial's receipt and attach it to its entry: the ONLY way a result reaches the table.  A FAIL is recorded like a PASS (it is evidence), marks the entry `failed_qualification` and stores the
    inputs it failed on, so the same trial is not run again on resume.  A PASS changes no disposition: adopting is a separate, checked step (`adopt`).  Returns the receipt's repo-relative path."""
    table = load(repo)
    entry = next((e for e in table.get("entries") or [] if e.get("id") == entry_id), None)
    if entry is None:
        raise LearningError("no capability entry %r" % entry_id)
    r = dict(receipt)
    r["schema"], r["entry"] = RECEIPT_SCHEMA, entry_id
    if r.get("result") not in ("PASS", "FAIL") or r.get("level") not in LEVELS or not (r.get("subject") or {}).get("component"):
        raise LearningError("a receipt states result PASS|FAIL, a level and the component and version tested")
    r.setdefault("against", {"pins": pins(repo), "policy_sha256": policy_sha256(repo)})
    r.setdefault("inputs_fingerprint", trial_fingerprint(repo, entry, r["subject"]["component"], r["subject"].get("version")))
    d = Path(repo) / RECEIPTS
    d.mkdir(parents=True, exist_ok=True)
    n = 1 + len(entry.get("trials") or [])
    f = d / ("%s--%d.json" % (re.sub(r"[^a-z0-9.-]+", "-", entry_id.lower()), n))
    while f.exists():
        n += 1
        f = d / ("%s--%d.json" % (re.sub(r"[^a-z0-9.-]+", "-", entry_id.lower()), n))
    f.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    rel = str(f.relative_to(Path(repo))).replace("\\", "/")
    entry.setdefault("evidence", []).append({"kind": r.get("run_kind") or "run", "level": r["level"], "path": rel, "sha256": _file_sha(f), "result": r["result"]})
    entry.setdefault("trials", []).append({"receipt": rel, "result": r["result"], "inputs_fingerprint": r["inputs_fingerprint"]})
    if r["result"] == "FAIL":
        entry["failed_qualification"] = True
        entry["decided_on"] = r["inputs_fingerprint"]
    save(repo, table)
    return rel


def adopt(repo, entry_id, *, claims, evidence_level, why):
    """Mark an entry adopted -- refused unless its receipts support exactly these claims at this level right now."""
    table = load(repo)
    entry = next((e for e in table.get("entries") or [] if e.get("id") == entry_id), None)
    if entry is None:
        raise LearningError("no capability entry %r" % entry_id)
    trial = {**entry, "disposition": "adopted_with_evidence", "claims": list(claims), "evidence_level": evidence_level, "why": why}
    probs = problems({"schema": SCHEMA, "entries": [trial]}) + adoption_problems(repo, trial)
    if probs:
        raise LearningError("%s cannot be adopted: %s" % (entry_id, "; ".join(probs)))
    entry.clear()
    entry.update(trial)
    save(repo, table)
    return entry


# --------------------------------------------------------------------------- the research inbox
def read_inbox(path):
    """{readable, error, observations[{id, source, brief, last_observed_entry}], sources{id: status}, unknown_sources[ids]}.  A source whose status is not READ is unknown; so is everything when the file
    cannot be read."""
    doc = _jload(path) if path else None
    if not isinstance(doc, dict):
        return {"readable": False, "error": "the research inbox %s cannot be read" % path, "observations": [], "sources": {}, "unknown_sources": ["<the whole inbox>"]}
    by_action = {s.get("action_id"): s for s in doc.get("sources") or [] if s.get("action_id")}
    obs = []
    for o in doc.get("seen_observations") or []:
        src = by_action.get(o.get("id")) or {}
        obs.append({"id": o.get("id"), "source": src.get("id"), "brief": o.get("brief"), "last_observed_entry": src.get("last_observed_entry"), "url": src.get("detail_url") or src.get("url")})
    sources = {s.get("id"): s.get("status") for s in doc.get("sources") or []}
    return {"readable": True, "error": None, "observations": [o for o in obs if o["id"]], "sources": sources, "unknown_sources": sorted(k for k, v in sources.items() if v != "READ"),
            "installed_snapshot": doc.get("installed_snapshot")}


def ingest(repo, inbox=None):
    """Give every NEW inbox observation one entry.  An observation from a source the table maps to a factory path becomes ONE `qualification_needed` entry (bounded: its smallest test is named before
    anything runs); one from an unmapped source is `irrelevant` (it starts no avatar work).  An id already in the table is left exactly as it is, so an unchanged snapshot adds nothing.
    Returns {new[], known[], unknown_sources[], readable}."""
    table = load(repo)
    inbox = inbox if inbox is not None else read_inbox((table.get("inbox") or {}).get("path"))
    have = {e["id"] for e in table.get("entries") or []}
    out = {"new": [], "known": [], "unknown_sources": inbox["unknown_sources"], "readable": inbox["readable"]}
    rel = table.get("relevance") or {}
    for o in inbox["observations"]:
        if o["id"] in have:
            out["known"].append(o["id"])
            continue
        affects = rel.get(o.get("source"))
        if affects:
            entry = {"id": o["id"], "source": o.get("source"), "observed": o.get("last_observed_entry"), "url": o.get("url"), "affects": affects, "disposition": "qualification_needed",
                     "why": "a documented change to something the factory depends on (%s); not assessed yet" % ", ".join(affects),
                     "smallest_test": "to be named by the Lead before anything runs: an offline fixture or an existing asset first, no paid generation, no production pin changed",
                     "bounded": {"trials": 1, "isolated_copy": True, "spend": "none"}, "evidence": [], "evidence_level": None}
        else:
            entry = {"id": o["id"], "source": o.get("source"), "observed": o.get("last_observed_entry"), "url": o.get("url"), "affects": [], "disposition": "irrelevant",
                     "why": "the source is not mapped to any factory path or pin: no qualification and no avatar work follows from it", "evidence": [], "evidence_level": None}
        table.setdefault("entries", []).append(entry)
        have.add(o["id"])
        out["new"].append(o["id"])
    if out["new"]:
        save(repo, table)
    return out


def decided_on(*parts):
    """A fingerprint of the inputs a refusal (or a failed qualification) was decided on."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def may_rerun(entry, inputs_fingerprint):
    """A refused or failed method is run again only on changed causal evidence or inputs."""
    if entry.get("disposition") not in ("incompatible", "superseded") and not entry.get("failed_qualification"):
        return True
    return bool(inputs_fingerprint) and inputs_fingerprint != entry.get("decided_on")


# --------------------------------------------------------------------------- the version gate
def pins(repo):
    """The versions the factory is pinned to: {blender, blender_mcp, unity, vrchat_sdk} (None where a pin cannot be read)."""
    import tomllib
    repo = Path(repo)
    out = {"blender": None, "blender_mcp": None, "unity": None, "vrchat_sdk": None}
    try:
        f = tomllib.loads((repo / "config" / "factory.toml").read_text(encoding="utf-8"))
        out["blender"] = (f.get("blender") or {}).get("required_version")
        m = re.search(r"(\d+\.\d+\.\d+)", str((f.get("mcp") or {}).get("vendor_dir") or ""))
        out["blender_mcp"] = m.group(1) if m else None
    except (OSError, ValueError):
        pass
    try:
        v = tomllib.loads((repo / "config" / "vrchat-environment.toml").read_text(encoding="utf-8"))
        out["unity"] = (((v.get("vrchat") or {}).get("unity")) or {}).get("version")
    except (OSError, ValueError):
        pass
    for p in sorted((repo / "contracts" / "vrchat").glob("rules-*.json")) if (repo / "contracts" / "vrchat").is_dir() else []:
        d = _jload(p) or {}
        for r in d.get("rules") or []:
            if isinstance(r, dict) and r.get("rule_id") == "sdk.version" and r.get("value"):
                out["vrchat_sdk"] = str(r["value"])
    return out


def baseline(repo):
    """The versions the verified candidates were built with: the table's recorded `baseline.pins`, else (no table, or none recorded) the pin files themselves, so the existing verified route always runs.
    Where the table records a baseline, editing a pin file alone upgrades nothing."""
    rec = (load(repo).get("baseline") or {}).get("pins") or {}
    now = pins(repo)
    return {k: (rec[k] if rec.get(k) is not None else now.get(k)) for k in set(now) | set(rec)}


def upgrade_problems(repo, component, proposed):
    """Why `component` may NOT move to `proposed` on the factory's routes ([] when it may).  The baseline version is always allowed.  Any other version is refused until a capability entry ADOPTED WITH
    EVIDENCE names that exact component and version and a VALID receipt (present, unchanged, PASS, not stale) tested it at the exported level or above; a Unity Editor outside the baseline release line is
    refused for the VRChat route outright, because VRChat supports one Editor line and a newer Editor existing is not a reason."""
    pinned = baseline(repo).get(component)
    proposed = str(proposed)
    if pinned is None:
        return ["the factory's %s pin cannot be read, so no change of version can be assessed" % component]
    if proposed == pinned:
        return []
    probs = []
    if component == "unity":
        line = lambda v: ".".join(str(v).split(".")[:2])
        if line(proposed) != line(pinned):
            return ["Unity %s is outside the %s line the VRChat route is pinned to (%s): refused for that route" % (proposed, line(pinned), pinned)]
    for e in load(repo).get("entries") or []:
        if (e.get("proposed") or {}).get(component) == proposed and supports(repo, e, component, proposed):
            return []
    probs.append("%s %s is not the qualified %s, and no capability entry adopted on valid exported evidence names it: a version is changed by a qualification, not by a release existing or a pin file being edited"
                 % (component, proposed, pinned))
    return probs


def trial_fingerprint(repo, entry, component, version):
    """What a qualification trial is decided on: the entry, the exact version, the versions it runs against, the bridge policy and the entry's stated smallest test."""
    return decided_on(entry.get("id"), component, str(version), sorted((k, v) for k, v in baseline(repo).items() if k != component), policy_sha256(repo), entry.get("smallest_test"))


def qualification_of(path):
    """The entry id of the isolated qualification copy `path` is, or is inside (a COPY_MARK file at its root, or `<file>.qualification.json` beside a single file); None for anything else."""
    if not path:
        return None
    p = Path(str(path))
    side = _jload(str(p) + ".qualification.json")
    if isinstance(side, dict) and side.get("schema") == COPY_SCHEMA:
        return side.get("entry")
    for d in [p, *p.parents][:10]:
        m = _jload(d / COPY_MARK) if (d / COPY_MARK).is_file() else None
        if isinstance(m, dict) and m.get("schema") == COPY_SCHEMA:
            return m.get("entry")
    return None


def mark_qualification_copy(directory, entry_id, component, version, source=None):
    """Mark `directory` (an isolated copy) as the place a trial of `entry_id` runs.  Everything built in or from it is diagnostic."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    doc = {"schema": COPY_SCHEMA, "entry": entry_id, "component": component, "version": str(version), "copy_of": str(source) if source else None, "kind": "DIAGNOSTIC",
           "note": "a qualification copy: it may be exported, imported, built and captured to collect evidence; it is never a candidate, a test-menu bundle or a promotion"}
    (d / COPY_MARK).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    return doc


def qualification_refusals(repo, entry_id, component, version, subject):
    """Why a launch that names qualification `entry_id` may NOT run `component` at `version` on `subject` ([] when it may): the entry proposes exactly that version, is still awaiting qualification, has
    trials left (or changed inputs), and the subject is the isolated copy marked for THIS entry -- never a production project or candidate."""
    entry = next((e for e in load(repo).get("entries") or [] if e.get("id") == entry_id), None)
    if entry is None:
        return ["qualification %r is not an entry of the capability table" % entry_id]
    if str((entry.get("proposed") or {}).get(component)) != str(version):
        return ["qualification %s is not a trial of %s %s (it proposes %s)" % (entry_id, component, version, json.dumps(entry.get("proposed") or {}, sort_keys=True))]
    out = dispatch_refusals(repo, entry, component, version)
    if qualification_of(subject) != entry_id:
        out.append("a qualification trial runs only on an isolated copy marked for it (%s naming %s); %s is not one" % (COPY_MARK, entry_id, subject))
    return out


def dispatch_refusals(repo, entry, component, version):
    """Why a trial of `entry` may not be dispatched (again): it is no longer awaiting qualification, it was refused or failed on exactly these inputs (a rejected method is not re-run on resume without
    new causal evidence or changed inputs), or its bounded trials on these inputs are used."""
    out = []
    eid = entry.get("id")
    fp = trial_fingerprint(repo, entry, component, version)
    if entry.get("disposition") not in ("qualification_needed", "incompatible", "superseded"):
        out.append("%s is %s: there is nothing left to qualify" % (eid, entry.get("disposition")))
    elif not may_rerun(entry, fp):
        out.append("%s was already decided on these exact inputs (%s): it is not run again without new evidence or changed inputs" % (eid, "a failed trial" if entry.get("failed_qualification") else entry.get("disposition")))
    else:
        used = sum(1 for t in entry.get("trials") or [] if t.get("inputs_fingerprint") == fp and not t.get("withdrawn"))
        allowed = int(((entry.get("bounded") or {}).get("trials")) or 1)
        if used >= allowed:
            out.append("%s has used its %d bounded trial(s) on these inputs" % (eid, allowed))
    return out


def subject_of(entry):
    """(component, version) an entry's trial is about: its stated `subject`, else the single version it proposes."""
    s = entry.get("subject") or {}
    if s.get("component"):
        return s["component"], s.get("version")
    prop = entry.get("proposed") or {}
    if len(prop) == 1:
        return next(iter(prop.items()))
    return None, None


def qualify_fixture(repo, entry_id, target, *, claims, run=None):
    """Dispatch ONE offline fixture trial of an entry through the same refusals as any trial, run it, and record its receipt whatever the result.  `run(cmd, cwd)` -> (exit code, output) is the
    application boundary (pytest in a subprocess by default).  Returns {refused[] | receipt, result}.  A fixture reaches `exercised` at most and changes no disposition."""
    import datetime
    import subprocess
    import sys
    repo = Path(repo)
    entry = next((e for e in load(repo).get("entries") or [] if e.get("id") == entry_id), None)
    if entry is None:
        return {"refused": ["no capability entry %r" % entry_id]}
    comp, ver = subject_of(entry)
    if comp is None:
        return {"refused": ["%s does not say which component and version a trial would test" % entry_id]}
    refused = dispatch_refusals(repo, entry, comp, ver)
    if refused:
        return {"refused": refused}
    cmd = [sys.executable, "-m", "pytest", str(target), "-q", "-p", "no:cacheprovider"]
    if run is None:
        def run(cmd, cwd):
            r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
            return r.returncode, r.stdout + r.stderr
    code, output = run(cmd, repo)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = repo / "builds" / "_qualification" / entry_id
    d.mkdir(parents=True, exist_ok=True)
    log = d / ("fixture-%s.log" % stamp)
    log.write_text(str(output), encoding="utf-8")
    arts = [{"path": "builds/_qualification/%s/%s" % (entry_id, log.name), "sha256": _file_sha(log)}]
    if (repo / str(target).split("::")[0]).is_file():
        arts.insert(0, {"path": str(target).split("::")[0], "sha256": _file_sha(repo / str(target).split("::")[0])})
    rel = record_qualification(repo, entry_id, {"run_kind": "fixture", "level": FIXTURE_CAP, "result": "PASS" if code == 0 else "FAIL", "subject": {"component": comp, "version": ver}, "claims": list(claims),
                                                "scope": {"command": " ".join(str(c) for c in cmd[1:]), "exit_code": code}, "artifacts": arts, "run_utc": stamp, "tool": "pytest"})
    return {"receipt": rel, "result": "PASS" if code == 0 else "FAIL"}


def launch_refusals(repo, in_use, *, qualification=None, subject=None):
    """ENFORCED at the launchers.  Why an application may NOT start with the versions `in_use` ({component: version}) ([] when it may).  A version equal to the qualified baseline starts; a version adopted
    on valid exported evidence starts; any other starts only as the named qualification trial on its marked copy.  A version that cannot be read is not this gate's finding (the launcher's own pin and
    environment checks still apply), and an unreadable capability table falls back to the pin files: the verified baseline is never blocked by a missing learning record."""
    out = []
    try:
        base = baseline(repo)
        for comp, ver in sorted((in_use or {}).items()):
            if ver in (None, "") or base.get(comp) is None or str(ver) == str(base[comp]):
                continue
            probs = upgrade_problems(repo, comp, str(ver))
            if not probs:
                continue
            if qualification:
                out += qualification_refusals(repo, qualification, comp, str(ver), subject)
            else:
                out += probs
        if qualification and not out and qualification_of(subject) != qualification:
            out.append("the launch names qualification %s and %s is not its marked copy" % (qualification, subject))
    except LearningError as exc:
        out.append(str(exc))
    return out


def production_refusals(*paths):
    """ENFORCED where something becomes a candidate, a test-menu bundle or a promotion: a qualification copy (or anything built inside one) is diagnostic evidence and is refused there."""
    out = []
    for p in paths:
        q = qualification_of(p)
        if q:
            out.append("%s belongs to the qualification copy for %s: diagnostic evidence only, excluded from production adoption, the test menu and promotion until that version is separately qualified and adopted" % (p, q))
    return out


def unity_in_use(project):
    """{unity, vrchat_sdk} actually in a Unity project: the Editor version it was opened with (ProjectSettings/ProjectVersion.txt) and the SDK package its VPM lock resolves (Packages/vpm-manifest.json).
    None where a file is absent or unreadable."""
    project = Path(project)
    out = {"unity": None, "vrchat_sdk": None}
    try:
        m = re.search(r"m_EditorVersion:\s*(\S+)", (project / "ProjectSettings" / "ProjectVersion.txt").read_text(encoding="utf-8", errors="replace"))
        out["unity"] = m.group(1) if m else None
    except OSError:
        pass
    man = _jload(project / "Packages" / "vpm-manifest.json") or {}
    for section in ("locked", "dependencies"):
        v = ((man.get(section) or {}).get("com.vrchat.avatars") or {}).get("version")
        if v:
            out["vrchat_sdk"] = str(v)
            break
    return out


def blender_in_use(repo):
    """{blender, blender_mcp} the factory would launch: what config/factory.toml names now (the launcher separately verifies the executable reports that version)."""
    now = pins(repo)
    return {"blender": now.get("blender"), "blender_mcp": now.get("blender_mcp")}


# --------------------------------------------------------------------------- retrieval for a job
NOT_RETAINED = "REJECTED_NOT_RETAINED"                              # a successor that was imported for verification and rejected (a new visible defect, a failed check): its pointer and evidence stay, the succession does not pass through it


RETAINED = "RETAINED"                                               # a successor the Lead verified against its exact parent and kept: recorded explicitly, so nothing downstream (cache retirement) advances on an unjudged import


def record_disposition(repo, product, tag, state, *, by, reason, evidence=None, retained_instead=None):
    """Write the Lead's technical disposition of an imported successor into ITS OWN ship pointer (lead_disposition {state, by, recorded_utc, reason, ...}).
    RETAINED or REJECTED_NOT_RETAINED.  It is durable (atomic replace), recorded once (the same state again returns what is recorded), and never flipped: a
    rejected successor is not made retained here, nor the reverse.  It is not Gary's ruling and not a visual approval; `by` says who decided."""
    import os
    import time
    if state not in (RETAINED, NOT_RETAINED) or not by or not reason:
        return {"ok": False, "why": "a disposition is %s or %s and names who decided it and why" % (RETAINED, NOT_RETAINED)}
    p = Path(repo) / "avatar-projects" / product / "ship" / ("SHIP-CANDIDATE-%s.json" % tag)
    doc = _jload(p)
    if not isinstance(doc, dict) or not doc.get("current_sha256"):
        return {"ok": False, "why": "no ship pointer %s: a candidate that was never imported as a successor has no disposition to record" % p}
    cur = doc.get("lead_disposition") or {}
    if cur.get("state"):
        if cur["state"] == state:
            return {"ok": True, "already": True, "disposition": cur, "pointer": str(p)}
        return {"ok": False, "why": "%s is already recorded %s (%s, %s); a disposition is never flipped: a further change is a new successor" % (tag, cur["state"], cur.get("by"), cur.get("recorded_utc"))}
    disp = {"state": state, "by": by, "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "reason": reason}
    if evidence:
        disp["evidence"] = evidence
    if retained_instead:
        disp["retained_instead"] = retained_instead
    doc["lead_disposition"] = disp
    tmp = p.with_suffix(p.suffix + ".tmp.%d" % os.getpid())
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, p)
    return {"ok": True, "already": False, "disposition": disp, "pointer": str(p)}


def disposition(repo, product, tag):
    """{state, succeeds_tag} of a successor from its own pointer; state None = no disposition is recorded (it was imported and not yet judged, or it predates explicit dispositions)."""
    doc = _jload(Path(repo) / "avatar-projects" / product / "ship" / ("SHIP-CANDIDATE-%s.json" % tag))
    if not isinstance(doc, dict):
        return None
    return {"state": (doc.get("lead_disposition") or {}).get("state"), "succeeds_tag": (doc.get("succeeds") or {}).get("tag"), "sha256": doc.get("current_sha256")}


def _pointers(repo, product):
    """The product's ship pointers: {tag: {sha256, succeeds_tag}} (avatar-projects/<product>/ship/SHIP-CANDIDATE-<tag>.json)."""
    d = Path(repo) / "avatar-projects" / product / "ship"
    out = {}
    for p in sorted(d.glob("SHIP-CANDIDATE-*.json")) if d.is_dir() else []:
        doc = _jload(p) or {}
        if doc.get("current_sha256"):
            out[p.stem.split("SHIP-CANDIDATE-", 1)[1]] = {"sha256": doc["current_sha256"], "succeeds_tag": (doc.get("succeeds") or {}).get("tag"),
                                                          "not_retained": (doc.get("lead_disposition") or {}).get("state") == NOT_RETAINED}
    return out


def _candidate_tag(repo, product, sha, *, retained_only=False):
    """The ship tag of a candidate's bytes.  Several pointers can name the same blend (a successor that changed only the Unity side): the NEWEST of them in the recorded succession is meant, never
    the first by file name (z3z and z4a share a blend; the file-name order answered z3z)."""
    ptr = _pointers(repo, product)
    same = [t for t, v in ptr.items() if v["sha256"] == sha
            and not (retained_only and v.get("not_retained"))]
    ancestors, paths = set(), {}
    for tag in same:
        seen = {tag}
        path = [tag]
        parent = ptr[tag]["succeeds_tag"]
        while parent in ptr:
            if parent in seen:
                return None
            seen.add(parent)
            ancestors.add(parent)
            path.append(parent)
            parent = ptr[parent]["succeeds_tag"]
        paths[tag] = path
    last = [t for t in same if t not in ancestors]
    if len(last) != 1:
        return None
    if retained_only:
        # A mixed-hash branch is still a fork. Do not skip it just because one
        # branch returns to the source bytes. Earlier ancestry outside the
        # matching source range is historical, not a new branch decision.
        path = paths[last[0]]
        end = max(i for i, t in enumerate(path) if t in same)
        for t in path[:end + 1]:
            if sum(v["succeeds_tag"] == t and not v.get("not_retained") for v in ptr.values()) > 1:
                return None
    return last[0]


def newest_successor(repo, product, tag):
    """(tag, steps): follow the recorded `succeeds` pointers forward from `tag` while exactly one successor is recorded.  A fork stops the walk (nothing is guessed)."""
    ptr = _pointers(repo, product)
    steps = []
    while True:
        nxt = [t for t, v in ptr.items() if v["succeeds_tag"] == tag and not v.get("not_retained")]      # a rejected sibling is history, not a fork (z4g, 2026-11-05: the rebuilt collar was rejected and z4f stayed the last verified candidate)
        if len(nxt) != 1 or nxt[0] in steps:
            return tag, steps
        tag = nxt[0]
        steps.append(tag)


def current_candidate(repo, product, *, mission=None):
    """{sha256, tag, how} of the candidate a NEW job starts from, joined from live authority and never from one stale record: the candidate of the active mission's open plan
    (factory/avatar/active_mission.derive), advanced to the newest recorded successor of it when one exists.  The finish-mission ledger is NOT used: it stays bound to the candidate it stopped on
    (it answered z4a, whose blend is z3z's, on 2026-11-05 while the open plan was on z4c).  None when no open plan names a candidate."""
    try:
        from factory.avatar import active_mission as AM
        active = mission if mission is not None else AM.derive(repo, product=product)
        if not active or active.get("status") != "CURRENT" or active.get("product") != product:
            return None
        cand = active.get("candidate") or {}
    except Exception:  # noqa: BLE001 - no derivable mission: nothing is invented
        cand = {}
    sha = cand.get("sha256")
    if not (isinstance(sha, str) and len(sha) == 64):
        return None
    tag = _candidate_tag(repo, product, sha, retained_only=True)
    if tag is None:
        return {"sha256": sha, "tag": None, "how": "the open plan's source candidate (not a recorded ship candidate)"}
    head, steps = newest_successor(repo, product, tag)
    if steps:
        return {"sha256": _pointers(repo, product)[head]["sha256"], "tag": head, "how": "the newest recorded successor (%s) of the open plan's source candidate %s; %s is still the candidate under test until a successor is verified" % (" -> ".join(steps), tag, tag)}
    return {"sha256": sha, "tag": tag, "how": "the open plan's source candidate"}


def _words(*texts):
    stop = {"left", "right", "and", "the", "with", "for", "lane", "sub", "candidate", "weights", "weight", "only"}
    out = set()
    for t in texts:
        for w in re.findall(r"[a-z]+", str(t or "").lower()):
            if len(w) > 2 and w not in stop:
                out.add(w[:-1] if w.endswith("s") and len(w) > 4 else w)        # hands ~ hand, cuffs ~ cuff
    return out


def retrieve(repo, product, *, source_sha256=None, regions=(), text=""):
    """What a new job must know before it authors anything: {candidate, retained_parts[], relevant_parts[], audited_methods[], rejected_attempts[], rejected_candidates, qualifications[], adopted[],
    refused[], unknown[]}.  Derived on every call from the existing records; nothing is stored."""
    repo = Path(repo)
    out = {"product": product, "candidate": None, "retained_parts": [], "relevant_parts": [], "audited_methods": [], "rejected_attempts": [], "rejected_candidates": 0, "qualifications": [], "adopted": [],
           "unsupported": [], "refused": [], "unknown": []}
    want = _words(text, *regions)
    try:
        from factory.avatar import coverage as CV, finish as FIN
        tag = _candidate_tag(repo, product, source_sha256) if source_sha256 else None
        if tag:
            st = FIN.finish_status(repo, product, source_sha256, tag=tag)
            out["candidate"] = {"tag": tag, "sha256": source_sha256, "state": st.get("state"), "covered": len(st["coverage"]["covered"]), "obligations": len(st["coverage"]["obligations"])}
            for c in st.get("components") or []:
                states = {k: v["state"] for k, v in c["states"].items() if k != "runtime"}
                row = {"id": c["id"], "label": c["label"], "states": states, "open_defects": [d["defect_id"] for d in c["open_defects"]], "fingerprint_weights": (c.get("fingerprint") or {}).get("weights")}
                out["retained_parts"].append(row)
                if want & _words(c["id"], c["label"]):
                    out["relevant_parts"].append(c["id"])
            comp = CV.components(repo, product)
            from factory.avatar import defect_inventory as DI
            inv = DI.inventory(repo, product, None, source_sha256)
            for d in inv.get("defects") or []:
                parts = CV._defect_parts(comp, d) if comp else []
                if out["relevant_parts"] and not (set(parts) & set(out["relevant_parts"])):
                    continue
                bad = [a for a in d.get("attempts") or [] if a.get("outcome") in ("failed", "worse", "unchanged")]
                if bad:
                    out["rejected_attempts"].append({"defect_id": d["defect_id"], "parts": parts, "methods": sorted({a.get("method") for a in bad if a.get("method")}), "count": len(bad)})
        elif source_sha256:
            out["unknown"].append("the plan's source %s is not a recorded ship candidate of %s: no retained-part checklist can be derived" % (str(source_sha256)[:12], product))
    except Exception as exc:  # noqa: BLE001 - retrieval reports what it could not derive; it never blocks a job
        out["unknown"].append("the retained-part checklist could not be derived: %s" % str(exc)[:200])
    aud = (_jload(repo / "contracts" / "pipeline" / "capability-audits.json") or {}).get("audits") or {}
    out["audited_methods"] = sorted(m for m, a in aud.items() if isinstance(a, dict) and a.get("audited") is True)
    rul = _jload(repo / "avatar-projects" / product / "candidate-rulings.json") or {}
    out["rejected_candidates"] = sum(1 for r in rul.get("rulings") or [] if str(r.get("ruling", "")).upper().startswith("REJECT"))
    table = load(repo)
    for e in table.get("entries") or []:
        row = {"id": e["id"], "disposition": e.get("disposition"), "evidence_level": e.get("evidence_level"), "why": str(e.get("why") or "")[:160], "smallest_test": str(e.get("smallest_test") or "")[:160]}
        if e.get("disposition") == "qualification_needed":
            out["qualifications"].append(row)
        elif e.get("disposition") == "adopted_with_evidence":
            bad = adoption_problems(repo, e)
            if bad:
                out["unsupported"].append({**row, "problems": bad})
            else:
                out["adopted"].append(row)
        elif e.get("disposition") in ("incompatible", "superseded"):
            out["refused"].append(row)
    inbox = read_inbox((table.get("inbox") or {}).get("path")) if table.get("inbox") else None
    if inbox is not None:
        if not inbox["readable"]:
            out["unknown"].append(inbox["error"])
        else:
            out["unknown"] += ["release source %s was not read: its state is unknown, not unchanged" % s for s in inbox["unknown_sources"]]
            fresh = [o["id"] for o in inbox["observations"] if o["id"] not in {e["id"] for e in table.get("entries") or []}]
            if fresh:
                out["unknown"].append("inbox observations with no disposition yet: %s (run factory.recipes.learning.ingest)" % ", ".join(fresh))
    return out


def brief(repo, product, *, source_sha256=None, regions=(), text="", width=170, how=None):
    """The retrieval as the text a plan opening and a session start print."""
    r = retrieve(repo, product, source_sha256=source_sha256, regions=regions, text=text)
    L = ["", "RETAINED PARTS, PROVEN METHODS, REJECTED ATTEMPTS (retrieved for this job; derived from the records, not stored; advisory):"]
    if r["candidate"]:
        c = r["candidate"]
        L.append("  candidate %s (%s): %s, %d of %d checks covered.  Parts and what protects them:" % (c["tag"], c["sha256"][:12], c["state"], c["covered"], c["obligations"]))
        if how:
            L.append("    chosen as: %s" % how)
        short = {"VERIFIED": "ok", "INHERITED": "ok*", "UNVERIFIED": "unverified", "FAILED": "FAILED", "OPEN_DEFECT": "open", "BLOCKED": "blocked", "NOT_DECLARED": "-"}
        for p in r["retained_parts"]:
            mark = ">" if p["id"] in r["relevant_parts"] else " "
            s = p["states"]
            L.append(("  %s %-17s look %-10s motion %-10s unity %-10s %s" % (mark, p["id"], short[s["rest_appearance"]], short[s["mechanics"]], short[s["unity_integration"]],
                                                                         ("defects: " + ", ".join(p["open_defects"][:3])) if p["open_defects"] else ""))[:width])
        L.append("    every part outside a job's declared mutable_scope is protected: a writer that changes it is refused (tools/phase/preservation_gate.py).")
    L.append("  audited repair methods (%d): %s" % (len(r["audited_methods"]), ", ".join(r["audited_methods"]))[:width * 3])
    if r["rejected_attempts"]:
        L.append("  attempts already tried and not successful on these parts (an identical attempt is refused; a repeat needs a revised hypothesis):")
        for a in r["rejected_attempts"][:14]:
            L.append(("    %s [%s]: %s (%d)" % (a["defect_id"], ", ".join(a["parts"]) or "-", ", ".join(a["methods"]), a["count"]))[:width])
    if r["rejected_candidates"]:
        L.append("  rejected candidates on record: %d (avatar-projects/%s/candidate-rulings.json; a rejected candidate and its descendants are never a source)" % (r["rejected_candidates"], product))
    for title, rows in (("software capabilities adopted with evidence", r["adopted"]), ("software changes awaiting a bounded qualification (nothing is installed or upgraded)", r["qualifications"]),
                        ("software changes refused for this factory", r["refused"])):
        if rows:
            L.append("  %s:" % title)
            for e in rows:
                L.append(("    %s%s: %s" % (e["id"], (" [%s]" % e["evidence_level"]) if e["evidence_level"] else "", e["smallest_test"] if e["disposition"] == "qualification_needed" else e["why"]))[:width])
    for e in r["unsupported"]:
        L.append(("  ADOPTION NOT SUPPORTED BY ITS EVIDENCE (authorizes nothing): %s: %s" % (e["id"], "; ".join(e["problems"])))[:width * 2])
    for u in r["unknown"]:
        L.append(("  UNKNOWN (blocks nothing): %s" % u)[:width])
    L.append("  This retrieval is ADVISORY.  ENFORCED at launch: tool versions (learning.launch_refusals) and part preservation (tools/phase/preservation_gate.py).")
    return "\n".join(L) + "\n"
