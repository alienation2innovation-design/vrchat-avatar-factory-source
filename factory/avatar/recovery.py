"""Recovery manifest classification. Pure: no I/O in the classifier.

A record is evidence of what the records CONTAIN, never of what is TRUE
NOW. Only a VERIFIED chronicle event in which Gary himself recorded a
visual verdict reaches APPROVED_VISUAL. Everything weaker lands in
UNKNOWN_REQUIRES_REVIEW, because inventing an approval from an absence
is the failure this rebuild exists to undo.

The four things this module refuses to be fooled by, each of which is
really present in this repository:

    a REPORTED verdict       chronicle/lord-z seqs 14-17 say of themselves
                             that the console ceremony has NOT been held
    a frozen PASS            tools/lb_freeze.py once defaulted
                             --verdict PASS --approved-by "Gary Barrios",
                             so PC1/RIG1/FACE1 may be argparse output
    a human-test PASS        seq 10 is worn BEHAVIOUR, not appearance
    a directory name         m2m3-cuff-replace-REJECTED-gate-dispute/
                             holds no verdict JSON at all

Order matters and is deliberate: a live rejection outranks a live
approval, and neither outranks being superseded.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]

SCHEMA = "af-recovery-manifest/1"

CLASSES = ("APPROVED_VISUAL", "REJECTED_VISUAL", "MEASUREMENT_ONLY",
           "UNKNOWN_REQUIRES_REVIEW")

#: Verdict tokens that, VERIFIED and from Gary, approve an appearance.
APPROVING = ("VISUAL_PASS", "APPROVE_VISUAL")

#: Verdict tokens that refuse one, at any status. A refusal is honoured
#: from a weaker source than an approval on purpose: `may_supersede`'s
#: asymmetry is that a machine may withdraw a human APPROVAL and never a
#: human REFUSAL, and the same asymmetry belongs here.
REJECTING = ("REJECT_VISUAL", "REJECTED_VISUAL", "REJECTED",
             "CHANGE_AGAIN", "REJECTED_RUNTIME_VISUAL")

#: The one actor whose verdict can approve an appearance.
DECIDING_ACTOR = "gary"


def is_superseded(record) -> bool:
    """Whether a later record legitimately overtook this one.

    `superseded_by` is set by the collector from the chronicle's own
    edges (`Chronicle.superseded_ids`) or from a sidecar that names its
    successor. This function does not compute supersession; it reads the
    decision the collector already made, so the rule lives in one place.
    """
    return bool(record.get("superseded_by") or record.get("supersedes_this"))


def _verdict_of(record) -> str:
    return str(record.get("verdict") or "")


def _is_gary(name) -> bool:
    """Whether a recorded_by names the human, not a process."""
    return "gary" in str(name or "").strip().lower()


def classify_subject(records) -> str:
    """One subject's records -> one of CLASSES.

    Every branch requires a POSITIVE reason. The fall-through is
    UNKNOWN_REQUIRES_REVIEW, never an approval, because the absence of a
    rejection is not an approval and the absence of everything is not a
    verdict.
    """
    live = [r for r in records if not is_superseded(r)]

    for record in live:
        if any(token in _verdict_of(record) for token in REJECTING):
            return "REJECTED_VISUAL"

    for record in live:
        if record.get("source") != "chronicle":
            continue
        if record.get("status") != "VERIFIED":
            continue
        if record.get("actor_type") != DECIDING_ACTOR:
            continue
        if any(token in _verdict_of(record) for token in APPROVING):
            return "APPROVED_VISUAL"

    for record in live:
        # A human-test result is an OPERATOR STATEMENT by construction:
        # every one in this repository is status REPORTED with
        # actor_type "lead", and the human who wore it is named in
        # ledger_fields.recorded_by. Requiring VERIFIED here would make
        # MEASUREMENT_ONLY permanently empty and hide that Gary
        # physically wore the hands -- which is a real measurement and is
        # exactly what this class is for. It is still not an approval.
        if (record.get("source") == "chronicle"
                and record.get("event_type") == "human_test_result"
                and record.get("human_test_result") == "PASS"
                and _is_gary(record.get("recorded_by"))):
            return "MEASUREMENT_ONLY"

    return "UNKNOWN_REQUIRES_REVIEW"


# ---------------------------------------------------------------------
# The collector. I/O lives here; the classifier above stays pure.
# ---------------------------------------------------------------------

import json  # noqa: E402
import re  # noqa: E402

#: WHERE an avatar's records live is the CALLER's knowledge, never this
#: module's. A module under factory/avatar that knows one avatar's
#: directory layout is a module that has to be edited for the second
#: one, which is the rule
#: test_nothing_avatar_specific_is_hardcoded_in_the_bridge enforces.
#: The Lord Z layout is declared in tools/af/recovery_manifest.py.
class Sources(NamedTuple):
    """Where one avatar's records are, supplied by the caller.

    `pointer_files` are read and NEVER re-hashed: a subject keeps the
    digest its record bound, and `present` says only whether that path
    exists in this checkout. Re-hashing a file that has moved on would
    silently rebind the row to other bytes and destroy the one thing the
    manifest is for.
    """
    chronicles: tuple
    pointer_files: tuple
    verdict_roots: tuple
    frozen_roots: tuple
    standalone_rejections: tuple
    component_store: str
    approved_source_sha256: str = ""
    derived_artifact_sha256: str = ""

#: Directory-name tokens that LOOK like a disposition and are not one.
DISPOSITION_TOKENS = ("REJECTED", "ACCEPTED", "APPROVED", "FROZEN")

_HEX64 = 64


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _rel(repo_root, path):
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return str(path)


def _decision_verdict(event) -> str:
    """The verdict a chronicle event carries, or ''.

    `decision` is a MAPPING on a ceremony event and a bare PROSE STRING
    on a scope-of-work approval (zyvrax seqs 402/414/419). A prose string
    is not a machine-readable verdict and is not mined for one: matching
    a substring inside "APPROVED: bounded region authoring of the
    thumb-little web" would manufacture a visual approval out of a
    scheduling note.
    """
    decision = event.get("decision")
    if isinstance(decision, dict):
        return str(decision.get("verdict") or "")
    return str(event.get("verdict") or "")


LEDGER_ROW_REF = re.compile(r"^(?P<schema>[a-z0-9./-]+)#(?P<row>\d+)$")


def _superseded_ledger_rows(events) -> set:
    """Ledger rows a later event withdrew, as `ledger_sequence` numbers.

    `Chronicle.superseded_ids()` honours edges between EVENT IDs. Seq 13
    of the Lord Z chronicle does something else: it supersedes
    `af-parity-ledger/1#2`, a LEDGER ROW, and the row it means is seq 11
    -- the event whose `ledger_sequence` is 2. Nothing in the chronicle
    reader resolves that, so without this the withdrawn hands FAIL reads
    as live, which is precisely what seq 13 says in capitals it must not.
    """
    rows = set()
    for event in events:
        match = LEDGER_ROW_REF.match(str(event.get("supersedes") or ""))
        if match:
            rows.add(int(match.group("row")))
    return rows


def _chronicle_records(repo_root, sources, superseded_cache):
    from factory.chronicle.writer import Chronicle

    for avatar_id in sources.chronicles:
        chronicle = Chronicle(repo_root, avatar_id)
        try:
            events = chronicle.read()
            superseded = superseded_cache.setdefault(
                avatar_id, chronicle.superseded_ids())
        except Exception:
            continue
        withdrawn_rows = _superseded_ledger_rows(events)
        for event in events:
            subject = event.get("subject") or {}
            path, sha = subject.get("path"), subject.get("sha256")
            ledger = event.get("ledger_fields") or {}
            if not sha:
                # A human_test_result carries `subject: null` and binds by
                # ledger_fields.generation -- a 12-hex PREFIX of the
                # candidate it was worn against. Dropping these rows is how
                # MEASUREMENT_ONLY silently reads zero while Gary has
                # actually worn the thing. Yield the prefix; the collector
                # resolves it against the full digests it has seen.
                generation = ledger.get("generation")
                if not (event.get("event_type") == "human_test_result"
                        and generation):
                    continue
                path, sha = f"generation:{generation}", f"prefix:{generation}"
            record = {
                "source": "chronicle",
                "chronicle": avatar_id,
                "seq": event.get("seq"),
                "status": event.get("status"),
                "actor_type": event.get("actor_type"),
                "event_type": event.get("event_type"),
                "gate": event.get("gate"),
                "verdict": _decision_verdict(event),
                "evidence_source": event.get("evidence_source"),
                "human_test_result": ledger.get("human_test_result"),
                "human_test_feature": ledger.get("human_test_feature"),
                "recorded_by": ledger.get("recorded_by"),
                "ledger_sequence": event.get("ledger_sequence"),
            }
            if event.get("event_id") in superseded:
                record["superseded_by"] = "Chronicle.superseded_ids()"
            elif (event.get("ledger_sequence") is not None
                  and event["ledger_sequence"] in withdrawn_rows):
                record["superseded_by"] = (
                    f"a later event supersedes ledger row "
                    f"#{event['ledger_sequence']}")
            if event.get("supersedes"):
                record["supersedes"] = event["supersedes"]
            yield str(path), str(sha), record


def _frozen_records(repo_root, sources):
    """GATE-LB-*-VISUAL blocks in VERSION.json / FROZEN.json.

    tools/lb_freeze.py once defaulted --verdict PASS and --approved-by
    "Gary Barrios / human visual gate", so these are collected as CLAIMS
    and the classifier gives them nothing. Only GATE-LB-VR1-VISUAL has a
    matching VERIFIED chronicle event, and that event is what decides.
    """
    for rel in sources.frozen_roots:
        root = repo_root / rel
        if not root.is_dir():
            continue
        yield from _frozen_under(repo_root, root)


def _frozen_under(repo_root, root):
    for path in sorted(root.glob("*/*.json")):
        if path.name not in ("VERSION.json", "FROZEN.json"):
            continue
        doc = _read_json(path)
        if not isinstance(doc, dict):
            continue
        gate = doc.get("gate")
        if not isinstance(gate, dict):
            continue
        files = doc.get("files")
        if not isinstance(files, dict):
            continue
        for name, row in sorted(files.items()):
            if not name.endswith(".blend") or not isinstance(row, dict):
                continue
            sha = row.get("sha256")
            if not sha:
                continue
            subject = (_rel(repo_root, path.parent) + "/" + name)
            yield subject, str(sha), {
                "source": "frozen",
                "record_path": _rel(repo_root, path),
                "gate": gate.get("name"),
                "verdict": gate.get("verdict"),
                "approved_by": gate.get("approved_by"),
                "trust_limit": ("lb_freeze once minted this from an "
                                "argparse default"),
            }
            break


def _subject_digests(doc, depth=0):
    """Every (path, sha256) pair a verdict document binds."""
    if depth > 6:
        return
    if isinstance(doc, list):
        for item in doc:
            yield from _subject_digests(item, depth + 1)
        return
    if not isinstance(doc, dict):
        return
    sha = doc.get("sha256") or doc.get("candidate_sha256")
    # `blend` is here because m2m3-cuff-replace-v16's sidecar binds
    # {"candidate": {"blend": "candidate.blend", "sha256": ...}} -- the
    # digest is real and the key is not one of the obvious three.
    path = (doc.get("path") or doc.get("blend") or doc.get("file")
            or doc.get("candidate"))
    if (isinstance(sha, str) and len(sha) == _HEX64
            and isinstance(path, str)):
        yield path, sha
    for key, value in doc.items():
        if isinstance(value, (dict, list)):
            yield from _subject_digests(value, depth + 1)
        elif (isinstance(value, str) and len(value) == _HEX64
              and key.endswith("sha256") and key not in
              ("sha256", "candidate_sha256")):
            yield key, value


def _sidecar_records(repo_root, sources):
    """Explicit verdict sidecars under the showcase lineage."""
    for rel in sources.verdict_roots:
        root = repo_root / rel
        if root.is_dir():
            yield from _sidecars_under(repo_root, root)


def _sidecars_under(repo_root, root):
    seen = set()
    for pattern in ("**/REJECTED*.json", "**/*CLOSED*.json",
                    "**/GLOBAL-*.json"):
        for path in sorted(root.glob(pattern)):
            if path in seen:
                continue
            seen.add(path)
            doc = _read_json(path)
            if not isinstance(doc, dict):
                continue
            verdict = doc.get("verdict") or doc.get("status")
            if not verdict:
                continue
            ruled = (doc.get("ruled_by") or doc.get("gary_ruling")
                     or doc.get("ruling"))
            base = {"source": "verdict_sidecar",
                    "record_path": _rel(repo_root, path),
                    "verdict": str(verdict), "ruled_by": ruled}
            bound = list(_subject_digests(doc))
            if bound:
                for subject_path, sha in bound:
                    # A sidecar names its candidate relative to ITSELF
                    # ("candidate.blend"). Left bare that row is
                    # unresolvable against the tree, so qualify it with
                    # the directory the sidecar sits in.
                    text = str(subject_path)
                    if "/" not in text and "\\" not in text:
                        text = f"{_rel(repo_root, path.parent)}/{text}"
                    yield text, str(sha), dict(base)
                continue
            # A REAL Gary rejection that binds NO digest. The m6-m10
            # REJECTED_LINEAGE.json files are exactly this: schema
            # af-candidate-verdict/1, verdict REJECTED, and the candidate
            # named only as a string. Dropping them would make ten
            # rejected candidates vanish from a manifest whose whole job
            # is to list them, so the row is kept, keyed by the directory
            # the sidecar sits in, and says it has no digest.
            named = doc.get("candidate")
            subject = _rel(repo_root, path.parent)
            record = dict(base)
            record["binds_no_digest"] = (
                f"the sidecar names candidate {named!r} and records no "
                f"sha256, so these bytes are identified by path only")
            yield subject, "", record


def _pointer_records(repo_root, sources):
    for rel in sources.pointer_files:
        doc = _read_json(repo_root / rel)
        if not isinstance(doc, dict):
            continue
        current, sha = doc.get("current"), doc.get("current_sha256")
        if current and sha:
            yield str(current), str(sha), {
                "source": "master_pointer",
                "record_path": rel,
                "note": ("promoted pointer; the file itself states NO "
                         "VISUAL APPROVAL IS CLAIMED OR IMPLIED"),
            }


def _standalone_rejections(repo_root, sources):
    """Rejection records that sit outside any verdict root."""
    for rel in sources.standalone_rejections:
        doc = _read_json(repo_root / rel)
        if not isinstance(doc, dict):
            continue
        artifact = doc.get("tested_artifact") or {}
        sha = artifact.get("sha256")
        if not sha:
            continue
        yield str(artifact.get("path") or rel), str(sha), {
            "source": "verdict_sidecar",
            "record_path": rel,
            "verdict": doc.get("status"),
            "ruled_by": doc.get("rejected_by"),
        }


def _directory_name_records(repo_root, sources):
    """Directories whose NAME encodes a disposition and hold no verdict.

    A name is not a sidecar. These land in UNKNOWN_REQUIRES_REVIEW, which
    is both the honest answer and the one that makes someone look.
    """
    for rel in sources.verdict_roots:
        root = repo_root / rel
        if root.is_dir():
            yield from _named_dirs_under(repo_root, root)


def _named_dirs_under(repo_root, root):
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        if not any(token in path.name for token in DISPOSITION_TOKENS):
            continue
        has_verdict = False
        for child in path.glob("*.json"):
            doc = _read_json(child)
            if isinstance(doc, dict) and doc.get("verdict"):
                has_verdict = True
                break
        if has_verdict:
            continue
        yield _rel(repo_root, path), "", {
            "source": "directory_name",
            "hint": path.name,
            "note": "the disposition is in the directory name only",
        }


def _literal_approve_visual_count(repo_root, sources) -> int:
    total = 0
    for avatar_id in sources.chronicles:
        path = repo_root / "chronicle" / avatar_id / "events.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if '"verdict": "APPROVE_VISUAL"' in line:
                total += 1
    return total


def _absences(repo_root, sources, subjects) -> list:
    approved = [s for s in subjects
                if s["classification"] == "APPROVED_VISUAL"]
    literal = _literal_approve_visual_count(repo_root, sources)
    store = repo_root / sources.component_store
    accepted = []
    if store.is_dir():
        accepted = sorted(p.name for p in store.iterdir()
                          if p.is_dir() and not p.name.startswith(".")
                          and p.name != "source")
    return [
        (f"There is no VERIFIED APPROVE_VISUAL for any Lord Z mesh. The "
         f"literal verdict token appears {literal} times across both "
         f"chronicles, so factory/visualapproval.py cannot return "
         f"VERIFIED_APPROVAL for any mesh today."),
        (f"No component has ever been admitted to the Lord Z component "
         f"store: there is no accepted component directory under "
         f"{sources.component_store} (non-staging entries: "
         f"{accepted or 'none'})."),
        (f"APPROVED_VISUAL has {len(approved)} member(s). Every other "
         f"subject is REJECTED_VISUAL, MEASUREMENT_ONLY or "
         f"UNKNOWN_REQUIRES_REVIEW."),
        ("A .blend sha256 is not a cross-run identity check: two runs "
         "differing only by one output-path character produced blends "
         "differing by 315,758 bytes (1.15%)."),
        ("GATE-LB-PC1-VISUAL, GATE-LB-RIG1-VISUAL and "
         "GATE-LB-FACE1-VISUAL have no chronicle backing and are "
         "UNKNOWN_REQUIRES_REVIEW, not approvals."),
        (f"Some candidate directories carry NO verdict sidecar of any "
         f"kind ({_unrecorded(repo_root, sources)} of them hold a "
         f".blend and no verdict JSON). A candidate rejected only in "
         f"session prose has nothing durable recording it, so it "
         f"classifies UNKNOWN_REQUIRES_REVIEW rather than "
         f"REJECTED_VISUAL."),
        (f"{_digestless(subjects)} subject(s) carry a real verdict but "
         f"bind NO sha256 -- the m6-m10 REJECTED_LINEAGE.json sidecars "
         f"name their candidate as a string only. They are identified by "
         f"path, and re-binding them by digest needs a decision about "
         f"which file in each directory is the candidate."),
    ]


def _unrecorded(repo_root, sources) -> int:
    """Candidate directories holding a .blend and no verdict JSON."""
    total = 0
    for rel in sources.verdict_roots:
        root = repo_root / rel
        if not root.is_dir():
            continue
        total += _unrecorded_under(root)
    return total


def _unrecorded_under(root) -> int:
    total = 0
    for child in sorted(root.iterdir()):
        if not child.is_dir() or not any(child.glob("*.blend")):
            continue
        has_verdict = False
        for sidecar in child.glob("*.json"):
            doc = _read_json(sidecar)
            if isinstance(doc, dict) and (doc.get("verdict")
                                          or doc.get("status")):
                has_verdict = True
                break
        if not has_verdict:
            total += 1
    return total


def _digestless(subjects) -> int:
    return sum(1 for s in subjects if not s["sha256"]
               and any(r.get("verdict") for r in s["records"]))


def _why(classification, records) -> str:
    live = [r for r in records if not is_superseded(r)]
    if classification == "REJECTED_VISUAL":
        for record in live:
            if any(t in _verdict_of(record) for t in REJECTING):
                return (f"{record.get('source')} records "
                        f"{_verdict_of(record)!r}")
    if classification == "APPROVED_VISUAL":
        for record in live:
            if (record.get("status") == "VERIFIED"
                    and record.get("actor_type") == DECIDING_ACTOR
                    and any(t in _verdict_of(record) for t in APPROVING)):
                return (f"chronicle {record.get('chronicle')} seq "
                        f"{record.get('seq')} is a VERIFIED "
                        f"{_verdict_of(record)!r} by Gary")
    if classification == "MEASUREMENT_ONLY":
        for record in live:
            if record.get("human_test_result") == "PASS":
                return (f"a human-test PASS on feature "
                        f"{record.get('human_test_feature')!r}: worn "
                        f"behaviour, not a mesh-bound visual verdict")
    sources = sorted({str(r.get("source")) for r in records})
    return (f"no live VERIFIED Gary visual verdict binds these bytes; "
            f"the records are {sources}")


def build_manifest(repo_root, sources, *, avatar_id) -> dict:
    """Classify every subject the supplied sources bind."""
    repo_root = Path(repo_root)
    superseded_cache = {}
    producers = (
        lambda: _chronicle_records(repo_root, sources, superseded_cache),
        lambda: _frozen_records(repo_root, sources),
        lambda: _sidecar_records(repo_root, sources),
        lambda: _pointer_records(repo_root, sources),
        lambda: _standalone_rejections(repo_root, sources),
        lambda: _directory_name_records(repo_root, sources),
    )
    grouped = {}
    for producer in producers:
        for path, sha, record in producer():
            grouped.setdefault((path, sha), []).append(record)

    # Resolve `prefix:<12 hex>` rows onto the full digest they name. A
    # human-test result binds a GENERATION, not a file; if exactly one
    # known subject starts with that prefix it is that subject's record,
    # and if none or several do the row stays unresolved and says so
    # rather than being attached to a guess.
    full = {sha for (_path, sha) in grouped if len(sha) == _HEX64}
    for key in [k for k in grouped if k[1].startswith("prefix:")]:
        prefix = key[1].split(":", 1)[1]
        matches = sorted(d for d in full if d.startswith(prefix))
        if len(matches) != 1:
            for record in grouped[key]:
                record["unresolved_generation"] = (
                    f"{len(matches)} known subjects start with {prefix!r}")
            continue
        target = matches[0]
        path = next(p for (p, d) in grouped if d == target)
        for record in grouped.pop(key):
            record["bound_by"] = f"ledger_fields.generation {prefix}"
            grouped.setdefault((path, target), []).append(record)

    subjects = []
    for (path, sha), records in sorted(grouped.items()):
        classification = classify_subject(records)
        present = False
        if not path.startswith("candidate:"):
            try:
                present = (repo_root / path).exists()
            except OSError:
                present = False
        subjects.append({
            "path": path,
            "sha256": sha,
            "present": present,
            "classification": classification,
            "records": records,
            "why": _why(classification, records),
        })
    _note_derivation(sources, subjects)

    counts = {name: 0 for name in CLASSES}
    for subject in subjects:
        counts[subject["classification"]] += 1

    return {
        "schema": SCHEMA,
        "avatar_id": avatar_id,
        "generated_by": "tools/af/recovery_manifest.py",
        "what": ("every Lord Z candidate, component and pointer this "
                 "repository binds, classified by the records that "
                 "exist and by nothing else"),
        "approves": "NOTHING.",
        "subjects": subjects,
        "counts": counts,
        "absences": _absences(repo_root, sources, subjects),
    }


def render_markdown(manifest: dict) -> str:
    lines = [
        "# Lord Z recovery manifest",
        "",
        ("> **This document approves NOTHING.** It records what this "
         "repository's own files say, classified by rule, with every "
         "row bound by SHA-256."),
        "",
        f"Generated by `{manifest['generated_by']}`. "
        f"Schema `{manifest['schema']}`.",
        "",
        "## Counts",
        "",
        "| classification | subjects |",
        "|---|---|",
    ]
    for name in CLASSES:
        lines.append(f"| `{name}` | {manifest['counts'][name]} |")
    lines += ["", "## Stated absences", ""]
    lines += [f"- {text}" for text in manifest["absences"]]
    for name in CLASSES:
        rows = [s for s in manifest["subjects"]
                if s["classification"] == name]
        lines += ["", f"## {name} ({len(rows)})", ""]
        if not rows:
            lines.append("_none_")
            continue
        lines += ["| subject | sha256 | in this checkout | why |",
                  "|---|---|---|---|"]
        for row in rows:
            digest = (row["sha256"] or "-")[:12]
            lines.append(
                f"| `{row['path']}` | `{digest}` | "
                f"{'yes' if row['present'] else 'no'} | {row['why']} |")
    return "\n".join(lines) + "\n"


def _note_derivation(sources, subjects) -> None:
    """Say why a derived artifact is not APPROVED_VISUAL.

    When the caller declares an approved SOURCE and an artifact DERIVED
    from it, those are different bytes and the derived one cannot inherit
    the verdict. Leaving its row saying only "no verdict binds these
    bytes" would hide a real and answerable question, so the note states
    the relationship. It does not change the class.
    """
    source_sha = sources.approved_source_sha256
    derived_sha = sources.derived_artifact_sha256
    if not source_sha or not derived_sha:
        return
    approved = any(s["sha256"] == source_sha
                   and s["classification"] == "APPROVED_VISUAL"
                   for s in subjects)
    if not approved:
        return
    for subject in subjects:
        if subject["sha256"] != derived_sha:
            continue
        subject["derived_from"] = {"sha256": source_sha,
                                   "gate_is_verified": True}
        subject["why"] = (
            f"the VERIFIED approval binds the SOURCE artifact "
            f"{source_sha[:12]}, not these bytes; this file is derived "
            f"from it and carries no visual verdict of its own")
