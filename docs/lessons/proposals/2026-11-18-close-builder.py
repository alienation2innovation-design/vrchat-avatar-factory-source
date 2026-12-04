"""Build the close declarations for the two iterations left open since 2026-11-05 from the scan itself: every hit is classified by an explicit rule, shown, and
checked with the tool's own check_declaration before anything is written.  usage: python close_iter.py check|write"""
import json
import sys
from pathlib import Path

from factory.chronicle import iteration as IT

REPO = Path(".")
PROPOSAL = "docs/lessons/proposals/2026-11-18-close-plan-770304e1.json"
PLAN, WRITER = "plan-20261105T063835Z-770304e1", "writer-20261105T074429Z-cd5ef78b"

# ---- the proposal: the lesson lines written since the plan opened (docs/lessons/LESSONS.md), plus four written now for withdrawals that had no line of their own
lessons = []
for ln in (REPO / "docs/lessons/LESSONS.md").read_text(encoding="utf-8").splitlines():
    f = [x.strip() for x in ln.split(" | ")]
    if len(f) >= 7 and f[0].startswith("L-") and f[1] >= "2026-11-05":
        rule = f[5][len("the general rule:"):].strip() if f[5].lower().startswith("the general rule:") else f[5]
        if f[4] and rule:
            lessons.append({"source": "docs/lessons/LESSONS.md " + f[0], "date": f[1], "topic": f[3], "headline": f[4], "the_general_rule": rule})
lessons += [
    {"source": "written at this close (arm candidate v003 / v006 and forearm target r5 author reviews)", "headline": "the author withdrew saved variants after matched views of the saved file showed a new visible defect (a collar that crumpled when the arms were raised; a bump under the elbow crease)",
     "the_general_rule": "a saved variant is judged from matched views of the saved file before it is reported; one that adds a visible defect is withdrawn by its author, kept and labelled, and is never the base of the next variant"},
    {"source": "written at this close (avatar-projects/lord-z/region-mechanics/motion/shoulder-*-scripted-convention.json)", "headline": "a scripted clavicle share used as a shoulder driver in test poses was withdrawn on 2026-11-12",
     "the_general_rule": "a pose convention used for testing is recorded as a test convention with its date and status; when it is withdrawn the record says so and later captures do not cite it as the avatar's own behaviour"},
    {"source": "written at this close (avatar-projects/lord-z/diagnostics/2026-11-16-z4m-finish-reconciliation/reconciliation.json)", "headline": "a statement that the editors were closed was withdrawn for Blender after a process was found",
     "the_general_rule": "whether an application is closed is read from the process list at the moment of the statement, per application, and never carried over from an earlier check"},
    {"source": "written at this close (contracts/pipeline/defect-records.jsonl, ear hoops and trouser silhouette)", "headline": "an anchor rule that landed on the wrong surface and a premature request for a trade-off decision were withdrawn in the defect records",
     "the_general_rule": "a repair rule is checked against where it lands on the actual surface before it is recorded as the method; a decision is asked of Gary only after the measured alternatives exist"},
]
proposal = {"schema": "af-lesson-proposal-list/1", "written_utc": "2026-11-19", "for_close_of": [WRITER, PLAN],
            "status": "PROPOSED only: none of these is admitted to the Chronicle, retained or enforced by this file; admission is `lessons admit` with its own enforcement and negative regression",
            "lessons": lessons}

ITEMS = {  # source -> (kind, why it is a correction)
    "avatar-projects/lord-z/diagnostics/2026-11-16-z4m-finish-reconciliation/reconciliation.json": "RETRACTION",
    "contracts/pipeline/defect-records.jsonl": "RETRACTION",
    "contracts/recipes/capabilities/software-capabilities.json": "RETRACTION",
    "docs/handoffs/2026-11-06-studio-terminal-continuation.md": "RETRACTION",
    "docs/lessons/LESSONS.md": "RETRACTION",
    "docs/handoffs/2026-11-01-arm-reference-and-clothing-continuation.md": "GARY_CORRECTION",
    "docs/handoffs/2026-11-01-arm-reference-recovery.md": "GARY_CORRECTION",
    "avatar-projects/lord-z/region-mechanics/motion/shoulder-left-scripted-convention.json": "REJECTED_APPROACH",
    "avatar-projects/lord-z/region-mechanics/motion/shoulder-right-scripted-convention.json": "REJECTED_APPROACH",
}
WORD_ONLY = {
    "avatar-projects/lord-z/diagnostic-authority.json": "Gary's scope instruction recorded verbatim in the authority file (this instruction supersedes earlier freezes for one separate candidate); an authorization record, not a correction of work",
    "avatar-projects/lord-z/motion/leg-direction-basis-v2.md": "version succession note of a motion basis document (v2 supersedes v1, which stays as history); no claim is corrected by the word",
    "avatar-projects/lord-z/reference-package/evidence/arm-left/round5_v013_UNITY-VERIFICATION-PACKET-v013.md": "the packet states which earlier plan document it replaces for v013; a document succession, and the packet is prepared-not-run",
    "docs/FACTORY-OPERATIONS.md": "REFUSED is the name of an operation-result state in the operations reference; a state name, not a verdict on work",
    "docs/handoffs/2026-11-05-studio-ops-bridge.md": "REFUSED appears as the operation-result state a fenced bridge call receives; a state name in a description of behaviour",
    "docs/handoffs/2026-11-05-studio-prepared-operation.md": "REFUSED appears as the operation-result state of reproduced cases; a state name in a description of behaviour",
}


def classify(src):
    if src in ITEMS:
        return "item", ITEMS[src]
    if src in WORD_ONLY:
        return "word", WORD_ONLY[src]
    if src.startswith("avatar-projects/lord-z/reference-package/evidence/") and src.endswith(".json"):
        return "item", "REJECTED_APPROACH"                          # author reviews and capture indexes recording variants withdrawn by their author
    if src.startswith("avatar-projects/lord-z/reference-package/evidence/") and src.endswith(".py"):
        return "word", "program text of a tracked evidence copy of a step: REFUSED is the word of its own refusal message (an existing file with other bytes is never replaced)"
    if src.startswith("avatar-projects/lord-z/motion/") and src.endswith(".json"):
        return "word", "`supersedes` is the version-succession field of a motion suite / profile file naming its previous version; no claim is corrected by it"
    if src.startswith("avatar-projects/lord-z/ship/SHIP-CANDIDATE-"):
        return "word", "`supersedes` is a field of the per-candidate pointer and its value is null; the pointer records a successor, it corrects nothing"
    if src.startswith("docs/lessons/proposals/2026-11-18-close-"):
        return "word", "a file of this close itself (the proposal list or a close declaration): it quotes the scanned words while accounting for them"
    if src.startswith("tests/"):
        return "word", "test code: the matched words are the refusal / state strings and field names the tests assert on; the behaviour under test and its lessons are recorded in the handoff updates and lesson lines of the same commits (listed in the proposal of this close)"
    if src.startswith(("factory/", "tools/")):
        return "word", "program code: the matched words are refusal messages, result-state names or field names in the code; the corrections these changes implement are recorded in the handoff updates and lesson lines of the same commits (listed in the proposal of this close)"
    return None, None


def build(iteration_id, extra):
    opened = IT._find(REPO, "lord-z", iteration_id)
    hits = IT.omission_scan(REPO, opened["head_sha"], opened.get("dirty_baseline"))
    items, nots, unknown = [], [], []
    for h in hits:
        kind, val = classify(h["source"])
        if kind == "item":
            items.append({"kind": val, "evidence_path": h["source"], "disposition": "PROPOSED:" + PROPOSAL,
                          "note": "the correction is recorded in this file itself; its general rules are in the proposal, which is not an admitted lesson"})
        elif kind == "word":
            nots.append({"source": h["source"], "why": val})
        else:
            unknown.append(h["source"])
    decl = dict({"schema": IT.CLOSE_SCHEMA, "items": items, "not_lessons": nots,
                 "declared_by": "Lead (Claude Code), 2026-11-18; classification rules in the builder kept beside this declaration",
                 "what_this_is": "an accounting of every correction-shaped word added since the iteration opened; it records no Gary verdict and admits no lesson"}, **extra)
    return opened, decl, unknown, len(hits)


writer_extra = {"outcome": "SUCCESS", "outcome_evidence": "docs/handoffs/2026-11-03-lord-z-review-packet.md (table row z4d: 14 left finger-end weight rows on z4c, longest stretched left-finger edge 127/112/112 -> 67/80/80 mm, retained); contracts/pipeline/defect-records.jsonl rows of lz-finger-webs",
                "retention": [{"method": "declared per-vertex skin weight rows for finger-end vertices that were weighted to a neighbouring finger (tools/phase/hand_rows.py, tools/phase/skin_weight_rows.py), checked by the gesture stretch measurement",
                               "disposition": "NON_TRANSFERABLE_WITH_REASON",
                               "reason": "the 14 rows name vertices and bones of this one mesh and transfer to no other avatar. The reusable part, the declared-rows tools, already exists as tracked code, but it has no unit test, so a lesson with a negative regression cannot honestly be admitted at this close; that missing test is an open follow-up, stated here rather than hidden"}]}
mode = sys.argv[1]
out = {}
if mode == "write":
    p = REPO / PROPOSAL; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(proposal, indent=1) + "\n", encoding="utf-8", newline="\n")
for it, extra in ((WRITER, writer_extra), (PLAN, {})):
    opened, decl, unknown, n = build(it, extra)
    chk = IT.check_declaration(REPO, "lord-z", opened, decl) if (REPO / PROPOSAL).is_file() else {"problems": ["proposal not written yet"]}
    print(it, "hits", n, "items", len(decl["items"]), "not_lessons", len(decl["not_lessons"]), "unclassified", unknown, "problems", chk["problems"][:6])
    out[it] = decl
    if mode == "write":
        d = REPO / "docs/lessons/proposals" / ("2026-11-18-close-declaration-%s.json" % it)
        d.write_text(json.dumps(decl, indent=1) + "\n", encoding="utf-8", newline="\n")
print("proposal lessons:", len(lessons))
