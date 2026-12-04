"""The canonical entrypoint for the Lord Z cuff REPLACE operation.

WHY THIS FILE EXISTS. The Replacement Contract was tested code and
evidence and was not on the production route, so nothing stopped the next
cuff rebuild appending beside the original exactly as the last four did.
This is the route. `blender_scripts/qa/cuff_rebuild.py` is launched from
here and from nowhere else, inside a transaction that cannot issue
permission to add a cuff component until the declared fused-cuff
ownership mask has been removed or superseded in the same transaction.

THE ONE PROPERTY IT ENFORCES:

    authorise_component() raises unless declare_removal() has already
    matched the BOUND mask digests, in this transaction object.

    commit() raises unless the post-state census shows the old fused
    cuff absent and exactly one visible cuff assembly per wrist.

Neither can be satisfied by intent. `declare_removal` compares the caller's
digests against `docs/r14/evidence/replacement-contract/
old-cuff-ownership.json`, and `commit` runs the same
`factory.qa.replacement.contract_refusals` the ten gates run, against a
census measured from the candidate. A stage that appends therefore fails
at the point it asks for permission, and a stage that lies about having
removed the mask fails at commit.

WHAT IS BOUND, and where each figure comes from:

    foundation B sha256          the body the cuff is rebuilt onto
    Meshy master sha256          the approved visual target (rule 9)
    Left/Right ownership masks   face-index digests, 1 component,
                                 2 boundary loops each
    operation                    REPLACE
    expected multiplicity        exactly one visible cuff per wrist

All five live in `contracts/pipeline/cuff-replacement.json` and are
re-verified against the files on disk every run. A binding that no longer
matches its subject is refused before anything else happens.

THIS STAGE IS HOST-SIDE. It declares `resource: host` because in this
boundary it does not open Blender: it verifies, gates and records. The
`--execute` route that launches the Blender writer is present and
deliberately unused until Gary lifts the production stop, and it is
refused rather than silently skipped.

    python -m tools.af.cuff_replace binding
    python -m tools.af.cuff_replace verify --census <census.json> [--label L]
    python -m tools.af.cuff_replace control
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from factory.qa import replacement
from factory.qa import replacementgates

REPO = Path(__file__).resolve().parents[2]

#: The pipeline contract this entrypoint is declared by. Named literally
#: so the archaeology reader finds it.
PIPELINE_CONTRACT = "contracts/pipeline/cuff-replacement.json"

#: The Replacement Contract it enforces.
REPLACEMENT_CONTRACT = "contracts/pipeline/replacement-contract.json"

#: The measured ownership masks. Produced read-only by
#: `blender_scripts/qa/old_cuff_ownership.py`; nothing here recomputes
#: them, so a mask that changed is a refusal rather than a silent
#: re-measurement.
#: SUPERSEDED 2026-09-17. The v1 masks left 5 Left and 7 Right garment
#: faces past their proximal edge and were measured with a classifier
#: that read the hands material out of the body atlas. The v1 record is
#: preserved unmodified beside its sidecar
#: `old-cuff-ownership.SUPERSEDED.json`.
OWNERSHIP_SUPERSEDED = ("docs/r14/evidence/replacement-contract/"
                        "old-cuff-ownership.json")
OWNERSHIP = ("docs/r14/evidence/replacement-contract/ownership-v2/"
             "cuff-ownership-mask-v2.json")

#: Where every run of this entrypoint is recorded. Tracked, because the
#: workflow compiler's round-trip proof needs an artefact that names the
#: stage that produced it.
TRANSACTIONS = ("docs/r14/evidence/replacement-contract/"
                "cuff-replace-transactions.json")

#: The node this entrypoint implements.
NODE_ID = "cuff_replace_transaction"

#: The Blender writer this transaction owns. It is launched from here and
#: from nowhere else; `test_cuff_replace_integration` asserts that no
#: other tracked launcher invokes it.
WRITER = "blender_scripts/qa/cuff_rebuild.py"


class ReplacementRefused(Exception):
    """The transaction refused. Carries every rule that refused it."""

    def __init__(self, refusals, stage=""):
        self.refusals = list(refusals)
        self.stage = stage
        super().__init__("%s refused by %d rule(s): %s"
                         % (stage or "transaction", len(self.refusals),
                            "; ".join(self.refusals)))


class AppendWithoutRemoval(ReplacementRefused):
    """A component was requested before the mask was removed.

    This is the defect, caught at the moment it is attempted rather than
    at a review three boards later.
    """


def _sha256(path):
    p = Path(path)
    if not p.is_absolute():
        p = REPO / p
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def binding(root=REPO):
    """The bound operation, read from the pipeline contract."""
    data = json.loads((Path(root) / PIPELINE_CONTRACT).read_text(
        encoding="utf-8"))
    return data["binding"]


def verify_binding(root=REPO):
    """Every bound subject still matches the file it names.

    Returns (ok, findings). A binding is a claim about specific bytes and
    it is re-checked every run, because the whole class of failure this
    entrypoint exists for is a record read as present-tense truth.
    """
    b = binding(root)
    out = []
    got = _sha256(b["foundation"]["path"])
    out.append({"subject": "foundation B",
                "path": b["foundation"]["path"],
                "expected": b["foundation"]["sha256"],
                "actual": got, "ok": got == b["foundation"]["sha256"]})
    got = _sha256(b["visual_target"]["path"])
    out.append({"subject": "Meshy master visual target",
                "path": b["visual_target"]["path"],
                "expected": b["visual_target"]["sha256"],
                "actual": got, "ok": got == b["visual_target"]["sha256"]})

    own_path = Path(root) / OWNERSHIP
    own = json.loads(own_path.read_text(encoding="utf-8")) \
        if own_path.is_file() else {}
    for side, want in b["ownership_mask"].items():
        measured = ((own.get("sides") or {}).get(side)
                    or {}).get("ownership_mask") or {}
        ok = (measured.get("face_index_sha256") == want["face_index_sha256"]
              and measured.get("faces") == want["faces"]
              and measured.get("components") == want["components"]
              and measured.get("boundary_loops") == want["boundary_loops"])
        out.append({"subject": "%s ownership mask" % side,
                    "path": OWNERSHIP,
                    "expected": want["face_index_sha256"],
                    "actual": measured.get("face_index_sha256"),
                    "faces": measured.get("faces"),
                    "ok": bool(ok)})

    out.append({"subject": "operation",
                "expected": "REPLACE",
                "actual": b.get("operation"),
                "ok": b.get("operation") == "REPLACE"})
    out.append({"subject": "expected visible multiplicity per wrist",
                "expected": 1,
                "actual": b.get("expected_visible_instances_per_wrist"),
                "ok": b.get("expected_visible_instances_per_wrist") == 1})
    return all(row["ok"] for row in out), out


class CuffReplaceTransaction:
    """One cuff REPLACE. The only route to a cuff component.

    Usage, and the order is the enforcement:

        tx = CuffReplaceTransaction.open()
        tx.declare_removal({"Left": "<digest>", "Right": "<digest>"})
        tx.authorise_component("Beeruz_ArmCuff_Left")
        tx.commit(post_census)

    Calling `authorise_component` first raises `AppendWithoutRemoval`.
    That is the whole point: the previous four rebuilds would have
    stopped there.
    """

    def __init__(self, bound, root=REPO):
        self.binding = bound
        self.root = Path(root)
        self.removed = {}
        self.superseded = {}
        self.components = []
        self.events = []
        #: the writer's exact set test: bound mask face IDs still alive
        self.residual = None

    @classmethod
    def open(cls, root=REPO):
        ok, findings = verify_binding(root)
        if not ok:
            bad = [f["subject"] for f in findings if not f["ok"]]
            raise ReplacementRefused(
                ["binding: %s no longer matches the bytes it names"
                 % ", ".join(bad)], stage="open")
        tx = cls(binding(root), root)
        tx.events.append("opened; binding verified against disk")
        return tx

    # -- the removal, which must come first ---------------------------
    def declare_removal(self, digests, *, superseded_by=None):
        """Record that the bound masks are removed in THIS transaction.

        `superseded_by` covers Gary's "removed OR superseded": a mask may
        be satisfied by a named upstream stage that already took those
        faces off the body, and that name is recorded rather than
        assumed.
        """
        want = self.binding["ownership_mask"]
        for side, spec in want.items():
            given = digests.get(side)
            if given != spec["face_index_sha256"]:
                raise ReplacementRefused(
                    ["rule 2: %s removal names digest %r, and the bound "
                     "mask is %r. A stage that cannot name the faces it "
                     "removes cannot prove it removed them"
                     % (side, (given or "")[:16], spec["face_index_sha256"][:16])],
                    stage="declare_removal")
            self.removed[side] = spec["face_index_sha256"]
            if superseded_by:
                self.superseded[side] = superseded_by
        self.events.append(
            "removal declared for %s%s"
            % (", ".join(sorted(self.removed)),
               " (superseded by %s)" % superseded_by if superseded_by
               else ""))
        return dict(self.removed)

    # -- and only then the component ----------------------------------
    def authorise_component(self, name):
        """Permission to add one cuff component. Refused without removal."""
        missing = [s for s in self.binding["ownership_mask"]
                   if s not in self.removed]
        if missing:
            raise AppendWithoutRemoval(
                ["rule 4: %r was requested while the fused cuff mask for "
                 "%s is still on the body. A separate cuff may not be "
                 "added beside the one it replaces"
                 % (name, ", ".join(sorted(missing)))],
                stage="authorise_component")
        self.components.append(name)
        self.events.append("authorised component %s" % name)
        return name

    # -- and the post-state decides -----------------------------------
    def declaration(self, *, numeric_verdict="PASS"):
        """The Replacement Contract declaration this transaction makes."""
        b = self.binding
        return {
            "stage": NODE_ID,
            "entrypoint": "tools/af/cuff_replace.py",
            "operation": b["operation"],
            "feature": b["feature"],
            "receiving_object": b["receiving_object"],
            "ownership_mask": {
                side: dict(spec) for side, spec in b["ownership_mask"].items()
            } if self.removed else {},
            "preservation_scope": replacement.PRESERVATION_SCOPE,
            "preserved_inside_mask": 0 if self.removed else None,
            "uniqueness_evidence": replacement.UNIQUENESS_EVIDENCE,
            "compared_with": "approved_target",
            "approved_target": {
                "blend": b["visual_target"]["path"],
                "sha256": b["visual_target"]["sha256"]},
            "numeric_verdict": numeric_verdict,
            "components_authorised": list(self.components),
            "superseded_by": dict(self.superseded),
            "surviving_bound_mask_face_ids": dict(self.residual)
            if self.residual is not None else None,
        }

    def commit(self, census, *, numeric_verdict="PASS"):
        """Refuse or accept, on the measured post-state."""
        decl = self.declaration(numeric_verdict=numeric_verdict)
        refusals = replacement.contract_refusals(
            decl, census, target=self.binding["visual_target"]["sha256"])
        verdicts = replacementgates.evaluate(
            decl, census, self.binding["visual_target"]["sha256"])
        failed = [v["gate"] for v in verdicts if v["status"] == "FAIL"]
        self.events.append(
            "commit evaluated: %d refusal(s), %d gate(s) FAIL"
            % (len(refusals), len(failed)))
        result = {"declaration": decl, "refusals": refusals,
                  "gates_failed": failed,
                  "gates": [{"gate": v["gate"], "status": v["status"]}
                            for v in verdicts],
                  "events": list(self.events)}
        if refusals:
            raise ReplacementRefused(refusals, stage="commit")
        return result


def gate(census, root=REPO, *, removal_digests=None, components=(),
         numeric_verdict="PASS", residual=None):
    """Run one candidate through the real transaction. Never a fixture.

    `removal_digests` is what the candidate's producer claims it removed.
    A candidate that removed nothing passes `None`, which is how the
    rejected stacked-cuff candidate is judged: it never removed anything
    and never could have named a digest.
    """
    tx = CuffReplaceTransaction.open(root)
    tx.residual = residual
    try:
        if removal_digests:
            tx.declare_removal(removal_digests)
        for name in components:
            tx.authorise_component(name)
        return True, tx.commit(census, numeric_verdict=numeric_verdict)
    except ReplacementRefused as exc:
        decl = tx.declaration(numeric_verdict=numeric_verdict)
        verdicts = replacementgates.evaluate(
            decl, census, tx.binding["visual_target"]["sha256"])
        return False, {"declaration": decl,
                       "refused_at": exc.stage,
                       "refusals": exc.refusals,
                       "gates_failed": [v["gate"] for v in verdicts
                                        if v["status"] == "FAIL"],
                       "gates": [{"gate": v["gate"], "status": v["status"]}
                                 for v in verdicts],
                       "events": list(tx.events)}


def record(entry, root=REPO):
    """Append one run to the tracked transaction log."""
    path = Path(root) / TRANSACTIONS
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
    else:
        doc = {"schema": "af-cuff-replace-transactions/1",
               "node_id": NODE_ID,
               "stage": ("R1. Replace the fused cuff and place exactly "
                         "one cuff assembly per wrist"),
               "entrypoint": "tools/af/cuff_replace.py",
               "pipeline_contract": PIPELINE_CONTRACT,
               "produced_by": ("python -m tools.af.cuff_replace -- every "
                               "run of the canonical cuff REPLACE "
                               "entrypoint appends here"),
               "approves": "NOTHING.",
               "runs": []}
    doc["runs"] = [r for r in doc["runs"]
                   if r.get("label") != entry.get("label")]
    doc["runs"].append(entry)
    doc["runs"].sort(key=lambda r: r.get("label", ""))
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8",
                    newline="\n")
    return path


def _census(path):
    p = Path(path)
    if p.is_dir():
        p = p / "feature-layer-census.json"
    return json.loads(p.read_text(encoding="utf-8"))


def positive_control_census(root=REPO):
    """A single-cuff post-state, DERIVED from the real measurement.

    Bounded and honestly labelled: it is the real rejected census with
    the fused instance removed, which is exactly the post-state a correct
    REPLACE produces. It is not a hand-written fixture and it is not a
    measurement of a candidate that exists -- no such candidate exists
    yet, because building one needs Blender and the production stop is
    still on.
    """
    src = Path(root) / ("docs/r14/evidence/replacement-contract/"
                        "rejected-candidate-layer-census.json")
    real = json.loads(src.read_text(encoding="utf-8"))
    out = {"schema": real["schema"],
           "derived_from": {
               "census": src.relative_to(Path(root)).as_posix(),
               "candidate": real["candidate"],
               "how": ("the fused Beeruz_Body instance removed and its "
                       "stacked samples cleared -- the post-state a "
                       "correct REPLACE produces"),
               "is_a_measurement_of_an_existing_candidate": False},
           "counts_fused_as_an_instance": True,
           "receiving_object": real.get("receiving_object"),
           "features": {"arm_cuff": {}}}
    for side, ent in real["features"]["arm_cuff"].items():
        kept = [i for i in ent["instances"] if not i.get("fused")]
        out["features"]["arm_cuff"][side] = {
            "samples": ent["samples"],
            "stacked_samples": 0,
            "stacked_cuff_samples": 0,
            "bound_mask_residual_instances": 0,
            "visible_instances": len(kept),
            "visible_cuff_instances": len(kept),
            "instances": [dict(k, is_cuff_instance=True,
                               bound_mask_survivor=False) for k in kept]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(prog="cuff_replace")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("binding")
    v = sub.add_parser("verify")
    v.add_argument("--census", required=True)
    v.add_argument("--label", default="verify")
    v.add_argument("--removed", help="Left=<sha>,Right=<sha>")
    v.add_argument("--component", action="append", default=[])
    v.add_argument("--build", help="cuff-replace-build.json, for the "
                                   "writer's exact residual set test")
    sub.add_parser("control")
    ex = sub.add_parser("execute")
    ex.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.cmd == "binding":
        ok, findings = verify_binding()
        print(json.dumps({"binding": binding(), "verified": ok,
                          "findings": findings}, indent=2))
        return 0 if ok else 1

    if a.cmd == "execute":
        print(json.dumps({
            "refused": True,
            "why": ("the Blender writer %s is launched only from this "
                    "entrypoint, and the Lord Z production stop is in "
                    "force. This route is wired and deliberately unused; "
                    "it is refused rather than silently skipped."
                    % WRITER)}, indent=2))
        return 1

    if a.cmd == "control":
        census = positive_control_census()
        own = json.loads((REPO / OWNERSHIP).read_text(encoding="utf-8"))
        digests = {s: own["sides"][s]["ownership_mask"]["face_index_sha256"]
                   for s in own["sides"]}
        ok, result = gate(census, removal_digests=digests,
                          components=["Beeruz_ArmCuff_Left",
                                      "Beeruz_ArmCuff_Right"],
                          residual={"Left": 0, "Right": 0})
        entry = {"label": "positive-control-single-cuff",
                 "utc": datetime.now(timezone.utc).isoformat(
                     timespec="seconds"),
                 "subject": census["derived_from"],
                 "verdict": "PASS" if ok else "REFUSED",
                 "refusals": result.get("refusals", []),
                 "gates_failed": result.get("gates_failed", []),
                 "events": result.get("events", [])}
        record(entry)
        print(json.dumps({"verdict": entry["verdict"],
                          "gates_failed": entry["gates_failed"],
                          "refusals": entry["refusals"],
                          "events": entry["events"]}, indent=2))
        return 0 if ok else 1

    census = _census(a.census)
    residual = None
    if a.build:
        b = json.loads(Path(a.build).read_text(encoding="utf-8"))
        residual = {k: v["surviving_bound_mask_face_ids"] for k, v
                    in b["residual_old_mask_faces"]["per_side"].items()}
    digests = None
    if a.removed:
        digests = dict(p.split("=", 1) for p in a.removed.split(","))
    ok, result = gate(census, removal_digests=digests,
                      components=a.component, residual=residual)
    entry = {"label": a.label,
             "utc": datetime.now(timezone.utc).isoformat(
                 timespec="seconds"),
             "subject": census.get("candidate") or census.get("derived_from"),
             "verdict": "PASS" if ok else "REFUSED",
             "refused_at": result.get("refused_at"),
             "refusals": result.get("refusals", []),
             "gates_failed": result.get("gates_failed", []),
             "events": result.get("events", [])}
    record(entry)
    print(json.dumps({"verdict": entry["verdict"],
                      "refused_at": entry.get("refused_at"),
                      "gates_failed": entry["gates_failed"],
                      "refusals": entry["refusals"],
                      "events": entry["events"]}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
