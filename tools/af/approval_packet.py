"""The supported capture route to an approval-readiness record (docs/VISUAL-APPROVAL-READINESS.md).

    native render (tools/phase/render_board.py -> af-render-identity/2)
        -> capture   bind that native record, the subject and the references into af-approval-capture/1 + af-approval-packet/1
        -> review    attach ONE reviewer's own inspection (author, then a different independent reviewer)
        -> index     write the readiness cursor and print the computed status

    python -m tools.af.approval_packet capture --product P --sha256 H --scope S --subject FILE --native RENDER_IDENTITY.json --reference FILE [--reference FILE ...]
                                               --requirements TEXT --author ID --out DIR [--purpose appearance|shape_target|motion] [--subject-kind candidate|target]
                                               [--view front=NAME --view side=NAME --view back=NAME --view detail=NAME] [--treatment textured|clay] [--application NAME]
                                               --dependency-manifest MANIFEST.json --saved-references READBACK.json
                                               (REQUIRED whenever the saved file is a scene / model format or of an unknown type; a candidate that reads nothing outside
                                               itself passes its zero-dependency manifest and its read-back listing zero references; only verified plain data owes none)
    python -m tools.af.approval_packet review  --out DIR --role author|independent --worker ID --review REVIEW.json
    python -m tools.af.approval_packet index   --out DIR

What this tool will NOT do:
  - accept anything but a native af-render-identity/2 record as the capture (a viewport screenshot, a contact sheet or a renamed image has no camera, no input pins and no mode: it is refused,
    never wrapped in a receipt);
  - write a review.  A review is the reviewer's own file: per view a verdict and what was seen, per required check a verdict, the views it rests on and the finding.  This tool only binds it
    to the packet and capture it was made against and refuses one whose worker is the packet's author when the role is `independent`;
  - decide readiness.  `index` writes the cursor and prints `factory.qa.approval_readiness.status`, which rechecks every file.

It launches no application.  The native render itself is made by the existing registered launcher under the Blender lock and the configured pin.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.qa import approval_readiness as AR  # noqa: E402

VIEWS = AR.VIEWS


class Refused(SystemExit):
    def __init__(self, why):
        super().__init__("REFUSED: " + why)


def _ref(repo, path) -> dict:
    p = Path(path)
    p = p if p.is_absolute() else Path(repo) / p
    if not p.is_file():
        raise Refused("%s does not exist" % path)
    try:
        shown = p.resolve().relative_to(Path(repo).resolve()).as_posix()
    except ValueError:
        shown = str(p.resolve())
    return {"path": shown, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def _save(repo, path, doc) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    return _ref(repo, path)


def _load(path) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused("%s cannot be read: %s" % (path, exc))
    if not isinstance(d, dict):
        raise Refused("%s is not a JSON object" % path)
    return d


def _saved_file(repo, subject, subject_kind):
    """(path, sha256) of the saved file the subject IS: the subject file itself, or for a target the geometry its manifest renders (the same rule as the readiness read)"""
    ref = _ref(repo, subject)
    if subject_kind != "target":
        return Path(repo) / ref["path"], ref["sha256"]
    rendered = _load(Path(repo) / ref["path"]).get("rendered_subject")
    if not isinstance(rendered, dict) or not rendered.get("path"):
        raise Refused("the target manifest names no rendered_subject: the saved file it renders cannot be established")
    rref = _ref(repo, rendered["path"])
    if rref["sha256"] != rendered.get("sha256"):
        raise Refused("the target manifest's rendered_subject no longer matches its bound sha256")
    return Path(repo) / rref["path"], rref["sha256"]


def _dependency_binding(repo, sha256, dependency_manifest, saved_references, saved=None):
    """the packet block and the evidence binding of the saved file's dependency inventory (factory.avatar.candidate_dependencies), refused unless they hold NOW.
    `saved`: the saved file the subject is.  Whether it OWES an inventory is decided by what that file is (CD.external_reference_capability), not by the caller:
    a scene / model file, or a file whose type cannot be established, is refused without one; only verified plain data may come without."""
    from factory.avatar import candidate_dependencies as CD
    if not dependency_manifest:
        if saved_references:
            raise Refused("a read-back of the saved file's references needs the dependency manifest it is checked against")
        capability, file_type = CD.external_reference_capability(saved) if saved is not None else (CD.UNESTABLISHED, None)
        if capability == CD.CARRIES:
            raise Refused("a dependency inventory is required: %s is a %s file and can read external files (textures).  Pass --dependency-manifest and --saved-references "
                          "(written by the save step: factory.avatar.candidate_dependencies.write_inventory); a candidate that reads nothing outside itself passes its "
                          "zero-dependency manifest and its read-back listing zero references" % (Path(str(saved)).name, file_type))
        if capability != CD.SELF_CONTAINED_FORMAT:
            raise Refused("a dependency inventory is required: the type of %s (%s) cannot be established as plain data, so whether it reads external files is unknown"
                          % (Path(str(saved)).name if saved is not None else "the subject", file_type))
        return None, None
    if not saved_references:
        raise Refused("a dependency manifest needs the read-back of the saved file's references: without it an unbound dependency cannot be ruled out")
    mref, rref = _ref(repo, dependency_manifest), _ref(repo, saved_references)
    manifest, readback = _load(Path(repo) / mref["path"]), _load(Path(repo) / rref["path"])
    try:
        problems = CD.verify(manifest)
        if manifest.get("candidate_sha256") != sha256 or (readback.get("candidate_sha256") or readback.get("sha256")) != sha256:
            problems.append("the manifest or the read-back describes another candidate file than the subject")
        problems += CD.reference_problems(AR._saved_references(readback), manifest)
        binding = CD.evidence_binding(manifest)
    except (AR.NotReady, KeyError, TypeError, AttributeError) as exc:
        raise Refused("the candidate's dependencies cannot be read: %s" % exc)
    if problems:
        raise Refused("the candidate's dependencies do not hold: " + "; ".join(problems))
    return {"manifest": mref, "saved_file_references": rref}, binding


def capture(repo, *, product, sha256, scope, subject, native, references, requirements, author, out, purpose="appearance", subject_kind="candidate", views=None, treatment="textured", application=None,
            dependency_manifest=None, saved_references=None):
    """bind a NATIVE render to its subject and references; returns {capture, packet} references.  `dependency_manifest` + `saved_references` (the saved file's
    af-candidate-dependencies/1 manifest and the read-back of its image references) are the dependency inventory: they go into the packet and the capture is bound to
    them.  They are REQUIRED for every subject whose saved file is a scene / model format or of an unknown type (a candidate with no external file passes its
    zero-dependency inventory); nothing is written when they are missing or do not hold now."""
    repo, out = Path(repo), Path(out)
    saved, saved_sha = _saved_file(repo, subject, subject_kind)
    dep_block, dep_binding = _dependency_binding(repo, saved_sha, dependency_manifest, saved_references, saved)
    AR.required_checks(purpose)
    if not references:
        raise Refused("at least one current design / source reference is required: a review compares against something")
    if not str(requirements or "").strip() or not str(author or "").strip():
        raise Refused("explicit visual requirements and the author's id are required")
    nat_ref = _ref(repo, native)
    nat = _load(Path(repo) / nat_ref["path"] if not Path(nat_ref["path"]).is_absolute() else nat_ref["path"])
    if nat.get("schema") != "af-render-identity/2":
        raise Refused("%s is not a native af-render-identity/2 record (schema %r): screenshots and other captures have no qualified adapter and are not wrapped in a receipt" % (native, nat.get("schema")))
    names = {v.get("name"): v for v in nat.get("views") or []}
    views = dict(views or {})
    images = []
    for view in VIEWS:
        name = views.get(view, view)
        v = names.get(name)
        if v is None:
            raise Refused("the native render has no view %r for %s (it has: %s); a view is rendered, never relabelled" % (name, view, ", ".join(sorted(str(n) for n in names))))
        row = {"view": view, "image": _ref(repo, v.get("file"))}
        if name != view:
            row["render_view"] = name
        if row["image"]["sha256"] != v.get("sha256"):
            raise Refused("native view %r no longer matches the image the renderer recorded" % name)
        images.append(row)
    binding = {"product": product, "scope": scope, "purpose": purpose, "subject_kind": subject_kind, "candidate_sha256": sha256}
    subj = _ref(repo, subject)
    refs = [_ref(repo, r) for r in references]
    cap = {"schema": "af-approval-capture/1", **binding, "subject": subj, "dependencies": refs, "images": images, "application": application or str(nat.get("renderer") or nat.get("application") or "tools/phase/render_board.py"),
           "treatment": treatment, "render_identity": nat_ref}
    if dep_binding:
        cap["candidate_binding"] = dep_binding
    cap_ref = _save(repo, out / "capture.json", cap)
    packet = {"schema": "af-approval-packet/1", **binding, "subject": subj, "identity_kind": "file_sha256", "author_id": author, "references": refs, "capture_run": cap_ref, "requirements": requirements}
    if dep_block:
        packet["candidate_dependencies"] = dep_block
    try:
        AR._subject(repo, packet, sha256)
        AR._native_capture(repo, packet, cap, subj["sha256"])                      # the checker's own rule decides whether this native record covers the subject and the claimed views
    except (AR.NotReady, OSError, KeyError, TypeError, ValueError) as exc:
        (out / "capture.json").unlink(missing_ok=True)
        raise Refused("the native render does not support this packet: %s" % exc)
    return {"capture": cap_ref, "packet": _save(repo, out / "packet.json", packet)}


def review(repo, *, out, role, worker, review_file):
    """bind ONE reviewer's own inspection to the packet and capture in `out`"""
    repo, out = Path(repo), Path(out)
    if role not in ("author", "independent"):
        raise Refused("role is author or independent")
    packet, cap = _load(out / "packet.json"), _load(out / "capture.json")
    if role == "independent" and worker == packet.get("author_id"):
        raise Refused("the independent review must come from a different reviewer than the author (%s)" % worker)
    if role == "author" and worker != packet.get("author_id"):
        raise Refused("the author review is made by the packet's author (%s)" % packet.get("author_id"))
    body = _load(review_file)
    rows = body.get("views")
    checks = body.get("checks")
    if not isinstance(rows, list) or not isinstance(checks, dict):
        raise Refused("a review carries `views` [{view, verdict, notes}] and `checks` {check: {verdict, notes, views}} written by the reviewer")
    by_view = {r["view"]: r["image"] for r in cap["images"]}
    views = []
    for r in rows:
        if not isinstance(r, dict) or r.get("view") not in by_view or not str(r.get("notes") or "").strip() or not r.get("verdict"):
            raise Refused("every reviewed view names a captured view, a verdict and what was seen in it")
        views.append({"view": r["view"], "image": by_view[r["view"]], "verdict": r["verdict"], "notes": r["notes"]})
    missing = [v for v in by_view if v not in {r["view"] for r in views}]
    if missing:
        raise Refused("the review omits captured view(s): %s" % ", ".join(missing))
    need = AR.required_checks(packet["purpose"])
    for c in need:
        k = checks.get(c)
        if not isinstance(k, dict) or not k.get("verdict") or not str(k.get("notes") or "").strip() or not k.get("views"):
            raise Refused("the review does not judge %r with a verdict, the views it rests on and its finding" % c)
    binding = {k: packet[k] for k in ("product", "scope", "purpose", "subject_kind", "candidate_sha256")}
    doc = {"schema": "af-inspection/1", **binding, "packet": _ref(repo, out / "packet.json"), "worker": {"id": worker, "kind": role}, "capture_run": _ref(repo, out / "capture.json"),
           "views": views, "checks": {c: checks[c] for c in need}}
    if "candidate_binding" in cap:                                                 # the review is of these captures: it stands or falls with the candidate and dependencies they were made against
        doc["candidate_binding"] = cap["candidate_binding"]
    for extra in ("motion", "notes"):
        if extra in body:
            doc[extra] = body[extra]
    return _save(repo, out / (role + ".json"), doc)


def index(repo, *, out):
    """write the readiness cursor for the packet in `out` and return the COMPUTED status (which rechecks everything)"""
    repo, out = Path(repo), Path(out)
    packet = _load(out / "packet.json")
    for role in ("author", "independent"):
        if not (out / (role + ".json")).is_file():
            raise Refused("the %s review has not been made: both an author and an independent review are required" % role)
    cur = AR.record_path(repo, packet["product"], packet["candidate_sha256"], packet["scope"], purpose=packet["purpose"], subject_kind=packet["subject_kind"])
    _save(repo, cur, {"schema": "af-approval-readiness/1", "packet": _ref(repo, out / "packet.json"), "reviews": [_ref(repo, out / "author.json"), _ref(repo, out / "independent.json")]})
    return AR.status(repo, packet["product"], packet["candidate_sha256"], packet["scope"], purpose=packet["purpose"], subject_kind=packet["subject_kind"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.af.approval_packet", description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=str(REPO))
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    for name in ("product", "sha256", "scope", "subject", "native", "requirements", "author", "out"):
        c.add_argument("--" + name, required=True)
    c.add_argument("--reference", action="append", default=[])
    c.add_argument("--purpose", default="appearance")
    c.add_argument("--subject-kind", default="candidate")
    c.add_argument("--view", action="append", default=[], help="front=NAME etc.: the native render's view name for a required view")
    c.add_argument("--treatment", default="textured")
    c.add_argument("--application", default=None)
    c.add_argument("--dependency-manifest", default=None, help="the saved file's af-candidate-dependencies/1 manifest (textures and other files it reads); required unless the subject is verified plain data")
    c.add_argument("--saved-references", default=None, help="the read-back record listing the image references of the saved file (`images`)")
    r = sub.add_parser("review")
    for name in ("out", "role", "worker", "review"):
        r.add_argument("--" + name, required=True)
    i = sub.add_parser("index")
    i.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "capture":
        res = capture(a.repo, product=a.product, sha256=a.sha256, scope=a.scope, subject=a.subject, native=a.native, references=a.reference, requirements=a.requirements, author=a.author, out=a.out,
                      purpose=a.purpose, subject_kind=a.subject_kind, views=dict(v.split("=", 1) for v in a.view), treatment=a.treatment, application=a.application,
                      dependency_manifest=a.dependency_manifest, saved_references=a.saved_references)
    elif a.cmd == "review":
        res = review(a.repo, out=a.out, role=a.role, worker=a.worker, review_file=a.review)
    else:
        res = index(a.repo, out=a.out)
    print(json.dumps(res, indent=1))
    return 0 if a.cmd != "index" or res.get("approval_request_allowed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
