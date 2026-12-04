"""The supported capture route (tools/af/approval_packet.py): a native render becomes a packet, reviewers attach their own inspections, and the checker decides.

Fixture-only: a synthetic af-render-identity/2 record stands in for the registered renderer's output.  Nothing here is visual evidence about any avatar."""
import hashlib
import json

import pytest
from PIL import Image

from factory.qa import approval_readiness as R
from tools.af import approval_packet as AP


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def world(tmp_path, schema="af-render-identity/2"):
    """the candidate is a .blend that reads ONE texture of its own.  Since 2026-11-18 the capture route requires the dependency inventory of such a file, so the fixture
    has a real one, written by the save-side helper from the read-back: the texture in the version's own folder, the manifest and the saved-file references."""
    from factory.avatar import candidate_dependencies as CD
    root = tmp_path / "run"
    root.mkdir()
    from tests.unit.qa.test_approval_readiness import declare
    declare(tmp_path, "test-cat", "forearm-left")                       # the avatar declares the scope under review (a scope nothing declares has unknown form coverage)
    subject = root / "candidate.blend"
    subject.write_bytes(b"candidate bytes")
    (root / "design.json").write_text('{"design": "declared"}', encoding="utf-8")
    tex = CD.versioned_path(tmp_path / "candidate" / "deps", "v001", "albedo.png")
    tex.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8), (90, 60, 120)).save(tex)
    inv = CD.write_inventory(subject, "v001", tmp_path / "candidate" / "deps", [["albedo", str(tex), False]])
    views = []
    for i, (name, d) in enumerate((("front", [0, -1, 0]), ("left", [1, 0, 0]), ("back", [0, 1, 0]), ("wrist_detail", [0, -1, 0]))):
        f = root / (name + ".png")
        im = Image.new("RGB", (32, 32), (80, 100, 140))
        im.putpixel((i, i), (255, 0, 0))
        im.save(f)
        views.append({"name": name, "file": str(f), "sha256": _sha(f), "camera": {"dir": d, "ortho_scale": 1, "dist": 2}})
    native = root / "identity.json"
    native.write_text(json.dumps({"schema": schema, "mode": "PRODUCTION_FULL_MATERIAL", "renderer": "tools/phase/render_board.py",
                                  "body": {"blend": str(subject), "blend_sha256": _sha(subject), "textures": [{"path": str(tex), "sha256": _sha(tex)}]}, "views": views}), encoding="utf-8")
    kw = dict(product="test-cat", sha256=_sha(subject), scope="forearm-left", subject=str(subject), native=str(native), references=[str(root / "design.json")],
              requirements="No twisted form; keep the wrist interface.", author="author-session", out=str(tmp_path / "packet"), views={"side": "left", "detail": "wrist_detail"},
              dependency_manifest=inv["manifest"]["path"], saved_references=inv["saved_file_references"]["path"])
    return root, kw


def _review_body(verdict="CLEAN", check="PASS"):
    return {"views": [{"view": v, "verdict": verdict, "notes": "Looked at this view: surface and interface are readable."} for v in R.VIEWS],
            "checks": {c: {"verdict": check, "notes": "Compared against the declared design in the listed views.", "views": list(R.VIEWS)} for c in R.required_checks("appearance")}}


def _write_review(tmp_path, name, body):
    p = tmp_path / (name + "-review.json")
    p.write_text(json.dumps(body), encoding="utf-8")
    return str(p)


def test_a_native_render_and_two_real_reviews_become_a_ready_record(tmp_path):
    root, kw = world(tmp_path)
    out = AP.capture(tmp_path, **kw)
    assert set(out) == {"capture", "packet"}
    with pytest.raises(SystemExit, match="author review has not been made"):
        AP.index(tmp_path, out=kw["out"])
    AP.review(tmp_path, out=kw["out"], role="author", worker="author-session", review_file=_write_review(tmp_path, "a", _review_body()))
    with pytest.raises(SystemExit, match="independent review has not been made"):
        AP.index(tmp_path, out=kw["out"])
    AP.review(tmp_path, out=kw["out"], role="independent", worker="reviewer-session", review_file=_write_review(tmp_path, "i", _review_body()))
    s = AP.index(tmp_path, out=kw["out"])
    assert s["state"] == "READY_FOR_GARY" and s["approval_request_allowed"], s["problems"]
    assert R.status(tmp_path, "test-cat", kw["sha256"], "forearm-left")["state"] == "READY_FOR_GARY"          # the same answer from the checker itself


def test_a_failing_review_made_through_the_route_keeps_the_proposal_with_the_lead(tmp_path):
    root, kw = world(tmp_path)
    AP.capture(tmp_path, **kw)
    AP.review(tmp_path, out=kw["out"], role="author", worker="author-session", review_file=_write_review(tmp_path, "a", _review_body()))
    AP.review(tmp_path, out=kw["out"], role="independent", worker="reviewer-session", review_file=_write_review(tmp_path, "i", _review_body(verdict="DEFECTS", check="FAIL")))
    s = AP.index(tmp_path, out=kw["out"])
    assert not s["approval_request_allowed"] and s["state"] != "READY_FOR_GARY"


@pytest.mark.parametrize("schema", ["af-review-sheet/1", "viewport-screenshot", None])
def test_a_screenshot_or_any_non_native_capture_is_refused_not_wrapped(tmp_path, schema):
    root, kw = world(tmp_path, schema=schema)
    with pytest.raises(SystemExit, match="not a native af-render-identity/2 record"):
        AP.capture(tmp_path, **kw)
    assert not (tmp_path / "packet" / "capture.json").exists() and not (tmp_path / "packet" / "packet.json").exists()


def test_a_view_is_rendered_never_relabelled(tmp_path):
    root, kw = world(tmp_path)
    kw["views"] = {"side": "left"}                                                             # no native view for `detail`
    with pytest.raises(SystemExit, match="has no view 'detail'"):
        AP.capture(tmp_path, **kw)
    kw["views"] = {"side": "front", "detail": "wrist_detail"}                                   # the front render offered as the side view
    with pytest.raises(SystemExit, match="does not support this packet"):
        AP.capture(tmp_path, **kw)
    assert not (tmp_path / "packet" / "packet.json").exists()


def test_the_native_render_must_be_of_the_requested_subject(tmp_path):
    root, kw = world(tmp_path)
    other = root / "other.blend"
    other.write_bytes(b"another build")
    from factory.avatar import candidate_dependencies as CD
    inv = CD.write_inventory(other, "v001", tmp_path / "other" / "deps", [])               # its own verified inventory (it reads nothing), so the refusal below is about the render
    kw.update(subject=str(other), sha256=_sha(other), dependency_manifest=inv["manifest"]["path"], saved_references=inv["saved_file_references"]["path"])
    with pytest.raises(SystemExit, match="does not support this packet"):
        AP.capture(tmp_path, **kw)


def test_the_independent_review_cannot_be_the_author_and_a_review_cannot_be_empty(tmp_path):
    root, kw = world(tmp_path)
    AP.capture(tmp_path, **kw)
    with pytest.raises(SystemExit, match="different reviewer than the author"):
        AP.review(tmp_path, out=kw["out"], role="independent", worker="author-session", review_file=_write_review(tmp_path, "x", _review_body()))
    with pytest.raises(SystemExit, match="made by the packet's author"):
        AP.review(tmp_path, out=kw["out"], role="author", worker="someone-else", review_file=_write_review(tmp_path, "y", _review_body()))
    body = _review_body()
    body["views"] = body["views"][:2]
    with pytest.raises(SystemExit, match="omits captured view"):
        AP.review(tmp_path, out=kw["out"], role="author", worker="author-session", review_file=_write_review(tmp_path, "z", body))
    body = _review_body()
    body["checks"]["form"]["notes"] = ""
    with pytest.raises(SystemExit, match="does not judge 'form'"):
        AP.review(tmp_path, out=kw["out"], role="author", worker="author-session", review_file=_write_review(tmp_path, "w", body))
    assert not (tmp_path / "packet" / "author.json").exists() and not (tmp_path / "packet" / "independent.json").exists()


def test_a_capture_needs_a_reference_requirements_and_an_author(tmp_path):
    root, kw = world(tmp_path)
    with pytest.raises(SystemExit, match="reference is required"):
        AP.capture(tmp_path, **dict(kw, references=[]))
    with pytest.raises(SystemExit, match="requirements and the author"):
        AP.capture(tmp_path, **dict(kw, requirements=" "))
