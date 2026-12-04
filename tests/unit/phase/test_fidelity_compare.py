"""The af-fidelity/1 producer: a stub-runner document carries per-view MATCH/MISMATCH with typed shape/material differences; a worker that does not echo an image's sha256, omits a view, invents a verdict or reports MISMATCH
without a concrete difference is refused; no references refuses outright."""
import hashlib
import json

import pytest

from tools.phase import fidelity_compare as FC

DEF = {"defect_id": "lz-collar-profile", "symptom": "flat band vs tiered yoke"}


def _world(tmp):
    imgs = {}
    for name in ("rest_collar_front", "rest_collar_close_front"):
        p = tmp / (name + ".png")
        p.write_bytes(name.encode())
        imgs[name] = p
    ref = tmp / "D_collar_closeup.jpg"
    ref.write_bytes(b"ref")
    return imgs, [ref]


def _reply(views, mutate=None):
    out = {"views": [{"view": v, "image_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                      "verdict": "MISMATCH", "differences": [{"kind": "shape", "detail": "flat band, no tiers"}, {"kind": "material", "detail": "gold too dark"}], "notes": "n"} for v, p in sorted(views.items())]}
    if mutate:
        mutate(out)
    return json.dumps(out)


def test_a_valid_reply_becomes_a_typed_document(tmp_path):
    imgs, refs = _world(tmp_path)
    doc_path = FC.build_document(tmp_path, "p", "lin", "c" * 64, DEF, imgs, refs, "match the pack", {"path": "r", "sha256": "s"}, runner=lambda text, dirs: _reply(imgs))
    doc = json.loads(open(doc_path, encoding="utf-8").read())
    assert doc["schema"] == "af-fidelity/1" and doc["defect_id"] == "lz-collar-profile" and len(doc["views"]) == 2
    assert {d["kind"] for v in doc["views"] for d in v["differences"]} == {"shape", "material"}
    assert all(v["verdict"] == "MISMATCH" for v in doc["views"]) and doc["references"][0]["sha256"]


@pytest.mark.parametrize("mutate,needle", [
    (lambda o: o["views"][0].update(image_sha256="0" * 64), "did not echo"),
    (lambda o: o["views"].pop(), "was not examined"),
    (lambda o: o["views"][0].update(verdict="LOOKS_FINE"), "is not one of"),
    (lambda o: o["views"][0].update(differences=[]), "MISMATCH with no concrete difference"),
    (lambda o: o["views"][0]["differences"].__setitem__(0, {"kind": "vibe", "detail": "x"}), "needs kind"),
])
def test_invalid_replies_are_refused(tmp_path, mutate, needle):
    imgs, refs = _world(tmp_path)
    with pytest.raises(RuntimeError, match="fidelity reply invalid"):
        FC.build_document(tmp_path, "p", "lin", "c" * 64, DEF, imgs, refs, "", {"path": "r", "sha256": "s"}, runner=lambda text, dirs: _reply(imgs, mutate))


def test_no_references_refuses(tmp_path):
    imgs, _ = _world(tmp_path)
    with pytest.raises(RuntimeError, match="hash-bound approved references"):
        FC.build_document(tmp_path, "p", "lin", "c" * 64, DEF, imgs, [], "", {"path": "r", "sha256": "s"}, runner=lambda text, dirs: "{}")
