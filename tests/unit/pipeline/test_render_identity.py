"""AC-2.5 (L-78 finished): a production render REFUSES a body without its full material stack; flat clay is a labelled diagnostic that cannot satisfy a production evidence slot; boards carry candidate and component hashes."""
import hashlib
import json

import pytest

from tools.phase import render_board as RB
from tools.phase import render_identity as RI


def _files(tmp_path):
    f = {}
    for n in ("body.blend", "p.npz", "p_albedo.png", "p_normal.png", "front.png"):
        (tmp_path / n).write_bytes(n.encode())
        f[n] = str(tmp_path / n)
    return f


def spec(tmp_path, **kw):
    f = _files(tmp_path)
    s = {"out": str(tmp_path / "out"), "body_blend": f["body.blend"], "pieces": [{"npz": f["p.npz"], "albedo": f["p_albedo.png"], "normal": f["p_normal.png"]}], "views": [{"name": "front", "target": [0, 0, 0], "dir": [0, -1, 0], "dist": 6, "ortho_scale": 1}], "res": [10, 10]}
    s.update(kw)
    return s


def test_a_full_material_spec_is_allowed_and_a_flat_clay_body_is_refused(tmp_path):
    assert RI.spec_problems(spec(tmp_path)) == []
    flat = spec(tmp_path)
    del flat["body_blend"]
    flat["body"] = "lod-z2.npz"                                          # the pre-L-78 board: an NPZ body drawn as flat clay
    assert any("without body_blend" in p for p in RI.spec_problems(flat))


def test_a_one_colour_piece_or_a_missing_texture_is_refused_in_production(tmp_path):
    s = spec(tmp_path)
    s["pieces"][0]["color"] = [0.1, 0.1, 0.1]
    del s["pieces"][0]["normal"]
    assert any("no normal texture" in p for p in RI.spec_problems(s))
    s2 = spec(tmp_path)
    s2["pieces"][0]["albedo"] = str(tmp_path / "missing.png")
    assert any("does not exist" in p for p in RI.spec_problems(s2))


def test_the_launcher_refuses_before_blender_starts_and_a_diagnostic_is_allowed_but_labelled(tmp_path, monkeypatch):
    s = spec(tmp_path)
    del s["body_blend"]
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(s))
    with pytest.raises(RB.RenderRefused, match="L-78"):
        RB.render(p)                                                      # refused with no Blender involved
    assert RI.spec_problems({**s, "mode": "diagnostic"}) == []
    files = {"front": str(tmp_path / "front.png")}
    ident = RI.build_identity({**s, "mode": "diagnostic"}, files, "test")
    assert ident["mode"] == RI.DIAGNOSTIC and ident["satisfies_production_evidence"] is False


def test_identity_binds_hashes_and_board_problems_catch_a_wrong_piece_or_image(tmp_path):
    s = spec(tmp_path)
    ident = RI.build_identity(s, {"front": str(tmp_path / "front.png")}, "test")
    assert ident["mode"] == RI.PRODUCTION and ident["body"]["blend_sha256"] == hashlib.sha256(b"body.blend").hexdigest()
    piece = hashlib.sha256(b"p.npz").hexdigest()
    img = hashlib.sha256(b"front.png").hexdigest()
    assert RI.board_problems(ident, piece, img) == []
    assert any("piece sha256 not found" in x for x in RI.board_problems(ident, "0" * 64, img))
    assert any("sha256 mismatch" in x for x in RI.board_problems(ident, piece, "0" * 64))


def test_renderer_cannot_stamp_candidate_modified_during_render(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from factory.avatar import blender_lock as BL
    s = spec(tmp_path)
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(s))

    def changed_during_render(*args, **kwargs):
        (tmp_path / "p.npz").write_bytes(b"new candidate after renderer read old one")
        out = tmp_path / "out"
        (out / "front.png").write_bytes(b"image of previous candidate")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(BL, "run_registered", changed_during_render)
    with pytest.raises(RB.RenderRefused, match="changed"):
        RB.render(p)
    assert not (tmp_path / "out" / "identity.json").exists()
