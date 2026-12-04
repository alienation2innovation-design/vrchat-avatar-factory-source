"""Blink ownership in the human-test gate: a descriptor-owned blink needs eye look enabled with Blendshapes eyelids and a blink shape, and the blink scope's stock 'eye-look: not implemented' line is replaced when eye look is configured."""
from factory.avatar import humantest as H

GOOD = {"descriptor": {"eye_look": {"enabled": True, "eyelid_type": "Blendshapes", "blink_blend_shape": "Blink"}}}


def test_descriptor_blink_accepts_a_configured_descriptor():
    assert H.descriptor_blink_refusals(GOOD) == []


def test_descriptor_blink_refuses_each_missing_piece():
    off = {"descriptor": {"eye_look": {"enabled": False, "eyelid_type": "Blendshapes", "blink_blend_shape": "Blink"}}}
    bones = {"descriptor": {"eye_look": {"enabled": True, "eyelid_type": "Bones", "blink_blend_shape": "Blink"}}}
    nameless = {"descriptor": {"eye_look": {"enabled": True, "eyelid_type": "Blendshapes"}}}
    assert any("does not enable eye look" in r for r in H.descriptor_blink_refusals(off))
    assert any("not 'Blendshapes'" in r for r in H.descriptor_blink_refusals(bones))
    assert any("no blink blend shape" in r for r in H.descriptor_blink_refusals(nameless))
    assert H.descriptor_blink_refusals({})


def test_blink_ignore_lines_follow_the_configured_eye_look():
    stock = ("eye-look: not implemented (the eyes are painted; there are no eye bones)",)
    on = {"assembly": {"descriptor": {"eye_look": {"enabled": True}}}}
    off = {"assembly": {"descriptor": {"eye_look": {"enabled": False}}}}
    assert H.scope_ignore("blink", stock, on) == list(H._DESCRIPTOR_BLINK_IGNORE)
    assert H.scope_ignore("blink", stock, off) == list(stock)
    assert H.scope_ignore("hands", ("x",), on) == ["x"]


def test_eyes_scope_states_the_known_limits_when_eye_look_is_configured():
    on = {"assembly": {"descriptor": {"eye_look": {"enabled": True}}}}
    off = {"assembly": {"descriptor": {"eye_look": {"enabled": False}}}}
    got = H.scope_ignore("eyes", ("keep",), on)
    assert got[0] == "keep" and any("do NOT follow the gaze" in g for g in got)
    assert H.scope_ignore("eyes", ("keep",), off) == ["keep"]
