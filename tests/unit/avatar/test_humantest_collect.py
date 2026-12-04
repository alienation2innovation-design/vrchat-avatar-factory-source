"""Every feature scope declares its OWN evidence request.  The hands test used to ask for a mirror screenshot of the feet and the floor and one of the horizon (the floor scope's request, inherited by any scope that
declared none); only the floor scope may ask for those."""
import pytest

from factory.avatar import humantest as H


def _text(feature):
    return " ".join(feature["collect"]).lower()


def test_every_scope_declares_what_to_collect():
    for name, f in H.FEATURES.items():
        assert f.get("collect"), name


def test_only_the_floor_scope_asks_for_feet_and_horizon():
    for name, f in H.FEATURES.items():
        t = _text(f)
        has = "feet and the floor" in t or "showing the horizon" in t
        assert has == (name == "floor"), name


def test_the_hands_scope_asks_for_hands_and_gestures():
    t = _text(H.FEATURES["hands"])
    for word in ("each hand", "fist", "gesture", "thumbs up", "forearm", "wrist"):
        assert word in t, word


def test_a_scope_without_a_collect_is_refused_not_given_another_scopes():
    with pytest.raises(H.HumanTestError):
        H._declared_collect({"name": "invented"})
