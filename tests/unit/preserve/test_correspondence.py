# tests/unit/preserve/test_correspondence.py
import numpy as np
import pytest


def test_history_is_append_only_and_latest_is_highest_op():
    from factory.preserve import correspondence as C
    h = C.History()
    h.append(0, [0, 1], [10, 11], [[1, 0, 0], [0, 1, 0]], [3, 3], [0.01, 0.02], [0.0, 0.0])
    h.append(1, [0], [12], [[0, 0, 1]], [3], [0.001], [0.0])
    assert len(h.rows()) == 3
    latest = h.latest()
    assert latest[latest["vertex"] == 0]["face"][0] == 12
    assert latest[latest["vertex"] == 1]["op"][0] == 0
    d1 = h.digest()
    h.append(2, [1], [11], [[0, 1, 0]], [3], [0.0], [0.0])
    assert h.digest() != d1


def test_domain_change_is_refused():
    from factory.preserve import correspondence as C, refusals
    h = C.History()
    h.append(0, [5], [1], [[1, 0, 0]], [2], [0.0], [0.0])
    with pytest.raises(refusals.Refused) as info:
        h.append(1, [5], [9], [[1, 0, 0]], [4], [0.0], [0.0])
    assert info.value.code == "OWNERSHIP_CHANGED_IN_HISTORY"
    assert info.value.evidence["vertex"] == 5
    assert len(h.rows()) == 1          # nothing was appended


def test_correspond_protected_refuses_missing_rows():
    from factory.preserve import correspondence as C, refusals
    h = C.History()
    h.append(0, [0, 1, 2], [0, 0, 0], np.eye(3), [0, 0, 0], [0, 0, 0], [0, 0, 0])
    classes = np.array(["VISIBLE_SOURCE_PROJECTED", "VISIBLE_SOURCE_PROJECTED"])
    projected = np.array([0, 1, 2, 3])          # vertex 3 has no history
    with pytest.raises(refusals.Refused) as info:
        C.correspond_protected("a" * 64, "b" * 64, classes, np.array([-1, -1]),
                               projected, h)
    assert info.value.code == "CORRESPONDENCE_MISSING"
    assert info.value.evidence["vertices_without_history"] == [3]


def test_correspond_protected_refuses_preserved_face_without_index():
    from factory.preserve import correspondence as C, refusals
    classes = np.array(["VISIBLE_SOURCE_PRESERVED"])
    with pytest.raises(refusals.Refused) as info:
        C.correspond_protected("a" * 64, "b" * 64, classes, np.array([-1]),
                               np.array([], dtype=np.int64), C.History())
    assert info.value.code == "CORRESPONDENCE_MISSING"
    assert info.value.evidence["preserved_faces_without_index"] == [0]


def test_correspond_protected_passes_and_digests():
    from factory.preserve import correspondence as C
    h = C.History()
    h.append(0, [0, 1, 2], [4, 4, 4], np.eye(3), [1, 1, 1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    classes = np.array(["VISIBLE_SOURCE_PRESERVED", "VISIBLE_SOURCE_PROJECTED"])
    corr = C.correspond_protected("a" * 64, "b" * 64, classes, np.array([7, -1]),
                                  np.array([0, 1, 2]), h)
    assert corr.history_digest == h.digest() and len(corr.digest) == 64
