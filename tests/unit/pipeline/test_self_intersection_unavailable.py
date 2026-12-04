"""A blocked numba (host Application Control policy) must not break importing the module and must not turn the self-intersection census into a silent pass."""
import numpy as np
import pytest

from factory.avatar import self_intersection as SI


def test_census_refuses_instead_of_passing_when_the_compiled_kernels_are_unavailable(monkeypatch):
    monkeypatch.setattr(SI, "JIT_AVAILABLE", False)
    monkeypatch.setattr(SI, "JIT_ERROR", "blocked")
    with pytest.raises(SI.InstrumentUnavailable, match="refusal, not a pass"):
        SI.census(np.zeros((3, 3)), np.array([[0, 1, 2]]))
