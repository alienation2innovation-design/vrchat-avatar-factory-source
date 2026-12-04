"""Whole-arm candidate lineage A, shared OFFLINE helpers (numpy only; reads the archived z4m arrays; nothing here touches the avatar).  Views use factory.qa.limb_view_frame."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO = Path("C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration")
sys.path.insert(0, str(REPO))
from factory.qa import limb_view_frame as VF  # noqa: E402

OUT = Path(__file__).resolve().parent
DIAG = Path("C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/arm-regression-v4-vs-z4m")
AUD = Path("C:/Projects/vrchat-avatar-factory/builds/_audit/2026-11-12-pipeline-c112785d")
spec = importlib.util.spec_from_file_location("prep", AUD / "lead-c2-preparation" / "c2_reference_prep.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
CAND = "2039ce4ac232e1edf621383945b31dd11b3e87a1b8f34220eb3e5b9cc6f435b8"


def load():
    z = np.load(DIAG / "arr_z4m.npz", allow_pickle=True)
    names = [str(n) for n in z["names"]]
    return z["rest"].astype(float), z["tri"].astype(int), z["W"].astype(float), names


def render(V, T, view, side, centre, w_mm, h_mm, axis=None, up=None, colour=(172, 172, 178), px_per_mm=None):
    """orthographic software render in the checked frame: the camera stands where the view name says, and the image is not mirrored"""
    c = VF.to_camera(view, side, axis)
    r, u, c = VF.screen_basis(c, VF.UP if up is None else up)
    assert VF.check_basis(r, u, c) == []
    old = P.PX_PER_MM
    if px_per_mm:
        P.PX_PER_MM = px_per_mm
    try:
        return P.render(V, T, r, u, -c, centre, w_mm, h_mm, colour=colour)      # P.render takes the direction INTO the scene
    finally:
        P.PX_PER_MM = old
