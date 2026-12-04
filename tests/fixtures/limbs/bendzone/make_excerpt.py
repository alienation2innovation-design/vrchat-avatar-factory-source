"""Regenerates the bendzone fixture from the exact-candidate skin export and
Unity pose dump (read only). Run from the repo root:

    python tests/fixtures/limbs/bendzone/make_excerpt.py

The excerpt is the LEFT arm's rest vertices in the elbow window (rows the
study's ring analysis touches at s 60..300 mm) with their rest area weights,
arc stations, ring tangents, the 90-degree elbow_ladder pose's skinned
positions (the validated host skinner), the upper arm's rigid carry, the
weight columns and the recorded bend-zone / weight-zone readings. The
fixture's test re-derives the readings from these arrays with the pure
functions only (no skinner, no Blender, no Unity)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from factory.limbs import bendzone as bz  # noqa: E402
from tools.af import bendzone_run as R  # noqa: E402
from tools.af.bendzone_study import LADDER, bone_names  # noqa: E402

HERE = Path(__file__).parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    sk, tris, dump, rep, mp = R.load_all()
    S = R.Setup(sk, tris, "Left", dump, mp)
    st = S.st
    pose = LADDER[90]
    w = S.worlds(pose)
    P, C = S.points(w, S.rest_inv)
    swing, total = bz.ring_swing_profile(st.co_mm, P, st.rings, st.area, S.carry(w), S.tang)
    zone = bz.bend_zone(st.centres, swing, plateau_window=(st.s_end - 45.0, st.s_end - 8.0))
    n = bone_names("Left")
    keys = ["U", "Z", "Z1", "L", "H"]
    cols = [st.body.col(n[k]) for k in keys]
    Wt = np.stack(cols + [1.0 - np.sum(cols, axis=0)], axis=1)
    sel = np.where(st.arm_mask & (st.s > 60.0) & (st.s < st.s_end + 12.0))[0]
    pos = -np.ones(len(st.co_mm), int)
    pos[sel] = np.arange(len(sel))
    rings = [pos[m][pos[m] >= 0] for m in st.rings]
    # ring members must all be inside the excerpt (rings starting below s=60 are dropped)
    keep = [i for i, m in enumerate(st.rings) if len(m) and (pos[m] >= 0).all()]
    rmem = np.concatenate([pos[st.rings[i]] for i in keep])
    rlen = np.array([len(st.rings[i]) for i in keep])
    zb = R.zones_for(S)["body"]
    out = {
        "co_rest_mm": st.co_mm[sel], "co_pose_mm": P[sel], "area": st.area[sel], "s": st.s[sel], "W": Wt[sel],
        "names": np.array(keys + ["other"]),
        "ring_keep": np.array(keep), "ring_members": rmem, "ring_lengths": rlen,
        "centres": st.centres[keep], "tang": S.tang[keep], "R_carry": S.carry(w),
        "s_end": np.array(st.s_end), "cuff_rim_p1": np.array(st.cuff_rim["p1"]),
        "bone_elbow_s": np.array(st.bone_s["LowerArm"]),
        "expected_stations": np.array([zone["stations"][k] for k in ("0.1", "0.5", "0.9")]),
        "expected_plateau": np.array(zone["plateau_deg"]),
        "expected_straight_at": np.array(zone["straight_at"]),
        "expected_rigid_end": np.array(zb["rigid_end"]), "expected_half": np.array(zb["half"]),
        "expected_blend": np.array([zb["blend"]["start"], zb["blend"]["end"]]),
    }
    dst = HERE / "left-elbow-90.npz"
    np.savez_compressed(dst, **out)
    prov = {
        "schema": "af-fixture-provenance/1",
        "excerpt": {"path": "tests/fixtures/limbs/bendzone/left-elbow-90.npz", "sha256": sha(dst),
                    "vertices": int(len(sel)), "rings": int(len(keep)),
                    "what": "Left arm rest/posed vertices (pose angle.elbow_90), area weights, weight columns, ring "
                            "tangents and the upper arm's carry, with the study's recorded bend-zone readings"},
        "sources": [
            {"path": R.SKIN.as_posix(), "sha256": sha(R.SKIN), "what": "af-skin-export/1 (b49d6ae0)"},
            {"path": R.SKIN.with_suffix(".json").as_posix(), "sha256": sha(R.SKIN.with_suffix(".json")), "what": "its sidecar"},
            {"path": R.DUMP.as_posix(), "sha256": sha(R.DUMP), "what": "Unity Play-Mode pose dump (elbow ladder)"},
            {"path": R.REPLAY.as_posix(), "sha256": sha(R.REPLAY), "what": "replay mapping"},
        ],
        "generator": "tests/fixtures/limbs/bendzone/make_excerpt.py",
        "note": "excerpt only; the full arrays live under builds/_work and are never copied whole",
    }
    (HERE / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("written", dst, len(sel), len(keep), zone["stations"])


if __name__ == "__main__":
    main()
