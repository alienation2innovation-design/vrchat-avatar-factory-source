"""Regenerate the lbs-attrib excerpt (Left forearm, B9 run) from the skin
export and the B9 Play-Mode dump. READ ONLY on its inputs.

    python tests/fixtures/limbs/lbs-attrib/make_excerpt.py <skin.npz> <pose-transforms.json> <replay.json>

Keeps: the Left forearm body vertices in the t = 0.25 / 0.50 / 0.75 stations
(fraction of the LowerArm bind segment, the same membership rule as
factory.limbs.lbs_attrib.forearm_stations), their weights on the four
forearm-chain groups (all of their weight: the excerpt asserts the remainder
is zero), the four bones' rest world matrices, and the dump rows of those
bones at `rest` and `angle.pronate_90` with the replay's mapping.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))

from factory.limbs import lbs_attrib as LA  # noqa: E402

BONES = ["LeftUpperArm", "ZLeftLowerArmTwist", "LeftLowerArm", "LeftHand"]
POSES = ["rest", "angle.pronate_90"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(skin_npz, dump_path, replay_path):
    sk = LA.load_skin(skin_npz, Path(skin_npz).with_suffix(".json"))
    m = sk["meshes"]["Beeruz_Body"]
    body = LA.Skin(m["co"], m["w"], m["groups"], sk["rest"])
    ts, members, _ = LA.forearm_stations(body, sk["rest"], "Left")
    keep = []
    for want in (0.25, 0.5, 0.75):
        i = int(np.argmin(np.abs(np.asarray(ts) - want)))
        keep.append(members[i])
    idx = np.unique(np.concatenate(keep))
    W = np.stack([body.col(b)[idx] for b in BONES], axis=1)
    assert np.allclose(W.sum(axis=1), 1.0, atol=1e-9), "excerpt vertices must carry no remainder weight"
    dump = LA.load_dump(dump_path)
    rows = {p: dump["poses"][p][[dump["idx"][b] for b in BONES]] for p in POSES}
    rep = json.loads(Path(replay_path).read_text(encoding="utf-8"))
    out = HERE / "b9-left-forearm.npz"
    np.savez_compressed(out, co=body.co[idx], w=W, rest=np.array([sk["rest"][b] for b in BONES]),
                        **{"rows__" + p: r for p, r in rows.items()})
    prov = {
        "schema": "af-fixture-provenance/1",
        "excerpt": {"path": "tests/fixtures/limbs/lbs-attrib/b9-left-forearm.npz", "sha256": sha(out),
                    "vertices": int(len(idx)), "bones": BONES, "poses": POSES,
                    "stations_t": [0.25, 0.5, 0.75]},
        "sources": [
            {"path": Path(skin_npz).as_posix(), "sha256": sha(skin_npz), "what": "af-skin-export/1 (d5f8fe43)"},
            {"path": Path(skin_npz).with_suffix(".json").as_posix(),
             "sha256": sha(Path(skin_npz).with_suffix(".json"))},
            {"path": Path(dump_path).as_posix(), "sha256": sha(dump_path), "what": "B9 Play-Mode pose dump"},
            {"path": Path(replay_path).as_posix(), "sha256": sha(replay_path), "what": "B9 replay (mapping)"}],
        "candidate_blend_sha256": sk["meta"]["blend"]["sha256"],
        "mapping": rep["mapping"],
        "full_mesh_reference": {
            "replay_wrist_min_girth_ratio_left_pronate_90": rep["poses"]["angle.pronate_90"]["sides"]["Left"][
                "wrist_min_girth_ratio"],
            "host_forearm_girth_ratio_t050_left_pronate_90": 0.708},
        "generator": "tests/fixtures/limbs/lbs-attrib/make_excerpt.py",
    }
    (HERE / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("EXCERPT_OK", out, len(idx))


if __name__ == "__main__":
    main(*sys.argv[1:4])
