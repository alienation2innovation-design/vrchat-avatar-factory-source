"""D1P scratch regeneration harness — measures a re-promotion WITHOUT promoting.

Regenerates the canonical weighting from the committed canonical base body
using the CURRENT builder code, into a scratch directory, and diffs it
against the COMMITTED canonical artifacts. Nothing under
data/production_base/ is written; nothing under builds/ is written; no
approval is created and `promote()` is never asked to write.

Everything here is host-interpreter pure math (no bpy, no blender.exe).

  python tools/af/d1p_repromotion_measure.py --out <scratch-dir>

Exit codes: 0 measured / 1 measurement could not complete / 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))

from builder.v2 import base_data, weights3  # noqa: E402
from builder.v2.skeleton2 import BONE_NAMES_V2, FINGERS  # noqa: E402


def load_committed() -> tuple[dict, dict]:
    d = base_data.PRODUCTION_BASE_DIR
    weights = json.loads((d / "weights.json").read_text(encoding="utf-8"))
    prov = json.loads((d / "weight_provenance.json").read_text(encoding="utf-8"))
    return weights, prov


def regenerate() -> tuple[dict, dict]:
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    overrides = weights3.load_overrides()
    doc = weights3.generate(base, landmarks, sym, overrides)
    return doc["weights_doc"], doc["provenance_doc"]


def bone_vocabulary(weights_doc: dict) -> set[str]:
    names: set[str] = set()
    for entry in weights_doc["weights"]:
        names.update(entry.keys())
    return names


def diff_weights(old_doc: dict, new_doc: dict, old_prov: dict,
                 new_prov: dict) -> dict:
    old = old_doc["weights"]
    new = new_doc["weights"]
    if len(old) != len(new):
        raise SystemExit(f"vertex count changed {len(old)} -> {len(new)}")

    changed: list[dict] = []
    for i, (a, b) in enumerate(zip(old, new)):
        if a == b:
            continue
        bones = set(a) | set(b)
        per_bone = {n: round(b.get(n, 0.0) - a.get(n, 0.0), 12) for n in bones}
        l1 = sum(abs(v) for v in per_bone.values())
        worst_bone, worst = max(per_bone.items(), key=lambda kv: abs(kv[1]))
        changed.append({
            "vertex": i,
            "region_old": old_prov["vertices"][i]["region"],
            "region_new": new_prov["vertices"][i]["region"],
            "influences_old": sorted(a),
            "influences_new": sorted(b),
            "influence_set_changed": sorted(a) != sorted(b),
            "l1_delta": l1,
            "max_abs_bone_delta": abs(worst),
            "max_delta_bone": worst_bone,
            "delta": per_bone,
        })

    by_region: dict[str, list[float]] = defaultdict(list)
    for c in changed:
        by_region[c["region_new"]].append(c["max_abs_bone_delta"])

    l1s = [c["l1_delta"] for c in changed]
    maxes = [c["max_abs_bone_delta"] for c in changed]
    return {
        "vertex_count": len(old),
        "changed_count": len(changed),
        "unchanged_count": len(old) - len(changed),
        "changed_fraction": round(len(changed) / len(old), 6) if old else 0.0,
        "influence_set_changed_count": sum(
            1 for c in changed if c["influence_set_changed"]),
        "region_moved_count": sum(
            1 for c in changed if c["region_old"] != c["region_new"]),
        "l1_delta": {
            "max": max(l1s) if l1s else 0.0,
            "mean": (sum(l1s) / len(l1s)) if l1s else 0.0,
            "min": min(l1s) if l1s else 0.0,
        },
        "max_abs_bone_delta": {
            "max": max(maxes) if maxes else 0.0,
            "mean": (sum(maxes) / len(maxes)) if maxes else 0.0,
            "min": min(maxes) if maxes else 0.0,
        },
        "by_region": {
            r: {
                "changed_vertices": len(v),
                "max_abs_bone_delta": max(v),
                "mean_abs_bone_delta": sum(v) / len(v),
            }
            for r, v in sorted(by_region.items(),
                               key=lambda kv: -len(kv[1]))
        },
        "changed_bones": dict(Counter(
            c["max_delta_bone"] for c in changed).most_common()),
        "changed": changed,
    }


def hashes(old_doc: dict, new_doc: dict, old_prov: dict,
           new_prov: dict) -> dict:
    return {
        "committed_weights_hash": old_prov["outputs"]["weights_hash"],
        "regenerated_weights_hash": new_prov["outputs"]["weights_hash"],
        "weights_hash_changed":
            old_prov["outputs"]["weights_hash"]
            != new_prov["outputs"]["weights_hash"],
        "committed_weights_version": old_doc.get("version"),
        "regenerated_weights_version": new_doc.get("version"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True,
                    help="scratch output dir (NEVER data/production_base)")
    args = ap.parse_args(argv)

    out = args.out.resolve()
    if out == base_data.PRODUCTION_BASE_DIR.resolve():
        print("REFUSED: --out is the canonical dir; this harness never promotes")
        return 2
    if "builds" in out.parts:
        print("REFUSED: --out is under builds/; build dirs are immutable")
        return 2
    out.mkdir(parents=True, exist_ok=True)

    old_doc, old_prov = load_committed()
    new_doc, new_prov = regenerate()
    new_weights = new_doc["weights"]

    old_vocab = bone_vocabulary(old_doc)
    new_vocab = bone_vocabulary(new_doc)

    report = {
        "harness": "d1p-repromotion-measure/1",
        "note": "measurement only; nothing promoted, no approval created",
        "skeleton": {
            "bone_names_v2_count": len(BONE_NAMES_V2),
            "fingers": list(FINGERS),
            "committed_weight_bone_vocabulary_count": len(old_vocab),
            "regenerated_weight_bone_vocabulary_count": len(new_vocab),
            "bones_only_in_committed": sorted(old_vocab - new_vocab),
            "bones_only_in_regenerated": sorted(new_vocab - old_vocab),
        },
        "hashes": hashes(old_doc, new_doc, old_prov, new_prov),
        "constants_committed_vs_regenerated": {
            k: [old_prov["generator"]["constants"].get(k),
                new_prov["generator"]["constants"].get(k)]
            for k in sorted(set(old_prov["generator"]["constants"])
                            | set(new_prov["generator"]["constants"]))
            if old_prov["generator"]["constants"].get(k)
               != new_prov["generator"]["constants"].get(k)
        },
        "diff": diff_weights(old_doc, new_doc, old_prov, new_prov),
    }

    changed = report["diff"].pop("changed")
    (out / "changed_vertices.json").write_text(
        json.dumps(changed, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out / "measure.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out / "weights.regenerated.json").write_text(
        json.dumps(new_doc, indent=1) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
