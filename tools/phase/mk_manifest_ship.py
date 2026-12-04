"""Ship candidate manifest (asm-v5i-ship-r5): hashes of every artifact, the gates with their measured numbers, the provisional colour label, and what is NOT claimed.  python -m tools.phase.mk_manifest_ship"""
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SH = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship")
UNITY = Path("C:/Projects/vrchat-avatar-factory/builds/_unity/lord-z-ship-r1")
EV = REPO / "docs/r14/evidence/base-v1/candidate5/ship"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    files = {
        "ship_blend": SH / "lord-z-asm-v5i-ship-r5.blend",
        "ship_fbx": SH / "lord-z-asm-v5i-ship-r5.fbx",
        "unity_albedo_SW2_PROVISIONAL": UNITY / "Assets/LordZ/Textures/body_albedo.png",
        "unity_normal": UNITY / "Assets/LordZ/Textures/body_normal.png",
        "unity_prefab": UNITY / "Assets/LordZ/Prefabs/LordZ_Ship.prefab",
        "lod_blend": SH / "lord-z-asm-v5i-lod-r4.blend",
        "rig_viseme_blend": SH / "lord-z-asm-v5i-lod-rig-vis-r8.blend",
    }
    for extra in sorted((SH / "pieces-r3").glob("*.npz")):
        files["piece_" + extra.stem] = extra
    for extra in sorted((SH / "textures-r3").glob("*.png")):
        files["texture_" + extra.stem] = extra
    m = {"schema": "af-ship-manifest/1", "candidate": "asm-v5i-ship-r5", "base_body": "asm-v5i (geometry identical to asm-v5h), decimated per part to 35,086 tris",
         "status": "SHIP_CANDIDATE_UNAPPROVED / skin colour SW2 mid violet #8B6FAE FINAL (Gary, 2026-10-21, seq 450)",
         "files": {k: {"path": str(v), "sha256": sha(v)} for k, v in files.items()},
         "gates": {"s7_body_lod": json.load(open(EV / "s7-body-lod-measure.json")), "rig": json.load(open(EV / "s4/rig-gate-ship-r5.json")), "rank_pc": json.load(open(EV / "s8/rank-check-pc.json")),
                   "unity": json.load(open(EV / "s8/unity-ship-report.json")), "assembly": json.load(open(EV / "s8/assemble-r3.json")), "stack_check": json.load(open(EV / "stack-check.json")), "visemes": json.load(open(EV / "s4/visemes-r4.json"))},
         "not_claimed": ["visual approval", "promotion", "private upload (needs the owner's SDK login)", "HUMAN_TEST_READY (gate result INVALID_MANIFEST: no ship candidate is registered)", "blink / eye-look (Track B)",
                         "mouth opening (sealed lips)", "vest, finger rings, necklace, leaf pattern", "Quest variant", "VRChat runtime behaviour of any kind"]}
    (EV / "manifest.json").write_text(json.dumps(m, indent=1), "utf-8")
    print("ok", len(m["files"]))


if __name__ == "__main__":
    main()
