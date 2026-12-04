"""The Replay R1 hand family's colour stages run in an order that cannot
reopen the junction (Codex 2026-09-27): the whole-hand skin match comes
BEFORE the junction cross-fade, in the bound stage list AND in the runner."""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def _family():
    doc = json.loads((REPO / "avatar-projects" / "lord-z" / "PROJECT.json").read_text(encoding="utf-8"))

    def find(n):
        if isinstance(n, dict):
            if n.get("family") == "arms_hands" and "stages" in n:
                return n
            return next((r for r in map(find, n.values()) if r is not None), None)
        if isinstance(n, list):
            return next((r for r in map(find, n) if r is not None), None)
        return None
    return find(doc)


def test_the_skin_match_is_the_last_colour_stage_in_the_bound_list():
    names = [s["stage"] for s in _family()["stages"]]
    assert "h12_hand_colour_match" not in names
    # no whole-hand or band colour stage after the skin match (h14 unbound
    # 2026-09-27: the rim was already continuous and the cross-fade ghosted)
    assert "h14_hand_junction_texture" not in names
    assert names[-1] == "h13_hand_sliver_flip"
    assert names.index("h12_hand_skin_match") < names.index("h13_hand_sliver_flip")


def test_the_runner_calls_them_in_that_order_and_delivers_h13():
    src = (REPO / "tools" / "af" / "lord_z_replay_hands.py").read_text(encoding="utf-8")
    calls = re.findall(r'run\.blender\("(h\d+_[a-z_]+)"', src)
    assert calls.index("h12_hand_skin_match") < calls.index("h13_hand_sliver_flip")
    assert calls[-1] == "h13_hand_sliver_flip"
    assert 'deliverable = staging / "h13_hand_sliver_flip"' in src


def test_every_runner_argument_is_a_rebinding_key_or_a_bound_parameter():
    """Attempt 17's postflight: h14 passed attach-left/attach-right, which are
    neither -- 'ran parameters that are not the recipe's'. Caught here before
    a run, for every literal run.blender call."""
    fam = _family()
    allowed = set(fam.get("rebinding_keys") or []) | {"stage"}
    params = {s["stage"]: set(s.get("params") or {}) for s in fam["stages"]}
    src = (REPO / "tools" / "af" / "lord_z_replay_hands.py").read_text(encoding="utf-8")
    for m in re.finditer(r'run\.blender\("([^"]+)",\s*\{(.*?)\}', src, re.S):
        stage, body = m.group(1), m.group(2)
        keys = set(re.findall(r'"([a-z_\-]+)":', body))
        assert stage in params, stage
        assert not keys - allowed - params[stage], (stage, sorted(keys - allowed - params[stage]))


def test_verify_exercises_the_elbow_and_the_forearm_twist():
    from tools.af.lord_z_replay_verify import ARM_BOARD_POSES
    # the board imports bpy; its pose table is read from the source
    src = (REPO / "blender_scripts" / "qa" / "arm_deformation_board.py").read_text(encoding="utf-8")
    table = src[src.index("POSES = {"):src.index("DEFAULT_POSES")]
    POSES = set(re.findall(r'^    "([a-z_0-9]+)":', table, re.M))
    poses = ARM_BOARD_POSES.split(",")
    assert set(poses) <= set(POSES)
    for p in ("flex90", "flex120", "roll_in", "roll_out", "hand_roll_in", "hand_roll_out"):
        assert p in poses
