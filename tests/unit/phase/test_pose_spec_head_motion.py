"""tools/phase/pose_spec.head_motion_poses(): head/neck motion with shapes zero, every speech shape with the head still, both combined; shapes_env renders PoseDump's AF_POSE_SHAPES.
ear_motion_poses(): the ear-bone half (dr-0439) -- every entry drives both ears deterministically through `bones`, head-combined and speech-combined entries are present and separable."""
import json

from tools.phase import pose_spec


def test_three_groups_are_present_and_separable():
    poses = pose_spec.head_motion_poses()
    names = [p["name"] for p in poses]
    assert names[0] == "rest" and poses[0]["muscles"] == {} and poses[0]["shapes"] == {}
    motion = [p for p in poses if p["muscles"] and not p["shapes"]]
    speech = [p for p in poses if p["shapes"] and not p["muscles"]]
    both = [p for p in poses if p["shapes"] and p["muscles"]]
    assert len(motion) >= 10 and len(speech) == len(pose_spec.VISEMES) and len(both) >= 3
    for p in motion:
        assert all(k.startswith(("Neck ", "Head ")) for k in p["muscles"]), p
        assert all(-1.0 <= v <= 1.0 for v in p["muscles"].values())
    for p in speech:
        assert list(p["shapes"].values()) == [100.0] and list(p["shapes"])[0].startswith("vrc.v_")


def test_head_set_drives_no_ear_and_the_ear_set_drives_both_ears_in_every_entry():
    # Codex, 2026-11-04: the head set cannot verify an ear-driven defect; the ear set must drive the ears in EVERY entry, both sides
    assert not any(p.get("bones") for p in pose_spec.head_motion_poses())
    ears = pose_spec.ear_motion_poses()
    assert len(ears) >= 12
    for p in ears:
        roots = {k.rsplit(" ", 1)[0] for k in p["bones"]}
        axes = {k.rsplit(" ", 1)[1] for k in p["bones"]}
        assert roots == set(pose_spec.EAR_BONES), p
        assert axes <= set(pose_spec.BONE_AXES), p
        assert all(abs(v) >= 25 for v in p["bones"].values()), p
    alone = [p for p in ears if not p["muscles"] and not p["shapes"]]
    with_head = [p for p in ears if p["muscles"] and not p["shapes"]]
    with_speech = [p for p in ears if p["shapes"]]
    assert len(alone) >= 7 and len(with_head) >= 3 and len(with_speech) >= 2
    # speech-combined ear entries carry the viseme suffix the Unity check lists as informational; motion-only ones do not
    import re
    suffix = re.compile(r"(_aa|_oh|_E|_ou|_ih)$")
    assert all(suffix.search(p["name"]) for p in with_speech)
    assert not any(suffix.search(p["name"]) for p in alone + with_head)
    assert len({p["name"] for p in ears}) == len(ears)


def test_combined_spec_has_one_rest_and_unique_names_and_survives_the_minimal_parsers():
    poses = pose_spec.head_and_ear_poses()
    names = [p["name"] for p in poses]
    assert names.count("rest") == 1 and len(set(names)) == len(names)
    text = json.dumps({"poses": poses}, indent=1)
    # the Editor-side parsers delimit entries by "name" keys and read "muscles" / "shapes" / "bones" objects as flat key:float pairs:
    # no key of any object may contain a comma, a colon, a brace or the word "name"
    for p in poses:
        for obj in ("muscles", "shapes", "bones"):
            for k, v in (p.get(obj) or {}).items():
                assert not any(ch in k for ch in ",:{}") and "name" not in k, (p["name"], k)
                assert isinstance(v, (int, float))
    assert text.count('"name"') == len(poses)


def test_shapes_env_matches_posedump_grammar():
    env = pose_spec.shapes_env([{"name": "a", "shapes": {}}, {"name": "vis_aa", "shapes": {"vrc.v_aa": 100.0}}, {"name": "c", "shapes": {"x": 1, "y": 2.5}}])
    assert env == "vis_aa:vrc.v_aa=100|c:x=1;y=2.5"
    assert pose_spec.shapes_env(pose_spec.head_motion_poses()).count("|") == len([p for p in pose_spec.head_motion_poses() if p["shapes"]]) - 1
