"""Export cleanup must not carry approval past an arm/shape/weight mutation."""
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from blender_scripts.authoring.hand import prune_material_slots as stage


def scene():
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    body = NS(name="Body", type="MESH", matrix_world=identity, parent=None,
              vertex_groups=[NS(name="Arm", index=0)], modifiers=[], animation_data=None)
    body.data = NS(
        vertices=[NS(co=[0, 0, 0], groups=[NS(group=0, weight=1.)])],
        polygons=[NS(vertices=[0], material_index=0)],
        uv_layers=[NS(name="UV", data=[NS(uv=[.2, .3])])],
        materials=[NS(name="Skin")],
        shape_keys=NS(use_relative=True, eval_time=0., animation_data=None,
                      key_blocks=[NS(name="Basis", value=0., mute=False,
                                     relative_key=None, data=[NS(co=[0, 0, 0])])]))
    cuff = deepcopy(body)
    cuff.name = "SeparateGarment"
    bone = NS(name="Arm", parent=None, matrix_local=identity,
              head_local=[0, 0, 0], tail_local=[0, 1, 0], use_deform=True)
    pose = NS(name="Arm", matrix_basis=identity, constraints=[], rotation_mode="QUATERNION")
    rig = NS(name="Rig", type="ARMATURE", matrix_world=identity, parent=None,
             data=NS(bones=[bone], pose_position="POSE"), pose=NS(bones=[pose]),
             animation_data=None)
    return [body, cuff, rig]


@pytest.mark.parametrize("mutation", [
    lambda s: s[1].data.vertices[0].co.__setitem__(1, .1),
    lambda s: setattr(s[1].data.vertices[0].groups[0], "weight", .5),
    lambda s: s[0].data.uv_layers[0].data[0].uv.__setitem__(0, .8),
    lambda s: s[0].data.shape_keys.key_blocks[0].data[0].co.__setitem__(2, .1),
    lambda s: s[2].data.bones[0].tail_local.__setitem__(0, .2),
    lambda s: setattr(s[2].pose.bones[0], "matrix_basis", [[2, 0, 0, 0]] * 4),
    lambda s: setattr(s[2], "animation_data", NS(action=NS(name="ReviewOnly"), nla_tracks=[])),
])
def test_export_preservation_detects_changes_outside_the_pruned_body(mutation):
    assert callable(getattr(stage, "mechanics_digest", None)), "export lacks whole-scene mechanics guard"
    original = scene()
    before = stage.mechanics_digest(original)
    mutation(original)
    assert stage.mechanics_digest(original) != before


def test_unused_material_slot_cleanup_does_not_change_mechanics_digest():
    assert callable(getattr(stage, "mechanics_digest", None)), "export lacks whole-scene mechanics guard"
    original = scene()
    before = stage.mechanics_digest(original)
    original[0].data.materials.insert(0, NS(name="Unused"))
    original[0].data.polygons[0].material_index = 1
    assert stage.mechanics_digest(original) == before
