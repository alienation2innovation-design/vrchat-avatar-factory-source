"""Unity dependency classes compare RESOLVED REFERENCES and ORDERED ARRAYS (Gary, 2026-11-05, after Codex reproduced two holes in class identity v2).

v2 masked every generated id, so a root bone or a transition pointed at ANOTHER object compared equal, and it sorted the lines of each document, which detached every `m_Materials.Array.data[N]` line from the
material it assigns, so swapped material slots, swapped bones and exchanged layers compared equal.  Every negative test here is a configuration that v2 called the same; the positive test is the one harmless
difference between two builds of the same configuration (ids renumbered, documents written in another order, guids regenerated).  No application: a synthetic Unity project in a temp folder."""
import json
import re

import pytest

from factory.avatar import capture_chain as CC

pytestmark = pytest.mark.record_not_live

G = {"fbx": "f" * 32, "body": "b" * 32, "gold": "9" * 32, "shader": "5" * 32, "tex_body": "1" * 32, "tex_gold": "2" * 32, "ctrl": "c" * 32, "clip_on": "a" * 32, "clip_off": "d" * 32, "clip_idle": "e" * 32,
     "desc_script": "7" * 32, "pb_script": "8" * 32, "params": "3" * 32}
ROOT = "Assets/LordZ/"


def _mat(shader, tex, gloss):
    return ("%%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n  m_Name: M\n  m_Shader: {fileID: 4800000, guid: %s, type: 3}\n  m_SavedProperties:\n    m_TexEnvs:\n    - _MainTex:\n        m_Texture: {fileID: 2800000, guid: %s, type: 3}\n"
            "    m_Floats:\n    - _Glossiness: %s\n" % (shader, tex, gloss))


PREFAB = """%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!1001 &4008
PrefabInstance:
  m_Modification:
    m_TransformParent: {fileID: 0}
    m_Modifications:
    - target: {fileID: -4401, guid: FBX,
        type: 3}
      propertyPath: m_Materials.Array.data[0]
      value:
      objectReference: {fileID: 2100000, guid: BODY, type: 2}
    - target: {fileID: -4401, guid: FBX,
        type: 3}
      propertyPath: m_Materials.Array.data[1]
      value:
      objectReference: {fileID: 2100000, guid: GOLD, type: 2}
    m_RemovedComponents: []
    m_AddedGameObjects: []
    m_AddedComponents:
    - targetCorrespondingSourceObject: {fileID: 9191, guid: FBX, type: 3}
      insertIndex: -1
      addedObject: {fileID: 7845}
    - targetCorrespondingSourceObject: {fileID: 8711, guid: FBX, type: 3}
      insertIndex: -1
      addedObject: {fileID: 5238}
    - targetCorrespondingSourceObject: {fileID: 9191, guid: FBX, type: 3}
      insertIndex: -1
      addedObject: {fileID: 6100}
  m_SourcePrefab: {fileID: 100100000, guid: FBX, type: 3}
--- !u!4 &1582 stripped
Transform:
  m_CorrespondingSourceObject: {fileID: 2474, guid: FBX, type: 3}
  m_PrefabInstance: {fileID: 4008}
--- !u!4 &3421 stripped
Transform:
  m_CorrespondingSourceObject: {fileID: -7433, guid: FBX, type: 3}
  m_PrefabInstance: {fileID: 4008}
--- !u!1 &4279 stripped
GameObject:
  m_CorrespondingSourceObject: {fileID: 9191, guid: FBX, type: 3}
  m_PrefabInstance: {fileID: 4008}
--- !u!1 &5711 stripped
GameObject:
  m_CorrespondingSourceObject: {fileID: 8711, guid: FBX, type: 3}
  m_PrefabInstance: {fileID: 4008}
--- !u!137 &6099 stripped
SkinnedMeshRenderer:
  m_CorrespondingSourceObject: {fileID: 7135, guid: FBX, type: 3}
  m_PrefabInstance: {fileID: 4008}
--- !u!114 &7845
MonoBehaviour:
  m_GameObject: {fileID: 4279}
  m_Script: {fileID: 542108242, guid: DESC, type: 3}
  VisemeSkinnedMesh: {fileID: 6099}
  baseAnimationLayers:
  - animatorController: {fileID: 9100000, guid: CTRL, type: 2}
--- !u!114 &5238
MonoBehaviour:
  m_GameObject: {fileID: 5711}
  m_Script: {fileID: 1661641543, guid: PB, type: 3}
  rootTransform: {fileID: 1582}
  allowGrabbing: 1
--- !u!137 &6100
SkinnedMeshRenderer:
  m_GameObject: {fileID: 4279}
  m_Materials:
  - {fileID: 2100000, guid: BODY, type: 2}
  - {fileID: 2100000, guid: GOLD, type: 2}
  m_Bones:
  - {fileID: 1582}
  - {fileID: 3421}
  m_RootBone: {fileID: 1582}
"""

CONTROLLER = """%YAML 1.1
--- !u!91 &9100000
AnimatorController:
  m_Name: FX
  m_AnimatorParameters:
  - m_Name: Toggle_cuffs_off
  - m_Name: Toggle_collar_off
  m_AnimatorLayers:
  - serializedVersion: 5
    m_Name: Cuffs
    m_StateMachine: {fileID: 7001}
  - serializedVersion: 5
    m_Name: Collar
    m_StateMachine: {fileID: 7002}
--- !u!1107 &7001
AnimatorStateMachine:
  m_Name: Cuffs
  m_ChildStates:
  - m_State: {fileID: 8001}
  - m_State: {fileID: 8002}
  m_DefaultState: {fileID: 8001}
--- !u!1107 &7002
AnimatorStateMachine:
  m_Name: Collar
  m_ChildStates:
  - m_State: {fileID: 8003}
  - m_State: {fileID: 8004}
  m_DefaultState: {fileID: 8003}
--- !u!1102 &8001
AnimatorState:
  m_Name: On
  m_Transitions:
  - {fileID: 6001}
  m_Motion: {fileID: 7400000, guid: CLIP_ON, type: 2}
--- !u!1102 &8002
AnimatorState:
  m_Name: Off
  m_Transitions: []
  m_Motion: {fileID: 7400000, guid: CLIP_OFF, type: 2}
--- !u!1102 &8003
AnimatorState:
  m_Name: On
  m_Transitions:
  - {fileID: 6002}
  m_Motion: {fileID: 7400000, guid: CLIP_IDLE, type: 2}
--- !u!1102 &8004
AnimatorState:
  m_Name: Off
  m_Transitions: []
  m_Motion: {fileID: 7400000, guid: CLIP_OFF, type: 2}
--- !u!1101 &6001
AnimatorStateTransition:
  m_Conditions:
  - m_ConditionEvent: Toggle_cuffs_off
  m_DstState: {fileID: 8002}
--- !u!1101 &6002
AnimatorStateTransition:
  m_Conditions:
  - m_ConditionEvent: Toggle_collar_off
  m_DstState: {fileID: 8004}
"""


def _fill(text, g):
    for k, v in (("FBX", g["fbx"]), ("BODY", g["body"]), ("GOLD", g["gold"]), ("CTRL", g["ctrl"]), ("DESC", g["desc_script"]), ("PB", g["pb_script"]), ("CLIP_ON", g["clip_on"]), ("CLIP_OFF", g["clip_off"]),
                 ("CLIP_IDLE", g["clip_idle"])):
        text = text.replace("guid: %s," % k, "guid: %s," % v)
    text = re.sub(r"^(--- !u!\d+ &)(\d{4})\b", lambda m: m.group(1) + m.group(2) + "000000000000001", text, flags=re.M)      # file-local ids as Unity writes them: 19 digits (v2 masked exactly these)
    return re.sub(r"\{fileID: (\d{4})\}", lambda m: "{fileID: %s000000000000001}" % m.group(1), text)


def _files(g=G, prefab=PREFAB, controller=CONTROLLER):
    meta = lambda k: "fileFormatVersion: 2\nguid: %s\n" % g[k]
    return {ROOT + "Model/lord-z.fbx": "fbx bytes", ROOT + "Model/lord-z.fbx.meta": meta("fbx") + "ModelImporter:\n  skinWeights: 1\n",
            ROOT + "Materials/LordZ_Body.mat": _mat(g["shader"], g["tex_body"], 0.5), ROOT + "Materials/LordZ_Body.mat.meta": meta("body"),
            ROOT + "Materials/LordZ_Gold.mat": _mat(g["shader"], g["tex_gold"], 0.8), ROOT + "Materials/LordZ_Gold.mat.meta": meta("gold"),
            ROOT + "Shaders/S.shader": "shader", ROOT + "Shaders/S.shader.meta": meta("shader"),
            ROOT + "Textures/body.png": "body pixels", ROOT + "Textures/body.png.meta": meta("tex_body"), ROOT + "Textures/gold.png": "gold pixels", ROOT + "Textures/gold.png.meta": meta("tex_gold"),
            ROOT + "Fx/FX.controller": _fill(controller, g), ROOT + "Fx/FX.controller.meta": meta("ctrl"),
            ROOT + "Fx/On.anim": "--- !u!74 &7400000\nAnimationClip:\n  m_Name: On\n", ROOT + "Fx/On.anim.meta": meta("clip_on"),
            ROOT + "Fx/Off.anim": "--- !u!74 &7400000\nAnimationClip:\n  m_Name: Off\n", ROOT + "Fx/Off.anim.meta": meta("clip_off"),
            ROOT + "Fx/Idle.anim": "--- !u!74 &7400000\nAnimationClip:\n  m_Name: Idle\n", ROOT + "Fx/Idle.anim.meta": meta("clip_idle"),
            ROOT + "Prefabs/A_rt.prefab": _fill(prefab, g),
            "Packages/com.vrchat.avatars/Runtime/Descriptor.cs": "class", "Packages/com.vrchat.avatars/Runtime/Descriptor.cs.meta": meta("desc_script"),
            "Packages/com.vrchat.avatars/Runtime/PhysBone.cs": "class", "Packages/com.vrchat.avatars/Runtime/PhysBone.cs.meta": meta("pb_script"),
            "tpose-skeleton.json": "{}"}


def _project(tmp, name="proj", **kw):
    proj = tmp / name
    for rel, text in _files(**kw).items():
        (proj / rel).parent.mkdir(parents=True, exist_ok=True)
        (proj / rel).write_text(text, encoding="utf-8")
    return proj


def _classes(tmp, name, **kw):
    return CC.assembly_identity(_project(tmp, name, **kw))["classes"]


def _changed(tmp, name, **kw):
    base = _classes(tmp, "base")
    now = _classes(tmp, name, **kw)
    return sorted(k for k in set(base) | set(now) if base.get(k) != now.get(k))


def _renumber(text, offset):
    """The same asset as another build writes it: every file-local id replaced (anchors and the references to them), documents in another order."""
    ids = re.findall(r"^--- !u!\d+ &(-?\d+)", text, flags=re.M)
    new = {i: str(900000 + offset + n * 7) for n, i in enumerate(ids) if i not in ("2100000", "7400000", "9100000")}
    head, *docs = re.split(r"(?m)^(?=--- !u!)", text)
    out = []
    for d in docs:
        d = re.sub(r"^(--- !u!\d+ &)(-?\d+)", lambda m: m.group(1) + new.get(m.group(2), m.group(2)), d)
        d = re.sub(r"\{fileID: (-?\d+)\}", lambda m: "{fileID: %s}" % new.get(m.group(1), m.group(1)), d)
        out.append(d)
    return head + "".join(reversed(out))


# --------------------------------------------------------------------------- the harmless difference
def test_renumbered_ids_reordered_documents_and_regenerated_guids_are_the_same_configuration(tmp_path):
    base = CC.assembly_identity(_project(tmp_path, "base"))
    g2 = {k: ("%x" % (n + 1)) * 32 for n, k in enumerate(sorted(G))}                                          # every guid regenerated, the paths unchanged
    other = CC.assembly_identity(_project(tmp_path, "other", g=g2, prefab=_renumber(PREFAB, 11), controller=_renumber(CONTROLLER, 500)))
    assert other["assembly_sha256"] != base["assembly_sha256"]                                                # provenance: another build
    assert other["classes"] == base["classes"]                                                                 # the same configuration, class by class
    assert not any(str(v).startswith(CC.UNRESOLVED) for v in base["classes"].values())
    assert set(base["classes"]) == {"model", "fx_controller", "descriptor", "physbones", "renderers", "material:lordzbody", "material:lordzgold"}


# --------------------------------------------------------------------------- references are relationships
def test_a_root_bone_pointed_at_another_transform_is_a_different_renderer_configuration(tmp_path):
    assert _changed(tmp_path, "root", prefab=PREFAB.replace("m_RootBone: {fileID: 1582}", "m_RootBone: {fileID: 3421}")) == ["renderers"]


def test_a_physbone_rooted_on_another_transform_is_a_different_physbone_configuration(tmp_path):
    assert _changed(tmp_path, "pb", prefab=PREFAB.replace("rootTransform: {fileID: 1582}", "rootTransform: {fileID: 3421}")) == ["physbones"]


def test_swapped_bone_order_is_a_different_renderer_configuration(tmp_path):
    swapped = PREFAB.replace("  m_Bones:\n  - {fileID: 1582}\n  - {fileID: 3421}", "  m_Bones:\n  - {fileID: 3421}\n  - {fileID: 1582}")
    assert swapped != PREFAB and _changed(tmp_path, "bones", prefab=swapped) == ["renderers"]


def test_swapped_material_slots_are_a_different_renderer_configuration(tmp_path):
    override = PREFAB.replace("objectReference: {fileID: 2100000, guid: BODY, type: 2}", "objectReference: {fileID: 2100000, guid: TMP, type: 2}") \
        .replace("objectReference: {fileID: 2100000, guid: GOLD, type: 2}", "objectReference: {fileID: 2100000, guid: BODY, type: 2}").replace("guid: TMP,", "guid: GOLD,")
    assert override != PREFAB and _changed(tmp_path, "slots-override", prefab=override) == ["renderers"]     # the prefab's overrides of the model's slots
    direct = PREFAB.replace("  m_Materials:\n  - {fileID: 2100000, guid: BODY, type: 2}\n  - {fileID: 2100000, guid: GOLD, type: 2}", "  m_Materials:\n  - {fileID: 2100000, guid: GOLD, type: 2}\n  - {fileID: 2100000, guid: BODY, type: 2}")
    assert direct != PREFAB and _changed(tmp_path, "slots-direct", prefab=direct) == ["renderers"]            # a renderer's own material list


def test_a_changed_setting_stays_in_its_own_class(tmp_path):
    assert _changed(tmp_path, "grab", prefab=PREFAB.replace("allowGrabbing: 1", "allowGrabbing: 0")) == ["physbones"]
    assert _changed(tmp_path, "viseme", prefab=PREFAB.replace("VisemeSkinnedMesh: {fileID: 6099}", "VisemeSkinnedMesh: {fileID: 6100}")) == ["descriptor"]


def test_an_added_component_of_an_unknown_kind_reaches_every_part(tmp_path):
    more = PREFAB.replace("      addedObject: {fileID: 6100}\n", "      addedObject: {fileID: 6100}\n    - targetCorrespondingSourceObject: {fileID: 9191, guid: FBX, type: 3}\n      insertIndex: -1\n      addedObject: {fileID: 6200}\n") \
        + "--- !u!114 &6200\nMonoBehaviour:\n  m_GameObject: {fileID: 4279}\n  m_Script: {fileID: 11500000, guid: PB, type: 3}\n  constraintWeight: 1\n"
    assert _changed(tmp_path, "added", prefab=more) == ["renderers"]                                          # every part declares `renderers`: the prefab instance and everything that is not the descriptor or a PhysBone


# --------------------------------------------------------------------------- controller wiring
def test_a_transition_sent_to_another_state_is_a_different_controller(tmp_path):
    rewired = CONTROLLER.replace("  - m_ConditionEvent: Toggle_cuffs_off\n  m_DstState: {fileID: 8002}", "  - m_ConditionEvent: Toggle_cuffs_off\n  m_DstState: {fileID: 8001}")
    assert rewired != CONTROLLER and _changed(tmp_path, "transition", controller=rewired) == ["fx_controller"]


def test_two_layers_exchanging_their_state_machines_is_a_different_controller(tmp_path):
    swapped = CONTROLLER.replace("    m_Name: Cuffs\n    m_StateMachine: {fileID: 7001}", "    m_Name: Cuffs\n    m_StateMachine: {fileID: 7002}").replace("    m_Name: Collar\n    m_StateMachine: {fileID: 7002}", "    m_Name: Collar\n    m_StateMachine: {fileID: 7001}")
    assert swapped != CONTROLLER and _changed(tmp_path, "layers", controller=swapped) == ["fx_controller"]


def test_a_toggle_state_playing_another_clip_is_a_different_controller(tmp_path):
    a = CONTROLLER.replace("  m_Name: On\n  m_Transitions:\n  - {fileID: 6001}\n  m_Motion: {fileID: 7400000, guid: CLIP_ON, type: 2}", "  m_Name: On\n  m_Transitions:\n  - {fileID: 6001}\n  m_Motion: {fileID: 7400000, guid: CLIP_IDLE, type: 2}") \
        .replace("  m_Name: On\n  m_Transitions:\n  - {fileID: 6002}\n  m_Motion: {fileID: 7400000, guid: CLIP_IDLE, type: 2}", "  m_Name: On\n  m_Transitions:\n  - {fileID: 6002}\n  m_Motion: {fileID: 7400000, guid: CLIP_ON, type: 2}")
    assert a != CONTROLLER and _changed(tmp_path, "clips", controller=a) == ["fx_controller"]                 # the same set of lines; which state plays which clip is exchanged
    b = CONTROLLER.replace("  - m_Name: Toggle_cuffs_off\n  - m_Name: Toggle_collar_off", "  - m_Name: Toggle_collar_off\n  - m_Name: Toggle_cuffs_off")
    assert _changed(tmp_path, "params", controller=b) == ["fx_controller"]                                    # parameter order is the order VRChat syncs


# --------------------------------------------------------------------------- what cannot be resolved is never "the same"
def test_a_material_whose_texture_is_not_in_the_project_is_unresolved(tmp_path):
    proj = _project(tmp_path, "missing")
    (proj / (ROOT + "Textures/gold.png")).unlink()
    (proj / (ROOT + "Textures/gold.png.meta")).unlink()
    c = CC.assembly_identity(proj)["classes"]
    assert c["material:lordzgold"].startswith(CC.UNRESOLVED) and not c["material:lordzbody"].startswith(CC.UNRESOLVED)
    assert c["renderers"].startswith(CC.UNRESOLVED) is False                                                  # the renderer still names the material asset, which exists


def test_a_reference_to_a_document_that_is_not_in_the_file_is_unresolved(tmp_path):
    c = _classes(tmp_path, "dangling", controller=CONTROLLER.replace("m_DstState: {fileID: 8004}", "m_DstState: {fileID: 8999}"))
    assert c["fx_controller"].startswith(CC.UNRESOLVED)
    p = _classes(tmp_path, "dangling-p", prefab=PREFAB.replace("rootTransform: {fileID: 1582}", "rootTransform: {fileID: 1}"))
    assert p["physbones"].startswith(CC.UNRESOLVED)


def test_a_script_that_is_in_no_package_is_unresolved(tmp_path):
    proj = _project(tmp_path, "noscript")
    (proj / "Packages/com.vrchat.avatars/Runtime/PhysBone.cs.meta").unlink()
    assert CC.assembly_identity(proj)["classes"]["physbones"].startswith(CC.UNRESOLVED)


def test_documents_that_cannot_be_told_apart_are_unresolved_not_guessed(tmp_path):
    twins = CONTROLLER + "--- !u!114 &5001\nMonoBehaviour:\n  m_Name: orphan\n--- !u!114 &5002\nMonoBehaviour:\n  m_Name: orphan\n"
    assert _classes(tmp_path, "twins", controller=twins)["fx_controller"].startswith(CC.UNRESOLVED)


def test_an_unresolved_class_never_equals_itself_and_a_missing_class_refuses(tmp_path):
    from factory.avatar import coverage as CV
    conf = {"class_identity_version": CC.CLASS_IDENTITY_VERSION, "classes": {"model": "m", "renderers": CC.UNRESOLVED + ": x", "material:skin": "s"}}
    rec = {"class_identity_version": CC.CLASS_IDENTITY_VERSION, "classes": {"model": "m", "renderers": CC.UNRESOLVED + ": x", "material:skin": "s"}}
    assert CV.class_problems(rec, conf, ["model", "renderers"]) == ["required Unity dependency could not be resolved: renderers"]
    assert CV.class_problems(rec, conf, ["model", "physbones"]) == ["required Unity dependency missing: physbones (not in the recorded binding, not in the current assembly)"]
    assert CV.class_problems({**rec, "classes": {"model": "m"}}, conf, ["model", "material:skin"]) == ["required Unity dependency missing: material:skin (not in the recorded binding)"]
    assert CV.class_problems(rec, conf, ["model", "material:skin"]) == []
    assert CV.class_problems(rec, {**conf, "classes": {**conf["classes"], "material:skin": "s2"}}, ["material:skin"]) == ["Unity dependency changed since the evidence was taken: material:skin"]


def test_the_override_list_is_compared_as_whole_entries_and_only_that_list(tmp_path):
    """Unity writes a prefab instance's overrides grouped by generated id, so their order differs between builds (seen on the real z4c and z4d).  An entry is self-contained, so whole entries are compared
    as a set: the same entries in another order are the same configuration, an exchanged slot is not (test above), and the same property overridden twice has no comparable meaning."""
    i0, i1, i2 = PREFAB.index("    - target:"), PREFAB.index("    - target:", PREFAB.index("    - target:") + 1), PREFAB.index("    m_RemovedComponents")
    a, b = PREFAB[i0:i1], PREFAB[i1:i2]
    assert "data[0]" in a and "data[1]" in b
    assert _changed(tmp_path, "reordered", prefab=PREFAB.replace(a + b, b + a)) == []
    twice = _classes(tmp_path, "twice", prefab=PREFAB.replace(a + b, a + b + a.replace("guid: BODY", "guid: GOLD")))
    assert twice["renderers"].startswith(CC.UNRESOLVED)
    added = "    - targetCorrespondingSourceObject: {fileID: 9191, guid: FBX, type: 3}\n      insertIndex: -1\n      addedObject: {fileID: 7845}\n"
    other = "    - targetCorrespondingSourceObject: {fileID: 8711, guid: FBX, type: 3}\n      insertIndex: -1\n      addedObject: {fileID: 5238}\n"
    assert _changed(tmp_path, "added-order", prefab=PREFAB.replace(added + other, other + added)) == ["renderers"]      # the added-component list keeps its written order
