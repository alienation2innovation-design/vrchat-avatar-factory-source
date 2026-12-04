// Avatar-agnostic: turn every `Toggle_<id>_off` blend shape found on the prefab's skinned meshes into a VRChat menu toggle (expression parameter + menu control + FX layer), on a COPY of the prefab.
//
//   Unity.exe -projectPath P -batchmode -executeMethod AFToggles.Build -afPrefab Assets/.../X.prefab -afOutPrefab Assets/.../X_Toggles.prefab -afToggleDir Assets/.../Toggles -afReport DIR/toggles.json
//
// Per toggle: a bool parameter `Toggle_<id>` (default ON, saved), an FX layer with an On state (shape weight 0) and an Off state (weight 100) switched by that parameter, a menu Toggle control.
// Verification (editor side): every Off/On clip is SAMPLED on a fresh instance and the blend-shape weight read back, so a mistyped path or property name fails here and not in the client.
// -afHideSlot id[,id] (2026-11-26): for these toggles the Off clip ALSO swaps the piece's own material slot to a material that draws nothing, and the On clip restores it.
//   Why: the Off shape collapses each vertex to the joint of its dominant bone; vertices with blended weights are dragged off that joint when the limb bends and the
//   "hidden" cloth reappears (Lord Z trousers: 1,373 cm2 of hidden triangle area at rest, 3,700 to 4,560 in crouch and sit).  A material that draws nothing does not
//   depend on the pose.  Refused unless the piece is EXACTLY one submesh (every triangle of that slot is the piece's, and the piece has no triangle elsewhere).
//   The hidden material is Unity's Standard shader in Cutout mode with alpha 0: every fragment is clipped, shadows included.  PC only: VRChat's mobile shaders have
//   no cutout, so an Android build needs another mechanism.
// What this does NOT prove: VRChat's runtime evaluation of the controller, the menu in the game UI, network sync.  Those stay unverified until tested in the client.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;
using VRC.SDK3.Avatars.Components;
using VRC.SDK3.Avatars.ScriptableObjects;

public static class AFToggles
{
    static string Arg(string name, string def)
    {
        var a = Environment.GetCommandLineArgs();
        for (int i = 0; i < a.Length - 1; i++) if (a[i] == name) return a[i + 1];
        return def;
    }

    static string PathOf(Transform t, Transform root)
    {
        var parts = new List<string>();
        for (var c = t; c != null && c != root; c = c.parent) parts.Add(c.name);
        parts.Reverse();
        return string.Join("/", parts);
    }

    public static void Build()
    {
        int code = 0; var rep = new List<string>();
        try { Inner(rep); } catch (Exception e) { rep.Add("ERROR " + e); code = 1; }
        File.WriteAllLines(Arg("-afReport", "toggles.txt"), rep);
        EditorApplication.Exit(code);
    }

    static void Inner(List<string> rep)
    {
        var src = Arg("-afPrefab", "Assets/LordZ/Prefabs/LordZ_Ship.prefab");
        var dstPrefab = Arg("-afOutPrefab", "Assets/LordZ/Prefabs/LordZ_Ship_Toggles.prefab");
        var dir = Arg("-afToggleDir", "Assets/LordZ/Toggles");
        Directory.CreateDirectory(dir);
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(src);
        var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        var desc = go.GetComponent<VRCAvatarDescriptor>();
        if (desc == null) throw new Exception("no VRCAvatarDescriptor");
        var toggles = new List<(string id, SkinnedMeshRenderer smr, string shape)>();
        foreach (var s in go.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            for (int i = 0; i < s.sharedMesh.blendShapeCount; i++)
            {
                var n = s.sharedMesh.GetBlendShapeName(i);
                if (n.StartsWith("Toggle_") && n.EndsWith("_off")) toggles.Add((n.Substring(7, n.Length - 11), s, n));
            }
        rep.Add("toggles found: " + string.Join(", ", toggles.Select(t => t.id)));
        var hideIds = Arg("-afHideSlot", "").Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
        var hideOf = new Dictionary<string, (int slot, Material shown, Material hidden)>();
        foreach (var hid in hideIds)
        {
            if (!toggles.Any(t => t.id == hid)) throw new Exception("-afHideSlot names " + hid + " but there is no Toggle_" + hid + "_off");
            var t = toggles.First(x => x.id == hid);
            var mesh = t.smr.sharedMesh; int n = mesh.vertexCount;
            var dv = new Vector3[n]; mesh.GetBlendShapeFrameVertices(mesh.GetBlendShapeIndex(t.shape), 0, dv, null, null);
            var piece = new bool[n]; for (int i = 0; i < n; i++) piece[i] = dv[i].sqrMagnitude > 1e-14f;
            int slot = -1; var facts = new List<string>();
            for (int sm = 0; sm < mesh.subMeshCount; sm++)
            {
                var tr = mesh.GetTriangles(sm); int all = 0, some = 0;
                for (int k = 0; k < tr.Length; k += 3) { int c = (piece[tr[k]] ? 1 : 0) + (piece[tr[k + 1]] ? 1 : 0) + (piece[tr[k + 2]] ? 1 : 0); if (c == 3) all++; else if (c > 0) some++; }
                facts.Add("slot " + sm + ": " + all + " of " + (tr.Length / 3) + " triangles wholly the piece, " + some + " partly");
                if (all == tr.Length / 3 && all > 0) { if (slot >= 0) throw new Exception("-afHideSlot " + hid + ": two slots are wholly the piece (" + string.Join("; ", facts) + ")"); slot = sm; }
                else if (all > 0 || some > 0) throw new Exception("-afHideSlot " + hid + ": the piece shares a material slot with other geometry (" + string.Join("; ", facts) + "); hiding the slot would hide that too");
            }
            if (slot < 0) throw new Exception("-afHideSlot " + hid + ": no slot is the piece (" + string.Join("; ", facts) + ")");
            var mats = t.smr.sharedMaterials;
            if (slot >= mats.Length || mats[slot] == null) throw new Exception("-afHideSlot " + hid + ": slot " + slot + " has no material");
            var hm = new Material(Shader.Find("Standard")) { name = "Hidden_" + hid };
            hm.SetFloat("_Mode", 1f); hm.SetOverrideTag("RenderType", "TransparentCutout"); hm.EnableKeyword("_ALPHATEST_ON"); hm.DisableKeyword("_ALPHABLEND_ON"); hm.DisableKeyword("_ALPHAPREMULTIPLY_ON");
            hm.SetInt("_SrcBlend", (int)UnityEngine.Rendering.BlendMode.One); hm.SetInt("_DstBlend", (int)UnityEngine.Rendering.BlendMode.Zero); hm.SetInt("_ZWrite", 1);
            hm.renderQueue = (int)UnityEngine.Rendering.RenderQueue.AlphaTest; hm.SetColor("_Color", new Color(0f, 0f, 0f, 0f)); hm.SetFloat("_Cutoff", 0.5f);
            AssetDatabase.DeleteAsset(dir + "/Hidden_" + hid + ".mat"); AssetDatabase.CreateAsset(hm, dir + "/Hidden_" + hid + ".mat");
            hideOf[hid] = (slot, mats[slot], hm);
            rep.Add("hide slot " + hid + ": slot " + slot + " (" + mats[slot].name + ") is exactly the piece; " + string.Join("; ", facts));
        }
        var underOf = new List<(string id, string path)>();
        if (toggles.Count == 0) throw new Exception("no Toggle_*_off blend shapes");

        var ctrlPath = dir + "/FX_Toggles.controller";
        AssetDatabase.DeleteAsset(ctrlPath);
        var ctrl = AnimatorController.CreateAnimatorControllerAtPath(ctrlPath);
        var pars = ScriptableObject.CreateInstance<VRCExpressionParameters>();
        var plist = new List<VRCExpressionParameters.Parameter>();
        var menu = ScriptableObject.CreateInstance<VRCExpressionsMenu>();
        foreach (var t in toggles)
        {
            string pname = "Toggle_" + t.id;
            ctrl.AddParameter(pname, AnimatorControllerParameterType.Bool);
            var ps = ctrl.parameters; ps[ps.Length - 1].defaultBool = true; ctrl.parameters = ps;
            string bind = PathOf(t.smr.transform, go.transform);
            // 2026-11-21: `Under_<id>_on` on any renderer (the exporter's concealed-skin key) follows the SAME parameter, inverted: 100 while the piece is worn, 0 when it is off.
            // The saved prefab holds it at 100 (the toggle's default is ON), so an Editor capture with no animator running shows what the client shows by default.
            var under = go.GetComponentsInChildren<SkinnedMeshRenderer>(true).Where(s => s.sharedMesh != null && s.sharedMesh.GetBlendShapeIndex("Under_" + t.id + "_on") >= 0).ToList();
            foreach (var u in under) { u.SetBlendShapeWeight(u.sharedMesh.GetBlendShapeIndex("Under_" + t.id + "_on"), 100f); EditorUtility.SetDirty(u); underOf.Add((t.id, PathOf(u.transform, go.transform))); }
            AnimationClip Clip(string tag, float w)
            {
                var c = new AnimationClip { name = pname + "_" + tag };
                AnimationUtility.SetEditorCurve(c, EditorCurveBinding.FloatCurve(bind, typeof(SkinnedMeshRenderer), "blendShape." + t.shape), AnimationCurve.Constant(0, 0.0167f, w));
                foreach (var u in under)
                    AnimationUtility.SetEditorCurve(c, EditorCurveBinding.FloatCurve(PathOf(u.transform, go.transform), typeof(SkinnedMeshRenderer), "blendShape.Under_" + t.id + "_on"), AnimationCurve.Constant(0, 0.0167f, 100f - w));
                if (hideOf.ContainsKey(t.id))
                {
                    var h = hideOf[t.id]; UnityEngine.Object m = w > 50f ? (UnityEngine.Object)h.hidden : h.shown;
                    AnimationUtility.SetObjectReferenceCurve(c, EditorCurveBinding.PPtrCurve(bind, typeof(SkinnedMeshRenderer), "m_Materials.Array.data[" + h.slot + "]"),
                        new[] { new ObjectReferenceKeyframe { time = 0f, value = m }, new ObjectReferenceKeyframe { time = 0.0167f, value = m } });
                }
                AssetDatabase.CreateAsset(c, dir + "/" + c.name + ".anim");
                return c;
            }
            var on = Clip("On", 0f); var off = Clip("Off", 100f);
            var layer = new AnimatorControllerLayer { name = pname, defaultWeight = 1f, stateMachine = new AnimatorStateMachine { name = pname, hideFlags = HideFlags.HideInHierarchy } };
            AssetDatabase.AddObjectToAsset(layer.stateMachine, ctrlPath);
            var sOn = layer.stateMachine.AddState("On"); sOn.motion = on; sOn.writeDefaultValues = true;
            var sOff = layer.stateMachine.AddState("Off"); sOff.motion = off; sOff.writeDefaultValues = true;
            layer.stateMachine.defaultState = sOn;
            var t1 = sOn.AddTransition(sOff); t1.hasExitTime = false; t1.duration = 0; t1.AddCondition(AnimatorConditionMode.IfNot, 0, pname);
            var t2 = sOff.AddTransition(sOn); t2.hasExitTime = false; t2.duration = 0; t2.AddCondition(AnimatorConditionMode.If, 0, pname);
            ctrl.AddLayer(layer);
            plist.Add(new VRCExpressionParameters.Parameter { name = pname, valueType = VRCExpressionParameters.ValueType.Bool, defaultValue = 1f, saved = true, networkSynced = true });
            menu.controls.Add(new VRCExpressionsMenu.Control { name = t.id.Replace('_', ' '), type = VRCExpressionsMenu.Control.ControlType.Toggle, parameter = new VRCExpressionsMenu.Control.Parameter { name = pname }, value = 1f });
        }
        pars.parameters = plist.ToArray();
        AssetDatabase.DeleteAsset(dir + "/Parameters.asset"); AssetDatabase.CreateAsset(pars, dir + "/Parameters.asset");
        AssetDatabase.DeleteAsset(dir + "/Menu.asset"); AssetDatabase.CreateAsset(menu, dir + "/Menu.asset");
        AssetDatabase.SaveAssets();

        desc.customExpressions = true; desc.expressionParameters = pars; desc.expressionsMenu = menu;
        desc.customizeAnimationLayers = true;
        var layers = new VRCAvatarDescriptor.CustomAnimLayer[5];
        var types = new[] { VRCAvatarDescriptor.AnimLayerType.Base, VRCAvatarDescriptor.AnimLayerType.Additive, VRCAvatarDescriptor.AnimLayerType.Gesture, VRCAvatarDescriptor.AnimLayerType.Action, VRCAvatarDescriptor.AnimLayerType.FX };
        for (int i = 0; i < 5; i++) layers[i] = new VRCAvatarDescriptor.CustomAnimLayer { type = types[i], isDefault = types[i] != VRCAvatarDescriptor.AnimLayerType.FX, animatorController = types[i] == VRCAvatarDescriptor.AnimLayerType.FX ? ctrl : null };
        desc.baseAnimationLayers = layers;
        EditorUtility.SetDirty(desc);

        // verification: sample every clip on a fresh instance and read the weight back
        var probe = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        foreach (var t in toggles)
        {
            var smr = probe.GetComponentsInChildren<SkinnedMeshRenderer>(true).First(s => PathOf(s.transform, probe.transform) == PathOf(t.smr.transform, go.transform));
            int idx = smr.sharedMesh.GetBlendShapeIndex(t.shape);
            foreach (var tag in new[] { "Off", "On" })
            {
                var clip = AssetDatabase.LoadAssetAtPath<AnimationClip>(dir + "/Toggle_" + t.id + "_" + tag + ".anim");
                smr.SetBlendShapeWeight(idx, 50f);
                clip.SampleAnimation(probe, 0.0f);
                rep.Add("verify " + t.id + " " + tag + ": weight " + smr.GetBlendShapeWeight(idx) + " (expected " + (tag == "Off" ? 100 : 0) + ")");
            }
        }
        foreach (var u in underOf)
        {
            var smr = probe.GetComponentsInChildren<SkinnedMeshRenderer>(true).First(s => PathOf(s.transform, probe.transform) == u.path);
            int idx = smr.sharedMesh.GetBlendShapeIndex("Under_" + u.id + "_on");
            foreach (var tag in new[] { "Off", "On" })
            {
                var clip = AssetDatabase.LoadAssetAtPath<AnimationClip>(dir + "/Toggle_" + u.id + "_" + tag + ".anim");
                smr.SetBlendShapeWeight(idx, 50f);
                clip.SampleAnimation(probe, 0.0f);
                float got = smr.GetBlendShapeWeight(idx), want = tag == "Off" ? 0f : 100f;
                rep.Add("verify under " + u.id + " " + tag + " on " + u.path + ": weight " + got + " (expected " + want + ")");
                if (Mathf.Abs(got - want) > 0.01f) throw new Exception("the concealed-skin key Under_" + u.id + "_on does not follow its toggle");
            }
        }
        foreach (var kv in hideOf)
        {
            var t = toggles.First(x => x.id == kv.Key);
            var smr = probe.GetComponentsInChildren<SkinnedMeshRenderer>(true).First(s => PathOf(s.transform, probe.transform) == PathOf(t.smr.transform, go.transform));
            var before = smr.sharedMaterials;
            foreach (var tag in new[] { "Off", "On" })
            {
                var clip = AssetDatabase.LoadAssetAtPath<AnimationClip>(dir + "/Toggle_" + kv.Key + "_" + tag + ".anim");
                clip.SampleAnimation(probe, 0.0f);
                var now = smr.sharedMaterials; var want = tag == "Off" ? kv.Value.hidden : kv.Value.shown;
                rep.Add("verify hide " + kv.Key + " " + tag + ": slot " + kv.Value.slot + " material " + (now[kv.Value.slot] != null ? now[kv.Value.slot].name : "null") + " (expected " + want.name + ")");
                if (now[kv.Value.slot] != want) throw new Exception("the material of slot " + kv.Value.slot + " does not follow Toggle_" + kv.Key + " (" + tag + ")");
                for (int i = 0; i < now.Length; i++) if (i != kv.Value.slot && now[i] != before[i]) throw new Exception("Toggle_" + kv.Key + " " + tag + " changed the material of another slot (" + i + ")");
            }
        }
        UnityEngine.Object.DestroyImmediate(probe);
        rep.Add("layers: " + ctrl.layers.Length + "; parameters: " + ctrl.parameters.Length + "; menu controls: " + menu.controls.Count + "; descriptor FX bound: " + (desc.baseAnimationLayers[4].animatorController == ctrl));
        PrefabUtility.SaveAsPrefabAsset(go, dstPrefab);
        rep.Add("saved " + dstPrefab);
        UnityEngine.Object.DestroyImmediate(go);
    }
}
