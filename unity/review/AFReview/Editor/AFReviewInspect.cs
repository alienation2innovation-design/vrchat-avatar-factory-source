// AF Review -- headless inspection: renderer/material/blendshape inventory of the ASSEMBLED prefab (read-only)
// and extraction of the VRChat SDK's own hand-gesture muscle values into Assets/AFReview/Data/gestures.json.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

namespace AFReview
{
    [Serializable] public class TexRow { public string property; public string path; public string guid; public string sha256; }
    [Serializable] public class MatRow { public string name; public string path; public string shader; public List<TexRow> textures = new List<TexRow>(); }
    [Serializable] public class BsRow { public string name; public float weight; }
    [Serializable] public class SmrRow
    {
        public string name; public string path; public string mesh; public int vertices; public int triangles; public int bones;
        public string rootBone; public bool enabled; public string quality; public List<MatRow> materials = new List<MatRow>();
        public int blendshape_count; public List<BsRow> blendshapes = new List<BsRow>(); public bool updateWhenOffscreen;
    }
    [Serializable] public class InspectReport
    {
        public string prefab; public string prefab_sha256; public string fbx; public string fbx_sha256;
        public bool animator; public string animator_controller; public bool animator_is_human; public string animator_avatar;
        public List<string> components_on_root = new List<string>();
        public List<SmrRow> renderers = new List<SmrRow>();
    }

    public static class Inspect
    {
        // both come from the ONE bound identity json the scene builder reads (-afReviewIdentity); nothing here is independently configurable
        public static string PrefabPath { get { return Builder.PrefabPath; } }
        public static string FbxPath { get { return Builder.Config.imported_fbx; } }
        const string AnimDir = "Packages/com.vrchat.avatars/Samples/AV3 Demo Assets/Animation/";

        public static string Sha(string assetPath)
        {
            var full = Path.GetFullPath(assetPath);
            if (!File.Exists(full)) return null;
            using (var s = File.OpenRead(full)) using (var h = SHA256.Create())
                return BitConverter.ToString(h.ComputeHash(s)).Replace("-", "").ToLowerInvariant();
        }
        static string Arg(string name)
        {
            var a = Environment.GetCommandLineArgs();
            for (int i = 0; i < a.Length - 1; i++) if (a[i] == name) return a[i + 1];
            return null;
        }
        static string PathOf(Transform t, Transform root)
        {
            var p = new List<string>();
            for (var x = t; x != null && x != root; x = x.parent) p.Add(x.name);
            p.Reverse(); return string.Join("/", p);
        }
        static string MuscleProp(string n)
        {
            var m = Regex.Match(n, @"^(Left|Right) (Thumb|Index|Middle|Ring|Little) (\d) Stretched$");
            if (m.Success) return m.Groups[1].Value + "Hand." + m.Groups[2].Value + "." + m.Groups[3].Value + " Stretched";
            m = Regex.Match(n, @"^(Left|Right) (Thumb|Index|Middle|Ring|Little) Spread$");
            if (m.Success) return m.Groups[1].Value + "Hand." + m.Groups[2].Value + ".Spread";
            return n;
        }

        public static void Run()
        {
            int code = 0;
            var outDir = Arg("-afReviewOut") ?? "AFReviewOut";
            try
            {
                Directory.CreateDirectory(outDir);
                var rep = new InspectReport { prefab = PrefabPath, prefab_sha256 = Sha(PrefabPath), fbx = FbxPath, fbx_sha256 = Sha(FbxPath) };
                var go = AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath);
                var an = go.GetComponent<Animator>();
                rep.animator = an != null;
                if (an != null)
                {
                    rep.animator_controller = an.runtimeAnimatorController == null ? null : AssetDatabase.GetAssetPath(an.runtimeAnimatorController);
                    rep.animator_is_human = an.avatar != null && an.avatar.isHuman;
                    rep.animator_avatar = an.avatar == null ? null : AssetDatabase.GetAssetPath(an.avatar);
                }
                foreach (var c in go.GetComponents<Component>()) rep.components_on_root.Add(c == null ? "MISSING" : c.GetType().FullName);
                foreach (var s in go.GetComponentsInChildren<SkinnedMeshRenderer>(true))
                {
                    var r = new SmrRow { name = s.name, path = PathOf(s.transform, go.transform), enabled = s.enabled, quality = s.quality.ToString(), updateWhenOffscreen = s.updateWhenOffscreen };
                    var mesh = s.sharedMesh;
                    if (mesh != null)
                    {
                        r.mesh = AssetDatabase.GetAssetPath(mesh) + "::" + mesh.name; r.vertices = mesh.vertexCount;
                        long idx = 0; for (int k = 0; k < mesh.subMeshCount; k++) idx += mesh.GetIndexCount(k);
                        r.triangles = (int)(idx / 3); r.bones = s.bones.Length; r.blendshape_count = mesh.blendShapeCount;
                        for (int i = 0; i < mesh.blendShapeCount; i++) r.blendshapes.Add(new BsRow { name = mesh.GetBlendShapeName(i), weight = s.GetBlendShapeWeight(i) });
                    }
                    r.rootBone = s.rootBone == null ? null : PathOf(s.rootBone, go.transform);
                    foreach (var m in s.sharedMaterials)
                    {
                        var mr = new MatRow();
                        if (m != null)
                        {
                            mr.name = m.name; mr.path = AssetDatabase.GetAssetPath(m); mr.shader = m.shader == null ? null : m.shader.name;
                            foreach (var pn in m.GetTexturePropertyNames())
                            {
                                var t = m.GetTexture(pn); if (t == null) continue;
                                var tp = AssetDatabase.GetAssetPath(t);
                                mr.textures.Add(new TexRow { property = pn, path = tp, guid = AssetDatabase.AssetPathToGUID(tp), sha256 = Sha(tp) });
                            }
                        }
                        r.materials.Add(mr);
                    }
                    rep.renderers.Add(r);
                }
                File.WriteAllText(Path.Combine(outDir, "inspect.json"), JsonUtility.ToJson(rep, true) + "\n", new UTF8Encoding(false));

                // ---- SDK gestures ----
                var propToName = new Dictionary<string, string>();
                for (int i = 0; i < HumanTrait.MuscleCount; i++) propToName[MuscleProp(HumanTrait.MuscleName[i])] = HumanTrait.MuscleName[i];
                var ctrlPath = AnimDir + "Controllers/vrc_AvatarV3HandsLayer.controller";
                var ctrl = AssetDatabase.LoadAssetAtPath<AnimatorController>(ctrlPath);
                var gt = new GestureTable { source = "VRChat SDK AV3 Demo Assets hands layer, single-frame clips evaluated at t=0", controller = ctrlPath, controller_sha256 = Sha(ctrlPath) };
                string[] gn = { "Neutral", "Fist", "HandOpen", "FingerPoint", "Victory", "RockNRoll", "HandGun", "ThumbsUp" };
                foreach (var layer in ctrl.layers)
                {
                    string side = layer.name == "Left Hand" ? "Left" : layer.name == "Right Hand" ? "Right" : null;
                    if (side == null) continue;
                    foreach (var t in layer.stateMachine.anyStateTransitions)
                        foreach (var c in t.conditions)
                            if (c.parameter == "Gesture" + side && c.mode == AnimatorConditionMode.Equals && t.destinationState != null)
                            {
                                int id = (int)c.threshold;
                                var ge = new GestureEntry { id = id, name = id >= 0 && id < gn.Length ? gn[id] : "G" + id, side = side, state = t.destinationState.name };
                                var clip = t.destinationState.motion as AnimationClip;
                                if (clip == null) { ge.state += " (motion is not a plain clip)"; }
                                else foreach (var b in AnimationUtility.GetCurveBindings(clip))
                                    {
                                        string mn;
                                        if (b.type != typeof(Animator) || !propToName.TryGetValue(b.propertyName, out mn)) continue;
                                        if (!b.propertyName.StartsWith(side + "Hand.")) continue;
                                        ge.muscles.Add(new MV { muscle = mn, value = AnimationUtility.GetEditorCurve(clip, b).Evaluate(0f) });
                                    }
                                gt.gestures.Add(ge);
                            }
                }
                var tp2 = AnimDir + "ProxyAnim/proxy_tpose.anim"; var tclip = AssetDatabase.LoadAssetAtPath<AnimationClip>(tp2);
                gt.tpose_clip = tp2; gt.tpose_sha256 = Sha(tp2);
                foreach (var b in AnimationUtility.GetCurveBindings(tclip))
                {
                    string mn; if (b.type != typeof(Animator) || !propToName.TryGetValue(b.propertyName, out mn)) continue;
                    if (Regex.IsMatch(mn, @"^(Left|Right) (Arm|Forearm|Shoulder|Hand|Upper Leg|Lower Leg|Foot|Toes)|^(Spine|Chest|UpperChest|Neck|Head) "))
                        gt.tpose.Add(new MV { muscle = mn, value = AnimationUtility.GetEditorCurve(tclip, b).Evaluate(0f) });
                }
                gt.gestures = gt.gestures.OrderBy(g => g.id).ThenBy(g => g.side).ToList();
                var json = JsonUtility.ToJson(gt, true) + "\n";
                File.WriteAllText(Path.Combine(outDir, "gestures.json"), json, new UTF8Encoding(false));
                var dst = "Assets/AFReview/Data/gestures.json";
                Directory.CreateDirectory("Assets/AFReview/Data");
                File.WriteAllText(dst, json, new UTF8Encoding(false));
                AssetDatabase.ImportAsset(dst);
            }
            catch (Exception e) { code = 3; File.WriteAllText(Path.Combine(outDir, "inspect_error.txt"), e.ToString()); }
            EditorApplication.Exit(code);
        }
    }
}
