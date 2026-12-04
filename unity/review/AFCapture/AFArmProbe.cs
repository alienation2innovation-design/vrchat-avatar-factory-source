// DIAGNOSTIC, read-only (2026-11-08, arm-fit first pass, docs/handoffs/2026-11-08-arm-fit-first-pass.md): the arms on the exact prefab's ORIGINAL renderers, nothing saved and no asset written.
//  1. The descriptor as the prefab variant chain resolves it: customizeAnimationLayers and every specialAnimationLayers entry (type, isDefault, controller path).  An empty list means the client's own built-in
//     T-Pose / IK-Pose, which the SDK's editor code does not reference; the SDK sample controllers / proxy clips are sampled as a REFERENCE COPY, labelled so, never as the effective runtime pose.
//  2. Arm poses, each from the avatar's rest muscles with only arm (and for the sample clips, their own) muscles changed: the sample T-Pose and IK-Pose clips at t=0; geometric elbow flexion 30/60/90/120 from
//     the sample T-Pose (solved on the plain angle upper->fore / fore->hand, so a name is what was reached); forearm twist and upper-arm twist muscle -1 / +1 at elbow 90 (no pronate / supinate labels: the
//     palm normal says which); wrist down / up at elbow 90; forward and overhead raise from the T-Pose.
//  Each pose writes PoseDump-format bones (tools/phase/arm_fit_report.py reads it), the body and garment skin from an independent linear-blend skinning, and renders from matched cameras with the original
//  renderers and materials.  Editor evidence with a fixed pelvis; not VRChat runtime, tracking or IK.
//   Unity.exe -projectPath P -executeMethod AFArmProbe.Run -afCaptureOut DIR -afPrefab Assets/...prefab -afSampleDir <SDK sample folder> [-afNoImages 1]
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class AFArmProbe
{
    public static void Run()
    {
        var outDir = AFCapture.Arg("-afCaptureOut", "afarmprobe");
        Directory.CreateDirectory(outDir);
        var log = new Dictionary<string, object>();
        log["capture_tools_loaded"] = AFCapture.ToolIdentity();
        log["compiled_tools"] = AFCapture.CompiledTools();
        int code = 0;
        try { AFCapture.RequireCompiled(); Inner(outDir, log); }
        catch (Exception e) { File.WriteAllText(Path.Combine(outDir, "ERROR.txt"), e.ToString()); code = 1; }
        File.WriteAllText(Path.Combine(outDir, "meta.json"), AFCapture.MiniJson(log));
        AFCapture.WriteDone(outDir, code, "DIAGNOSTIC_IN_MEMORY");
        EditorApplication.Exit(code);
    }

    static Vector3[] Lbs(SkinnedMeshRenderer s)
    {
        var mesh = s.sharedMesh; var v = mesh.vertices; var bw = mesh.boneWeights; var bp = mesh.bindposes; var bones = s.bones; var o = new Vector3[v.Length];
        var M = new Matrix4x4[bp.Length]; for (int b = 0; b < bp.Length; b++) M[b] = (bones[b] != null ? bones[b].localToWorldMatrix : Matrix4x4.identity) * bp[b];
        for (int i = 0; i < v.Length; i++) { var w = bw[i]; o[i] = M[w.boneIndex0].MultiplyPoint3x4(v[i]) * w.weight0 + M[w.boneIndex1].MultiplyPoint3x4(v[i]) * w.weight1 + M[w.boneIndex2].MultiplyPoint3x4(v[i]) * w.weight2 + M[w.boneIndex3].MultiplyPoint3x4(v[i]) * w.weight3; }
        return o;
    }

    static void WriteF32(string path, IEnumerable<float> xs) { var a = xs.ToArray(); var b = new byte[a.Length * 4]; Buffer.BlockCopy(a, 0, b, 0, b.Length); File.WriteAllBytes(path, b); }
    static void WriteI32(string path, int[] a) { var b = new byte[a.Length * 4]; Buffer.BlockCopy(a, 0, b, 0, b.Length); File.WriteAllBytes(path, b); }
    static List<object> V3(Vector3 v) { return new List<object> { v.x, v.y, v.z }; }
    static List<object> Q(Quaternion q) { return new List<object> { q.x, q.y, q.z, q.w }; }
    static List<object> Mat(Matrix4x4 m) { var l = new List<object>(); for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) l.Add(m[r, c]); return l; }
    static string Sha(string assetPath)
    {
        var full = Path.Combine(Path.GetDirectoryName(Application.dataPath), assetPath);
        if (!File.Exists(full)) return null;
        using (var h = System.Security.Cryptography.SHA256.Create()) return BitConverter.ToString(h.ComputeHash(File.ReadAllBytes(full))).Replace("-", "").ToLowerInvariant();
    }

    static Dictionary<string, object> Bones(Animator anim)
    {
        var pos = new Dictionary<string, object>(); var rot = new Dictionary<string, object>();
        foreach (HumanBodyBones hb in Enum.GetValues(typeof(HumanBodyBones)))
        {
            if (hb == HumanBodyBones.LastBone) continue; var t = anim.GetBoneTransform(hb); if (t == null) continue;
            pos[hb.ToString()] = V3(t.position); rot[hb.ToString()] = Q(t.rotation);
        }
        return new Dictionary<string, object> { { "bones", pos }, { "rot", rot } };
    }

    static void Inner(string outDir, Dictionary<string, object> log)
    {
        var prefabPath = AFCapture.Arg("-afPrefab", "");
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
        if (prefab == null) throw new Exception("no prefab at " + prefabPath);
        log["prefab"] = prefabPath;

        // 1. the descriptor, read from the prefab asset as its variant chain resolves it
        var desc = prefab.GetComponents<Component>().FirstOrDefault(c => c != null && c.GetType().FullName == "VRC.SDK3.Avatars.Components.VRCAvatarDescriptor");
        var dlog = new Dictionary<string, object>(); log["descriptor"] = dlog;
        if (desc == null) dlog["status"] = "NO_DESCRIPTOR";
        else
        {
            var so = new SerializedObject(desc);
            var cust = so.FindProperty("customizeAnimationLayers"); dlog["customizeAnimationLayers"] = cust != null ? (object)cust.boolValue : null;
            var sp = so.FindProperty("specialAnimationLayers"); var entries = new List<object>();
            if (sp != null && sp.isArray)
                for (int i = 0; i < sp.arraySize; i++)
                {
                    var e = sp.GetArrayElementAtIndex(i); var ctrl = e.FindPropertyRelative("animatorController");
                    var cpath = ctrl != null && ctrl.objectReferenceValue != null ? AssetDatabase.GetAssetPath(ctrl.objectReferenceValue) : null;
                    entries.Add(new Dictionary<string, object> { { "type", e.FindPropertyRelative("type") != null ? e.FindPropertyRelative("type").enumDisplayNames[e.FindPropertyRelative("type").enumValueIndex] : null },
                        { "isDefault", e.FindPropertyRelative("isDefault") != null ? (object)e.FindPropertyRelative("isDefault").boolValue : null }, { "controller", cpath }, { "controller_sha256", cpath != null ? Sha(cpath) : null } });
                }
            dlog["specialAnimationLayers"] = entries;
            dlog["status"] = entries.Count == 0 ? "NO_SPECIAL_LAYERS_DECLARED: the client's built-in T-Pose / IK-Pose apply; not observable in the Editor" : "DECLARED";
            var vp = so.FindProperty("ViewPosition"); if (vp != null) dlog["ViewPosition"] = V3(vp.vector3Value);
        }
        var sampleDir = AFCapture.Arg("-afSampleDir", "");
        var refs = new Dictionary<string, object>(); log["sdk_sample_reference"] = refs;
        foreach (var (key, ctrlName) in new[] { ("TPose", "vrc_AvatarV3UtilityTPose"), ("IKPose", "vrc_AvatarV3UtilityIKPose") })
        {
            var cp = sampleDir + "/Controllers/" + ctrlName + ".controller"; var ac = AssetDatabase.LoadAssetAtPath<AnimatorController>(cp);
            var clips = ac == null ? new List<object>() : ac.animationClips.Select(c => (object)new Dictionary<string, object> { { "path", AssetDatabase.GetAssetPath(c) }, { "sha256", Sha(AssetDatabase.GetAssetPath(c)) } }).ToList();
            refs[key] = new Dictionary<string, object> { { "controller", cp }, { "controller_sha256", Sha(cp) }, { "clips", clips }, { "status", "SDK_SAMPLE_REFERENCE_COPY: equivalence with the client's built-in pose is not shown" } };
        }

        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        AFCapture.subject = go;
        var anim = go.GetComponent<Animator>(); var names = HumanTrait.MuscleName;
        Func<string, int> mi = n => { int k = Array.IndexOf(names, n); if (k < 0) throw new Exception("no muscle " + n); return k; };
        var all = go.GetComponentsInChildren<Transform>(true); var bind = all.Select(t => (t, t.localPosition, t.localRotation, t.localScale)).ToList();
        Action restore = () => { foreach (var k in bind) { k.Item1.localPosition = k.Item2; k.Item1.localRotation = k.Item3; k.Item1.localScale = k.Item4; } };
        var smrs = go.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        log["renderers"] = smrs.Select(s => (object)new Dictionary<string, object> { { "name", s.name }, { "vertices", s.sharedMesh.vertexCount }, { "enabled", s.enabled }, { "materials", s.sharedMaterials.Select(m => (object)(m != null ? m.name : null)).ToList() } }).ToList();
        log["axes"] = new Dictionary<string, object> { { "right", V3(Vector3.right) }, { "up", V3(Vector3.up) }, { "forward", V3(Vector3.forward) } };
        var lul = anim.GetBoneTransform(HumanBodyBones.LeftUpperLeg).position; var rul = anim.GetBoneTransform(HumanBodyBones.RightUpperLeg).position;
        if (!(lul.x < rul.x)) throw new Exception("the avatar does not face +z; the PoseDump axes would be wrong");
        log["bind"] = Bones(anim).Let(b => { var o = new Dictionary<string, object>(); var bp = (Dictionary<string, object>)b["bones"]; var br = (Dictionary<string, object>)b["rot"];
            foreach (var k in bp.Keys) o[k] = new Dictionary<string, object> { { "pos", bp[k] }, { "rot", br[k] } }; return o; });
        var dd = Path.Combine(outDir, "dump"); Directory.CreateDirectory(dd);
        var dumpR = smrs.Where(s => s.enabled).ToArray();
        for (int s = 0; s < dumpR.Length; s++)
        {
            WriteI32(Path.Combine(dd, "r" + s + "_triangles.i32"), dumpR[s].sharedMesh.triangles);
            var arm = new[] { HumanBodyBones.LeftUpperArm, HumanBodyBones.LeftLowerArm, HumanBodyBones.LeftHand, HumanBodyBones.RightUpperArm, HumanBodyBones.RightLowerArm, HumanBodyBones.RightHand };
            var idx = arm.Select(b => Array.IndexOf(dumpR[s].bones, anim.GetBoneTransform(b))).ToArray(); var wts = new List<float>();
            foreach (var w in dumpR[s].sharedMesh.boneWeights) foreach (var bi in idx) wts.Add((w.boneIndex0 == bi ? w.weight0 : 0f) + (w.boneIndex1 == bi ? w.weight1 : 0f) + (w.boneIndex2 == bi ? w.weight2 : 0f) + (w.boneIndex3 == bi ? w.weight3 : 0f));
            WriteF32(Path.Combine(dd, "r" + s + "_arm_weights.f32"), wts);
        }
        log["dump_renderers"] = dumpR.Select((s, i) => (object)new Dictionary<string, object> { { "index", i }, { "name", s.name }, { "weight_columns", "LeftUpperArm, LeftLowerArm, LeftHand, RightUpperArm, RightLowerArm, RightHand" } }).ToList();

        var handler = new HumanPoseHandler(anim.avatar, go.transform);
        var rest = new HumanPose(); handler.GetHumanPose(ref rest);
        Func<string, float[]> clipMuscles = path =>
        {
            var c = AssetDatabase.LoadAssetAtPath<AnimationClip>(path); if (c == null) throw new Exception("no clip at " + path);
            var m = (float[])rest.muscles.Clone();
            foreach (var b in AnimationUtility.GetCurveBindings(c)) { int k = Array.IndexOf(names, b.propertyName); if (k >= 0) m[k] = AnimationUtility.GetEditorCurve(c, b).Evaluate(0f); }
            return m;
        };
        Action<float[]> set = m => { var p = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = (float[])m.Clone() }; handler.SetHumanPose(ref p); };
        Func<bool, float> elbow = L => { var u = anim.GetBoneTransform(L ? HumanBodyBones.LeftUpperArm : HumanBodyBones.RightUpperArm).position; var e = anim.GetBoneTransform(L ? HumanBodyBones.LeftLowerArm : HumanBodyBones.RightLowerArm).position;
            var h = anim.GetBoneTransform(L ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand).position; return Vector3.Angle(e - u, h - e); };

        var tpath = sampleDir + "/ProxyAnim/proxy_tpose.anim"; var ipath = sampleDir + "/ProxyAnim/proxy_ikpose.anim";
        var tpose = clipMuscles(tpath);
        var poses = new List<(string, float[], List<object>)>();
        poses.Add(("rest", (float[])rest.muscles.Clone(), new List<object> { "the avatar's rest muscles (the Humanoid's version of the imported rest)" }));
        poses.Add(("sample_tpose", tpose, new List<object> { "SDK sample proxy_tpose.anim at t=0 (reference copy, not the effective client pose)" }));
        poses.Add(("sample_ikpose", clipMuscles(ipath), new List<object> { "SDK sample proxy_ikpose.anim at t=0 (reference copy)" }));
        Func<float[], float, List<object>, float[]> bendBoth = (src, target, solveLog) =>
        {
            var m = (float[])src.Clone();
            foreach (bool L in new[] { true, false })
            {
                var side = L ? "Left" : "Right"; set(m);
                var r = AFLegs.SolveMuscle(handler, rest, m, mi(side + " Forearm Stretch"), target, () => elbow(L)); m[mi(side + " Forearm Stretch")] = r.muscle;
                solveLog.Add(new Dictionary<string, object> { { "chain", side }, { "joint", "elbow" }, { "measure", "angle upper->fore, fore->hand (0 = straight)" }, { "requested_deg", target }, { "achieved_deg", r.achieved }, { "residual_deg", r.residual }, { "status", r.status }, { "muscle", r.muscle } });
            }
            return m;
        };
        float[] e90 = null;
        foreach (var deg in new[] { 30f, 60f, 90f, 120f })
        {
            var sl = new List<object>(); var m = bendBoth(tpose, deg, sl); if (deg == 90f) e90 = m;
            poses.Add(("tpose_elbow" + (int)deg, m, sl));
        }
        Func<float[], Dictionary<string, float>, float[]> with = (src, d) => { var m = (float[])src.Clone(); foreach (var kv in d) m[mi(kv.Key)] = kv.Value; return m; };
        foreach (var (tag, muscle) in new[] { ("forearm_twist", "Forearm Twist In-Out"), ("upperarm_twist", "Arm Twist In-Out"), ("wrist", "Hand Down-Up") })
            foreach (var v in new[] { -1f, 1f })
                poses.Add(("elbow90_" + tag + (v < 0 ? "_m1" : "_p1"), with(e90, new Dictionary<string, float> { { "Left " + muscle, v }, { "Right " + muscle, v } }), new List<object> { "elbow 90 (solved) with " + muscle + " = " + v + " on both sides" }));
        poses.Add(("tpose_forward", with(tpose, new Dictionary<string, float> { { "Left Arm Front-Back", 1f }, { "Right Arm Front-Back", 1f } }), new List<object> { "sample T-Pose with Arm Front-Back = 1" }));
        poses.Add(("tpose_overhead", with(tpose, new Dictionary<string, float> { { "Left Arm Down-Up", 1f }, { "Right Arm Down-Up", 1f } }), new List<object> { "sample T-Pose with Arm Down-Up = 1" }));

        // cameras, fixed for every pose: upper body, from the bind
        restore();
        var chest = anim.GetBoneTransform(HumanBodyBones.Chest).position; var centre = new Vector3(0f, chest.y + 0.05f, chest.z); float half = 0.62f;
        var views = new[] { ("front", new Vector3(0, 0.05f, 1)), ("top", new Vector3(0, 1f, 0.12f)), ("left", new Vector3(-1, 0.05f, 0)), ("right", new Vector3(1, 0.05f, 0)), ("back", new Vector3(0, 0.05f, -1)) };
        bool images = AFCapture.Arg("-afNoImages", "0") != "1"; Camera cam = null; const int IW = 760, IH = 620;
        if (images)
        {
            foreach (var l in new[] { (new Vector3(35, -35, 0), 1.0f), (new Vector3(25, 150, 0), 0.5f), (new Vector3(-40, 90, 0), 0.35f) })
            { var lg = new GameObject("L"); var lc = lg.AddComponent<Light>(); lc.type = LightType.Directional; lc.intensity = l.Item2; lg.transform.rotation = Quaternion.Euler(l.Item1); }
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = new Color(0.55f, 0.55f, 0.58f);
            cam = new GameObject("Cam").AddComponent<Camera>(); cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = new Color(0.80f, 0.80f, 0.82f); cam.fieldOfView = 30; cam.nearClipPlane = 0.05f; cam.farClipPlane = 50; cam.aspect = IW / (float)IH;
        }
        log["camera"] = new Dictionary<string, object> { { "centre", V3(centre) }, { "half_height_m", half }, { "fov", 30 }, { "width", IW }, { "height", IH } };

        var rows = new List<object>(); log["poses"] = rows;
        foreach (var (name, m, why) in poses)
        {
            restore(); set(m);
            var row = Bones(anim); row["name"] = name; row["requested"] = why; row["elbow_flexion_geometric_deg"] = new Dictionary<string, object> { { "Left", elbow(true) }, { "Right", elbow(false) } };
            var hp = new HumanPose(); handler.GetHumanPose(ref hp);
            row["arm_muscles_read_back"] = Enumerable.Range(0, names.Length).Where(k => names[k].Contains("Arm") || names[k].Contains("Forearm") || names[k].Contains("Shoulder") || names[k].Contains("Hand Down") || names[k].Contains("Hand In")).ToDictionary(k => names[k], k => (object)hp.muscles[k]);
            for (int s = 0; s < dumpR.Length; s++) WriteF32(Path.Combine(dd, name + "_r" + s + ".f32"), Lbs(dumpR[s]).SelectMany(v => new[] { v.x, v.y, v.z }));
            if (images)
            {
                var shots = new Dictionary<string, object>();
                foreach (var (vn, dir) in views)
                {
                    float dist = half / Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad);
                    cam.transform.position = centre + dir.normalized * dist; cam.transform.LookAt(centre, vn == "top" ? Vector3.forward : Vector3.up);
                    var file = name + "_" + vn + ".png"; AFCapture.Save(cam, Path.Combine(outDir, file), IW, IH); shots[file] = Mat(cam.projectionMatrix * cam.worldToCameraMatrix);
                }
                row["renders_world_to_clip"] = shots;
            }
            rows.Add(row);
        }
        restore();
    }

    static TOut Let<TIn, TOut>(this TIn x, Func<TIn, TOut> f) { return f(x); }
}
