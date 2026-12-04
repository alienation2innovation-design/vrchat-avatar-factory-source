// DIAGNOSTIC, read-only (2026-11-08): the knee, bone against skin.  On the exact prefab, nothing saved and no asset written.
// The leg-direction check reads the knee BONE; the trousers hide the knee SKIN.  This job evaluates a fixed set of leg states and, for each, records the bones (AFLegs.CaptureLegMotion, twist included) and the
// body renderer's skin computed independently (bones x bindposes x weights), and renders the legs with the garment renderer switched off from matched cameras (the same camera for every state):
//   bind                 the prefab as instantiated: the imported FBX transforms, no Humanoid evaluation
//   humanoid_reference   every transform set to the Avatar's stored reference skeleton (HumanDescription.skeleton)
//   set_rest             the Humanoid's version of the imported rest (GetHumanPose, then SetHumanPose of what it read)
//   zero_muscles         every muscle 0
//   proxy_<clip>         VRChat's own locomotion proxy clip at t=0, leg muscles from the clip over the rest (as AFGarment -afProxyClips does)
//   proxy_<clip>_twist0  the same with the leg twist muscles set to 0: separates what the clip's twist does from what its bend does
// Each render records the camera's world-to-clip matrix so the bones and skin axes can be drawn on it afterwards.  Editor evidence with a fixed pelvis; not VRChat runtime.
//   Unity.exe -projectPath P -executeMethod AFKneeProbe.Run -afCaptureOut DIR -afPrefab Assets/...prefab -afProxyDir <folder> -afProxyClips stand_still,crouch_still [-afBody Lord_Z_Base_Body] [-afGarment Lord_Z_Garments] [-afNoImages 1]
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class AFKneeProbe
{
    public static void Run()
    {
        var outDir = AFCapture.Arg("-afCaptureOut", "afkneeprobe");
        Directory.CreateDirectory(outDir);
        var log = new Dictionary<string, object>();
        log["capture_tools_loaded"] = AFCapture.ToolIdentity();
        log["compiled_tools"] = AFCapture.CompiledTools();
        int code = 0;
        try { AFCapture.RequireCompiled(); Inner(outDir, log); }
        catch (Exception e) { File.WriteAllText(Path.Combine(outDir, "ERROR.txt"), e.ToString()); code = 1; }
        File.WriteAllText(Path.Combine(outDir, "knee.json"), AFCapture.MiniJson(log));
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

    static void WriteF32(string path, IEnumerable<float> xs)
    {
        var a = xs.ToArray(); var b = new byte[a.Length * 4]; Buffer.BlockCopy(a, 0, b, 0, b.Length); File.WriteAllBytes(path, b);
    }

    static List<object> Mat(Matrix4x4 m) { var l = new List<object>(); for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) l.Add(m[r, c]); return l; }

    static void Inner(string outDir, Dictionary<string, object> log)
    {
        var prefabPath = AFCapture.Arg("-afPrefab", "");
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
        if (prefab == null) throw new Exception("no prefab at " + prefabPath);
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        AFCapture.subject = go;
        var anim = go.GetComponent<Animator>(); var av = anim.avatar; var hd = av.humanDescription; var names = HumanTrait.MuscleName;
        var all = go.GetComponentsInChildren<Transform>(true);
        var bind = all.Select(t => (t, t.localPosition, t.localRotation, t.localScale)).ToList();
        Action restore = () => { foreach (var k in bind) { k.Item1.localPosition = k.Item2; k.Item1.localRotation = k.Item3; k.Item1.localScale = k.Item4; } };
        var smrs = go.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        string bodyName = AFCapture.Arg("-afBody", "Lord_Z_Base_Body"), garmentName = AFCapture.Arg("-afGarment", "Lord_Z_Garments");
        var body = smrs.FirstOrDefault(s => s.name == bodyName); var garment = smrs.FirstOrDefault(s => s.name == garmentName);
        if (body == null) throw new Exception("no body renderer " + bodyName);
        log["prefab"] = prefabPath; log["body_renderer"] = body.name; log["garment_renderer"] = garment != null ? garment.name : null; log["body_vertices"] = body.sharedMesh.vertexCount;
        var handler = new HumanPoseHandler(av, go.transform);
        var rest = new HumanPose(); handler.GetHumanPose(ref rest);
        log["leg_twist_reference"] = AFLegs.TwistReference(anim, handler, rest);
        restore();
        log["avatar_parameters"] = new Dictionary<string, object> { { "upperLegTwist", hd.upperLegTwist }, { "lowerLegTwist", hd.lowerLegTwist }, { "legStretch", hd.legStretch } };

        // the four leg bones' weight on every body vertex (all four influences summed per bone), written once
        var dd = Path.Combine(outDir, "dump"); Directory.CreateDirectory(dd);
        var legBones = new[] { HumanBodyBones.LeftUpperLeg, HumanBodyBones.LeftLowerLeg, HumanBodyBones.RightUpperLeg, HumanBodyBones.RightLowerLeg };
        var idx = legBones.Select(b => Array.IndexOf(body.bones, anim.GetBoneTransform(b))).ToArray();
        log["weight_columns"] = legBones.Select((b, i) => (object)(b.ToString() + " (renderer bone " + idx[i] + ")")).ToList();
        var bw = body.sharedMesh.boneWeights; var wts = new List<float>(bw.Length * 4);
        foreach (var w in bw)
            foreach (var bi in idx)
                wts.Add((w.boneIndex0 == bi ? w.weight0 : 0f) + (w.boneIndex1 == bi ? w.weight1 : 0f) + (w.boneIndex2 == bi ? w.weight2 : 0f) + (w.boneIndex3 == bi ? w.weight3 : 0f));
        WriteF32(Path.Combine(dd, "body_leg_weights.f32"), wts);

        Func<string, float, float[]> clipMuscles = (clipPath, t) =>
        {
            var c = AssetDatabase.LoadAssetAtPath<AnimationClip>(clipPath);
            if (c == null) throw new Exception("no clip at " + clipPath);
            var m = (float[])rest.muscles.Clone();
            foreach (var b in AnimationUtility.GetCurveBindings(c))
            {
                int k = Array.IndexOf(names, b.propertyName);
                if (k >= 0 && (names[k].Contains("Leg") || names[k].Contains("Foot") || names[k].Contains("Toes"))) m[k] = AnimationUtility.GetEditorCurve(c, b).Evaluate(t);
            }
            return m;
        };
        Action<float[]> setMuscles = m => { var p = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = (float[])m.Clone() }; handler.SetHumanPose(ref p); };
        Func<float[], float[]> twist0 = m => { var o = (float[])m.Clone(); for (int k = 0; k < names.Length; k++) if (names[k].Contains("Leg Twist")) o[k] = 0f; return o; };

        var byName = new Dictionary<string, Transform>(); foreach (var t in all) if (t != go.transform && !byName.ContainsKey(t.name)) byName[t.name] = t;
        var states = new List<(string, Action)> {
            ("bind", () => { }),
            ("humanoid_reference", () => { int n = 0; foreach (var sb in hd.skeleton) { Transform t; if (!byName.TryGetValue(sb.name, out t)) continue; t.localPosition = sb.position; t.localRotation = sb.rotation; t.localScale = sb.scale; n++; } log["reference_bones_applied"] = n; }),
            ("set_rest", () => setMuscles(rest.muscles)),
            ("zero_muscles", () => setMuscles(new float[names.Length])),
        };
        var pdir = AFCapture.Arg("-afProxyDir", ""); var clips = AFCapture.Arg("-afProxyClips", "").Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
        foreach (var c in clips)
        {
            var path = pdir + "/proxy_" + c + ".anim"; var cc = c;
            states.Add(("proxy_" + cc, () => setMuscles(clipMuscles(path, 0f))));
            states.Add(("proxy_" + cc + "_twist0", () => setMuscles(twist0(clipMuscles(path, 0f)))));
        }

        // cameras: fixed for every state, from the bind
        restore();
        var lul = anim.GetBoneTransform(HumanBodyBones.LeftUpperLeg).position; var rul = anim.GetBoneTransform(HumanBodyBones.RightUpperLeg).position;
        Vector3 front = lul.x < rul.x ? Vector3.forward : Vector3.back; var look = Quaternion.LookRotation(front, Vector3.up);
        var centre = new Vector3((lul.x + rul.x) * 0.5f, 0.40f, (lul.z + rul.z) * 0.5f); float half = 0.46f;
        var views = new[] { ("front", look * new Vector3(0, 0.05f, 1)), ("left", look * new Vector3(-1, 0.05f, 0)), ("right", look * new Vector3(1, 0.05f, 0)), ("back", look * new Vector3(0, 0.05f, -1)) };
        bool images = AFCapture.Arg("-afNoImages", "0") != "1";
        Camera cam = null; const int IW = 520, IH = 620;
        if (images)
        {
            foreach (var l in new[] { (new Vector3(35, -35, 0), 1.0f), (new Vector3(25, 150, 0), 0.5f), (new Vector3(-40, 90, 0), 0.35f) })
            { var lg = new GameObject("L"); var lc = lg.AddComponent<Light>(); lc.type = LightType.Directional; lc.intensity = l.Item2; lg.transform.rotation = Quaternion.Euler(l.Item1); }
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = new Color(0.55f, 0.55f, 0.58f);
            cam = new GameObject("Cam").AddComponent<Camera>(); cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = new Color(0.80f, 0.80f, 0.82f); cam.fieldOfView = 22; cam.nearClipPlane = 0.05f; cam.farClipPlane = 50;
            cam.aspect = IW / (float)IH;
        }
        log["camera"] = new Dictionary<string, object> { { "centre", new List<object> { centre.x, centre.y, centre.z } }, { "half_height_m", half }, { "fov", 22 }, { "width", IW }, { "height", IH }, { "front", new List<object> { front.x, front.y, front.z } } };

        var rows = new Dictionary<string, object>(); log["states"] = rows;
        foreach (var (label, act) in states)
        {
            restore(); act();
            var row = new Dictionary<string, object>();
            row["leg_motion"] = AFLegs.CaptureLegMotion(anim, handler);
            var hips = anim.GetBoneTransform(HumanBodyBones.Hips);
            row["hips_world_m"] = new List<object> { hips.position.x, hips.position.y, hips.position.z };
            var V = Lbs(body); WriteF32(Path.Combine(dd, label + "_body.f32"), V.SelectMany(v => new[] { v.x, v.y, v.z }));
            row["body_dump"] = "dump/" + label + "_body.f32";
            if (images)
            {
                var shots = new Dictionary<string, object>();
                foreach (var withGarment in garment != null ? new[] { false, true } : new[] { false })
                {
                    if (withGarment && !(label == "bind" || label.StartsWith("proxy_") && !label.EndsWith("_twist0"))) continue;
                    if (garment != null) garment.enabled = withGarment;
                    foreach (var (vn, dir) in views)
                    {
                        if (withGarment && vn == "back") continue;
                        float dist = half / Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad);
                        cam.transform.position = centre + dir.normalized * dist; cam.transform.LookAt(centre);
                        var file = label + "_" + vn + (withGarment ? "_clothed" : "") + ".png";
                        AFCapture.Save(cam, Path.Combine(outDir, file), IW, IH);
                        shots[file] = Mat(cam.projectionMatrix * cam.worldToCameraMatrix);
                    }
                }
                if (garment != null) garment.enabled = true;
                row["renders_world_to_clip"] = shots;
            }
            rows[label] = row;
        }
        restore();
    }
}
