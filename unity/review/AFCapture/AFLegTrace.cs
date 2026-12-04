// Diagnostic: what produces this avatar's rest leg twist muscles?  Rebuilds the Humanoid Avatar IN MEMORY from a varied copy of the importer's skeleton, one factor at a time, and reads the bind pose through each.
// Nothing is saved: no asset, importer setting, mesh or prefab changes, and the instance is discarded.
//
//   Unity.exe -projectPath P -executeMethod AFLegTrace.Run -afCaptureOut DIR -afPrefab Assets/...prefab
//
// Each variant changes only the reference skeleton the Avatar is built from.  The bones of the scene instance stay at their bind, so the muscles read are "what this bind looks like to that Avatar".
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class AFLegTrace
{
    public static void Run()
    {
        var outDir = AFCapture.Arg("-afCaptureOut", "aflegtrace");
        Directory.CreateDirectory(outDir);
        var log = new Dictionary<string, object>();
        int code = 0;
        try { Inner(log); }
        catch (Exception e) { File.WriteAllText(Path.Combine(outDir, "ERROR.txt"), e.ToString()); code = 1; }
        File.WriteAllText(Path.Combine(outDir, "trace.json"), AFCapture.MiniJson(log));
        AFCapture.WriteDone(outDir, code);
        EditorApplication.Exit(code);
    }

    static void Inner(Dictionary<string, object> log)
    {
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(AFCapture.Arg("-afPrefab", "Assets/LordZ/Prefabs/LordZ_Ship.prefab"));
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        PrefabUtility.UnpackPrefabInstance(go, PrefabUnpackMode.Completely, InteractionMode.AutomatedAction);   // an in-scene copy only: the scene is never saved
        var anim = go.GetComponent<Animator>();
        var imported = anim.avatar;
        var hd0 = imported.humanDescription;
        go.name = hd0.skeleton[0].name;
        var names = HumanTrait.MuscleName;
        Func<string, int> mi = n => Array.IndexOf(names, n);
        var legMuscles = names.Where(n => n.Contains("Leg") || n.Contains("Foot")).ToList();
        var all = go.GetComponentsInChildren<Transform>(true);
        var bind = all.ToDictionary(t => t, t => (t.localPosition, t.localRotation));
        Action restore = () => { foreach (var kv in bind) { kv.Key.localPosition = kv.Value.localPosition; kv.Key.localRotation = kv.Value.localRotation; } };
        Func<string, Transform> T = n => all.First(t => t.name == n);
        var boneOf = hd0.human.ToDictionary(b => b.humanName, b => b.boneName);
        var skeletonFacts = new List<object>();
        foreach (var part in new[] { "Hips", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes", "RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToes" })
        {
            if (!boneOf.ContainsKey(part)) continue;
            var sk = hd0.skeleton.First(s => s.name == boneOf[part]); var t = T(boneOf[part]);
            skeletonFacts.Add(new Dictionary<string, object> { { "part", part }, { "bone", boneOf[part] }, { "skeleton_vs_bind_position_mm", (sk.position - t.localPosition).magnitude * 1000f }, { "skeleton_vs_bind_rotation_deg", Quaternion.Angle(sk.rotation, t.localRotation) } });
        }
        log["skeleton_vs_bind"] = skeletonFacts;

        // a variant edits the skeleton through a dictionary of (local position, local rotation), so one factor moves and the rest stay
        Func<HumanDescription, Dictionary<string, (Vector3 p, Quaternion r)>> toDict = hd => hd.skeleton.ToDictionary(s => s.name, s => (s.position, s.rotation));
        Action<Dictionary<string, (Vector3 p, Quaternion r)>, string, Vector3> moveKneeWorld = (d, side, delta) =>
        {
            string up = boneOf[side + "UpperLeg"], lo = boneOf[side + "LowerLeg"], ft = boneOf[side + "Foot"];
            var k = d[lo]; k.p += T(up).InverseTransformVector(delta); d[lo] = k;
            var f = d[ft]; f.p -= T(lo).InverseTransformVector(delta); d[ft] = f;
        };
        Func<string, Vector3> onLine = side =>
        {
            var h = T(boneOf[side + "UpperLeg"]).position; var k = T(boneOf[side + "LowerLeg"]).position; var a = T(boneOf[side + "Foot"]).position;
            var dir = (a - h).normalized; return h + dir * Vector3.Dot(k - h, dir) - k;
        };
        Action<Dictionary<string, (Vector3 p, Quaternion r)>, string, float> rollThigh = (d, side, deg) =>
        {
            string up = boneOf[side + "UpperLeg"], lo = boneOf[side + "LowerLeg"];
            var axis = T(lo).position - T(up).position; var world = Quaternion.AngleAxis(side == "Left" ? deg : -deg, axis.normalized);
            var parent = T(up).parent; var e = d[up]; e.r = Quaternion.Inverse(parent.rotation) * world * T(up).rotation; d[up] = e;
        };
        Action<Dictionary<string, (Vector3 p, Quaternion r)>, string, float> rollShin = (d, side, deg) =>
        {
            string lo = boneOf[side + "LowerLeg"], ft = boneOf[side + "Foot"];
            var axis = T(ft).position - T(lo).position; var world = Quaternion.AngleAxis(side == "Left" ? deg : -deg, axis.normalized);
            var parent = T(lo).parent; var e = d[lo]; e.r = Quaternion.Inverse(parent.rotation) * world * T(lo).rotation; d[lo] = e;
        };
        Action<Dictionary<string, (Vector3 p, Quaternion r)>, string, bool> footForward = (d, side, level) =>
        {
            if (!boneOf.ContainsKey(side + "Toes")) return;
            string ft = boneOf[side + "Foot"], to = boneOf[side + "Toes"];
            var v = T(to).position - T(ft).position; var target = new Vector3(0, v.y, new Vector2(v.x, v.z).magnitude * Mathf.Sign(v.z));
            var delta = target - v; var e = d[to]; e.p += T(ft).InverseTransformVector(delta); d[to] = e;
        };
        var variants = new List<(string name, string what, Action<Dictionary<string, (Vector3 p, Quaternion r)>> edit)>();
        variants.Add(("imported", "the Avatar as imported, rebuilt, to prove the method reproduces it", d => { }));
        variants.Add(("knee_on_hip_ankle_line", "knee moved onto the straight hip-ankle line, both directions", d => { foreach (var s in new[] { "Left", "Right" }) moveKneeWorld(d, s, onLine(s)); }));
        variants.Add(("knee_fore_aft_only", "only the fore-aft part of that move", d => { foreach (var s in new[] { "Left", "Right" }) { var v = onLine(s); moveKneeWorld(d, s, new Vector3(0, v.y, v.z)); } }));
        variants.Add(("knee_lateral_only", "only the sideways part of that move", d => { foreach (var s in new[] { "Left", "Right" }) { var v = onLine(s); moveKneeWorld(d, s, new Vector3(v.x, 0, 0)); } }));
        variants.Add(("toes_forward", "toes pointed straight forward in the reference", d => { foreach (var s in new[] { "Left", "Right" }) footForward(d, s, false); }));
        foreach (var deg in new[] { -30f, -20f, -10f, -8f, -7.6f, -7f, -6f, 10f, 20f, 30f })
            variants.Add(("thigh_roll_" + deg.ToString("0.#", System.Globalization.CultureInfo.InvariantCulture), "reference thigh rolled about its own axis (positive is outward on both sides)", d => { foreach (var s in new[] { "Left", "Right" }) rollThigh(d, s, deg); }));
        foreach (var deg in new[] { -20f, -10f, 10f, 20f })
            variants.Add(("shin_roll_" + deg.ToString("0"), "reference shin rolled about its own axis", d => { foreach (var s in new[] { "Left", "Right" }) rollShin(d, s, deg); }));
        variants.Add(("knee_on_line_and_toes_forward", "both changes", d => { foreach (var s in new[] { "Left", "Right" }) { moveKneeWorld(d, s, onLine(s)); footForward(d, s, false); } }));
        var rows = new List<object>();
        foreach (var v in variants)
        {
            restore();
            var row = new Dictionary<string, object> { { "variant", v.name }, { "what", v.what } };
            try
            {
                var d = toDict(hd0); v.edit(d);
                var hd = hd0;
                hd.skeleton = hd0.skeleton.Select(s => { var e = d[s.name]; s.position = e.p; s.rotation = e.r; return s; }).ToArray();
                var av = AvatarBuilder.BuildHumanAvatar(go, hd);
                row["valid"] = av != null && av.isValid && av.isHuman;
                if (av != null && av.isValid && av.isHuman)
                {
                    restore();
                    var h = new HumanPoseHandler(av, go.transform);
                    var rest = new HumanPose(); h.GetHumanPose(ref rest);
                    row["rest_muscles"] = legMuscles.ToDictionary(n => n, n => (object)rest.muscles[mi(n)]);
                    var sweep = new List<object>();
                    foreach (var baseName in new[] { "rest", "twist_zero" })
                        foreach (var hip in new[] { 0f, 0.6f })
                        foreach (var kv in new[] { 0.5f, 0f, -0.5f })
                        {
                            var m = (float[])rest.muscles.Clone();
                            m[mi("Left Upper Leg Front-Back")] += hip; m[mi("Right Upper Leg Front-Back")] += hip;   // the hip raised by the same muscle amount on both sides, so the hinge can be read at a flexed hip as well
                            if (baseName == "twist_zero") foreach (var n in legMuscles) if (n.Contains("Leg Twist")) m[mi(n)] = 0f;
                            m[mi("Left Lower Leg Stretch")] = kv; m[mi("Right Lower Leg Stretch")] = kv;
                            var p = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = m };
                            h.SetHumanPose(ref p);
                            sweep.Add(new Dictionary<string, object> { { "base", baseName }, { "hip_muscle_added", hip }, { "knee_muscle", kv }, { "leg_motion", Motion(anim, boneOf, T) } });
                        }
                    row["sweep"] = sweep;
                    restore();
                    var back = new HumanPose(); h.SetHumanPose(ref rest);
                    row["bind_after_rest_muscles_mm"] = new[] { "Left", "Right" }.Select(s => (object)((T(boneOf[s + "LowerLeg"]).position - WorldBind(T, bind, boneOf[s + "LowerLeg"])).magnitude * 1000f)).ToList();
                    h.Dispose();
                    UnityEngine.Object.DestroyImmediate(av);
                }
            }
            catch (Exception e) { row["error"] = e.Message; }
            rows.Add(row);
        }
        restore();
        log["variants"] = rows;
        log["scope"] = "in-memory Avatars on a discarded instance; nothing written; bones read in the Editor; not VRChat";
    }

    static Vector3 WorldBind(Func<string, Transform> T, Dictionary<Transform, (Vector3 localPosition, Quaternion localRotation)> bind, string bone)
    {
        var chain = new List<Transform>(); for (var t = T(bone); t != null; t = t.parent) chain.Add(t);
        var m = Matrix4x4.identity; for (int i = chain.Count - 1; i >= 0; i--) { var b = bind.TryGetValue(chain[i], out var e) ? e : (chain[i].localPosition, chain[i].localRotation); m = m * Matrix4x4.TRS(b.Item1, b.Item2, chain[i].localScale); }
        return m.MultiplyPoint3x4(Vector3.zero);
    }

    // AFLegs.CaptureLegMotion reads through the Animator's own avatar; here the avatar is a variant on a handler, so the same reading goes by bone name
    static Dictionary<string, object> Motion(Animator anim, Dictionary<string, string> boneOf, Func<string, Transform> T)
    {
        var inv = Quaternion.Inverse(T(boneOf["Hips"]).rotation); var o = new Dictionary<string, object>();
        Func<Vector3, float[]> xyz = p => new[] { p.x, p.y, p.z };
        foreach (var s in new[] { "Left", "Right" })
        {
            var u = T(boneOf[s + "UpperLeg"]).position; var k = T(boneOf[s + "LowerLeg"]).position; var a = T(boneOf[s + "Foot"]).position;
            o[s] = new Dictionary<string, object> { { "frame", "pelvis_rotation_local_metres" }, { "thigh_local", xyz(inv * (k - u)) }, { "shin_local", xyz(inv * (a - k)) } };
        }
        return o;
    }
}
