// Diagnostic, read-only: which way does this avatar's knee hinge, and what decides it?  Drives the Humanoid muscles directly on a prefab instance and records the bones; never saves anything.
//
//   Unity.exe -projectPath P -executeMethod AFLegAxis.Run -afCaptureOut DIR -afPrefab Assets/...prefab
//
// Separates the three candidate causes of a leg moving sideways:
//   capture setup   the same knee muscle from the rest muscles (what the capture poses use), from all leg muscles at zero (what a retargeted animation commands), and from rest with only the twist muscles zeroed;
//   Humanoid setup  the muscle values at rest, the twist and stretch distribution and each leg bone's limits;
//   rig             the bind positions and rotations of the leg bones, and a direct rotation of the knee bone about its own local axes, with no Humanoid involved.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class AFLegAxis
{
    public static void Run()
    {
        var outDir = AFCapture.Arg("-afCaptureOut", "aflegaxis");
        Directory.CreateDirectory(outDir);
        var log = new Dictionary<string, object>();
        int code = 0;
        try { Inner(log); }
        catch (Exception e) { File.WriteAllText(Path.Combine(outDir, "ERROR.txt"), e.ToString()); code = 1; }
        File.WriteAllText(Path.Combine(outDir, "axis.json"), AFCapture.MiniJson(log));
        AFCapture.WriteDone(outDir, code);
        EditorApplication.Exit(code);
    }

    static float[] V(Vector3 p) { return new[] { p.x, p.y, p.z }; }
    static float[] Q(Quaternion q) { return new[] { q.x, q.y, q.z, q.w }; }

    static void Inner(Dictionary<string, object> log)
    {
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(AFCapture.Arg("-afPrefab", "Assets/LordZ/Prefabs/LordZ_Ship.prefab"));
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        var anim = go.GetComponent<Animator>();
        var handler = new HumanPoseHandler(anim.avatar, go.transform);
        var rest = new HumanPose(); handler.GetHumanPose(ref rest);
        var names = HumanTrait.MuscleName;
        Func<string, int> mi = n => Array.IndexOf(names, n);
        var legNames = names.Where(n => n.Contains("Leg") || n.Contains("Foot") || n.Contains("Toes")).ToList();
        log["rest_muscles"] = legNames.ToDictionary(n => n, n => (object)rest.muscles[mi(n)]);
        log["rest_body_rotation_xyzw"] = Q(rest.bodyRotation);
        var hd = anim.avatar.humanDescription;
        log["human_description"] = new Dictionary<string, object> { { "upperLegTwist", hd.upperLegTwist }, { "lowerLegTwist", hd.lowerLegTwist }, { "legStretch", hd.legStretch }, { "feetSpacing", hd.feetSpacing }, { "hasTranslationDoF", hd.hasTranslationDoF } };
        var limits = new List<object>();
        foreach (var h in hd.human.Where(b => b.humanName.Contains("Leg") || b.humanName.Contains("Foot")))
            limits.Add(new Dictionary<string, object> { { "human", h.humanName }, { "bone", h.boneName }, { "useDefault", h.limit.useDefaultValues }, { "min", V(h.limit.min) }, { "max", V(h.limit.max) }, { "center", V(h.limit.center) } });
        log["limits"] = limits;
        var bones = new Dictionary<string, object>();
        foreach (var b in new[] { HumanBodyBones.Hips, HumanBodyBones.LeftUpperLeg, HumanBodyBones.LeftLowerLeg, HumanBodyBones.LeftFoot, HumanBodyBones.LeftToes, HumanBodyBones.RightUpperLeg, HumanBodyBones.RightLowerLeg, HumanBodyBones.RightFoot, HumanBodyBones.RightToes })
        {
            var t = anim.GetBoneTransform(b);
            if (t != null) bones[b.ToString()] = new Dictionary<string, object> { { "name", t.name }, { "world", V(t.position) }, { "rotation_world_xyzw", Q(t.rotation) }, { "right", V(t.right) }, { "up", V(t.up) }, { "forward", V(t.forward) } };
        }
        log["rest_bones"] = bones;
        Func<float[], float[]> noTwist = src => { var m = (float[])src.Clone(); foreach (var n in legNames) if (n.Contains("Twist")) m[mi(n)] = 0f; return m; };
        Func<float[], float[]> zero = src => { var m = (float[])src.Clone(); foreach (var n in legNames) m[mi(n)] = 0f; return m; };
        var bases = new (string name, float[] m)[] { ("rest", rest.muscles), ("rest_no_twist", noTwist(rest.muscles)), ("all_leg_muscles_zero", zero(rest.muscles)) };
        var rows = new List<object>();
        foreach (var b in bases)
        {
            foreach (bool L in new[] { true, false })
            {
                string side = L ? "Left" : "Right"; int k = mi(side + " Lower Leg Stretch"), u = mi(side + " Upper Leg Front-Back");
                foreach (var kv in new[] { 1.0f, 0.75f, 0.5f, 0.25f, 0f, -0.25f, -0.5f, -0.75f, -1f })
                {
                    var m = (float[])b.m.Clone(); m[k] = kv;
                    var p = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = m };
                    handler.SetHumanPose(ref p);
                    rows.Add(new Dictionary<string, object> { { "base", b.name }, { "side", side }, { "muscle", "Lower Leg Stretch" }, { "value", kv }, { "leg_motion", AFLegs.CaptureLegMotion(anim) } });
                }
                foreach (var hv in new[] { 0.6f, 0.2f, -0.2f, -0.6f, -1f })                                                     // a raised, bent leg: the thigh muscle with the knee held bent
                {
                    var m = (float[])b.m.Clone(); m[u] = hv; m[k] = -0.5f;
                    var p = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = m };
                    handler.SetHumanPose(ref p);
                    rows.Add(new Dictionary<string, object> { { "base", b.name }, { "side", side }, { "muscle", "Upper Leg Front-Back with knee -0.5" }, { "value", hv }, { "leg_motion", AFLegs.CaptureLegMotion(anim) } });
                }
            }
        }
        log["rows"] = rows;
        // the rig alone: rotate the knee bone directly about each local axis, no Humanoid involved
        handler.SetHumanPose(ref rest);
        var direct = new List<object>();
        foreach (bool L in new[] { true, false })
        {
            var knee = anim.GetBoneTransform(L ? HumanBodyBones.LeftLowerLeg : HumanBodyBones.RightLowerLeg); var saved = knee.localRotation;
            foreach (var ax in new[] { Vector3.right, Vector3.up, Vector3.forward })
                foreach (var deg in new[] { 45f, -45f })
                {
                    knee.localRotation = saved * Quaternion.AngleAxis(deg, ax);
                    direct.Add(new Dictionary<string, object> { { "side", L ? "Left" : "Right" }, { "axis_local", V(ax) }, { "deg", deg }, { "leg_motion", AFLegs.CaptureLegMotion(anim) } });
                }
            knee.localRotation = saved;
        }
        log["direct_knee_rotation"] = direct;
        log["scope"] = "Editor bone observations on the imported rig: not an animation, IK or VRChat runtime result";
    }
}
