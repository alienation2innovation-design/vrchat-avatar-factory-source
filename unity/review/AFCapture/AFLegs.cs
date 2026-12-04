// Avatar-agnostic leg-bend capture: both legs driven through HumanPoseHandler to MEASURED angles, side / three-quarter / back-side views, optional toggle-off variants.
//
//   Unity.exe -projectPath P -executeMethod AFLegs.Run -afCaptureOut DIR -afPrefab Assets/...prefab [-afToggleOff Toggle_trousers_off,Toggle_anklets_off]
//
// Angle convention (recorded in legs.json): the avatar's own frame, sagittal plane = (up, front).
//   hip_flexion_deg  = angle of the thigh vector (hip joint -> knee joint) from straight DOWN, positive when the knee moves toward the FRONT (0 = standing, 90 = thigh horizontal forward).
//   knee_flexion_deg = 180 - angle(hip - knee, ankle - knee)   (0 = straight leg, 90 = right angle).
// A pose is solved by bisection on the humanoid muscle (Upper Leg Front-Back / Lower Leg Stretch) so the angle is the MEASURED one, not a muscle number; when the muscle range cannot reach the target the achieved angle is recorded.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.SceneManagement;
using UnityEngine;
using VRC.SDK3.Dynamics.Contact.Components;

public static class AFLegs
{
    // Raw observations, NOT an anatomical verdict. Independent profile axes and
    // limits are evaluated by factory.motion.leg_direction, never inferred here.
    // The knee's SIGNED bend, positive with the shin swinging backward: the same reading as factory.motion.leg_direction.measure with the hinge declared as pelvis X and projected across the thigh.  An unsigned angle cannot tell a bent knee from a reversed one.
    public static float SignedKnee(Animator anim, bool left)
    {
        var pelvis = anim.GetBoneTransform(HumanBodyBones.Hips);
        var inv = Quaternion.Inverse(pelvis.rotation);
        var u = (inv * (anim.GetBoneTransform(left ? HumanBodyBones.LeftLowerLeg : HumanBodyBones.RightLowerLeg).position - anim.GetBoneTransform(left ? HumanBodyBones.LeftUpperLeg : HumanBodyBones.RightUpperLeg).position)).normalized;
        var v = (inv * (anim.GetBoneTransform(left ? HumanBodyBones.LeftFoot : HumanBodyBones.RightFoot).position - anim.GetBoneTransform(left ? HumanBodyBones.LeftLowerLeg : HumanBodyBones.RightLowerLeg).position)).normalized;
        var h = (Vector3.right - Vector3.Dot(Vector3.right, u) * u).normalized;
        return Mathf.Atan2(Vector3.Dot(h, Vector3.Cross(u, v)), Vector3.Dot(u, v)) * Mathf.Rad2Deg;
    }

    // The Humanoid's zero-muscle pose (every muscle 0, the given body position and rotation) as the twist reference the leg-direction reader needs (zero-twist scope, review 2026-11-08): per leg the thigh's rotation
    // relative to the pelvis and the shin's relative to the thigh.  Every transform is put back exactly as it was (local position, rotation, scale), not through SetHumanPose, which is not an identity.
    public static Dictionary<string, object> TwistReference(Animator anim, HumanPoseHandler h, HumanPose basePose)
    {
        var all = anim.GetComponentsInChildren<Transform>(true); var keep = all.Select(t => (t, t.localPosition, t.localRotation, t.localScale)).ToList();
        var z = new HumanPose { bodyPosition = basePose.bodyPosition, bodyRotation = basePose.bodyRotation, muscles = new float[HumanTrait.MuscleCount] };
        h.SetHumanPose(ref z);
        var pelvis = anim.GetBoneTransform(HumanBodyBones.Hips); var res = new Dictionary<string, object>();
        foreach (bool left in new[] { true, false })
        {
            var up = anim.GetBoneTransform(left ? HumanBodyBones.LeftUpperLeg : HumanBodyBones.RightUpperLeg); var lo = anim.GetBoneTransform(left ? HumanBodyBones.LeftLowerLeg : HumanBodyBones.RightLowerLeg);
            var a = Quaternion.Inverse(pelvis.rotation) * up.rotation; var b = Quaternion.Inverse(up.rotation) * lo.rotation;
            res[left ? "Left" : "Right"] = new Dictionary<string, object> { { "thigh_pelvis_local_xyzw", new[] { a.x, a.y, a.z, a.w } }, { "shin_thigh_local_xyzw", new[] { b.x, b.y, b.z, b.w } },
                { "pose", "Humanoid zero muscles (HumanPoseHandler.SetHumanPose, all muscles 0)" } };
        }
        foreach (var k in keep) { k.Item1.localPosition = k.Item2; k.Item1.localRotation = k.Item3; k.Item1.localScale = k.Item4; }
        return res;
    }

    public static Dictionary<string, object> CaptureLegMotion(Animator anim) { return CaptureLegMotion(anim, null); }

    // Unity names them "<Side> Upper Leg Twist In-Out" / "<Side> Lower Leg Twist In-Out"; exactly one match is required
    static int TwistMuscle(string prefix)
    {
        var hits = Enumerable.Range(0, HumanTrait.MuscleName.Length).Where(k => HumanTrait.MuscleName[k].StartsWith(prefix)).ToArray();
        if (hits.Length != 1) throw new Exception(hits.Length + " Humanoid muscles start with " + prefix);
        return hits[0];
    }

    // with a pose handler, each leg also records the twist muscles the Humanoid reads for the pose as it stands (GetHumanPose moves nothing: AFRestTrip get_only)
    public static Dictionary<string, object> CaptureLegMotion(Animator anim, HumanPoseHandler handler)
    {
        float[] muscles = null;
        if (handler != null) { var p = new HumanPose(); handler.GetHumanPose(ref p); muscles = p.muscles; }
        var result = new Dictionary<string, object>();
        var pelvis = anim.GetBoneTransform(HumanBodyBones.Hips);
        foreach (bool left in new[] { true, false })
        {
            string side = left ? "Left" : "Right";
            var upper = anim.GetBoneTransform(left ? HumanBodyBones.LeftUpperLeg : HumanBodyBones.RightUpperLeg);
            var lower = anim.GetBoneTransform(left ? HumanBodyBones.LeftLowerLeg : HumanBodyBones.RightLowerLeg);
            var foot = anim.GetBoneTransform(left ? HumanBodyBones.LeftFoot : HumanBodyBones.RightFoot);
            var toes = anim.GetBoneTransform(left ? HumanBodyBones.LeftToes : HumanBodyBones.RightToes);
            if (pelvis == null || upper == null || lower == null || foot == null)
            {
                result[side] = new Dictionary<string, object> { { "status", "UNVERIFIED" }, { "reason", "required Humanoid leg bone missing" } };
                continue;
            }
            Func<Vector3, float[]> xyz = p => new[] { p.x, p.y, p.z };
            // A live thigh frame would cancel an erroneous twist of the whole leg.
            // Pelvis rotation removes whole-avatar orientation but preserves that error.
            var inverse = Quaternion.Inverse(pelvis.rotation);
            result[side] = new Dictionary<string, object> {
                { "frame", "pelvis_rotation_local_metres" },
                { "thigh_local", xyz(inverse * (lower.position - upper.position)) },
                { "shin_local", xyz(inverse * (foot.position - lower.position)) },
                { "foot_local", toes == null ? null : xyz(inverse * (toes.position - foot.position)) },
                { "hip_world_m", xyz(upper.position) }, { "knee_world_m", xyz(lower.position) }, { "ankle_world_m", xyz(foot.position) },
                { "upper_rotation_world_xyzw", new[] { upper.rotation.x, upper.rotation.y, upper.rotation.z, upper.rotation.w } },
                { "pelvis_rotation_world_xyzw", new[] { pelvis.rotation.x, pelvis.rotation.y, pelvis.rotation.z, pelvis.rotation.w } },
                { "lower_rotation_world_xyzw", new[] { lower.rotation.x, lower.rotation.y, lower.rotation.z, lower.rotation.w } }
            };
            if (muscles != null)
                ((Dictionary<string, object>)result[side])["leg_twist_muscles"] = new Dictionary<string, object> {
                    { "Upper Leg Twist", muscles[TwistMuscle(side + " Upper Leg Twist")] }, { "Lower Leg Twist", muscles[TwistMuscle(side + " Lower Leg Twist")] } };
        }
        return result;
    }

    public static void Run()
    {
        var outDir = AFCapture.Arg("-afCaptureOut", "aflegs");
        Directory.CreateDirectory(outDir);
        var log = new Dictionary<string, object>();
        int code = 0;
        try { Inner(outDir, log); }
        catch (Exception e) { File.WriteAllText(Path.Combine(outDir, "ERROR.txt"), e.ToString()); code = 1; }
        File.WriteAllText(Path.Combine(outDir, "legs.json"), AFCapture.MiniJson(log));
        EditorApplication.Exit(code);
    }

    // The shared pose solver (AFAngleSolver: bracketing, increasing/decreasing/non-monotonic aware, unreachable reported as such). Used by AFFx for the driver calibration too, so capture and calibration agree.
    public static AFAngleSolver.Result SolveMuscle(HumanPoseHandler handler, HumanPose rest, float[] baseMuscles, int k, float target, Func<float> measure)
    {
        Func<float, float> f = v =>
        {
            var m = (float[])baseMuscles.Clone(); m[k] = v;
            var p = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = m };
            handler.SetHumanPose(ref p);
            return measure();
        };
        return AFAngleSolver.Solve(f, target);
    }

    static void Inner(string outDir, Dictionary<string, object> log)
    {
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(AFCapture.Arg("-afPrefab", "Assets/LordZ/Prefabs/LordZ_Ship.prefab"));
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        AFCapture.subject = go;
        var anim = go.GetComponent<Animator>();
        foreach (var l in new[] { (new Vector3(35, -35, 0), 1.0f), (new Vector3(25, 150, 0), 0.5f), (new Vector3(-40, 90, 0), 0.35f) })
        { var lg = new GameObject("L"); var lc = lg.AddComponent<Light>(); lc.type = LightType.Directional; lc.intensity = l.Item2; lg.transform.rotation = Quaternion.Euler(l.Item1); }
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = new Color(0.55f, 0.55f, 0.58f);
        var cam = new GameObject("Cam").AddComponent<Camera>();
        cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = new Color(0.80f, 0.80f, 0.82f); cam.fieldOfView = 22; cam.nearClipPlane = 0.05f; cam.farClipPlane = 50;
        var lul = anim.GetBoneTransform(HumanBodyBones.LeftUpperLeg).position; var rul = anim.GetBoneTransform(HumanBodyBones.RightUpperLeg).position;
        Vector3 front = lul.x < rul.x ? Vector3.forward : Vector3.back;
        var handler = new HumanPoseHandler(anim.avatar, go.transform);
        var rest = new HumanPose(); handler.GetHumanPose(ref rest);
        var names = HumanTrait.MuscleName;
        Func<string, int> mi = n => Array.IndexOf(names, n);
        Func<HumanBodyBones, Vector3> P = b => anim.GetBoneTransform(b).position;
        Func<bool, float> hip = L => { var h = P(L ? HumanBodyBones.LeftUpperLeg : HumanBodyBones.RightUpperLeg); var k = P(L ? HumanBodyBones.LeftLowerLeg : HumanBodyBones.RightLowerLeg); var v = k - h; return Mathf.Atan2(Vector3.Dot(v, front), -Vector3.Dot(v, Vector3.up)) * Mathf.Rad2Deg; };
        Func<bool, float> knee = L => { var h = P(L ? HumanBodyBones.LeftUpperLeg : HumanBodyBones.RightUpperLeg); var k = P(L ? HumanBodyBones.LeftLowerLeg : HumanBodyBones.RightLowerLeg); var a = P(L ? HumanBodyBones.LeftFoot : HumanBodyBones.RightFoot); return 180f - Vector3.Angle(h - k, a - k); };
        var poses = new List<(string name, float hipDeg, float kneeDeg)> { ("stand", 0, 0), ("hip30", 30, 0), ("hip60", 60, 0), ("hip90", 90, 0), ("knee30", 0, 30), ("knee45", 0, 45), ("knee60", 0, 60), ("knee90", 0, 90), ("knee110", 0, 110), ("knee130", 0, 130), ("hip45_knee45", 45, 45), ("hip60_knee60", 60, 60), ("sit", 90, 90), ("hip90_knee45", 90, 45), ("crouch", 105, 135), ("deep_crouch", 105, 145) };
        var onlyPoses = AFCapture.Arg("-afPoses", "");
        if (onlyPoses != "") { var keep = onlyPoses.Split(','); poses = poses.Where(q => keep.Contains(q.name)).ToList(); }
        var rows = new List<object>();
        var driveCtrlPath = AFCapture.Arg("-afFxController", "");
        AnimatorController driveCtrl = driveCtrlPath == "" ? null : AssetDatabase.LoadAssetAtPath<AnimatorController>(driveCtrlPath);
        var toggleOff = AFCapture.Arg("-afToggleOff", "").Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
        foreach (var smr in go.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            foreach (var tn in toggleOff) { int bi = smr.sharedMesh.GetBlendShapeIndex(tn); if (bi >= 0) smr.SetBlendShapeWeight(bi, 100f); }
        foreach (var ps in poses)
        {
            var m = (float[])rest.muscles.Clone();
            var row = new Dictionary<string, object> { { "pose", ps.name }, { "target_hip_deg", ps.hipDeg }, { "target_knee_deg", ps.kneeDeg } };
            var solves = new List<string>(); bool allMet = true;
            foreach (bool L in new[] { true, false })
            {
                string side = L ? "Left" : "Right";
                var baseP = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = (float[])m.Clone() };
                handler.SetHumanPose(ref baseP);
                if (ps.hipDeg > 0) { var rs = SolveMuscle(handler, rest, m, mi(side + " Upper Leg Front-Back"), ps.hipDeg, () => hip(L)); m[mi(side + " Upper Leg Front-Back")] = rs.muscle; allMet &= rs.Met; solves.Add(side + " hip: " + rs); }
                baseP = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = (float[])m.Clone() };
                handler.SetHumanPose(ref baseP);
                if (ps.kneeDeg > 0) { var rs = SolveMuscle(handler, rest, m, mi(side + " Lower Leg Stretch"), ps.kneeDeg, () => knee(L)); m[mi(side + " Lower Leg Stretch")] = rs.muscle; allMet &= rs.Met; solves.Add(side + " knee: " + rs); }
            }
            var fin = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = m };
            handler.SetHumanPose(ref fin);
            row["solver"] = solves; row["pose_met"] = (ps.hipDeg == 0 && ps.kneeDeg == 0) ? (object)"REST (not solved: this is the bind pose, not zero flexion)" : allMet;   // false = at least one requested angle was not reached within 0.25 deg: this pose is NOT a passing test
            row["hip_flexion_deg_left"] = hip(true); row["hip_flexion_deg_right"] = hip(false); row["knee_flexion_deg_left"] = knee(true); row["knee_flexion_deg_right"] = knee(false);
            row["pose_met_scope"] = "scalar angle targets only; not knee direction, deformation or VR motion";
            if (driveCtrl != null)
            {
                // the FX correctives as the avatar would run them: marker distance -> proximity (the receiver's formula) -> animator float -> controller -> blend-shape weights
                var weights = new Dictionary<string, float>();
                var snds = go.GetComponentsInChildren<Transform>(true).Where(t => t.name.StartsWith("AFC_") && t.name.EndsWith("_S")).ToList();
                var prox = new Dictionary<string, float>();
                foreach (var sT in snds)
                {
                    string par = sT.name.Substring(4, sT.name.Length - 6);
                    var rT = go.GetComponentsInChildren<Transform>(true).First(t => t.name == "AFC_" + par + "_R");
                    var cs = sT.GetComponent<VRCContactSender>(); var cr = rT.GetComponent<VRCContactReceiver>();
                    prox[par] = Mathf.Max(0f, 1f - Mathf.Max(0f, Vector3.Distance(sT.position, rT.position) - cs.radius) / cr.radius);
                }
                var keptCtrl = anim.runtimeAnimatorController; var keptAv = anim.avatar;
                anim.cullingMode = AnimatorCullingMode.AlwaysAnimate; anim.avatar = null; anim.runtimeAnimatorController = driveCtrl; anim.Rebind();
                foreach (var kv in prox) anim.SetFloat(kv.Key, kv.Value);
                foreach (var tn in toggleOff) if (tn.StartsWith("Toggle_") && tn.EndsWith("_off")) anim.SetBool(tn.Substring(0, tn.Length - 4), false);
                anim.Update(0.05f); anim.Update(0.05f);
                foreach (var smr in go.GetComponentsInChildren<SkinnedMeshRenderer>(true))
                    for (int bi = 0; bi < smr.sharedMesh.blendShapeCount; bi++) { var bn = smr.sharedMesh.GetBlendShapeName(bi); if (bn.StartsWith("Corr_")) weights[smr.name + "/" + bn] = smr.GetBlendShapeWeight(bi); }
                anim.runtimeAnimatorController = keptCtrl; anim.avatar = keptAv; anim.Rebind();
                handler.SetHumanPose(ref fin);
                foreach (var smr in go.GetComponentsInChildren<SkinnedMeshRenderer>(true))
                    foreach (var kv in weights) if (kv.Key.StartsWith(smr.name + "/")) { int bi = smr.sharedMesh.GetBlendShapeIndex(kv.Key.Substring(smr.name.Length + 1)); if (bi >= 0) smr.SetBlendShapeWeight(bi, kv.Value); }
                row["driven_proximity"] = string.Join(", ", prox.Select(kv => kv.Key + "=" + kv.Value.ToString("0.000")));
                row["driven_weights"] = string.Join(", ", weights.Where(kv => kv.Value > 0.5f).Select(kv => kv.Key.Substring(kv.Key.IndexOf('/') + 1) + "=" + kv.Value.ToString("0")));
            }
            row["leg_motion"] = CaptureLegMotion(anim);
            var b = AFCapture.Bnds(go);
            foreach (var view in new[] { ("side", new Vector3(-1, 0.05f, 0)), ("threeq", new Vector3(-0.6f, 0.15f, 0.8f)), ("back_side", new Vector3(-0.7f, 0.1f, -0.7f)) })
            {
                var d = Quaternion.LookRotation(front, Vector3.up) * view.Item2.normalized;
                var c = new Vector3(b.center.x, 0.80f, b.center.z);
                float dist = 0.80f / Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad);
                cam.transform.position = c + d * dist; cam.transform.LookAt(c);
                AFCapture.Save(cam, Path.Combine(outDir, ps.name + "_" + view.Item1 + ".png"), 520, 620);
            }
            rows.Add(row);
        }
        log["convention"] = "hip_flexion = angle of thigh (hip->knee) from straight down, + toward the front; knee_flexion = 180 - angle(hip-knee, ankle-knee); sagittal plane = (up, front)";
        log["fx_controller"] = driveCtrlPath;
        log["toggles_off"] = toggleOff.ToList();
        handler.SetHumanPose(ref rest);
        log["rest_angles_deg"] = "hip L " + hip(true).ToString("0.0") + " R " + hip(false).ToString("0.0") + ", knee L " + knee(true).ToString("0.0") + " R " + knee(false).ToString("0.0") + " (the resting pose is NOT zero)";
        log["poses"] = rows;
        log["leg_direction_status"] = "UNVERIFIED: raw bone observations require an independent direction profile";
        log["motion_source"] = "synthetic HumanPose targets; not a VRChat locomotion animation or runtime IK";
    }
}
