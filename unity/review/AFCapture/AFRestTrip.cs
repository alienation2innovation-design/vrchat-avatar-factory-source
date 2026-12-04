// DIAGNOSTIC, read-only (2026-11-07): why does the Humanoid not hold the imported rest?  On the exact prefab, nothing saved and no asset written:
//   1. get_only        HumanPoseHandler.GetHumanPose alone (should move nothing)
//   2. set_rest        GetHumanPose then SetHumanPose with the pose just read (the path every AFGarment capture takes)
//   3. set_rest_twice  the same again from the result of (2): is the round trip a projection (stable after one pass) or a drift?
//   4. rebind          Animator.Rebind() alone
//   5. own_controller  ordinary Animator evaluation with the prefab's own controller (Rebind + Update), no pose helper
//   6. rest_clip       ordinary Animator evaluation of an in-memory Humanoid clip holding the rest muscles (what a played idle that holds rest does)
//   7. empty_state     ordinary Animator evaluation of an in-memory controller whose one state has no motion
//   8. widened limits  a CONTROLLED HYPOTHESIS: the same round trip through an in-memory Avatar whose leg (or all) muscle limits are widened (x1.5, x3); widening is not assumed to be a fix
// Each step is measured from the restored rest: every transform (local degrees / millimetres, and for Humanoid bones the change split into twist about the bone's own length and swing), and the skin of every
// SkinnedMeshRenderer three ways: an independent linear-blend skinning computed here (bones x bindposes x weights), Unity's BakeMesh on the same renderer, and BakeMesh on a FRESH instance of the prefab given the
// same local transforms (never rebound), so a stale bake cannot pass for skinning.  Displacements are reported in world space and relative to the Hips (a root move is not a leg change), per renderer, per
// dominant bone (region), and for the worst vertices.  Leg readings (AFLegs.CaptureLegMotion) before and after.  Muscles beyond their range and the Avatar's limits are listed.
//   Unity.exe -projectPath P -executeMethod AFRestTrip.Run -afCaptureOut DIR -afPrefab Assets/...prefab [-afNoImages 1]
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class AFRestTrip
{
    public static void Run()
    {
        var outDir = AFCapture.Arg("-afCaptureOut", "afresttrip");
        Directory.CreateDirectory(outDir);
        var log = new Dictionary<string, object>();
        log["capture_tools_loaded"] = AFCapture.ToolIdentity();
        log["compiled_tools"] = AFCapture.CompiledTools();
        int code = 0;
        try { AFCapture.RequireCompiled(); Inner(outDir, log); }
        catch (Exception e) { File.WriteAllText(Path.Combine(outDir, "ERROR.txt"), e.ToString()); code = 1; }
        File.WriteAllText(Path.Combine(outDir, "resttrip.json"), AFCapture.MiniJson(log));
        AFCapture.WriteDone(outDir, code, "DIAGNOSTIC_IN_MEMORY");
        EditorApplication.Exit(code);
    }

    static GameObject go, fresh;
    static Animator anim;
    static Transform[] all, allFresh;
    static SkinnedMeshRenderer[] smrs, smrsFresh;
    static Dictionary<Transform, (Vector3, Quaternion, Vector3)> restLocal;
    static List<Vector3[]> lbsRest, bakeRest, freshRest;
    static int[][] dominant;
    static Transform hips;

    static void Restore() { foreach (var kv in restLocal) { kv.Key.localPosition = kv.Value.Item1; kv.Key.localRotation = kv.Value.Item2; kv.Key.localScale = kv.Value.Item3; } }

    static Vector3[] Lbs(SkinnedMeshRenderer s)
    {
        var mesh = s.sharedMesh; var v = mesh.vertices; var bw = mesh.boneWeights; var bp = mesh.bindposes; var bones = s.bones; var o = new Vector3[v.Length];
        var M = new Matrix4x4[bp.Length]; for (int b = 0; b < bp.Length; b++) M[b] = (bones[b] != null ? bones[b].localToWorldMatrix : Matrix4x4.identity) * bp[b];
        for (int i = 0; i < v.Length; i++) { var w = bw[i]; o[i] = M[w.boneIndex0].MultiplyPoint3x4(v[i]) * w.weight0 + M[w.boneIndex1].MultiplyPoint3x4(v[i]) * w.weight1 + M[w.boneIndex2].MultiplyPoint3x4(v[i]) * w.weight2 + M[w.boneIndex3].MultiplyPoint3x4(v[i]) * w.weight3; }
        return o;
    }

    static Vector3[] Bake(SkinnedMeshRenderer s)
    {
        var m = new Mesh(); s.BakeMesh(m, true); var v = m.vertices; UnityEngine.Object.DestroyImmediate(m);
        var M = Matrix4x4.TRS(s.transform.position, s.transform.rotation, Vector3.one);
        for (int i = 0; i < v.Length; i++) v[i] = M.MultiplyPoint3x4(v[i]);
        return v;
    }

    static void CopyToFresh() { for (int i = 0; i < all.Length; i++) { allFresh[i].localPosition = all[i].localPosition; allFresh[i].localRotation = all[i].localRotation; allFresh[i].localScale = all[i].localScale; } }

    static Dictionary<string, object> Measure(string label, string outDir, bool dump)
    {
        var res = new Dictionary<string, object>();
        // transforms
        var bones = new Dictionary<string, object>(); var humanOf = new Dictionary<Transform, string>();
        foreach (HumanBodyBones hb in Enum.GetValues(typeof(HumanBodyBones))) { if (hb == HumanBodyBones.LastBone) continue; var t = anim.GetBoneTransform(hb); if (t != null) humanOf[t] = hb.ToString(); }
        foreach (var kv in restLocal)
        {
            var x = kv.Key; float dd = Quaternion.Angle(x.localRotation, kv.Value.Item2), dm = (x.localPosition - kv.Value.Item1).magnitude * 1000f;
            if (dd < 0.05f && dm < 0.05f) continue;
            var row = new Dictionary<string, object> { { "local_deg", dd }, { "local_mm", dm } };
            if (humanOf.ContainsKey(x))
            {
                row["humanoid"] = humanOf[x];
                // the change in the bone's own frame, split into twist about its length (toward its first child) and the remaining swing
                var delta = Quaternion.Inverse(kv.Value.Item2) * x.localRotation;
                var child = x.childCount > 0 ? Enumerable.Range(0, x.childCount).Select(i => x.GetChild(i)).OrderByDescending(c => humanOf.ContainsKey(c) ? 1 : 0).First() : null;
                if (child != null && child.localPosition.sqrMagnitude > 1e-10f)
                {
                    var axis = child.localPosition.normalized; var r = new Vector3(delta.x, delta.y, delta.z); var p = Vector3.Project(r, axis);
                    var twist = new Quaternion(p.x, p.y, p.z, delta.w); float tn = Mathf.Sqrt(twist.x * twist.x + twist.y * twist.y + twist.z * twist.z + twist.w * twist.w);
                    if (tn > 1e-8f) { twist = new Quaternion(twist.x / tn, twist.y / tn, twist.z / tn, twist.w / tn); var swing = delta * Quaternion.Inverse(twist);
                        float ta = Quaternion.Angle(Quaternion.identity, twist); if (Vector3.Dot(new Vector3(twist.x, twist.y, twist.z), axis) < 0) ta = -ta;
                        row["twist_about_length_deg"] = ta; row["swing_deg"] = Quaternion.Angle(Quaternion.identity, swing);
                        float ang; Vector3 sax; swing.ToAngleAxis(out ang, out sax); row["swing_axis_local"] = new List<object> { sax.x, sax.y, sax.z }; }
                }
            }
            bones[x.name] = row;
        }
        res["transforms_moved"] = bones;
        // skin
        CopyToFresh();
        var hipsM = hips.worldToLocalMatrix; var per = new Dictionary<string, object>(); float worstW = 0f, worstH = 0f, worstAgree = 0f, worstFresh = 0f;
        for (int s = 0; s < smrs.Length; s++)
        {
            var r = smrs[s]; if (!r.gameObject.activeInHierarchy && !r.enabled) continue;
            var L = Lbs(r); var B = Bake(r); var F = Bake(smrsFresh[s]);
            int n = L.Length; var dw = new float[n]; var dh = new float[n]; float agree = 0f, fagree = 0f;
            for (int i = 0; i < n; i++)
            {
                dw[i] = (L[i] - lbsRest[s][i]).magnitude;
                dh[i] = (hipsM.MultiplyPoint3x4(L[i]) - restHipsInv.MultiplyPoint3x4(lbsRest[s][i])).magnitude;
                if (i < B.Length) agree = Mathf.Max(agree, ((B[i] - bakeRest[s][i]) - (L[i] - lbsRest[s][i])).magnitude);
                if (i < F.Length) fagree = Mathf.Max(fagree, ((F[i] - freshRest[s][i]) - (L[i] - lbsRest[s][i])).magnitude);
            }
            int wi = 0; for (int i = 1; i < n; i++) if (dw[i] > dw[wi]) wi = i;
            int hi = 0; for (int i = 1; i < n; i++) if (dh[i] > dh[hi]) hi = i;
            var sorted = dw.OrderBy(x => x).ToArray(); float p95 = n > 0 ? sorted[(int)(0.95 * (n - 1))] : 0f;
            var region = new Dictionary<string, object>();
            foreach (var g in Enumerable.Range(0, n).GroupBy(i => dominant[s][i]))
            {
                float mx = 0f, mh = 0f; int c5 = 0; foreach (var i in g) { mx = Mathf.Max(mx, dw[i]); mh = Mathf.Max(mh, dh[i]); if (dw[i] > 0.005f) c5++; }
                if (mx < 0.0005f) continue;
                var bn = r.bones[g.Key] != null ? r.bones[g.Key].name : "null";
                region[bn] = new Dictionary<string, object> { { "vertices", g.Count() }, { "max_mm", mx * 1000f }, { "max_hips_relative_mm", mh * 1000f }, { "over_5mm", c5 } };
            }
            var top = Enumerable.Range(0, n).OrderByDescending(i => dw[i]).Take(12).Select(i => (object)new Dictionary<string, object> { { "vertex", i }, { "mm", dw[i] * 1000f }, { "hips_relative_mm", dh[i] * 1000f },
                { "dominant_bone", r.bones[dominant[s][i]] != null ? r.bones[dominant[s][i]].name : "null" }, { "rest_world", new List<object> { lbsRest[s][i].x, lbsRest[s][i].y, lbsRest[s][i].z } } }).ToList();
            per[r.name] = new Dictionary<string, object> { { "vertices", n }, { "max_mm", dw[wi] * 1000f }, { "max_vertex", wi }, { "max_hips_relative_mm", dh[hi] * 1000f }, { "max_hips_relative_vertex", hi },
                { "p95_mm", p95 * 1000f }, { "over_5mm", dw.Count(x => x > 0.005f) }, { "over_10mm", dw.Count(x => x > 0.010f) },
                { "bake_disagrees_with_independent_mm", agree * 1000f }, { "fresh_instance_bake_disagrees_mm", fagree * 1000f }, { "by_dominant_bone", region }, { "worst_vertices", top } };
            worstW = Mathf.Max(worstW, dw[wi]); worstH = Mathf.Max(worstH, dh[hi]); worstAgree = Mathf.Max(worstAgree, agree); worstFresh = Mathf.Max(worstFresh, fagree);
            if (dump)
            {
                var dd = Path.Combine(outDir, "dump"); Directory.CreateDirectory(dd);
                var b = new byte[n * 16]; for (int i = 0; i < n; i++) { Buffer.BlockCopy(BitConverter.GetBytes(lbsRest[s][i].x), 0, b, i * 16, 4); Buffer.BlockCopy(BitConverter.GetBytes(lbsRest[s][i].y), 0, b, i * 16 + 4, 4); Buffer.BlockCopy(BitConverter.GetBytes(lbsRest[s][i].z), 0, b, i * 16 + 8, 4); Buffer.BlockCopy(BitConverter.GetBytes(dh[i]), 0, b, i * 16 + 12, 4); }
                File.WriteAllBytes(Path.Combine(dd, label + "_" + s + ".f32"), b);
            }
        }
        res["skin"] = per;
        res["skin_max_mm"] = worstW * 1000f; res["skin_max_hips_relative_mm"] = worstH * 1000f;
        res["bake_disagrees_with_independent_mm"] = worstAgree * 1000f; res["fresh_instance_bake_disagrees_mm"] = worstFresh * 1000f;
        res["leg_motion"] = AFLegs.CaptureLegMotion(anim);
        return res;
    }
    static Matrix4x4 restHipsInv;

    static float[] Muscles(Avatar av) { var h = new HumanPoseHandler(av, go.transform); var p = new HumanPose(); h.GetHumanPose(ref p); return p.muscles; }

    static void Trip(Avatar av, int times) { var h = new HumanPoseHandler(av, go.transform); for (int k = 0; k < times; k++) { var p = new HumanPose(); h.GetHumanPose(ref p); h.SetHumanPose(ref p); } }

    static string ClipName(string m)
    {
        foreach (var side in new[] { "Left", "Right" })
            foreach (var f in new[] { "Thumb", "Index", "Middle", "Ring", "Little" })
            {
                if (m == side + " " + f + " Spread") return side + "Hand." + f + ".Spread";
                for (int k = 1; k <= 3; k++) if (m == side + " " + f + " " + k + " Stretched") return side + "Hand." + f + "." + k + " Stretched";
            }
        return m;
    }

    static Avatar Widened(HumanDescription hd0, float k, bool legsOnly, Dictionary<string, object> note)
    {
        var hd = hd0; var human = hd.human.ToArray(); int changed = 0;
        for (int i = 0; i < human.Length; i++)
        {
            var hn = human[i].humanName; if (legsOnly && !(hn.Contains("UpperLeg") || hn.Contains("LowerLeg") || hn.Contains("Foot") || hn.Contains("Toes"))) continue;
            int bi = Array.IndexOf(HumanTrait.BoneName, hn); if (bi < 0) continue;
            var lim = human[i].limit; Vector3 mn = lim.min, mx = lim.max;
            for (int d = 0; d < 3; d++)
            {
                int mu = HumanTrait.MuscleFromBone(bi, d); if (mu < 0) continue;
                float dmn = lim.useDefaultValues ? HumanTrait.GetMuscleDefaultMin(mu) : mn[d], dmx = lim.useDefaultValues ? HumanTrait.GetMuscleDefaultMax(mu) : mx[d];
                mn[d] = dmn * k; mx[d] = dmx * k;
            }
            if (lim.axisLength <= 0f)                                                                      // a default limit may carry no axis length: use the bone's length to its child, recorded
            {
                var bt = all.FirstOrDefault(t => t.name == human[i].boneName);
                lim.axisLength = bt != null && bt.childCount > 0 ? bt.GetChild(0).localPosition.magnitude : 0.1f; note["axis_length_set_" + hn] = lim.axisLength;
            }
            lim.min = mn; lim.max = mx; if (lim.useDefaultValues) lim.center = Vector3.zero; lim.useDefaultValues = false; human[i].limit = lim; changed++;
        }
        hd.human = human; note["bones_widened"] = changed;
        Restore();
        var av = AvatarBuilder.BuildHumanAvatar(go, hd);
        if (av == null || !av.isValid || !av.isHuman) throw new Exception("widened Avatar invalid (k=" + k + ")");
        return av;
    }

    static void Inner(string outDir, Dictionary<string, object> log)
    {
        var prefabPath = AFCapture.Arg("-afPrefab", "");
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
        if (prefab == null) throw new Exception("no prefab at " + prefabPath);
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        go = (GameObject)PrefabUtility.InstantiatePrefab(prefab); fresh = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        fresh.transform.position = go.transform.position; fresh.name = "fresh_instance";
        AFCapture.subject = go;
        anim = go.GetComponent<Animator>(); hips = anim.GetBoneTransform(HumanBodyBones.Hips);
        all = go.GetComponentsInChildren<Transform>(true); allFresh = fresh.GetComponentsInChildren<Transform>(true);
        if (all.Length != allFresh.Length) throw new Exception("the fresh instance has another hierarchy");
        smrs = go.GetComponentsInChildren<SkinnedMeshRenderer>(true); smrsFresh = fresh.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        foreach (var r in fresh.GetComponentsInChildren<Renderer>(true)) r.enabled = true;
        restLocal = all.ToDictionary(x => x, x => (x.localPosition, x.localRotation, x.localScale));
        restHipsInv = hips.worldToLocalMatrix;
        lbsRest = smrs.Select(Lbs).ToList(); bakeRest = smrs.Select(Bake).ToList(); freshRest = smrsFresh.Select(Bake).ToList();
        dominant = smrs.Select(s => s.sharedMesh.boneWeights.Select(w => { var a = new[] { (w.weight0, w.boneIndex0), (w.weight1, w.boneIndex1), (w.weight2, w.boneIndex2), (w.weight3, w.boneIndex3) }; return a.OrderByDescending(z => z.Item1).First().Item2; }).ToArray()).ToArray();
        log["prefab"] = prefabPath; log["renderers"] = smrs.Select(s => (object)new Dictionary<string, object> { { "name", s.name }, { "vertices", s.sharedMesh.vertexCount }, { "quality", s.quality.ToString() }, { "bones", s.bones.Length } }).ToList();
        var restCheck = Measure("rest_check", outDir, false); log["rest_self_check_mm"] = restCheck["skin_max_mm"];
        if ((float)restCheck["skin_max_mm"] > 0.01f) throw new Exception("the rest reading is not repeatable");

        var av = anim.avatar; var hd = av.humanDescription; var names = HumanTrait.MuscleName;
        var restPose = new HumanPose(); new HumanPoseHandler(av, go.transform).GetHumanPose(ref restPose);
        log["rest_muscles"] = Enumerable.Range(0, names.Length).ToDictionary(k => names[k], k => (object)restPose.muscles[k]);
        log["rest_muscles_beyond_unit_range"] = Enumerable.Range(0, names.Length).Where(k => Mathf.Abs(restPose.muscles[k]) > 0.98f).ToDictionary(k => names[k], k => (object)restPose.muscles[k]);
        log["avatar_parameters"] = new Dictionary<string, object> { { "upperArmTwist", hd.upperArmTwist }, { "lowerArmTwist", hd.lowerArmTwist }, { "upperLegTwist", hd.upperLegTwist }, { "lowerLegTwist", hd.lowerLegTwist },
            { "armStretch", hd.armStretch }, { "legStretch", hd.legStretch }, { "feetSpacing", hd.feetSpacing }, { "hasTranslationDoF", hd.hasTranslationDoF } };
        var lims = new Dictionary<string, object>();
        foreach (var h in hd.human)
        {
            int bi = Array.IndexOf(HumanTrait.BoneName, h.humanName); if (bi < 0) continue; var dofs = new Dictionary<string, object>();
            for (int d = 0; d < 3; d++) { int mu = HumanTrait.MuscleFromBone(bi, d); if (mu < 0) continue;
                dofs[names[mu]] = new Dictionary<string, object> { { "min", h.limit.useDefaultValues ? HumanTrait.GetMuscleDefaultMin(mu) : h.limit.min[d] }, { "max", h.limit.useDefaultValues ? HumanTrait.GetMuscleDefaultMax(mu) : h.limit.max[d] },
                    { "center", h.limit.useDefaultValues ? 0f : h.limit.center[d] }, { "rest_muscle", restPose.muscles[mu] } }; }
            lims[h.humanName] = new Dictionary<string, object> { { "bone", h.boneName }, { "default_limits", h.limit.useDefaultValues }, { "dofs", dofs } };
        }
        log["avatar_limits"] = lims;

        var steps = new Dictionary<string, object>(); log["steps"] = steps;
        Action<string, Action, bool> step = (label, act, dump) =>
        {
            Restore();
            try { act(); steps[label] = Measure(label, outDir, dump); }
            catch (Exception e) { steps[label] = new Dictionary<string, object> { { "error", e.GetType().Name + ": " + e.Message } }; }
            Restore();
        };
        step("get_only", () => { var h = new HumanPoseHandler(av, go.transform); var p = new HumanPose(); h.GetHumanPose(ref p); }, false);
        step("set_rest", () => Trip(av, 1), true);
        step("set_rest_twice", () => Trip(av, 2), false);
        var keptCtrl = anim.runtimeAnimatorController; anim.cullingMode = AnimatorCullingMode.AlwaysAnimate; anim.applyRootMotion = false;
        log["own_controller"] = keptCtrl != null ? keptCtrl.name : "none";
        step("rebind", () => anim.Rebind(), false);
        step("own_controller", () => { anim.runtimeAnimatorController = keptCtrl; anim.Rebind(); anim.Update(0f); anim.Update(0.02f); }, false);
        anim.runtimeAnimatorController = keptCtrl; anim.Rebind(); Restore();
        Func<Motion, AnimatorController> ctrlWith = m => { var c = new AnimatorController(); c.AddLayer("Base"); var st = c.layers[0].stateMachine.AddState("rest"); st.motion = m; st.writeDefaultValues = true; return c; };
        var clip = new AnimationClip(); int curves = 0;
        for (int k = 0; k < names.Length; k++) { clip.SetCurve("", typeof(Animator), ClipName(names[k]), AnimationCurve.Constant(0f, 1f, restPose.muscles[k])); curves++; }
        foreach (var (prop, v) in new[] { ("RootT.x", restPose.bodyPosition.x), ("RootT.y", restPose.bodyPosition.y), ("RootT.z", restPose.bodyPosition.z), ("RootQ.x", restPose.bodyRotation.x), ("RootQ.y", restPose.bodyRotation.y), ("RootQ.z", restPose.bodyRotation.z), ("RootQ.w", restPose.bodyRotation.w) })
            clip.SetCurve("", typeof(Animator), prop, AnimationCurve.Constant(0f, 1f, v));
        log["rest_clip"] = new Dictionary<string, object> { { "muscle_curves", curves }, { "humanMotion", clip.humanMotion } };
        step("rest_clip", () => { anim.runtimeAnimatorController = ctrlWith(clip); anim.Rebind(); anim.Update(0f); anim.Update(0.02f); }, true);
        anim.runtimeAnimatorController = keptCtrl; anim.Rebind(); Restore();
        step("empty_state", () => { anim.runtimeAnimatorController = ctrlWith(null); anim.Rebind(); anim.Update(0f); anim.Update(0.02f); }, false);
        anim.runtimeAnimatorController = keptCtrl; anim.Rebind(); Restore();
        // the controlled hypothesis: wider muscle limits in an in-memory Avatar
        var hyp = new Dictionary<string, object>(); log["limit_widening_hypothesis"] = hyp;
        foreach (var (k, legs) in new[] { (1f, true), (1.5f, true), (3f, true), (1.5f, false) })
        {
            var label = "widen_" + (legs ? "legs" : "all") + "_x" + k.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture);
            var note = new Dictionary<string, object>();
            try
            {
                var av2 = Widened(hd, k, legs, note);
                var m2 = Muscles(av2);
                note["rest_muscles_beyond_unit_range"] = Enumerable.Range(0, names.Length).Where(q => Mathf.Abs(m2[q]) > 0.98f).ToDictionary(q => names[q], q => (object)m2[q]);
                note["rest_leg_muscles"] = Enumerable.Range(0, names.Length).Where(q => names[q].Contains("Leg") || names[q].Contains("Foot") || names[q].Contains("Toes")).ToDictionary(q => names[q], q => (object)m2[q]);
                step(label, () => Trip(av2, 1), label == "widen_legs_x3.0");
                note["round_trip"] = steps[label]; steps.Remove(label);
            }
            catch (Exception e) { note["error"] = e.GetType().Name + ": " + e.Message; }
            hyp[label] = note;
        }
        // a second controlled hypothesis (2026-11-08, after widening changed nothing): the Humanoid's twist distribution.  The lost rotation is mostly twist about the thigh and the foot, and
        // upperLegTwist / lowerLegTwist decide how a leg's roll is shared between its joints.  Each variant is an in-memory Avatar with only those two numbers changed; arms are left as imported.
        var tw = new Dictionary<string, object>(); log["twist_distribution_hypothesis"] = tw;
        foreach (var (u, l) in new[] { (0.5f, 0.5f), (0f, 0f), (1f, 1f), (0f, 1f), (1f, 0f) })
        {
            var label = "twist_u" + u.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture) + "_l" + l.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture);
            var note = new Dictionary<string, object> { { "upperLegTwist", u }, { "lowerLegTwist", l } };
            try
            {
                var hd2 = hd; hd2.upperLegTwist = u; hd2.lowerLegTwist = l; Restore();
                var av2 = AvatarBuilder.BuildHumanAvatar(go, hd2);
                if (av2 == null || !av2.isValid || !av2.isHuman) throw new Exception("invalid Avatar");
                var m2 = Muscles(av2);
                note["rest_leg_muscles"] = Enumerable.Range(0, names.Length).Where(q => names[q].Contains("Leg") || names[q].Contains("Foot") || names[q].Contains("Toes")).ToDictionary(q => names[q], q => (object)m2[q]);
                step(label, () => Trip(av2, 1), true);
                note["round_trip"] = steps[label]; steps.Remove(label);
            }
            catch (Exception e) { note["error"] = e.GetType().Name + ": " + e.Message; }
            tw[label] = note;
        }
        Restore();
        log["restored_check_mm"] = Measure("restored", outDir, false)["skin_max_mm"];

        if (AFCapture.Arg("-afNoImages", "0") != "1")
        {
            fresh.SetActive(false);
            foreach (var l in new[] { (new Vector3(35, -35, 0), 1.0f), (new Vector3(25, 150, 0), 0.5f), (new Vector3(-40, 90, 0), 0.35f) })
            { var lg = new GameObject("L"); var lc = lg.AddComponent<Light>(); lc.type = LightType.Directional; lc.intensity = l.Item2; lg.transform.rotation = Quaternion.Euler(l.Item1); }
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = new Color(0.55f, 0.55f, 0.58f);
            var cam = new GameObject("Cam").AddComponent<Camera>(); cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = new Color(0.80f, 0.80f, 0.82f); cam.fieldOfView = 22; cam.nearClipPlane = 0.05f; cam.farClipPlane = 50;
            var lul = anim.GetBoneTransform(HumanBodyBones.LeftUpperLeg).position; var rul = anim.GetBoneTransform(HumanBodyBones.RightUpperLeg).position;
            Vector3 front = lul.x < rul.x ? Vector3.forward : Vector3.back; var side = Quaternion.LookRotation(front, Vector3.up) * new Vector3(-1, 0.05f, 0);
            var knee = (anim.GetBoneTransform(HumanBodyBones.LeftLowerLeg).position + anim.GetBoneTransform(HumanBodyBones.RightLowerLeg).position) * 0.5f;
            Action<string, Vector3, float, Vector3> shot = (path, c, half, dir) => { float dist = half / Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad); cam.transform.position = c + dir.normalized * dist; cam.transform.LookAt(c); AFCapture.Save(cam, path, 520, 620); };
            var b = AFCapture.Bnds(go); var whole = new Vector3(b.center.x, 0.80f, b.center.z);
            foreach (var (tag, act) in new (string, Action)[] { ("rest", new Action(() => { })), ("set_rest", new Action(() => Trip(av, 1))), ("rest_clip", new Action(() => { anim.runtimeAnimatorController = ctrlWith(clip); anim.Rebind(); anim.Update(0f); anim.Update(0.02f); })) })
            {
                Restore(); act();
                shot(Path.Combine(outDir, tag + "_front.png"), whole, 0.80f, front); shot(Path.Combine(outDir, tag + "_side.png"), whole, 0.80f, side);
                shot(Path.Combine(outDir, tag + "_legs_front.png"), knee, 0.42f, front); shot(Path.Combine(outDir, tag + "_legs_side.png"), knee, 0.42f, side);
                anim.runtimeAnimatorController = keptCtrl; anim.Rebind();
            }
            Restore();
        }
    }
}
