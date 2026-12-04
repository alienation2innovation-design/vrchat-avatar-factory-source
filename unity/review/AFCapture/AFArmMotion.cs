// DIAGNOSTIC, read-only (2026-11-08, whole-arm motion plan: C:/Users/developer/OneDrive/Avatar Handoff/2026-11-08-whole-arm-motion-plan.md).  Shoulder-to-hand poses on the exact prefab's ORIGINAL renderers;
// nothing saved, no asset written.  Differences from AFArmProbe (v1, kept unchanged):
//  * every raise / reach is SOLVED to a target in a declared body frame (right = RightUpperArm - LeftUpperArm at bind, up = world up with the pelvis fixed, forward = right x up) instead of a fixed muscle value:
//    elevation = degrees of the upper arm (UpperArm -> LowerArm) above horizontal, azimuth = degrees in the horizontal plane from straight out to the side (+ forward, - backward, > 90 across the body).
//    A pose name is what was REQUESTED; whether it was reached is the solver record (and tools/phase/arm_motion.py re-checks it from the bones).  The muscle sign never decides a direction.
//  * the shoulder (clavicle) factor is bracketed, not assumed: each raise above horizontal is captured with the Humanoid shoulder muscles at the avatar's rest value ("arm only") and again with
//    Shoulder Down-Up = +1 (the rig's own upper limit) before the arm is solved to the SAME upper-arm direction.  Neither is claimed to be VRChat's IK; the runtime shoulder lies between or elsewhere.
//  * surface evidence is Unity's own SkinnedMeshRenderer.BakeMesh at each pose (active blendshapes included) beside an independent linear-blend skinning, so the predictor can be qualified against Unity.
//  * full bone weights (4 per vertex) and bone names are dumped, so shoulder / chest / upper-arm ownership can be traced offline.
//  * fixed shoulder close-up cameras per side (front three-quarter, rear three-quarter, under-arm) beside the five whole-upper-body views; cameras never move between poses.
//   Unity.exe -projectPath P -executeMethod AFArmMotion.Run -afCaptureOut DIR -afPrefab Assets/...prefab -afSampleDir <SDK sample folder> -afArmSet shoulder|whole [-afNoImages 1]
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class AFArmMotion
{
    public static void Run()
    {
        var outDir = AFCapture.Arg("-afCaptureOut", "afarmmotion");
        Directory.CreateDirectory(outDir);
        var log = new Dictionary<string, object>();
        log["schema"] = "af-arm-motion-capture/1";
        log["capture_tools_loaded"] = AFCapture.ToolIdentity();
        log["compiled_tools"] = AFCapture.CompiledTools();
        int code = 0;
        try { AFCapture.RequireCompiled(); Inner(outDir, log); }
        catch (Exception e) { File.WriteAllText(Path.Combine(outDir, "ERROR.txt"), e.ToString()); code = 1; }
        File.WriteAllText(Path.Combine(outDir, "meta.json"), AFCapture.MiniJson(log));
        AFCapture.WriteDone(outDir, code, "DIAGNOSTIC_IN_MEMORY");
        EditorApplication.Exit(code);
    }

    static void WriteF32(string path, IEnumerable<float> xs) { var a = xs.ToArray(); var b = new byte[a.Length * 4]; Buffer.BlockCopy(a, 0, b, 0, b.Length); File.WriteAllBytes(path, b); }
    static void WriteI32(string path, int[] a) { var b = new byte[a.Length * 4]; Buffer.BlockCopy(a, 0, b, 0, b.Length); File.WriteAllBytes(path, b); }
    static List<object> V3(Vector3 v) { return new List<object> { v.x, v.y, v.z }; }
    static List<object> Q(Quaternion q) { return new List<object> { q.x, q.y, q.z, q.w }; }
    static List<object> Mat(Matrix4x4 m) { var l = new List<object>(); for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) l.Add(m[r, c]); return l; }

    static Vector3[] Lbs(SkinnedMeshRenderer s)
    {
        var mesh = s.sharedMesh; var v = mesh.vertices; var bw = mesh.boneWeights; var bp = mesh.bindposes; var bones = s.bones; var o = new Vector3[v.Length];
        var M = new Matrix4x4[bp.Length]; for (int b = 0; b < bp.Length; b++) M[b] = (bones[b] != null ? bones[b].localToWorldMatrix : Matrix4x4.identity) * bp[b];
        for (int i = 0; i < v.Length; i++) { var w = bw[i]; o[i] = M[w.boneIndex0].MultiplyPoint3x4(v[i]) * w.weight0 + M[w.boneIndex1].MultiplyPoint3x4(v[i]) * w.weight1 + M[w.boneIndex2].MultiplyPoint3x4(v[i]) * w.weight2 + M[w.boneIndex3].MultiplyPoint3x4(v[i]) * w.weight3; }
        return o;
    }

    // Unity's own skinning at the current pose, in world space.  BakeMesh(useScale: true) returns renderer-local vertices with the renderer's scale applied, so only rotation and translation remain.
    static Vector3[] Baked(SkinnedMeshRenderer s, Mesh scratch)
    {
        s.BakeMesh(scratch, true); var v = scratch.vertices; var p = s.transform.position; var r = s.transform.rotation; var o = new Vector3[v.Length];
        for (int i = 0; i < v.Length; i++) o[i] = p + r * v[i];
        return o;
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

    // The azimuth of a swinging arm wraps all the way round over the Humanoid's range, so any 1-D measure has a jump somewhere and a plain bracket search can "find" a root on the jump
    // (arm-motion-v2 / v3 cross-body).  This solver accepts only sign changes between neighbouring samples whose values differ by less than JUMP_DEG (a continuous stretch), bisects them, and
    // takes the root nearest the current muscle value.  Same statuses as AFAngleSolver; the shared solver used by the leg captures is unchanged.
    const float JUMP_DEG = 40f;
    static AFAngleSolver.Result SolveContinuous(HumanPoseHandler handler, HumanPose rest, float[] baseMuscles, int k, float target, Func<float> measure, float current)
    {
        Func<float, float> f = v => { var m = (float[])baseMuscles.Clone(); m[k] = v; var p = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = m }; handler.SetHumanPose(ref p); return measure(); };
        var r = new AFAngleSolver.Result { requested = target }; const int N = 161; var xs = new float[N]; var ys = new float[N];
        r.rangeMin = float.MaxValue; r.rangeMax = float.MinValue;
        for (int i = 0; i < N; i++) { xs[i] = -1f + 2f * i / (N - 1); ys[i] = f(xs[i]); r.rangeMin = Math.Min(r.rangeMin, ys[i]); r.rangeMax = Math.Max(r.rangeMax, ys[i]); }
        r.atMuscleZero = f(0f); int jumps = 0;
        for (int i = 0; i + 1 < N; i++)
        {
            if (Math.Abs(ys[i + 1] - ys[i]) >= JUMP_DEG) { jumps++; continue; }
            float a = ys[i] - target, b = ys[i + 1] - target; if (a * b > 0f) continue;
            float lo = xs[i], hi = xs[i + 1], flo = a;
            for (int it = 0; it < 40; it++) { float mid = 0.5f * (lo + hi), fm = f(mid) - target; if (flo * fm <= 0f) hi = mid; else { lo = mid; flo = fm; } }
            r.roots.Add(0.5f * (lo + hi));
        }
        r.monotonic = jumps == 0;
        if (r.roots.Count == 0) { int best = 0; for (int i = 1; i < N; i++) if (Math.Abs(ys[i] - target) < Math.Abs(ys[best] - target)) best = i; r.muscle = xs[best]; r.achieved = f(r.muscle); r.residual = Math.Abs(r.achieved - target); r.status = r.residual <= 0.25f ? AFAngleSolver.Reached : AFAngleSolver.Unreachable; return r; }
        r.muscle = r.roots.OrderBy(x => Math.Abs(x - current)).First(); r.achieved = f(r.muscle); r.residual = Math.Abs(r.achieved - target);
        r.status = r.residual > 0.25f ? AFAngleSolver.SolverFailed : (r.roots.Count == 1 ? AFAngleSolver.Reached : AFAngleSolver.NonMonotonicReached);
        return r;
    }

    class PoseSpec
    {
        public string name, family, shoulder = "rest"; public float elev = float.NaN, az = float.NaN, elbow = float.NaN; public Dictionary<string, float> extra = new Dictionary<string, float>(); public string why; public bool fromRest;
        public string only;                    // "Left" / "Right": only that arm is posed, the other keeps the rest muscles (targeted set: no crossing hands)
        public float shoulderFB = float.NaN;   // Shoulder Front-Back on the posed side (the cross-body bracket)
        public bool closeups;                  // add elbow and wrist close-ups that follow the posed joint
    }

    static void Inner(string outDir, Dictionary<string, object> log)
    {
        var prefabPath = AFCapture.Arg("-afPrefab", ""); var set = AFCapture.Arg("-afArmSet", "shoulder");
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
        if (prefab == null) throw new Exception("no prefab at " + prefabPath);
        log["prefab"] = prefabPath; log["arm_set"] = set;
        var sampleDir = AFCapture.Arg("-afSampleDir", "");

        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        AFCapture.subject = go;
        var anim = go.GetComponent<Animator>(); var names = HumanTrait.MuscleName;
        Func<string, int> mi = n => { int k = Array.IndexOf(names, n); if (k < 0) throw new Exception("no muscle " + n); return k; };
        var all = go.GetComponentsInChildren<Transform>(true); var bind = all.Select(t => (t, t.localPosition, t.localRotation, t.localScale)).ToList();
        Action restore = () => { foreach (var k in bind) { k.Item1.localPosition = k.Item2; k.Item1.localRotation = k.Item3; k.Item1.localScale = k.Item4; } };
        var smrs = go.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        Func<HumanBodyBones, Vector3> P = b => anim.GetBoneTransform(b).position;
        var lul = P(HumanBodyBones.LeftUpperLeg); var rul = P(HumanBodyBones.RightUpperLeg);
        if (!(lul.x < rul.x)) throw new Exception("the avatar does not face +z; the body frame would be wrong");

        // the body frame, fixed from the bind (the pelvis never moves in these poses)
        var right = (P(HumanBodyBones.RightUpperArm) - P(HumanBodyBones.LeftUpperArm)); right.y = 0f; right.Normalize();
        var up = Vector3.up; var fwd = Vector3.Cross(right, up).normalized;
        log["body_frame"] = new Dictionary<string, object> { { "right", V3(right) }, { "up", V3(up) }, { "forward", V3(fwd) },
            { "definition", "right = RightUpperArm - LeftUpperArm at bind, flattened; up = world up (pelvis fixed); forward = right x up. Elevation = upper arm above horizontal; azimuth from straight out (+forward, -backward, >90 across)" } };
        Func<bool, Vector3> outward = L => L ? -right : right;
        Func<bool, Vector3> upperDir = L => (P(L ? HumanBodyBones.LeftLowerArm : HumanBodyBones.RightLowerArm) - P(L ? HumanBodyBones.LeftUpperArm : HumanBodyBones.RightUpperArm)).normalized;
        Func<bool, float> elevation = L => Mathf.Asin(Mathf.Clamp(Vector3.Dot(upperDir(L), up), -1f, 1f)) * Mathf.Rad2Deg;
        // azimuth on [-90, 270): straight out 0, forward +90, across the chest beyond 90; a continuous measure through the cross-body range (a (-180, 180] wrap broke the cross-body solve in arm-motion-v1)
        Func<bool, float> azimuth = L => { var d = upperDir(L); var a = Mathf.Atan2(Vector3.Dot(d, fwd), Vector3.Dot(d, outward(L))) * Mathf.Rad2Deg; return a < -90f ? a + 360f : a; };
        Func<bool, float> elbowDeg = L => Vector3.Angle(P(L ? HumanBodyBones.LeftLowerArm : HumanBodyBones.RightLowerArm) - P(L ? HumanBodyBones.LeftUpperArm : HumanBodyBones.RightUpperArm),
                                                         P(L ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand) - P(L ? HumanBodyBones.LeftLowerArm : HumanBodyBones.RightLowerArm));
        Func<bool, float> clavicleElev = L => { var d = (P(L ? HumanBodyBones.LeftUpperArm : HumanBodyBones.RightUpperArm) - P(L ? HumanBodyBones.LeftShoulder : HumanBodyBones.RightShoulder)).normalized; return Mathf.Asin(Mathf.Clamp(Vector3.Dot(d, up), -1f, 1f)) * Mathf.Rad2Deg; };

        log["renderers"] = smrs.Select(s => (object)new Dictionary<string, object> { { "name", s.name }, { "vertices", s.sharedMesh.vertexCount }, { "enabled", s.enabled }, { "lossy_scale", V3(s.transform.lossyScale) },
            { "blendshapes_nonzero", Enumerable.Range(0, s.sharedMesh.blendShapeCount).Where(k => s.GetBlendShapeWeight(k) != 0f).ToDictionary(k => s.sharedMesh.GetBlendShapeName(k), k => (object)s.GetBlendShapeWeight(k)) },
            { "materials", s.sharedMaterials.Select(m => (object)(m != null ? m.name : null)).ToList() } }).ToList();
        var dd = Path.Combine(outDir, "dump"); Directory.CreateDirectory(dd);
        var dumpR = smrs.Where(s => s.enabled).ToArray();
        var dumpLog = new List<object>();
        for (int s = 0; s < dumpR.Length; s++)
        {
            var mesh = dumpR[s].sharedMesh;
            WriteI32(Path.Combine(dd, "r" + s + "_triangles.i32"), mesh.triangles);
            var bw = mesh.boneWeights;
            WriteI32(Path.Combine(dd, "r" + s + "_bw_index.i32"), bw.SelectMany(w => new[] { w.boneIndex0, w.boneIndex1, w.boneIndex2, w.boneIndex3 }).ToArray());
            WriteF32(Path.Combine(dd, "r" + s + "_bw_weight.f32"), bw.SelectMany(w => new[] { w.weight0, w.weight1, w.weight2, w.weight3 }));
            WriteF32(Path.Combine(dd, "r" + s + "_vertices.f32"), mesh.vertices.SelectMany(v => new[] { v.x, v.y, v.z }));
            WriteF32(Path.Combine(dd, "r" + s + "_bindposes.f32"), mesh.bindposes.SelectMany(m => Enumerable.Range(0, 16).Select(k => m[k % 4, k / 4])));
            var hb = new Dictionary<Transform, string>();
            foreach (HumanBodyBones h in Enum.GetValues(typeof(HumanBodyBones))) { if (h == HumanBodyBones.LastBone) continue; var t = anim.GetBoneTransform(h); if (t != null) hb[t] = h.ToString(); }
            dumpLog.Add(new Dictionary<string, object> { { "index", s }, { "name", dumpR[s].name }, { "vertices", mesh.vertexCount },
                { "bones", dumpR[s].bones.Select(b => (object)(b == null ? null : b.name)).ToList() }, { "bones_humanoid", dumpR[s].bones.Select(b => (object)(b != null && hb.ContainsKey(b) ? hb[b] : null)).ToList() } });
        }
        log["dump_renderers"] = dumpLog;
        log["dump_format"] = "per pose <name>_r<s>_baked.f32 (Unity BakeMesh, world) and <name>_r<s>_lbs.f32 (independent LBS, world): float32 xyz per vertex; <name>_r<s>_bonemats.f32: each renderer bone's localToWorld, 16 floats column-major; r<s>_vertices.f32 (mesh space), r<s>_bindposes.f32 (16 floats column-major per bone), r<s>_bw_index.i32 / r<s>_bw_weight.f32: 4 per vertex; bones by index in dump_renderers";

        var handler = new HumanPoseHandler(anim.avatar, go.transform);
        var rest = new HumanPose(); handler.GetHumanPose(ref rest);
        Func<string, float[]> clipMuscles = path =>
        {
            var c = AssetDatabase.LoadAssetAtPath<AnimationClip>(path); if (c == null) throw new Exception("no clip at " + path);
            var m = (float[])rest.muscles.Clone();
            foreach (var b in AnimationUtility.GetCurveBindings(c)) { int k = Array.IndexOf(names, b.propertyName); if (k >= 0) m[k] = AnimationUtility.GetEditorCurve(c, b).Evaluate(0f); }
            return m;
        };
        Action<float[]> setM = m => { var p = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = (float[])m.Clone() }; handler.SetHumanPose(ref p); };
        var tpose = clipMuscles(sampleDir + "/ProxyAnim/proxy_tpose.anim");
        log["muscle_limits_note"] = "solves search each muscle over [-1, 1]; UNREACHABLE means the Humanoid's own range does not contain the target";

        // solve one side's upper arm to (elevation, azimuth) by alternating 1-D solves on Arm Down-Up and Arm Front-Back; then the elbow if requested.  The azimuth solve reads the angle unwrapped around its own
        // target (target + DeltaAngle), so the measure is continuous there and its one discontinuity sits opposite the target (arm-motion-v2's cross-body solve failed on the [-90, 270) seam).
        Func<float[], bool, PoseSpec, List<object>, float[]> solveSide = (src, L, ps, slog) =>
        {
            var m = (float[])src.Clone(); var side = L ? "Left" : "Right";
            if (ps.shoulder == "max") m[mi(side + " Shoulder Down-Up")] = 1f;
            if (!float.IsNaN(ps.shoulderFB)) m[mi(side + " Shoulder Front-Back")] = ps.shoulderFB;
            foreach (var kv in ps.extra) m[mi(side + " " + kv.Key)] = kv.Value;
            AFAngleSolver.Result re = null, ra = null;
            // cross-body (azimuth beyond 90): swing across first, then height; solving height first from the T-pose leaves the arm hanging where no continuous swing reaches across (arm-motion-v4)
            bool azFirst = !float.IsNaN(ps.az) && ps.az > 90f;
            for (int it = 0; it < 4; it++)
            {
                if (azFirst && !float.IsNaN(ps.az)) { setM(m); ra = SolveContinuous(handler, rest, m, mi(side + " Arm Front-Back"), ps.az, () => ps.az + Mathf.DeltaAngle(ps.az, azimuth(L)), m[mi(side + " Arm Front-Back")]); if (ra.Met || ra.status == AFAngleSolver.Unreachable) m[mi(side + " Arm Front-Back")] = ra.muscle; }
                if (!float.IsNaN(ps.elev)) { setM(m); re = AFLegs.SolveMuscle(handler, rest, m, mi(side + " Arm Down-Up"), ps.elev, () => elevation(L)); if (re.Met || re.status == AFAngleSolver.Unreachable) m[mi(side + " Arm Down-Up")] = re.muscle; }
                if (!azFirst && !float.IsNaN(ps.az)) { setM(m); ra = SolveContinuous(handler, rest, m, mi(side + " Arm Front-Back"), ps.az, () => ps.az + Mathf.DeltaAngle(ps.az, azimuth(L)), m[mi(side + " Arm Front-Back")]); if (ra.Met || ra.status == AFAngleSolver.Unreachable) m[mi(side + " Arm Front-Back")] = ra.muscle; }
            }
            if (re != null) slog.Add(new Dictionary<string, object> { { "chain", side }, { "joint", "upper_arm_elevation" }, { "requested_deg", re.requested }, { "status", re.status }, { "muscle", re.muscle }, { "range", new List<object> { re.rangeMin, re.rangeMax } } });
            if (ra != null) slog.Add(new Dictionary<string, object> { { "chain", side }, { "joint", "upper_arm_azimuth" }, { "requested_deg", ra.requested }, { "status", ra.status }, { "muscle", ra.muscle }, { "range", new List<object> { ra.rangeMin, ra.rangeMax } } });
            if (!float.IsNaN(ps.elbow))
            {
                setM(m); var rb = AFLegs.SolveMuscle(handler, rest, m, mi(side + " Forearm Stretch"), ps.elbow, () => elbowDeg(L)); m[mi(side + " Forearm Stretch")] = rb.muscle;
                slog.Add(new Dictionary<string, object> { { "chain", side }, { "joint", "elbow" }, { "requested_deg", rb.requested }, { "status", rb.status }, { "muscle", rb.muscle } });
            }
            return m;
        };

        var specs = new List<PoseSpec>();
        specs.Add(new PoseSpec { name = "bind", family = "bind", why = "the imported bind transforms, no Humanoid pose applied (the rest round trip is rest minus bind)" });
        specs.Add(new PoseSpec { name = "rest", family = "rest", fromRest = true, why = "the avatar's rest muscles" });
        specs.Add(new PoseSpec { name = "sample_tpose", family = "reference", why = "SDK sample proxy_tpose.anim at t=0 (reference copy, not the client's pose)" });
        if (set != "targeted") {
        // lateral raise sweep in the frontal plane (azimuth 0): the intermediate frames of one movement, arm only
        foreach (var e in new[] { -45f, -20f, 0f, 30f, 60f, 80f })
            specs.Add(new PoseSpec { name = "lateral_e" + (e < 0 ? "m" + (int)-e : ((int)e).ToString()), family = "lateral_raise", elev = e, az = 0f, why = "upper arm " + e + " deg above horizontal, straight out to the side; shoulder muscles at rest" });
        foreach (var e in new[] { 30f, 60f, 80f })
            specs.Add(new PoseSpec { name = "lateral_e" + (int)e + "_shmax", family = "lateral_raise", elev = e, az = 0f, shoulder = "max", why = "as lateral_e" + (int)e + " with Shoulder Down-Up = +1, the arm re-solved to the same direction" });
        foreach (var e in new[] { 0f, 45f })
            specs.Add(new PoseSpec { name = "forward_e" + (int)e, family = "forward_reach", elev = e, az = 75f, why = "upper arm " + e + " deg up, 75 deg forward of straight out (reach in front)" });
        specs.Add(new PoseSpec { name = "forward_e45_shmax", family = "forward_reach", elev = 45f, az = 75f, shoulder = "max", why = "as forward_e45 with Shoulder Down-Up = +1" });
        specs.Add(new PoseSpec { name = "cross_e0", family = "cross_body", elev = 0f, az = 120f, why = "upper arm horizontal, 120 deg from straight out (across the chest)" });
        specs.Add(new PoseSpec { name = "backward_e0", family = "backward_reach", elev = 0f, az = -30f, why = "upper arm horizontal, 30 deg behind straight out (a direction control: must read BACKWARD)" });
        specs.Add(new PoseSpec { name = "overhead_e85", family = "overhead", elev = 85f, az = 20f, why = "upper arm 85 deg up, slightly forward; shoulder muscles at rest" });
        specs.Add(new PoseSpec { name = "overhead_e85_shmax", family = "overhead", elev = 85f, az = 20f, shoulder = "max", why = "as overhead_e85 with Shoulder Down-Up = +1" });
        if (set == "whole")
        {
            foreach (var d in new[] { 30f, 60f, 90f, 120f })
                specs.Add(new PoseSpec { name = "lateral_e0_elbow" + (int)d, family = "elbow", elev = 0f, az = 0f, elbow = d, why = "arm straight out, elbow " + d + " deg (solved geometric)" });
            foreach (var (tag, muscle) in new[] { ("forearm_twist", "Forearm Twist In-Out"), ("upperarm_twist", "Arm Twist In-Out"), ("wrist_flex", "Hand Down-Up") })
                foreach (var v in new[] { -1f, 1f })
                    specs.Add(new PoseSpec { name = "forward_e0_elbow90_" + tag + (v < 0 ? "_m1" : "_p1"), family = "combined", elev = 0f, az = 75f, elbow = 90f, extra = new Dictionary<string, float> { { muscle, v } }, why = "forward reach, elbow 90, " + muscle + " = " + v });
            specs.Add(new PoseSpec { name = "overhead_e85_elbow90_shmax", family = "combined", elev = 85f, az = 20f, elbow = 90f, shoulder = "max", why = "overhead, elbow 90, Shoulder Down-Up = +1" });
            specs.Add(new PoseSpec { name = "cross_e0_elbow90", family = "combined", elev = 0f, az = 120f, elbow = 90f, why = "across the chest, elbow 90" });
        }
        }
        if (set == "targeted")
            foreach (var sd in new[] { "Left", "Right" })
            {
                var t = sd[0].ToString();
                foreach (var e in new[] { -40f, -30f, -20f, -10f, 0f, 10f, 20f, 30f, 40f, 50f, 60f })
                    specs.Add(new PoseSpec { name = t + "_lat_e" + (e < 0 ? "m" + (int)-e : ((int)e).ToString()), family = "lateral_raise", only = sd, elev = e, az = 0f, why = sd + " arm only: lateral raise " + e + " deg, shoulder at rest (10 deg transition steps)" });
                foreach (var e in new[] { 30f, 40f, 50f, 60f, 70f, 80f })
                    specs.Add(new PoseSpec { name = t + "_lat_e" + (int)e + "_shmax", family = "lateral_raise", only = sd, elev = e, az = 0f, shoulder = "max", why = sd + " arm: lateral raise " + e + " deg with Shoulder Down-Up = +1" });
                foreach (var e in new[] { 0f, 15f, 30f, 45f, 60f })
                    specs.Add(new PoseSpec { name = t + "_fwd_e" + (int)e, family = "forward_reach", only = sd, elev = e, az = 75f, why = sd + " arm: forward reach, upper arm " + e + " deg up" });
                specs.Add(new PoseSpec { name = t + "_overhead_e85_shmax", family = "overhead", only = sd, elev = 85f, az = 20f, shoulder = "max", why = sd + " arm: overhead with Shoulder Down-Up = +1" });
                foreach (var fb in new[] { -1f, 1f })
                    foreach (var e in new[] { 0f, -20f })
                        specs.Add(new PoseSpec { name = t + "_cross_e" + (e < 0 ? "m20" : "0") + "_shfb" + (fb < 0 ? "m1" : "p1"), family = "cross_body", only = sd, elev = e, az = 120f, shoulderFB = fb,
                            why = sd + " arm: across the chest (azimuth 120) at elevation " + e + " with Shoulder Front-Back = " + fb + " (the sign that protracts is read from the bones, not assumed)" });
                foreach (var d in new[] { 15f, 30f, 45f, 60f, 75f, 90f, 105f, 120f })
                    specs.Add(new PoseSpec { name = t + "_elbow" + (int)d, family = "elbow", only = sd, elev = 0f, az = 0f, elbow = d, closeups = true, why = sd + " arm straight out, elbow " + d + " deg (15 deg transition steps)" });
                specs.Add(new PoseSpec { name = t + "_fwd_elbow90", family = "combined", only = sd, elev = 0f, az = 75f, elbow = 90f, closeups = true, why = sd + " arm: forward reach, elbow 90 (the base of the twist / wrist set)" });
                foreach (var (tag, muscle) in new[] { ("ftwist", "Forearm Twist In-Out"), ("utwist", "Arm Twist In-Out"), ("wrist", "Hand Down-Up") })
                    foreach (var v in new[] { -1f, -0.5f, 0.5f, 1f })
                        specs.Add(new PoseSpec { name = t + "_fwd_elbow90_" + tag + (v < 0 ? "_m" : "_p") + ((int)(Math.Abs(v) * 10)).ToString("00"), family = tag == "wrist" ? "wrist" : "twist", only = sd, elev = 0f, az = 75f, elbow = 90f, closeups = true,
                            extra = new Dictionary<string, float> { { muscle, v } }, why = sd + " arm: forward reach, elbow 90, " + muscle + " = " + v });
            }
        specs.Add(new PoseSpec { name = "return_rest", family = "rest", fromRest = true, why = "the rest muscles again after every other pose (return to rest)" });

        // cameras, fixed for every pose, from the bind
        restore();
        var chest = P(HumanBodyBones.Chest); var centre = new Vector3(0f, chest.y + 0.08f, chest.z); float half = 0.70f;
        var views = new List<(string, Vector3, Vector3, float)> { ("front", centre, new Vector3(0, 0.05f, 1), half), ("back", centre, new Vector3(0, 0.05f, -1), half), ("left", centre, new Vector3(-1, 0.05f, 0), half),
            ("right", centre, new Vector3(1, 0.05f, 0), half), ("top", centre, new Vector3(0, 1f, 0.12f), half) };
        foreach (bool L in new[] { true, false })
        {
            var sh = P(L ? HumanBodyBones.LeftUpperArm : HumanBodyBones.RightUpperArm); var o = L ? -right : right; var tag = L ? "L" : "R";
            views.Add(("shoulder" + tag + "_front34", sh, (o * 0.8f + fwd + up * 0.15f), 0.24f));
            views.Add(("shoulder" + tag + "_back34", sh, (o * 0.8f - fwd + up * 0.15f), 0.24f));
            views.Add(("shoulder" + tag + "_under", sh + Vector3.down * 0.05f, (o * 0.6f + fwd * 0.5f - up * 0.9f), 0.26f));
        }
        bool images = AFCapture.Arg("-afNoImages", "0") != "1"; Camera cam = null; const int IW = 760, IH = 620;
        if (images)
        {
            foreach (var l in new[] { (new Vector3(35, -35, 0), 1.0f), (new Vector3(25, 150, 0), 0.5f), (new Vector3(-40, 90, 0), 0.35f), (new Vector3(-60, 0, 0), 0.25f) })
            { var lg = new GameObject("L"); var lc = lg.AddComponent<Light>(); lc.type = LightType.Directional; lc.intensity = l.Item2; lg.transform.rotation = Quaternion.Euler(l.Item1); }
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = new Color(0.55f, 0.55f, 0.58f);
            cam = new GameObject("Cam").AddComponent<Camera>(); cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = new Color(0.80f, 0.80f, 0.82f); cam.fieldOfView = 30; cam.nearClipPlane = 0.02f; cam.farClipPlane = 50; cam.aspect = IW / (float)IH;
        }
        log["cameras"] = views.Select(v => (object)new Dictionary<string, object> { { "name", v.Item1 }, { "target", V3(v.Item2) }, { "direction", V3(v.Item3.normalized) }, { "half_height_m", v.Item4 } }).ToList();

        var scratch = new Mesh();
        var rows = new List<object>(); log["poses"] = rows;
        float[] tposeSolvedBase = tpose;
        foreach (var ps in specs)
        {
            restore();
            float[] m; var slog = new List<object>();
            if (ps.family == "bind") m = null;
            else if (ps.fromRest) m = (float[])rest.muscles.Clone();
            else if (ps.family == "reference") m = (float[])tpose.Clone();
            else
            {
                m = (float[])tpose.Clone();
                foreach (bool L in new[] { true, false })
                {
                    var sd = L ? "Left" : "Right";
                    if (ps.only != null && ps.only != sd)
                    {   // the other arm keeps its rest muscles
                        for (int k = 0; k < names.Length; k++) if (names[k].StartsWith(sd + " ") && (names[k].Contains("Shoulder") || names[k].Contains("Arm") || names[k].Contains("Forearm") || names[k].Contains("Hand"))) m[k] = rest.muscles[k];
                        continue;
                    }
                    m = solveSide(m, L, ps, slog);
                }
            }
            if (m != null) setM(m);
            var row = Bones(anim); row["name"] = ps.name; row["family"] = ps.family; row["shoulder_variant"] = ps.shoulder; row["requested"] = ps.why;
            row["target"] = new Dictionary<string, object> { { "elevation_deg", float.IsNaN(ps.elev) ? null : (object)ps.elev }, { "azimuth_deg", float.IsNaN(ps.az) ? null : (object)ps.az }, { "elbow_deg", float.IsNaN(ps.elbow) ? null : (object)ps.elbow } };
            row["solve"] = slog;
            row["achieved"] = new[] { true, false }.ToDictionary(L => L ? "Left" : "Right", L => (object)new Dictionary<string, object> { { "elevation_deg", elevation(L) }, { "azimuth_deg", azimuth(L) }, { "elbow_deg", elbowDeg(L) }, { "clavicle_elevation_deg", clavicleElev(L) },
                { "palm_width_dir", V3((P(L ? HumanBodyBones.LeftIndexProximal : HumanBodyBones.RightIndexProximal) - P(L ? HumanBodyBones.LeftLittleProximal : HumanBodyBones.RightLittleProximal)).normalized) },
                { "wrist_deg", Vector3.Angle(P(L ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand) - P(L ? HumanBodyBones.LeftLowerArm : HumanBodyBones.RightLowerArm), P(L ? HumanBodyBones.LeftMiddleProximal : HumanBodyBones.RightMiddleProximal) - P(L ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand)) } });
            row["only"] = ps.only;
            var hp = new HumanPose(); handler.GetHumanPose(ref hp);
            row["arm_muscles_read_back"] = Enumerable.Range(0, names.Length).Where(k => names[k].Contains("Arm") || names[k].Contains("Forearm") || names[k].Contains("Shoulder") || names[k].Contains("Hand Down") || names[k].Contains("Hand In")).ToDictionary(k => names[k], k => (object)hp.muscles[k]);
            var dev = new List<object>();
            for (int s = 0; s < dumpR.Length; s++)
            {
                var bk = Baked(dumpR[s], scratch); var lb = Lbs(dumpR[s]);
                WriteF32(Path.Combine(dd, ps.name + "_r" + s + "_baked.f32"), bk.SelectMany(v => new[] { v.x, v.y, v.z }));
                if (set != "targeted") WriteF32(Path.Combine(dd, ps.name + "_r" + s + "_lbs.f32"), lb.SelectMany(v => new[] { v.x, v.y, v.z }));
                WriteF32(Path.Combine(dd, ps.name + "_r" + s + "_bonemats.f32"), dumpR[s].bones.SelectMany(b => { var mm = b != null ? b.localToWorldMatrix : Matrix4x4.identity; return Enumerable.Range(0, 16).Select(k => mm[k % 4, k / 4]); }));
                float mx = 0f; for (int i = 0; i < bk.Length; i++) mx = Math.Max(mx, (bk[i] - lb[i]).magnitude);
                dev.Add(new Dictionary<string, object> { { "renderer", s }, { "max_baked_minus_lbs_m", mx } });
            }
            row["baked_vs_lbs"] = dev;
            if (images)
            {
                var shots = new Dictionary<string, object>();
                var poseViews = views.Where(v => ps.only == null || v.Item1 == "front" || v.Item1 == "back" || v.Item1.StartsWith("shoulder" + ps.only[0])).ToList();
                if (ps.closeups)
                    foreach (bool L in new[] { true, false })
                    {
                        if (ps.only != null && ps.only != (L ? "Left" : "Right")) continue;
                        var t = L ? "L" : "R"; var o = outward(L);
                        var el = P(L ? HumanBodyBones.LeftLowerArm : HumanBodyBones.RightLowerArm); var wr = P(L ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand);
                        // close-ups FOLLOW the joint (target = the joint now), from fixed body-frame directions and scale, so every pose is framed alike
                        poseViews.Add(("elbow" + t + "_inner", el, fwd + up * 0.3f + o * 0.2f, 0.13f));
                        poseViews.Add(("elbow" + t + "_outer", el, -fwd + up * 0.3f + o * 0.2f, 0.13f));
                        poseViews.Add(("elbow" + t + "_top", el, up + o * 0.15f + fwd * 0.1f, 0.13f));
                        poseViews.Add(("wrist" + t + "_top", wr, up + o * 0.2f + fwd * 0.1f, 0.12f));
                        poseViews.Add(("wrist" + t + "_under", wr, -up + o * 0.2f + fwd * 0.3f, 0.12f));
                    }
                foreach (var (vn, target, dir, h) in poseViews)
                {
                    float dist = h / Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad);
                    cam.transform.position = target + dir.normalized * dist; cam.transform.LookAt(target, vn == "top" ? Vector3.forward : Vector3.up);
                    var file = ps.name + "_" + vn + ".png"; AFCapture.Save(cam, Path.Combine(outDir, file), IW, IH); shots[file] = Mat(cam.projectionMatrix * cam.worldToCameraMatrix);
                }
                row["renders_world_to_clip"] = shots;
            }
            rows.Add(row);
        }
        restore();
        if (set == "targeted") Gestures(outDir, log, go, anim, smrs.Where(x => x.enabled).ToArray(), dd, cam, IW, IH, fwd, up, right, sampleDir, Bones, Baked, scratch);
    }

    // Native hand gestures 0-7 through the avatar's ACTUAL Gesture-layer controller (the descriptor's, or the SDK default the descriptor falls back to, named as such), with the Humanoid avatar kept so
    // the clips drive the hands as Unity retargets them.  Each hand alone: from Neutral (0), set GestureLeft/Right = g with weight 1 and sample the transition at 0.05 / 0.10 / 0.20 / 0.50 s.
    // Editor evaluation of one controller, not VRChat's playable-layer stack (no base / additive / FX blend); hands framed by close-ups that follow the hand.
    static void Gestures(string outDir, Dictionary<string, object> log, GameObject go, Animator anim, SkinnedMeshRenderer[] dumpR, string dd, Camera cam, int IW, int IH, Vector3 fwd, Vector3 up, Vector3 right,
                         string sampleDir, Func<Animator, Dictionary<string, object>> Bones, Func<SkinnedMeshRenderer, Mesh, Vector3[]> Baked, Mesh scratch)
    {
        var g = new Dictionary<string, object>(); log["gestures"] = g;
        var desc = go.GetComponent<VRC.SDK3.Avatars.Components.VRCAvatarDescriptor>();
        RuntimeAnimatorController ctrl = null; string source = null;
        if (desc != null && desc.customizeAnimationLayers)
        {
            var layer = desc.baseAnimationLayers.FirstOrDefault(l => l.type == VRC.SDK3.Avatars.Components.VRCAvatarDescriptor.AnimLayerType.Gesture);
            if (!layer.isDefault && layer.animatorController != null) { ctrl = layer.animatorController; source = "descriptor Gesture layer: " + AssetDatabase.GetAssetPath(ctrl); }
        }
        if (ctrl == null)
        {
            var path = sampleDir + "/Controllers/vrc_AvatarV3HandsLayer.controller"; ctrl = AssetDatabase.LoadAssetAtPath<RuntimeAnimatorController>(path);
            source = ctrl != null ? "the descriptor's Gesture layer is default: the SDK default " + path + " (what the client uses for a default layer is assumed equal; not shown here)" : null;
        }
        g["controller"] = source;
        if (ctrl == null) { g["status"] = "UNVERIFIED: no Gesture controller could be resolved"; return; }
        var kept = anim.runtimeAnimatorController; anim.cullingMode = AnimatorCullingMode.AlwaysAnimate; anim.runtimeAnimatorController = ctrl;
        var pnames = new HashSet<string>(((UnityEditor.Animations.AnimatorController)ctrl).parameters.Select(x => x.name)); g["parameters"] = pnames.Cast<object>().ToList();
        var rows = new List<object>(); g["samples"] = rows;
        foreach (var side in new[] { "Left", "Right" })
            for (int gi = 0; gi <= 7; gi++)
            {
                anim.Rebind();
                foreach (var sd in new[] { "Left", "Right" }) { if (pnames.Contains("Gesture" + sd)) anim.SetInteger("Gesture" + sd, 0); if (pnames.Contains("Gesture" + sd + "Weight")) anim.SetFloat("Gesture" + sd + "Weight", 1f); }
                for (int k = 0; k < 10; k++) anim.Update(0.05f);
                anim.SetInteger("Gesture" + side, gi);
                float tt = 0f;
                foreach (var tgt in new[] { 0.05f, 0.10f, 0.20f, 0.50f })
                {
                    while (tt < tgt - 1e-4f) { anim.Update(0.025f); tt += 0.025f; }
                    var name = side[0] + "_gesture" + gi + "_t" + ((int)Math.Round(tgt * 1000)).ToString("000");
                    var row = Bones(anim); row["name"] = name; row["family"] = "gesture"; row["side"] = side; row["gesture"] = gi; row["t_s"] = tgt;
                    for (int s = 0; s < dumpR.Length; s++) { var bk = Baked(dumpR[s], scratch); var b = new byte[bk.Length * 12]; Buffer.BlockCopy(bk.SelectMany(v => new[] { v.x, v.y, v.z }).ToArray(), 0, b, 0, b.Length); File.WriteAllBytes(Path.Combine(dd, name + "_r" + s + "_baked.f32"), b); }
                    if (cam != null)
                    {
                        var h = anim.GetBoneTransform(side == "Left" ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand); var mid = anim.GetBoneTransform(side == "Left" ? HumanBodyBones.LeftMiddleProximal : HumanBodyBones.RightMiddleProximal);
                        var c = (h.position + mid.position) * 0.5f; var o = side == "Left" ? -right : right; var shots = new List<object>();
                        foreach (var (vn, dir) in new[] { ("palm", fwd + o * 0.3f - up * 0.2f), ("back", -fwd + o * 0.3f + up * 0.2f), ("thumbside", fwd * 0.6f + up + o * 0.2f) })
                        {
                            float dist = 0.11f / Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad); cam.transform.position = c + dir.normalized * dist; cam.transform.LookAt(c, Vector3.up);
                            var file = name + "_" + vn + ".png"; AFCapture.Save(cam, Path.Combine(outDir, file), IW, IH); shots.Add(file);
                        }
                        row["renders"] = shots;
                    }
                    rows.Add(row);
                }
            }
        anim.runtimeAnimatorController = kept; anim.Rebind();
        g["status"] = "CAPTURED: Editor evaluation of the Gesture controller alone";
    }
}
