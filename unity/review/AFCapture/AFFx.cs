// Avatar-agnostic FX wiring on a COPY of a prefab, from a JSON spec (-afFxSpec): an automatic blink layer and joint-angle-driven corrective blend shapes.
//
//   Unity.exe -projectPath P -executeMethod AFFx.Build -afFxSpec spec.json
//
// BLINK   an FX layer that loops  wait A -> blink -> wait B -> blink  (different waits, so the interval is not a metronome).  It runs in any Animator, the Editor included.  It is the blink DRIVER; it is not VRChat's own eye-look blink
//         (that needs eye bones, which this avatar does not have, and is not enabled).
// JOINTS  per joint and side: a VRCContactSender and a VRCContactReceiver (Proximity, local only, self only) on two marker transforms placed from the joint positions and the front axis, an animator float `param` written by the receiver,
//         and an FX layer with a 1D blend tree on that float: thresholds are the proximities MEASURED here, at the angles the shape keys were authored for, with every key of the joint at 100 only at its own threshold (the project's elbow mechanism).
// VERIFICATION (Editor): the avatar is posed through HumanPoseHandler to measured angles, the sphere contact geometry becomes an SDK-matched proximity surrogate, the controller is evaluated by a PlayableGraph (generic Animator: it writes
//         blend shapes only) and the weights are read back.  WHAT THIS DOES NOT PROVE: that VRChat's contact system writes the parameter (the runtime's claim; the human test checks it), eye-look blinking, speech.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;
using UnityEngine.Animations;
using UnityEngine.Playables;
using VRC.Dynamics;
using VRC.SDK3.Avatars.Components;
using VRC.SDK3.Dynamics.Contact.Components;

[Serializable] public class FxKey { public int angle; public string shape; public string[] also; public bool neutral; }   // neutral (2026-11-22): the key keeps its angle as a blend-tree threshold, so the following key still starts where it did, but its OWN shape stays at 0 (a corrective found to push cloth into skin in poses its driver cannot tell apart; its `also` rows are unaffected).  also: further shapes (a piece's own corrective rows) that are fully on at THIS key's angle and off elsewhere
[Serializable] public class FxGate { public string param; public string[] shapes; }   // shapes forced to 0 while the bool parameter is false (a piece's own toggle)
[Serializable] public class FxJoint { public string side; public string joint; public string param; public string tag; public string renderer; public FxKey[] keys; }
[Serializable] public class FxPairSample { public int ax; public int ay; public string shape; public string shape_straight; public string knee_param; public int knee_ang; public int value = 100; public int value_straight = 100; }   // value / value_straight (percent, default 100): the shape is held at a PARTIAL value at this sample, so the response between rest and a full sample can be shaped (2026-11-06: the banner raise at walking angles)   // the pose with joint X at ax degrees and joint Y at ay degrees (0 = rest): `shape` is fully on there (null = all off); with `shape_straight`, `knee_param` and `knee_ang` the sample is a 1D blend tree on that knee's contact parameter: `shape_straight` at the knee's rest proximity (a leg raised straight), `shape` at its proximity at knee_ang (a leg raised and bent)
[Serializable] public class FxPair { public string param_x; public string param_y; public string renderer; public FxPairSample[] samples; }   // a piece's rows that depend on TWO joints jointly (a banner over two thighs): a 2D blend tree over the two contact parameters
[Serializable] public class FxRamp { public string shape; public float p0; public float p1; }   // the shape is 0 at proximity p0 and 100 at p1, linear between
// PROXIMITY SHAPES (a body shape that yields where a limb approaches it; not a joint angle): one contact pair gives one float, which drives one or more shapes through linear ramps.
// sender: on `sender_bone`, `sender_along_m` from it toward `sender_toward_bone`.  receiver: parented to `receiver_bone`, placed in the avatar frame at bind pose: `receiver_side_m` toward this
// side, `receiver_front_m` forward, `receiver_height_m` above the avatar root.  expect_rest_distance_m (> 0): the centre distance the authoring application measured at rest; the build refuses when
// the distance measured here differs by more than rest_distance_tolerance_m (the placement or the import does not match what the shapes were authored against).
[Serializable] public class FxProx { public string side; public string param; public string tag; public string renderer; public string sender_bone; public string sender_toward_bone; public float sender_along_m; public float sender_radius_m; public string receiver_bone; public float receiver_side_m; public float receiver_front_m; public float receiver_height_m; public float receiver_radius_m; public float expect_rest_distance_m; public float rest_distance_tolerance_m = 0.02f; public FxRamp[] ramps; public float[] verify_values; }
[Serializable] public class FxBlink { public string mesh; public string shape; public float[] waits; public float blink_s; }
[Serializable] public class FxSpec { public string gate_param; public string prefab_in; public string prefab_out; public string dir; public string report; public FxBlink blink; public FxJoint[] joints; public FxPair[] pairs; public FxGate[] extra_gates; public FxProx[] proximity_shapes; public float receiver_radius_m; public float sender_radius_m; public float along_m; public float front_m; public int[] verify_angles; }

public static class AFFx
{
    static string PathOf(Transform t, Transform root)
    {
        var parts = new List<string>();
        for (var c = t; c != null && c != root; c = c.parent) parts.Add(c.name);
        parts.Reverse();
        return string.Join("/", parts);
    }

    public static void Build()
    {
        var rep = new List<string>(); int code = 0; string reportPath = "afx.txt";
        try
        {
            var spec = JsonUtility.FromJson<FxSpec>(File.ReadAllText(AFCapture.Arg("-afFxSpec", "afx.json")));
            reportPath = spec.report;
            Inner(spec, rep);
        }
        catch (Exception e) { rep.Add("ERROR " + e); code = 1; }
        File.WriteAllLines(reportPath, rep);
        var doneDir = AFCapture.Arg("-afCaptureOut", "");        // optional: a completion marker (run identity echoed); without it a clean exit alone is only EXITED_CLEAN_UNBOUND
        if (doneDir != "") { Directory.CreateDirectory(doneDir); AFCapture.WriteDone(doneDir, code); }
        EditorApplication.Exit(code);
    }

    static AnimationClip ConstClip(string name, float length, string path, string shape, float w, string dir)
    {
        var c = new AnimationClip { name = name };
        AnimationUtility.SetEditorCurve(c, EditorCurveBinding.FloatCurve(path, typeof(SkinnedMeshRenderer), "blendShape." + shape), AnimationCurve.Constant(0, length, w));
        AssetDatabase.CreateAsset(c, dir + "/" + name + ".anim");
        return c;
    }

    // Sphere geometry from installed SDK 3.10.4 VRC.Dynamics.dll:
    // ContactBase.InitShape maxSize=6; ShapeData.UpdateShape uses max(abs(diag(
    // inverse(root.rotation) * root.localToWorldMatrix))), transforms the centre,
    // and caps world radius at maxSize/2. This is an Editor geometry surrogate,
    // not contact delivery, permissions, tag filtering, or runtime IK evidence.
    public static float ScaledSphereProximity(float distance, float senderRadius, float receiverRadius, float senderScale, float receiverScale)
    {
        foreach (float x in new[] { distance, senderRadius, receiverRadius, senderScale, receiverScale })
            if (float.IsNaN(x) || float.IsInfinity(x)) throw new ArgumentException("non-finite contact geometry");
        if (distance < 0f || senderRadius < 0f || receiverRadius <= 0f || senderScale < 0f || receiverScale <= 0f)
            throw new ArgumentException("invalid sphere contact geometry");
        float rs = Mathf.Min(senderRadius * senderScale, 3f);
        float rr = Mathf.Min(receiverRadius * receiverScale, 3f);
        if (rr <= 0f) throw new ArgumentException("collapsed receiver sphere");
        return 1f - Mathf.Clamp01(Mathf.Max(0f, distance - rs) / rr);
    }

    static float SphereScale(Transform root)
    {
        // Match the SDK's matrix-diagonal calculation rather than assuming a
        // uniform scale or taking only the marker's localScale.
        Matrix4x4 unrotated = Matrix4x4.Rotate(Quaternion.Inverse(root.rotation)) * root.localToWorldMatrix;
        return Mathf.Max(Mathf.Abs(unrotated.m00), Mathf.Max(Mathf.Abs(unrotated.m11), Mathf.Abs(unrotated.m22)));
    }

    public static float SphereProximity(ContactBase sender, ContactBase receiver)
    {
        if (sender == null || receiver == null) throw new ArgumentException("missing contact pair");
        if (sender.shapeType != ContactBase.ShapeType.Sphere || receiver.shapeType != ContactBase.ShapeType.Sphere)
            throw new ArgumentException("Editor evaluator supports sphere pairs only");
        Transform s = sender.GetRootTransform(), r = receiver.GetRootTransform();
        float distance = Vector3.Distance(s.TransformPoint(sender.position), r.TransformPoint(receiver.position));
        return ScaledSphereProximity(distance, sender.radius, receiver.radius, SphereScale(s), SphereScale(r));
    }

    static void Inner(FxSpec spec, List<string> rep)
    {
        Directory.CreateDirectory(spec.dir);
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(spec.prefab_in);
        var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        var desc = go.GetComponent<VRCAvatarDescriptor>();
        var anim = go.GetComponent<Animator>();
        var fx = desc.baseAnimationLayers.First(l => l.type == VRCAvatarDescriptor.AnimLayerType.FX);
        var srcPath = AssetDatabase.GetAssetPath(fx.animatorController);
        var ctrlPath = spec.dir + "/FX_Combined.controller";
        AssetDatabase.DeleteAsset(ctrlPath);
        AssetDatabase.CopyAsset(srcPath, ctrlPath);
        var ctrl = AssetDatabase.LoadAssetAtPath<AnimatorController>(ctrlPath);
        rep.Add("copied FX controller " + srcPath + " -> " + ctrlPath + " (" + ctrl.layers.Length + " layers)");
        var smrs = go.GetComponentsInChildren<SkinnedMeshRenderer>(true);

        // ---------------- blink layer
        // ownership of Blink: with blink.mesh set this build owns it (an AF_Blink layer); with it empty the layer is NOT added and the descriptor's eyelid slot (VRChat's own automatic blink) is the only owner
        bool ownsBlink = spec.blink != null && !string.IsNullOrEmpty(spec.blink.mesh);
        SkinnedMeshRenderer bm = null;
        if (ownsBlink)
        {
            bm = smrs.First(s => s.name == spec.blink.mesh);
            var bpath = PathOf(bm.transform, go.transform);
            var layer = new AnimatorControllerLayer { name = "AF_Blink", defaultWeight = 1f, stateMachine = new AnimatorStateMachine { name = "AF_Blink", hideFlags = HideFlags.HideInHierarchy } };
            AssetDatabase.AddObjectToAsset(layer.stateMachine, ctrlPath);
            var blinkClip = new AnimationClip { name = "AF_Blink_clip" };
            AnimationUtility.SetEditorCurve(blinkClip, EditorCurveBinding.FloatCurve(bpath, typeof(SkinnedMeshRenderer), "blendShape." + spec.blink.shape),
                new AnimationCurve(new Keyframe(0, 0), new Keyframe(spec.blink.blink_s * 0.35f, 100), new Keyframe(spec.blink.blink_s * 0.55f, 100), new Keyframe(spec.blink.blink_s, 0)));
            AssetDatabase.CreateAsset(blinkClip, spec.dir + "/AF_Blink_clip.anim");
            var states = new List<AnimatorState>();
            for (int i = 0; i < spec.blink.waits.Length; i++)
            {
                var w = layer.stateMachine.AddState("Wait" + i); w.motion = ConstClip("AF_Wait" + i, spec.blink.waits[i], bpath, spec.blink.shape, 0f, spec.dir); w.writeDefaultValues = true;
                var b = layer.stateMachine.AddState("Blink" + i); b.motion = blinkClip; b.writeDefaultValues = true;
                states.Add(w); states.Add(b);
            }
            layer.stateMachine.defaultState = states[0];
            for (int i = 0; i < states.Count; i++)
            {
                var t = states[i].AddTransition(states[(i + 1) % states.Count]);
                t.hasExitTime = true; t.exitTime = 1f; t.duration = 0f; t.hasFixedDuration = true;
            }
            ctrl.AddLayer(layer);
            rep.Add("blink layer: waits " + string.Join("/", spec.blink.waits) + " s, blink " + spec.blink.blink_s + " s, shape " + spec.blink.shape + " on " + bpath);
        }
        else rep.Add("blink layer: NOT added (blink ownership = the descriptor's eyelid slot)");

        // ---------------- joint correctives
        var lul = anim.GetBoneTransform(HumanBodyBones.LeftUpperLeg).position; var rul = anim.GetBoneTransform(HumanBodyBones.RightUpperLeg).position;
        Vector3 front = lul.x < rul.x ? Vector3.forward : Vector3.back;
        var handler = new HumanPoseHandler(anim.avatar, go.transform);
        var rest = new HumanPose(); handler.GetHumanPose(ref rest);
        var names = HumanTrait.MuscleName;
        Func<string, int> mi = n => Array.IndexOf(names, n);
        var table = new List<string>(); var solverLog = new List<string>();
        var info = new Dictionary<string, (Transform snd, Transform rcv, float pRest, List<(int angle, float p, string shape)> pts)>();
        // ---------------- proximity shapes (placed FIRST, while the instance is still in its bind pose: no human pose has been written yet)
        var proxInfo = new Dictionary<string, (Transform snd, Transform rcv, float pRest, float d0)>();
        if (spec.proximity_shapes != null)
            foreach (var q in spec.proximity_shapes)
            {
                bool qL = q.side == "L";
                Func<string, Transform> bone = n => { Transform bt = Enum.TryParse<HumanBodyBones>(n, out var hb) ? anim.GetBoneTransform(hb) : null; return bt != null ? bt : go.GetComponentsInChildren<Transform>(true).FirstOrDefault(x => x.name == n); };   // a Humanoid bone by its enum name, else the transform of that name (a bone the Humanoid map does not use)
                Transform qsb = bone(q.sender_bone), qtb = bone(q.sender_toward_bone), qrb = bone(q.receiver_bone);
                if (qsb == null || qtb == null || qrb == null) throw new Exception(q.param + ": a bone of the proximity pair is not mapped in the Humanoid avatar");
                Vector3 sideDir = qL ? (lul - rul) : (rul - lul); sideDir.y = 0f; sideDir.Normalize();
                Vector3 qsw = qsb.position + q.sender_along_m * (qtb.position - qsb.position).normalized;
                Vector3 qrw = go.transform.position + sideDir * q.receiver_side_m + front * q.receiver_front_m + Vector3.up * q.receiver_height_m;
                var qsnd = new GameObject("AFP_" + q.param + "_S").transform; qsnd.SetParent(qsb, true); qsnd.position = qsw;
                var qrcv = new GameObject("AFP_" + q.param + "_R").transform; qrcv.SetParent(qrb, true); qrcv.position = qrw;
                var qcs = qsnd.gameObject.AddComponent<VRCContactSender>(); qcs.shapeType = ContactBase.ShapeType.Sphere; qcs.radius = q.sender_radius_m; qcs.position = Vector3.zero; qcs.collisionTags = new List<string> { q.tag };
                var qcr = qrcv.gameObject.AddComponent<VRCContactReceiver>(); qcr.shapeType = ContactBase.ShapeType.Sphere; qcr.radius = q.receiver_radius_m; qcr.position = Vector3.zero; qcr.collisionTags = new List<string> { q.tag };
                qcr.receiverType = ContactReceiver.ReceiverType.Proximity; qcr.parameter = q.param; qcr.allowSelf = true; qcr.allowOthers = false; qcr.localOnly = true;
                float qd0 = Vector3.Distance(qsw, qrw); float qpRest = SphereProximity(qcs, qcr);
                rep.Add("proximity pair " + q.param + ": sender on " + qsb.name + " at " + qsw.ToString("0.0000") + " r " + q.sender_radius_m + ", receiver on " + qrb.name + " at " + qrw.ToString("0.0000") + " R " + q.receiver_radius_m + ", rest distance_mm " + (qd0 * 1000f).ToString("0.0") + " (authored " + (q.expect_rest_distance_m * 1000f).ToString("0.0") + "), rest proximity " + qpRest.ToString("0.0000"));
                if (q.expect_rest_distance_m > 0f && Mathf.Abs(qd0 - q.expect_rest_distance_m) > q.rest_distance_tolerance_m) throw new Exception(q.param + ": rest distance " + (qd0 * 1000f).ToString("0.0") + " mm differs from the authored " + (q.expect_rest_distance_m * 1000f).ToString("0.0") + " mm by more than the tolerance");
                if (q.ramps.Any(r => qpRest > r.p0 + 1e-4f)) throw new Exception(q.param + ": a shape would already be on at rest (rest proximity " + qpRest.ToString("0.0000") + ")");
                proxInfo[q.param] = (qsnd, qrcv, qpRest, qd0);
                ctrl.AddParameter(q.param, AnimatorControllerParameterType.Float);
                var qps = ctrl.parameters; qps[qps.Length - 1].defaultFloat = qpRest; ctrl.parameters = qps;
                var qsmr = smrs.First(s => s.name == q.renderer);
                var qpath = PathOf(qsmr.transform, go.transform);
                foreach (var r in q.ramps) if (qsmr.sharedMesh.GetBlendShapeIndex(r.shape) < 0) throw new Exception(q.param + ": blend shape " + r.shape + " is not on " + q.renderer);
                var qlay = new AnimatorControllerLayer { name = "AFP_" + q.param, defaultWeight = 1f, stateMachine = new AnimatorStateMachine { name = "AFP_" + q.param, hideFlags = HideFlags.HideInHierarchy } };
                AssetDatabase.AddObjectToAsset(qlay.stateMachine, ctrlPath);
                var qtree = new BlendTree { name = "AFP_" + q.param, blendType = BlendTreeType.Simple1D, blendParameter = q.param, useAutomaticThresholds = false, hideFlags = HideFlags.HideInHierarchy };
                AssetDatabase.AddObjectToAsset(qtree, ctrlPath);
                var ths = new List<float> { 0f, 1f }; foreach (var r in q.ramps) { ths.Add(r.p0); ths.Add(r.p1); }
                ths = ths.Select(x => Mathf.Round(x * 10000f) / 10000f).Distinct().OrderBy(x => x).ToList();
                for (int i = 0; i < ths.Count; i++)
                {
                    var qc = new AnimationClip { name = "AFP_" + q.param + "_" + i };
                    foreach (var r in q.ramps) AnimationUtility.SetEditorCurve(qc, EditorCurveBinding.FloatCurve(qpath, typeof(SkinnedMeshRenderer), "blendShape." + r.shape), AnimationCurve.Constant(0, 1f / 60f, 100f * Mathf.Clamp01((ths[i] - r.p0) / (r.p1 - r.p0))));
                    AssetDatabase.CreateAsset(qc, spec.dir + "/" + qc.name + ".anim");
                    qtree.AddChild(qc, ths[i]);
                }
                var qst = qlay.stateMachine.AddState(q.param); qst.motion = qtree; qst.writeDefaultValues = true; qlay.stateMachine.defaultState = qst;
                ctrl.AddLayer(qlay);
                rep.Add("layer AFP_" + q.param + ": 1D tree, thresholds " + string.Join(", ", ths.Select(x => x.ToString("0.00"))) + "; ramps " + string.Join("; ", q.ramps.Select(r => r.shape + " " + r.p0.ToString("0.00") + "->" + r.p1.ToString("0.00"))));
            }
        foreach (var j in spec.joints)
        {
            bool L = j.side == "L";
            Transform hips = anim.GetBoneTransform(HumanBodyBones.Hips);
            Transform ul = anim.GetBoneTransform(L ? HumanBodyBones.LeftUpperLeg : HumanBodyBones.RightUpperLeg), ll = anim.GetBoneTransform(L ? HumanBodyBones.LeftLowerLeg : HumanBodyBones.RightLowerLeg), ft = anim.GetBoneTransform(L ? HumanBodyBones.LeftFoot : HumanBodyBones.RightFoot);
            Vector3 sw, rw; Transform sb, rb;
            if (j.joint == "knee") { sw = ll.position + spec.along_m * (ft.position - ll.position).normalized + spec.front_m * front; rw = ll.position + spec.along_m * (ul.position - ll.position).normalized + spec.front_m * front; sb = ll; rb = ul; }
            else { sw = ul.position + spec.along_m * (ll.position - ul.position).normalized + spec.front_m * front; rw = ul.position + spec.along_m * Vector3.up + spec.front_m * front; sb = ul; rb = hips; }
            var snd = new GameObject("AFC_" + j.param + "_S").transform; snd.SetParent(sb, true); snd.position = sw;
            var rcv = new GameObject("AFC_" + j.param + "_R").transform; rcv.SetParent(rb, true); rcv.position = rw;
            var cs = snd.gameObject.AddComponent<VRCContactSender>(); cs.shapeType = ContactBase.ShapeType.Sphere; cs.radius = spec.sender_radius_m; cs.position = Vector3.zero; cs.collisionTags = new List<string> { j.tag };
            var cr = rcv.gameObject.AddComponent<VRCContactReceiver>(); cr.shapeType = ContactBase.ShapeType.Sphere; cr.radius = spec.receiver_radius_m; cr.position = Vector3.zero; cr.collisionTags = new List<string> { j.tag };
            cr.receiverType = ContactReceiver.ReceiverType.Proximity; cr.parameter = j.param; cr.allowSelf = true; cr.allowOthers = false; cr.localOnly = true;
            Func<float> dist = () => Vector3.Distance(snd.position, rcv.position);
            Func<float> angleNow = () => j.joint == "knee" ? 180f - Vector3.Angle(ul.position - ll.position, ft.position - ll.position)
                : Mathf.Atan2(Vector3.Dot(ll.position - ul.position, front), -Vector3.Dot(ll.position - ul.position, Vector3.up)) * Mathf.Rad2Deg;
            string muscle = (L ? "Left " : "Right ") + (j.joint == "knee" ? "Lower Leg Stretch" : "Upper Leg Front-Back"); int k = mi(muscle);
            handler.SetHumanPose(ref rest);
            float pRest = SphereProximity(cs, cr);
            var pts = new List<(int, float, string)>();
            var angles = j.keys.Select(x => x.angle).Concat(spec.verify_angles).Distinct().OrderBy(a => a).ToList();
            foreach (int a in angles)
            {
                var sv = AFLegs.SolveMuscle(handler, rest, rest.muscles, k, a, angleNow);
                bool isKey = j.keys.Any(x => x.angle == a);
                if (!sv.Met && isKey) throw new Exception(j.param + ": key angle " + a + " not reached (" + sv + ")");           // a driven key must be calibrated at an angle the pose really reaches
                solverLog.Add(j.param + " " + (sv.Met ? "" : "[verification angle NOT reachable on this joint, not used] ") + sv);
                if (!sv.Met) continue;
                var m3 = (float[])rest.muscles.Clone(); m3[k] = sv.muscle; var p3 = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = m3 }; handler.SetHumanPose(ref p3);
                pts.Add((a, SphereProximity(cs, cr), j.keys.FirstOrDefault(x => x.angle == a)?.shape));
                table.Add(j.param + " angle " + a + " measured " + angleNow().ToString("0.0") + " distance_mm " + (dist() * 1000f).ToString("0.0") + " proximity " + pts.Last().Item2.ToString("0.0000"));
            }
            handler.SetHumanPose(ref rest);
            info[j.param] = (snd, rcv, pRest, pts);
            // monotonic proximity with the angle (the tree needs strictly increasing thresholds)
            var keyed = pts.Where(p => p.Item3 != null).OrderBy(p => p.Item1).ToList();
            var seq = new List<float> { pRest }; seq.AddRange(keyed.Select(p => p.Item2));
            for (int i = 1; i < seq.Count; i++) if (!(seq[i] > seq[i - 1] + 1e-4f)) throw new Exception(j.param + ": proximity does not increase with the angle (" + string.Join(", ", seq.Select(x => x.ToString("0.0000"))) + ")");
            // the FX layer: a 1D blend tree
            ctrl.AddParameter(j.param, AnimatorControllerParameterType.Float);
            var ps = ctrl.parameters; ps[ps.Length - 1].defaultFloat = pRest; ctrl.parameters = ps;
            var rpath = PathOf(smrs.First(s => s.name == j.renderer).transform, go.transform);
            var lay = new AnimatorControllerLayer { name = "AFC_" + j.param, defaultWeight = 1f, stateMachine = new AnimatorStateMachine { name = "AFC_" + j.param, hideFlags = HideFlags.HideInHierarchy } };
            AssetDatabase.AddObjectToAsset(lay.stateMachine, ctrlPath);
            // GATING INSIDE THE LAYER.  A corrective key must read 0 while the piece it belongs to is hidden (hidden pieces are collapsed; a live corrective would spread them).  The first version gated with extra LAST
            // layers whose states had Write Defaults OFF and an EMPTY Normal state: measured in Play Mode, with those layers active a toggle that was switched back ON stayed at its OFF value (Toggle_trousers_off
            // stuck at 100) and the SDK warned about mixed Write Defaults and empty clips.  Here the joint's own layer has one state per combination of the gates that apply to its keys, EVERY state with Write
            // Defaults ON and a real blend tree (the gated keys are zero in the states where their piece is hidden); transitions follow the gate parameters.  No empty state, no Write Defaults OFF, no extra layer.
            var dims = new List<(string param, HashSet<string> shapes)>();
            if (!string.IsNullOrEmpty(spec.gate_param)) dims.Add((spec.gate_param, new HashSet<string>(j.keys.Select(k => k.shape))));
            if (spec.extra_gates != null)
                foreach (var gt in spec.extra_gates)
                {
                    var hit = new HashSet<string>(j.keys.Where(k => k.also != null).SelectMany(k => k.also).Where(x => gt.shapes.Contains(x)));
                    if (hit.Count > 0) dims.Add((gt.param, hit));
                }
            int nStates = 1 << dims.Count;
            Func<string, string, int, AnimationClip> mk = (cname, onKey, mask) =>
            {
                var c = new AnimationClip { name = cname };
                Func<string, bool> gated = shape => { for (int d = 0; d < dims.Count; d++) if (((mask >> d) & 1) == 1 && dims[d].shapes.Contains(shape)) return true; return false; };
                foreach (var kk in j.keys)
                {
                    AnimationUtility.SetEditorCurve(c, EditorCurveBinding.FloatCurve(rpath, typeof(SkinnedMeshRenderer), "blendShape." + kk.shape), AnimationCurve.Constant(0, 1f / 60f, (kk.shape == onKey && !gated(kk.shape) && !kk.neutral) ? 100f : 0f));
                    if (kk.also != null) foreach (var al in kk.also) AnimationUtility.SetEditorCurve(c, EditorCurveBinding.FloatCurve(rpath, typeof(SkinnedMeshRenderer), "blendShape." + al), AnimationCurve.Constant(0, 1f / 60f, (kk.shape == onKey && !gated(al)) ? 100f : 0f));
                }
                AssetDatabase.CreateAsset(c, spec.dir + "/" + cname + ".anim"); return c;
            };
            var jstates = new AnimatorState[nStates];
            for (int mask = 0; mask < nStates; mask++)
            {
                string sfx = mask == 0 ? "" : "_m" + mask;
                var tree = new BlendTree { name = "AFC_" + j.param + sfx, blendType = BlendTreeType.Simple1D, blendParameter = j.param, useAutomaticThresholds = false, hideFlags = HideFlags.HideInHierarchy };
                AssetDatabase.AddObjectToAsset(tree, ctrlPath);
                tree.AddChild(mk(j.param + "_rest" + sfx, null, mask), pRest);
                foreach (var p in keyed) tree.AddChild(mk(j.param + "_" + p.Item1 + sfx, p.Item3, mask), p.Item2);
                string sn = mask == 0 ? j.param : j.param + "_hidden:" + string.Join("+", Enumerable.Range(0, dims.Count).Where(d => ((mask >> d) & 1) == 1).Select(d => dims[d].param));
                var st = lay.stateMachine.AddState(sn); st.motion = tree; st.writeDefaultValues = true; jstates[mask] = st;
            }
            lay.stateMachine.defaultState = jstates[0];
            for (int from = 0; from < nStates; from++)
                for (int to = 0; to < nStates; to++)
                {
                    if (from == to) continue;
                    var tr = jstates[from].AddTransition(jstates[to]); tr.hasExitTime = false; tr.duration = 0;
                    for (int d = 0; d < dims.Count; d++) tr.AddCondition(((to >> d) & 1) == 1 ? AnimatorConditionMode.IfNot : AnimatorConditionMode.If, 0, dims[d].param);
                }
            if (dims.Count > 0) rep.Add("layer AFC_" + j.param + ": " + nStates + " Write-Defaults-ON states, keys gated inside the layer by " + string.Join(", ", dims.Select(d => d.param)));
            ctrl.AddLayer(lay);
        }
        // ---------------- PAIR LAYERS.  A corrective that depends on TWO joints at once cannot be a sum of one-joint keys: the controller drives left and right keys together, so a key built for the symmetric pose is
        // arbitrary for one raised leg (measured: the banner was 14-28% behind the trousers with one leg raised, and a least-squares fit of four one-joint keys did not change it).  A pair layer is a 2D blend tree over the
        // two joints' contact parameters whose samples are the FULL targets at (rest|90|109 degrees) x (rest|90|109 degrees): the controller interpolates between measured poses, in both joints.  Same gating as the joint layers
        // (one Write-Defaults-ON state per combination of the gates that apply), no empty state.
        if (spec.pairs != null)
            foreach (var pr in spec.pairs)
            {
                var ix = info[pr.param_x]; var iy = info[pr.param_y];
                Func<(Transform, Transform, float, List<(int, float, string)>), int, float> proxAt = (ij, ang) => { if (ang == 0) return ij.Item3; var hit = ij.Item4.Where(q => q.Item1 == ang).ToList(); if (hit.Count == 0) throw new Exception("pair " + pr.param_x + "/" + pr.param_y + ": no calibrated proximity at " + ang + " degrees"); return hit[0].Item2; };
                var allShapes = pr.samples.Where(q => !string.IsNullOrEmpty(q.shape)).Select(q => q.shape).Concat(pr.samples.Where(q => !string.IsNullOrEmpty(q.shape_straight)).Select(q => q.shape_straight)).Distinct().ToList();
                var pdims = new List<(string param, HashSet<string> shapes)>();
                if (spec.extra_gates != null)
                    foreach (var gt in spec.extra_gates) { var hit = new HashSet<string>(allShapes.Where(x => gt.shapes.Contains(x))); if (hit.Count > 0) pdims.Add((gt.param, hit)); }
                var prpath = PathOf(smrs.First(sm => sm.name == pr.renderer).transform, go.transform);
                var play = new AnimatorControllerLayer { name = "AFC_Pair_" + pr.param_x + "_" + pr.param_y, defaultWeight = 1f, stateMachine = new AnimatorStateMachine { name = "AFC_Pair_" + pr.param_x + "_" + pr.param_y, hideFlags = HideFlags.HideInHierarchy } };
                AssetDatabase.AddObjectToAsset(play.stateMachine, ctrlPath);
                int pn = 1 << pdims.Count; var pstates = new AnimatorState[pn];
                var samples = pr.samples.ToList();
                if (!samples.Any(q => q.ax == 0 && q.ay == 0)) samples.Insert(0, new FxPairSample { ax = 0, ay = 0, shape = "" });
                for (int mask = 0; mask < pn; mask++)
                {
                    string sfx = mask == 0 ? "" : "_m" + mask;
                    Func<string, bool> gated = shape => { for (int d = 0; d < pdims.Count; d++) if (((mask >> d) & 1) == 1 && pdims[d].shapes.Contains(shape)) return true; return false; };
                    var tree = new BlendTree { name = "AFC_Pair_" + pr.param_x + "_" + pr.param_y + sfx, blendType = BlendTreeType.FreeformCartesian2D, blendParameter = pr.param_x, blendParameterY = pr.param_y, useAutomaticThresholds = false, hideFlags = HideFlags.HideInHierarchy };
                    AssetDatabase.AddObjectToAsset(tree, ctrlPath);
                    foreach (var sm in samples)
                    {
                        Func<string, string, float, AnimationClip> mk = (nm, on, w) =>
                        {
                            var cc = new AnimationClip { name = nm };
                            foreach (var sh in allShapes)
                                AnimationUtility.SetEditorCurve(cc, EditorCurveBinding.FloatCurve(prpath, typeof(SkinnedMeshRenderer), "blendShape." + sh), AnimationCurve.Constant(0, 1f / 60f, (sh == on && !gated(sh)) ? w : 0f));
                            AssetDatabase.CreateAsset(cc, spec.dir + "/" + cc.name + ".anim");
                            return cc;
                        };
                        var pos2 = new Vector2(proxAt(ix, sm.ax), proxAt(iy, sm.ay));
                        if (!string.IsNullOrEmpty(sm.shape_straight))
                        {
                            // a raised leg is straight or bent: the hip signal alone cannot tell them apart, so this sample is a 1D tree on the knee's own contact parameter
                            var ik = info[sm.knee_param];
                            var sub = new BlendTree { name = "AFC_Pair_knee_" + sm.knee_param + "_" + sm.ax + "_" + sm.ay + sfx, blendType = BlendTreeType.Simple1D, blendParameter = sm.knee_param, useAutomaticThresholds = false, hideFlags = HideFlags.HideInHierarchy };
                            AssetDatabase.AddObjectToAsset(sub, ctrlPath);
                            sub.AddChild(mk("AFC_Pair_" + sm.ax + "_" + sm.ay + "_straight" + sfx, sm.shape_straight, (float)sm.value_straight), proxAt(ik, 0));
                            sub.AddChild(mk("AFC_Pair_" + sm.ax + "_" + sm.ay + "_bent" + sfx, sm.shape, (float)sm.value), proxAt(ik, sm.knee_ang));
                            tree.AddChild(sub, pos2);
                        }
                        else tree.AddChild(mk("AFC_Pair_" + pr.param_x + "_" + pr.param_y + "_" + sm.ax + "_" + sm.ay + sfx, sm.shape, (float)sm.value), pos2);
                    }
                    string sn = mask == 0 ? "pair" : "pair_hidden:" + string.Join("+", Enumerable.Range(0, pdims.Count).Where(d => ((mask >> d) & 1) == 1).Select(d => pdims[d].param));
                    var st = play.stateMachine.AddState(sn); st.motion = tree; st.writeDefaultValues = true; pstates[mask] = st;
                }
                play.stateMachine.defaultState = pstates[0];
                for (int from = 0; from < pn; from++)
                    for (int to = 0; to < pn; to++)
                    {
                        if (from == to) continue;
                        var tr = pstates[from].AddTransition(pstates[to]); tr.hasExitTime = false; tr.duration = 0;
                        for (int d = 0; d < pdims.Count; d++) tr.AddCondition(((to >> d) & 1) == 1 ? AnimatorConditionMode.IfNot : AnimatorConditionMode.If, 0, pdims[d].param);
                    }
                rep.Add("pair layer " + play.name + ": 2D blend tree, " + samples.Count + " samples at the calibrated proximities " + string.Join(" ", samples.Select(q => "(" + q.ax + "," + q.ay + ")->" + proxAt(ix, q.ax).ToString("0.000") + "," + proxAt(iy, q.ay).ToString("0.000"))) + "; " + pn + " Write-Defaults-ON states");
                ctrl.AddLayer(play);
            }
        // (the old AF_CorrGate / AF_CorrGate_<toggle> layers are gone: gating is inside each joint's own layer, see above)
        EditorUtility.SetDirty(ctrl); AssetDatabase.SaveAssets();
        var layers = desc.baseAnimationLayers;
        for (int i = 0; i < layers.Length; i++) if (layers[i].type == VRCAvatarDescriptor.AnimLayerType.FX) { layers[i].animatorController = ctrl; layers[i].isDefault = false; }
        desc.baseAnimationLayers = layers; EditorUtility.SetDirty(desc);
        foreach (var l in table) rep.Add("  " + l);
        foreach (var l in solverLog) rep.Add("  solver " + l);

        // ---------------- verification: pose, proximity, controller evaluation, weights read back
        var probe = go;
        var graphAnim = anim; var savedAvatar = graphAnim.avatar;
        foreach (var j in spec.joints)
        {
            bool L = j.side == "L";
            string muscle = (L ? "Left " : "Right ") + (j.joint == "knee" ? "Lower Leg Stretch" : "Upper Leg Front-Back"); int k = mi(muscle);
            var (snd, rcv, pRest, pts) = info[j.param];
            var rr = smrs.First(s => s.name == j.renderer);
            foreach (var pt in pts.OrderBy(p => p.angle))
            {
                // pose the joint to the angle again (the same muscle search), then evaluate
                handler.SetHumanPose(ref rest);
                                Func<float> angleNow = () => { var ul = anim.GetBoneTransform(L ? HumanBodyBones.LeftUpperLeg : HumanBodyBones.RightUpperLeg); var ll = anim.GetBoneTransform(L ? HumanBodyBones.LeftLowerLeg : HumanBodyBones.RightLowerLeg); var ft = anim.GetBoneTransform(L ? HumanBodyBones.LeftFoot : HumanBodyBones.RightFoot);
                    return j.joint == "knee" ? 180f - Vector3.Angle(ul.position - ll.position, ft.position - ll.position) : Mathf.Atan2(Vector3.Dot(ll.position - ul.position, front), -Vector3.Dot(ll.position - ul.position, Vector3.up)) * Mathf.Rad2Deg; };
                var sv2 = AFLegs.SolveMuscle(handler, rest, rest.muscles, k, pt.angle, angleNow);
                if (!sv2.Met) throw new Exception(j.param + ": verification angle " + pt.angle + " not reached (" + sv2 + ")");   // only reached angles are in pts
                var m3 = (float[])rest.muscles.Clone(); m3[k] = sv2.muscle; var p3 = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = m3 }; handler.SetHumanPose(ref p3);
                float poseAngle = angleNow(); float prox = SphereProximity(snd.GetComponent<VRCContactSender>(), rcv.GetComponent<VRCContactReceiver>());
                var ctrlKept = graphAnim.runtimeAnimatorController;
                graphAnim.cullingMode = AnimatorCullingMode.AlwaysAnimate; graphAnim.enabled = true; graphAnim.avatar = null; graphAnim.runtimeAnimatorController = ctrl; graphAnim.Rebind();
                foreach (var jj in spec.joints) graphAnim.SetFloat(jj.param, jj.param == j.param ? prox : 0f);
                graphAnim.Update(0.05f); graphAnim.Update(0.05f); rep.Add("   (animator initialized " + graphAnim.isInitialized + ", layers " + graphAnim.layerCount + ", param " + j.param + "=" + graphAnim.GetFloat(j.param).ToString("0.000") + ")");
                var got = j.keys.Select(kk => kk.shape + "=" + rr.GetBlendShapeWeight(rr.sharedMesh.GetBlendShapeIndex(kk.shape)).ToString("0.0")).ToList();
                graphAnim.runtimeAnimatorController = ctrlKept; graphAnim.avatar = savedAvatar; graphAnim.Rebind();
                rep.Add("verify " + j.param + " angle " + pt.angle + " (pose measured " + poseAngle.ToString("0.0") + ") proximity " + prox.ToString("0.0000") + " -> " + string.Join(", ", got));
            }
            handler.SetHumanPose(ref rest);
        }
        if (!string.IsNullOrEmpty(spec.gate_param))
        {
            var jj0 = spec.joints[0]; var rr0 = smrs.First(sm => sm.name == jj0.renderer);
            graphAnim.cullingMode = AnimatorCullingMode.AlwaysAnimate; graphAnim.enabled = true; var ck = graphAnim.runtimeAnimatorController;
            graphAnim.avatar = null; graphAnim.runtimeAnimatorController = ctrl; graphAnim.Rebind();
            foreach (var jj in spec.joints) graphAnim.SetFloat(jj.param, 0.65f);
            graphAnim.SetBool(spec.gate_param, true); graphAnim.Update(0.05f); graphAnim.Update(0.05f);
            var onW = jj0.keys.Select(kk => kk.shape + "=" + rr0.GetBlendShapeWeight(rr0.sharedMesh.GetBlendShapeIndex(kk.shape)).ToString("0.0")).ToList();
            graphAnim.SetBool(spec.gate_param, false); graphAnim.Update(0.05f); graphAnim.Update(0.05f);
            var offW = jj0.keys.Select(kk => kk.shape + "=" + rr0.GetBlendShapeWeight(rr0.sharedMesh.GetBlendShapeIndex(kk.shape)).ToString("0.0")).ToList();
            graphAnim.runtimeAnimatorController = ck; graphAnim.avatar = savedAvatar; graphAnim.Rebind();
            rep.Add("gate check at proximity 0.65: " + spec.gate_param + "=true -> " + string.Join(", ", onW) + " ; false -> " + string.Join(", ", offW));
        }
        // STATIC WIRING AUDIT of the configured contact -> parameter -> Animator -> blend-shape path (what the Editor CAN check; the contact runtime itself only runs in the VRChat client)
        {
            var ctrlParams = ctrl.parameters.ToDictionary(pp => pp.name, pp => pp.type);
            var fxAssigned = desc.baseAnimationLayers.Where(l => l.type == VRCAvatarDescriptor.AnimLayerType.FX).Select(l => l.animatorController).FirstOrDefault() == ctrl;
            rep.Add("wiring audit: descriptor FX layer is this controller: " + fxAssigned);
            foreach (var j in spec.joints)
            {
                var (snd, rcv, _, _) = info[j.param];
                var cs = snd.GetComponent<VRCContactSender>(); var cr = rcv.GetComponent<VRCContactReceiver>();
                bool tagOk = cs.collisionTags.Intersect(cr.collisionTags).Any();
                bool prm = ctrlParams.TryGetValue(cr.parameter, out var ty) && ty == AnimatorControllerParameterType.Float;
                bool tree = ctrl.layers.Any(l => l.name == "AFC_" + j.param);
                bool shapes = j.keys.All(kk => smrs.First(sm => sm.name == j.renderer).sharedMesh.GetBlendShapeIndex(kk.shape) >= 0);
                rep.Add("wiring " + j.param + ": sender/receiver share tag " + tagOk + ", receiver Proximity " + (cr.receiverType == ContactReceiver.ReceiverType.Proximity) + ", localOnly " + cr.localOnly + ", parameter '" + cr.parameter + "' is a Float in the controller " + prm + ", blend-tree layer present " + tree + ", target shapes exist on " + j.renderer + " " + shapes);
                if (!(tagOk && prm && tree && shapes && fxAssigned)) throw new Exception(j.param + ": wiring audit FAILED");
            }
        }
        if (spec.proximity_shapes != null)
            foreach (var q in spec.proximity_shapes)
            {
                // (a) parameter -> blend tree -> blend shape, evaluated by the Animator at given parameter values (what the Editor CAN show; that the client's contact system writes the parameter is the client's part)
                var qrr = smrs.First(s => s.name == q.renderer);
                var qck = graphAnim.runtimeAnimatorController;
                graphAnim.cullingMode = AnimatorCullingMode.AlwaysAnimate; graphAnim.enabled = true; graphAnim.avatar = null; graphAnim.runtimeAnimatorController = ctrl; graphAnim.Rebind();
                string qbad = null;
                foreach (float v in (q.verify_values ?? new float[0]))
                {
                    foreach (var qq in spec.proximity_shapes) graphAnim.SetFloat(qq.param, qq.param == q.param ? v : 0f);
                    graphAnim.Update(0.05f); graphAnim.Update(0.05f);
                    var qgot = new List<string>();
                    foreach (var r in q.ramps)
                    {
                        float w = qrr.GetBlendShapeWeight(qrr.sharedMesh.GetBlendShapeIndex(r.shape)), want = 100f * Mathf.Clamp01((v - r.p0) / (r.p1 - r.p0));
                        qgot.Add(r.shape + "=" + w.ToString("0.0") + " (expected " + want.ToString("0.0") + ")");
                        if (Mathf.Abs(w - want) > 0.6f && qbad == null) qbad = q.param + ": at parameter " + v + " " + r.shape + " reads " + w + ", expected " + want;
                    }
                    rep.Add("verify " + q.param + " = " + v.ToString("0.00") + " -> " + string.Join(", ", qgot));
                }
                graphAnim.runtimeAnimatorController = qck; graphAnim.avatar = savedAvatar; graphAnim.Rebind();
                if (qbad != null) throw new Exception(qbad);
                // (b) wiring
                var qi = proxInfo[q.param];
                var qcs2 = qi.snd.GetComponent<VRCContactSender>(); var qcr2 = qi.rcv.GetComponent<VRCContactReceiver>();
                var qcp = ctrl.parameters.ToDictionary(pp => pp.name, pp => pp.type);
                bool qok = qcs2.collisionTags.Intersect(qcr2.collisionTags).Any() && qcr2.receiverType == ContactReceiver.ReceiverType.Proximity && qcp.TryGetValue(qcr2.parameter, out var qty) && qty == AnimatorControllerParameterType.Float && ctrl.layers.Any(l => l.name == "AFP_" + q.param);
                rep.Add("wiring " + q.param + ": sender/receiver share tag, receiver Proximity (allowSelf " + qcr2.allowSelf + ", localOnly " + qcr2.localOnly + "), parameter is a Float in the controller, layer present: " + qok);
                if (!qok) throw new Exception(q.param + ": wiring audit FAILED");
                // (c) the marker distance under a few Humanoid arm poses (reported only: Editor muscle poses are not client tracking)
                string qS = q.side == "L" ? "Left" : "Right";
                int kdu = mi(qS + " Arm Down-Up"), kfb = mi(qS + " Arm Front-Back"), ksh = mi(qS + " Shoulder Front-Back");
                foreach (var pz in new[] { (0.0f, 0.0f, 0.0f), (0.0f, 0.5f, 0.0f), (0.0f, 1.0f, 0.0f), (0.0f, 1.0f, 1.0f), (0.3f, 1.0f, 1.0f), (-0.5f, 1.0f, 1.0f) })
                {
                    var qm = (float[])rest.muscles.Clone(); if (kdu >= 0) qm[kdu] = pz.Item1; if (kfb >= 0) qm[kfb] = pz.Item2; if (ksh >= 0) qm[ksh] = pz.Item3;
                    var qp = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = qm }; handler.SetHumanPose(ref qp);
                    float qdd = Vector3.Distance(qi.snd.position, qi.rcv.position);
                    rep.Add("  pose sample " + q.param + ": arm down-up " + pz.Item1 + ", arm front-back " + pz.Item2 + ", shoulder front-back " + pz.Item3 + " -> distance_mm " + (qdd * 1000f).ToString("0.0") + " proximity " + SphereProximity(qcs2, qcr2).ToString("0.000"));
                }
                handler.SetHumanPose(ref rest);
            }
        if (ownsBlink)
        {
            // blink layer evaluated alone: sample the clip
            var ctrlKept2 = graphAnim.runtimeAnimatorController;
            graphAnim.cullingMode = AnimatorCullingMode.AlwaysAnimate; graphAnim.enabled = true; graphAnim.avatar = null; graphAnim.runtimeAnimatorController = ctrl; graphAnim.Rebind();
            foreach (var jj in spec.joints) graphAnim.SetFloat(jj.param, 0f);
            int bi = bm.sharedMesh.GetBlendShapeIndex(spec.blink.shape); var trace = new List<string>(); float tcur = 0;
            for (int step = 0; step < 240; step++) { graphAnim.Update(0.05f); tcur += 0.05f; float w = bm.GetBlendShapeWeight(bi); trace.Add(tcur.ToString("0.00") + "s:" + w.ToString("0")); }
            graphAnim.runtimeAnimatorController = ctrlKept2; graphAnim.avatar = savedAvatar; graphAnim.Rebind();
            rep.Add("blink trace (weight of " + spec.blink.shape + ", Animator time, only the non-zero samples): " + string.Join(" ", trace.Where(x => !x.EndsWith(":0"))));
            rep.Add("blink samples total " + trace.Count + ", non-zero " + trace.Count(x => !x.EndsWith(":0")));
        }
        else
        {
            // ownership audit: nothing in the controller may animate an eyelid blend shape the descriptor drives
            var eyeSlots = new HashSet<string> { "Blink", "Blink_L", "Blink_R", "LookUp", "LookDown" };
            var clash = new List<string>();
            foreach (var lay in ctrl.layers) foreach (var clip in lay.stateMachine.states.Select(x => x.state.motion).OfType<AnimationClip>())
                foreach (var bind in AnimationUtility.GetCurveBindings(clip)) if (bind.propertyName.StartsWith("blendShape.") && eyeSlots.Contains(bind.propertyName.Substring(11))) clash.Add(lay.name + "/" + clip.name + ":" + bind.propertyName);
            rep.Add("blink ownership audit: layers animating eyelid slots (state clips) = " + clash.Count + (clash.Count > 0 ? " " + string.Join(", ", clash) : "") + "; layer named AF_Blink present = " + ctrl.layers.Any(l => l.name == "AF_Blink"));
            if (clash.Count > 0 || ctrl.layers.Any(l => l.name == "AF_Blink")) throw new Exception("blink ownership: the controller still animates an eyelid slot the descriptor owns");
        }
        PrefabUtility.SaveAsPrefabAsset(go, spec.prefab_out);
        rep.Add("saved " + spec.prefab_out);
        UnityEngine.Object.DestroyImmediate(go);
    }
}
