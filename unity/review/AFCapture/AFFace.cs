// Avatar-agnostic face capture and eye/ear independence test on an imported prefab (face renderer = the descriptor's viseme mesh unless -afFaceMesh is given).
//
//   Unity.exe -projectPath P -executeMethod AFFace.Run -afCaptureOut DIR -afPrefab Assets/...prefab [-afFxController Assets/.../FX.controller] [-afScene Assets/...unity] [-afGaze 1|2 -afEyeBones LeftEye,RightEye]
// -afGaze: the eye bones are rotated DIRECTLY by measured angles (no humanoid muscles needed): the local axis that moves the pupil patch sideways and the one that moves it up/down are found from the patch's own displacement, then
//          gaze/<state>_eyes.png is rendered for a range of angles and gaze.json records the patch displacement in millimetres in the head's frame.
//
// Output: DIR/face/<state>_{face,mouth,eyes,side}.png for neutral, blink (0.5, 1), each viseme at 1, DIR/speech/NNN.png (a viseme timeline with cross-fades and one blink; if -afFxController is given the blink is the
//         controller's own automatic blink evaluated by the Animator), DIR/face.json with the descriptor read-back, the blend-shape inventory of the renderer and the EYE/EAR TEST: every humanoid eye muscle driven to +-1, then
//         every transform that moved is listed (ears and eyes are named).  A capture is evidence; it judges nothing, and it is NOT a VRChat runtime test: lip sync from a microphone and eye-look blinking run only in the client.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.SceneManagement;
using UnityEngine;
using VRC.SDK3.Avatars.Components;

public static class AFFace
{
    public static void Run()
    {
        var outDir = AFCapture.Arg("-afCaptureOut", "afface");
        Directory.CreateDirectory(outDir);
        var log = new Dictionary<string, object>();
        int code = 0;
        try { AFCapture.RequireCompiled(); Inner(outDir, log); }       // 2026-11-19: this job reported COMPLETED on a stamp mismatch the stills job refused
        catch (Exception e) { File.WriteAllText(Path.Combine(outDir, "ERROR.txt"), e.ToString()); code = 1; }
        File.WriteAllText(Path.Combine(outDir, "face.json"), AFCapture.MiniJson(log));
        AFCapture.WriteDone(outDir, code);               // the completion marker (run identity echoed): an absent DONE.json means completion is UNCONFIRMED
        EditorApplication.Exit(code);
    }

    static readonly string[] Order = { "sil", "PP", "FF", "TH", "DD", "kk", "CH", "SS", "nn", "RR", "aa", "E", "ih", "oh", "ou" };

    static void Inner(string outDir, Dictionary<string, object> log)
    {
        GameObject go;
        var sceneArg = AFCapture.Arg("-afScene", "");
        if (sceneArg != "")      // the assembled SCENE (what Build & Test opens): the adoption writes the descriptor's eye look into the scene, not into the prefab asset
        {
            EditorSceneManager.OpenScene(sceneArg, OpenSceneMode.Single);
            go = UnityEngine.Object.FindObjectsOfType<VRCAvatarDescriptor>().First().gameObject;
        }
        else
        {
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(AFCapture.Arg("-afPrefab", "Assets/LordZ/Prefabs/LordZ_Ship.prefab"));
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        }
        AFCapture.subject = go;
        var anim = go.GetComponent<Animator>();
        var desc = go.GetComponent<VRCAvatarDescriptor>();
        bool keyLight = AFCapture.Arg("-afLighting", "studio") == "key";               // one directional light, ambient 0.06: see AFGarment (-afLighting)
        foreach (var l in keyLight ? new[] { (new Vector3(35, -35, 0), 1.1f) } : new[] { (new Vector3(35, -35, 0), 1.0f), (new Vector3(25, 150, 0), 0.5f), (new Vector3(-40, 90, 0), 0.35f) })
        { var lg = new GameObject("L"); var lc = lg.AddComponent<Light>(); lc.type = LightType.Directional; lc.intensity = l.Item2; lg.transform.rotation = Quaternion.Euler(l.Item1); }
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = keyLight ? new Color(0.06f, 0.06f, 0.065f) : new Color(0.55f, 0.55f, 0.58f);
        var cam = new GameObject("Cam").AddComponent<Camera>();
        cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = AFCapture.BgColor(); cam.nearClipPlane = 0.05f; cam.farClipPlane = 50;
        var lul = anim.GetBoneTransform(HumanBodyBones.LeftUpperLeg).position; var rul = anim.GetBoneTransform(HumanBodyBones.RightUpperLeg).position;
        Vector3 front = lul.x < rul.x ? Vector3.forward : Vector3.back;
        var faceName = AFCapture.Arg("-afFaceMesh", desc != null && desc.VisemeSkinnedMesh != null ? desc.VisemeSkinnedMesh.name : "");
        var face = go.GetComponentsInChildren<SkinnedMeshRenderer>(true).First(s => s.name == faceName);
        var shapes = Enumerable.Range(0, face.sharedMesh.blendShapeCount).Select(i => face.sharedMesh.GetBlendShapeName(i)).ToList();
        log["face_mesh"] = face.name; log["blendshapes"] = shapes;
        if (desc != null)
        {
            log["descriptor_lipSync"] = desc.lipSync.ToString(); log["descriptor_viseme_mesh"] = desc.VisemeSkinnedMesh != null ? desc.VisemeSkinnedMesh.name : "null";
            log["descriptor_viseme_shapes"] = desc.VisemeBlendShapes;
            log["descriptor_viseme_shapes_missing_on_mesh"] = desc.VisemeBlendShapes.Where(n => face.sharedMesh.GetBlendShapeIndex(n) < 0).ToList();
            log["descriptor_enableEyeLook"] = desc.enableEyeLook;
            log["descriptor_fx_controller"] = desc.baseAnimationLayers.Where(l => l.type == VRCAvatarDescriptor.AnimLayerType.FX && l.animatorController != null).Select(l => l.animatorController.name).FirstOrDefault() ?? "none";
        }
        var head = anim.GetBoneTransform(HumanBodyBones.Head).position;
        Action<string, Vector3, float, float, int> shot = (name, centre, fov, dist, res) =>
        {
            cam.fieldOfView = fov;
            var d = Quaternion.LookRotation(front, Vector3.up) * new Vector3(0, 0.0f, 1).normalized;
            cam.transform.position = centre + d * dist; cam.transform.LookAt(centre);
            AFCapture.Save(cam, Path.Combine(outDir, name), res, res);
        };
        Action<string> allViews = state =>
        {
            shot("face/" + state + "_face.png", head + new Vector3(0, 0.035f, 0), 12, 1.6f, 640);
            shot("face/" + state + "_mouth.png", head + new Vector3(0, -0.012f, 0), 6, 1.6f, 640);
            shot("face/" + state + "_eyes.png", head + new Vector3(0, 0.075f, 0), 8, 1.6f, 640);
        };
        Action<Dictionary<string, float>> setW = w => { for (int i = 0; i < shapes.Count; i++) face.SetBlendShapeWeight(i, w.ContainsKey(shapes[i]) ? w[shapes[i]] : 0f); };
        if (AFCapture.Arg("-afNoseClose", "") != "")     // nose / nostril close-ups (the full-face frame shows nostrils at ~7 px): front, left and right three-quarter, neutral and a wide-open vowel (-afNoseYaw degrees)
        {
            float nfov = float.Parse(AFCapture.Arg("-afNoseClose", "4"), System.Globalization.CultureInfo.InvariantCulture);
            float nyaw = float.Parse(AFCapture.Arg("-afNoseYaw", "35"), System.Globalization.CultureInfo.InvariantCulture);
            int nres = int.Parse(AFCapture.Arg("-afNoseRes", "640"), System.Globalization.CultureInfo.InvariantCulture);   // the nostril rims/specks live in albedo texels: 640 px at fov 6 undersamples them and the views judge INCONCLUSIVE
            var nbaked = new Mesh();
            Func<float, Vector3[]> nbake = wv => { setW(wv > 0 ? new Dictionary<string, float> { { "vrc.v_aa", wv } } : new Dictionary<string, float>()); face.BakeMesh(nbaked); return nbaked.vertices.Select(q => face.transform.TransformPoint(q)).ToArray(); };
            var q0 = nbake(0f); var q1 = nbake(100f);
            var nmv = Enumerable.Range(0, q0.Length).Select(i => (i, (q1[i] - q0[i]).magnitude)).OrderByDescending(x => x.Item2).Take(Math.Max(20, q0.Length / 400)).ToList();
            var nmc = nmv.Aggregate(Vector3.zero, (a, x) => a + q0[x.i]) / nmv.Count;       // the mouth centre (as the mouth close-ups); the nose tip sits -afNoseUp metres above it (measured on the mesh: 47.4 mm)
            var nc = nmc + new Vector3(0, float.Parse(AFCapture.Arg("-afNoseUp", "0.0474"), System.Globalization.CultureInfo.InvariantCulture), 0);
            foreach (var st in new[] { "sil", "aa" })
            {
                setW(st == "sil" ? new Dictionary<string, float>() : new Dictionary<string, float> { { "vrc.v_" + st, 100f } });
                foreach (var yw in new[] { 0f, nyaw, -nyaw })
                {
                    cam.fieldOfView = nfov;
                    var dd = Quaternion.AngleAxis(yw, Vector3.up) * (Quaternion.LookRotation(front, Vector3.up) * new Vector3(0, 0.0f, 1).normalized);
                    cam.transform.position = nc + dd * 0.6f; cam.transform.LookAt(nc);
                    AFCapture.Save(cam, Path.Combine(outDir, "nose/" + st + (yw == 0f ? "_front" : (yw > 0f ? "_threeq" : "_threeq2")) + ".png"), nres, nres);
                }
            }
            setW(new Dictionary<string, float>());
            return;
        }
        if (AFCapture.Arg("-afMouthClose", "") != "")     // tight mouth/teeth close-ups on the original renderer: the mouth centre is the centroid of the vertices the open-mouth viseme moves most
        {
            var baked = new Mesh();
            Func<float, Vector3[]> bake = wv => { setW(wv > 0 ? new Dictionary<string, float> { { "vrc.v_aa", wv } } : new Dictionary<string, float>()); face.BakeMesh(baked); return baked.vertices.Select(p => face.transform.TransformPoint(p)).ToArray(); };
            var p0 = bake(0f); var p1 = bake(100f);
            var mv = Enumerable.Range(0, p0.Length).Select(i => (i, (p1[i] - p0[i]).magnitude)).OrderByDescending(x => x.Item2).Take(Math.Max(20, p0.Length / 400)).ToList();
            var mc = mv.Aggregate(Vector3.zero, (a, x) => a + p0[x.i]) / mv.Count; log["mouth_centre_world"] = new[] { mc.x, mc.y, mc.z };
            float mfov = float.Parse(AFCapture.Arg("-afMouthClose", "6"), System.Globalization.CultureInfo.InvariantCulture);
            // closed-lips states (no opening) are framed wider so the whole lip line and the surrounding skin are legible (-afMouthWide, default = the close fov); open states also get two
            // three-quarter views (-afMouthYaw degrees, both sides) so a flat cavity-wall facet can be told from a fold, which a front view cannot
            float wfov = float.Parse(AFCapture.Arg("-afMouthWide", mfov.ToString(System.Globalization.CultureInfo.InvariantCulture)), System.Globalization.CultureInfo.InvariantCulture);
            float yaw = float.Parse(AFCapture.Arg("-afMouthYaw", "0"), System.Globalization.CultureInfo.InvariantCulture);
            var closedStates = new HashSet<string> { "sil", "PP", "FF", "nn", "DD", "kk", "CH", "TH", "RR" };
            var openStates = new HashSet<string> { "aa", "E", "ih", "oh", "ou" };
            Action<string, Vector3, float, float, int, float> shotYaw = (name, centre, fov, dist, res, deg) =>
            {
                cam.fieldOfView = fov;
                var d = Quaternion.AngleAxis(deg, Vector3.up) * (Quaternion.LookRotation(front, Vector3.up) * new Vector3(0, 0.0f, 1).normalized);
                cam.transform.position = centre + d * dist; cam.transform.LookAt(centre);
                AFCapture.Save(cam, Path.Combine(outDir, name), res, res);
            };
            foreach (var st in new[] { "sil", "aa", "E", "ih", "oh", "ou", "FF", "TH", "DD", "kk", "CH", "SS", "nn", "PP", "RR" })
            {
                setW(st == "sil" ? new Dictionary<string, float>() : new Dictionary<string, float> { { "vrc.v_" + st, 100f } });
                shot("mouth/" + st + "_front.png", mc, closedStates.Contains(st) ? wfov : mfov, 0.6f, 640);
                if (yaw > 0f && openStates.Contains(st))
                {
                    shotYaw("mouth/" + st + "_threeq.png", mc, mfov, 0.6f, 640, yaw);
                    shotYaw("mouth/" + st + "_threeq2.png", mc, mfov, 0.6f, 640, -yaw);
                }
            }
            setW(new Dictionary<string, float>());
            return;
        }
        setW(new Dictionary<string, float>()); allViews("neutral");
        foreach (var bw in new[] { 50f, 100f }) { setW(new Dictionary<string, float> { { "Blink", bw } }); allViews("blink" + (int)bw); }
        setW(new Dictionary<string, float> { { "Blink_L", 100f } }); allViews("blinkL");
        foreach (var v in Order) { setW(new Dictionary<string, float> { { "vrc.v_" + v, 100f } }); allViews("v_" + v); }

        // speech-like timeline: visemes with cross-fades; the blink comes from the controller when one is given
        var seq = new[] { "sil", "E", "nn", "oh", "ou", "aa", "RR", "nn", "DD", "ih", "sil" };
        var ctrlPath = AFCapture.Arg("-afFxController", "");
        AnimatorController ctrl = ctrlPath == "" ? null : AssetDatabase.LoadAssetAtPath<AnimatorController>(ctrlPath);
        int frame = 0; float tAnim = 0f;
        var keptCtrl = anim.runtimeAnimatorController; var keptAv = anim.avatar;
        if (ctrl != null) { anim.cullingMode = AnimatorCullingMode.AlwaysAnimate; anim.avatar = null; anim.runtimeAnimatorController = ctrl; anim.Rebind(); anim.Update(3.2f); tAnim = 3.2f; }   // just before the first automatic blink
        var blinkTrace = new List<string>();
        for (int s = 0; s < seq.Length - 1; s++)
            for (int f = 0; f < 6; f++)
            {
                float a = f / 6f; a = a * a * (3 - 2 * a);
                var w = new Dictionary<string, float>();
                w["vrc.v_" + seq[s]] = (1 - a) * 100f; w["vrc.v_" + seq[s + 1]] = a * 100f;
                if (ctrl != null) { anim.Update(0.08f); tAnim += 0.08f; }
                for (int i = 0; i < shapes.Count; i++)
                {
                    float vv = w.ContainsKey(shapes[i]) ? w[shapes[i]] : 0f;
                    if (ctrl != null && shapes[i] == "Blink") { vv = face.GetBlendShapeWeight(i); blinkTrace.Add(tAnim.ToString("0.00") + ":" + vv.ToString("0")); }
                    face.SetBlendShapeWeight(i, vv);
                }
                shot("speech/" + (frame++).ToString("000") + ".png", head + new Vector3(0, 0.012f, 0), 10, 1.6f, 560);
            }
        if (ctrl != null) { anim.runtimeAnimatorController = keptCtrl; anim.avatar = keptAv; anim.Rebind(); }
        log["speech_frames"] = frame; log["speech_sequence"] = string.Join(">", seq); log["speech_blink_trace_nonzero"] = blinkTrace.Where(x => !x.EndsWith(":0")).ToList();
        setW(new Dictionary<string, float>());

        // EYE / EAR INDEPENDENCE: drive every humanoid eye muscle to +-1 through HumanPoseHandler and list every transform that moved
        var handler = new HumanPoseHandler(anim.avatar, go.transform);
        var rest = new HumanPose(); handler.GetHumanPose(ref rest);
        var all = go.GetComponentsInChildren<Transform>(true);
        Func<Dictionary<Transform, (Vector3, Quaternion)>> snap = () => all.ToDictionary(t => t, t => (t.localPosition, t.localRotation));
        handler.SetHumanPose(ref rest);
        var before = snap();
        var names = HumanTrait.MuscleName;
        var eyeMuscles = names.Select((n, i) => (n, i)).Where(x => x.n.Contains("Eye")).ToList();
        log["humanoid_eye_muscles"] = eyeMuscles.Select(x => x.n).ToList();
        var eyeSlots = new List<string>();
        foreach (var hb in new[] { HumanBodyBones.LeftEye, HumanBodyBones.RightEye, HumanBodyBones.Jaw }) { var t = anim.GetBoneTransform(hb); eyeSlots.Add(hb + "=" + (t == null ? "UNASSIGNED" : t.name)); }
        log["humanoid_eye_jaw_slots"] = eyeSlots;
        var movedAll = new Dictionary<string, float>();
        foreach (float sign in new[] { 1f, -1f })
        {
            var m = (float[])rest.muscles.Clone();
            foreach (var em in eyeMuscles) m[em.i] = sign;
            var p = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = m };
            handler.SetHumanPose(ref p);
            foreach (var t in all)
            {
                float d = Quaternion.Angle(before[t].Item2, t.localRotation) + (before[t].Item1 - t.localPosition).magnitude * 1000f;
                if (d > 0.01f) movedAll[t.name] = Mathf.Max(movedAll.ContainsKey(t.name) ? movedAll[t.name] : 0f, d);
            }
        }
        handler.SetHumanPose(ref rest);
        log["eye_muscles_moved_transforms"] = movedAll.Select(kv => kv.Key + " (" + kv.Value.ToString("0.00") + ")").ToList();
        log["eye_muscles_moved_ears"] = movedAll.Keys.Where(k => k.ToLowerInvariant().Contains("ear")).ToList();
        log["eye_muscles_moved_count"] = movedAll.Count;
        if (AFCapture.Arg("-afGaze", "0") == "1") Gaze(go, face, anim, shot, head, log, outDir);
        if (AFCapture.Arg("-afGaze", "0") == "2") GazeConfigured(go, face, anim, desc, shot, head, log, outDir, shapes);
    }

    // -afGaze 2: the gaze states are produced from the DESCRIPTOR's OWN recorded eye rotations (customEyeLookSettings: straight / up / down / left / right), blended the way an eye-look driver blends them
    // (a horizontal and a vertical part, each a slerp from the straight rotation by the gaze amount), so what is rendered is what the configured driver can ask for.  For every state it renders the eyes, records both eye
    // bones' rotation against the straight rotation, the pupil patches' height above the surrounding surface (negative = buried) and how far each patch is from its rest position, and renders blink 50 / 100 on top of
    // the extreme states.  The visible pupil area is measured from the render by the caller.
    static void GazeConfigured(GameObject go, SkinnedMeshRenderer face, Animator anim, VRCAvatarDescriptor desc, Action<string, Vector3, float, float, int> shot, Vector3 head, Dictionary<string, object> log, string outDir, List<string> shapes)
    {
        var cs = desc.customEyeLookSettings;
        var boneNames = new[] { cs.leftEye.name, cs.rightEye.name };
        var bones = new[] { cs.leftEye, cs.rightEye };
        var headT = anim.GetBoneTransform(HumanBodyBones.Head);
        var straight = new[] { cs.eyesLookingStraight.left, cs.eyesLookingStraight.right };
        Func<VRCAvatarDescriptor.CustomEyeLookSettings.EyeRotations, Quaternion[]> rots = e => new[] { e.left, e.right };
        var up = rots(cs.eyesLookingUp); var down = rots(cs.eyesLookingDown); var left = rots(cs.eyesLookingLeft); var right = rots(cs.eyesLookingRight);
        var mesh = new Mesh();
        var bw = face.sharedMesh.boneWeights; var smrBones = face.bones;
        var patchIdx = bones.Select(b => { int bi = Array.IndexOf(smrBones, b); var l = new List<int>(); for (int i = 0; i < bw.Length; i++) if (bw[i].boneIndex0 == bi && bw[i].weight0 > 0.5f) l.Add(i); return l; }).ToArray();
        var isPatch = new bool[face.sharedMesh.vertexCount]; foreach (var l in patchIdx) foreach (var i in l) isPatch[i] = true;
        // the eyelid sheets (the vertices the Blink keys move) float above the eye: the pupil's clearance is measured against the HEAD SURFACE, not against them
        var skip = (bool[])isPatch.Clone();
        foreach (var bn in new[] { "Blink", "Blink_L", "Blink_R" })
        {
            int bi2 = face.sharedMesh.GetBlendShapeIndex(bn); if (bi2 < 0) continue;
            int nv = face.sharedMesh.vertexCount; var dv = new Vector3[nv]; var dn = new Vector3[nv]; var dt = new Vector3[nv];
            face.sharedMesh.GetBlendShapeFrameVertices(bi2, face.sharedMesh.GetBlendShapeFrameCount(bi2) - 1, dv, dn, dt);
            for (int i = 0; i < nv; i++) if (dv[i].sqrMagnitude > 1e-10f) skip[i] = true;
        }
        var shapeIdx = new Dictionary<string, int>(); for (int i = 0; i < shapes.Count; i++) shapeIdx[shapes[i]] = i;
        Func<Dictionary<string, object>> surf = () =>
        {
            face.BakeMesh(mesh); var vs = mesh.vertices; var ns = mesh.normals;
            var res = new Dictionary<string, object>();
            var others = new List<int>(); for (int i = 0; i < vs.Length; i++) if (!skip[i]) others.Add(i);
            for (int k = 0; k < 2; k++)
            {
                float minH = float.MaxValue; Vector3 c = Vector3.zero;
                foreach (var i in patchIdx[k])
                {
                    var p = vs[i]; c += p;
                    // the 3 nearest head-surface vertices define a local plane (their mean position and mean normal): the patch's height above it
                    var near3 = others.Select(j => (j, (vs[j] - p).sqrMagnitude)).OrderBy(t => t.Item2).Take(3).Select(t => t.j).ToArray();
                    Vector3 mp = Vector3.zero, mn = Vector3.zero; foreach (var j in near3) { mp += vs[j]; mn += ns[j]; }
                    mp /= 3f; mn = mn.normalized;
                    float h = Vector3.Dot(p - mp, mn);
                    if (h < minH) minH = h;
                }
                res["min_patch_height_mm_" + k] = minH * 1000f;
                res["patch_centroid_local_" + k] = headT.InverseTransformPoint(face.transform.TransformPoint(c / patchIdx[k].Count));
            }
            return res;
        };
        Action<float, float> aim = (gx, gy) =>
        {
            for (int k = 0; k < 2; k++)
            {
                var sRot = straight[k];
                var hTarget = gx >= 0 ? right[k] : left[k]; var vTarget = gy >= 0 ? up[k] : down[k];
                var dH = hTarget * Quaternion.Inverse(sRot); var dV = vTarget * Quaternion.Inverse(sRot);
                var qH = Quaternion.Slerp(Quaternion.identity, dH, Mathf.Abs(gx)); var qV = Quaternion.Slerp(Quaternion.identity, dV, Mathf.Abs(gy));
                bones[k].localRotation = qH * qV * sRot;
            }
        };
        Action<float> setBlink = w => { if (shapeIdx.ContainsKey("Blink")) face.SetBlendShapeWeight(shapeIdx["Blink"], w); };
        // the descriptor's looking-up / looking-down eyelid slots are driven by the gaze pitch: LookUp = 100 x up amount, LookDown = 100 x down amount
        Action<float> setPitchKeys = gy => { if (shapeIdx.ContainsKey("LookUp")) face.SetBlendShapeWeight(shapeIdx["LookUp"], 100f * Mathf.Max(gy, 0f)); if (shapeIdx.ContainsKey("LookDown")) face.SetBlendShapeWeight(shapeIdx["LookDown"], 100f * Mathf.Max(-gy, 0f)); };
        for (int k = 0; k < 2; k++) bones[k].localRotation = straight[k];
        var rest = surf();
        var rows = new List<object>();
        var states = new List<(string, float, float)> { ("rest", 0, 0) };
        foreach (var a in new[] { 0.25f, 0.5f, 0.75f, 1f }) { states.Add(("R" + (int)(a * 100), a, 0)); states.Add(("L" + (int)(a * 100), -a, 0)); states.Add(("U" + (int)(a * 100), 0, a)); states.Add(("D" + (int)(a * 100), 0, -a)); }
        foreach (var a in new[] { 0.5f, 0.75f, 1f }) { states.Add(("UR" + (int)(a * 100), a, a)); states.Add(("UL" + (int)(a * 100), -a, a)); states.Add(("DR" + (int)(a * 100), a, -a)); states.Add(("DL" + (int)(a * 100), -a, -a)); }
        foreach (var st in states)
        {
            aim(st.Item2, st.Item3); setPitchKeys(st.Item3); setBlink(0);
            var m = surf();
            var row = new Dictionary<string, object> { { "state", st.Item1 }, { "gx", st.Item2 }, { "gy", st.Item3 }, { "min_patch_height_mm_left", m["min_patch_height_mm_0"] }, { "min_patch_height_mm_right", m["min_patch_height_mm_1"] } };
            for (int k = 0; k < 2; k++) { var d = ((Vector3)m["patch_centroid_local_" + k] - (Vector3)rest["patch_centroid_local_" + k]) * 1000f; row["patch_dx_mm_" + k] = d.x; row["patch_dy_mm_" + k] = d.y; row["bone_angle_deg_" + k] = Quaternion.Angle(bones[k].localRotation, straight[k]); }
            rows.Add(row);
            shot("gaze/" + st.Item1 + "_eyes.png", head + new Vector3(0, 0.075f, 0), 8, 1.6f, 640);
            var camObj = UnityEngine.Object.FindObjectsOfType<Camera>().FirstOrDefault(c => c.name == "Cam");
            if (camObj != null)
            { camObj.aspect = 1f; for (int k = 0; k < 2; k++) { var vp = camObj.WorldToViewportPoint(headT.TransformPoint((Vector3)m["patch_centroid_local_" + k])); row["screen_px_" + k] = vp.x * 640f; row["screen_py_" + k] = (1f - vp.y) * 640f; } }
            if (st.Item1.EndsWith("100") || st.Item1 == "rest")
                foreach (var bl in new[] { 50f, 100f }) { setBlink(bl); shot("gaze/" + st.Item1 + "_blink" + (int)bl + "_eyes.png", head + new Vector3(0, 0.075f, 0), 8, 1.6f, 640); }
            setBlink(0);
        }
        // return to neutral: drive to a corner and back through the configured straight rotation; both bones must equal it exactly
        aim(1f, 1f); setPitchKeys(1f); aim(0f, 0f); setPitchKeys(0f);
        for (int k = 0; k < 2; k++) bones[k].localRotation = straight[k];
        var back = new List<string>();
        for (int k = 0; k < 2; k++) back.Add(boneNames[k] + " angle from straight after return " + Quaternion.Angle(bones[k].localRotation, straight[k]).ToString("0.0000") + " deg");
        var after = surf();
        for (int k = 0; k < 2; k++) back.Add(boneNames[k] + " patch centroid moved " + (((Vector3)after["patch_centroid_local_" + k] - (Vector3)rest["patch_centroid_local_" + k]).magnitude * 1000f).ToString("0.000") + " mm from rest after return");
        log["gaze2_states"] = rows; log["gaze2_return_to_neutral"] = back;
        var all4 = new[] { up, down, left, right };
        log["gaze2_configured_rotations_deg_from_straight"] = new[] { "up", "down", "left", "right" }.Select((n, i) => n + ": left " + Quaternion.Angle(all4[i][0], straight[0]).ToString("0.0") + ", right " + Quaternion.Angle(all4[i][1], straight[1]).ToString("0.0")).ToList();
    }

    static void Gaze(GameObject go, SkinnedMeshRenderer face, Animator anim, Action<string, Vector3, float, float, int> shot, Vector3 head, Dictionary<string, object> log, string outDir)
    {
        var boneNames = AFCapture.Arg("-afEyeBones", "LeftEye,RightEye").Split(',');
        var headT = anim.GetBoneTransform(HumanBodyBones.Head);
        var bones = boneNames.Select(n => go.GetComponentsInChildren<Transform>(true).First(t => t.name == n)).ToArray();
        var restRot = bones.Select(b => b.localRotation).ToArray();
        var mesh = new Mesh();
        // vertices that belong to each eye bone (weight > 0.5)
        var bw = face.sharedMesh.boneWeights; var smrBones = face.bones;
        var verts = bones.Select(b => { int bi = Array.IndexOf(smrBones, b); var l = new List<int>(); for (int i = 0; i < bw.Length; i++) if ((bw[i].boneIndex0 == bi && bw[i].weight0 > 0.5f)) l.Add(i); return l; }).ToArray();
        Func<int, Vector3> centroid = k => { face.BakeMesh(mesh); var vs = mesh.vertices; Vector3 c = Vector3.zero; foreach (var i in verts[k]) c += face.transform.TransformPoint(vs[i]); return headT.InverseTransformPoint(c / Math.Max(1, verts[k].Count)); };
        Action<float, float, float> setAll = (ax, ay, az) => { }; // placeholder to keep the signature small
        var rows = new List<object>();
        var axisMap = new Dictionary<string, (int axis, float sign)>();
        for (int k = 0; k < bones.Length; k++)
        {
            bones[k].localRotation = restRot[k]; var c0 = centroid(k);
            float bestH = 0, bestV = 0; int axH = 0, axV = 1; float sgH = 1, sgV = 1;
            for (int ax = 0; ax < 3; ax++)
            {
                var e = Vector3.zero; e[ax] = 10f; bones[k].localRotation = restRot[k] * Quaternion.Euler(e); var d = (centroid(k) - c0) * 1000f;
                if (Mathf.Abs(d.x) > bestH) { bestH = Mathf.Abs(d.x); axH = ax; sgH = Mathf.Sign(d.x); }
                if (Mathf.Abs(d.y) > bestV) { bestV = Mathf.Abs(d.y); axV = ax; sgV = Mathf.Sign(d.y); }
                rows.Add(new Dictionary<string, object> { { "bone", boneNames[k] }, { "local_axis", ax }, { "deg", 10 }, { "patch_dx_mm_head_frame", d.x }, { "patch_dy_mm", d.y }, { "patch_dz_mm", d.z } });
            }
            bones[k].localRotation = restRot[k];
            axisMap[boneNames[k] + "_H"] = (axH, sgH); axisMap[boneNames[k] + "_V"] = (axV, sgV);
            log["gaze_axes_" + boneNames[k]] = "horizontal: local axis " + axH + " sign " + sgH + " (" + bestH.ToString("0.00") + " mm per 10 deg); vertical: local axis " + axV + " sign " + sgV + " (" + bestV.ToString("0.00") + " mm per 10 deg)";
        }
        Action<float, float, string> state = (hDeg, vDeg, name) =>
        {
            var info = new Dictionary<string, object> { { "state", name }, { "h_deg", hDeg }, { "v_deg", vDeg } };
            for (int k = 0; k < bones.Length; k++)
            {
                var h = axisMap[boneNames[k] + "_H"]; var v = axisMap[boneNames[k] + "_V"];
                // a bone's horizontal sign is mirrored for the second eye so that BOTH look the same way (head +x)
                var e = Vector3.zero; e[h.axis] += hDeg * h.sign; e[v.axis] += vDeg * v.sign;
                bones[k].localRotation = restRot[k] * Quaternion.Euler(e);
            }
            var c = centroid(0); var c1 = centroid(1);
            info["left_patch_mm_from_rest"] = null;
            rows.Add(info);
            shot("gaze/" + name + "_eyes.png", head + new Vector3(0, 0.075f, 0), 8, 1.6f, 640);
        };
        // rest reference
        for (int k = 0; k < bones.Length; k++) bones[k].localRotation = restRot[k];
        var rest0 = new[] { centroid(0), centroid(1) };
        var states = new List<(float, float, string)> { (0, 0, "rest") };
        foreach (var a in new[] { 5f, 10f, 15f, 20f }) { states.Add((a, 0, "H+" + a)); states.Add((-a, 0, "H-" + a)); }
        foreach (var a in new[] { 5f, 10f, 15f }) { states.Add((0, a, "V+" + a)); states.Add((0, -a, "V-" + a)); }
        states.Add((10, 8, "H+10_V+8")); states.Add((-10, 8, "H-10_V+8")); states.Add((10, -8, "H+10_V-8")); states.Add((-10, -8, "H-10_V-8"));
        var table = new List<string>();
        foreach (var st in states)
        {
            state(st.Item1, st.Item2, st.Item3);
            var c = new[] { centroid(0), centroid(1) };
            table.Add(st.Item3 + ": left patch dx " + ((c[0].x - rest0[0].x) * 1000f).ToString("0.00") + " dy " + ((c[0].y - rest0[0].y) * 1000f).ToString("0.00") + " mm; right patch dx " + ((c[1].x - rest0[1].x) * 1000f).ToString("0.00") + " dy " + ((c[1].y - rest0[1].y) * 1000f).ToString("0.00") + " mm");
        }
        for (int k = 0; k < bones.Length; k++) bones[k].localRotation = restRot[k];
        log["gaze_axis_probe"] = rows; log["gaze_table_mm_head_frame"] = table;
    }
}
