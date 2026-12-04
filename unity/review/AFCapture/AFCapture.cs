// Avatar-agnostic Unity review capture: renders the EXACT prefab with its real materials from matched cameras, then drives the humanoid through HumanPoseHandler
// (the path a played animation takes) and records frames plus the measurements that decide whether a motion really happened.  No avatar constant lives here:
// the prefab, the output folder and the optional tail / viseme names come from the command line.
//
//   Unity.exe -projectPath P -executeMethod AFCapture.Run -afCaptureOut DIR [-afPrefab Assets/...prefab] [-afTailPrefix Tail] [-afFaceMesh Name]
//
// Results: DIR/stills/*.png, DIR/motion/<name>/NNN.png, DIR/visemes/*.png, DIR/capture.json (every sign choice, angle and mapping).  A capture is evidence; it judges nothing.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class AFCapture
{
    // -afBg "r,g,b" (0..1 floats): the capture background colour. The A/B diagnostic (Gary, 2026-10-31) captures the same
    // pose twice with different backgrounds: pixels that change are EXPOSED BACKGROUND (true see-through); pixels that do
    // not are rendered surfaces. Default = the standard rig grey.
    internal static Color BgColor()
    {
        var s = Arg("-afBg", "");
        if (s == "") return new Color(0.80f, 0.80f, 0.82f);
        var p = s.Split(','); return new Color(float.Parse(p[0], System.Globalization.CultureInfo.InvariantCulture), float.Parse(p[1], System.Globalization.CultureInfo.InvariantCulture), float.Parse(p[2], System.Globalization.CultureInfo.InvariantCulture));
    }

    internal static string Arg(string name, string def)
    {
        var a = Environment.GetCommandLineArgs();
        for (int i = 0; i < a.Length - 1; i++) if (a[i] == name) return a[i + 1];
        return def;
    }


    // The completion marker every job writes before it closes the Editor.  It carries the identity the supervisor passed (tools/runtime_probe/unity_run.py: -afRunId, -afAvatarId, -afCandidate, -afOperation) and the
    // project, so a marker left by an earlier run, another project, another avatar or another candidate can never establish this run's success.  `scope` says what the evidence is about
    // (CONTROLLER_ONLY_SIMULATION for a diagnostic clone with no Humanoid avatar).
    internal static void WriteDone(string outDir, int code, string scope = null)
    {
        string J(string s) => (s ?? "").Replace("\\", "\\\\").Replace("\"", "\\\"");
        var d = new System.Text.StringBuilder();
        d.Append("{\"status\": \"" + (code == 0 ? "COMPLETED" : "FAILED") + "\", \"exit_code\": " + code + ", \"closes_editor\": true");
        foreach (var kv in new[] { ("run_id", "-afRunId"), ("avatar_id", "-afAvatarId"), ("candidate_sha256", "-afCandidate"), ("operation", "-afOperation") })
        { var v = Arg(kv.Item2, ""); if (v != "") d.Append(", \"" + kv.Item1 + "\": \"" + J(v) + "\""); }
        d.Append(", \"project\": \"" + J(System.IO.Path.GetDirectoryName(Application.dataPath).Replace('\\', '/')) + "\"");
        if (scope != null) d.Append(", \"scope\": \"" + J(scope) + "\"");
        d.Append(", \"capture_tools_loaded\": " + MiniJson(ToolIdentity()));
        d.Append(", \"compiled_tools\": " + MiniJson(CompiledTools()));
        d.Append("}");
        File.WriteAllText(Path.Combine(outDir, "DONE.json"), d.ToString());
    }

    // 2026-11-07 (tool binding): the sha256 of every editor script installed beside this one, read from disk the first time a job asks (the job's start, before any capture).  A capture records the bytes
    // it ran with, so a later edit of the repository source can never be mistaken for the tool that produced it; tools/phase/capture_tools.py compares this with what it copied in and re-verified.
    static Dictionary<string, object> toolIdentity;
    internal static Dictionary<string, object> ToolIdentity()
    {
        if (toolIdentity != null) return toolIdentity;
        var d = new Dictionary<string, object>();
        var dir = Path.Combine(Application.dataPath, "AFCapture", "Editor");
        using (var h = System.Security.Cryptography.SHA256.Create())
            foreach (var f in Directory.GetFiles(dir, "*.cs").OrderBy(x => x, StringComparer.Ordinal))
                d[Path.GetFileName(f)] = BitConverter.ToString(h.ComputeHash(File.ReadAllBytes(f))).Replace("-", "").ToLowerInvariant();
        toolIdentity = d;
        return d;
    }

    // 2026-11-08 (compiled-code identity; review of the 2026-11-07 binding): ToolIdentity hashes the files on disk, which a stale assembly (a failed compile) would still read.  tools/phase/capture_tools.py writes
    // AFToolStamp.cs, whose constant is the digest of every other script it installed; the editor scripts compile into one assembly, all or nothing, so the constant read here BY REFLECTION from the running
    // assembly can only equal the digest of the files on disk if those exact files were compiled into the code that runs.  Absent stamp (a project the binder never installed into): recorded as null.
    internal static Dictionary<string, object> CompiledTools()
    {
        var d = new Dictionary<string, object>();
        var asm = typeof(AFCapture).Assembly;
        var st = asm.GetType("AFToolStamp");
        var f = st != null ? st.GetField("Digest", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Static) : null;
        d["stamp_compiled"] = f != null ? f.GetRawConstantValue() as string : null;
        var id = ToolIdentity();
        var lines = string.Join("\n", id.Keys.Where(k => k != "AFToolStamp.cs").OrderBy(k => k, StringComparer.Ordinal).Select(k => k + ":" + id[k]));
        using (var h = System.Security.Cryptography.SHA256.Create())
            d["stamp_disk"] = BitConverter.ToString(h.ComputeHash(System.Text.Encoding.UTF8.GetBytes(lines))).Replace("-", "").ToLowerInvariant();
        d["script_compilation_failed"] = EditorUtility.scriptCompilationFailed;
        d["assembly"] = asm.GetName().Name;
        d["assembly_mvid"] = asm.ManifestModule.ModuleVersionId.ToString();
        try { using (var h = System.Security.Cryptography.SHA256.Create()) d["assembly_file_sha256"] = BitConverter.ToString(h.ComputeHash(File.ReadAllBytes(asm.Location))).Replace("-", "").ToLowerInvariant(); }
        catch (Exception e) { d["assembly_file_sha256"] = "unreadable: " + e.GetType().Name; }
        return d;
    }

    // a job refuses to measure anything with code compiled from other bytes than the ones it found installed (only where a stamp was installed; capture_tools.compiled_problems refuses a missing one)
    internal static void RequireCompiled()
    {
        var c = CompiledTools();
        if (c["stamp_compiled"] != null && (string)c["stamp_compiled"] != (string)c["stamp_disk"]) throw new Exception("the running code was compiled from other script bytes than are installed (stamp " + c["stamp_compiled"] + ", disk " + c["stamp_disk"] + ")");
        if ((bool)c["script_compilation_failed"]) throw new Exception("the Editor reports a failed script compilation");
    }

    static string outDir;
    static Dictionary<string, object> log = new Dictionary<string, object>();
    const int W = 640, H = 800;

    internal static GameObject subject;

    // Skinned meshes are not re-deformed inside one editor call, so every frame bakes each SkinnedMeshRenderer at the CURRENT bone pose and blend-shape weights
    // into a static copy with the same materials, and the copy is what the camera sees.
    internal static void Save(Camera cam, string path, int w = W, int h = H)
    {
        var temps = new List<GameObject>(); var hidden = new List<SkinnedMeshRenderer>();
        if (subject != null)
            foreach (var s in subject.GetComponentsInChildren<SkinnedMeshRenderer>())
            {
                if (!s.enabled) continue;
                var m = new Mesh(); s.BakeMesh(m, true);
                var g = new GameObject("bake_" + s.name); g.transform.SetPositionAndRotation(s.transform.position, s.transform.rotation);
                g.AddComponent<MeshFilter>().sharedMesh = m; g.AddComponent<MeshRenderer>().sharedMaterials = s.sharedMaterials;
                temps.Add(g); s.enabled = false; hidden.Add(s);
            }
        try { SaveRaw(cam, path, w, h); }
        finally { foreach (var g in temps) { UnityEngine.Object.DestroyImmediate(g.GetComponent<MeshFilter>().sharedMesh); UnityEngine.Object.DestroyImmediate(g); } foreach (var s in hidden) s.enabled = true; }
    }

    static void SaveRaw(Camera cam, string path, int w, int h)
    {
        var rt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32) { antiAliasing = 4 };
        cam.targetTexture = rt;
        cam.Render();
        RenderTexture.active = rt;
        var t = new Texture2D(w, h, TextureFormat.RGB24, false);
        t.ReadPixels(new Rect(0, 0, w, h), 0, 0);
        t.Apply();
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        File.WriteAllBytes(path, t.EncodeToPNG());
        cam.targetTexture = null;
        RenderTexture.active = null;
        UnityEngine.Object.DestroyImmediate(t);
        rt.Release();
        UnityEngine.Object.DestroyImmediate(rt);
    }

    internal static Bounds Bnds(GameObject go)
    {
        Bounds b = default; bool first = true;
        foreach (var r in go.GetComponentsInChildren<Renderer>())
        {
            if (r is SkinnedMeshRenderer s) { var tmp = new Mesh(); s.BakeMesh(tmp); var bb = tmp.bounds; var c = s.transform.TransformPoint(bb.center); var e = bb.extents; var rb = new Bounds(c, e * 2f); if (first) { b = rb; first = false; } else b.Encapsulate(rb); UnityEngine.Object.DestroyImmediate(tmp); }
            else { if (first) { b = r.bounds; first = false; } else b.Encapsulate(r.bounds); }
        }
        return b;
    }

    public static void Run()
    {
        outDir = Arg("-afCaptureOut", "afcapture");
        Directory.CreateDirectory(outDir);
        int code = 0;
        try { RequireCompiled(); Inner(); }
        catch (Exception e) { File.WriteAllText(Path.Combine(outDir, "ERROR.txt"), e.ToString()); code = 1; }
        File.WriteAllText(Path.Combine(outDir, "capture.json"), MiniJson(log));
        WriteDone(outDir, code);                         // the completion marker (run identity echoed); an absent DONE.json means completion is UNCONFIRMED
        EditorApplication.Exit(code);
    }

    static Transform Bone(Animator a, HumanBodyBones b) { return a.GetBoneTransform(b); }

    static void Inner()
    {
        var prefabPath = Arg("-afPrefab", "Assets/LordZ/Prefabs/LordZ_Ship.prefab");
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
        if (prefab == null) throw new Exception("prefab not found: " + prefabPath);
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        subject = go;
        go.transform.position = Vector3.zero; go.transform.rotation = Quaternion.identity;
        var anim = go.GetComponent<Animator>();
        if (anim == null || anim.avatar == null || !anim.avatar.isHuman) throw new Exception("no humanoid Animator/Avatar on the prefab");
        log["prefab"] = prefabPath;
        log["avatar_valid"] = anim.avatar.isValid; log["avatar_human"] = anim.avatar.isHuman;
        var mapped = new List<string>();
        foreach (HumanBodyBones hb in Enum.GetValues(typeof(HumanBodyBones))) { if (hb == HumanBodyBones.LastBone) continue; var t = anim.GetBoneTransform(hb); if (t != null) mapped.Add(hb + "=" + t.name); }
        log["humanoid_mapped_count"] = mapped.Count; log["humanoid_mapped"] = mapped;
        var smrs = go.GetComponentsInChildren<SkinnedMeshRenderer>();
        var meshInfo = new List<object>();
        foreach (var s in smrs)
            meshInfo.Add(new Dictionary<string, object> { { "name", s.name }, { "tris", s.sharedMesh.triangles.Length / 3 }, { "bones", s.bones.Length }, { "blendshapes", s.sharedMesh.blendShapeCount }, { "materials", s.sharedMaterials.Select(m => m == null ? "NULL" : m.name + ":" + (m.shader != null ? m.shader.name : "noshader") + ":" + (m.mainTexture != null ? m.mainTexture.name : "-")).ToList() } });
        log["skinned_meshes"] = meshInfo;

        // lights + camera
        foreach (var l in new[] { (new Vector3(35, -35, 0), 1.0f), (new Vector3(25, 150, 0), 0.5f), (new Vector3(-40, 90, 0), 0.35f) })
        { var lg = new GameObject("L"); var lc = lg.AddComponent<Light>(); lc.type = LightType.Directional; lc.intensity = l.Item2; lg.transform.rotation = Quaternion.Euler(l.Item1); }
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = new Color(0.55f, 0.55f, 0.58f);
        var cg = new GameObject("Cam"); var cam = cg.AddComponent<Camera>();
        cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = BgColor(); cam.fieldOfView = 22; cam.nearClipPlane = 0.05f; cam.farClipPlane = 50;

        // which way is the front: the avatar's right leg is on +X when it faces +Z (Unity is left-handed)
        var lul = Bone(anim, HumanBodyBones.LeftUpperLeg).position; var rul = Bone(anim, HumanBodyBones.RightUpperLeg).position;
        Vector3 front = lul.x < rul.x ? Vector3.forward : Vector3.back;
        log["front_axis"] = front.ToString();
        var b0 = Bnds(go);
        log["height_m"] = b0.size.y; log["bounds_size"] = b0.size.ToString(); log["bounds_center"] = b0.center.ToString();
        // ---- -afPoseSpec FILE [-afPoseOnly 1] (2026-11-04): named muscle poses in the PoseDump spec format (tools/phase/pose_spec.py) rendered as WRIST close-ups,
        // both sides, four directions around the forearm axis (forearm vertical in frame, hand at the bottom), real materials: the matched view of a placement
        // measurement made on PoseDump's vertices from the SAME humanoid solve.  The achieved bone positions per pose are logged; the capture judges nothing.
        // -afPoseOnly 1 renders these and nothing else (no stills, sweep, tail or visemes).
        var poseSpecPath = Arg("-afPoseSpec", "");
        if (poseSpecPath != "")
        {
            var handler0 = new HumanPoseHandler(anim.avatar, go.transform);
            var rest0 = new HumanPose(); handler0.GetHumanPose(ref rest0);
            var mnames = HumanTrait.MuscleName;
            var prows = new List<object>();
            float wristDist = float.Parse(Arg("-afWristDist", "0.5"), System.Globalization.CultureInfo.InvariantCulture);
            // -afPoseFocus wrist (default) | head | fingers | elbow: head = close-ups framed on the Head bone and the chin (front, below-front, left, right, three-quarter-below),
            // for mouth/teeth/chin behaviour under head motion and speech shapes.  A spec entry may also carry "shapes": {"vrc.v_aa": 100, ...}, applied
            // on every renderer that has the shape for that pose and reset after it (the same weights PoseDump bakes from AF_POSE_SHAPES).
            var poseFocus = Arg("-afPoseFocus", "wrist");
            var poseEntries = ParsePoseSpecWithShapes(File.ReadAllText(poseSpecPath));
            // "bones" (dr-0439): a DETERMINISTIC rotation of a named non-humanoid transform (ear) about the avatar's forward / right / up axis after the humanoid solve --
            // the same driving PoseDump applies, so these close-ups are the matched view of its measurement.  Each chain starts every pose from its rest local rotation.
            var allT = new Dictionary<string, Transform>();
            foreach (var t in go.GetComponentsInChildren<Transform>(true)) if (!allT.ContainsKey(t.name)) allT[t.name] = t;
            var drivenRoots = new List<Transform>(); var restLocal = new Dictionary<Transform, Quaternion>();
            foreach (var e in poseEntries) foreach (var kv in e.bones)
            {
                var bn = kv.Key.Substring(0, kv.Key.LastIndexOf(' '));
                if (!allT.ContainsKey(bn)) throw new Exception("driven bone not found in the prefab hierarchy: " + bn);
                if (!drivenRoots.Contains(allT[bn])) { drivenRoots.Add(allT[bn]); foreach (var c in allT[bn].GetComponentsInChildren<Transform>(true)) restLocal[c] = c.localRotation; }
            }
            var axes = new Dictionary<string, Vector3> { { "forward", go.transform.forward }, { "right", go.transform.right }, { "up", go.transform.up } };
            log["driving"] = drivenRoots.Count > 0 ? "deterministic_bone_rotation_after_humanoid_solve" : "none"; log["driven_bones"] = drivenRoots.Select(t => t.name).ToList();
            foreach (var ps0 in poseEntries)
            {
                var ps = new KeyValuePair<string, Dictionary<string, float>>(ps0.name, ps0.muscles);
                foreach (var kv in restLocal) kv.Key.localRotation = kv.Value;
                var hp = new HumanPose { bodyPosition = rest0.bodyPosition, bodyRotation = rest0.bodyRotation, muscles = (float[])rest0.muscles.Clone() };
                foreach (var kv in ps.Value) { int k = Array.IndexOf(mnames, kv.Key); if (k < 0) throw new Exception("muscle " + kv.Key + " not found"); hp.muscles[k] = kv.Value; }
                handler0.SetHumanPose(ref hp);
                foreach (var kv in ps0.bones)
                {
                    int sp = kv.Key.LastIndexOf(' '); var t = allT[kv.Key.Substring(0, sp)]; var ax = kv.Key.Substring(sp + 1);
                    if (!axes.ContainsKey(ax)) throw new Exception("unknown axis '" + ax + "' in " + kv.Key + " (forward | right | up)");
                    t.rotation = Quaternion.AngleAxis(kv.Value, axes[ax]) * t.rotation;
                }
                var applied = new List<(SkinnedMeshRenderer, int)>();
                foreach (var sh in ps0.shapes)
                    foreach (var s in smrs) { int bi = s.sharedMesh.GetBlendShapeIndex(sh.Key); if (bi >= 0) { s.SetBlendShapeWeight(bi, sh.Value); applied.Add((s, bi)); } }
                var row = new Dictionary<string, object> { { "pose", ps.Key }, { "shapes", ps0.shapes.Select(kv => kv.Key + "=" + kv.Value).ToList() }, { "bones", ps0.bones.Select(kv => kv.Key + "=" + kv.Value).ToList() } };
                if (drivenRoots.Count > 0)
                {
                    var dr = new Dictionary<string, object>();
                    foreach (var root in drivenRoots) foreach (var c in root.GetComponentsInChildren<Transform>(true))
                        dr[c.name] = new Dictionary<string, object> { { "root", root.name }, { "pos", c.position.ToString("F4") }, { "local_deg_from_rest", Quaternion.Angle(restLocal[c], c.localRotation) }, { "children", c.childCount } };
                    row["driven"] = dr;
                }
                if (poseFocus == "head")
                {
                    var headT = Bone(anim, HumanBodyBones.Head); var neckT = Bone(anim, HumanBodyBones.Neck);
                    var up = (headT.position - neckT.position).normalized;
                    var fwd = Quaternion.LookRotation(front, Vector3.up) * Vector3.forward;
                    var right = Vector3.Cross(Vector3.up, fwd).normalized;
                    var chin = headT.position + up * 0.02f + fwd * 0.04f;
                    // the wide views (1.1 m) keep the ears, the chin and the neck in one frame: an ear swing and what it does beneath the chin are seen together
                    var views = new[] { ("front", fwd, 0.75f), ("below_front", (fwd - Vector3.up * 0.7f).normalized, 0.55f), ("left", (-right + fwd * 0.3f).normalized, 0.6f), ("right", (right + fwd * 0.3f).normalized, 0.6f), ("threeq_below", (fwd - right * 0.5f - Vector3.up * 0.35f).normalized, 0.55f),
                                        ("front_wide", fwd, 1.1f), ("left_wide", (-right + fwd * 0.2f).normalized, 1.1f), ("right_wide", (right + fwd * 0.2f).normalized, 1.1f) };
                    float fov0 = cam.fieldOfView; cam.fieldOfView = 22;
                    foreach (var v in views)
                    {
                        var centre = v.Item1.EndsWith("_wide") ? chin + up * 0.06f : chin;
                        cam.transform.position = centre + v.Item2 * v.Item3; cam.transform.rotation = Quaternion.LookRotation(-v.Item2, Mathf.Abs(Vector3.Dot(v.Item2, Vector3.up)) > 0.9f ? fwd : Vector3.up);
                        Save(cam, Path.Combine(outDir, "head/" + ps.Key + "/" + v.Item1 + ".png"), 560, 560);
                    }
                    cam.fieldOfView = fov0;
                    row["Head"] = headT.position.ToString("F4"); row["Neck"] = neckT.position.ToString("F4"); row["head_rot"] = headT.rotation.ToString("F4");
                    foreach (var a in applied) a.Item1.SetBlendShapeWeight(a.Item2, 0f);
                    prows.Add(row);
                    continue;
                }
                if (poseFocus == "elbow")
                {
                    // 2026-11-05 (elbow lane, confirmation on the real renderers): frames each ELBOW with the prefab's own materials.  Centre = the LowerArm joint; four views round the UPPER-arm axis
                    // (so the views do not swing with the forearm as it bends), one view along the bend's bisector from outside the corner, and one from the avatar's front at normal viewing distance.
                    var fwdE = Quaternion.LookRotation(front, Vector3.up) * Vector3.forward;
                    foreach (var side in new[] { "Left", "Right" })
                    {
                        bool L = side == "Left";
                        var upper = Bone(anim, L ? HumanBodyBones.LeftUpperArm : HumanBodyBones.RightUpperArm); var lower = Bone(anim, L ? HumanBodyBones.LeftLowerArm : HumanBodyBones.RightLowerArm);
                        var hand = Bone(anim, L ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand);
                        var f = (lower.position - upper.position).normalized;
                        var s1 = Vector3.Cross(f, Vector3.up); if (s1.magnitude < 1e-3f) s1 = Vector3.Cross(f, Vector3.forward); s1.Normalize();
                        var s2 = Vector3.Cross(f, s1).normalized;
                        var c = lower.position;
                        var bis = (f - (hand.position - lower.position).normalized); if (bis.magnitude < 1e-3f) bis = s2; bis.Normalize();      // points out of the elbow's outer corner when the arm is bent
                        var dirs = new[] { s1, -s1, s2, -s2, bis };
                        float fov0 = cam.fieldOfView; cam.fieldOfView = 22;
                        for (int vi = 0; vi < dirs.Length; vi++)
                        {
                            cam.transform.position = c + dirs[vi] * 0.85f; cam.transform.rotation = Quaternion.LookRotation(-dirs[vi], Mathf.Abs(Vector3.Dot(dirs[vi], f)) > 0.9f ? s1 : -f);
                            Save(cam, Path.Combine(outDir, "elbow/" + ps.Key + "/" + side + "_v" + vi + ".png"), 560, 560);
                        }
                        cam.transform.position = c + fwdE * 1.8f; cam.transform.rotation = Quaternion.LookRotation(-fwdE, Vector3.up);
                        Save(cam, Path.Combine(outDir, "elbow/" + ps.Key + "/" + side + "_wide.png"), 560, 560);
                        cam.fieldOfView = fov0;
                        row[side + "_UpperArm"] = upper.position.ToString("F4"); row[side + "_LowerArm"] = lower.position.ToString("F4"); row[side + "_Hand"] = hand.position.ToString("F4");
                        row[side + "_elbow_deg"] = Vector3.Angle(f, (hand.position - lower.position).normalized);
                    }
                    foreach (var a in applied) a.Item1.SetBlendShapeWeight(a.Item2, 0f);
                    prows.Add(row);
                    continue;
                }
                if (poseFocus == "fingers")
                {
                    // 2026-11-05: the wrist views frame the cuff and cut the fingers off.  This focus frames the FINGERS of each hand with the prefab's own materials: centre 4 cm past the middle knuckle along the palm axis
                    // (knuckle positions do not move when the fingers curl), four views round that axis and one looking back along it from the fingertips.
                    foreach (var side in new[] { "Left", "Right" })
                    {
                        bool L = side == "Left";
                        var hand = Bone(anim, L ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand); var knuckle = Bone(anim, L ? HumanBodyBones.LeftMiddleProximal : HumanBodyBones.RightMiddleProximal);
                        var f = (knuckle.position - hand.position).normalized;
                        var s1 = Vector3.Cross(f, Vector3.up); if (s1.magnitude < 1e-3f) s1 = Vector3.Cross(f, Vector3.forward); s1.Normalize();
                        var s2 = Vector3.Cross(f, s1).normalized;
                        var c = knuckle.position + f * 0.04f;
                        var dirs = new[] { s1, -s1, s2, -s2, f };
                        float fov0 = cam.fieldOfView; cam.fieldOfView = 22;
                        for (int vi = 0; vi < dirs.Length; vi++)
                        {
                            cam.transform.position = c + dirs[vi] * 0.50f; cam.transform.rotation = Quaternion.LookRotation(-dirs[vi], vi == 4 ? s2 : -f);
                            Save(cam, Path.Combine(outDir, "fingers/" + ps.Key + "/" + side + "_v" + vi + ".png"), 560, 560);
                        }
                        cam.fieldOfView = fov0;
                    }
                    foreach (var a in applied) a.Item1.SetBlendShapeWeight(a.Item2, 0f);
                    prows.Add(row);
                    continue;
                }
                foreach (var side in new[] { "Left", "Right" })
                {
                    bool L = side == "Left";
                    var hand = Bone(anim, L ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand); var lower = Bone(anim, L ? HumanBodyBones.LeftLowerArm : HumanBodyBones.RightLowerArm);
                    var f = (hand.position - lower.position).normalized;
                    var s1 = Vector3.Cross(f, Vector3.up); if (s1.magnitude < 1e-3f) s1 = Vector3.Cross(f, Vector3.forward); s1.Normalize();
                    var s2 = Vector3.Cross(f, s1).normalized;
                    var c = hand.position - f * 0.02f;                                           // 2 cm proximal of the wrist joint: the cuff zone and the hand both in frame
                    var dirs = new[] { s1, -s1, s2, -s2 };
                    float fov0 = cam.fieldOfView; cam.fieldOfView = 22;
                    for (int vi = 0; vi < dirs.Length; vi++)
                    {
                        cam.transform.position = c + dirs[vi] * wristDist; cam.transform.rotation = Quaternion.LookRotation(-dirs[vi], -f);
                        Save(cam, Path.Combine(outDir, "wrist/" + ps.Key + "/" + side + "_v" + vi + ".png"), 560, 560);
                    }
                    cam.fieldOfView = fov0;
                    row[side + "_view_dirs"] = dirs.Select(d => d.ToString("F3")).ToList();
                    foreach (var hb in new[] { "LowerArm", "Hand", "ThumbProximal", "IndexProximal", "IndexDistal", "MiddleProximal", "MiddleDistal", "LittleProximal" })
                    {
                        var t = Bone(anim, (HumanBodyBones)Enum.Parse(typeof(HumanBodyBones), side + hb));
                        row[side + "_" + hb] = t == null ? null : t.position.ToString("F4");
                    }
                }
                foreach (var a in applied) a.Item1.SetBlendShapeWeight(a.Item2, 0f);
                prows.Add(row);
            }
            log["placement_poses"] = prows;
            foreach (var kv in restLocal) kv.Key.localRotation = kv.Value;
            var r0 = rest0; handler0.SetHumanPose(ref r0);
            if (Arg("-afPoseOnly", "0") == "1") return;
        }
        Action<Vector3, string, float> view = (dirFromFront, name, scale) =>
        {
            var b = Bnds(go);
            var d = Quaternion.LookRotation(front, Vector3.up) * dirFromFront.normalized;
            float dist = Mathf.Max(b.size.y, b.size.x * 1.15f) * 0.5f * scale / Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad);
            cam.transform.position = b.center + d * dist; cam.transform.LookAt(b.center);
            Save(cam, Path.Combine(outDir, name));
        };
        view(new Vector3(0, 0.05f, 1), "stills/front.png", 1.08f);
        view(new Vector3(0, 0.05f, -1), "stills/back.png", 1.08f);
        view(new Vector3(-1, 0.05f, 0), "stills/side.png", 1.08f);
        view(new Vector3(-0.7f, 0.2f, 0.7f), "stills/threeq.png", 1.08f);

        // every Toggle_<id>_off blend shape: the same front view with that one shape at 100 (the toggle as the FX layer drives it)
        foreach (var ts in smrs)
            for (int ti = 0; ti < ts.sharedMesh.blendShapeCount; ti++)
            {
                var tn = ts.sharedMesh.GetBlendShapeName(ti);
                if (!(tn.StartsWith("Toggle_") && tn.EndsWith("_off"))) continue;
                ts.SetBlendShapeWeight(ti, 100f);
                view(new Vector3(0, 0.05f, 1), "toggles/" + tn + ".png", 1.08f);
                ts.SetBlendShapeWeight(ti, 0f);
            }
        // ---- pose sweep ----
        var handler = new HumanPoseHandler(anim.avatar, go.transform);
        var rest = new HumanPose(); handler.GetHumanPose(ref rest);
        var names = HumanTrait.MuscleName;
        Func<string, int> mi = n => Array.IndexOf(names, n);
        Func<HumanBodyBones, Vector3> P = hb => Bone(anim, hb).position;
        var frameCam = new Action<string, int, HumanPose>((motion, n, tgtPose) =>
        {
            var b = Bnds(go);
            float dist = Mathf.Max(b.size.y, b.size.x * 1.15f) * 0.5f * 1.12f / Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad);
            var d = Quaternion.LookRotation(front, Vector3.up) * new Vector3(-0.45f, 0.1f, 1).normalized;
            for (int i = 0; i <= n; i++)
            {
                var p = Mix(rest, tgtPose, i / (float)n); handler.SetHumanPose(ref p);
                cam.transform.position = b.center + d * dist; cam.transform.LookAt(b.center);
                Save(cam, Path.Combine(outDir, "motion/" + motion + "/" + i.ToString("000") + ".png"), 480, 600);
            }
        });
        // pose p(t) = rest + t * (target - rest); the target is a list of (muscle, value)
        var rec = new Dictionary<string, object>();
        Func<List<KeyValuePair<string, float>>, HumanPose> target = list => { var p = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = (float[])rest.muscles.Clone() }; foreach (var kv in list) { int k = mi(kv.Key); if (k < 0) throw new Exception("muscle " + kv.Key + " not found"); p.muscles[k] = kv.Value; } return p; };
        Action reset = () => { var r = rest; handler.SetHumanPose(ref r); };

        Func<string, List<string>, Func<float>, bool, float> pickSign = (label, muscleNames, metric, wantIncrease) =>
        {
            reset(); float m0 = metric(); float best = 0, bestGain = 0;
            foreach (float s in new[] { 1f, -1f })
            {
                var p = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = (float[])rest.muscles.Clone() };
                foreach (var n in muscleNames) { int k = mi(n); if (k >= 0) p.muscles[k] = s; }
                handler.SetHumanPose(ref p);
                float g = (metric() - m0) * (wantIncrease ? 1 : -1);
                if (g > bestGain) { bestGain = g; best = s; }
            }
            reset(); log["sign_" + label] = best + " (gain " + bestGain.ToString("0.000") + ")"; return best;
        };

        var motions = new List<KeyValuePair<string, List<KeyValuePair<string, float>>>>();
        Action<string, List<KeyValuePair<string, float>>> add = (name, lst) => motions.Add(new KeyValuePair<string, List<KeyValuePair<string, float>>>(name, lst));
        Func<string, float, KeyValuePair<string, float>> kv2 = (n, v) => new KeyValuePair<string, float>(n, v);
        var measured = new List<object>();
        foreach (var side in new[] { "Left", "Right" })
        {
            bool L = side == "Left";
            var hand = L ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand; var lower = L ? HumanBodyBones.LeftLowerArm : HumanBodyBones.RightLowerArm; var upper = L ? HumanBodyBones.LeftUpperArm : HumanBodyBones.RightUpperArm;
            // arm raise: the hand rises
            float sRaise = pickSign(side + "_arm_raise", new List<string> { side + " Arm Down-Up" }, () => P(hand).y, true);
            add(side + "_arm_raise", new List<KeyValuePair<string, float>> { kv2(side + " Arm Down-Up", sRaise * 0.8f) });
            // arm forward (front-back): the hand moves toward the front axis
            float sFwd = pickSign(side + "_arm_forward", new List<string> { side + " Arm Front-Back" }, () => Vector3.Dot(P(hand), front), true);
            add(side + "_arm_forward", new List<KeyValuePair<string, float>> { kv2(side + " Arm Front-Back", sFwd * 0.8f) });
            // elbow: the wrist comes toward the shoulder (measured on the arm in front pose so the bend is visible from the camera)
            float sElb = pickSign(side + "_elbow_bend", new List<string> { side + " Forearm Stretch" }, () => Vector3.Distance(P(upper), P(hand)), false);
            add(side + "_elbow_bend", new List<KeyValuePair<string, float>> { kv2(side + " Arm Front-Back", sFwd * 0.6f), kv2(side + " Forearm Stretch", sElb * 0.9f) });
            // wrist flexion / extension: the hand pivots; two signs recorded
            add(side + "_wrist_down", new List<KeyValuePair<string, float>> { kv2(side + " Arm Front-Back", sFwd * 0.6f), kv2(side + " Hand Down-Up", -0.8f) });
            add(side + "_wrist_up", new List<KeyValuePair<string, float>> { kv2(side + " Arm Front-Back", sFwd * 0.6f), kv2(side + " Hand Down-Up", 0.8f) });
            // fist: the index fingertip comes toward the wrist; thumb and all fingers closed
            var fingers = new List<string>();
            foreach (var f in new[] { "Index", "Middle", "Ring", "Little" }) foreach (var j in new[] { "1", "2", "3" }) fingers.Add(side + " " + f + " " + j + " Stretched");
            foreach (var j in new[] { "1", "2", "3" }) fingers.Add(side + " Thumb " + j + " Stretched");
            var idxTip = L ? HumanBodyBones.LeftIndexDistal : HumanBodyBones.RightIndexDistal;
            float sFist = pickSign(side + "_fist", fingers, () => Vector3.Distance(P(idxTip), P(hand)), false);
            var fl = new List<KeyValuePair<string, float>> { kv2(side + " Arm Front-Back", sFwd * 0.6f), kv2(side + " Forearm Stretch", sElb * 0.5f) };
            foreach (var n in fingers) fl.Add(kv2(n, sFist));
            add(side + "_fist_close", fl);
            // leg: hip flexion and knee bend
            var foot = L ? HumanBodyBones.LeftFoot : HumanBodyBones.RightFoot; var ul = L ? HumanBodyBones.LeftUpperLeg : HumanBodyBones.RightUpperLeg;
            float sHip = pickSign(side + "_hip_flex", new List<string> { side + " Upper Leg Front-Back" }, () => Vector3.Dot(P(foot), front), true);
            float sKnee = pickSign(side + "_knee_bend", new List<string> { side + " Lower Leg Stretch" }, () => Vector3.Distance(P(ul), P(foot)), false);
            add(side + "_hip_knee", new List<KeyValuePair<string, float>> { kv2(side + " Upper Leg Front-Back", sHip * 0.7f), kv2(side + " Lower Leg Stretch", sKnee * 0.8f) });
        }
        add("spine_head", new List<KeyValuePair<string, float>> { kv2("Spine Front-Back", 0.5f), kv2("Neck Nod Down-Up", -0.4f), kv2("Head Turn Left-Right", 0.5f) });
        // combined BOTH-ARMS poses (missing until now: every pose above drives one side at a time, and none ever touches Forearm Twist In-Out).
        // Values reused verbatim from tools/phase/pose_spec.py's elbow90_pronate/cross_body so the render matches what PoseDump already measured numerically,
        // not a separately invented approximation. These are what a crossed-arm / bent-elbow headset pose (Gary's PCVR screenshots) actually exercises.
        add("both_elbow_twist", new List<KeyValuePair<string, float>> {
            kv2("Left Forearm Stretch", -0.29f), kv2("Right Forearm Stretch", -0.29f),
            kv2("Left Forearm Twist In-Out", 1.0f), kv2("Right Forearm Twist In-Out", 1.0f),
        });
        add("both_elbow_twist_supinate", new List<KeyValuePair<string, float>> {
            kv2("Left Forearm Stretch", -0.29f), kv2("Right Forearm Stretch", -0.29f),
            kv2("Left Forearm Twist In-Out", -1.0f), kv2("Right Forearm Twist In-Out", -1.0f),
        });
        add("cross_body", new List<KeyValuePair<string, float>> {
            kv2("Left Arm Front-Back", -1.0f), kv2("Right Arm Front-Back", -1.0f),
        });
        // 2026-11-03: the three arm checks still missing from this sweep -- an overhead raise WITH the elbow bent, the deepest bend combined with
        // full twist, and a genuinely DRIVEN open hand (every pose above leaves the fingers at rest unless it is the fist). Values again verbatim
        // from tools/phase/pose_spec.py (overhead_elbow90, elbow120_twist_pos) so the frames match PoseDump's measured poses one-for-one.
        add("overhead_elbow90", new List<KeyValuePair<string, float>> {
            kv2("Left Arm Down-Up", 1.0f), kv2("Right Arm Down-Up", 1.0f),
            kv2("Left Forearm Stretch", -0.29f), kv2("Right Forearm Stretch", -0.29f),
        });
        add("both_elbow_deep_twist", new List<KeyValuePair<string, float>> {
            kv2("Left Forearm Stretch", -0.62f), kv2("Right Forearm Stretch", -0.62f),
            kv2("Left Forearm Twist In-Out", 1.0f), kv2("Right Forearm Twist In-Out", 1.0f),
        });
        foreach (var side in new[] { "Left", "Right" })
        {
            // open hand: the same arm framing as <side>_fist_close, every finger joint driven to the sign OPPOSITE the one pickSign chose for closure
            var closeMotion = motions.First(m => m.Key == side + "_fist_close").Value;
            var ol = new List<KeyValuePair<string, float>>();
            foreach (var kv in closeMotion) ol.Add(kv.Key.Contains(" Stretched") ? kv2(kv.Key, -kv.Value) : kv);
            add(side + "_open_hand", ol);
            // fist, UNOBSTRUCTED: the arm straight forward (no elbow bend, so the hand cannot tuck against the chest or collar) with the same driven finger closure.
            // Added 2026-11-03 after the 60-deg-bend fist close-up hid the corrected fist behind the forearm on every camera tried.
            var ff = new List<KeyValuePair<string, float>>();
            foreach (var kv in closeMotion) { if (kv.Key.EndsWith(" Arm Front-Back")) ff.Add(kv2(kv.Key, Mathf.Sign(kv.Value) * 0.9f)); else if (kv.Key.EndsWith(" Forearm Stretch")) continue; else ff.Add(kv); }
            add(side + "_fist_forward", ff);
        }
        // achieved overhead: the humanoid's full elevation WITH the clavicle engaged (pose_spec.py overhead_clav), the pose that decides how high the hands actually get
        add("overhead_clav", new List<KeyValuePair<string, float>> {
            kv2("Left Arm Down-Up", 1.0f), kv2("Right Arm Down-Up", 1.0f),
            kv2("Left Shoulder Down-Up", 1.0f), kv2("Right Shoulder Down-Up", 1.0f),
        });

        foreach (var m in motions)
        {
            reset();
            var tgt = target(m.Value);
            // measured numbers: elbow flexion angle (upper-lower arm), knee angle, finger closure, hand height
            frameCam(m.Key, 10, tgt);
            var fin = tgt; handler.SetHumanPose(ref fin);
            var row = new Dictionary<string, object> { { "motion", m.Key } };
            foreach (var side in new[] { "Left", "Right" })
            {
                bool L = side == "Left";
                var ua = Bone(anim, L ? HumanBodyBones.LeftUpperArm : HumanBodyBones.RightUpperArm).position; var la = Bone(anim, L ? HumanBodyBones.LeftLowerArm : HumanBodyBones.RightLowerArm).position; var ha = Bone(anim, L ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand).position;
                row[side + "_elbow_angle_deg"] = Vector3.Angle(ua - la, ha - la);
                var ul2 = Bone(anim, L ? HumanBodyBones.LeftUpperLeg : HumanBodyBones.RightUpperLeg).position; var ll2 = Bone(anim, L ? HumanBodyBones.LeftLowerLeg : HumanBodyBones.RightLowerLeg).position; var ft2 = Bone(anim, L ? HumanBodyBones.LeftFoot : HumanBodyBones.RightFoot).position;
                row[side + "_knee_angle_deg"] = Vector3.Angle(ul2 - ll2, ft2 - ll2);
                row[side + "_hand_y_m"] = ha.y;
                // achieved reach: the hand against the HEAD bone and the top of the rendered bounds, so "overhead" is a number, not an impression
                row[side + "_hand_above_head_bone_m"] = ha.y - Bone(anim, HumanBodyBones.Head).position.y;
                row[side + "_hand_above_bounds_top_m"] = ha.y - (Bnds(go).center.y + Bnds(go).extents.y);
                // bone ORIGINS, not surfaces: the IndexDistal joint origin to the Hand joint origin. It says the finger chain curled; it does not measure
                // fingertip-to-palm contact or thumb placement (those are judged on the close-up frames). Renamed 2026-11-03 from the overclaiming "index_tip_to_wrist".
                row[side + "_index_distal_origin_to_hand_origin_m"] = Vector3.Distance(Bone(anim, L ? HumanBodyBones.LeftIndexDistal : HumanBodyBones.RightIndexDistal).position, ha);
            }
            measured.Add(row);
        }
        // close-up sweeps (the same pose targets, a camera that follows the body part): hands for closure, legs for the knee, the tail from behind
        Action<string, Transform, Vector3, float, HumanPose> focusSweep = (name, bone, dirLocal, dist, tgtPose) =>
        {
            var cam2 = cam; float fov0 = cam2.fieldOfView; cam2.fieldOfView = 22;
            var d = Quaternion.LookRotation(front, Vector3.up) * dirLocal.normalized;
            for (int i = 0; i <= 14; i++)
            {
                var pz = Mix(rest, tgtPose, i / 14f); handler.SetHumanPose(ref pz);
                var c = bone.position; cam2.transform.position = c + d * dist; cam2.transform.LookAt(c);
                Save(cam2, Path.Combine(outDir, "close/" + name + "/" + i.ToString("000") + ".png"), 560, 560);
            }
            cam2.fieldOfView = fov0; reset();
        };
        foreach (var m in motions)
        {
            bool Lm = m.Key.StartsWith("Left");
            // hand close-ups look at the MIDDLE of the hand (wrist -> middle-proximal midpoint), from slightly below the wrist plane: framed on the wrist from above, a hand that
            // points downward in the achieved pose (which is exactly what a correctly calibrated 60 deg bend produces) left every finger outside the frame.
            Func<bool, Transform> handMid = left => { var h = Bone(anim, left ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand); var mp = Bone(anim, left ? HumanBodyBones.LeftMiddleProximal : HumanBodyBones.RightMiddleProximal); if (mp == null) return h; var t = new GameObject("handMid").transform; t.SetParent(h, false); t.position = (h.position + mp.position) * 0.5f; return t; };
            if (m.Key.EndsWith("_fist_close")) focusSweep(m.Key, handMid(Lm), new Vector3(Lm ? -0.35f : 0.35f, -0.15f, 1), 0.85f, target(m.Value));
            if (m.Key.EndsWith("_hip_knee")) focusSweep(m.Key, Bone(anim, Lm ? HumanBodyBones.LeftUpperLeg : HumanBodyBones.RightUpperLeg), new Vector3(Lm ? -1f : 1f, 0.15f, 0.45f), 2.3f, target(m.Value));
            if (m.Key.EndsWith("_elbow_bend")) focusSweep(m.Key, Bone(anim, Lm ? HumanBodyBones.LeftLowerArm : HumanBodyBones.RightLowerArm), new Vector3(Lm ? -0.8f : 0.8f, 0.3f, 1), 1.5f, target(m.Value));
            // bilateral poses: frame on the Chest so both forearms/cuffs/hands are visible together, not just one side.
            if (m.Key == "both_elbow_twist" || m.Key == "both_elbow_twist_supinate" || m.Key == "cross_body" || m.Key == "both_elbow_deep_twist") focusSweep(m.Key, Bone(anim, HumanBodyBones.Chest), new Vector3(-0.3f, 0.1f, 1), 2.2f, target(m.Value));
            if (m.Key == "overhead_elbow90") focusSweep(m.Key, Bone(anim, HumanBodyBones.Head), new Vector3(-0.3f, 0.25f, 1), 2.4f, target(m.Value));
            if (m.Key.EndsWith("_open_hand")) focusSweep(m.Key, handMid(Lm), new Vector3(Lm ? -0.35f : 0.35f, -0.15f, 1), 0.85f, target(m.Value));
            // the forward fist is looked at from in front and slightly outside (the knuckles face the camera), and from the thumb side
            if (m.Key.EndsWith("_fist_forward")) { focusSweep(m.Key, handMid(Lm), new Vector3(Lm ? -0.25f : 0.25f, 0.05f, 1), 0.8f, target(m.Value)); focusSweep(m.Key + "_side", handMid(Lm), new Vector3(Lm ? -1f : 1f, 0.1f, 0.25f), 0.8f, target(m.Value)); }
            if (m.Key == "overhead_clav") focusSweep(m.Key, Bone(anim, HumanBodyBones.Head), new Vector3(-0.3f, 0.25f, 1), 2.6f, target(m.Value));
        }
        log["motions"] = measured;
        reset();

        // ---- tail: rotate the chain about each local axis and keep the axis that moves the tip sideways ----
        var tailPrefix = Arg("-afTailPrefix", "Tail");
        var tail = go.GetComponentsInChildren<Transform>().Where(t => t.name.StartsWith(tailPrefix) && char.IsDigit(t.name[t.name.Length - 1])).OrderBy(t => t.name).ToList();
        log["tail_bones"] = tail.Select(t => t.name).ToList();
        if (tail.Count >= 2)
        {
            var restRot = tail.Select(t => t.localRotation).ToList();
            Vector3 tip() { return tail[tail.Count - 1].position; }
            Vector3 tipRest = tip();
            Action restoreTail = () => { for (int i = 0; i < tail.Count; i++) tail[i].localRotation = restRot[i]; };
            var bestAxis = Vector3.up; float bestMove = 0;
            foreach (var ax in new[] { Vector3.right, Vector3.up, Vector3.forward })
            {
                restoreTail(); for (int i = 0; i < tail.Count; i++) tail[i].localRotation = restRot[i] * Quaternion.AngleAxis(15f, ax);
                var d = tip() - tipRest; var lateral = Mathf.Abs(Vector3.Dot(d, Vector3.right)); if (lateral > bestMove) { bestMove = lateral; bestAxis = ax; }
            }
            log["tail_axis"] = bestAxis.ToString() + " lateral_move_m=" + bestMove.ToString("0.000");
            var b = Bnds(go);
            var d2 = Quaternion.LookRotation(front, Vector3.up) * new Vector3(0.0f, 0.9f, -1).normalized;
            float dist = Mathf.Max(b.size.y, b.size.x * 1.15f) * 0.5f * 0.9f / Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad);
            for (int i = 0; i <= 12; i++)
            {
                float a = Mathf.Sin(i / 12f * Mathf.PI * 2f) * 22f;
                for (int k = 0; k < tail.Count; k++) tail[k].localRotation = restRot[k] * Quaternion.AngleAxis(a, bestAxis);
                var ctr = Bone(anim, HumanBodyBones.Hips).position; cam.transform.position = ctr + d2 * dist * 0.75f; cam.transform.LookAt(ctr);
                Save(cam, Path.Combine(outDir, "motion/tail_sway/" + i.ToString("000") + ".png"), 480, 600);
            }
            restoreTail();
        }

        // ---- visemes / blendshapes on the face mesh ----
        var faceName = Arg("-afFaceMesh", "");
        var face = smrs.FirstOrDefault(s => s.sharedMesh.blendShapeCount > 0 && (faceName == "" || s.name == faceName));
        if (face != null)
        {
            var shapes = new List<string>();
            for (int i = 0; i < face.sharedMesh.blendShapeCount; i++) shapes.Add(face.sharedMesh.GetBlendShapeName(i));
            log["blendshapes"] = shapes; log["face_mesh"] = face.name;
            var head = Bone(anim, HumanBodyBones.Head).position;
            cam.fieldOfView = 12;
            var dd = Quaternion.LookRotation(front, Vector3.up) * new Vector3(-0.15f, 0, 1).normalized;
            cam.transform.position = head + dd * 1.6f + Vector3.up * 0.0f; cam.transform.LookAt(head + Vector3.up * 0.02f);
            Save(cam, Path.Combine(outDir, "visemes/_neutral.png"), 480, 480);
            for (int i = 0; i < shapes.Count; i++)
            {
                face.SetBlendShapeWeight(i, 100); Save(cam, Path.Combine(outDir, "visemes/" + i.ToString("00") + "_" + shapes[i] + ".png"), 480, 480); face.SetBlendShapeWeight(i, 0);
            }
        }
        // ---- the descriptor's own settings: lip sync, eye look, blink are configured here (inventory only) ----
        var descType = go.GetComponents<Component>().FirstOrDefault(c => c != null && c.GetType().Name == "VRCAvatarDescriptor");
        if (descType != null)
        {
            var so = new SerializedObject(descType); var it = so.GetIterator(); var lines = new List<string>();
            while (it.NextVisible(true))
            {
                string path = it.propertyPath;
                if (!(path.StartsWith("lipSync") || path.StartsWith("VisemeSkinnedMesh") || path.StartsWith("VisemeBlendShapes") || path.StartsWith("enableEyeLook") || path.StartsWith("customEyeLookSettings") || path.StartsWith("mouthOpenBlendShapeName") || path.StartsWith("ViewPosition") || path.StartsWith("autoFootsteps") || path.StartsWith("autoLocomotion"))) continue;
                string v = "";
                switch (it.propertyType) { case SerializedPropertyType.Integer: v = it.intValue.ToString(); break; case SerializedPropertyType.Boolean: v = it.boolValue.ToString(); break; case SerializedPropertyType.Float: v = it.floatValue.ToString(); break; case SerializedPropertyType.String: v = it.stringValue; break; case SerializedPropertyType.Enum: v = it.enumNames.Length > it.enumValueIndex && it.enumValueIndex >= 0 ? it.enumNames[it.enumValueIndex] : it.enumValueIndex.ToString(); break; case SerializedPropertyType.ObjectReference: v = it.objectReferenceValue != null ? it.objectReferenceValue.name : "null"; break; case SerializedPropertyType.Vector3: v = it.vector3Value.ToString(); break; }
                if (it.propertyType != SerializedPropertyType.Generic) lines.Add(path + " = " + v);
            }
            log["descriptor"] = lines;
        }
        // ---- components that make runtime features automatic (inventory only) ----
        var comps = new List<string>();
        foreach (var c in go.GetComponentsInChildren<Component>(true)) if (c != null) comps.Add(c.GetType().Name);
        log["component_types"] = comps.GroupBy(x => x).Select(g => g.Key + "x" + g.Count()).ToList();
    }

    // minimal parser for the PoseDump spec {"poses":[{"name":"x","muscles":{"k":v,...}},...]} (the same shape tools/phase/PoseDump.cs.txt reads; no JSON package dependency)
    internal static List<KeyValuePair<string, Dictionary<string, float>>> ParsePoseSpec(string t)
    {
        var res = new List<KeyValuePair<string, Dictionary<string, float>>>();
        int i = t.IndexOf("\"poses\"");
        while ((i = t.IndexOf("\"name\"", i)) >= 0)
        {
            int a = t.IndexOf('"', t.IndexOf(':', i) + 1) + 1, b = t.IndexOf('"', a);
            var name = t.Substring(a, b - a);
            int mi = t.IndexOf("\"muscles\"", b); int ob = t.IndexOf('{', mi), cb = t.IndexOf('}', ob);
            var m = new Dictionary<string, float>();
            foreach (var pair in t.Substring(ob + 1, cb - ob - 1).Split(','))
            {
                if (pair.Trim().Length == 0) continue;
                int c = pair.LastIndexOf(':');
                m[pair.Substring(0, c).Trim().Trim('"')] = float.Parse(pair.Substring(c + 1).Trim(), System.Globalization.CultureInfo.InvariantCulture);
            }
            res.Add(new KeyValuePair<string, Dictionary<string, float>>(name, m)); i = cb;
        }
        return res;
    }

    internal class PoseEntry { public string name; public Dictionary<string, float> muscles = new Dictionary<string, float>(); public Dictionary<string, float> shapes = new Dictionary<string, float>(); public List<KeyValuePair<string, float>> bones = new List<KeyValuePair<string, float>>(); }

    // the same spec with optional per-entry "shapes" ({"vrc.v_aa": 100}) and "bones" ({"LeftEar1 forward": 40}: applied in order) objects; entries are delimited by "name" keys, so an object is read only inside its own entry
    internal static List<PoseEntry> ParsePoseSpecWithShapes(string t)
    {
        var res = new List<PoseEntry>();
        int i = t.IndexOf("\"poses\"");
        while ((i = t.IndexOf("\"name\"", i)) >= 0)
        {
            var e = new PoseEntry();
            int a = t.IndexOf('"', t.IndexOf(':', i) + 1) + 1, b = t.IndexOf('"', a);
            e.name = t.Substring(a, b - a);
            int next = t.IndexOf("\"name\"", b); if (next < 0) next = t.Length;
            foreach (var key in new[] { "muscles", "shapes", "bones" })
            {
                int mi = t.IndexOf("\"" + key + "\"", b); if (mi < 0 || mi >= next) continue;
                int ob = t.IndexOf('{', mi), cb = t.IndexOf('}', ob);
                var d = key == "muscles" ? e.muscles : e.shapes;
                foreach (var pair in t.Substring(ob + 1, cb - ob - 1).Split(','))
                {
                    if (pair.Trim().Length == 0) continue;
                    int c = pair.LastIndexOf(':');
                    var k = pair.Substring(0, c).Trim().Trim('"'); var v = float.Parse(pair.Substring(c + 1).Trim(), System.Globalization.CultureInfo.InvariantCulture);
                    if (key == "bones") e.bones.Add(new KeyValuePair<string, float>(k, v)); else d[k] = v;
                }
            }
            res.Add(e); i = next;
        }
        return res;
    }

    static HumanPose Mix(HumanPose a, HumanPose b, float t)
    {
        var p = new HumanPose { bodyPosition = a.bodyPosition, bodyRotation = a.bodyRotation, muscles = new float[a.muscles.Length] };
        for (int i = 0; i < p.muscles.Length; i++) p.muscles[i] = Mathf.Lerp(a.muscles[i], b.muscles[i], t);
        return p;
    }

    // ---- minimal JSON writer (no package dependency) ----
    internal static string MiniJson(object o)
    {
        var sb = new System.Text.StringBuilder(); Write(sb, o, 0); return sb.ToString();
    }
    static void Write(System.Text.StringBuilder sb, object o, int ind)
    {
        string pad = new string(' ', ind * 1);
        if (o == null) { sb.Append("null"); return; }
        if (o is string s) { sb.Append('"').Append(s.Replace("\\", "\\\\").Replace("\"", "\\\"")).Append('"'); return; }
        if (o is bool bo) { sb.Append(bo ? "true" : "false"); return; }
        if (o is float || o is double || o is int || o is long) { sb.Append(Convert.ToString(o, System.Globalization.CultureInfo.InvariantCulture)); return; }
        if (o is Dictionary<string, object> d) { sb.Append("{\n"); int i = 0; foreach (var kv in d) { sb.Append(pad).Append(" \"").Append(kv.Key).Append("\": "); Write(sb, kv.Value, ind + 1); if (++i < d.Count) sb.Append(","); sb.Append("\n"); } sb.Append(pad).Append("}"); return; }
        if (o is System.Collections.IEnumerable e) { sb.Append("["); bool first = true; foreach (var x in e) { if (!first) sb.Append(", "); first = false; Write(sb, x, ind + 1); } sb.Append("]"); return; }
        sb.Append('"').Append(o.ToString().Replace("\"", "\\\"")).Append('"');
    }
}
