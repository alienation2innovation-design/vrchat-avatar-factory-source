// Play-Mode PHYSBONE simulation of the EXACT runtime prefab (Humanoid avatar kept, the SDK's own VRCPhysBone components kept, nothing removed): the avatar root is
// swayed side to side, yawed, and moved forward/back the way a player moves, the SDK's PhysBoneManager integrates the ears (and tail) every frame, and the renderers are
// BAKED (PoseDump format: pose_<name>.bin + meta.json with the humanoid bones and the ear chains' achieved transforms) at the frame of PEAK ear deflection in each phase,
// at the end of the settle phase ("rest") and at the end of the return phase ("sim_return_rest").  Every frame's ear angle and tip position is traced to earsim.json.
// This is the SIMULATED half of the dr-0439 ear-motion check (2026-11-04); the DETERMINISTIC half is PoseDump / AFCapture "bones" driving.  They are kept apart on purpose:
// the simulation proves the SDK's dynamics move the ears and what the skin does then; the driving proves a repeatable angle.  Neither is VRChat's own client.
//
//   Unity.exe -projectPath P -executeMethod AFEarSim.Start -afPrefab Assets/...rt.prefab -afCaptureOut DIR [-afEarBones LeftEar1,RightEar1] [-afSwayAmp 0.25] [-afSwayPeriod 1.0] [-afTurnDeg 60] [-afTurnPeriod 1.2]
//   (a window is needed: not -batchmode)
// Output DIR/meta.json, DIR/pose_*.bin, DIR/tris_*.bin, DIR/earsim.json (phases + per-frame trace + the PhysBone settings read from the components), DIR/head/<pose>/*.png
// (chin and ear close-ups near each baked frame), DIR/DONE.json (scope PHYSBONE_PLAYMODE_SIMULATION); the Editor closes when the run ends.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using UnityEditor;
using UnityEngine;

[InitializeOnLoad]
public static class AFEarSim
{
    const string Flag = "afearsim_pending", DoneFlag = "afearsim_done", CodeKey = "afearsim_code";
    class Phase { public string name; public float dur; public Func<float, Vector3> pos; public Func<float, Quaternion> rot; public string note; public bool bakeAtEnd; public string bakeName; }

    static GameObject go; static Animator anim; static SkinnedMeshRenderer[] smrs; static Camera cam; static string outDir;
    static Transform[] ears; static readonly Dictionary<Transform, Quaternion> restLocal = new Dictionary<Transform, Quaternion>();
    static Vector3 p0, fwd, right; static Quaternion r0; static HumanBodyBones[] hbones; static string bindJson;
    static readonly List<Phase> phases = new List<Phase>(); static int pi = -1; static float t0; static bool started, finished;
    static readonly List<object> frames = new List<object>(); static readonly List<object> phaseRows = new List<object>(); static readonly List<string> poseRecords = new List<string>();
    static float peakDeg = -1f, imageDeg = -1f; static int peakFrame, imageFrame; static float peakT; static byte[] peakBytes; static string peakRecord; static int framesThisPhase;

    static AFEarSim() { if (SessionState.GetBool(Flag, false)) EditorApplication.playModeStateChanged += OnState; }

    public static void Start()
    {
        SessionState.SetBool(Flag, true); SessionState.SetBool(DoneFlag, false); SessionState.SetInt(CodeKey, 0);
        EditorApplication.playModeStateChanged += OnState;
        EditorApplication.isPlaying = true;
    }

    static void OnState(PlayModeStateChange c)
    {
        if (c == PlayModeStateChange.EnteredPlayMode && !started)
        {
            started = true; Application.runInBackground = true;
            try { Setup(); EditorApplication.update += Tick; } catch (Exception e) { Fail(e); }
        }
        if (c == PlayModeStateChange.EnteredEditMode && SessionState.GetBool(DoneFlag, false))
        {
            SessionState.SetBool(DoneFlag, false); SessionState.SetBool(Flag, false); EditorApplication.Exit(SessionState.GetInt(CodeKey, 0));
        }
    }

    static float F(string a, float d) { return float.Parse(AFCapture.Arg(a, d.ToString("R", System.Globalization.CultureInfo.InvariantCulture)), System.Globalization.CultureInfo.InvariantCulture); }
    static string V(Vector3 v) { return "[" + v.x.ToString("R") + "," + v.y.ToString("R") + "," + v.z.ToString("R") + "]"; }
    static string Q(Quaternion q) { return "[" + q.x.ToString("R") + "," + q.y.ToString("R") + "," + q.z.ToString("R") + "," + q.w.ToString("R") + "]"; }
    static Transform Tip(Transform t) { while (t.childCount > 0) t = t.GetChild(0); return t; }

    static void Setup()
    {
        outDir = AFCapture.Arg("-afCaptureOut", "afearsim"); Directory.CreateDirectory(outDir);
        var prefabPath = AFCapture.Arg("-afPrefab", "");
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
        if (prefab == null) throw new Exception("prefab not found: " + prefabPath);
        // whatever scene was open: its renderers, lights and cameras are switched off so the captures show this instance alone (nothing is saved)
        foreach (var r in UnityEngine.Object.FindObjectsOfType<Renderer>()) r.enabled = false;
        foreach (var l in UnityEngine.Object.FindObjectsOfType<Light>()) l.enabled = false;
        foreach (var c in UnityEngine.Object.FindObjectsOfType<Camera>()) c.enabled = false;
        go = (GameObject)UnityEngine.Object.Instantiate(prefab);          // the EXACT runtime prefab: Humanoid avatar, materials and VRCPhysBones all kept; a Play-mode instance, never saved
        go.name = "AF_EARSIM_PLAYMODE_INSTANCE__NOT_SAVED";
        go.transform.position = Vector3.zero; go.transform.rotation = Quaternion.identity;
        AFCapture.subject = go;
        anim = go.GetComponent<Animator>();
        if (anim == null || anim.avatar == null || !anim.avatar.isHuman) throw new Exception("no humanoid Animator/Avatar on the prefab");
        anim.cullingMode = AnimatorCullingMode.AlwaysAnimate;
        smrs = go.GetComponentsInChildren<SkinnedMeshRenderer>();
        var earNames = AFCapture.Arg("-afEarBones", "LeftEar1,RightEar1").Split(',').Select(s => s.Trim()).ToArray();
        var allT = go.GetComponentsInChildren<Transform>(true);
        ears = earNames.Select(n => allT.FirstOrDefault(t => t.name == n)).ToArray();
        for (int i = 0; i < ears.Length; i++) if (ears[i] == null) throw new Exception("ear bone not found in the prefab hierarchy: " + earNames[i]);
        foreach (var e in ears) foreach (var c in e.GetComponentsInChildren<Transform>(true)) restLocal[c] = c.localRotation;
        var lul = anim.GetBoneTransform(HumanBodyBones.LeftUpperLeg).position; var rul = anim.GetBoneTransform(HumanBodyBones.RightUpperLeg).position;
        fwd = lul.x < rul.x ? Vector3.forward : Vector3.back; right = Vector3.Cross(Vector3.up, fwd).normalized;
        p0 = go.transform.position; r0 = go.transform.rotation;
        var hl = new List<HumanBodyBones>(); for (int hb = 0; hb < (int)HumanBodyBones.LastBone; hb++) if (anim.GetBoneTransform((HumanBodyBones)hb) != null) hl.Add((HumanBodyBones)hb); hbones = hl.ToArray();
        var bj = new StringBuilder("{");
        for (int i = 0; i < hbones.Length; i++) { var t = anim.GetBoneTransform(hbones[i]); bj.Append((i > 0 ? "," : "") + "\"" + hbones[i] + "\":{\"pos\":" + V(t.position) + ",\"rot\":" + Q(t.rotation) + "}"); }
        bindJson = bj.Append("}").ToString();
        for (int r = 0; r < smrs.Length; r++)
        {
            var me = smrs[r].sharedMesh;
            for (int sm = 0; sm < me.subMeshCount; sm++) { var tri = me.GetTriangles(sm); var b = new byte[tri.Length * 4]; Buffer.BlockCopy(tri, 0, b, 0, b.Length); File.WriteAllBytes(Path.Combine(outDir, "tris_" + r + "_" + sm + ".bin"), b); }
        }
        float amp = F("-afSwayAmp", 0.25f), period = F("-afSwayPeriod", 1.0f), turn = F("-afTurnDeg", 60f), turnPeriod = F("-afTurnPeriod", 1.2f);
        var vp0 = p0; var vr0 = r0; var vr = right; var vf = fwd;
        phases.Add(new Phase { name = "sim_settle", dur = 1.5f, pos = t => vp0, rot = t => vr0, note = "root still: the SDK dynamics settle from the bind state; baked at the end as 'rest'", bakeAtEnd = true, bakeName = "rest" });
        phases.Add(new Phase { name = "sim_sway_side", dur = 5f, pos = t => vp0 + vr * (amp * Mathf.Sin(2f * Mathf.PI * t / period)), rot = t => vr0, note = "root translated side to side (Gary's observed motion): +-" + amp + " m sinusoid, period " + period + " s; baked at the frame of peak ear deflection" });
        phases.Add(new Phase { name = "sim_turn", dur = 5f, pos = t => vp0, rot = t => Quaternion.AngleAxis(turn * Mathf.Sin(2f * Mathf.PI * t / turnPeriod), Vector3.up) * vr0, note = "root yawed +-" + turn + " deg sinusoid, period " + turnPeriod + " s (turning in place); baked at peak" });
        phases.Add(new Phase { name = "sim_sway_fwdback", dur = 4f, pos = t => vp0 + vf * (amp * Mathf.Sin(2f * Mathf.PI * t / period)), rot = t => vr0, note = "root translated forward/back; baked at peak" });
        phases.Add(new Phase { name = "sim_return_rest", dur = 3f, pos = t => vp0, rot = t => vr0, note = "root back at rest: the ears must return; baked at the END of the phase, not at a peak", bakeAtEnd = true, bakeName = "sim_return_rest" });
        foreach (var l in new[] { (new Vector3(35, -35, 0), 1.0f), (new Vector3(25, 150, 0), 0.5f), (new Vector3(-40, 90, 0), 0.35f) })
        { var lg = new GameObject("AF_L"); var lc = lg.AddComponent<Light>(); lc.type = LightType.Directional; lc.intensity = l.Item2; lg.transform.rotation = Quaternion.Euler(l.Item1); }
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = new Color(0.55f, 0.55f, 0.58f);
        var cg = new GameObject("AF_Cam"); cam = cg.AddComponent<Camera>();
        cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = AFCapture.BgColor(); cam.fieldOfView = 22; cam.nearClipPlane = 0.05f; cam.farClipPlane = 50; cam.enabled = false;
        pi = 0; t0 = Time.time; peakDeg = -1f; imageDeg = -1f; framesThisPhase = 0;
    }

    static float[] EarDegs() { return ears.Select(e => Quaternion.Angle(restLocal[e], e.localRotation)).ToArray(); }

    static void Tick()
    {
        if (finished || pi < 0 || pi >= phases.Count) return;
        try
        {
            var ph = phases[pi]; float t = Time.time - t0; framesThisPhase++;
            // 1. measure what the SDK's dynamics left after the previous frame (the transforms persist across the editor tick)
            var degs = EarDegs(); float mean = degs.Average();
            var row = new Dictionary<string, object> { { "frame", Time.frameCount }, { "t", t }, { "phase", ph.name }, { "root_dpos_m", (go.transform.position - p0).ToString("F3") }, { "root_yaw_deg", Quaternion.Angle(r0, go.transform.rotation) } };
            for (int i = 0; i < ears.Length; i++) { row[ears[i].name + "_local_deg"] = degs[i]; row[ears[i].name + "_tip"] = Tip(ears[i]).position.ToString("F4"); }
            frames.Add(row);
            if (!ph.bakeAtEnd && framesThisPhase > 1 && mean > peakDeg)
            {
                peakDeg = mean; peakFrame = Time.frameCount; peakT = t;
                var b = Bake(ph.name + "_peak", t); peakBytes = b.Item1; peakRecord = b.Item2;              // the bytes of the highest frame so far: the written dump is the true peak frame
                if (mean > imageDeg + 2f) { imageDeg = mean; imageFrame = Time.frameCount; HeadViews(ph.name + "_peak"); }   // images only when the peak grows by 2 deg: near the peak, bounded in count
            }
            if (t >= ph.dur)
            {
                if (ph.bakeAtEnd) { peakDeg = mean; peakFrame = Time.frameCount; peakT = t; var b = Bake(ph.bakeName, t); peakBytes = b.Item1; peakRecord = b.Item2; imageFrame = Time.frameCount; HeadViews(ph.bakeName); }
                EndPhase(ph);
                return;
            }
            // 2. drive the root for this frame; the SDK integrates the PhysBones against it in the player loop
            go.transform.position = ph.pos(t); go.transform.rotation = ph.rot(t);
        }
        catch (Exception e) { Fail(e); }
    }

    static (byte[], string) Bake(string name, float t)
    {
        var bytes = new List<byte>();
        foreach (var s in smrs)
        {
            var m = new Mesh(); s.BakeMesh(m, true); var l2w = s.transform.localToWorldMatrix;
            foreach (var v in m.vertices) { var w = l2w.MultiplyPoint3x4(v); bytes.AddRange(BitConverter.GetBytes(w.x)); bytes.AddRange(BitConverter.GetBytes(w.y)); bytes.AddRange(BitConverter.GetBytes(w.z)); }
            UnityEngine.Object.DestroyImmediate(m);
        }
        var sb = new StringBuilder("{\"name\":\"" + name + "\",\"frame\":" + Time.frameCount + ",\"t\":" + t.ToString("R") + ",\"root_pos\":" + V(go.transform.position) + ",\"root_rot\":" + Q(go.transform.rotation) + ",\"bones\":{");
        for (int i = 0; i < hbones.Length; i++) sb.Append((i > 0 ? "," : "") + "\"" + hbones[i] + "\":" + V(anim.GetBoneTransform(hbones[i]).position));
        sb.Append("},\"rot\":{");
        for (int i = 0; i < hbones.Length; i++) sb.Append((i > 0 ? "," : "") + "\"" + hbones[i] + "\":" + Q(anim.GetBoneTransform(hbones[i]).rotation));
        sb.Append("},\"driven\":{");
        bool fd = true;
        foreach (var e in ears)
            foreach (var c in e.GetComponentsInChildren<Transform>(true))
            {
                sb.Append((fd ? "" : ",") + "\"" + c.name + "\":{\"root\":\"" + e.name + "\",\"pos\":" + V(c.position) + ",\"rot\":" + Q(c.rotation) + ",\"local_deg_from_rest\":" + Quaternion.Angle(restLocal[c], c.localRotation).ToString("R") + ",\"children\":" + c.childCount + "}");
                fd = false;
            }
        sb.Append("}}");
        return (bytes.ToArray(), sb.ToString());
    }

    static void HeadViews(string name)
    {
        var headT = anim.GetBoneTransform(HumanBodyBones.Head); var neckT = anim.GetBoneTransform(HumanBodyBones.Neck);
        var up = (headT.position - neckT.position).normalized;
        var f = go.transform.rotation * Quaternion.Inverse(r0) * fwd; var rt = Vector3.Cross(Vector3.up, f).normalized;     // the avatar's current facing (the yaw phase turns it)
        var chin = headT.position + up * 0.02f + f * 0.04f;
        var views = new[] { ("front", f, 0.75f), ("below_front", (f - Vector3.up * 0.7f).normalized, 0.55f), ("left", (-rt + f * 0.3f).normalized, 0.6f), ("right", (rt + f * 0.3f).normalized, 0.6f), ("front_wide", f, 1.1f), ("left_wide", (-rt + f * 0.2f).normalized, 1.1f) };
        foreach (var v in views)
        {
            var centre = v.Item1.EndsWith("_wide") ? chin + up * 0.06f : chin;
            cam.transform.position = centre + v.Item2 * v.Item3; cam.transform.rotation = Quaternion.LookRotation(-v.Item2, Mathf.Abs(Vector3.Dot(v.Item2, Vector3.up)) > 0.9f ? f : Vector3.up);
            AFCapture.Save(cam, Path.Combine(outDir, "head/" + name + "/" + v.Item1 + ".png"), 560, 560);
        }
    }

    static void EndPhase(Phase ph)
    {
        var name = ph.bakeAtEnd ? ph.bakeName : ph.name + "_peak";
        if (peakBytes != null) { File.WriteAllBytes(Path.Combine(outDir, "pose_" + name + ".bin"), peakBytes); poseRecords.Add(peakRecord); }
        var degs = EarDegs();
        var r = new Dictionary<string, object> { { "phase", ph.name }, { "note", ph.note }, { "duration_s", ph.dur }, { "frames", framesThisPhase }, { "baked_as", peakBytes != null ? name : null }, { "baked_frame", peakFrame }, { "baked_t", peakT },
            { "peak_mean_ear_local_deg", peakDeg }, { "images_frame", imageFrame }, { "end_ear_local_deg", string.Join(",", degs.Select(d => d.ToString("F2"))) } };
        phaseRows.Add(r);
        peakBytes = null; peakRecord = null; peakDeg = -1f; imageDeg = -1f; framesThisPhase = 0; peakFrame = 0; imageFrame = 0; peakT = 0;
        pi++; t0 = Time.time;
        if (pi >= phases.Count) Finish(0, null);
    }

    static object PhysBoneSettings()
    {
        // the ear PhysBone components' own serialized settings, read from the Play-mode instance (what the SDK simulates here is what the bundle carries)
        var list = new List<object>();
        foreach (var mb in go.GetComponentsInChildren<MonoBehaviour>(true))
        {
            if (mb == null || mb.GetType().Name != "VRCPhysBone") continue;
            var so = new SerializedObject(mb);
            Func<string, object> fv = n => { var p = so.FindProperty(n); return p == null ? null : (object)(p.propertyType == SerializedPropertyType.Float ? p.floatValue : p.propertyType == SerializedPropertyType.Integer ? (float)p.intValue : p.propertyType == SerializedPropertyType.Enum ? (float)p.enumValueIndex : 0f); };
            var rootP = so.FindProperty("rootTransform"); var rootT = rootP != null ? rootP.objectReferenceValue as Transform : null;
            list.Add(new Dictionary<string, object> { { "on", mb.gameObject.name }, { "root", rootT != null ? rootT.name : mb.gameObject.name }, { "enabled", mb.isActiveAndEnabled }, { "pull", fv("pull") }, { "spring", fv("spring") }, { "stiffness", fv("stiffness") }, { "gravity", fv("gravity") }, { "immobile", fv("immobile") }, { "limitType", fv("limitType") }, { "maxAngleX", fv("maxAngleX") }, { "maxAngleZ", fv("maxAngleZ") } });
        }
        return list;
    }

    static string ManagerState(out int count, out int enabled)
    {
        Type mgr = null, pb = null;
        foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
        {
            if (!asm.GetName().Name.StartsWith("VRC")) continue;
            Type[] ts; try { ts = asm.GetTypes(); } catch (ReflectionTypeLoadException ex) { ts = ex.Types.Where(x => x != null).ToArray(); }
            mgr = mgr ?? ts.FirstOrDefault(x => x.Name == "PhysBoneManager"); pb = pb ?? ts.FirstOrDefault(x => x.Name == "VRCPhysBoneBase");
        }
        count = 0; enabled = 0;
        if (pb != null) { var all = go.GetComponentsInChildren(pb, true).Cast<Behaviour>().ToArray(); count = all.Length; enabled = all.Count(b => b.isActiveAndEnabled); }
        if (mgr == null) return "PhysBoneManager type MISSING (no VRChat dynamics in this project)";
        var bf = BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;
        var p = mgr.GetProperty("Inst", bf); var f = mgr.GetFields(bf).FirstOrDefault(x => x.FieldType == mgr);
        object inst = p != null ? p.GetValue(null, null) : (f != null ? f.GetValue(null) : null);
        return inst == null || (inst is UnityEngine.Object && (UnityEngine.Object)inst == null) ? "PhysBoneManager.Inst NULL (the SDK did not simulate)" : "PhysBoneManager.Inst set";
    }

    static void Finish(int code, string error)
    {
        if (finished) return;
        finished = true; EditorApplication.update -= Tick;
        try
        {
            int pbCount, pbEnabled; var mgr = ManagerState(out pbCount, out pbEnabled);
            var meta = new StringBuilder("{\"prefab\":\"" + AFCapture.Arg("-afPrefab", "") + "\",\"renderers\":[");
            for (int r = 0; r < smrs.Length; r++)
            {
                var s = smrs[r]; var me = s.sharedMesh;
                meta.Append((r > 0 ? "," : "") + "{\"name\":\"" + s.name + "\",\"vertices\":" + me.vertexCount + ",\"materials\":[");
                for (int i = 0; i < s.sharedMaterials.Length; i++) meta.Append((i > 0 ? "," : "") + "\"" + (s.sharedMaterials[i] != null ? s.sharedMaterials[i].name : "null") + "\"");
                meta.Append("],\"submeshes\":[");
                for (int sm = 0; sm < me.subMeshCount; sm++) meta.Append((sm > 0 ? "," : "") + "{\"triangles\":" + me.GetIndexCount(sm) / 3 + "}");
                meta.Append("]}");
            }
            meta.Append("],\"bind\":" + bindJson + ",\"driving\":\"physbone_simulation_play_mode_root_sway\",\"physbone_simulation\":true,\"physbone_manager\":\"" + mgr + "\",\"physbone_components\":" + pbCount + ",\"physbone_components_enabled\":" + pbEnabled + ",\"weights_readback\":false,\"axes\":{\"forward\":" + V(fwd) + ",\"right\":" + V(right) + ",\"up\":" + V(Vector3.up) + "},\"driven_bones\":[");
            for (int i = 0; i < ears.Length; i++) meta.Append((i > 0 ? "," : "") + "\"" + ears[i].name + "\"");
            meta.Append("],\"poses\":[" + string.Join(",", poseRecords) + "],\"shapes_applied\":{}}");
            File.WriteAllText(Path.Combine(outDir, "meta.json"), meta.ToString());
            var peakAll = frames.Count == 0 ? 0f : frames.Cast<Dictionary<string, object>>().Max(fr => ears.Max(e => (float)fr[e.name + "_local_deg"]));
            File.WriteAllText(Path.Combine(outDir, "earsim.json"), AFCapture.MiniJson(new Dictionary<string, object> {
                { "prefab", AFCapture.Arg("-afPrefab", "") }, { "play_mode", true }, { "physbone_simulation", true }, { "physbone_manager", mgr }, { "physbone_components", pbCount }, { "physbone_components_enabled", pbEnabled },
                { "physbones", PhysBoneSettings() }, { "ear_bones", ears.Select(e => e.name).ToList() }, { "sway_amp_m", F("-afSwayAmp", 0.25f) }, { "sway_period_s", F("-afSwayPeriod", 1.0f) }, { "turn_deg", F("-afTurnDeg", 60f) }, { "turn_period_s", F("-afTurnPeriod", 1.2f) },
                { "peak_ear_local_deg_any_frame", peakAll }, { "ears_moved", peakAll > 1f }, { "phases", phaseRows }, { "frames", frames }, { "error", error },
                { "note", "a Play-mode instance of the exact runtime prefab driven by the SDK's own PhysBoneManager under a scripted root motion; not VRChat's client, not tracking, not IK" } }));
            AFCapture.WriteDone(outDir, code, "PHYSBONE_PLAYMODE_SIMULATION");
        }
        catch (Exception e) { File.WriteAllText(Path.Combine(outDir, "ERROR.txt"), e.ToString()); AFCapture.WriteDone(outDir, 1, "PHYSBONE_PLAYMODE_SIMULATION"); code = 1; }
        SessionState.SetInt(CodeKey, code); SessionState.SetBool(DoneFlag, true);
        EditorApplication.isPlaying = false;
    }

    static void Fail(Exception e)
    {
        var od = outDir ?? AFCapture.Arg("-afCaptureOut", "afearsim"); Directory.CreateDirectory(od);
        File.WriteAllText(Path.Combine(od, "ERROR.txt"), e.ToString());
        if (smrs != null && ears != null) Finish(1, e.Message);
        else { AFCapture.WriteDone(od, 1, "PHYSBONE_PLAYMODE_SIMULATION"); SessionState.SetInt(CodeKey, 1); SessionState.SetBool(DoneFlag, true); finished = true; EditorApplication.isPlaying = false; }
    }
}
