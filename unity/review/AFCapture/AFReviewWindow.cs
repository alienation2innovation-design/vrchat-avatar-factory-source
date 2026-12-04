// The live review surface Gary asked for (2026-11-03): ONE dockable window beside the AFPreview Scene view with working playback on the ORIGINAL renderers of the
// exact candidate -- the AFCapture/PoseDump muscle poses (the same pose definitions, driven through HumanPoseHandler, blended 0..1 against rest), every viseme and
// Blink, every Toggle_*_off blend shape, a labelled CLAY option (a flat grey material on the scene instance only -- no asset changes), and the identity banner.
// Everything here acts on the instantiated scene object and is reverted by the Reset button; nothing is saved, no prefab/material/controller/asset is written.
// DIAGNOSTIC: Editor muscle-space playback is not the FX controller, not VRChat contacts and not runtime IK; the window says so on its face.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

public class AFReviewWindow : EditorWindow
{
    [Serializable] class PoseSpec { public string name; public Dictionary<string, float> m = new Dictionary<string, float>(); }

    static GameObject subject;
    static List<PoseSpec> poses = new List<PoseSpec>();
    static HumanPoseHandler handler;
    static HumanPose rest;
    static string[] muscleNames;
    static Material clayMat;
    static Dictionary<Renderer, Material[]> originalMats = new Dictionary<Renderer, Material[]>();
    static bool clay;
    static int poseIndex = -1;
    static float blend = 1f;
    static Vector2 scroll;
    static string status = "rest";

    public static void Show(GameObject go, string poseSpecPath)
    {
        // Staged receipt: each stage rewrites the file, so if the Editor stalls the file says how far Show() got (diagnosable from disk).
        subject = go;
        WriteReceipt(go, poseSpecPath, "started");
        poses = Parse(poseSpecPath);
        WriteReceipt(go, poseSpecPath, "poses_parsed");
        var anim = go.GetComponent<Animator>();
        if (anim != null && anim.avatar != null && anim.avatar.isHuman)
        {
            handler = new HumanPoseHandler(anim.avatar, go.transform);
            rest = new HumanPose(); handler.GetHumanPose(ref rest);
            muscleNames = HumanTrait.MuscleName;
        }
        WriteReceipt(go, poseSpecPath, "pose_handler_ready");
        var w = GetWindow<AFReviewWindow>("AF Review", true);
        w.minSize = new Vector2(320, 420);
        w.Show();
        WriteReceipt(go, poseSpecPath, "window_shown");
    }

    // Evidence that the controls EXIST on this preview: written beside the identity file the launcher passed (-afIdentityText), so the
    // publisher can prove "working live inspection controls" from the file rather than from a claim.  Counts only; no asset is touched.
    static void WriteReceipt(GameObject go, string poseSpecPath, string stage)
    {
        try
        {
            var ident = AFCapture.Arg("-afIdentityText", "");
            if (string.IsNullOrEmpty(ident)) return;
            var smrs = go.GetComponentsInChildren<SkinnedMeshRenderer>(true);
            int shapes = 0, toggles = 0, visemes = 0; bool blink = false;
            foreach (var s in smrs)
            {
                if (s.sharedMesh == null) continue;
                for (int i = 0; i < s.sharedMesh.blendShapeCount; i++)
                {
                    var n = s.sharedMesh.GetBlendShapeName(i); shapes++;
                    if (n.StartsWith("Toggle_") && n.EndsWith("_off")) toggles++;
                    if (n.StartsWith("vrc.v_") || n.StartsWith("v_")) visemes++;
                    if (n == "Blink" || n == "vrc.blink") blink = true;
                }
            }
            var path = ident.EndsWith(".identity.json") ? ident.Substring(0, ident.Length - ".identity.json".Length) + ".review_window.json" : ident + ".review_window.json";
            var json = "{\n \"utc\": \"" + DateTime.UtcNow.ToString("o") + "\",\n \"window\": \"AF Review\",\n \"stage\": \"" + stage + "\",\n \"subject\": \"" + go.name + "\",\n \"humanoid\": " + (handler != null ? "true" : "false")
                + ",\n \"muscles\": " + (muscleNames != null ? muscleNames.Length : 0) + ",\n \"pose_spec\": \"" + (poseSpecPath ?? "").Replace("\\", "\\\\") + "\",\n \"poses\": [" + string.Join(", ", poses.Select(p => "\"" + p.name + "\""))
                + "],\n \"renderers\": " + smrs.Length + ",\n \"blendshapes\": " + shapes + ",\n \"toggles\": " + toggles + ",\n \"visemes\": " + visemes + ",\n \"blink\": " + (blink ? "true" : "false")
                + ",\n \"diagnostic\": \"Editor muscle-space playback on the scene instance; not the FX controller, not VRChat runtime\"\n}\n";
            File.WriteAllText(path, json);
            Debug.Log("AFReviewWindow[" + stage + "]: " + go.name + "; poses=" + poses.Count + " toggles=" + toggles + " visemes=" + visemes + " receipt=" + path);
        }
        catch (Exception e) { Debug.LogWarning("AFReviewWindow receipt not written: " + e.Message); }
    }

    static List<PoseSpec> Parse(string path)
    {
        var res = new List<PoseSpec>();
        if (string.IsNullOrEmpty(path) || !File.Exists(path)) return res;
        var t = File.ReadAllText(path);
        int i = t.IndexOf("\"poses\"");
        while ((i = t.IndexOf("\"name\"", i)) >= 0)
        {
            var ps = new PoseSpec();
            int a = t.IndexOf('"', t.IndexOf(':', i) + 1) + 1, b = t.IndexOf('"', a);
            ps.name = t.Substring(a, b - a);
            int mi = t.IndexOf("\"muscles\"", b); int ob = t.IndexOf('{', mi), cb = t.IndexOf('}', ob);
            foreach (var pair in t.Substring(ob + 1, cb - ob - 1).Split(','))
            {
                if (pair.Trim().Length == 0) continue;
                int c = pair.LastIndexOf(':');
                ps.m[pair.Substring(0, c).Trim().Trim('"')] = float.Parse(pair.Substring(c + 1).Trim(), System.Globalization.CultureInfo.InvariantCulture);
            }
            res.Add(ps); i = cb;
        }
        return res;
    }

    static void ApplyPose(int idx, float t)
    {
        if (handler == null) return;
        var p = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = (float[])rest.muscles.Clone() };
        if (idx >= 0 && idx < poses.Count)
            foreach (var kv in poses[idx].m) { int k = Array.IndexOf(muscleNames, kv.Key); if (k >= 0) p.muscles[k] = Mathf.Lerp(rest.muscles[k], kv.Value, t); }
        handler.SetHumanPose(ref p);
        status = idx < 0 ? "rest" : poses[idx].name + " @ " + (t * 100).ToString("0") + "% (Editor muscle preview)";
        SceneView.RepaintAll();
    }

    static void SetShape(string name, float weight, bool exclusiveToggles = false)
    {
        foreach (var smr in subject.GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            var mesh = smr.sharedMesh; if (mesh == null) continue;
            for (int i = 0; i < mesh.blendShapeCount; i++)
            {
                var n = mesh.GetBlendShapeName(i);
                if (n == name) smr.SetBlendShapeWeight(i, weight);
                else if (exclusiveToggles && (n.StartsWith("vrc.v_") || n == "Blink")) smr.SetBlendShapeWeight(i, 0f);
            }
        }
        SceneView.RepaintAll();
    }

    static void SetClay(bool on)
    {
        if (on && clayMat == null) { clayMat = new Material(Shader.Find("Standard")); clayMat.color = new Color(0.72f, 0.70f, 0.68f); clayMat.name = "AF_REVIEW_CLAY (scene instance only)"; }
        foreach (var r in subject.GetComponentsInChildren<Renderer>(true))
        {
            if (on) { if (!originalMats.ContainsKey(r)) originalMats[r] = r.sharedMaterials; r.sharedMaterials = Enumerable.Repeat(clayMat, r.sharedMaterials.Length).ToArray(); }
            else if (originalMats.ContainsKey(r)) r.sharedMaterials = originalMats[r];
        }
        if (!on) originalMats.Clear();
        clay = on; SceneView.RepaintAll();
    }

    void OnGUI()
    {
        if (subject == null) { GUILayout.Label("No candidate instance (open through AFPreview)."); return; }
        var warn = new GUIStyle(EditorStyles.boldLabel) { wordWrap = true, normal = { textColor = new Color(1f, 0.75f, 0.2f) } };
        GUILayout.Label("DIAGNOSTIC playback on the ORIGINAL renderers of the exact candidate. Editor muscle-space, not the FX controller, not VRChat contacts, not runtime IK. Nothing here is saved.", warn);
        GUILayout.Label("State: " + status + (clay ? "  |  CLAY (scene instance only)" : "  |  original materials"), EditorStyles.helpBox);
        scroll = GUILayout.BeginScrollView(scroll);
        GUILayout.Label("Poses (tools/phase/pose_spec.py, the same definitions PoseDump/AFCapture measure)", EditorStyles.boldLabel);
        if (handler == null) GUILayout.Label("no Humanoid Animator on this prefab: pose playback unavailable", warn);
        else
        {
            float nb = EditorGUILayout.Slider("blend", blend, 0f, 1f);
            if (Math.Abs(nb - blend) > 1e-4f) { blend = nb; ApplyPose(poseIndex, blend); }
            int col = 0; GUILayout.BeginHorizontal();
            for (int i = 0; i < poses.Count; i++)
            {
                if (GUILayout.Button(poses[i].name, GUILayout.Width(140))) { poseIndex = i; ApplyPose(i, blend); }
                if (++col % 2 == 0) { GUILayout.EndHorizontal(); GUILayout.BeginHorizontal(); }
            }
            GUILayout.EndHorizontal();
            if (GUILayout.Button("Rest pose")) { poseIndex = -1; ApplyPose(-1, 0f); }
        }
        GUILayout.Space(8);
        GUILayout.Label("Face (blend shapes on the face renderer; one at a time)", EditorStyles.boldLabel);
        var names = new List<string>();
        foreach (var smr in subject.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            for (int i = 0; smr.sharedMesh != null && i < smr.sharedMesh.blendShapeCount; i++) { var n = smr.sharedMesh.GetBlendShapeName(i); if ((n.StartsWith("vrc.v_") || n == "Blink" || n.StartsWith("Look")) && !names.Contains(n)) names.Add(n); }
        int c2 = 0; GUILayout.BeginHorizontal();
        foreach (var n in names)
        {
            if (GUILayout.Button(n.Replace("vrc.v_", ""), GUILayout.Width(70))) { SetShape(n, 100f, exclusiveToggles: true); status = "face " + n; }
            if (++c2 % 4 == 0) { GUILayout.EndHorizontal(); GUILayout.BeginHorizontal(); }
        }
        GUILayout.EndHorizontal();
        if (GUILayout.Button("Face neutral")) { foreach (var n in names) SetShape(n, 0f); status = "face neutral"; }
        GUILayout.Space(8);
        GUILayout.Label("Toggles (Toggle_<item>_off = the item hidden, as the FX layer drives it)", EditorStyles.boldLabel);
        var toggles = new List<string>();
        foreach (var smr in subject.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            for (int i = 0; smr.sharedMesh != null && i < smr.sharedMesh.blendShapeCount; i++) { var n = smr.sharedMesh.GetBlendShapeName(i); if (n.StartsWith("Toggle_") && n.EndsWith("_off") && !toggles.Contains(n)) toggles.Add(n); }
        foreach (var n in toggles)
        {
            GUILayout.BeginHorizontal();
            GUILayout.Label(n.Substring(7, n.Length - 11), GUILayout.Width(110));
            if (GUILayout.Button("hide", GUILayout.Width(60))) SetShape(n, 100f);
            if (GUILayout.Button("show", GUILayout.Width(60))) SetShape(n, 0f);
            GUILayout.EndHorizontal();
        }
        GUILayout.Space(8);
        bool nc = GUILayout.Toggle(clay, "CLAY (flat grey on the scene instance; label stays on screen)");
        if (nc != clay) SetClay(nc);
        if (GUILayout.Button("Reset everything (rest pose, face neutral, all items shown, original materials)"))
        {
            poseIndex = -1; ApplyPose(-1, 0f); foreach (var n in names) SetShape(n, 0f); foreach (var n in toggles) SetShape(n, 0f); SetClay(false); status = "rest";
        }
        GUILayout.EndScrollView();
    }
}
