// Live preview of the EXACT candidate in the Unity Editor (the Unity half of factory/avatar/livepreview.py): opens the runtime prefab in an empty scene, shows the bound candidate identity on the Scene view,
// frames the COMPLETE avatar in the main Scene view and the region under review in a floating close-up view.  It stays open (this is the one entry point here that does NOT call EditorApplication.Exit) and it
// changes no asset: a preview is not a writer.
//
//   Unity.exe -projectPath P -executeMethod AFPreview.Open -afPrefab Assets/...prefab -afIdentityText FILE [-afFrameToggle vrc.v_aa] [-afFrameHeight 0.0 = self-size from the region]
//
// FILE holds the identity lines the viewer displays (candidate path, sha256, stage, kind): the Python side writes them from the bound identity, so the banner cannot disagree with the ledger.
// WHY the layout work (Gary, 2026-10-31): the VRChat SDK's control panel docks itself in FRONT of the Scene view on project load, so the viewer opened with only the SDK Builder visible.  The viewer now
// closes that panel, focuses the Scene view, frames the whole avatar + the review region, and writes evidence captures of BOTH views beside its identity file (<pid>.view_main.png / <pid>.view_mouth.png /
// <pid>.view_receipt.json), so "the model is actually visible" is verified from files, never assumed.
using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class AFPreview
{
    static string text = "";
    static string evidenceBase = "";                                       // beside the identity file: <pid>.view_main.png / .view_mouth.png / .view_receipt.json
    [Serializable] class IdBanner { public string banner; }
    [Serializable] class Receipt { public string utc; public string prefab; public string main_png; public string mouth_png; public string frame_toggle; public float closeup_size_m; public int scene_views; }

    public static void Open()
    {
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(AFCapture.Arg("-afPrefab", ""));
        if (prefab == null) { Debug.LogError("AFPreview: prefab not found: " + AFCapture.Arg("-afPrefab", "")); return; }
        var idf = AFCapture.Arg("-afIdentityText", "");
        text = idf != "" && File.Exists(idf) ? File.ReadAllText(idf) : "LIVE PREVIEW (no identity text supplied)";
        if (text.TrimStart().StartsWith("{")) text = JsonUtility.FromJson<IdBanner>(text).banner;       // the ledger's identity file: its banner is what the viewer shows
        evidenceBase = idf.EndsWith(".identity.json") ? idf.Substring(0, idf.Length - ".identity.json".Length) : "";
        EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
        // Frame() opens ONE floating close-up Scene view, and Unity persists every floating window in the project layout, so each launch
        // restored the previous launches' close-ups and added one more: the receipts count 9, 11, 12, ... 17 scene views, and at 17 the
        // Editor spent two cores rendering stacked close-ups and never reached its own evidence (2026-11-03). Keep exactly one Scene view.
        var keep = SceneView.lastActiveSceneView ?? EditorWindow.GetWindow<SceneView>();
        int closedStale = 0;
        foreach (var v in Resources.FindObjectsOfTypeAll<SceneView>())
            if (v != null && v != keep) { try { v.Close(); closedStale++; } catch (System.Exception) { } }
        if (closedStale > 0) Debug.Log("AFPreview: closed " + closedStale + " stale floating Scene view(s) restored from the layout");
        var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        Selection.activeGameObject = go;
        SceneView.duringSceneGui -= Draw; SceneView.duringSceneGui += Draw;
        var toggle = AFCapture.Arg("-afFrameToggle", "Toggle_banner_off");
        float height = float.Parse(AFCapture.Arg("-afFrameHeight", "0"), System.Globalization.CultureInfo.InvariantCulture);
        // Sequenced on EditorApplication.update, NOT delayCall.  delayCall drains only when the Editor repaints its inspectors, and an
        // Editor launched behind the window Gary is working in never gets those ticks: 2026-11-03, four launches in a row sat for
        // minutes with Open() done, the close-up framed and NO evidence, while the two launches made with nobody at the machine
        // proved themselves within a minute.  update ticks in the background (throttled, but it ticks).  Order: frame -> the
        // preview's own evidence -> the review window last, so a window fault can never hide the preview's proof.
        pumpGo = go; pumpToggle = toggle; pumpHeight = height; pumpTick = 0; pumpStage = 0;
        EditorApplication.update -= Pump; EditorApplication.update += Pump;
    }

    static GameObject pumpGo; static string pumpToggle; static float pumpHeight; static int pumpTick, pumpStage;

    static void Pump()
    {
        pumpTick++;
        try
        {
            if (pumpStage == 0 && pumpTick >= 2) { pumpStage = 1; Frame(pumpGo, pumpToggle, pumpHeight); return; }
            if (pumpStage == 1 && pumpTick >= 8) { pumpStage = 2; Evidence(pumpGo, pumpSv, pumpMv, pumpToggle, pumpSize); return; }
            if (pumpStage == 2 && pumpTick >= 12)
            {
                pumpStage = 3; EditorApplication.update -= Pump;
                // AF_REVIEW_WINDOW=0 in the launcher's environment is the kill switch (bisecting an Editor stall without touching the preview).
                if (System.Environment.GetEnvironmentVariable("AF_REVIEW_WINDOW") == "0") { Debug.Log("AFReviewWindow: disabled by AF_REVIEW_WINDOW=0"); return; }
                AFReviewWindow.Show(pumpGo, AFCapture.Arg("-afPoseSpec", ""));
            }
        }
        catch (Exception e)
        {
            EditorApplication.update -= Pump;
            Debug.LogError("AFPreview pump stage " + pumpStage + " failed: " + e);
        }
    }

    // The VRChat SDK control panel re-docks itself in front of the Scene view; a preview whose first visible tab is the SDK Builder shows Gary nothing.  UI-only: closing a panel changes no asset.
    static void CloseSdkPanels()
    {
        foreach (var w in Resources.FindObjectsOfTypeAll<EditorWindow>())
            if (w != null && w.GetType().Name.IndexOf("VRCSdk", StringComparison.OrdinalIgnoreCase) >= 0)
                try { w.Close(); } catch (Exception) { }
    }

    // Centre and radius of the vertices the frame toggle's blend shape moves (the region under review); fallback = upper body.
    static bool RegionOf(GameObject go, string toggle, out Vector3 centre, out float radius)
    {
        centre = Vector3.zero; radius = 0f;
        foreach (var smr in go.GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            var mesh = smr.sharedMesh; int bi = mesh != null ? mesh.GetBlendShapeIndex(toggle) : -1;
            if (bi < 0) continue;
            int n = mesh.vertexCount; var dv = new Vector3[n]; var dn = new Vector3[n]; var dt = new Vector3[n];
            mesh.GetBlendShapeFrameVertices(bi, mesh.GetBlendShapeFrameCount(bi) - 1, dv, dn, dt);
            var baked = new Mesh(); smr.BakeMesh(baked); var v = baked.vertices; Vector3 sum = Vector3.zero; int k = 0;
            for (int i = 0; i < n; i++) if (dv[i].sqrMagnitude > 1e-12f) { sum += smr.transform.TransformPoint(v[i]); k++; }
            if (k > 0)
            {
                centre = sum / k; float r2 = 0f;
                for (int i = 0; i < n; i++) if (dv[i].sqrMagnitude > 1e-12f) r2 = Mathf.Max(r2, (smr.transform.TransformPoint(v[i]) - centre).sqrMagnitude);
                radius = Mathf.Sqrt(r2);
            }
            UnityEngine.Object.DestroyImmediate(baked);
            if (k > 0) return true;
        }
        return false;
    }

    static void Frame(GameObject go, string toggle, float height)
    {
        CloseSdkPanels();
        var sv = SceneView.lastActiveSceneView ?? EditorWindow.GetWindow<SceneView>();
        var b = AFCapture.Bnds(go);
        Vector3 front = Vector3.forward;                                  // the avatar's own front, found as AFGarment/AFLegs do: from which side the left leg sits
        var anim = go.GetComponent<Animator>();
        if (anim != null && anim.avatar != null && anim.avatar.isHuman)
        {
            var l = anim.GetBoneTransform(HumanBodyBones.LeftUpperLeg); var r = anim.GetBoneTransform(HumanBodyBones.RightUpperLeg);
            if (l != null && r != null) front = l.position.x < r.position.x ? Vector3.forward : Vector3.back;
        }
        var rot = Quaternion.LookRotation(-front, Vector3.up);
        // MAIN Scene view: the COMPLETE avatar, slightly three-quarter so depth reads
        sv.LookAt(b.center, Quaternion.AngleAxis(20f, Vector3.up) * rot, Mathf.Max(b.extents.magnitude * 1.15f, 0.6f), false, true);
        sv.Repaint();
        // CLOSE-UP: a floating second Scene view on the frame toggle's region (the mouth when vrc.v_aa is passed), self-sized from the region unless -afFrameHeight overrides
        Vector3 mc; float mr;
        bool found = RegionOf(go, toggle, out mc, out mr);
        if (!found) { mc = b.center + Vector3.up * (b.extents.y * 0.55f); mr = 0.15f; }
        float size = height > 0f ? height : Mathf.Max(mr * 2.2f, 0.1f);
        var mv = ScriptableObject.CreateInstance<SceneView>();
        mv.titleContent = new GUIContent("AF Close-up: " + toggle);
        mv.Show();
        mv.position = new Rect(60, 90, 700, 560);
        mv.LookAt(mc, rot, size, false, true);
        mv.Repaint();
        sv.Focus();                                                       // the avatar, not the SDK Builder, is what the window shows first
        pumpSv = sv; pumpMv = mv; pumpSize = size;                        // Evidence runs from Pump a few update ticks later (see Open)
    }

    static SceneView pumpSv, pumpMv; static float pumpSize;

    // Proof the model is actually visible: render what each Scene view's camera sees to PNGs beside the identity file.  Failure never closes the viewer.
    static void Evidence(GameObject go, SceneView sv, SceneView mv, string toggle, float size)
    {
        CloseSdkPanels();                                                 // the panel can open late; close again before proving visibility
        if (string.IsNullOrEmpty(evidenceBase)) return;
        string mainPng = evidenceBase + ".view_main.png", mouthPng = evidenceBase + ".view_mouth.png";
        try
        {
            AFCapture.subject = go;
            foreach (var s in new[] { new { view = sv, path = mainPng }, new { view = mv, path = mouthPng } })
            {
                if (s.view == null || s.view.camera == null) continue;
                var cg = new GameObject("af_preview_evidence_cam"); var cam = cg.AddComponent<Camera>();
                cam.transform.SetPositionAndRotation(s.view.camera.transform.position, s.view.camera.transform.rotation);
                cam.fieldOfView = s.view.camera.fieldOfView; cam.nearClipPlane = 0.01f; cam.farClipPlane = 100f;
                cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = new Color(0.25f, 0.25f, 0.27f, 1f);
                AFCapture.Save(cam, s.path, 1280, 960);
                UnityEngine.Object.DestroyImmediate(cg);
            }
            var rec = new Receipt { utc = DateTime.UtcNow.ToString("o"), prefab = AFCapture.Arg("-afPrefab", ""), main_png = mainPng, mouth_png = mouthPng,
                                    frame_toggle = toggle, closeup_size_m = size, scene_views = Resources.FindObjectsOfTypeAll<SceneView>().Length };
            File.WriteAllText(evidenceBase + ".view_receipt.json", JsonUtility.ToJson(rec, true));
            Debug.Log("AFPreview evidence written: " + mainPng);
        }
        catch (Exception e) { Debug.LogError("AFPreview evidence failed (viewer stays open): " + e.Message); }
        finally { AFCapture.subject = null; }
    }

    static void Draw(SceneView sv)
    {
        Handles.BeginGUI();
        var style = new GUIStyle(EditorStyles.boldLabel) { fontSize = 12, wordWrap = true, normal = { textColor = Color.white } };
        var r = new Rect(8, 8, Math.Min(sv.position.width - 16, 1100), 96);
        EditorGUI.DrawRect(r, new Color(0, 0, 0, 0.65f));
        GUI.Label(new Rect(r.x + 6, r.y + 4, r.width - 12, r.height - 8), text, style);
        Handles.EndGUI();
    }
}
