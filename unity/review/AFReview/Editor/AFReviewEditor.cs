// AF Review -- editor side: scene builder (additive; the avatar prefab is only INSTANTIATED, never modified),
// the 'AF Review' window, a Scene-view identity label, and the open / capture entry points.
using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace AFReview
{
    public static class Builder
    {
        // ONE bound configuration. The default is the original lord-z-arm-v4 review (Data/identity.json). A different lineage is selected by
        // ONE argument, -afReviewIdentity <asset path of its identity json>, and EVERYTHING derives from that file: the prefab that is
        // instantiated and inspected, the FBX, the hashes the review displays (MATCH/MISMATCH), and the scene path. There is no separate
        // prefab or scene argument that could disagree with the identity; the face op additionally refuses an instance whose source
        // prefab is not the identity's prefab (an old scene opened without a rebuild).
        public const string DefaultIdentityPath = "Assets/AFReview/Data/identity.json";
        static string A(string name) { var a = Environment.GetCommandLineArgs(); for (int i = 0; i < a.Length - 1; i++) if (a[i] == name) return a[i + 1]; return null; }
        public static string IdentityPath { get { return A("-afReviewIdentity") ?? DefaultIdentityPath; } }
        static IdentityData cfg; static string cfgPath;
        public static IdentityData Config
        {
            get
            {
                if (cfg == null || cfgPath != IdentityPath)
                {
                    var full = Path.GetFullPath(Path.Combine(Application.dataPath, "..", IdentityPath));
                    if (!File.Exists(full)) throw new Exception("identity json missing: " + full);
                    cfg = JsonUtility.FromJson<IdentityData>(File.ReadAllText(full)); cfgPath = IdentityPath;
                    if (string.IsNullOrEmpty(cfg.prefab) || string.IsNullOrEmpty(cfg.imported_fbx) || string.IsNullOrEmpty(cfg.lineage)) throw new Exception("identity json " + IdentityPath + " lacks lineage/prefab/imported_fbx");
                }
                return cfg;
            }
        }
        public static string PrefabPath { get { return Config.prefab; } }
        public static string ScenePath { get { return IdentityPath == DefaultIdentityPath ? "Assets/AFReview/AFReview.unity" : "Assets/AFReview/AFReview-" + Config.lineage + ".unity"; } }

        public static void BuildSceneAndExit()
        {
            int code = 0; try { BuildScene(); } catch (Exception e) { Debug.LogError("[AFReview] " + e); code = 3; }
            EditorApplication.Exit(code);
        }

        [MenuItem("AF Review/Rebuild review scene")]
        public static void BuildScene()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath);
            if (prefab == null) throw new Exception("assembled prefab missing: " + PrefabPath);
            var inst = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
            // survives Play Mode (the prefab connection does not): the source path, the prefab file's hash and a structural fingerprint, serialized on the instance
            AFReviewProvenance.Capture(inst, PrefabPath, AFIdentity.Sha(Path.Combine(AFIdentity.ProjectRoot, PrefabPath)), Config.lineage);
            inst.transform.position = Vector3.zero; inst.transform.rotation = Quaternion.identity;

            var key = new GameObject("AFKeyLight").AddComponent<Light>(); key.type = LightType.Directional; key.intensity = 1.15f; key.transform.rotation = Quaternion.Euler(38, 150, 0);
            var fill = new GameObject("AFFillLight").AddComponent<Light>(); fill.type = LightType.Directional; fill.intensity = 0.55f; fill.transform.rotation = Quaternion.Euler(20, -30, 0);
            var back = new GameObject("AFRimLight").AddComponent<Light>(); back.type = LightType.Directional; back.intensity = 0.35f; back.transform.rotation = Quaternion.Euler(30, 20, 0);
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = new Color(0.50f, 0.50f, 0.54f);

            var camGo = new GameObject("AFReviewCamera"); camGo.tag = "MainCamera";
            var cam = camGo.AddComponent<Camera>(); cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = new Color(0.30f, 0.32f, 0.36f);
            cam.nearClipPlane = 0.03f; cam.farClipPlane = 40f; cam.fieldOfView = 30f;

            var floor = GameObject.CreatePrimitive(PrimitiveType.Plane); floor.name = "AFFloor"; floor.transform.localScale = new Vector3(2.4f, 1, 1.2f);   // wide enough for several candidates side by side
            var fr = floor.GetComponent<Renderer>(); var fm = new Material(Shader.Find("Standard")); fm.color = new Color(0.22f, 0.23f, 0.26f); fr.sharedMaterial = fm;
            UnityEngine.Object.DestroyImmediate(floor.GetComponent<Collider>());

            var rigGo = new GameObject("AFReviewRig"); var rig = rigGo.AddComponent<AFReviewRig>();
            rig.avatar = inst; rig.cam = cam;
            rig.gestureJson = AssetDatabase.LoadAssetAtPath<TextAsset>("Assets/AFReview/Data/gestures.json");
            rig.identityJson = AssetDatabase.LoadAssetAtPath<TextAsset>(IdentityPath);
            if (rig.identityJson == null) throw new Exception("identity json missing: " + IdentityPath);
            rig.defectJson = AssetDatabase.LoadAssetAtPath<TextAsset>("Assets/AFReview/Data/defects.json");
            rig.reproJson = AssetDatabase.LoadAssetAtPath<TextAsset>("Assets/AFReview/Data/repro.json");
            EditorSceneManager.SaveScene(scene, ScenePath);
            Debug.Log("[AFReview] scene built: " + ScenePath);
        }
    }

    public class AFReviewWindow : EditorWindow
    {
        Vector2 scroll; AFReviewRig rig;
        [MenuItem("AF Review/AF Review window")]
        public static AFReviewWindow ShowWindow()
        {
            var w = GetWindow<AFReviewWindow>("AF Review", true, typeof(SceneView)); w.minSize = new Vector2(380, 400); w.Show(); return w;
        }
        void OnEnable() { EditorApplication.update += Tick; }
        void OnDisable() { EditorApplication.update -= Tick; }
        double last;
        void Tick() { if (EditorApplication.timeSinceStartup - last > 0.08) { last = EditorApplication.timeSinceStartup; Repaint(); } }

        void OnGUI()
        {
            if (!Application.isPlaying)
            {
                var idj = AssetDatabase.LoadAssetAtPath<TextAsset>(Builder.IdentityPath);
                if (AFIdentity.Data == null || AFIdentity.Rows.Count == 0) AFIdentity.Compute(idj);
                EditorGUILayout.HelpBox("EDITOR POSE PLAYBACK - NOT VRChat IK.\nLive skinning needs Play Mode: press the button below. Nothing here modifies the avatar prefab.", MessageType.Warning);
                EditorGUILayout.HelpBox(AFIdentity.Data.lineage + " - " + AFIdentity.Data.statement, MessageType.Info);
                foreach (var r in AFIdentity.Rows) EditorGUILayout.LabelField(r.label, AFIdentity.Short(r.live) + "...  " + (r.Match ? "MATCH" : (r.exists ? "MISMATCH" : "MISSING")));
                EditorGUILayout.LabelField("prefab", AFIdentity.Data.prefab);
                if (GUILayout.Button("Enter Play Mode (start review)", GUILayout.Height(32))) { OpenReview.OpenSceneOnly(); EditorApplication.isPlaying = true; }
                if (GUILayout.Button("Rebuild review scene (additive, Assets/AFReview only)")) Builder.BuildScene();
                return;
            }
            if (rig == null) rig = UnityEngine.Object.FindObjectOfType<AFReviewRig>();
            if (rig == null) { EditorGUILayout.HelpBox("AFReviewRig not found in the open scene. Open Assets/AFReview/AFReview.unity.", MessageType.Error); return; }
            if (!rig.ready) { EditorGUILayout.HelpBox("AF Review is reinitialising: " + rig.Status(), MessageType.Warning); return; }
            rig.DrawBanner(position.width);
            rig.DrawPlaybar(position.width);
            scroll = GUILayout.BeginScrollView(scroll); rig.DrawPanel(); GUILayout.EndScrollView();
            if (GUILayout.Button("Stop Play Mode")) EditorApplication.isPlaying = false;
        }
    }

    [InitializeOnLoad]
    public static class SceneLabel
    {
        static SceneLabel() { SceneView.duringSceneGui += OnScene; }
        static void OnScene(SceneView sv)
        {
            if (AFIdentity.Data == null || AFIdentity.Rows.Count == 0)
            {
                var idj = AssetDatabase.LoadAssetAtPath<TextAsset>(Builder.IdentityPath); if (idj == null) return; AFIdentity.Compute(idj);
            }
            Handles.BeginGUI();
            var r = new Rect(8, 8, Mathf.Min(sv.position.width - 16, 900), 64);
            var o = GUI.color; GUI.color = new Color(0.10f, 0.05f, 0.05f, 0.85f); GUI.DrawTexture(r, Texture2D.whiteTexture); GUI.color = o;
            var st = new GUIStyle(EditorStyles.label) { richText = true, wordWrap = true, normal = { textColor = Color.white } };
            var sb = new System.Text.StringBuilder("<b><color=#FF7070>EDITOR POSE PLAYBACK - NOT VRChat IK</color></b>   " + AFIdentity.Data.lineage + " - " + AFIdentity.Data.statement + "\n");
            foreach (var row in AFIdentity.Rows) sb.Append(row.label).Append(' ').Append(AFIdentity.Short(row.live)).Append("... ").Append(row.Match ? "<color=#5CFF7A>MATCH</color>" : "<color=#FF5050>MISMATCH</color>").Append("   ");
            GUI.Label(new Rect(r.x + 4, r.y + 2, r.width - 8, r.height - 4), sb.ToString(), st);
            Handles.EndGUI();
        }
    }

    public static class OpenReview
    {
        static string Arg(string name) { var a = Environment.GetCommandLineArgs(); for (int i = 0; i < a.Length - 1; i++) if (a[i] == name) return a[i + 1]; return null; }

        public static void OpenSceneOnly()
        {
            if (!File.Exists(Builder.ScenePath)) Builder.BuildScene();
            EditorSceneManager.OpenScene(Builder.ScenePath, OpenSceneMode.Single);
            Debug.Log("[AFReview] Loaded scene " + Builder.ScenePath);
        }

        // GUI launch:  Unity.exe -projectPath <project> -executeMethod AFReview.OpenReview.Open
        public static void Open()
        {
            try
            {
                AssetDatabase.Refresh();
                Builder.BuildScene();
                EditorSceneManager.OpenScene(Builder.ScenePath, OpenSceneMode.Single);
                Debug.Log("[AFReview] Loaded scene " + Builder.ScenePath);
                AFReviewWindow.ShowWindow();
                if (Arg("-afReviewNoPlay") == null)
                    EditorApplication.delayCall += () => { EditorApplication.isPlaying = true; Debug.Log("[AFReview] entering Play Mode"); };
                var status = Path.Combine(Arg("-afReviewOut") ?? "Temp", "gui-open-status.json");
                Directory.CreateDirectory(Path.GetDirectoryName(status));
                File.WriteAllText(status, "{\"opened_utc\":\"" + DateTime.UtcNow.ToString("o") + "\",\"scene\":\"" + Builder.ScenePath + "\",\"play\":" + (Arg("-afReviewNoPlay") == null ? "true" : "false") + "}\n");
            }
            catch (Exception e) { Debug.LogError("[AFReview] open failed: " + e); }
        }

        // automated screenshots (verification): graphics editor, not batch; the rig exits the editor when done
        public static void CaptureRun()
        {
            try
            {
                AssetDatabase.Refresh();
                Builder.BuildScene();
                EditorSceneManager.OpenScene(Builder.ScenePath, OpenSceneMode.Single);
                EditorApplication.delayCall += () => { EditorApplication.isPlaying = true; };
            }
            catch (Exception e) { Debug.LogError("[AFReview] capture setup failed: " + e); EditorApplication.Exit(3); }
        }
    }
}
