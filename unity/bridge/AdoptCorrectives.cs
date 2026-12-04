// Build the manifest's rig.correctives (contacts + FX blend trees, Correctives.cs) onto an ALREADY-ADOPTED prefab -- the ship chain's
// AdoptAssemble (ADOPT_EXISTING_PREFAB) deliberately does not run BuildCorrectives, which only the full Assemble path calls.
//   -executeMethod AvatarFactory.Bridge.AdoptCorrectives -afManifest M.json -afPrefab Assets/.../X_rt.prefab -afOut report.json
// Added 2026-11-03 for the isolated z4a-t07exp driver check. It points the descriptor's FX layer at the correctives controller the way
// Correctives.cs always has (REPLACING any FX_Combined the chain built): fine for an isolated experiment, not for a shipped successor.
using System;
using System.IO;
using UnityEditor;
using UnityEngine;
using VRC.SDK3.Avatars.Components;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        public static void AdoptCorrectives()
        {
            var code = 1;
            string outPath = null;
            try
            {
                outPath = Arg("-afOut");
                Errors.Clear();
                Warnings.Clear();
                var manifestPath = Arg("-afManifest");
                var prefabPath = Arg("-afPrefab");
                var report = new JsonObj().Set("schema", AssemblySchema).Set("generated_utc", UtcNow()).Set("unity", UnityFacts())
                    .Set("mode", "ADOPT_CORRECTIVES_ONLY").Set("prefab", prefabPath ?? "");
                if (string.IsNullOrEmpty(manifestPath) || !File.Exists(manifestPath)) Errors.Add("no manifest at " + (manifestPath ?? "<none>"));
                var prefab = string.IsNullOrEmpty(prefabPath) ? null : AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
                if (prefab == null) Errors.Add("no prefab at " + (prefabPath ?? "<none>"));
                if (Errors.Count == 0)
                {
                    var manifest = JsonUtility.FromJson<Manifest>(File.ReadAllText(manifestPath));
                    var root = PrefabUtility.LoadPrefabContents(prefabPath);
                    try
                    {
                        var descriptor = root.GetComponent<VRCAvatarDescriptor>() ?? root.AddComponent<VRCAvatarDescriptor>();
                        report.Set("correctives", BuildCorrectives(root, manifest, manifestPath, descriptor));
                        if (Errors.Count == 0)
                        {
                            PrefabUtility.SaveAsPrefabAsset(root, prefabPath);
                            AssetDatabase.SaveAssets();
                            report.Set("saved", prefabPath);
                        }
                    }
                    finally { PrefabUtility.UnloadPrefabContents(root); }
                }
                var ok = Errors.Count == 0;
                report.Set("result", ok ? "PASS" : "FAIL").SetStrings("errors", Errors).SetStrings("warnings", Warnings);
                Write(outPath, report.ToString());
                code = ok ? 0 : 1;
            }
            catch (Exception exc)
            {
                try { Write(outPath, new JsonObj().Set("schema", AssemblySchema).Set("result", "ERROR").Set("exception", exc.GetType().FullName).Set("message", exc.Message).Set("stack", exc.StackTrace ?? "").SetStrings("errors", Errors).ToString()); }
                catch (Exception) { }
                code = 2;
            }
            finally
            {
                if (InBatchMode()) EditorApplication.Exit(code);
            }
        }
    }
}
