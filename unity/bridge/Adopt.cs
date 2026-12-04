// ADOPT an already-authored prefab (the ship lineage) into the factory's assemble evidence.
//
// `Assemble` rebuilds an avatar from the FBX and the manifest: Humanoid, descriptor, helper constraints.  A ship candidate (tools/phase/LordZShip + AFToggles + AFFx)
// is authored differently -- it carries its own FX controller, contact receivers, toggles and blend-shape correctives -- so re-assembling it would REPLACE the thing
// to be tested with a plainer avatar, and the human-test gate would then certify an avatar nobody built.
//
// This verb leaves the prefab asset untouched and produces the same `af-avatar-assembly/1` report the gate reads, from the prefab as it exists:
// placement, the descriptor's lip sync (applied idempotently and compared before/after, so a change is an error and not a silent edit), humanoid state, SDK
// validation, performance, the digests of the staged FBX and textures, and the saved scene that Build & Test will open.  Nothing is invented: a fact the
// prefab does not carry is absent from the report and the gate refuses on it.
//
//   -executeMethod AvatarFactory.Bridge.AdoptAssemble -afManifest M.json -afOut report.json
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using VRC.Core;
using VRC.SDK3.Avatars.Components;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        public static void AdoptAssemble()
        {
            var code = 1;
            string outPath = null;
            try
            {
                outPath = Arg("-afOut");
                Errors.Clear();
                Warnings.Clear();
                var report = RunAdoption(Arg("-afManifest"));
                var ok = Errors.Count == 0;
                report.Set("result", ok ? "PASS" : "FAIL");
                report.SetStrings("errors", Errors);
                report.SetStrings("warnings", Warnings);
                Write(outPath, report.ToString());
                code = ok ? 0 : 1;
            }
            catch (Exception exc)
            {
                try
                {
                    Write(outPath, new JsonObj().Set("schema", AssemblySchema).Set("result", "ERROR")
                        .Set("exception", exc.GetType().FullName).Set("message", exc.Message).Set("stack", exc.StackTrace ?? "")
                        .SetStrings("errors", Errors).ToString());
                }
                catch (Exception) { }
                code = 2;
            }
            finally
            {
                if (InBatchMode()) EditorApplication.Exit(code);
            }
        }

        private static JsonObj RunAdoption(string manifestPath)
        {
            var report = new JsonObj().Set("schema", AssemblySchema).Set("generated_utc", UtcNow()).Set("unity", UnityFacts())
                .Set("mode", "ADOPT_EXISTING_PREFAB");
            if (string.IsNullOrEmpty(manifestPath) || !File.Exists(manifestPath)) { Errors.Add("no manifest at " + (manifestPath ?? "<none>")); return report; }
            var manifest = JsonUtility.FromJson<Manifest>(File.ReadAllText(manifestPath));
            if (manifest == null || manifest.avatar == null) { Errors.Add("the manifest could not be parsed"); return report; }
            report.Set("avatar_id", manifest.avatar.id);

            report.Set("platform_settings", EnsurePlatformBuildSettings());
            if (Errors.Count > 0) return report;

            var fbxAsset = ImportedFbxPath(manifest);
            var textureAssets = ImportedTextures(manifest);
            report.Set("import", new JsonObj().Set("fbx_asset", fbxAsset).SetStrings("textures", textureAssets)
                .Set("digests", StagedDigests(fbxAsset, textureAssets))
                .Set("digest_note", "sha256 of every asset as it exists inside Assets/ at the moment of adoption"));
            if (string.IsNullOrEmpty(fbxAsset)) return report;

            // What the SDK refuses to build, applied the way assemble does -- but ONLY these settings: assemble's PrepareImport would also force the importer to Generic/NoAvatar, which would destroy the
            // authored Humanoid of an adopted prefab.  Read/Write on the model; streaming mip maps on every staged texture that has mip maps.
            var importSettings = new List<JsonObj>();
            var modelImporter = AssetImporter.GetAtPath(fbxAsset) as ModelImporter;
            if (modelImporter != null && manifest.unity.model_import != null && modelImporter.isReadable != manifest.unity.model_import.readable)
            {
                importSettings.Add(new JsonObj().Set("asset", fbxAsset).Set("isReadable", manifest.unity.model_import.readable));
                modelImporter.isReadable = manifest.unity.model_import.readable;
                modelImporter.SaveAndReimport();
            }
            report.SetObjects("import_settings_applied", importSettings);

            var prefabPath = manifest.unity.prefab;
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
            if (prefab == null) { Errors.Add("the prefab to adopt does not exist: " + prefabPath); return report; }
            var prefabBytes = Sha256OfAsset(prefabPath);
            report.Set("adopted_prefab", new JsonObj().Set("path", prefabPath).Set("sha256", prefabBytes)
                .Set("note", "the prefab asset is NOT modified by this verb; its sha256 is recorded before and after"));

            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var root = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
            if (root == null) { Errors.Add("the prefab could not be instantiated"); return report; }
            root.name = manifest.avatar.id;                              // the scene instance carries the manifest's id (ResolveAvatarRoot); the asset keeps its own name
            root.transform.position = Vector3.zero; root.transform.rotation = Quaternion.identity;

            // streaming mip maps on every texture the avatar's materials actually use (not only the staged copies)
            var wantedTex = manifest.unity.texture_import;
            if (wantedTex != null)
            {
                var used = new HashSet<string>();
                foreach (var rend in root.GetComponentsInChildren<Renderer>(true))
                    foreach (var mat in rend.sharedMaterials)
                    {
                        if (mat == null) continue;
                        foreach (var pn in mat.GetTexturePropertyNames())
                        {
                            var tx = mat.GetTexture(pn);
                            var tp = tx == null ? null : AssetDatabase.GetAssetPath(tx);
                            if (!string.IsNullOrEmpty(tp)) used.Add(tp);
                        }
                    }
                foreach (var texPath in used.OrderBy(x => x, StringComparer.Ordinal))
                {
                    var ti = AssetImporter.GetAtPath(texPath) as TextureImporter;
                    if (ti == null || !ti.mipmapEnabled) continue;
                    var filter = WantedMipFilter(wantedTex.mipmap_filter);
                    if (ti.streamingMipmaps == wantedTex.streaming_mipmaps && ti.streamingMipmapsPriority == wantedTex.streaming_mipmaps_priority && (filter == null || ti.mipmapFilter == filter.Value)) continue;
                    ti.streamingMipmaps = wantedTex.streaming_mipmaps;
                    ti.streamingMipmapsPriority = wantedTex.streaming_mipmaps_priority;
                    if (filter != null) ti.mipmapFilter = filter.Value;
                    ti.SaveAndReimport();
                    importSettings.Add(new JsonObj().Set("asset", texPath).Set("streamingMipmaps", wantedTex.streaming_mipmaps));
                }
                report.SetObjects("import_settings_applied", importSettings);
            }

            var animator = root.GetComponent<Animator>();
            var descriptor = root.GetComponent<VRCAvatarDescriptor>();
            if (descriptor == null) { Errors.Add("the prefab has no VRCAvatarDescriptor"); return report; }

            // humanoid state, read back
            var hum = new JsonObj().Set("animation_type", animator != null && animator.avatar != null ? (animator.avatar.isHuman ? "Humanoid" : "Generic") : "none")
                .Set("avatar_is_valid", animator != null && animator.avatar != null && animator.avatar.isValid)
                .Set("avatar_is_human", animator != null && animator.avatar != null && animator.avatar.isHuman)
                .Set("animator_is_human", animator != null && animator.isHuman)
                .Set("skeleton_bones", animator != null && animator.avatar != null ? animator.avatar.humanDescription.skeleton.Length : 0)
                .Set("mapped_count", animator != null && animator.avatar != null ? animator.avatar.humanDescription.human.Length : 0)
                .Set("built_from", "ModelImporter avatar of the staged FBX (adopted prefab; not rebuilt)");
            report.Set("humanoid", hum);
            if (animator == null || animator.avatar == null || !animator.avatar.isValid || !animator.avatar.isHuman) Errors.Add("the adopted prefab has no valid Humanoid avatar");

            // the descriptor: apply the manifest's lip sync / eye look and compare; a CHANGE to the prefab's own settings is an error
            var beforeVis = descriptor.VisemeBlendShapes == null ? new string[0] : (string[])descriptor.VisemeBlendShapes.Clone();
            var beforeMesh = descriptor.VisemeSkinnedMesh;
            var beforeEye = descriptor.enableEyeLook;
            var beforeView = descriptor.ViewPosition;
            var desc = new JsonObj().Set("present", true);
            desc.Set("lip_sync", ConfigureLipSync(descriptor, root, manifest.descriptor));
            desc.Set("eye_look", ConfigureEyeLook(descriptor, root, manifest.descriptor));
            desc.Set("view_position", new JsonObj().Set("configured", true).Set("adopted_not_reapplied", true)
                .Set("x", descriptor.ViewPosition.x).Set("y", descriptor.ViewPosition.y).Set("z", descriptor.ViewPosition.z));
            report.Set("descriptor", desc);
            var afterVis = descriptor.VisemeBlendShapes == null ? new string[0] : descriptor.VisemeBlendShapes;
            bool enabledByManifest = !beforeEye && descriptor.enableEyeLook && manifest.descriptor != null && manifest.descriptor.eye_look != null && manifest.descriptor.eye_look.adopt_may_enable;
            if (enabledByManifest) desc.Set("eye_look_enabled_by_manifest", true);       // explicit and recorded: the manifest declared adopt_may_enable
            if (!beforeVis.SequenceEqual(afterVis) || beforeMesh != descriptor.VisemeSkinnedMesh || (beforeEye != descriptor.enableEyeLook && !enabledByManifest) || beforeView != descriptor.ViewPosition)
                Errors.Add("the manifest's descriptor would CHANGE the adopted prefab's own lip sync / eye look / viewpoint; reconcile the manifest with the prefab instead of editing it silently");

            var pipeline = root.GetComponent<PipelineManager>();
            if (pipeline == null) { Errors.Add("the adopted prefab has no PipelineManager (the SDK refuses to build without one)"); }
            report.Set("pipeline_manager", new JsonObj().Set("present", pipeline != null)
                .Set("blueprint_id", pipeline == null || string.IsNullOrEmpty(pipeline.blueprintId) ? null : pipeline.blueprintId));

            // the scene Build & Test opens (the prefab itself is not saved over)
            EnsureFolder(Path.GetDirectoryName(manifest.unity.scene));
            if (!EditorSceneManager.SaveScene(scene, manifest.unity.scene)) Errors.Add("the scene could not be saved to " + manifest.unity.scene);
            report.Set("saved", new JsonObj().Set("scene", manifest.unity.scene).Set("prefab", prefabPath).Set("prefab_sha256_after", Sha256OfAsset(prefabPath)));
            if (Sha256OfAsset(prefabPath) != prefabBytes) Errors.Add("the adopted prefab asset changed during adoption");

            VRC.SDKBase.Validation.Performance.Stats.AvatarPerformanceStats.Initialize();
            var validation = Validate(root, manifest);
            report.Set("validation", validation);
            report.Set("sdk_alerts", AlertInventory(root, validation));
            report.Set("placement", PlacementFacts(root));
            report.Set("rig_pose", RigPoseFacts(root, animator));
            return report;
        }
    }
}
