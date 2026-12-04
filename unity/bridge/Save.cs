// Save the scene and prefab, then validate what was actually saved.
//
// Validation runs on the SAVED object, not on the one still in memory.
// The thing the next slice will build and upload is the asset on disk;
// validating anything else is validating a draft.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using VRC.SDK3.Avatars.Components;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        private static JsonObj SaveEverything(Scene scene,
                                              GameObject root,
                                              Manifest manifest)
        {
            var facts = new JsonObj();
            var scenePath = manifest.unity.scene;
            var prefabPath = manifest.unity.prefab;
            if (string.IsNullOrEmpty(scenePath)
                || string.IsNullOrEmpty(prefabPath))
            {
                Errors.Add("the manifest declares no unity.scene or "
                           + "unity.prefab");
                return facts;
            }

            EnsureFolder(Path.GetDirectoryName(prefabPath));
            EnsureFolder(Path.GetDirectoryName(scenePath));

            // The prefab first: saving it turns the scene object into
            // an instance of it, so the scene records a reference to a
            // real asset rather than a copy of the model.
            var prefab = PrefabUtility.SaveAsPrefabAssetAndConnect(
                root, prefabPath, InteractionMode.AutomatedAction);
            if (prefab == null)
            {
                Errors.Add("the prefab could not be saved to "
                           + prefabPath);
            }
            else
            {
                facts.Set("prefab", prefabPath);
                facts.Set("prefab_has_descriptor",
                    prefab.GetComponent<VRCAvatarDescriptor>() != null);
            }

            if (!EditorSceneManager.SaveScene(scene, scenePath))
            {
                Errors.Add("the scene could not be saved to "
                           + scenePath);
            }
            else
            {
                facts.Set("scene", scenePath);
            }

            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();
            return facts;
        }

        private static void EnsureFolder(string assetFolder)
        {
            if (string.IsNullOrEmpty(assetFolder)) return;
            assetFolder = assetFolder.Replace('\\', '/');
            if (AssetDatabase.IsValidFolder(assetFolder)) return;

            var parts = assetFolder.Split('/');
            var built = parts[0];                       // "Assets"
            for (var i = 1; i < parts.Length; i++)
            {
                var next = built + "/" + parts[i];
                if (!AssetDatabase.IsValidFolder(next))
                {
                    AssetDatabase.CreateFolder(built, parts[i]);
                }
                built = next;
            }
        }

        // -------------------------------------------------------------
        // validation available before Build & Test
        // -------------------------------------------------------------

        private static JsonObj Validate(GameObject root,
                                        Manifest manifest)
        {
            var facts = new JsonObj();

            // VRChat's own content rules. These are RUNTIME classes and
            // need no SDK panel, which is why they can run here rather
            // than inside a build.
            var illegalComponents = VRC.SDK3.Validation.AvatarValidation
                .FindIllegalComponents(root)
                .Select(c => c.GetType().FullName + " on " + c.name)
                .Distinct()
                .OrderBy(s => s, StringComparer.Ordinal)
                .ToList();
            var illegalShaders = VRC.SDK3.Validation.AvatarValidation
                .FindIllegalShaders(root)
                .Select(s => s.name)
                .Distinct()
                .OrderBy(s => s, StringComparer.Ordinal)
                .ToList();

            facts.SetStrings("illegal_components", illegalComponents);
            foreach (var found in illegalComponents)
            {
                // Not platform-gated in the SDK, and not here.
                Errors.Add("illegal component: " + found);
            }

            // THE SHADER WHITELIST IS A MOBILE RULE, NOT A PC ONE.
            // Measured: `AvatarValidation.ShaderWhiteList` contains
            // only `VRChat/Mobile/*` entries, and the SDK's own builder
            // calls FindIllegalShaders inside
            //     #if UNITY_ANDROID || UNITY_IOS
            // On Windows, `Standard` is perfectly legal -- treating it
            // as an error failed a correct avatar, which is the same
            // class of mistake as passing a broken one.
            var target = EditorUserBuildSettings.activeBuildTarget;
            var mobile = target == BuildTarget.Android
                         || target == BuildTarget.iOS;
            facts.Set("shader_whitelist_applies", mobile);
            facts.Set("shader_whitelist_scope",
                "VRChat's shader whitelist is enforced for Android and "
                + "iOS only; this build targets " + target);
            facts.SetStrings(
                mobile ? "illegal_shaders" : "non_mobile_shaders",
                illegalShaders);
            if (mobile)
            {
                foreach (var found in illegalShaders)
                {
                    Errors.Add("illegal shader for " + target + ": "
                               + found);
                }
            }
            else if (illegalShaders.Count > 0)
            {
                Warnings.Add(
                    illegalShaders.Count + " shader(s) are outside "
                    + "VRChat's mobile whitelist and would have to be "
                    + "replaced for a Quest build: "
                    + string.Join(", ", illegalShaders));
            }

            facts.Set("performance", Performance(root, manifest));
            facts.Set("structure", Structure(root));
            facts.Set("semantic_fingerprint", Fingerprint(root));
            return facts;
        }


        /// <summary>
        /// The stats object's own PUBLIC numbers.
        ///
        /// Ratings alone are not enough: "Medium" does not say whether
        /// a budget was missed by one triangle or by forty thousand.
        /// The values are read by reflecting over PUBLIC members only
        /// -- the same public surface `describe` already reports -- so
        /// a field VRChat adds or renames changes the report rather
        /// than breaking the build.
        /// </summary>
        private static JsonObj RawStats(object stats)
        {
            var facts = new JsonObj();
            if (stats == null) return facts;
            var type = stats.GetType();

            foreach (var field in type.GetFields(
                         System.Reflection.BindingFlags.Public
                         | System.Reflection.BindingFlags.Instance))
            {
                TryRecord(facts, field.Name,
                    () => field.GetValue(stats));
            }
            foreach (var property in type.GetProperties(
                         System.Reflection.BindingFlags.Public
                         | System.Reflection.BindingFlags.Instance))
            {
                if (property.GetIndexParameters().Length > 0) continue;
                if (!property.CanRead) continue;
                TryRecord(facts, property.Name,
                    () => property.GetValue(stats));
            }
            return facts;
        }

        private static void TryRecord(JsonObj facts, string name,
                                      System.Func<object> read)
        {
            object value;
            try
            {
                value = read();
            }
            catch (Exception)
            {
                return;
            }
            if (value == null)
            {
                facts.Set(name, (string)null);
                return;
            }
            if (value is int || value is long)
            {
                PerformanceValues[name] = (int)System.Math.Max(
                    int.MinValue, System.Math.Min(int.MaxValue,
                        System.Convert.ToInt64(value)));
                // JsonObj carries int, not long. A size in bytes that
                // does not fit is written as a string rather than
                // silently truncated into a smaller, wrong number.
                var wide = System.Convert.ToInt64(value);
                if (wide >= int.MinValue && wide <= int.MaxValue)
                {
                    facts.Set(name, (int)wide);
                }
                else
                {
                    facts.Set(name, wide.ToString(
                        System.Globalization.CultureInfo
                            .InvariantCulture));
                }
            }
            else if (value is float || value is double)
            {
                facts.Set(name, System.Convert.ToSingle(value));
            }
            else if (value is bool)
            {
                facts.Set(name, (bool)value);
            }
            else if (value is string)
            {
                facts.Set(name, (string)value);
            }
        }

        private static JsonObj Performance(GameObject root,
                                           Manifest manifest)
        {
            var facts = new JsonObj();
            // A fresh measurement every run; stale rows would make the
            // inventory describe a previous avatar.
            PerformanceRatings.Clear();
            PerformanceValues.Clear();
            try
            {
                // The SDK's performance calculator reads a stats LEVEL
                // SET that the SDK loads with its control panel. Headless,
                // nothing has loaded it and the calculator dereferences
                // null. LB-UNITY-AUTO1 measured that batch mode CAN open
                // that panel through Unity's own EditorWindow API, so it
                // is opened here for the same reason: to make the SDK's
                // own code work, not to click anything.
                facts.Set("sdk_panel_opened", EnsureSdkPanel());

                // THE MISSING CALL. AUTO2 recorded
                // `CalculatePerformanceStats` throwing
                // NullReferenceException headless and reported the rank
                // as unavailable. The cause was not the panel: the SDK
                // exposes a PUBLIC static
                // `AvatarPerformanceStats.Initialize()` that loads the
                // stats level set the rating lookup needs, and nothing
                // had called it. No private internals are touched.
                VRC.SDKBase.Validation.Performance.Stats
                    .AvatarPerformanceStats.Initialize();
                facts.Set("stats_initialized", true);

                // WHICH THRESHOLDS. This flag chooses the stats LEVEL
                // SET the ratings are scored against, and it was
                // hardcoded to false. That is invisible on PC and
                // wrong on Android: a Quest build was scored against
                // the WINDOWS budget, where 14,550 triangles is
                // `Excellent` rather than the `Medium` that Quest's
                // 15,000 limit actually makes it. A rank reported
                // against the wrong platform is worse than no rank,
                // because it reads as good news.
                //
                // Taken from the ACTIVE BUILD TARGET, the same source
                // the shader whitelist above uses, so the two can
                // never disagree about which platform is being built.
                var buildTarget =
                    EditorUserBuildSettings.activeBuildTarget;
                var mobile = buildTarget == BuildTarget.Android
                             || buildTarget == BuildTarget.iOS;
                facts.Set("build_target", buildTarget.ToString());
                facts.Set("scored_as_mobile", mobile);
                facts.Set("scored_against",
                    mobile ? "Quest/Android thresholds"
                           : "Windows thresholds");
                var stats = new VRC.SDKBase.Validation.Performance
                    .Stats.AvatarPerformanceStats(mobile);
                VRC.SDKBase.Validation.Performance.AvatarPerformance
                    .CalculatePerformanceStats(
                        manifest.avatar.name ?? root.name, root, stats,
                        mobile);
                facts.Set("measured", RawStats(stats));

                // The RATING needs a stats level set that the SDK
                // loads with its panel; the COUNTS need nothing. They
                // are reported separately so a missing rating cannot
                // take the measurements down with it.
                // EACH CATEGORY IN ITS OWN TRY. One category that
                // throws must not take the other twenty with it, and
                // WHICH ones throw is the evidence that decides whether
                // a supported rank is obtainable in this context.
                var categories = new List<JsonObj>();
                string overallRating = null;
                string overallThrew = null;
                foreach (VRC.SDKBase.Validation.Performance
                             .AvatarPerformanceCategory category
                         in Enum.GetValues(typeof(
                             VRC.SDKBase.Validation.Performance
                                 .AvatarPerformanceCategory)))
                {
                    //  is the enum's
                    // SENTINEL, not a category. Asking for its rating
                    // throws IndexOutOfRange -- which, in a loop that
                    // aborted on the first throw, made it look as
                    // though Overall itself was unobtainable.
                    if (category.ToString().EndsWith("Count")
                        && category.ToString().StartsWith(
                            "AvatarPerformanceCategory"))
                    {
                        continue;
                    }
                    var entry = new JsonObj()
                        .Set("category", category.ToString());
                    var isOverall = category == VRC.SDKBase.Validation
                        .Performance.AvatarPerformanceCategory.Overall;
                    try
                    {
                        var rating = stats
                            .GetPerformanceRatingForCategory(category)
                            .ToString();
                        entry.Set("rating", rating);
                        // Shared with the alert inventory, so the two
                        // can never disagree about what was measured.
                        PerformanceRatings[category.ToString()] = rating;
                        if (isOverall) overallRating = rating;
                    }
                    catch (Exception exc)
                    {
                        entry.Set("rating", (string)null)
                            .Set("threw", exc.GetType().Name);
                        if (isOverall) overallThrew = exc.GetType().Name;
                    }
                    categories.Add(entry);
                }
                facts.SetObjects("categories", categories);
                facts.Set("overall_rating", overallRating);
                if (overallRating == null)
                {
                    facts.Set("performance_rank", "unavailable");
                    facts.Set("performance_rank_threw", overallThrew);
                    Warnings.Add(
                        "performance_rank = unavailable: "
                        + "GetPerformanceRatingForCategory(Overall) "
                        + "threw " + overallThrew
                        + " after AvatarPerformanceStats.Initialize(). "
                        + "The counts are measured; the rank is NOT "
                        + "inferred from them.");
                }
                else
                {
                    facts.Set("performance_rank", overallRating);
                }

                facts.Set("polygons", stats.polyCount.ToString());
                facts.Set("skinned_meshes",
                    stats.skinnedMeshCount.ToString());
                facts.Set("material_slots",
                    stats.materialCount.ToString());
                facts.Set("bones", stats.boneCount.ToString());
            }
            catch (Exception exc)
            {
                // Performance numbers are evidence, not a gate. Losing
                // them must not fail an otherwise good assembly, but
                // they must not be silently absent either.
                Warnings.Add("performance stats unavailable: "
                             + exc.GetType().Name + ": " + exc.Message);
                facts.Set("available", false);
                facts.Set("exception", exc.GetType().FullName);
                // Counts the factory can measure without the SDK, so a
                // report is never simply silent about size.
                facts.Set("measured_here", OwnCounts(root));
            }
            return facts;
        }

        /// <summary>Open the SDK control panel, once, if it is not.</summary>
        private static bool EnsureSdkPanel()
        {
            if (VRCSdkControlPanel.window != null) return true;
            EditorWindow.GetWindow(typeof(VRCSdkControlPanel));
            return VRCSdkControlPanel.window != null;
        }

        /// <summary>Size, counted from the hierarchy itself.</summary>
        private static JsonObj OwnCounts(GameObject root)
        {
            var renderers = root
                .GetComponentsInChildren<SkinnedMeshRenderer>(true);
            var meshes = root.GetComponentsInChildren<MeshRenderer>(true);
            var triangles = 0;
            var materials = new HashSet<Material>();
            foreach (var renderer in renderers)
            {
                if (renderer.sharedMesh != null)
                {
                    triangles += renderer.sharedMesh.triangles.Length / 3;
                }
                foreach (var material in renderer.sharedMaterials)
                {
                    if (material != null) materials.Add(material);
                }
            }
            return new JsonObj()
                .Set("triangles", triangles)
                .Set("skinned_meshes", renderers.Length)
                .Set("mesh_renderers", meshes.Length)
                .Set("materials", materials.Count)
                .Set("transforms",
                    root.GetComponentsInChildren<Transform>(true).Length);
        }

        /// <summary>
        /// A digest of what the avatar IS, not of how Unity wrote it.
        ///
        /// AUTO2 found the prefab byte-identical across runs while the
        /// scene drifted by one `PrefabInstance` fileID -- a value
        /// Unity assigns and which says nothing about the avatar.
        /// Rewriting Unity YAML to force those to match would be
        /// meddling with serialization identity to make a checksum look
        /// tidy, and would risk the very file the next slice uploads.
        ///
        /// So determinism is asserted over the CONFIGURATION: the
        /// hierarchy, the humanoid mapping, the meshes and their
        /// blendshape counts, and every descriptor value the manifest
        /// drove. Two runs that produce the same avatar produce the
        /// same fingerprint, whatever fileIDs Unity chose.
        /// </summary>
        private static JsonObj Fingerprint(GameObject root)
        {
            var parts = new List<string>();

            foreach (var transform in root
                         .GetComponentsInChildren<Transform>(true)
                         .OrderBy(t => PathOf(t), StringComparer.Ordinal))
            {
                parts.Add("T|" + PathOf(transform));
            }

            var animator = root.GetComponent<Animator>();
            if (animator != null && animator.avatar != null)
            {
                parts.Add("A|isHuman=" + animator.isHuman);
                foreach (HumanBodyBones bone in
                         Enum.GetValues(typeof(HumanBodyBones)))
                {
                    if (bone == HumanBodyBones.LastBone) continue;
                    Transform mapped = null;
                    try
                    {
                        mapped = animator.GetBoneTransform(bone);
                    }
                    catch (Exception)
                    {
                        continue;
                    }
                    if (mapped != null)
                    {
                        parts.Add("H|" + bone + "=" + mapped.name);
                    }
                }
            }

            foreach (var renderer in root
                         .GetComponentsInChildren<SkinnedMeshRenderer>(
                             true)
                         .OrderBy(r => r.name, StringComparer.Ordinal))
            {
                var mesh = renderer.sharedMesh;
                parts.Add("M|" + renderer.name + "|blendshapes="
                          + (mesh == null ? 0 : mesh.blendShapeCount)
                          + "|tris="
                          + (mesh == null
                              ? 0 : mesh.triangles.Length / 3));
            }

            var descriptor = root.GetComponent<VRCAvatarDescriptor>();
            if (descriptor != null)
            {
                parts.Add("V|" + descriptor.ViewPosition.ToString("F6"));
                parts.Add("L|" + descriptor.lipSync);
                if (descriptor.VisemeBlendShapes != null)
                {
                    foreach (var shape in descriptor.VisemeBlendShapes)
                    {
                        parts.Add("S|" + shape);
                    }
                }
                parts.Add("E|" + descriptor.enableEyeLook);
                var eyes = descriptor.customEyeLookSettings;
                parts.Add("E|type=" + eyes.eyelidType);
                if (eyes.eyelidsBlendshapes != null)
                {
                    parts.Add("E|lids="
                              + string.Join(",",
                                  eyes.eyelidsBlendshapes.Select(
                                      i => i.ToString())));
                }
                parts.Add("E|left="
                          + (eyes.leftEye == null
                              ? "" : eyes.leftEye.name));
                parts.Add("E|right="
                          + (eyes.rightEye == null
                              ? "" : eyes.rightEye.name));
            }

            var canonical = string.Join("\n", parts);
            string digest;
            using (var sha = System.Security.Cryptography.SHA256
                       .Create())
            {
                digest = BitConverter.ToString(sha.ComputeHash(
                        System.Text.Encoding.UTF8.GetBytes(canonical)))
                    .Replace("-", "").ToLowerInvariant();
            }
            return new JsonObj()
                .Set("sha256", digest)
                .Set("elements", parts.Count)
                .Set("covers",
                    "hierarchy paths, humanoid mapping, mesh blendshape "
                    + "and triangle counts, viewpoint, lip sync mode "
                    + "and visemes, eye look and eyelid configuration")
                .Set("excludes",
                    "Unity-assigned fileIDs and GUIDs, which are "
                    + "serialization identity and not avatar content");
        }

        private static JsonObj Structure(GameObject root)
        {
            var renderers = root
                .GetComponentsInChildren<SkinnedMeshRenderer>(true)
                .Select(r => new JsonObj()
                    .Set("name", r.name)
                    .Set("blend_shapes", r.sharedMesh == null
                        ? 0 : r.sharedMesh.blendShapeCount))
                .ToList();
            var animator = root.GetComponent<Animator>();
            return new JsonObj()
                .Set("root", root.name)
                .Set("has_animator", animator != null)
                .Set("animator_is_human",
                    animator != null && animator.isHuman)
                .Set("transform_count",
                    root.GetComponentsInChildren<Transform>(true).Length)
                .SetObjects("skinned_meshes", renderers);
        }

        private static string UtcNow()
        {
            return DateTime.UtcNow.ToString(
                "yyyy-MM-ddTHH:mm:ssZ",
                System.Globalization.CultureInfo.InvariantCulture);
        }
    }
}
