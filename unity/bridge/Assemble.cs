// manifest -> FBX import -> Humanoid -> scene/prefab -> descriptor.
//
// EVERY AVATAR-SPECIFIC VALUE COMES FROM THE MANIFEST. There is no
// avatar name in this file and there must never be one.
//
// WHY THE AVATAR IS BUILT FROM THE SCENE, NOT BY THE IMPORTER
//
// Measured on this model, the ModelImporter refused to produce a
// Humanoid at all:
//
//   Ambiguous Transform 'Beeruz_Armature/.../Head/LeftEye' and
//   'LeftEye' found in hierarchy for human bone 'LeftEye'. Transform
//   name mapped to a human bone must be unique.
//
// The rig has an eye BONE and an eye MESH sharing one name, and the
// importer resolves human bones by NAME against the FBX hierarchy --
// which nothing can rename, because it is inside the file.
//
// So the Avatar is built with `AvatarBuilder.BuildHumanAvatar`, from
// the instantiated hierarchy, after applying the renames the manifest
// declares. That is a supported public API, it is deterministic, and it
// puts the disambiguation in a reviewable manifest instead of in a
// heuristic. Nothing renames anything this file decided by itself.
//
// FAIL CLOSED. A missing bone, a duplicate name, a missing blendshape,
// an invalid Humanoid: each stops the run and is named in the report. A
// half-configured avatar that reports success is worse than no avatar,
// because the next slice would build on it.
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
        public const string AssemblySchema = "af-avatar-assembly/1";

        /// <summary>
        /// `-executeMethod AvatarFactory.Bridge.Assemble`
        /// </summary>
        public static void Assemble()
        {
            var code = 1;
            string outPath = null;
            try
            {
                outPath = Arg("-afOut");
                Errors.Clear();
                Warnings.Clear();
                var report = RunAssembly(Arg("-afManifest"));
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
                    Write(outPath, new JsonObj()
                        .Set("schema", AssemblySchema)
                        .Set("result", "ERROR")
                        .Set("exception", exc.GetType().FullName)
                        .Set("message", exc.Message)
                        .Set("stack", exc.StackTrace ?? "")
                        .SetStrings("errors", Errors)
                        .ToString());
                }
                catch (Exception)
                {
                }
                code = 2;
            }
            finally
            {
                if (InBatchMode()) EditorApplication.Exit(code);
            }
        }

        private static JsonObj RunAssembly(string manifestPath)
        {
            var report = new JsonObj()
                .Set("schema", AssemblySchema)
                .Set("generated_utc", UtcNow())
                .Set("unity", UnityFacts());

            if (string.IsNullOrEmpty(manifestPath)
                || !File.Exists(manifestPath))
            {
                Errors.Add("no manifest at " + (manifestPath ?? "<none>"));
                return report;
            }
            var manifest = JsonUtility.FromJson<Manifest>(
                File.ReadAllText(manifestPath));
            if (manifest == null || manifest.avatar == null)
            {
                Errors.Add("the manifest could not be parsed");
                return report;
            }
            report.Set("avatar_id", manifest.avatar.id);
            // Opt-in source chain is checked before any project mutation.
            VerifyRelayBlinkBinding(manifest, null);

            // BEFORE the model and textures are imported. The Android
            // texture format decides how every texture below is
            // compressed, so setting it afterwards would import the
            // whole set twice -- or worse, build from the wrong one.
            report.Set("platform_settings",
                EnsurePlatformBuildSettings());
            if (Errors.Count > 0) return report;

            // --- 1. the model, imported without an importer avatar ---
            //
            // THE DIGESTS ARE NOT DECORATION. This block used to record
            // asset FILENAMES and nothing else, so a finished bundle
            // could not prove which bytes it had been built from. That
            // is how a Unity project holding a four-generations-old
            // import produced a build that every other check called
            // fine. A name is not an identity; a digest is.
            var fbxAsset = ImportedFbxPath(manifest);
            var textureAssets = ImportedTextures(manifest);
            report.Set("import", new JsonObj()
                .Set("fbx_asset", fbxAsset)
                .SetStrings("textures", textureAssets)
                .Set("digests",
                    StagedDigests(fbxAsset, textureAssets))
                .Set("digest_note",
                    "sha256 of every asset as it exists inside "
                    + "Assets/ at the moment of assembly. This is what "
                    + "lets a build prove which bytes it used."));

            if (string.IsNullOrEmpty(fbxAsset)) return report;

            var importer = AssetImporter.GetAtPath(fbxAsset)
                as ModelImporter;
            if (importer == null)
            {
                Errors.Add("no ModelImporter for " + fbxAsset
                           + " -- the FBX did not import");
                return report;
            }
            PrepareImport(importer, manifest.unity.model_import);

            var model = AssetDatabase.LoadAssetAtPath<GameObject>(
                fbxAsset);
            if (model == null)
            {
                Errors.Add("the imported model could not be loaded: "
                           + fbxAsset);
                return report;
            }

            // --- 2. scene + instance ---------------------------------
            var scene = EditorSceneManager.NewScene(
                NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var root = (GameObject)PrefabUtility.InstantiatePrefab(model);
            if (root == null)
            {
                Errors.Add("the model could not be instantiated");
                return report;
            }
            // Unpacked because the Avatar, the descriptor and the
            // renames all belong to THIS prefab, not to the imported
            // model it came from.
            PrefabUtility.UnpackPrefabInstance(root,
                PrefabUnpackMode.Completely,
                InteractionMode.AutomatedAction);
            report.Set("source_placement", ApplySourcePlacement(ref root, manifest, manifestPath, fbxAsset));
            if (Errors.Count > 0) return report;
            root.name = manifest.avatar.id;
            root.transform.position = Vector3.zero;
            root.transform.rotation = Quaternion.identity;

            report.Set("disambiguation", ApplyRenames(root, manifest));
            if (Errors.Count > 0) return report;

            // Preserve the original renderer; bind its derived four-frame mesh
            // before descriptor indices are resolved from the shape table.
            report.Set("relay_blink_frames", ApplyRelayBlinkFrames(root, manifest, fbxAsset));

            // --- 3. the Humanoid -------------------------------------
            report.Set("humanoid",
                BuildHumanoid(root, manifest, fbxAsset));
            // WHICH POSE THE SKELETON DESCRIBED (TPoseReference.cs), filed
            // whether or not the build succeeded so a refusal is readable.
            report.Set("humanoid_reference",
                _humanoidReference ?? NoHumanoidReference(
                    "no Humanoid skeleton was built"));
            if (Errors.Count > 0) return report;

            // --- 3b. helper bones driven by VRC Constraints ----------
            report.Set("helper_constraints",
                BuildHelperConstraints(root, manifest));
            if (Errors.Count > 0) return report;

            // --- 4. the descriptor -----------------------------------
            // Same fake-null rule as the Animator above.
            var descriptor = root.GetComponent<VRCAvatarDescriptor>();
            if (descriptor == null)
            {
                descriptor = root.AddComponent<VRCAvatarDescriptor>();
            }
            report.Set("descriptor",
                ConfigureDescriptor(descriptor, root, manifest));

            // --- 4b. corrective shapes on a VRChat runtime driver ----
            report.Set("correctives",
                BuildCorrectives(root, manifest, manifestPath, descriptor));
            if (Errors.Count > 0) return report;

            // --- 4b'. lip-sync companions (teeth, tongue) on the FX layer ---
            report.Set("face_fx",
                BuildFaceFx(root, manifest, descriptor));
            if (Errors.Count > 0) return report;

            // --- 4c. custom Gesture playable layer (declared only) ----
            report.Set("gesture_layer",
                BuildGestureLayer(root, manifest, descriptor));
            if (Errors.Count > 0) return report;

            // MEASURED FROM THE SDK'S OWN BUILD PATH:
            //   if (!target.TryGetComponent<PipelineManager>(out var pM))
            //       throw ... new BuilderException(
            //           "This avatar does not have a PipelineManager");
            // No PipelineManager, no build -- test or upload. It carries
            // the blueprint id, which for a TEST build the SDK assigns
            // itself, so nothing here needs an account.
            var pipeline = root.GetComponent<PipelineManager>();
            if (pipeline == null)
            {
                pipeline = root.AddComponent<PipelineManager>();
            }

            // RESTORE THE AVATAR'S IDENTITY. This step instantiates the
            // imported MODEL, not the existing prefab, so a fresh
            // PipelineManager arrives EMPTY -- and an empty blueprintId
            // makes the next publish create a SECOND avatar and orphan
            // the one already on VRChat. The id is only ever taken from
            // the manifest, where it was written back from what VRChat
            // itself returned; it is never invented here.
            var knownId = manifest.publish == null
                ? null : manifest.publish.blueprint_id;
            if (!string.IsNullOrWhiteSpace(knownId)
                && string.IsNullOrWhiteSpace(pipeline.blueprintId))
            {
                pipeline.blueprintId = knownId;
            }
            report.Set("pipeline_manager", new JsonObj()
                .Set("present", true)
                .Set("blueprint_id",
                    string.IsNullOrEmpty(pipeline.blueprintId)
                        ? null : pipeline.blueprintId)
                .Set("note",
                    "the SDK assigns an id for a test build; a REAL "
                    + "id, once VRChat has returned one, is recorded "
                    + "in the manifest and restored here so "
                    + "re-assembly cannot orphan the avatar"));

            // Declared materials first, so the textures they bind are
            // part of the texture pass below. A no-op when undeclared.
            report.Set("material_overrides",
                ApplyMaterialOverrides(root, manifest));
            if (Errors.Count > 0) return report;

            report.Set("texture_import",
                ConfigureTextures(root, manifest));

            // BEFORE the save, so the prefab that gets written is the
            // one carrying the mobile materials. A no-op on PC.
            report.Set("mobile", ApplyMobileMaterials(root, manifest));
            if (Errors.Count > 0) return report;

            // --- 5. save, then validate what was saved ---------------
            report.Set("saved", SaveEverything(scene, root, manifest));
            if (manifest.unity.relay_blink_frames != null && Errors.Count > 0) return report;
            report.Set("relay_blink_saved", VerifySavedRelayBlink(manifest));
            var validation = Validate(root, manifest);
            report.Set("validation", validation);
            // The SDK panel's findings, as rows rather than pixels.
            // Built after validation so it reuses that measurement.
            report.Set("sdk_alerts", AlertInventory(root, validation));
            // CAN IT STAND? Every other check compares names, counts
            // or budgets; this one asks where the avatar is. The
            // avatar that shipped below the floor passed all of them.
            report.Set("placement", PlacementFacts(root));
            report.Set("source_placement_final", SourcePlacementFinalFacts(root, manifest.unity.source_placement));

            // WHAT POSE DOES UNITY THINK IS NEUTRAL? Placement asks
            // where the avatar is; this asks what shape it is in. The
            // rig ships a modelled A-pose (q10: UpperArm -23.084 deg
            // from horizontal) and BuildHumanAvatar performs no
            // Enforce-T-Pose step, so whether that pose became the
            // muscle reference has to be measured rather than argued.
            report.Set("rig_pose",
                RigPoseFacts(root, root.GetComponent<Animator>()));
            // DOES THE ASSEMBLED AVATAR DRIVE ITS CORRECTIVES? Posed, driven,
            // evaluated and baked here; compared in factory.qa.armcorrectives.
            report.Set("corrective_probe",
                CorrectiveProbe(root, manifest, manifestPath));
            return report;
        }

        // -------------------------------------------------------------
        // import
        // -------------------------------------------------------------

        /// <summary>
        /// No importer avatar: this pipeline builds its own.
        /// </summary>
        private static void PrepareImport(ModelImporter importer,
                                          MModelImport settings)
        {
            var changed = false;
            if (importer.animationType
                != ModelImporterAnimationType.Generic)
            {
                importer.animationType =
                    ModelImporterAnimationType.Generic;
                changed = true;
            }
            if (importer.avatarSetup
                != ModelImporterAvatarSetup.NoAvatar)
            {
                importer.avatarSetup =
                    ModelImporterAvatarSetup.NoAvatar;
                changed = true;
            }
            if (!importer.importBlendShapes)
            {
                importer.importBlendShapes = true;
                changed = true;
            }
            // WHAT THE SDK REFUSES TO BUILD, measured from its own
            // validators rather than discovered at upload time:
            //   "meshes that were imported with Read/Write disabled"
            //   "Blendshape Normals set to 'Calculate' but aren't using
            //    'Legacy Blendshape Normals'"
            // The legacy flag lives on a Unity-INTERNAL property that
            // the SDK reaches by reflection. This factory does not:
            // `importBlendShapeNormals` is public, and any value other
            // than Calculate clears the condition outright.
            if (settings != null)
            {
                if (importer.isReadable != settings.readable)
                {
                    importer.isReadable = settings.readable;
                    changed = true;
                }
                var wantedNormals = ParseNormals(
                    settings.blend_shape_normals);
                if (wantedNormals.HasValue
                    && importer.importBlendShapeNormals
                    != wantedNormals.Value)
                {
                    importer.importBlendShapeNormals =
                        wantedNormals.Value;
                    changed = true;
                }
            }

            // Reimporting an unchanged FBX costs a minute for nothing.
            if (changed) importer.SaveAndReimport();
        }

        private static ModelImporterNormals? ParseNormals(string name)
        {
            if (string.IsNullOrEmpty(name)) return null;
            try
            {
                return (ModelImporterNormals)Enum.Parse(
                    typeof(ModelImporterNormals), name, false);
            }
            catch (Exception)
            {
                Errors.Add("not a ModelImporterNormals value: " + name);
                return null;
            }
        }

        private static string ImportedFbxPath(Manifest manifest)
        {
            var root = manifest.unity.import_root;
            if (string.IsNullOrEmpty(root)
                || manifest.source_assets == null
                || string.IsNullOrEmpty(manifest.source_assets.fbx))
            {
                Errors.Add("the manifest declares no FBX or no "
                           + "unity.import_root");
                return null;
            }
            // The frozen source keeps its own name; the copy inside
            // the project is named for the avatar, so nothing an
            // operator opens carries a retired identity.
            var fileName = string.IsNullOrEmpty(
                manifest.source_assets.fbx_as)
                ? Path.GetFileName(manifest.source_assets.fbx)
                : manifest.source_assets.fbx_as;
            var asset = root + "/" + fileName;
            if (AssetDatabase.LoadAssetAtPath<GameObject>(asset) == null)
            {
                Errors.Add("the FBX is not in the project at " + asset
                           + " -- the factory copies it in before this "
                           + "runs");
                return null;
            }
            return asset;
        }

        /// <summary>
        /// sha256 of every staged asset, keyed by its asset path.
        ///
        /// Read off DISK rather than from Unity's importer, because
        /// the question is "which bytes went in", and Unity's cached
        /// representation is an answer to a different question. An
        /// asset that cannot be read records a null rather than being
        /// omitted: a missing key would read as a file that was never
        /// asked for.
        /// </summary>
        private static JsonObj StagedDigests(string fbxAsset,
                                             List<string> textures)
        {
            var digests = new JsonObj();
            var wanted = new List<string>();
            if (!string.IsNullOrEmpty(fbxAsset)) wanted.Add(fbxAsset);
            if (textures != null) wanted.AddRange(textures);
            foreach (var asset in wanted)
            {
                digests.Set(asset, Sha256OfAsset(asset));
            }
            return digests;
        }

        private static string Sha256OfAsset(string assetPath)
        {
            try
            {
                var full = Path.GetFullPath(assetPath);
                if (!File.Exists(full)) return null;
                using (var stream = File.OpenRead(full))
                using (var sha = System.Security.Cryptography
                                 .SHA256.Create())
                {
                    var hash = sha.ComputeHash(stream);
                    var text = new System.Text.StringBuilder(64);
                    foreach (var b in hash) text.Append(b.ToString("x2"));
                    return text.ToString();
                }
            }
            catch (Exception exc)
            {
                Warnings.Add("could not digest " + assetPath + ": "
                             + exc.GetType().Name);
                return null;
            }
        }

        private static List<string> ImportedTextures(Manifest manifest)
        {
            var found = new List<string>();
            if (manifest.source_assets == null
                || manifest.source_assets.textures == null)
            {
                return found;
            }
            foreach (var texture in manifest.source_assets.textures)
            {
                var asset = manifest.unity.import_root + "/" +
                            Path.GetFileName(texture);
                if (AssetDatabase.LoadAssetAtPath<Texture>(asset) != null)
                {
                    found.Add(asset);
                }
                else
                {
                    Warnings.Add("texture not imported: " + asset);
                }
            }
            return found;
        }

        // -------------------------------------------------------------
        // disambiguation, declared in the manifest
        // -------------------------------------------------------------

        private static JsonObj ApplyRenames(GameObject root,
                                            Manifest manifest)
        {
            var facts = new JsonObj();
            var renames = manifest.rig == null
                ? null : manifest.rig.disambiguate;
            var applied = new List<JsonObj>();
            if (renames == null || renames.Length == 0)
            {
                return facts.SetObjects("renamed", applied);
            }

            foreach (var rename in renames)
            {
                var target = root.transform.Find(rename.path);
                if (target == null)
                {
                    Errors.Add("rig.disambiguate names a transform that "
                               + "is not in the hierarchy: "
                               + rename.path);
                    continue;
                }
                var before = target.name;
                target.name = rename.to;
                applied.Add(new JsonObj()
                    .Set("path", rename.path)
                    .Set("from", before)
                    .Set("to", rename.to)
                    .Set("why", rename.why));
            }
            return facts.SetObjects("renamed", applied);
        }

        // -------------------------------------------------------------
        // the Humanoid, built from the hierarchy we control
        // -------------------------------------------------------------

        /// <summary>
        /// A MUSCLE RANGE THE MANIFEST AUTHORS, for one Humanoid bone.
        ///
        /// Every bone used to be built with `useDefaultValues = true`, so
        /// no range could be changed. On the five-digit Lord Z the pinch
        /// cannot close: the surface search pins `Thumb 1 Stretched` at the
        /// end of Unity's default [-20, +20] on both hands and the pads stop
        /// 8.86 / 7.66 mm apart (verify-16e0b1eb-20260926T225139Z).
        ///
        /// An entry names the bone, the DOF INDEX and the new min/max in
        /// degrees. The dof index is not the muscle order: on a thumb
        /// metacarpal `Thumb Spread` is dof 1 and `Thumb 1 Stretched` is
        /// dof 2 (docs/r14/ZYVRAX-HUMANLIMIT-AUTHORING.md 3b). Every OTHER
        /// dof of that bone keeps Unity's own default range, `center`
        /// stays zero unless an entry authors it (B7, `center` in degrees:
        /// a rotational offset min/max are excursions from; it can move
        /// evaluated neutral, so it is proved by the round trip), and
        /// `axisLength` is the bone's own length to its first child. Whatever is authored is reported, and the motion
        /// probe proves the rest pose and every other muscle unchanged.
        /// </summary>
        private static HumanLimit? AuthoredLimit(MRig rig, string human,
                                                 Transform bone,
                                                 out JsonObj facts)
        {
            facts = null;
            if (rig.human_limits == null) return null;
            var mine = rig.human_limits.Where(l => l.human == human)
                          .ToArray();
            if (mine.Length == 0) return null;
            HumanBodyBones hb;
            if (!Enum.TryParse<HumanBodyBones>(human, out hb))
            {
                Errors.Add("rig.human_limits names " + human
                           + ", which is not a HumanBodyBones slot");
                return null;
            }
            var min = Vector3.zero;
            var max = Vector3.zero;
            var center = Vector3.zero;
            var centered = new List<string>();
            var defaults = new List<string>();
            for (var d = 0; d < 3; d++)
            {
                var m = HumanTrait.MuscleFromBone((int)hb, d);
                if (m < 0) continue;
                min[d] = HumanTrait.GetMuscleDefaultMin(m);
                max[d] = HumanTrait.GetMuscleDefaultMax(m);
                defaults.Add(d + ":" + HumanTrait.MuscleName[m] + "["
                             + min[d] + "," + max[d] + "]");
            }
            var changed = new List<string>();
            foreach (var entry in mine)
            {
                if (entry.dof < 0 || entry.dof > 2
                    || HumanTrait.MuscleFromBone((int)hb, entry.dof) < 0)
                {
                    Errors.Add("rig.human_limits " + human + " dof "
                               + entry.dof + " carries no muscle");
                    return null;
                }
                if (entry.shift != MHumanLimit.CenterAbsent)
                {
                    // B8: the whole default window moved by `shift`
                    if (entry.min != 0f || entry.max != 0f)
                    {
                        Errors.Add("rig.human_limits " + human + " dof " + entry.dof
                                   + ": shift is exclusive with min/max");
                        return null;
                    }
                    var lo = min[entry.dof] + entry.shift;
                    var hi = max[entry.dof] + entry.shift;
                    if (!(lo < 0f && hi > 0f))
                    {
                        Errors.Add("rig.human_limits " + human + " dof " + entry.dof
                                   + " shift " + entry.shift + " leaves the window [" + lo + ", " + hi
                                   + "] without the bind's zero inside it");
                        return null;
                    }
                    min[entry.dof] = lo;
                    max[entry.dof] = hi;
                    changed.Add(entry.dof + ":"
                        + HumanTrait.MuscleName[HumanTrait.MuscleFromBone((int)hb, entry.dof)]
                        + "[" + lo + "," + hi + "] (default shifted " + entry.shift + ")");
                    continue;
                }
                // max 0 (absent) keeps Unity's default extension: an
                // authored flexion must not silently re-state the other side
                if (!(entry.min < 0f && entry.max >= 0f))
                {
                    Errors.Add("rig.human_limits " + human + " dof "
                               + entry.dof + " needs min < 0 <= max");
                    return null;
                }
                min[entry.dof] = entry.min;
                if (entry.max > 0f) max[entry.dof] = entry.max;
                if (entry.center != MHumanLimit.CenterAbsent)
                {
                    if (!(entry.center >= -180f && entry.center <= 180f))
                    {
                        Errors.Add("rig.human_limits " + human + " dof "
                                   + entry.dof + " center " + entry.center
                                   + " is outside [-180, 180]");
                        return null;
                    }
                    center[entry.dof] = entry.center;
                    centered.Add(entry.dof + ":" + entry.center);
                }
                changed.Add(entry.dof + ":"
                    + HumanTrait.MuscleName[
                        HumanTrait.MuscleFromBone((int)hb, entry.dof)]
                    + "[" + min[entry.dof] + "," + max[entry.dof] + "]");
            }
            var child = bone.childCount > 0 ? bone.GetChild(0) : null;
            var axis = child != null ? child.localPosition.magnitude : 0f;
            if (!(axis > 0f))
            {
                Errors.Add("rig.human_limits " + human + ": the bone has "
                           + "no child to measure its axis length from");
                return null;
            }
            facts = new JsonObj()
                .Set("human", human)
                .SetStrings("unity_defaults", defaults)
                .SetStrings("authored", changed)
                .Set("axis_length", axis)
                .Set("center", center.x.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + ","
                               + center.y.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + ","
                               + center.z.ToString("R", System.Globalization.CultureInfo.InvariantCulture))
                .SetStrings("center_authored", centered)
                .Set("why", string.Join(" | ",
                    mine.Select(e => e.why ?? "")));
            return new HumanLimit
            {
                useDefaultValues = false,
                min = min,
                max = max,
                center = center,
                axisLength = axis,
            };
        }

        //: A declared twist fraction in [0, 1], or Unity's 0.5 when absent
        //: (the -1 sentinel); out of range is an ERROR, never clamped.
        private static float TwistValue(string key, float declared, JsonObj report)
        {
            if (declared == -1f)
            {
                report.Set(key, 0.5f).Set(key + "_source", "default (absent)");
                return 0.5f;
            }
            if (declared > 1f || declared < 0f)
            {
                Errors.Add("rig.humanoid_twist." + key + " = " + declared + " is outside [0, 1]");
                report.Set(key + "_source", "REFUSED");
                return 0.5f;
            }
            report.Set(key, declared).Set(key + "_source", "manifest");
            return declared;
        }

        private static JsonObj BuildHumanoid(GameObject root,
                                             Manifest manifest,
                                             string fbxAsset)
        {
            var facts = new JsonObj();
            _humanoidReference = null;
            var rig = manifest.rig;
            if (rig == null || rig.human_bones == null
                || rig.human_bones.Length == 0)
            {
                Errors.Add("the manifest declares no rig.human_bones");
                return facts;
            }
            if (rig.animation_type == "Generic")
            {
                return facts.Set("animation_type", "Generic")
                    .Set("built", false);
            }

            var transforms = root
                .GetComponentsInChildren<Transform>(true);

            // UNIQUENESS FIRST. This is the exact condition the importer
            // failed on, and checking it here turns a warning buried in
            // a 40 MB Unity log into a named error with the paths.
            var byName = new Dictionary<string, List<Transform>>();
            foreach (var transform in transforms)
            {
                List<Transform> bucket;
                if (!byName.TryGetValue(transform.name, out bucket))
                {
                    bucket = new List<Transform>();
                    byName[transform.name] = bucket;
                }
                bucket.Add(transform);
            }

            var humanBones = new List<HumanBone>();
            var mapped = new List<JsonObj>();
            var authoredLimits = new List<JsonObj>();
            // slot (HumanBodyBones spelling) -> its transform, for the
            // T-pose reference solver; no bone name is read from anywhere
            // but the manifest's mapping
            var slotTransforms = new Dictionary<string, Transform>();
            foreach (var pair in rig.human_bones)
            {
                var humanName = HumanTraitName(pair.human);
                if (humanName == null)
                {
                    Errors.Add("not a Unity HumanBodyBones name: "
                               + pair.human);
                    continue;
                }
                List<Transform> found;
                if (!byName.TryGetValue(pair.bone, out found))
                {
                    Errors.Add("the hierarchy has no transform named "
                               + pair.bone + " for humanoid slot "
                               + pair.human);
                    continue;
                }
                if (found.Count > 1)
                {
                    Errors.Add("AMBIGUOUS: " + found.Count
                               + " transforms are named " + pair.bone
                               + " (" + string.Join(" | ",
                                   found.Select(PathOf))
                               + "). A transform name mapped to a human "
                               + "bone must be unique; declare a rename "
                               + "in rig.disambiguate.");
                    continue;
                }
                var bone = new HumanBone
                {
                    humanName = humanName,
                    boneName = pair.bone,
                    limit = new HumanLimit(),
                };
                bone.limit.useDefaultValues = true;
                JsonObj limitFacts;
                var authored = AuthoredLimit(rig, pair.human, found[0],
                                             out limitFacts);
                if (authored.HasValue)
                {
                    bone.limit = authored.Value;
                    authoredLimits.Add(limitFacts);
                }
                humanBones.Add(bone);
                slotTransforms[pair.human] = found[0];
                mapped.Add(new JsonObj()
                    .Set("human", pair.human)
                    .Set("unity_name", humanName)
                    .Set("bone", pair.bone)
                    .Set("path", PathOf(found[0])));
            }

            // Declared gaps must stay gaps.
            var mappedHuman = new HashSet<string>(
                rig.human_bones.Select(b => b.human));
            foreach (var slot in rig.unmapped_bones ?? new string[0])
            {
                if (mappedHuman.Contains(slot))
                {
                    Errors.Add("humanoid slot " + slot + " is declared "
                               + "unmapped but the manifest maps it");
                }
            }
            if (Errors.Count > 0)
            {
                return facts.SetObjects("mapped", mapped);
            }

            // THE SKELETON IS THE T-POSE REFERENCE, by Unity's own
            // definition of SkeletonBone ("the T-pose rotation of the bone
            // in local space"). By default it is every transform in its
            // REST pose -- the pose the model imported in -- which on an
            // A-posed rig makes the A-pose the reference. With
            // rig.humanoid_reference = computed_tpose the arm and leg
            // chains' rotations are a computed T-pose instead
            // (TPoseReference.cs). The scene is never moved either way.
            var referenceMode = HumanoidReferenceMode(rig);
            if (referenceMode == null)
            {
                _humanoidReference = NoHumanoidReference(
                    "rig.humanoid_reference is not a known mode");
                return facts.SetObjects("mapped", mapped);
            }
            var skeleton = ReferenceSkeleton(referenceMode, rig, transforms,
                                             slotTransforms);
            if (skeleton == null)
            {
                return facts.SetObjects("mapped", mapped);
            }
            var localsBeforeBuild = SnapshotLocals(transforms);

            // THE TWIST DISTRIBUTION IS A DECLARED, REPORTED VARIABLE. It was
            // a hidden 0.5 on every build. On 365a8304 with a verified T-pose
            // reference a Get/SetHumanPose round trip still rolled the
            // LowerArm 36 deg and the UpperArm 48 deg about their own axes,
            // the Hand world rotation untouched -- Unity re-spreading the
            // chain's roll by these fractions (calibration matrix M4a).
            var twist = new JsonObj();
            var tw = rig.humanoid_twist ?? new MHumanoidTwist();
            var upperArmTwist = TwistValue("upper_arm", tw.upper_arm, twist);
            var lowerArmTwist = TwistValue("lower_arm", tw.lower_arm, twist);
            var upperLegTwist = TwistValue("upper_leg", tw.upper_leg, twist);
            var lowerLegTwist = TwistValue("lower_leg", tw.lower_leg, twist);
            if (Errors.Count > 0)
            {
                // JsonObj.Set serialises at call time: set the block last
                facts.Set("humanoid_twist", twist);
                return facts.SetObjects("mapped", mapped);
            }

            var description = new HumanDescription
            {
                human = humanBones.ToArray(),
                skeleton = skeleton,
                upperArmTwist = upperArmTwist,
                lowerArmTwist = lowerArmTwist,
                upperLegTwist = upperLegTwist,
                lowerLegTwist = lowerLegTwist,
                armStretch = 0.05f,
                legStretch = 0.05f,
                feetSpacing = 0.0f,
                hasTranslationDoF = false,
            };

            var avatar = AvatarBuilder.BuildHumanAvatar(root,
                description);
            twist.Set("applied_upper_arm", description.upperArmTwist)
                .Set("applied_lower_arm", description.lowerArmTwist)
                .Set("applied_upper_leg", description.upperLegTwist)
                .Set("applied_lower_leg", description.lowerLegTwist);
            facts.Set("humanoid_twist", twist);
            _humanoidReference.Set("live_transforms_after_build",
                LocalsAgainst(localsBeforeBuild, transforms));
            facts.Set("animation_type", "Humanoid")
                .Set("humanoid_reference_mode", referenceMode)
                .Set("skeleton_bones", skeleton.Length)
                .Set("mapped_count", mapped.Count)
                .SetObjects("mapped", mapped)
                .SetObjects("authored_limits", authoredLimits)
                .SetStrings("declared_unmapped",
                    rig.unmapped_bones ?? new string[0]);

            if (avatar == null || !avatar.isValid || !avatar.isHuman)
            {
                Errors.Add("the Humanoid Avatar is not valid (built="
                           + (avatar != null)
                           + ", isValid="
                           + (avatar != null && avatar.isValid)
                           + ", isHuman="
                           + (avatar != null && avatar.isHuman)
                           + "). Unity's own reason is in the log.");
                facts.Set("avatar_is_valid",
                    avatar != null && avatar.isValid);
                facts.Set("avatar_is_human",
                    avatar != null && avatar.isHuman);
                return facts;
            }

            avatar.name = manifest.avatar.id + "-avatar";
            var avatarPath = manifest.unity.import_root + "/"
                             + avatar.name + ".asset";
            AssetDatabase.CreateAsset(avatar, avatarPath);

            // NOT `??`. GetComponent returns Unity's FAKE NULL -- an
            // object that compares equal to null through Unity's
            // overloaded ==, but is not C# null, so ?? keeps it and the
            // next line throws MissingComponentException. Measured, not
            // theorised: that is how this run first failed.
            var animator = root.GetComponent<Animator>();
            if (animator == null) animator = root.AddComponent<Animator>();
            animator.avatar = avatar;
            animator.applyRootMotion = false;

            // THE TWIST THE SUPPLIED REFERENCE SPENDS: muscles read with the
            // scene posed to `skeleton`, restore proved bit-exact
            // (TPoseReference.cs; the subject of twist_consumed_at_rest).
            _humanoidReference.Set(ReferenceReadbackKey,
                ReferenceMuscleReadback(animator, root.transform, transforms, skeleton));

            facts.Set("avatar_is_valid", avatar.isValid)
                .Set("avatar_is_human", avatar.isHuman)
                .Set("avatar_asset", avatarPath)
                .Set("animator_is_human", animator.isHuman)
                .Set("built_from",
                    "AvatarBuilder.BuildHumanAvatar(scene hierarchy; "
                    + "skeleton reference: " + referenceMode + ")");
            return facts;
        }

        /// <summary>
        /// The texture settings the SDK refuses to build without.
        ///
        /// Measured from its own validator: `mipmapEnabled &&
        /// !streamingMipmaps` blocks the build. Both properties are
        /// public TextureImporter API; the same materials the SDK walks
        /// are walked here.
        /// </summary>
        private static JsonObj ConfigureTextures(GameObject root,
                                                 Manifest manifest)
        {
            var facts = new JsonObj();
            var wanted = manifest.unity.texture_import;
            if (wanted == null)
            {
                return facts.Set("declared", false);
            }

            var textures = new HashSet<Texture>();
            var normalMaps = new HashSet<Texture>();
            var otherUse = new HashSet<Texture>();
            foreach (var renderer in root
                         .GetComponentsInChildren<Renderer>(true))
            {
                foreach (var material in renderer.sharedMaterials)
                {
                    if (material == null) continue;
                    var shader = material.shader;
                    if (shader == null) continue;
                    var count = ShaderUtil.GetPropertyCount(shader);
                    for (var i = 0; i < count; i++)
                    {
                        if (ShaderUtil.GetPropertyType(shader, i)
                            != ShaderUtil.ShaderPropertyType.TexEnv)
                        {
                            continue;
                        }
                        var propName = ShaderUtil.GetPropertyName(shader, i);
                        var texture = material.GetTexture(propName);
                        if (texture == null) continue;
                        textures.Add(texture);
                        if (propName == "_BumpMap") normalMaps.Add(texture);
                        else otherUse.Add(texture);
                    }
                }
            }

            var changed = new List<JsonObj>();
            var normalChanges = ConfigureNormalMaps(
                wanted, normalMaps, otherUse);
            var sizeChanges = ConfigureMaxTextureSize(wanted, textures);
            foreach (var texture in textures)
            {
                var path = AssetDatabase.GetAssetPath(texture);
                if (string.IsNullOrEmpty(path)) continue;
                var importer = AssetImporter.GetAtPath(path)
                    as TextureImporter;
                if (importer == null) continue;
                // Only textures that HAVE mipmaps. Turning them on
                // for one that does not is a memory decision nobody
                // asked this to make.
                if (!importer.mipmapEnabled) continue;

                var filter = WantedMipFilter(wanted.mipmap_filter);
                var streamingOk =
                    importer.streamingMipmaps
                        == wanted.streaming_mipmaps
                    && importer.streamingMipmapsPriority
                        == wanted.streaming_mipmaps_priority;
                var filterOk = filter == null
                               || importer.mipmapFilter == filter.Value;
                if (streamingOk && filterOk) continue;

                var note = new JsonObj().Set("asset", path);
                if (!streamingOk)
                {
                    importer.streamingMipmaps =
                        wanted.streaming_mipmaps;
                    importer.streamingMipmapsPriority =
                        wanted.streaming_mipmaps_priority;
                    note.Set("streaming_mipmaps",
                        wanted.streaming_mipmaps);
                }
                if (!filterOk)
                {
                    // The SDK's own remedy for its Box-filter notice.
                    note.Set("mipmap_filter_was",
                        importer.mipmapFilter.ToString());
                    importer.mipmapFilter = filter.Value;
                    note.Set("mipmap_filter", filter.Value.ToString());
                }
                importer.SaveAndReimport();
                changed.Add(note);
            }
            return facts
                .Set("declared", true)
                .Set("textures_examined", textures.Count)
                .SetObjects("changed", changed)
                .Set("normal_maps_declared", wanted.normal_maps)
                .Set("normal_map_textures", normalMaps.Count)
                .SetObjects("normal_map_changes", normalChanges)
                .Set("max_texture_size_declared", wanted.max_texture_size)
                .SetObjects("max_texture_size_changes", sizeChanges);
        }

        /// <summary>
        /// A texture a material binds as `_BumpMap` must be imported as
        /// a Normal map. Imported as Default it is sRGB-decoded in a
        /// linear project, so the Standard shader's UnpackNormal reads
        /// wrong normals (measured: a flat 0.5 became 0.21) and the
        /// block-compressed result shatters into rectangular patches.
        /// Only textures bound to `_BumpMap` and to nothing else are
        /// touched; every change is reported, before and after.
        /// </summary>
        private static List<JsonObj> ConfigureNormalMaps(
            MTextureImport wanted, HashSet<Texture> normalMaps,
            HashSet<Texture> otherUse)
        {
            var changes = new List<JsonObj>();
            if (!wanted.normal_maps) return changes;
            foreach (var texture in normalMaps)
            {
                var path = AssetDatabase.GetAssetPath(texture);
                if (string.IsNullOrEmpty(path)) continue;
                var importer = AssetImporter.GetAtPath(path)
                    as TextureImporter;
                if (importer == null) continue;
                var note = new JsonObj().Set("asset", path)
                    .Set("type_was", importer.textureType.ToString())
                    .Set("srgb_was", importer.sRGBTexture);
                if (otherUse.Contains(texture))
                {
                    Warnings.Add("normal map " + path + " is also bound "
                        + "to a non-normal slot; left alone");
                    changes.Add(note.Set("changed", false)
                        .Set("skipped", "also bound to a non-normal slot"));
                    continue;
                }
                if (importer.textureType == TextureImporterType.NormalMap)
                {
                    changes.Add(note.Set("changed", false)
                        .Set("type", importer.textureType.ToString())
                        .Set("srgb", importer.sRGBTexture));
                    continue;
                }
                importer.textureType = TextureImporterType.NormalMap;
                importer.SaveAndReimport();
                changes.Add(note.Set("changed", true)
                    .Set("type", importer.textureType.ToString())
                    .Set("srgb", importer.sRGBTexture));
            }
            return changes;
        }

        /// <summary>
        /// The mipmap filter the manifest asks for, or null to leave
        /// whatever the importer already has.
        /// </summary>
        private static TextureImporterMipFilter? WantedMipFilter(
            string name)
        {
            if (string.IsNullOrWhiteSpace(name)) return null;
            switch (name.Trim().ToLowerInvariant())
            {
                case "kaiser":
                    return TextureImporterMipFilter.KaiserFilter;
                case "box":
                    return TextureImporterMipFilter.BoxFilter;
                default:
                    Warnings.Add("unknown mipmap_filter '" + name
                                 + "'; the importer is left alone");
                    return null;
            }
        }

        private static string PathOf(Transform transform)
        {
            var parts = new List<string>();
            while (transform != null)
            {
                parts.Add(transform.name);
                transform = transform.parent;
            }
            parts.Reverse();
            return string.Join("/", parts);
        }

        /// <summary>
        /// `HumanBone.humanName` is NOT the `HumanBodyBones` enum name.
        ///
        /// Measured: the enum is `LeftThumbProximal`, the human name is
        /// `Left Thumb Proximal`. `HumanTrait.BoneName` is indexed by
        /// the enum value, so the enum is parsed and the SDK's own
        /// table consulted -- never a string built by hand.
        /// </summary>
        private static string HumanTraitName(string enumName)
        {
            HumanBodyBones parsed;
            try
            {
                parsed = (HumanBodyBones)Enum.Parse(
                    typeof(HumanBodyBones), enumName, false);
            }
            catch (Exception)
            {
                return null;
            }
            var index = (int)parsed;
            var table = HumanTrait.BoneName;
            if (index < 0 || index >= table.Length) return null;
            return table[index];
        }
    }
}
