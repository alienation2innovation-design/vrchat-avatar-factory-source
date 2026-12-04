// Clear a blueprint id that VRChat has PROVEN does not exist.
//
// `BuildAndTest` self-assigns an id for local testing:
//
//     if (string.IsNullOrWhiteSpace(pM.blueprintId)
//         && VRC_SdkBuilder.ActiveBuildType == BuildType.Test)
//         pM.AssignId(PipelineManager.ContentType.avatar);
//
// An avatar that has only ever been tested therefore carries an id that
// exists nowhere but this machine, and a first publish would try to
// UPDATE it.
//
// THIS IS OPT-IN AND IT RE-PROVES ITSELF. Clearing an id that IS real
// would orphan a published avatar -- every future upload would create a
// duplicate and the original would rot. So this refuses unless VRChat
// itself says, in this run, that the id does not exist.
using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using VRC.Core;
using VRC.SDK3.Avatars.Components;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        /// <summary>
        /// `-executeMethod AvatarFactory.Bridge.IdentityReset`
        /// </summary>
        public static void IdentityReset()
        {
            try
            {
                Errors.Clear();
                Warnings.Clear();
                _testOut = Arg("-afOut");
                _testClock = System.Diagnostics.Stopwatch.StartNew();
                _testDeadlineSeconds = ParseSeconds(
                    Arg("-afAuthTimeout"), 120.0);
                _finished = false;
                _identityStarted = false;
                _identitySettled = false;

                BeginAuthRestore();
                EditorApplication.update += PollIdentityReset;
            }
            catch (Exception exc)
            {
                Errors.Add(exc.GetType().FullName + ": "
                           + exc.Message);
                FinishIdentityReset(null);
            }
        }

        private static void PollIdentityReset()
        {
            if (_finished) return;

            if (!AuthSettled())
            {
                if (_testClock.Elapsed.TotalSeconds
                    > _testDeadlineSeconds)
                {
                    Errors.Add("authentication did not resolve, so the "
                               + "id could not be verified");
                    FinishIdentityReset(null);
                }
                return;
            }

            if (!_identityStarted)
            {
                _identityStarted = true;
                if (!APIUser.IsLoggedIn)
                {
                    Errors.Add("REFUSED: not authenticated, so VRChat "
                               + "cannot be asked whether this id is "
                               + "real. An unverified id is never "
                               + "cleared.");
                    FinishIdentityReset(null);
                    return;
                }
                _pendingBlueprintId = ReadBlueprintIdFromScene();
                if (string.IsNullOrWhiteSpace(_pendingBlueprintId))
                {
                    Warnings.Add("there is no blueprint id to clear");
                    FinishIdentityReset(null);
                    return;
                }
                BeginIdentityCheck(_pendingBlueprintId);
                return;
            }

            if (!_identitySettled)
            {
                if (_testClock.Elapsed.TotalSeconds
                    > _testDeadlineSeconds)
                {
                    Errors.Add("VRChat did not answer, so the id was "
                               + "left alone");
                    FinishIdentityReset(null);
                }
                return;
            }

            FinishIdentityReset(_pendingBlueprintId);
        }

        private static void FinishIdentityReset(string blueprintId)
        {
            if (_finished) return;
            _finished = true;
            EditorApplication.update -= PollIdentityReset;

            var report = new JsonObj()
                .Set("schema", "af-avatar-identity-reset/1")
                .Set("generated_utc", UtcNow())
                .Set("blueprint_id", blueprintId)
                .Set("exists_on_vrchat", _identityExists)
                .Set("owned_by_current_user", _identityOwned);
            if (!string.IsNullOrEmpty(_identityError))
            {
                report.Set("lookup_error", _identityError);
            }

            var cleared = false;
            if (!string.IsNullOrWhiteSpace(blueprintId)
                && Errors.Count == 0)
            {
                if (_identityExists)
                {
                    // The whole point of the guard.
                    Errors.Add(
                        "REFUSED: avatar " + blueprintId + " EXISTS on "
                        + "VRChat. Clearing its id would orphan a "
                        + "published avatar and make every future "
                        + "upload a duplicate.");
                }
                else
                {
                    cleared = ClearBlueprintId(report);
                }
            }

            report.Set("cleared", cleared);
            var ok = Errors.Count == 0 && cleared;
            report.Set("result", ok ? "CLEARED" : "NOT_CLEARED")
                .SetStrings("errors", Errors)
                .SetStrings("warnings", Warnings);
            Write(_testOut, report.ToString());
            EditorApplication.Exit(ok ? 0 : 1);
        }

        private static bool ClearBlueprintId(JsonObj report)
        {
            try
            {
                var manifest = JsonUtility.FromJson<Manifest>(
                    File.ReadAllText(Arg("-afManifest")));
                GameObject root = null;
                foreach (var descriptor in UnityEngine.Object
                             .FindObjectsOfType<VRCAvatarDescriptor>(
                                 true))
                {
                    root = descriptor.gameObject;
                }
                if (root == null)
                {
                    Errors.Add("no avatar in the scene to clear");
                    return false;
                }
                var pipeline = root.GetComponent<PipelineManager>();
                if (pipeline == null)
                {
                    Errors.Add("no PipelineManager to clear");
                    return false;
                }

                Undo.RecordObject(pipeline,
                    "Clear unverifiable blueprint id");
                pipeline.blueprintId = "";
                EditorUtility.SetDirty(pipeline);

                EditorSceneManager.SaveScene(root.scene);
                if (!string.IsNullOrEmpty(manifest.unity.prefab))
                {
                    PrefabUtility.SaveAsPrefabAssetAndConnect(
                        root, manifest.unity.prefab,
                        InteractionMode.AutomatedAction);
                    report.Set("prefab", manifest.unity.prefab);
                }
                AssetDatabase.SaveAssets();
                report.Set("scene", root.scene.path);
                return true;
            }
            catch (Exception exc)
            {
                Errors.Add("the id could not be cleared: "
                           + exc.GetType().Name + ": " + exc.Message);
                return false;
            }
        }
    }
}
