// Push the manifest's metadata onto an avatar that already exists.
//
// WHY THIS IS A SEPARATE STEP, measured from the SDK
//
// `BuildAndUpload` reserves the id first:
//
//     (avatar, firstTimeCreation) =
//         await ReserveAvatarId(avatar, cancellationToken, pM);
//
// and `ReserveAvatarId` REPLACES the record with the server's response
// from `CreateAvatarRecord` -- which never sends styles. So whatever
// `Styles` the caller set on the VRCAvatar is discarded before
// `CreateNewAvatar` ever looks at it, and a first upload lands with no
// styles at all. Verified on the live record: `primary_style: null`.
//
// `VRCApi.UpdateAvatarInfo` is [PublicAPI] and does send them:
//
//     PrimaryStyle = data.Styles.Primary ?? string.Empty,
//     SecondaryStyle = data.Styles.Secondary ?? string.Empty,
//
// So the metadata is applied after the upload, through that. Styles go
// as IDs and come back as display names, which is the SDK's own
// convention and not something this factory invented.
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;
using VRC.Core;
using VRC.SDKBase.Editor.Api;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        private static bool _applyStarted;
        private static bool _applySettled;
        private static string _applyError;
        private static VRCAvatar _applied;

        /// <summary>
        /// `-executeMethod AvatarFactory.Bridge.ApplyMetadata`
        /// </summary>
        public static void ApplyMetadata()
        {
            try
            {
                Errors.Clear();
                Warnings.Clear();
                _testOut = Arg("-afOut");
                _testClock = System.Diagnostics.Stopwatch.StartNew();
                _testDeadlineSeconds = ParseSeconds(
                    Arg("-afAuthTimeout"), 180.0);
                _finished = false;
                _styleFetchStarted = false;
                _stylesSettled = false;
                _applyStarted = false;
                _applySettled = false;

                StartWatchdog(_testDeadlineSeconds,
                    why => FinishApply());
                SetStage("starting", "the SDK to restore the session");
                BeginAuthRestore();
                EditorApplication.update += PollApply;
            }
            catch (Exception exc)
            {
                Errors.Add(exc.GetType().FullName + ": " + exc.Message);
                FinishApply();
            }
        }

        private static void PollApply()
        {
            if (_finished) return;
            try
            {
                if (!AuthSettled()) return;

                if (!_styleFetchStarted)
                {
                    _styleFetchStarted = true;
                    if (!APIUser.IsLoggedIn)
                    {
                        Errors.Add("not authenticated");
                        FinishApply();
                        return;
                    }
                    SetStage("fetching styles",
                        "VRChat's avatar style list");
                    BeginStyleFetch();
                    return;
                }
                if (!_stylesSettled) return;

                if (!_applyStarted)
                {
                    _applyStarted = true;
                    if (!SendMetadata()) FinishApply();
                    return;
                }
                if (_applySettled) FinishApply();
            }
            catch (Exception exc)
            {
                Errors.Add("while applying metadata: "
                           + exc.GetType().FullName + ": "
                           + exc.Message);
                FinishApply();
            }
        }

        private static bool SendMetadata()
        {
            var manifest = JsonUtility.FromJson<Manifest>(
                File.ReadAllText(Arg("-afManifest")));
            _verifyId = ReadBlueprintIdFromScene();
            if (string.IsNullOrWhiteSpace(_verifyId))
            {
                Errors.Add("the avatar has no blueprint id, so there "
                           + "is nothing to update");
                return false;
            }

            var styles = ResolveStylesForUpload(manifest);
            _testReport = new JsonObj()
                .Set("schema", "af-avatar-apply-metadata/1")
                .Set("blueprint_id", _verifyId)
                .Set("styles", styles);
            if (Errors.Count > 0) return false;

            var avatar = new VRCAvatar
            {
                ID = _verifyId,
                Name = manifest.avatar.name,
                Description = manifest.publish != null
                              && manifest.publish.description != null
                    ? manifest.publish.description
                    : manifest.avatar.description,
                Tags = new List<string>(
                    manifest.publish != null
                    && manifest.publish.tags != null
                        ? manifest.publish.tags : new string[0]),
                ReleaseStatus = "private",
                Styles = new VRCAvatar.AvatarStyles
                {
                    Primary = _resolvedPrimaryStyle,
                    Secondary = _resolvedSecondaryStyle,
                },
            };

            SetStage("updating", "VRChat to accept the metadata");
            VRCApi.UpdateAvatarInfo(_verifyId, avatar)
                .ContinueWith(done =>
                {
                    if (done.IsFaulted || done.IsCanceled)
                    {
                        _applyError = done.Exception == null
                            ? "the update failed"
                            : done.Exception.GetBaseException()
                                .Message;
                    }
                    else
                    {
                        _applied = done.Result;
                    }
                    _applySettled = true;
                });
            return true;
        }

        private static void FinishApply()
        {
            if (_finished) return;
            _finished = true;
            StopWatchdog();
            EditorApplication.update -= PollApply;

            if (_testReport == null)
            {
                _testReport = new JsonObj()
                    .Set("schema", "af-avatar-apply-metadata/1");
            }
            if (!string.IsNullOrEmpty(_applyError))
            {
                Errors.Add("VRChat refused the metadata update: "
                           + _applyError);
            }
            else if (_applySettled)
            {
                _testReport.Set("applied", new JsonObj()
                    .Set("name", _applied.Name)
                    .Set("release_status", _applied.ReleaseStatus)
                    .Set("primary_style", _applied.Styles.Primary)
                    .Set("secondary_style", _applied.Styles.Secondary)
                    .Set("tag_count", _applied.Tags == null
                        ? 0 : _applied.Tags.Count));
            }

            var ok = Errors.Count == 0;
            _testReport.Set("generated_utc", UtcNow())
                .Set("progress", WatchdogFacts())
                .Set("result", ok ? "APPLIED" : "FAILED")
                .SetStrings("errors", Errors)
                .SetStrings("warnings", Warnings);
            Write(_testOut, _testReport.ToString());
            EditorApplication.Exit(ok ? 0 : 1);
        }
    }
}
