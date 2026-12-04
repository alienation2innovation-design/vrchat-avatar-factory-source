// The PRIVATE upload, behind every gate.
//
// Nothing in this file runs unless the factory passed the approval
// tokens for THIS run. They are command-line arguments, not settings:
// a config file that could enable uploading permanently is exactly what
// the gate exists to prevent.
//
// The upload itself is `IVRCSdkAvatarBuilderApi.BuildAndUpload`, the
// documented Public SDK API. Measured from its implementation, it:
//   * verifies upload permissions (`canPublishAvatars`),
//   * requires a `PipelineManager`,
//   * treats an EMPTY `blueprintId` as a first creation and calls
//     `VRCApi.CreateAvatarRecord` to obtain one,
//   * runs `VRCCopyrightAgreement.CheckCopyrightAgreement`, which
//     presents VRChat's OWN agreement -- this factory writes no legal
//     text and paraphrases none,
//   * builds, then uploads, and on a failed FIRST build deletes the
//     record it just reserved and clears the id again.
//
// After a successful first creation the id the SDK assigned is written
// back to the prefab, because an id that lived only in memory would
// make the next publish create a duplicate avatar.
using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using VRC.Core;
using VRC.SDK3.Avatars.Components;
using VRC.SDK3A.Editor;
using VRC.SDKBase.Editor;
using VRC.SDKBase.Editor.Api;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        private static bool _sawUploadSuccess;
        private static Task<VRCAvatar> _publishCheck;
        private static bool _publishCheckStarted;
        private static string _publishCheckError;
        private static string _publishCheckId;
        private static double _publishCheckDeadline;
        private static bool _foreignUpload;
        private static readonly System.Collections.Generic.List<string>
            _uploadErrors =
                new System.Collections.Generic.List<string>();
        private static string _uploadedAvatarId;
        private static GameObject _uploadRoot;
        private static string _uploadPrefabPath;

        /// <summary>
        /// `-executeMethod AvatarFactory.Bridge.PublishUpload`
        /// </summary>
        public static void PublishUpload()
        {
            try
            {
                Errors.Clear();
                Warnings.Clear();
                BuildEvents.Clear();
                _bundlePath = null;
                _lastState = null;
                _finished = false;
                _sawSuccess = false;
                _sawUploadSuccess = false;
                _uploadErrors.Clear();
                _publishCheck = null;
                _publishCheckStarted = false;
                _publishCheckError = null;
                _publishCheckId = null;
                _foreignUpload = false;
                // This verb is the one that may upload.
                _uploadsAllowed = true;
                _uploadedAvatarId = null;
                _testOut = Arg("-afOut");
                _testClock = System.Diagnostics.Stopwatch.StartNew();
                _testDeadlineSeconds = ParseSeconds(
                    Arg("-afBuildTimeout"), 2400.0);

                _testReport = new JsonObj()
                    .Set("schema", PublishSchema)
                    .Set("generated_utc", UtcNow())
                    .Set("unity", UnityFacts())
                    .Set("uploads", true);

                // INSTALLED FIRST, and never removed by a stage
                // transition. This is what turns a lost poller into a
                // sentence instead of 755 seconds of silence.
                StartWatchdog(_testDeadlineSeconds,
                    why => FinishUpload());
                SetStage("starting", "the SDK to restore the session");

                // The same asynchronous restore the preflight does.
                // The upload cannot ask `IsLoggedIn` until it answers.
                _styleFetchStarted = false;
                _stylesSettled = false;
                // Reset alongside them, or a previous verb's verdict
                // survives into this run -- and the one verdict that
                // must never be inherited is who the avatar belongs to.
                _identityStarted = false;
                _identitySettled = false;
                _identityState = IdentityNotChecked;
                _identityExists = false;
                _identityOwned = false;
                _identityError = null;
                BeginAuthRestore();

                // ONE entry path into the stage machine. The previous
                // version had two, and the short one skipped straight
                // to StartUpload with a different poller arrangement.
                EditorApplication.update += PollUploadAuth;
            }
            catch (Exception exc)
            {
                Errors.Add(exc.GetType().FullName + ": " + exc.Message);
                if (_testReport == null)
                {
                    _testReport = new JsonObj()
                        .Set("schema", PublishSchema);
                }
                FinishUpload();
            }
        }

        private static bool StartUpload()
        {
            // ---- the gates, re-checked here ------------------------
            // The factory checks these too. They are checked AGAIN at
            // the point of transmission because that is the only place
            // where being wrong actually publishes something.
            var rights = Arg("-afRightsApproved");
            var final = Arg("-afUploadApproved");
            var gates = new JsonObj()
                .Set("rights_confirmed", rights == "yes")
                .Set("final_upload_approved", final == "yes");
            _testReport.Set("gates", gates);

            // A DRY RUN IS NOT EXEMPT FROM THE GATE; it is upstream of
            // it. It returns before the SDK panel is even opened, so
            // there is no builder, no `BuildAndUpload`, and nothing
            // that can transmit -- the gates are recorded above and
            // are re-checked in full on any run that can. Skipping
            // them here is what lets identity be proved WITHOUT
            // handing anyone an approval token to do it.
            if (!DryRunRequested())
            {
                if (rights != "yes")
                {
                    Errors.Add("REFUSED: rights confirmation was not "
                               + "given for this run");
                    return false;
                }
                if (final != "yes")
                {
                    Errors.Add("REFUSED: final publish approval was "
                               + "not given for this run");
                    return false;
                }
            }

            var manifestPath = Arg("-afManifest");
            if (string.IsNullOrEmpty(manifestPath)
                || !File.Exists(manifestPath))
            {
                Errors.Add("no manifest at " + (manifestPath ?? "<none>"));
                return false;
            }
            var manifest = JsonUtility.FromJson<Manifest>(
                File.ReadAllText(manifestPath));
            if (manifest == null || manifest.avatar == null)
            {
                Errors.Add("the manifest could not be parsed");
                return false;
            }
            _testReport.Set("avatar_id", manifest.avatar.id);

            SetStage("checking visibility", "nothing -- local check");
            // ---- PRIVATE ONLY --------------------------------------
            var visibility = VisibilityFacts(manifest);
            _testReport.Set("visibility", visibility);
            if (Errors.Count > 0) return false;

            // ---- authentication ------------------------------------
            var auth = AuthFacts();
            _testReport.Set("authentication", auth);
            if (!APIUser.IsLoggedIn)
            {
                Errors.Add("REFUSED: not authenticated with VRChat");
                return false;
            }
            if (Errors.Count > 0) return false;

            SetStage("opening the assembled scene", "Unity to load the scene");
            // ---- the assembled scene -------------------------------
            var scenePath = manifest.unity.scene;
            if (string.IsNullOrEmpty(scenePath)
                || !File.Exists(scenePath))
            {
                Errors.Add("the assembled scene is missing: "
                           + (scenePath ?? "<none>"));
                return false;
            }
            EditorSceneManager.OpenScene(scenePath,
                OpenSceneMode.Single);
            _testReport.Set("scene", scenePath);
            _uploadPrefabPath = manifest.unity.prefab;

            var root = ResolveAvatarRoot(manifest, _testReport);
            if (root == null) return false;
            _uploadRoot = root;

            var identity = IdentityFacts(root);
            _testReport.Set("identity", identity);
            if (Errors.Count > 0) return false;

            // ---- the thumbnail -------------------------------------
            var thumbnail = Arg("-afThumbnail");
            var firstCreation = string.IsNullOrWhiteSpace(
                root.GetComponent<PipelineManager>().blueprintId);
            if (firstCreation
                && (string.IsNullOrEmpty(thumbnail)
                    || !File.Exists(thumbnail)))
            {
                // Measured: the SDK requires a thumbnail for first
                // creation. A missing one fails at transmission time.
                Errors.Add("REFUSED: this is a first creation and the "
                           + "SDK requires a thumbnail; none was "
                           + "supplied at " + (thumbnail ?? "<none>"));
                return false;
            }
            _testReport.Set("thumbnail_path", thumbnail);

            // ---- the dry run stops HERE ----------------------------
            // Everything above is what the contradiction was about:
            // the session, the identity, the scene transition and the
            // avatar root. Everything below can transmit. A dry run
            // proves the first half against the live API without ever
            // reaching the second.
            if (Arg("-afDryRun") == "1")
            {
                _testReport.Set("dry_run", true)
                    .Set("stopped_before",
                        "opening the SDK panel and acquiring the "
                        + "builder -- nothing below this point can "
                        + "run, so nothing can be transmitted");
                SetStage("dry run complete",
                    "nothing; the upload path stopped before the "
                    + "builder");
                _sawUploadSuccess = false;
                return false;
            }

            SetStage("opening the SDK panel",
                "the SDK control panel and builder");
            // ---- the builder ---------------------------------------
            if (!EnsureSdkPanel())
            {
                Errors.Add("the SDK control panel could not be opened");
                return false;
            }
            IVRCSdkAvatarBuilderApi builder;
            if (!VRCSdkControlPanel.TryGetBuilder(out builder)
                || builder == null)
            {
                Errors.Add("no IVRCSdkAvatarBuilderApi builder");
                return false;
            }
            _testReport.Set("builder", new JsonObj()
                .Set("acquired", true)
                .Set("type", builder.GetType().FullName));

            // NOBODY ELSE'S UPLOAD. The SDK panel's own Build &
            // Publish button drives the same builder, and a run that
            // starts on top of it produces errors belonging to the
            // other flow -- which is exactly how "Failed to find the
            // built avatar bundle" was mistaken for a factory defect.
            var busy = new JsonObj()
                .Set("upload_state", builder.UploadState.ToString())
                .Set("build_state", builder.BuildState.ToString());
            _testReport.Set("builder_state_before", busy);
            if (builder.UploadState != SdkUploadState.Idle
                || builder.BuildState != SdkBuildState.Idle)
            {
                Errors.Add(
                    "REFUSED: the SDK builder is already busy (upload "
                    + builder.UploadState + ", build "
                    + builder.BuildState + "). Something else in this "
                    + "editor -- most likely the panel's own Build & "
                    + "Publish button -- is already running. Let it "
                    + "finish, then re-run.");
                return false;
            }

            Subscribe(builder);
            SubscribeUpload(builder);

            // RE-RESOLVED, DELIBERATELY. This is where the 755-second
            // hang actually began:
            //
            //   MissingReferenceException: The object of type
            //   'VRCAvatarDescriptor' has been destroyed but you are
            //   still trying to access it.
            //     at AvatarSelector.SetAvatarSelection(...)
            //     at VRCSdkControlPanelAvatarBuilder.SelectAvatar(...)
            //
            // The root was resolved BEFORE the SDK panel was opened,
            // and opening the panel invalidated it. Rather than reason
            // about what the panel does to the scene, the reference is
            // taken again here, immediately before it is used, and
            // checked with Unity's own == so a destroyed object is
            // caught rather than handed to the SDK.
            root = ResolveAvatarRoot(manifest, _testReport);
            if (root == null)
            {
                Errors.Add("the avatar could not be resolved after the "
                           + "SDK panel opened");
                return false;
            }
            _uploadRoot = root;
            _testReport.Set("avatar_reresolved_after_panel", true);

            // BEST EFFORT, AND DELIBERATELY NOT FATAL.
            //
            // This is what actually killed the 755-second run, and the
            // fault is in the panel's UI rather than in our avatar:
            //
            //   MissingReferenceException: ... 'VRCAvatarDescriptor'
            //   has been destroyed
            //     at AvatarSelector.FormatAvatarName(options, avatar)
            //     at PopupField.GetValueToDisplay()
            //     at AvatarSelector.SetAvatarSelection(...)
            //
            // The selector's popup keeps a cached list of descriptors.
            // Loading the assembled scene destroys whatever it captured
            // earlier, and formatting the dropdown label then walks
            // that stale list and touches a dead object.
            //
            // `BuildAndUpload` takes its target as an ARGUMENT and
            // never reads `SelectedAvatar`, so this call only drives
            // the panel's dropdown. A cosmetic call must not be able to
            // fail an upload.
            var selected = false;
            try
            {
                builder.SelectAvatar(root);
                selected = true;
            }
            catch (Exception exc)
            {
                Warnings.Add(
                    "the SDK panel's avatar dropdown could not be set ("
                    + exc.GetType().Name
                    + "); this is cosmetic -- BuildAndUpload takes the "
                    + "avatar as an argument and does not read the "
                    + "panel's selection");
            }
            _testReport.Set("panel_avatar_selected", selected);

            SetStage("building the record", "nothing -- local");
            // ---- the record ----------------------------------------
            var avatar = new VRCAvatar
            {
                Name = manifest.avatar.name,
                Description = manifest.publish != null
                              && manifest.publish.description != null
                    ? manifest.publish.description
                    : (manifest.avatar.description ?? ""),
                Tags = new System.Collections.Generic.List<string>(
                    manifest.publish != null
                    && manifest.publish.tags != null
                        ? manifest.publish.tags
                        : new string[0]),
                ReleaseStatus = "private",
            };
            // STYLES ARE SENT AS IDS. Measured: `CreateNewAvatar`
            // adds `primaryStyle`/`secondaryStyle` only when non-null,
            // beside its own comment that the API "expects either a
            // style ID or no style keys". The preflight resolved the
            // manifest's display names against
            // `VRCApi.GetAvatarStyles()`; an unresolved name never
            // reaches here, because the preflight fails closed.
            var styles = ResolveStylesForUpload(manifest);
            _testReport.Set("styles", styles);
            if (Errors.Count > 0) return false;
            avatar.Styles = new VRCAvatar.AvatarStyles
            {
                Primary = styles.Got("has_primary")
                    ? _resolvedPrimaryStyle : null,
                Secondary = styles.Got("has_secondary")
                    ? _resolvedSecondaryStyle : null,
            };

            var existing = root.GetComponent<PipelineManager>()
                .blueprintId;
            if (!string.IsNullOrWhiteSpace(existing))
            {
                avatar.ID = existing;
            }
            _testReport.Set("record", new JsonObj()
                .Set("primary_style_id", _resolvedPrimaryStyle)
                .Set("secondary_style_id", _resolvedSecondaryStyle)
                .Set("name", avatar.Name)
                .Set("description", avatar.Description)
                .Set("release_status", avatar.ReleaseStatus)
                .Set("tags", string.Join(",", avatar.Tags))
                .Set("id", avatar.ID));

            _buildStartedUtc = DateTime.UtcNow;
            _testReport.Set("upload_started_utc", UtcNow());
            _testReport.Set("invoked",
                "IVRCSdkAvatarBuilderApi.BuildAndUpload("
                + "GameObject, VRCAvatar, thumbnailPath)");
            // REFUSE RATHER THAN HANG. If VRChat is going to ask for
            // its agreement through an interaction nobody can answer
            // in this mode, saying so now is worth more than finding
            // out after twelve minutes of silence.
            var agreementUi = AgreementUiFacts();
            _testReport.Set("agreement_ui_before_upload", agreementUi);
            if (!AgreementIsReachable(agreementUi)) return false;

            // FROM HERE THE SDK OWNS THE RUN. The next thing that
            // can block is VRChat's ownership agreement, which is a
            // human interaction, so the stage says so by name.
            SetStage("uploading",
                "the VRChat SDK: build, then the ownership agreement "
                + "if VRChat asks for one, then the upload");
            _buildTask = builder.BuildAndUpload(root, avatar,
                thumbnail, CancellationToken.None);
            return true;
        }

        private static string _resolvedPrimaryStyle;
        private static string _resolvedSecondaryStyle;

        /// <summary>
        /// Resolve the manifest's style names against VRChat's list,
        /// synchronously -- the list was already fetched by the auth
        /// stage, so nothing blocks here.
        /// </summary>
        private static JsonObj ResolveStylesForUpload(Manifest manifest)
        {
            var facts = new JsonObj();
            _resolvedPrimaryStyle = null;
            _resolvedSecondaryStyle = null;

            var wanted = manifest.publish == null
                ? null : manifest.publish.styles;
            if (wanted == null
                || (string.IsNullOrEmpty(wanted.primary)
                    && string.IsNullOrEmpty(wanted.secondary)))
            {
                return facts.Set("declared", false)
                    .Set("has_primary", false)
                    .Set("has_secondary", false);
            }

            if (_availableStyles == null)
            {
                Errors.Add("REFUSED: the manifest declares avatar "
                           + "styles but VRChat's style list could not "
                           + "be fetched, and a style must be sent as "
                           + "an ID. This factory will not guess one.");
                return facts.Set("declared", true)
                    .Set("resolved", false);
            }

            _resolvedPrimaryStyle = ResolveStyle(_availableStyles,
                wanted.primary, facts);
            _resolvedSecondaryStyle = ResolveStyle(_availableStyles,
                wanted.secondary, facts);
            return facts
                .Set("declared", true)
                .Set("primary_name", wanted.primary)
                .Set("secondary_name", wanted.secondary)
                .Set("primary_id", _resolvedPrimaryStyle)
                .Set("secondary_id", _resolvedSecondaryStyle)
                .Set("has_primary",
                    !string.IsNullOrEmpty(_resolvedPrimaryStyle))
                .Set("has_secondary",
                    !string.IsNullOrEmpty(_resolvedSecondaryStyle))
                .Set("resolved", Errors.Count == 0);
        }

        private static void SubscribeUpload(
            IVRCSdkAvatarBuilderApi builder)
        {
            builder.OnSdkUploadStart += (s, e) =>
                Record("OnSdkUploadStart", null);
            builder.OnSdkUploadProgress += (s, p) =>
                Record("OnSdkUploadProgress",
                    p.status + " " + p.percentage.ToString("F2"));
            builder.OnSdkUploadFinish += (s, m) =>
                Record("OnSdkUploadFinish", m);
            builder.OnSdkUploadSuccess += (s, m) =>
            {
                _sawUploadSuccess = true;
                Record("OnSdkUploadSuccess", m);
            };
            builder.OnSdkUploadError += (s, m) =>
            {
                // COLLECTED, not convicted. The SDK retries, and an
                // error it recovered from must not outvote the success
                // that followed it. Promoted in FinishUpload only if
                // no success ever arrives.
                _uploadErrors.Add(m);
                Record("OnSdkUploadError", m);
            };
            builder.OnSdkUploadStateChange += (s, state) =>
                Record("OnSdkUploadStateChange", state.ToString());
        }

        private static void PollUploadAuth()
        {
            if (_finished) return;
            try
            {
                PollUploadAuthBody();
            }
            catch (Exception exc)
            {
                Errors.Add("while preparing the upload: "
                           + exc.GetType().FullName + ": "
                           + exc.Message);
                FinishUpload();
            }
        }

        private static void PollUploadAuthBody()
        {
            if (!AuthSettled())
            {
                if (_testClock.Elapsed.TotalSeconds > 120.0)
                {
                    _authState = AuthTimedOut;
                    Errors.Add("REFUSED: authentication did not "
                               + "resolve within 120s");
                    EditorApplication.update -= PollUploadAuth;
                    FinishUpload();
                }
                return;
            }
            // THE IDENTITY, BEFORE ANYTHING IS TRANSMITTED. This was
            // the whole defect: the upload path waited for auth and
            // the styles and then built, never once asking VRChat
            // about the blueprint id. `IdentityFacts` then read the
            // field initialisers and reported `create` for an avatar
            // the preflight had just confirmed as `update`.
            if (!_identityStarted)
            {
                _identityStarted = true;
                _pendingBlueprintId = ReadBlueprintIdFromScene();
                if (APIUser.IsLoggedIn
                    && !string.IsNullOrWhiteSpace(_pendingBlueprintId))
                {
                    SetStage("verifying identity",
                        "VRChat's record for " + _pendingBlueprintId);
                    BeginIdentityCheck(_pendingBlueprintId);
                }
                else
                {
                    // No id: a genuine first creation, and the check
                    // itself records that as a confirmed absence.
                    BeginIdentityCheck(null);
                }
                return;
            }
            if (!_identitySettled
                && _testClock.Elapsed.TotalSeconds < 150.0)
            {
                return;
            }

            // The style list needs the session, exactly as in the
            // preflight, and must not be blocked on.
            if (!_styleFetchStarted)
            {
                _styleFetchStarted = true;
                if (APIUser.IsLoggedIn)
                {
                    BeginStyleFetch();
                }
                else
                {
                    _stylesSettled = true;
                }
                return;
            }
            if (!_stylesSettled
                && _testClock.Elapsed.TotalSeconds < 150.0)
            {
                return;
            }

            // SUBSCRIBE BEFORE THE RISKY CALL. Previously this
            // unsubscribed, called StartUpload, and only then
            // subscribed the next poller -- so a throw in the middle
            // left nothing driving the machine at all. The watchdog
            // above now covers that too, but the ordering is fixed
            // because relying on a safety net for ordinary control
            // flow is how safety nets end up load-bearing.
            EditorApplication.update -= PollUploadAuth;
            EditorApplication.update += PollUpload;
            SetStage("starting upload", "the SDK builder to accept the "
                                     + "avatar");
            if (!Guarded("StartUpload", StartUpload))
            {
                FinishUpload();
            }
        }

        private static void PollUpload()
        {
            if (_finished) return;
            try
            {
                if (_buildTask != null && _buildTask.IsCompleted)
                {
                    if (_buildTask.IsFaulted)
                    {
                        RecordFault(_buildTask.Exception);
                    }
                    else if (_buildTask.IsCanceled)
                    {
                        Errors.Add("the upload was cancelled");
                    }
                    _testReport.Set("task_status",
                        _buildTask.Status.ToString());

                    // THE SERVER DECIDES. Asked here, in the editor
                    // that is already authenticated, and polled rather
                    // than waited on.
                    if (_sawUploadSuccess && !DryRunRequested())
                    {
                        if (!_publishCheckStarted)
                        {
                            _publishCheckStarted = true;
                            SetStage("verifying publication",
                                "VRChat to confirm the platform "
                                + "package is attached");
                            _publishCheck = BeginPublishCheck();
                            _publishCheckDeadline =
                                _testClock.Elapsed.TotalSeconds + 60.0;
                            if (_publishCheck == null) FinishUpload();
                            return;
                        }
                        if (!_publishCheck.IsCompleted
                            && _testClock.Elapsed.TotalSeconds
                               < _publishCheckDeadline)
                        {
                            return;
                        }
                    }
                    FinishUpload();
                    return;
                }
                if (_testClock.Elapsed.TotalSeconds
                    > _testDeadlineSeconds)
                {
                    Errors.Add("the upload did not finish within "
                               + _testDeadlineSeconds + "s");
                    FinishUpload();
                }
            }
            catch (Exception exc)
            {
                Errors.Add("while waiting for the upload: "
                           + exc.GetType().FullName + ": "
                           + exc.Message);
                FinishUpload();
            }
        }

        /// <summary>A dry run stopped on purpose, and passed.</summary>
        private static bool DryRunRequested()
        {
            return Arg("-afDryRun") == "1";
        }

        /// <summary>Ask VRChat what it now holds. Never blocking.</summary>
        /// <summary>
        /// The avatar this run published, from whichever source
        /// already knows it.
        ///
        /// `_uploadedAvatarId` is not set until `FinishUpload` reads
        /// the PipelineManager, which is AFTER this check starts. The
        /// live component and the id the identity check already
        /// confirmed both have it now.
        /// </summary>
        private static string PublishedAvatarId()
        {
            if (!string.IsNullOrWhiteSpace(_uploadedAvatarId))
            {
                return _uploadedAvatarId;
            }
            if (_uploadRoot != null)
            {
                var pipeline = _uploadRoot
                    .GetComponent<PipelineManager>();
                if (pipeline != null
                    && !string.IsNullOrWhiteSpace(pipeline.blueprintId))
                {
                    return pipeline.blueprintId;
                }
            }
            return _pendingBlueprintId;
        }

        private static Task<VRCAvatar> BeginPublishCheck()
        {
            var id = PublishedAvatarId();
            if (string.IsNullOrWhiteSpace(id))
            {
                _publishCheckError = "no avatar id to verify";
                return null;
            }
            _publishCheckId = id;
            try
            {
                return VRCApi.GetAvatar(id, true);
            }
            catch (Exception exc)
            {
                _publishCheckError =
                    exc.GetBaseException().GetType().Name;
                return null;
            }
        }

        /// <summary>
        /// Is the platform this run published for actually attached?
        ///
        /// `OnSdkUploadSuccess` says a transfer finished. It has
        /// already, on this avatar, fired for a run that left
        /// `has_android` false. Only the package list settles it.
        /// </summary>
        private static JsonObj PublishVerification()
        {
            var facts = new JsonObj()
                .Set("avatar_id", _publishCheckId ?? _uploadedAvatarId);
            var wanted = Arg("-afVrchatPlatform");
            facts.Set("expected_platform", wanted);

            if (!string.IsNullOrEmpty(_publishCheckError))
            {
                return facts.Set("checked", false)
                    .Set("error", _publishCheckError);
            }
            if (_publishCheck == null)
            {
                return facts.Set("checked", false)
                    .Set("why", "the check was never started");
            }
            if (!_publishCheck.IsCompleted)
            {
                return facts.Set("checked", false)
                    .Set("why", "VRChat had not answered by the "
                                + "deadline");
            }
            if (_publishCheck.IsFaulted || _publishCheck.IsCanceled)
            {
                return facts.Set("checked", false)
                    .Set("error", _publishCheck.Exception == null
                        ? "the request did not complete"
                        : _publishCheck.Exception.GetBaseException()
                            .GetType().Name);
            }

            var record = _publishCheck.Result;
            var coverage = PlatformCoverage(record);
            facts.Set("checked", true)
                 .Set("version", record.Version)
                 .Set("platform_coverage", coverage);

            var present = false;
            foreach (var pkg in record.UnityPackages
                                ?? new System.Collections.Generic
                                    .List<VRCUnityPackage>())
            {
                if (string.IsNullOrEmpty(pkg.AssetUrl)) continue;
                if (pkg.Platform == wanted) present = true;
            }
            facts.Set("platform_present", present);
            return facts;
        }

        private static void FinishUpload()
        {
            if (_finished) return;
            _finished = true;
            StopWatchdog();
            EditorApplication.update -= PollUpload;
            EditorApplication.update -= PollUploadAuth;

            var code = 1;
            try
            {
                _testReport.Set("elapsed_seconds",
                    _testClock == null
                        ? 0f
                        : (float)_testClock.Elapsed.TotalSeconds);
                _testReport.SetObjects("build_events", BuildEvents);
                _testReport.Set("progress", WatchdogFacts());
                _testReport.Set("agreement_ui", AgreementUiFacts());
                _testReport.Set("bundle", BundleFacts(_bundlePath));

                // THE ID THE SDK ASSIGNED, persisted. Without this the
                // next publish would see an empty blueprintId and
                // create a SECOND avatar rather than updating this one.
                if (_uploadRoot != null)
                {
                    var pipeline = _uploadRoot
                        .GetComponent<PipelineManager>();
                    if (pipeline != null
                        && !string.IsNullOrWhiteSpace(
                            pipeline.blueprintId))
                    {
                        _uploadedAvatarId = pipeline.blueprintId;
                        _testReport.Set("persisted",
                            PersistIdentity(pipeline.blueprintId));
                    }
                }
                _testReport.Set("vrchat_avatar_id", _uploadedAvatarId);
                _testReport.Set("upload_success_observed",
                    _sawUploadSuccess);

                _testReport.Set("dry_run", DryRunRequested());

                // Exit code proves nothing. A positive upload-success
                // observation AND a recorded avatar id are the
                // postcondition -- for a run that was trying to
                // upload. A dry run's postcondition is that it stopped
                // before the builder, which is why "no upload
                // happened" is its success rather than its failure.
                // THE POSTCONDITION, applied to the errors too. A
                // success observed for the expected avatar means the
                // SDK recovered; the errors stay in the record as
                // `recovered_errors` rather than becoming the verdict.
                var recovered = _sawUploadSuccess
                                && !string.IsNullOrWhiteSpace(
                                    _uploadedAvatarId);
                _testReport.SetStrings(
                    recovered ? "recovered_errors" : "upload_errors",
                    _uploadErrors);
                // SOME ERRORS ARE NEVER RECOVERED. A missing
                // bundle, an ownership refusal or a permission
                // failure means something failed loudly in this
                // editor -- possibly another flow entirely -- and
                // demoting it is how a PASS was reported for a run
                // that had one.
                foreach (var message in _uploadErrors)
                {
                    var lowered = (message ?? "").ToLowerInvariant();
                    if (lowered.Contains("bundle")
                        || lowered.Contains("ownership")
                        || lowered.Contains("permission"))
                    {
                        Errors.Add("FATAL (not recoverable): " + message);
                    }
                }

                if (recovered && _uploadErrors.Count > 0)
                {
                    Warnings.Add(
                        "the SDK reported " + _uploadErrors.Count
                        + " upload error(s) and then succeeded for "
                        + _uploadedAvatarId
                        + "; recorded as recovered, not failed");
                }
                else
                {
                    foreach (var message in _uploadErrors)
                    {
                        Errors.Add("OnSdkUploadError: " + message);
                    }
                }

                if (!DryRunRequested() && _sawUploadSuccess)
                {
                    var verification = PublishVerification();
                    _testReport.Set("publish_verification",
                        verification);
                    var asked = verification.Got("checked");
                    if (!asked)
                    {
                        // The request never completed. That says
                        // nothing about what VRChat holds, and must
                        // not be written as though it did.
                        Errors.Add(
                            "UNVERIFIED: the upload reported success "
                            + "for " + (_publishCheckId
                                        ?? _uploadedAvatarId)
                            + " but VRChat could not be asked whether "
                            + "the package is attached. This is NOT "
                            + "evidence the platform is missing; see "
                            + "`publish_verification` and re-run "
                            + "`verify`.");
                    }
                    else if (!verification.Got("platform_present"))
                    {
                        // Asked and answered: the package is absent.
                        Errors.Add(
                            "UNVERIFIED: the SDK reported success for "
                            + (_publishCheckId ?? _uploadedAvatarId)
                            + " but VRChat does not show a "
                            + (Arg("-afVrchatPlatform") ?? "?")
                            + " package on it. An upload callback is "
                            + "not publication; see "
                            + "`publish_verification`.");
                    }
                }

                if (DryRunRequested())
                {
                    _testReport.Set("uploaded", false)
                        .Set("why_no_upload",
                            "dry run: stopped before the builder");
                }
                else if (!_sawUploadSuccess)
                {
                    Errors.Add("the SDK never reported an upload "
                               + "success");
                }
                if (!DryRunRequested()
                    && string.IsNullOrEmpty(_uploadedAvatarId))
                {
                    Errors.Add("no VRChat avatar id was recorded, so "
                               + "the upload cannot be verified");
                }

                var ok = Errors.Count == 0;
                _testReport.Set("result", ok ? "PASS" : "FAIL");
                _testReport.SetStrings("errors", Errors);
                _testReport.SetStrings("warnings", Warnings);
                Write(_testOut, _testReport.ToString());
                code = ok ? 0 : 1;
            }
            catch (Exception exc)
            {
                try
                {
                    Write(_testOut, new JsonObj()
                        .Set("schema", PublishSchema)
                        .Set("result", "ERROR")
                        .Set("message", exc.ToString())
                        .ToString());
                }
                catch (Exception)
                {
                }
                code = 2;
            }
            EditorApplication.Exit(code);
        }

        /// <summary>
        /// Write the avatar id into the saved scene and prefab.
        /// </summary>
        private static JsonObj PersistIdentity(string blueprintId)
        {
            var facts = new JsonObj().Set("blueprint_id", blueprintId);
            try
            {
                EditorSceneManager.SaveScene(
                    _uploadRoot.scene);
                facts.Set("scene_saved", true);

                if (!string.IsNullOrEmpty(_uploadPrefabPath))
                {
                    PrefabUtility.SaveAsPrefabAssetAndConnect(
                        _uploadRoot, _uploadPrefabPath,
                        InteractionMode.AutomatedAction);
                    facts.Set("prefab_saved", _uploadPrefabPath);
                }
                AssetDatabase.SaveAssets();
            }
            catch (Exception exc)
            {
                facts.Set("persisted", false)
                    .Set("why", exc.GetType().Name);
                Errors.Add("the avatar id could not be persisted, so a "
                           + "later publish would create a duplicate: "
                           + exc.Message);
            }
            return facts;
        }
    }
}
