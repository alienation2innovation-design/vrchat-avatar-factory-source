// VRChat's ownership agreement, surfaced on purpose and OBSERVED.
//
// WHAT THE SDK ACTUALLY DOES  (VRCCopyrightAgreement.cs, and
// VRCSdkControlPanelAvatarBuilder.cs:3670)
//
//     // Front-run the Copyright Agreement to avoid blocking the upload
//     await CheckCopyrightAgreement(pM, avatar);
//     bundlePath = await Build(target, false, overrides);
//
// So `BuildAndUpload` presents the agreement ITSELF, before building.
// The Builder UI is not required to surface it. It throws
// `OwnershipException` only when the human declines.
//
// Inside, the SDK picks between two completely different interactions:
//
//     var section = VRCSdkControlPanel.window?.rootVisualElement
//         ?.Q("builder-panel")?.Q("section-3");
//     if (section != null) Modal.CreateAndShow(..., section);  // in-panel
//     else EditorUtility.DisplayDialog(...);                   // native
//
// WHY THE AGREEMENT IS UNSKIPPABLE. `HasAgreement` returns
//
//     result.Agreed && hasSessionAgreement
//
// -- the SERVER's flag AND a `SessionState` entry. Every factory run is
// a fresh Unity process with empty SessionState, so a previously agreed
// avatar STILL prompts. This is not something to route around; it is
// the reason the gate has to work rather than be avoided.
//
// WHY THE FACTORY FRONT-RUNS IT TOO. Calling
// `CheckCopyrightAgreement` here, in a moment this code controls, is
// what makes the interaction observable: the panel is proven built and
// focused first, and the modal is watched for while the task is
// pending. Because it runs in the SAME editor process, `Agree()` writes
// the SessionState entry, so `BuildAndUpload`'s own check then passes
// and the human is never asked twice.
//
// "THE FUNCTION WAS CALLED" IS NOT EVIDENCE. `Modal` is a public
// VisualElement with a public `IsOpen`, so an in-panel agreement can be
// watched until it is genuinely open, displayed, visible and has a
// non-zero rectangle. That is what this file reports as visible. The
// native branch BLOCKS the main thread, so nothing can observe it while
// it is up -- for that branch visibility is INFERRED, and the report
// says so rather than claiming more than it knows.
using System;
using System.IO;
using System.Threading.Tasks;
using UnityEditor;
using UnityEngine;
using UnityEngine.UIElements;
using VRC.Core;
using VRC.SDK3.Avatars.Components;
using VRC.SDK3A.Editor;
using VRC.SDKBase;
using VRC.SDKBase.Editor.Api;
using VRC.SDKBase.Editor.Elements;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        public const string ConsentSchema = "af-avatar-consent/1";

        //: The agreement the SDK records. Mirrored here only to READ
        //: the server's answer; the factory never writes consent.
        private const string ConsentAgreementCode =
            "content.copyright.owned";
        private const int ConsentAgreementVersion = 1;

        private static JsonObj _consentReport;
        private static JsonObj _consentLifecycle;
        private static Task _consentTask;
        private static bool _consentStarted;
        private static bool _consentUiSeen;
        private static double _consentUiSeenAt;
        private static JsonObj _consentUiEvidence;
        private static int _consentPolls;
        private static string _consentContentId;
        private static PipelineManager _consentPipeline;
        private static VRCAvatar _consentAvatar;
        private static bool _consentAvatarFetched;
        private static bool _consentAvatarSettled;
        private static string _consentAvatarError;
        private static string _consentStage;
        private static string _consentBranch = "unknown";
        private static Task<VRCAgreementCheckResponse> _serverTask;
        private static bool _serverStarted;
        private static string _serverError;
        private static double _serverDeadline;

        /// <summary>
        /// `-executeMethod AvatarFactory.Bridge.ConsentProbe`
        ///
        /// Reaches VRChat's genuine ownership agreement, proves a human
        /// could see it, records what they answered, and confirms the
        /// server holds the consent. Transmits no bundle: this verb has
        /// no builder and never calls BuildAndUpload.
        /// </summary>
        public static void ConsentProbe()
        {
            try
            {
                Errors.Clear();
                Warnings.Clear();
                _finished = false;
                _consentStarted = false;
                _consentUiSeen = false;
                _consentUiEvidence = null;
                _consentPolls = 0;
                _consentTask = null;
                _consentAvatarFetched = false;
                _consentAvatarSettled = false;
                _consentAvatarError = null;
                _consentContentId = null;
                _consentPipeline = null;
                _consentBranch = "unknown";
                _serverTask = null;
                _serverStarted = false;
                _serverError = null;
                _consentLifecycle = new JsonObj();
                _testOut = Arg("-afOut");
                _testClock = System.Diagnostics.Stopwatch.StartNew();
                // Long: a person has to read the agreement and decide.
                _testDeadlineSeconds = ParseSeconds(
                    Arg("-afConsentTimeout"), 600.0);

                _consentReport = new JsonObj()
                    .Set("schema", ConsentSchema)
                    .Set("generated_utc", UtcNow())
                    .Set("unity", UnityFacts())
                    .Set("transmits", false);

                StartWatchdog(_testDeadlineSeconds,
                    why => FinishConsent());
                Step("editor_opened", true, "the editor is running");
                SetStage("starting", "the SDK to restore the session");
                BeginAuthRestore();
                EditorApplication.update += PollConsent;
            }
            catch (Exception exc)
            {
                Errors.Add(exc.GetType().FullName + ": " + exc.Message);
                if (_consentReport == null)
                {
                    _consentReport = new JsonObj()
                        .Set("schema", ConsentSchema);
                }
                FinishConsent();
            }
        }

        /// <summary>One lifecycle step, with the moment it happened.</summary>
        private static void Step(string name, bool reached, string note)
        {
            if (_consentLifecycle == null) return;
            _consentLifecycle.Set(name, new JsonObj()
                .Set("reached", reached)
                .Set("at_seconds", _testClock == null
                    ? 0f : (float)_testClock.Elapsed.TotalSeconds)
                .Set("note", note));
            _consentStage = name;
        }

        private static void PollConsent()
        {
            if (_finished) return;
            try
            {
                PollConsentBody();
            }
            catch (Exception exc)
            {
                Errors.Add("while probing consent: "
                           + exc.GetType().FullName + ": "
                           + exc.Message);
                FinishConsent();
            }
        }

        private static void PollConsentBody()
        {
            if (!AuthSettled()) return;

            if (!APIUser.IsLoggedIn)
            {
                Errors.Add("REFUSED: not authenticated, so VRChat "
                           + "cannot be asked about consent");
                FinishConsent();
                return;
            }

            // --- the avatar this consent is FOR ----------------------
            if (!_consentAvatarFetched)
            {
                _consentAvatarFetched = true;
                if (!ResolveConsentTarget()) return;
                Step("avatar_selected", true,
                    "blueprint " + _consentContentId);
                VRCApi.GetAvatar(_consentContentId, true)
                    .ContinueWith(done =>
                    {
                        if (done.IsFaulted || done.IsCanceled)
                        {
                            _consentAvatarError =
                                done.Exception == null
                                    ? "the request did not complete"
                                    : done.Exception.GetBaseException()
                                        .GetType().Name;
                        }
                        else
                        {
                            _consentAvatar = done.Result;
                        }
                        _consentAvatarSettled = true;
                    });
                return;
            }
            if (!_consentAvatarSettled) return;
            if (!string.IsNullOrEmpty(_consentAvatarError))
            {
                Errors.Add("REFUSED: could not read VRChat's record "
                           + "for " + _consentContentId + " ("
                           + _consentAvatarError + "), so consent "
                           + "cannot be requested for it");
                FinishConsent();
                return;
            }

            // --- the panel, PROVEN built rather than assumed ---------
            if (!_consentStarted)
            {
                var ui = PrepareConsentSurface();
                _consentReport.Set("consent_surface", ui);
                if (Errors.Count > 0)
                {
                    FinishConsent();
                    return;
                }
                if (!_consentSurfaceReady) return;  // still building

                _consentStarted = true;
                Step("consent_ui_requested", true,
                    "CheckCopyrightAgreement invoked on the main "
                    + "thread");
                SetStage("waiting for the human",
                    "VRChat's ownership agreement to be answered");
                _consentTask = VRCCopyrightAgreement
                    .CheckCopyrightAgreement(_consentPipeline,
                        _consentAvatar);
                return;
            }

            // --- watch for the modal WHILE the task is pending -------
            _consentPolls++;
            if (!_consentUiSeen) WatchForConsentUi();

            if (_consentTask == null || !_consentTask.IsCompleted)
            {
                return;
            }

            // THE SERVER'S OWN RECORD, asked for from the editor loop.
            // Blocking here would stop the loop that completes it.
            if (!_serverStarted)
            {
                _serverStarted = true;
                SetStage("confirming consent",
                    "VRChat's own record of the agreement");
                _serverTask = BeginServerConsentCheck(
                    _consentContentId);
                _serverDeadline =
                    _testClock.Elapsed.TotalSeconds + 45.0;
                if (_serverTask == null) FinishConsent();
                return;
            }
            if (_serverTask.IsCompleted
                || _testClock.Elapsed.TotalSeconds > _serverDeadline)
            {
                FinishConsent();
            }
        }

        /// <summary>Start the check; never wait on it here.</summary>
        private static Task<VRCAgreementCheckResponse>
            BeginServerConsentCheck(string contentId)
        {
            if (string.IsNullOrWhiteSpace(contentId)) return null;
            try
            {
                return VRCApi.CheckContentUploadConsent(
                    new VRCAgreementCheckRequest
                    {
                        AgreementCode = ConsentAgreementCode,
                        ContentId = contentId,
                        Version = ConsentAgreementVersion,
                    });
            }
            catch (Exception exc)
            {
                _serverError = exc.GetBaseException().GetType().Name;
                return null;
            }
        }

        /// <summary>The avatar, its PipelineManager and its id.</summary>
        private static bool ResolveConsentTarget()
        {
            var manifestPath = Arg("-afManifest");
            if (string.IsNullOrEmpty(manifestPath)
                || !File.Exists(manifestPath))
            {
                Errors.Add("no manifest at "
                           + (manifestPath ?? "<none>"));
                return false;
            }
            var manifest = JsonUtility.FromJson<Manifest>(
                File.ReadAllText(manifestPath));
            if (manifest == null || manifest.unity == null)
            {
                Errors.Add("the manifest could not be parsed");
                return false;
            }
            _consentReport.Set("avatar_id", manifest.avatar == null
                ? null : manifest.avatar.id);

            var scenePath = manifest.unity.scene;
            if (string.IsNullOrEmpty(scenePath)
                || !File.Exists(scenePath))
            {
                Errors.Add("the assembled scene is missing: "
                           + (scenePath ?? "<none>"));
                return false;
            }
            UnityEditor.SceneManagement.EditorSceneManager.OpenScene(
                scenePath,
                UnityEditor.SceneManagement.OpenSceneMode.Single);
            _consentReport.Set("scene", scenePath);

            var root = ResolveAvatarRoot(manifest, _consentReport);
            if (root == null) return false;

            _consentPipeline = root.GetComponent<PipelineManager>();
            if (_consentPipeline == null)
            {
                Errors.Add("the avatar has no PipelineManager, so "
                           + "there is no id to seek consent for");
                return false;
            }
            _consentContentId = _consentPipeline.blueprintId;
            if (string.IsNullOrWhiteSpace(_consentContentId))
            {
                Errors.Add("the avatar has no blueprint id; consent "
                           + "is recorded per avatar and there is "
                           + "nothing to record it against");
                return false;
            }
            return true;
        }

        /// <summary>
        /// Open the SDK panel, wait for its builder section to be
        /// CONSTRUCTED, focus it, and say whether a human could act.
        ///
        /// `EditorWindow.GetWindow` returns before the UI Toolkit tree
        /// is built, so asking for `section-3` immediately is asking
        /// too early -- and that answer decides which of two very
        /// different interactions the SDK uses.
        /// </summary>
        private static bool _consentSurfaceReady;

        private static JsonObj PrepareConsentSurface()
        {
            var facts = new JsonObj();
            _consentSurfaceReady = false;

            if (!EnsureSdkPanel())
            {
                Errors.Add("the SDK control panel could not be opened");
                return facts.Set("ready", false);
            }
            Step("sdk_panel_enabled", true, "VRCSdkControlPanel open");

            var window = VRCSdkControlPanel.window;
            var root = window == null ? null : window.rootVisualElement;
            var builderPanel = root == null
                ? null : root.Q("builder-panel");
            var section = builderPanel == null
                ? null : builderPanel.Q("section-3");

            facts.Set("panel_open", window != null)
                 .Set("builder_panel_found", builderPanel != null)
                 .Set("section_3_found", section != null)
                 .Set("waited_seconds", _testClock == null
                     ? 0f : (float)_testClock.Elapsed.TotalSeconds);

            IVRCSdkAvatarBuilderApi builder;
            var registered = VRCSdkControlPanel
                .TryGetBuilder(out builder) && builder != null;
            facts.Set("builder_registered", registered);
            if (registered)
            {
                Step("builder_registered", true,
                    builder.GetType().FullName);
            }

            // GIVE THE TREE TIME TO EXIST. Only after the deadline is
            // its absence treated as final.
            if (section == null)
            {
                if (_testClock.Elapsed.TotalSeconds < 45.0)
                {
                    return facts.Set("ready", false)
                        .Set("why", "the builder section is still "
                                    + "being constructed");
                }
                Step("builder_ui_constructed", false,
                    "section-3 never appeared; the SDK will use the "
                    + "native dialog");
                _consentBranch = "native";
                facts.Set("branch", "native")
                     .Set("observable", false)
                     .Set("why",
                         "EditorUtility.DisplayDialog BLOCKS the main "
                         + "thread, so its visibility cannot be "
                         + "observed -- only inferred from a "
                         + "human-scale answer");
                if (InBatchMode())
                {
                    // Unity auto-cancels dialogs in batch mode, so the
                    // human is never asked and the answer is a lie.
                    Errors.Add(
                        "REFUSED: the SDK would use "
                        + "EditorUtility.DisplayDialog, which Unity "
                        + "auto-cancels in batch mode. Nobody would "
                        + "be asked. Run with a visible editor.");
                    return facts.Set("ready", false);
                }
                FocusConsentWindow(facts, window);
                _consentSurfaceReady = true;
            return facts.Set("ready", true);
            }

            Step("builder_ui_constructed", true, "section-3 exists");
            var displayed = builderPanel.resolvedStyle.display
                            != DisplayStyle.None;
            var visible = builderPanel.visible;
            var bounds = builderPanel.worldBound;
            _consentBranch = "in-panel modal";
            facts.Set("branch", "in-panel modal")
                 .Set("observable", true)
                 .Set("builder_panel_displayed", displayed)
                 .Set("builder_panel_visible", visible)
                 .Set("builder_panel_width", bounds.width)
                 .Set("builder_panel_height", bounds.height);

            if (InBatchMode())
            {
                Errors.Add(
                    "REFUSED: a modal cannot be clicked in batch "
                    + "mode. Run with a visible editor.");
                return facts.Set("ready", false);
            }
            if (!displayed || !visible
                || bounds.width <= 0f || bounds.height <= 0f)
            {
                // The documented hang: a modal attached to a subtree
                // nobody is looking at is awaited forever.
                Errors.Add(
                    "REFUSED: the SDK would attach its agreement to a "
                    + "builder panel that is not displayed ("
                    + bounds.width + "x" + bounds.height
                    + "), so nobody could click it and the run would "
                    + "wait forever.");
                return facts.Set("ready", false);
            }

            FocusConsentWindow(facts, window);
            _consentSurfaceReady = true;
            return facts.Set("ready", true);
        }

        private static void FocusConsentWindow(JsonObj facts,
                                               EditorWindow window)
        {
            if (window == null) return;
            try
            {
                window.Show();
                window.Focus();
            }
            catch (Exception exc)
            {
                Warnings.Add("could not focus the SDK panel: "
                             + exc.GetType().Name);
            }
            var focused = EditorWindow.focusedWindow;
            facts.Set("focused_window", focused == null
                    ? null : focused.GetType().FullName)
                 .Set("panel_has_focus", focused == window)
                 .Set("panel_position",
                     window.position.width + "x"
                     + window.position.height);
        }

        /// <summary>
        /// Is VRChat's agreement genuinely on screen right now?
        ///
        /// `Modal` is a public VisualElement with a public `IsOpen`, so
        /// this is an observation rather than an assumption. A modal
        /// that exists but is collapsed, hidden or zero-sized does NOT
        /// count -- those are exactly the states in which a human sees
        /// nothing and the await never returns.
        /// </summary>
        private static void WatchForConsentUi()
        {
            var window = VRCSdkControlPanel.window;
            var root = window == null ? null : window.rootVisualElement;
            if (root == null) return;

            foreach (var modal in root.Query<Modal>().ToList())
            {
                if (!modal.IsOpen) continue;
                var bounds = modal.worldBound;
                var showing = modal.resolvedStyle.display
                                  != DisplayStyle.None
                              && modal.visible
                              && bounds.width > 0f
                              && bounds.height > 0f;
                if (!showing) continue;

                _consentUiSeen = true;
                _consentUiSeenAt = _testClock.Elapsed.TotalSeconds;
                _consentUiEvidence = new JsonObj()
                    .Set("how", "VRC.SDKBase.Editor.Elements.Modal "
                                + "found open in the SDK panel")
                    .Set("is_open", true)
                    .Set("displayed", true)
                    .Set("visible", true)
                    .Set("width", bounds.width)
                    .Set("height", bounds.height)
                    .Set("x", bounds.x)
                    .Set("y", bounds.y)
                    .Set("seen_after_seconds",
                        (float)_consentUiSeenAt)
                    .Set("editor_frames_polled", _consentPolls);
                Step("consent_ui_visible", true,
                    "observed open and on screen at "
                    + bounds.width + "x" + bounds.height);
                return;
            }
        }

        private static void FinishConsent()
        {
            if (_finished) return;
            _finished = true;
            StopWatchdog();
            EditorApplication.update -= PollConsent;

            try
            {
                _consentReport
                    .Set("authentication", AuthFacts())
                    .Set("blueprint_id", _consentContentId)
                    .Set("elapsed_seconds", _testClock == null
                        ? 0f
                        : (float)_testClock.Elapsed.TotalSeconds)
                    .Set("progress", WatchdogFacts())
                    .Set("last_stage", _consentStage);

                var branch = _consentBranch;
                _consentReport.Set("branch", branch);

                // --- what the human did -------------------------
                var answered = _consentTask != null
                               && _consentTask.IsCompleted;
                var accepted = answered
                               && !_consentTask.IsFaulted
                               && !_consentTask.IsCanceled;
                var cancelled = answered && _consentTask.IsFaulted
                                && IsOwnershipRefusal(_consentTask);

                _consentReport
                    .Set("consent_ui_requested", _consentStarted)
                    .Set("consent_ui_visible", _consentUiSeen)
                    .Set("consent_ui_evidence", _consentUiEvidence)
                    .Set("consent_ui_visibility",
                        _consentUiSeen ? "observed"
                            : (branch == "native" && answered
                                ? "inferred: the native dialog blocks "
                                  + "the main thread, so it cannot be "
                                  + "watched while it is up"
                                : "not established"))
                    .Set("answered", answered)
                    .Set("accepted", accepted)
                    .Set("cancelled", cancelled);

                if (answered && _consentTask.IsFaulted)
                {
                    var reason = _consentTask.Exception == null
                        ? "unknown"
                        : _consentTask.Exception.GetBaseException()
                            .GetType().Name;
                    _consentReport.Set("refusal", reason);
                }

                // --- the SERVER's own record --------------------
                _consentReport.Set("server_consent",
                    ReadServerConsent(_consentContentId));

                Verdict(answered, accepted, cancelled, branch);

                // SET LAST, once every step has been recorded.
                // `human_answered` and `server_consent_observed` are
                // written by the two calls above, so a lifecycle
                // captured before them omitted exactly the steps it
                // exists to evidence.
                _consentReport.Set("lifecycle", _consentLifecycle)
                    .Set("last_stage", _consentStage);
            }
            catch (Exception exc)
            {
                Errors.Add("while reporting consent: "
                           + exc.GetType().FullName + ": "
                           + exc.Message);
            }

            var ok = Errors.Count == 0;
            _consentReport
                .Set("result", ok ? "PASS" : "FAIL")
                .SetStrings("errors", Errors)
                .SetStrings("warnings", Warnings);
            Write(_testOut, _consentReport.ToString());
            EditorApplication.Exit(ok ? 0 : 1);
        }

        private static bool IsOwnershipRefusal(Task task)
        {
            if (task == null || task.Exception == null) return false;
            return task.Exception.GetBaseException()
                       .GetType().Name.Contains("Ownership");
        }

        private static void Verdict(bool answered, bool accepted,
                                    bool cancelled, string branch)
        {
            if (!_consentStarted)
            {
                Errors.Add(
                    "the consent interaction was never requested, so "
                    + "nothing about it has been proved (last stage: "
                    + (_consentStage ?? "none") + ")");
                return;
            }
            if (!answered)
            {
                Errors.Add(
                    "VRChat's agreement was requested but never "
                    + "answered within the deadline"
                    + (_consentUiSeen
                        ? " -- it WAS on screen, so it was left "
                          + "unanswered"
                        : " -- and it was never observed on screen, "
                          + "so it may never have appeared"));
                return;
            }
            if (cancelled)
            {
                // Declining is a legitimate answer, not a malfunction.
                Step("human_answered", true, "declined");
                Warnings.Add(
                    "DECLINED: the ownership agreement was not "
                    + "accepted, so nothing may be uploaded. The "
                    + "blueprint id is untouched.");
                return;
            }
            if (!accepted)
            {
                Errors.Add("the agreement failed for a reason other "
                           + "than a decline; see `refusal`");
                return;
            }

            Step("human_answered", true, "accepted");

            // POSITIVELY OBSERVED, or it did not happen. A dialog's
            // return value says what a widget reported; only VRChat's
            // record says what VRChat holds, and the upload depends on
            // the second.
            var server = _serverTask != null
                         && _serverTask.Status
                            == TaskStatus.RanToCompletion
                         && _serverTask.Result.Agreed;
            if (!server)
            {
                Errors.Add(
                    "the agreement was accepted but VRChat's own "
                    + "record could not be confirmed, so consent is "
                    + "NOT proven; see `server_consent`");
                return;
            }
            if (branch == "in-panel modal" && !_consentUiSeen)
            {
                // Accepted, but this run cannot claim it watched it
                // happen -- and saying so is the whole point.
                Warnings.Add(
                    "the agreement was accepted but the modal was "
                    + "never observed open; treat visibility as "
                    + "unproven for this run.");
            }
        }

        /// <summary>
        /// VRChat's OWN record of the consent, read back through the
        /// public API. A returned bool from a dialog says what a
        /// widget reported; this says what VRChat stored.
        /// </summary>
        private static JsonObj ReadServerConsent(string contentId)
        {
            var facts = new JsonObj()
                .Set("agreement_code", ConsentAgreementCode)
                .Set("version", ConsentAgreementVersion);
            if (string.IsNullOrWhiteSpace(contentId))
            {
                return facts.Set("checked", false)
                            .Set("why", "no content id");
            }
            if (!string.IsNullOrEmpty(_serverError))
            {
                return facts.Set("checked", false)
                            .Set("error", _serverError);
            }
            if (_serverTask == null)
            {
                return facts.Set("checked", false)
                    .Set("why", "the check was never started");
            }
            if (!_serverTask.IsCompleted)
            {
                return facts.Set("checked", false)
                    .Set("why", "VRChat had not answered by the "
                                + "deadline");
            }
            if (_serverTask.IsFaulted || _serverTask.IsCanceled)
            {
                return facts.Set("checked", false)
                    .Set("error", _serverTask.Exception == null
                        ? "the request did not complete"
                        : _serverTask.Exception.GetBaseException()
                            .GetType().Name);
            }

            var answer = _serverTask.Result;
            Step("server_consent_observed", true,
                "agreed=" + answer.Agreed);
            return facts
                .Set("checked", true)
                .Set("agreed", answer.Agreed)
                .Set("content_id", answer.ContentId);
        }
    }
}
