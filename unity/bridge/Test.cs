// Build & Test, through VRChat's Public SDK API.
//
// WHY THIS ONE CANNOT USE `-quit`
//
// `BuildAndTest` is async and its completion depends on Unity's editor
// loop: the SDK registers build callbacks and waits on
// TaskCompletionSources that only ever fire from later ticks. An
// `-executeMethod` that blocks on the Task would stop the loop that has
// to finish the build -- a deadlock, not a slow build. And `-quit`
// would kill the editor the moment this method RETURNS, long before the
// build finishes.
//
// So this method starts the build and returns immediately. The run ends
// from `EditorApplication.update`, when the Task completes, faults, or
// the deadline passes. The factory launches Unity without `-quit` for
// this verb and lets the bridge decide when to exit.
//
// WHAT COUNTS AS SUCCESS
//
// Not the exit code. `BuildAndTest` returns a bare Task, so the bundle
// path arrives on the `OnSdkBuildSuccess` event; the postcondition is
// that the Task ran to completion AND the SDK reported a bundle. Either
// alone is not enough, and both are recorded.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using VRC.SDK3.Avatars.Components;
using VRC.SDK3A.Editor;
using VRC.SDKBase.Editor;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        public const string TestSchema = "af-avatar-buildtest/1";

        // Held across editor ticks: `Test()` returns before the build
        // finishes, so nothing here can live on the stack.
        private static Task _buildTask;
        private static JsonObj _testReport;
        private static string _testOut;
        private static Stopwatch _testClock;
        private static double _testDeadlineSeconds;
        private static readonly List<JsonObj> BuildEvents =
            new List<JsonObj>();
        private static string _bundlePath;
        private static string _lastState;
        private static bool _finished;
        //: Set only by the publish verb. `test` never sets it.
        private static bool _uploadsAllowed;
        //: `build` produces the bundle and stops; `test` also asks the
        //: SDK to run it. On Android those are very different things:
        //: Build & Test DEPLOYS to a connected Quest over ADB and
        //: fails without one, while Build needs no device at all.
        private static bool _buildOnly;
        private static bool _sawSuccess;
        private static DateTime _buildStartedUtc;

        /// <summary>
        /// `-executeMethod AvatarFactory.Bridge.Build`
        ///
        /// Builds the avatar bundle and stops. Uploads nothing, and --
        /// unlike Build &amp; Test on Android -- needs no headset
        /// plugged in.
        /// </summary>
        public static void Build()
        {
            _buildOnly = true;
            Test();
        }

        /// <summary>
        /// `-executeMethod AvatarFactory.Bridge.Test`
        /// </summary>
        public static void Test()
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
                _uploadsAllowed = false;
                _testOut = Arg("-afOut");
                _testClock = Stopwatch.StartNew();
                _testDeadlineSeconds = ParseSeconds(
                    Arg("-afBuildTimeout"), 1500.0);

                _testReport = new JsonObj()
                    .Set("schema", TestSchema)
                    .Set("generated_utc", UtcNow())
                    .Set("unity", UnityFacts());

                if (!StartBuild())
                {
                    FinishTest();
                    return;
                }
                EditorApplication.update += PollBuild;
            }
            catch (Exception exc)
            {
                Errors.Add(exc.GetType().FullName + ": " + exc.Message);
                if (_testReport == null)
                {
                    _testReport = new JsonObj().Set("schema", TestSchema);
                }
                _testReport.Set("exception_stack", exc.StackTrace ?? "");
                FinishTest();
            }
        }

        // -------------------------------------------------------------
        // setup
        // -------------------------------------------------------------

        private static bool StartBuild()
        {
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

            // THE AUTO2 SCENE, REUSED. Nothing here rebuilds the avatar:
            // if the saved scene is not what should be tested, the fix
            // is to run `assemble` again, not to construct a second
            // Zyvrax with slightly different code.
            var scenePath = manifest.unity.scene;
            if (string.IsNullOrEmpty(scenePath)
                || !File.Exists(scenePath))
            {
                Errors.Add("the assembled scene is missing: "
                           + (scenePath ?? "<none>")
                           + " -- run `assemble` first");
                return false;
            }
            EditorSceneManager.OpenScene(scenePath, OpenSceneMode.Single);
            _testReport.Set("scene", scenePath)
                .Set("prefab", manifest.unity.prefab);

            // Asserted again here, not only at assemble time: a build
            // can be run against a project somebody else has since
            // switched, and the bundle would carry the wrong texture
            // format without anything saying so.
            _testReport.Set("platform_settings",
                EnsurePlatformBuildSettings());
            if (Errors.Count > 0) return false;

            var root = ResolveAvatarRoot(manifest, _testReport);
            if (root == null) return false;
            _testReport.Set("avatar_root", new JsonObj()
                .Set("name", root.name)
                .Set("path", PathOf(root.transform))
                .Set("active", root.activeInHierarchy));

            _testReport.Set("descriptor_validation",
                DescriptorFacts(root));

            // THE FLOOR GATE, ON THE PATH THAT PRODUCES THE BUNDLE.
            // `assemble` has asked this since the viewpoint fix and
            // nothing else did, so the question "is this avatar
            // standing on the floor" was answered about the SCENE and
            // never about the artefact built from it. A build is run
            // against a project someone may have changed since, and
            // the bundle is the thing a person actually wears.
            //
            // PlacementFacts appends "PLACEMENT: ..." to Errors for
            // every problem it finds, and this verb fails when Errors
            // is non-empty, so recording it IS the gate. Returning
            // false here stops the build rather than producing a
            // bundle nobody should wear.
            _testReport.Set("placement", PlacementFacts(root));
            if (Errors.Count > 0) return false;

            // The panel, then the official builder. AUTO1 measured that
            // batch mode can open it; this is the same supported call.
            var panelOpen = EnsureSdkPanel();
            _testReport.Set("sdk_panel_opened", panelOpen);
            if (!panelOpen)
            {
                Errors.Add("the SDK control panel could not be opened, "
                           + "so no builder can be obtained");
                return false;
            }

            // THE SAME MISSING CALL assemble already makes (Save.cs, AUTO2).
            // The SDK validates the PROCESSED avatar inside Build(), and
            // that validation scores performance against a stats level
            // set that only `AvatarPerformanceStats.Initialize()` loads.
            // Without it CalculatePerformanceRating throws a
            // NullReferenceException, the SDK's async-void validation
            // catches it and reports a bare "Object reference not set",
            // and Build() faults AFTER the bundle is written
            // ("Build Complete" then BuilderException). Initialize is a
            // PUBLIC static; no private internals are touched.
            VRC.SDKBase.Validation.Performance.Stats
                .AvatarPerformanceStats.Initialize();
            _testReport.Set("stats_initialized", true);

            IVRCSdkAvatarBuilderApi builder;
            if (!VRCSdkControlPanel.TryGetBuilder(out builder)
                || builder == null)
            {
                Errors.Add("VRCSdkControlPanel.TryGetBuilder"
                           + "<IVRCSdkAvatarBuilderApi> returned no "
                           + "builder");
                return false;
            }
            _testReport.Set("builder", new JsonObj()
                .Set("acquired", true)
                .Set("type", builder.GetType().FullName)
                .Set("via",
                    "VRCSdkControlPanel.TryGetBuilder"
                    + "<IVRCSdkAvatarBuilderApi>"));

            Subscribe(builder);
            builder.SelectAvatar(root);
            _testReport.Set("selected_avatar",
                builder.SelectedAvatar == null
                    ? null : builder.SelectedAvatar.name);

            _buildStartedUtc = DateTime.UtcNow;
            _testReport.Set("build_started_utc", UtcNow());
            if (_buildOnly)
            {
                // Task<string>: the bundle path comes back as the
                // result rather than through OnSdkBuildSuccess.
                _buildTask = builder.Build(root);
                _testReport.Set("invoked",
                    "IVRCSdkAvatarBuilderApi.Build(GameObject)");
            }
            else
            {
                _buildTask = builder.BuildAndTest(root);
                _testReport.Set("invoked",
                    "IVRCSdkAvatarBuilderApi.BuildAndTest(GameObject)");
            }
            _testReport.Set("build_only", _buildOnly);
            return true;
        }

        /// <summary>
        /// Exactly one avatar, or none at all.
        /// </summary>
        private static GameObject ResolveAvatarRoot(Manifest manifest,
                                                    JsonObj report)
        {
            var candidates = UnityEngine.Object
                .FindObjectsOfType<VRCAvatarDescriptor>(true)
                .Select(d => d.gameObject)
                .OrderBy(g => g.name, StringComparer.Ordinal)
                .ToList();

            report.SetStrings("avatar_candidates",
                candidates.Select(c => PathOf(c.transform)));

            if (candidates.Count == 0)
            {
                Errors.Add("the scene contains no VRCAvatarDescriptor, "
                           + "so there is nothing to test");
                return null;
            }
            if (candidates.Count > 1)
            {
                Errors.Add("AMBIGUOUS: the scene contains "
                           + candidates.Count + " avatars ("
                           + string.Join(", ", candidates.Select(
                               c => c.name))
                           + "). One scene, one avatar -- a test that "
                           + "picked for itself would be testing "
                           + "something nobody chose.");
                return null;
            }

            var only = candidates[0];
            var wanted = manifest.avatar.id;
            if (!string.IsNullOrEmpty(wanted) && only.name != wanted)
            {
                Errors.Add("the only avatar in the scene is named "
                           + only.name + ", but the manifest declares "
                           + wanted);
                return null;
            }
            return only;
        }

        private static JsonObj DescriptorFacts(GameObject root)
        {
            var facts = new JsonObj();
            var descriptor = root.GetComponent<VRCAvatarDescriptor>();
            facts.Set("present", descriptor != null);
            if (descriptor == null)
            {
                Errors.Add("the avatar root has no VRCAvatarDescriptor");
                return facts;
            }
            facts.Set("view_position", new JsonObj()
                .Set("x", descriptor.ViewPosition.x)
                .Set("y", descriptor.ViewPosition.y)
                .Set("z", descriptor.ViewPosition.z));
            facts.Set("lip_sync", descriptor.lipSync.ToString());
            facts.Set("visemes", descriptor.VisemeBlendShapes == null
                ? 0 : descriptor.VisemeBlendShapes.Length);
            facts.Set("eye_look", descriptor.enableEyeLook);
            // Read back from the assembled prefab, not from the manifest
            // (FaceFx.cs FaceReadback): names, indices, targets, FX slot.
            FaceReadback(descriptor, facts);
            facts.Set("face_verified", false);

            var pipeline = root.GetComponent<VRC.Core.PipelineManager>();
            facts.Set("pipeline_manager", pipeline != null);
            if (pipeline == null)
            {
                // Measured from the SDK's build path: no PipelineManager,
                // no build.
                Errors.Add("the avatar root has no PipelineManager; the "
                           + "SDK refuses to build without one");
            }
            var animator = root.GetComponent<Animator>();
            facts.Set("animator_is_human",
                animator != null && animator.isHuman);
            return facts;
        }

        // -------------------------------------------------------------
        // the events the installed API actually exposes
        // -------------------------------------------------------------

        private static void Subscribe(IVRCSdkAvatarBuilderApi builder)
        {
            builder.OnSdkBuildStart += (s, o) =>
                Record("OnSdkBuildStart",
                    o == null ? null : o.ToString());
            builder.OnSdkBuildProgress += (s, m) =>
                Record("OnSdkBuildProgress", m);
            builder.OnSdkBuildFinish += (s, m) =>
                Record("OnSdkBuildFinish", m);
            builder.OnSdkBuildSuccess += (s, m) =>
            {
                _bundlePath = m;
                _sawSuccess = true;
                Record("OnSdkBuildSuccess", m);
            };
            builder.OnSdkBuildError += (s, m) =>
            {
                Errors.Add("OnSdkBuildError: " + m);
                Record("OnSdkBuildError", m);
            };
            builder.OnSdkBuildStateChange += (s, state) =>
            {
                _lastState = state.ToString();
                if (state == SdkBuildState.Success) _sawSuccess = true;
                Record("OnSdkBuildStateChange", state.ToString());
            };

            // Upload events are subscribed to prove they never fire
            // during a TEST. The publish verb legitimately uploads and
            // sets `_uploadsAllowed`, so the assertion is scoped to the
            // verb that means it -- an unconditional one turned a
            // successful upload into a FAIL.
            builder.OnSdkUploadStart += (s, e) =>
            {
                if (!_uploadsAllowed)
                {
                    Errors.Add("an upload started; this verb must not "
                               + "upload");
                }
                Record("OnSdkUploadStart", null);
            };
            builder.OnSdkUploadError += (s, m) =>
                Record("OnSdkUploadError", m);
        }

        private static void Record(string name, string detail)
        {
            BuildEvents.Add(new JsonObj()
                .Set("event", name)
                .Set("detail", detail)
                .Set("at_seconds", _testClock == null
                    ? 0f
                    : (float)_testClock.Elapsed.TotalSeconds));
        }

        // -------------------------------------------------------------
        // waiting, from the editor loop rather than on the stack
        // -------------------------------------------------------------

        private static void PollBuild()
        {
            if (_finished) return;
            try
            {
                var elapsed = _testClock.Elapsed.TotalSeconds;
                if (_buildTask != null && _buildTask.IsCompleted)
                {
                    if (_buildTask.IsFaulted)
                    {
                        RecordFault(_buildTask.Exception);
                    }
                    else if (_buildTask.IsCanceled)
                    {
                        Errors.Add("BuildAndTest was cancelled");
                    }
                    _testReport.Set("task_status",
                        _buildTask.Status.ToString());
                    FinishTest();
                    return;
                }
                if (elapsed > _testDeadlineSeconds)
                {
                    Errors.Add("BuildAndTest did not finish within "
                               + _testDeadlineSeconds + "s");
                    _testReport.Set("task_status",
                        _buildTask == null
                            ? "never started"
                            : _buildTask.Status.ToString());
                    FinishTest();
                }
            }
            catch (Exception exc)
            {
                Errors.Add("while waiting for the build: "
                           + exc.GetType().FullName + ": "
                           + exc.Message);
                FinishTest();
            }
        }

        /// <summary>
        /// The SDK's declared exceptions, kept apart.
        /// </summary>
        private static void RecordFault(AggregateException aggregate)
        {
            var faults = new List<JsonObj>();
            foreach (var inner in aggregate.Flatten().InnerExceptions)
            {
                var fault = new JsonObj()
                    .Set("type", inner.GetType().FullName)
                    .Set("sdk_exception", SdkExceptionName(inner))
                    .Set("message", inner.Message);

                // ValidationException carries the actual issue list;
                // flattening it to its message would throw away the
                // only part anybody can act on.
                var validation = inner as ValidationException;
                if (validation != null && validation.Errors != null)
                {
                    fault.SetStrings("validation_errors",
                        validation.Errors);
                    foreach (var problem in validation.Errors)
                    {
                        Errors.Add("validation: " + problem);
                    }
                }
                else
                {
                    Errors.Add(SdkExceptionName(inner) + ": "
                               + inner.Message);
                }
                faults.Add(fault);
            }
            _testReport.SetObjects("faults", faults);
        }

        /// <summary>
        /// Which of the SDK's seven declared exceptions this is.
        /// </summary>
        private static string SdkExceptionName(Exception exc)
        {
            if (exc is ValidationException) return "ValidationException";
            if (exc is BuildBlockedException)
            {
                return "BuildBlockedException";
            }
            if (exc is OwnershipException) return "OwnershipException";
            if (exc is UploadException) return "UploadException";
            if (exc is BundleExistsException)
            {
                return "BundleExistsException";
            }
            if (exc is BuilderException) return "BuilderException";
            return "not an SDK builder exception";
        }

        // -------------------------------------------------------------
        // the verdict
        // -------------------------------------------------------------

        private static void FinishTest()
        {
            if (_finished) return;
            _finished = true;
            EditorApplication.update -= PollBuild;

            var code = 1;
            try
            {
                if (_testClock != null)
                {
                    _testReport.Set("elapsed_seconds",
                        (float)_testClock.Elapsed.TotalSeconds);
                }
                _testReport.SetObjects("build_events", BuildEvents);
                _testReport.Set("final_build_state", _lastState);
                // `Build` returns the path; `BuildAndTest` reports it
                // through OnSdkBuildSuccess. Either way the bundle is
                // the postcondition, never the exit code.
                if (_buildOnly && string.IsNullOrEmpty(_bundlePath))
                {
                    var typed = _buildTask as Task<string>;
                    if (typed != null
                        && typed.Status == TaskStatus.RanToCompletion)
                    {
                        _bundlePath = typed.Result;
                    }
                }
                _testReport.Set("bundle", BundleFacts(_bundlePath));

                // THE POSTCONDITION, NOT THE EXIT CODE.
                //
                // `Success` is NOT the final state. Measured, the SDK
                // ends every build with `FinishBuild()`, which returns
                // the panel to `Idle`:
                //     Building -> Success -> Idle
                // Requiring `Idle != Success` failed a build that had
                // just written a 7 MB .vrca. What must be true is that
                // Success was OBSERVED, that a bundle was reported, and
                // that the file was written during this run.
                var built = !string.IsNullOrEmpty(_bundlePath);
                _testReport.Set("build_reported_bundle", built);
                _testReport.Set("success_observed", _sawSuccess);
                _testReport.Set("final_state_is_idle",
                    _lastState == "Idle");

                if (!built)
                {
                    Errors.Add("the SDK reported no bundle path, so the "
                               + "build did not produce a testable "
                               + "avatar");
                }
                if (!_sawSuccess)
                {
                    Errors.Add("the SDK never reported a successful "
                               + "build; the last state seen was "
                               + (_lastState ?? "<none>"));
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
                        .Set("schema", TestSchema)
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

        private static JsonObj BundleFacts(string path)
        {
            var facts = new JsonObj().Set("path", path);
            if (string.IsNullOrEmpty(path)) return facts;
            try
            {
                var info = new FileInfo(path);
                facts.Set("exists", info.Exists);
                if (!info.Exists) return facts;
                facts.Set("bytes", (int)Math.Min(info.Length,
                    int.MaxValue));
                var modified = info.LastWriteTimeUtc;
                facts.Set("modified_utc", modified.ToString(
                    "yyyy-MM-ddTHH:mm:ssZ",
                    System.Globalization.CultureInfo.InvariantCulture));
                // A bundle left by an EARLIER run would pass every
                // other check. Unity's asset bundle cache makes that a
                // real possibility, not a theoretical one.
                var fresh = modified >= _buildStartedUtc.AddSeconds(-2);
                facts.Set("written_during_this_run", fresh);
                if (!fresh)
                {
                    Errors.Add("the bundle at " + path + " was last "
                               + "written before this run started, so "
                               + "it is not this run's output");
                }
                using (var sha = System.Security.Cryptography
                           .SHA256.Create())
                using (var stream = info.OpenRead())
                {
                    facts.Set("sha256",
                        BitConverter.ToString(
                                sha.ComputeHash(stream))
                            .Replace("-", "").ToLowerInvariant());
                }
            }
            catch (Exception exc)
            {
                facts.Set("unreadable", exc.GetType().Name);
            }
            return facts;
        }

        private static double ParseSeconds(string value,
                                           double fallback)
        {
            double parsed;
            if (!string.IsNullOrEmpty(value)
                && double.TryParse(value, out parsed) && parsed > 0)
            {
                return parsed;
            }
            return fallback;
        }
    }
}
