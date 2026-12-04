// The Avatar Factory's Unity bridge.
//
// WHAT THIS IS FOR
//
// Gary should not have to open Unity to produce an avatar. This is the
// Editor-side half of that: the factory launches the pinned Unity with
// `-executeMethod AvatarFactory.Bridge.Inspect`, and this writes a
// machine-readable report the factory reads back. Nothing here prints
// for a human; the log is evidence, the JSON is the answer.
//
// THE ONE THING THAT DECIDES THE ARCHITECTURE
//
// The VRChat Public SDK API reaches its builder through
// `VRCSdkControlPanel.TryGetBuilder<T>`, and that method begins:
//
//     if (window == null)
//     {
//         Debug.LogError("Cannot get builder, SDK window is not open");
//         builder = default;
//         return false;
//     }
//
// `window` is a static assigned in the panel's OnEnable. So Build &
// Test and Build & Upload need the SDK Control Panel EditorWindow to
// exist. The obvious conclusion is that they cannot run headless.
//
// MEASURED, THAT CONCLUSION IS WRONG, and it is written down here
// because it decides the whole architecture. In `-batchmode
// -nographics`, on 2022.3.22f1 with SDK 3.10.4:
//
//     EditorWindow.GetWindow(typeof(VRCSdkControlPanel))  -> succeeds
//     VRCSdkControlPanel.window                           -> non-null
//     TryGetBuilder<IVRCSdkAvatarBuilderApi>              -> TRUE
//     builder  -> VRC.SDK3A.Editor.VRCSdkControlPanelAvatarBuilder
//
// So the full public builder IS reachable headless, provided the panel
// is opened first through Unity's own EditorWindow API. That is not a
// simulated click: `GetWindow` is the same supported call the SDK's own
// menu item makes, and the builder is then driven through VRChat's
// documented Public SDK API.
//
// The bridge still MEASURES this every run rather than trusting the
// paragraph above. A Unity or SDK update could take it away, and an
// architecture resting on a remembered result is one that fails at
// upload time, in front of a human, on a Friday.
//
// Everything else -- illegal component and shader validation, the
// performance stats, scene assembly, import -- needs no panel at all.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEngine;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        public const string ReportSchema = "af-unity-bridge-report/1";

        private static readonly List<string> Errors = new List<string>();
        private static readonly List<string> Warnings =
            new List<string>();

        /// <summary>
        /// `-executeMethod AvatarFactory.Bridge.Inspect`
        ///
        /// Answers one question: can this factory drive this project?
        /// </summary>
        public static void Inspect()
        {
            var code = 1;
            string outPath = null;
            try
            {
                outPath = Arg("-afOut");
                var report = BuildReport(Arg("-afManifest"));
                var ok = Errors.Count == 0;
                report.Set("result", ok ? "PASS" : "FAIL");
                report.SetStrings("errors", Errors);
                report.SetStrings("warnings", Warnings);
                Write(outPath, report.ToString());
                code = ok ? 0 : 1;
            }
            catch (Exception exc)
            {
                // A crash must still produce a readable answer. An
                // empty report file and a stack trace in a 40 MB log is
                // how the last three days were spent.
                try
                {
                    var crash = new JsonObj()
                        .Set("schema", ReportSchema)
                        .Set("result", "ERROR")
                        .Set("exception", exc.GetType().FullName)
                        .Set("message", exc.Message)
                        .Set("stack", exc.StackTrace ?? "");
                    Write(outPath, crash.ToString());
                }
                catch (Exception)
                {
                    // Nothing further can be reported from here.
                }
                code = 2;
            }
            finally
            {
                if (InBatchMode()) EditorApplication.Exit(code);
            }
        }

        // -------------------------------------------------------------
        // the report
        // -------------------------------------------------------------

        private static JsonObj BuildReport(string manifestPath)
        {
            var report = new JsonObj()
                .Set("schema", ReportSchema)
                .Set("generated_utc", DateTime.UtcNow.ToString(
                    "yyyy-MM-ddTHH:mm:ssZ", CultureInfo.InvariantCulture))
                .Set("unity", UnityFacts())
                .Set("project", ProjectFacts())
                .Set("sdk", SdkFacts());

            report.Set("manifest", ManifestFacts(manifestPath));
            return report;
        }

        private static JsonObj UnityFacts()
        {
            return new JsonObj()
                .Set("version", Application.unityVersion)
                .Set("platform", EditorUserBuildSettings
                    .activeBuildTarget.ToString())
                .Set("batch_mode", InBatchMode())
                .Set("graphics_enabled",
                    !SystemInfo.graphicsDeviceType.ToString()
                        .Equals("Null", StringComparison.Ordinal));
        }

        private static JsonObj ProjectFacts()
        {
            var scenes = AssetDatabase.FindAssets("t:Scene")
                .Select(AssetDatabase.GUIDToAssetPath)
                .Where(p => p.StartsWith("Assets/",
                    StringComparison.Ordinal))
                .OrderBy(p => p, StringComparer.Ordinal)
                .ToList();
            return new JsonObj()
                .Set("path", Directory.GetCurrentDirectory())
                .Set("scene_count", scenes.Count)
                .SetStrings("scenes", scenes);
        }

        // -------------------------------------------------------------
        // the SDK, measured rather than assumed
        // -------------------------------------------------------------

        private static JsonObj SdkFacts()
        {
            var sdk = new JsonObj()
                .Set("packages", PackageVersions());

            // The types the factory actually depends on. Named, so a
            // future SDK that moves one produces a report that says
            // WHICH one moved instead of a compile error nobody reads.
            var types = new JsonObj();
            foreach (var pair in RequiredTypes())
            {
                types.Set(pair.Key, TypeExists(pair.Value));
            }
            sdk.Set("types", types);
            sdk.Set("builder_api", BuilderApiFacts());
            return sdk;
        }

        private static Dictionary<string, string> RequiredTypes()
        {
            // Assembly-qualified by namespace only; resolved across all
            // loaded assemblies so a repackaging does not break this.
            return new Dictionary<string, string>
            {
                {"IVRCSdkAvatarBuilderApi",
                    "VRC.SDK3A.Editor.IVRCSdkAvatarBuilderApi"},
                {"IVRCSdkBuilderApi",
                    "VRC.SDKBase.Editor.IVRCSdkBuilderApi"},
                {"VRCSdkControlPanel", "VRCSdkControlPanel"},
                {"AvatarValidation",
                    "VRC.SDK3.Validation.AvatarValidation"},
                {"VRCAvatarDescriptor",
                    "VRC.SDK3.Avatars.Components.VRCAvatarDescriptor"},
                {"PipelineManager", "VRC.Core.PipelineManager"},
            };
        }

        private static bool TypeExists(string fullName)
        {
            return FindType(fullName) != null;
        }

        private static Type FindType(string fullName)
        {
            foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
            {
                Type found;
                try
                {
                    found = asm.GetType(fullName, false);
                }
                catch (Exception)
                {
                    continue;
                }
                if (found != null) return found;
            }
            return null;
        }

        /// <summary>
        /// Is the Public SDK builder reachable in THIS Unity mode?
        ///
        /// This is the measurement the whole build path depends on, so
        /// it is taken every run rather than remembered. It is asked
        /// through the SDK's own public entry point --
        /// `VRCSdkControlPanel.TryGetBuilder&lt;T&gt;` -- and the
        /// failure is reported, not worked around. Forcing the panel
        /// open, or reaching past it into private state, would be
        /// simulating the UI this factory is meant to replace.
        /// </summary>
        private static JsonObj BuilderApiFacts()
        {
            var facts = new JsonObj();
            var panel = FindType("VRCSdkControlPanel");
            var iface = FindType(
                "VRC.SDK3A.Editor.IVRCSdkAvatarBuilderApi");
            if (panel == null || iface == null)
            {
                return facts
                    .Set("reachable", false)
                    .Set("why", panel == null
                        ? "VRCSdkControlPanel is not in any loaded "
                          + "assembly"
                        : "IVRCSdkAvatarBuilderApi is not in any "
                          + "loaded assembly");
            }

            var windowField = panel.GetField("window",
                BindingFlags.Public | BindingFlags.Static);
            var windowOpen = windowField != null
                             && windowField.GetValue(null) != null;
            facts.Set("panel_window_open", windowOpen);

            var method = panel.GetMethods(
                    BindingFlags.Public | BindingFlags.Static)
                .FirstOrDefault(m => m.Name == "TryGetBuilder"
                                     && m.IsGenericMethodDefinition
                                     && m.GetParameters().Length == 1);
            if (method == null)
            {
                return facts
                    .Set("reachable", false)
                    .Set("why",
                        "VRCSdkControlPanel exposes no static "
                        + "TryGetBuilder<T>(out T) in this SDK version");
            }
            facts.Set("try_get_builder_present", true);

            var args = new object[] {null};
            bool got;
            try
            {
                got = (bool)method.MakeGenericMethod(iface)
                    .Invoke(null, args);
            }
            catch (TargetInvocationException exc)
            {
                return facts
                    .Set("reachable", false)
                    .Set("why", "TryGetBuilder threw: "
                                + (exc.InnerException != null
                                    ? exc.InnerException.Message
                                    : exc.Message));
            }

            facts.Set("reachable", got && args[0] != null);
            if (got && args[0] != null)
            {
                facts.Set("builder_type", args[0].GetType().FullName);
            }
            else
            {
                // The SDK's own reason, from its own source:
                //   if (window == null) { LogError("Cannot get
                //   builder, SDK window is not open"); return false; }
                facts.Set("why",
                    "TryGetBuilder returned false: the SDK Control "
                    + "Panel window is not open YET. Opening it via "
                    + "EditorWindow.GetWindow makes the builder "
                    + "reachable, including in batch mode -- pass "
                    + "-afOpenPanel to measure that here.");

                // Opt-in, because it decides the whole build path and
                // must be measured rather than believed: can this
                // Unity mode open the panel at all? `GetWindow` is
                // Unity's own supported way to open an EditorWindow --
                // it is not a simulated click, and it is the same call
                // the SDK's own menu item makes.
                if (Arg("-afOpenPanel") != null)
                {
                    var attempt = TryOpenPanel(panel, iface, method);
                    facts.Set("open_panel_attempt", attempt);
                    facts.Set("headless_build_possible",
                        attempt.Got("builder_reachable"));
                    if (!attempt.Got("builder_reachable"))
                    {
                        Warnings.Add(
                            "the VRChat builder API stayed unreachable "
                            + "even after opening the SDK panel -- "
                            + "build and upload cannot run in this "
                            + "Unity mode");
                    }
                }
                else
                {
                    Warnings.Add(
                        "the SDK panel was not opened, so the builder "
                        + "is not reachable in this run; validation "
                        + "does not need it");
                }
            }
            return facts;
        }

        /// <summary>
        /// Open the SDK panel through Unity's own API, then ask again.
        ///
        /// Batch mode may refuse to create an EditorWindow at all. The
        /// refusal is the answer, so it is caught and reported rather
        /// than allowed to take the run down.
        /// </summary>
        private static JsonObj TryOpenPanel(Type panel, Type iface,
                                            MethodInfo tryGetBuilder)
        {
            var result = new JsonObj();
            try
            {
                var opened = EditorWindow.GetWindow(panel);
                result.Set("get_window_returned",
                    opened != null ? opened.GetType().FullName : null);
            }
            catch (Exception exc)
            {
                return result
                    .Set("opened", false)
                    .Set("exception", exc.GetType().FullName)
                    .Set("message", exc.Message);
            }

            var windowField = panel.GetField("window",
                BindingFlags.Public | BindingFlags.Static);
            var nowOpen = windowField != null
                          && windowField.GetValue(null) != null;
            result.Set("panel_window_open", nowOpen);

            var args = new object[] {null};
            try
            {
                var got = (bool)tryGetBuilder.MakeGenericMethod(iface)
                    .Invoke(null, args);
                result.Set("opened", true);
                result.Set("builder_reachable", got && args[0] != null);
                if (got && args[0] != null)
                {
                    result.Set("builder_type",
                        args[0].GetType().FullName);
                }
            }
            catch (Exception exc)
            {
                result.Set("opened", true)
                    .Set("builder_reachable", false)
                    .Set("exception", exc.GetType().FullName)
                    .Set("message", exc.InnerException != null
                        ? exc.InnerException.Message
                        : exc.Message);
            }
            return result;
        }

        private static JsonObj PackageVersions()
        {
            var versions = new JsonObj();
            foreach (var id in new[]
                     {"com.vrchat.base", "com.vrchat.avatars"})
            {
                versions.Set(id, PackageVersion(id));
            }
            return versions;
        }

        private static string PackageVersion(string packageId)
        {
            // Read package.json rather than calling a Package Manager
            // API whose shape differs between Unity versions. The file
            // is the package's own statement of its version.
            var path = Path.Combine("Packages",
                Path.Combine(packageId, "package.json"));
            if (!File.Exists(path)) return null;
            try
            {
                var match = Regex.Match(File.ReadAllText(path),
                    "\"version\"\\s*:\\s*\"([^\"]+)\"");
                return match.Success ? match.Groups[1].Value : null;
            }
            catch (IOException)
            {
                return null;
            }
        }

        // -------------------------------------------------------------
        // the manifest: avatar-specific values live HERE, never in code
        // -------------------------------------------------------------

        private static JsonObj ManifestFacts(string manifestPath)
        {
            var facts = new JsonObj().Set("path", manifestPath);
            if (string.IsNullOrEmpty(manifestPath))
            {
                return facts.Set("supplied", false);
            }
            facts.Set("supplied", true);
            if (!File.Exists(manifestPath))
            {
                Errors.Add("manifest not found: " + manifestPath);
                return facts.Set("found", false);
            }
            facts.Set("found", true);
            try
            {
                var text = File.ReadAllText(manifestPath);
                facts.Set("avatar_id", JsonField(text, "id"));
                facts.Set("bytes", text.Length);
            }
            catch (IOException exc)
            {
                Errors.Add("manifest unreadable: " + exc.Message);
                facts.Set("readable", false);
            }
            return facts;
        }

        private static string JsonField(string text, string key)
        {
            var match = Regex.Match(text,
                "\"" + Regex.Escape(key) + "\"\\s*:\\s*\"([^\"]*)\"");
            return match.Success ? match.Groups[1].Value : null;
        }

        // -------------------------------------------------------------
        // plumbing
        // -------------------------------------------------------------

        private static bool InBatchMode()
        {
            return Application.isBatchMode;
        }

        private static string Arg(string name)
        {
            var argv = Environment.GetCommandLineArgs();
            for (var i = 0; i < argv.Length - 1; i++)
            {
                if (string.Equals(argv[i], name,
                        StringComparison.Ordinal))
                {
                    return argv[i + 1];
                }
            }
            return null;
        }

        // THIS RUN'S IDENTITY. The host passes -afRunId/-afAvatarId/-afOperation and refuses a report that carries another run's
        // (factory/avatar/bridge.py bind_report). Stamped into the one place every report goes through; a launch without
        // -afRunId (a hand-run method) writes the report exactly as before.
        private static string StampRun(string text)
        {
            var runId = Arg("-afRunId");
            if (string.IsNullOrEmpty(runId) || string.IsNullOrEmpty(text)) return text;
            var t = text.TrimStart();
            if (t.Length == 0 || t[0] != '{') return text;
            var stamp = "\"af_run\":{\"run_id\":" + Json.Str(runId)
                + ",\"avatar_id\":" + Json.Str(Arg("-afAvatarId") ?? "")
                + ",\"operation\":" + Json.Str(Arg("-afOperation") ?? "")
                + ",\"candidate_sha256\":" + Json.Str(Arg("-afCandidate") ?? "") + "}";
            var rest = t.Substring(1).TrimStart();
            var lead = rest.StartsWith("}") ? "{" + stamp : "{" + stamp + ",";
            return lead + t.Substring(1);
        }

        private static void Write(string path, string text)
        {
            if (string.IsNullOrEmpty(path))
            {
                // Still say it, so a mis-launch is not silent.
                Debug.Log("[af-bridge] " + text);
                return;
            }
            var dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            File.WriteAllText(path, StampRun(text));
            Debug.Log("[af-bridge] wrote " + path);
        }
    }
}
