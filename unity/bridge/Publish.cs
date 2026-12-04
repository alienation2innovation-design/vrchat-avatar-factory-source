// Publish preflight: everything that can be known BEFORE a gate.
//
// This entry point never uploads. It opens the assembled scene, reads
// the authentication state the SDK exposes, works out whether this
// would be a first creation or an update, renders the QA thumbnail, and
// writes the summary the human gate is built from.
//
// AUTHENTICATION IS READ, NEVER COLLECTED. `APIUser.IsLoggedIn` and
// `APIUser.CurrentUser.canPublishAvatars` are the SDK's own state.
// `ApiCredentials.Load()` loads whatever the user already signed in
// with. Nothing here asks for a password, sees one, or writes one down:
// when authentication is missing the answer is a gate, and VRChat's own
// login UI does the rest.
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using VRC.Core;
using VRC.SDKBase;
using VRC.SDK3.Avatars.Components;
using VRC.SDKBase.Editor.Api;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        public const string PublishSchema = "af-avatar-publish/1";

        /// <summary>
        /// `-executeMethod AvatarFactory.Bridge.PublishPreflight`
        /// </summary>
        public static void PublishPreflight()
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
                _styleFetchStarted = false;
                _stylesSettled = false;
                _identityStarted = false;
                _identitySettled = false;

                // AUTHENTICATION IS ASYNCHRONOUS, so the preflight can
                // no longer be a straight line. The restore is started
                // here and the rest of the preflight runs when it has
                // actually answered -- which is the whole bug this
                // repair exists for.
                BeginAuthRestore();
                EditorApplication.update += PollPreflightAuth;
                return;
            }
            catch (Exception exc)
            {
                try
                {
                    Write(Arg("-afOut"), new JsonObj()
                        .Set("schema", PublishSchema)
                        .Set("result", "ERROR")
                        .Set("exception", exc.GetType().FullName)
                        .Set("message", exc.Message)
                        .Set("stack", exc.StackTrace ?? "")
                        .ToString());
                }
                catch (Exception)
                {
                }
                if (InBatchMode()) EditorApplication.Exit(2);
            }
        }

        private static bool _styleFetchStarted;
        private static bool _identityStarted;
        private static bool _identitySettled;

        //: WHAT VRCHAT ACTUALLY TOLD US, which is not the same as
        //: whether a record exists. These four were previously all
        //: expressed as `exists == false`, so a lookup nobody ran read
        //: identically to a lookup that came back empty.
        public const string IdentityNotChecked = "not_checked";
        public const string IdentityPresent = "confirmed_present";
        public const string IdentityAbsent = "confirmed_absent";
        public const string IdentityLookupFailed = "lookup_failed";

        private static string _identityState = IdentityNotChecked;
        private static bool _identityExists;
        private static bool _identityOwned;
        private static string _identityError;
        private static string _identityOwner;
        private static string _pendingBlueprintId;

        /// <summary>
        /// Ask VRChat whether this blueprint id is a real avatar that
        /// this account owns.
        ///
        /// This matters because `BuildAndTest` SELF-ASSIGNS an id:
        ///
        ///     if (string.IsNullOrWhiteSpace(pM.blueprintId)
        ///         &amp;&amp; ActiveBuildType == BuildType.Test)
        ///         pM.AssignId(PipelineManager.ContentType.avatar);
        ///
        /// So an avatar that has only ever been TESTED carries an id
        /// that exists nowhere but this machine. Treating that as an
        /// existing record would make the first publish an UPDATE of
        /// something that does not exist.
        /// </summary>
        private static void BeginIdentityCheck(string blueprintId)
        {
            _identitySettled = false;
            _identityExists = false;
            _identityOwned = false;
            _identityError = null;
            _identityOwner = null;
            _identityState = IdentityNotChecked;

            if (string.IsNullOrWhiteSpace(blueprintId))
            {
                // No id is not a failed lookup: there is genuinely
                // nothing to ask about, and that IS a first creation.
                _identityState = IdentityAbsent;
                _identitySettled = true;
                return;
            }
            try
            {
                VRCApi.GetAvatar(blueprintId, true)
                    .ContinueWith(finished =>
                    {
                        if (finished.IsFaulted || finished.IsCanceled)
                        {
                            // A FAILED REQUEST, not an answer. It may
                            // be a network fault, a timeout, an
                            // expired session or a 404, and this does
                            // not know which -- so it must not be
                            // reported as "the avatar is not there".
                            _identityError = finished.Exception == null
                                ? "the request did not complete"
                                : finished.Exception.GetBaseException()
                                    .GetType().Name;
                            _identityState = IdentityLookupFailed;
                        }
                        else
                        {
                            var record = finished.Result;
                            _identityExists =
                                !string.IsNullOrEmpty(record.ID);
                            _identityOwner = record.AuthorId;
                            var me = APIUser.CurrentUser;
                            _identityOwned = _identityExists
                                && me != null
                                && record.AuthorId == me.id;
                            _identityState = _identityExists
                                ? IdentityPresent : IdentityAbsent;
                        }
                        _identitySettled = true;
                    });
            }
            catch (Exception exc)
            {
                _identityError = exc.GetType().Name;
                _identityState = IdentityLookupFailed;
                _identitySettled = true;
            }
        }

        private static void PollPreflightAuth()
        {
            if (_finished) return;

            if (!AuthSettled())
            {
                if (_testClock.Elapsed.TotalSeconds
                    > _testDeadlineSeconds)
                {
                    _authState = AuthTimedOut;
                    _authFailure = "the SDK did not answer within "
                                   + _testDeadlineSeconds + "s";
                    FinishPreflight();
                }
                return;
            }

            // Authenticated (or not). The style list needs a session,
            // so it is only worth asking for once auth has settled.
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
                    _styleFetchError = "not authenticated";
                }
                return;
            }

            if (!_stylesSettled
                && _testClock.Elapsed.TotalSeconds
                <= _testDeadlineSeconds)
            {
                return;
            }
            if (!_stylesSettled)
            {
                _styleFetchError = "the style list did not arrive "
                                   + "within the deadline";
                _stylesSettled = true;
            }

            // Now the identity, which needs the scene open to know
            // which id to ask about.
            if (!_identityStarted)
            {
                _identityStarted = true;
                _pendingBlueprintId = ReadBlueprintIdFromScene();
                if (APIUser.IsLoggedIn
                    && !string.IsNullOrWhiteSpace(_pendingBlueprintId))
                {
                    BeginIdentityCheck(_pendingBlueprintId);
                }
                else
                {
                    _identitySettled = true;
                }
                return;
            }

            if (_identitySettled
                || _testClock.Elapsed.TotalSeconds
                > _testDeadlineSeconds)
            {
                FinishPreflight();
            }
        }

        private static void FinishPreflight()
        {
            if (_finished) return;
            _finished = true;
            EditorApplication.update -= PollPreflightAuth;

            var code = 1;
            try
            {
                var report = RunPreflight(Arg("-afManifest"));
                var ok = Errors.Count == 0;
                report.Set("result", ok ? "PASS" : "FAIL");
                report.SetStrings("errors", Errors);
                report.SetStrings("warnings", Warnings);
                Write(_testOut, report.ToString());
                code = ok ? 0 : 1;
            }
            catch (Exception exc)
            {
                try
                {
                    Write(_testOut, new JsonObj()
                        .Set("schema", PublishSchema)
                        .Set("result", "ERROR")
                        .Set("exception", exc.GetType().FullName)
                        .Set("message", exc.Message)
                        .Set("stack", exc.StackTrace ?? "")
                        .ToString());
                }
                catch (Exception)
                {
                }
                code = 2;
            }
            EditorApplication.Exit(code);
        }

        private static JsonObj RunPreflight(string manifestPath)
        {
            var report = new JsonObj()
                .Set("schema", PublishSchema)
                .Set("generated_utc", UtcNow())
                .Set("unity", UnityFacts())
                .Set("uploads", false);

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
            report.Set("avatar_name", manifest.avatar.name);

            // --- visibility, checked before anything else ------------
            report.Set("visibility", VisibilityFacts(manifest));
            if (Errors.Count > 0) return report;

            // --- authentication --------------------------------------
            report.Set("authentication", AuthFacts());

            // --- the assembled scene ---------------------------------
            var scenePath = manifest.unity.scene;
            if (string.IsNullOrEmpty(scenePath)
                || !File.Exists(scenePath))
            {
                Errors.Add("the assembled scene is missing: "
                           + (scenePath ?? "<none>")
                           + " -- run `assemble` first");
                return report;
            }
            EditorSceneManager.OpenScene(scenePath, OpenSceneMode.Single);
            report.Set("scene", scenePath)
                .Set("prefab", manifest.unity.prefab);

            var root = ResolveAvatarRoot(manifest, report);
            if (root == null) return report;
            report.Set("avatar_root", root.name);

            // --- can it stand on the floor? --------------------------
            // THE GATE THAT WAS ON THE WRONG PATH. `assemble` has
            // asked this since the viewpoint fix; `publish` never did.
            // So a scene assembled BEFORE the gate existed could still
            // be transmitted, and that is precisely what happened: the
            // Windows package on VRChat was uploaded with an eye
            // 106mm below the avatar root, and every later check
            // looked at a scene that had since been corrected.
            //
            // PlacementFacts appends "PLACEMENT: ..." to Errors for
            // each problem, and preflight is PASS only when Errors is
            // empty, so recording it here IS the refusal. It is placed
            // BEFORE the human gates so nobody is asked to confirm
            // rights on a build the factory already knows is under the
            // floor.
            report.Set("placement", PlacementFacts(root));

            // --- identity: create or update? -------------------------
            report.Set("identity", IdentityFacts(root));

            // --- the QA thumbnail ------------------------------------
            var thumbPath = Arg("-afThumbnail");
            if (!string.IsNullOrEmpty(thumbPath))
            {
                report.Set("thumbnail",
                    RenderThumbnail(root, manifest, thumbPath));
            }
            else
            {
                Warnings.Add("no -afThumbnail path was given, so none "
                             + "was rendered");
            }

            report.Set("metadata", MetadataFacts(manifest));

            // VRCHAT'S OWN AGREEMENT, QUOTED. `AgreementText` is a
            // public property on VRCCopyrightAgreement; the factory
            // shows it verbatim so the operator knows exactly what
            // VRChat will ask them to certify, and writes no legal
            // text of its own. Whether it has been AGREED is checked
            // by the SDK at upload time -- `HasAgreement` is internal
            // and per-avatar, and only a human may answer it.
            report.Set("ownership_agreement", new JsonObj()
                .Set("text", VRCCopyrightAgreement.AgreementText)
                .Set("source",
                    "VRCCopyrightAgreement.AgreementText (SDK 3.10.4)")
                .Set("scope",
                    "per avatar, recorded by VRChat; the SDK presents "
                    + "it as a dialog and refuses the upload with "
                    + "OwnershipException until it is accepted"));

            // --- what the operator has to approve --------------------
            report.Set("performance",
                Performance(root, manifest));
            report.Set("semantic_fingerprint", Fingerprint(root));
            return report;
        }

        // -------------------------------------------------------------
        // visibility: PRIVATE only, in this milestone
        // -------------------------------------------------------------

        private static JsonObj VisibilityFacts(Manifest manifest)
        {
            var facts = new JsonObj();
            var publish = manifest.publish;
            var status = publish == null
                ? null : publish.release_status;
            facts.Set("declared", status);

            // Measured from the SDK: `ReleaseStatus` is the string
            // "private" or "public" (VRCSdkControlPanelContent.cs
            // toggles between exactly those two).
            if (status != "private")
            {
                Errors.Add("REFUSED: this milestone publishes PRIVATE "
                           + "only, and the manifest declares "
                           + (status ?? "<nothing>")
                           + ". Public visibility, marketplace listing "
                           + "and Creator Economy are later milestones "
                           + "with their own gates.");
                return facts.Set("allowed", false);
            }
            return facts
                .Set("allowed", true)
                .Set("release_status", "private")
                .Set("marketplace", false)
                .Set("creator_economy", false);
        }

        // -------------------------------------------------------------
        // authentication, read from the SDK
        // -------------------------------------------------------------

        /// <summary>
        /// The result of the restore that <see cref="BeginAuthRestore"/>
        /// already completed. It does not start one: reading a flag
        /// before the asynchronous fetch has answered is the exact bug
        /// this repair fixes.
        /// </summary>
        private static JsonObj AuthFacts()
        {
            var facts = AuthReport(_testClock == null
                ? 0.0 : _testClock.Elapsed.TotalSeconds);

            // The publisher speaks in these terms; keep both so the
            // evidence shows the machine state AND the verdict.
            var usable = facts.Got("usable_for_publishing");
            facts.Set("state", usable
                ? "authenticated"
                : (_authState == AuthAuthenticated
                    ? "authenticated"
                    : "authentication_required"));

            if (APIUser.IsLoggedIn && APIUser.CurrentUser != null
                && !APIUser.CurrentUser.canPublishAvatars)
            {
                Errors.Add("this VRChat account is not yet allowed to "
                           + "publish avatars; the SDK would refuse "
                           + "with BuildBlockedException");
            }
            return facts;
        }

        // -------------------------------------------------------------
        // the metadata that will actually be transmitted
        // -------------------------------------------------------------

        //: Measured from ContentWarningsField.cs. These are TAGS, not a
        //: separate field, and they are the complete set the SDK knows.
        private static readonly string[] ContentWarningTags =
        {
            "content_sex", "content_adult", "content_violence",
            "content_gore", "content_horror",
        };

        private static List<VRCAvatarStyle> _availableStyles;
        private static string _styleFetchError;
        private static bool _stylesSettled;

        /// <summary>
        /// Ask VRChat for its style list, and return immediately.
        /// The answer arrives on the Task; the preflight waits for it
        /// from `EditorApplication.update`.
        /// </summary>
        private static void BeginStyleFetch()
        {
            _availableStyles = null;
            _styleFetchError = null;
            _stylesSettled = false;
            try
            {
                var task = VRCApi.GetAvatarStyles();
                task.ContinueWith(finished =>
                {
                    if (finished.IsFaulted)
                    {
                        _styleFetchError = finished.Exception == null
                            ? "the request failed"
                            : finished.Exception.GetBaseException()
                                .GetType().Name;
                    }
                    else if (finished.IsCanceled)
                    {
                        _styleFetchError = "the request was cancelled";
                    }
                    else
                    {
                        _availableStyles = finished.Result;
                    }
                    _stylesSettled = true;
                });
            }
            catch (Exception exc)
            {
                _styleFetchError = exc.GetType().Name;
                _stylesSettled = true;
            }
        }

        //: Why the last identity lookup answered the way it did.
        //: Recorded rather than inferred, because "no id" and "the
        //: lookup threw" are different facts with different fixes and
        //: they used to be indistinguishable.
        private static JsonObj _identitySource;

        /// <summary>
        /// The avatar's blueprint id, from the most durable source
        /// that has one.
        ///
        /// THE MANIFEST FIRST. It records what VRChat itself returned,
        /// and it does not change because a different platform was
        /// assembled last. The scene is a derived artefact; asking it
        /// first made identity depend on Unity state that has nothing
        /// to do with identity.
        ///
        /// Nothing here is swallowed. A lookup that fails says so.
        /// </summary>
        private static string ReadBlueprintIdFromScene()
        {
            _identitySource = new JsonObj();
            Manifest manifest = null;

            try
            {
                manifest = JsonUtility.FromJson<Manifest>(
                    File.ReadAllText(Arg("-afManifest")));
            }
            catch (Exception exc)
            {
                _identitySource
                    .Set("source", "none")
                    .Set("manifest_error",
                        exc.GetType().Name + ": " + exc.Message);
                return null;
            }

            var recorded = manifest != null && manifest.publish != null
                ? manifest.publish.blueprint_id : null;
            if (!string.IsNullOrWhiteSpace(recorded))
            {
                _identitySource
                    .Set("source", "manifest")
                    .Set("why",
                        "the manifest records the id VRChat returned; "
                        + "it does not depend on which scene is open");
                return recorded;
            }

            try
            {
                var scenePath = manifest.unity == null
                    ? null : manifest.unity.scene;
                if (string.IsNullOrEmpty(scenePath))
                {
                    _identitySource.Set("source", "none")
                        .Set("why", "the manifest declares no scene");
                    return null;
                }
                if (!File.Exists(scenePath))
                {
                    _identitySource.Set("source", "none")
                        .Set("why", "the scene does not exist: "
                                    + scenePath);
                    return null;
                }
                EditorSceneManager.OpenScene(scenePath,
                    OpenSceneMode.Single);
                var found = 0;
                foreach (var descriptor in UnityEngine.Object
                             .FindObjectsOfType<VRCAvatarDescriptor>(
                                 true))
                {
                    found++;
                    var pipeline = descriptor
                        .GetComponent<PipelineManager>();
                    if (pipeline == null) continue;
                    _identitySource
                        .Set("source", "scene")
                        .Set("scene", scenePath)
                        .Set("descriptors_found", found);
                    return pipeline.blueprintId;
                }
                _identitySource.Set("source", "none")
                    .Set("scene", scenePath)
                    .Set("descriptors_found", found)
                    .Set("why", found == 0
                        ? "the scene contains no avatar descriptor"
                        : "no descriptor in the scene carries a "
                          + "PipelineManager");
            }
            catch (Exception exc)
            {
                _identitySource.Set("source", "none")
                    .Set("scene_error",
                        exc.GetType().Name + ": " + exc.Message);
            }
            return null;
        }

        private static JsonObj MetadataFacts(Manifest manifest)
        {
            var facts = new JsonObj();
            var publish = manifest.publish;
            var tags = publish != null && publish.tags != null
                ? publish.tags
                : new string[0];

            facts.Set("name", manifest.avatar.name);
            facts.Set("description",
                publish != null && publish.description != null
                    ? publish.description
                    : manifest.avatar.description);
            facts.SetStrings("tags", tags);
            facts.Set("tag_count", tags.Length);
            facts.Set("acknowledgement",
                publish == null ? null : publish.acknowledgement);
            facts.Set("acknowledgement_note",
                "recorded as factory provenance; SDK 3.10.4 has no "
                + "acknowledgement field and none is transmitted");

            // CONTENT WARNINGS ARE TAGS. A content_* tag that the
            // manifest did not declare would be transmitted silently,
            // so an undeclared one is a refusal.
            var declared = publish != null
                           && publish.content_warnings != null
                ? publish.content_warnings
                : new string[0];
            var present = new List<string>();
            foreach (var tag in tags)
            {
                foreach (var warning in ContentWarningTags)
                {
                    if (tag == warning) present.Add(tag);
                }
            }
            foreach (var found in present)
            {
                var wasDeclared = false;
                foreach (var d in declared)
                {
                    if (d == found) wasDeclared = true;
                }
                if (!wasDeclared)
                {
                    Errors.Add("the tag " + found + " is a VRChat "
                               + "CONTENT WARNING but is not declared "
                               + "in publish.content_warnings");
                }
            }
            facts.SetStrings("content_warnings_declared", declared);
            var labels = new List<string>();
            foreach (var tag in present)
            {
                labels.Add(ContentWarningLabel(tag));
            }
            facts.SetStrings("content_warning_labels", labels);
            facts.SetStrings("content_warning_tags_present", present);
            facts.Set("content_warnings",
                present.Count == 0
                    ? "none -- no content_* tag is present"
                    : string.Join(", ", present));
            facts.SetStrings("sdk_known_content_warning_tags",
                ContentWarningTags);

            facts.Set("styles", StyleFacts(publish));
            return facts;
        }

        /// <summary>
        /// Resolve style DISPLAY NAMES to the IDs the API wants.
        ///
        /// Measured: `CreateNewAvatar` sends `primaryStyle` and
        /// `secondaryStyle` only when non-null, and the SDK's own
        /// comment beside it reads "The expects either a style ID or no
        /// style keys". The builder panel converts with
        /// `GetStyleId(...)` before submitting. So a display name is
        /// never sent, and a name that does not resolve fails closed
        /// rather than being guessed at.
        /// </summary>
        /// <summary>
        /// VRChat's own wording for a content-warning tag, taken from
        /// `ContentWarningsField.cs`. Not paraphrased: this is the text
        /// the operator is agreeing applies.
        /// </summary>
        private static string ContentWarningLabel(string tag)
        {
            switch (tag)
            {
                case "content_sex": return "Sexually Suggestive";
                case "content_adult":
                    return "Adult Language and Themes";
                case "content_violence": return "Graphic Violence";
                case "content_gore": return "Excessive Gore";
                case "content_horror": return "Extreme Horror";
                default: return tag;
            }
        }

        private static JsonObj StyleFacts(MPublish publish)
        {
            var facts = new JsonObj();
            var wanted = publish == null ? null : publish.styles;
            if (wanted == null
                || (string.IsNullOrEmpty(wanted.primary)
                    && string.IsNullOrEmpty(wanted.secondary)))
            {
                return facts
                    .Set("declared", false)
                    .Set("note",
                        "no styles declared; the SDK omits the keys "
                        + "entirely, which the API accepts");
            }
            facts.Set("declared", true)
                .Set("primary_name", wanted.primary)
                .Set("secondary_name", wanted.secondary);

            // FETCHED BEFORE THIS RUNS, NEVER BLOCKED ON. The first
            // version called `task.Wait(30000)` here, which is the same
            // deadlock AUTO3 documented: `GetAvatarStyles` completes
            // from the editor loop, so blocking that loop stops the
            // very thing that would finish it. Unity hung until it was
            // killed. The list is now fetched by the preflight's own
            // staged wait and handed in.
            var available = _availableStyles;
            if (available == null)
            {
                Warnings.Add("the avatar style list was not available "
                             + "in this run"
                             + (string.IsNullOrEmpty(_styleFetchError)
                                 ? "" : " (" + _styleFetchError + ")")
                             + ", so styles could not be resolved to "
                             + "IDs");
                return facts
                    .Set("resolved", false)
                    .Set("why", _styleFetchError ?? "not fetched");
            }

            var names = new List<string>();
            foreach (var style in available)
            {
                names.Add(style.StyleName);
            }
            facts.SetStrings("available_styles", names);

            facts.Set("primary_id",
                ResolveStyle(available, wanted.primary, facts));
            facts.Set("secondary_id",
                ResolveStyle(available, wanted.secondary, facts));
            facts.Set("resolved", Errors.Count == 0);
            return facts;
        }

        private static string ResolveStyle(List<VRCAvatarStyle> available,
                                           string name, JsonObj facts)
        {
            if (string.IsNullOrEmpty(name)) return null;
            foreach (var style in available)
            {
                if (string.Equals(style.StyleName, name,
                        StringComparison.OrdinalIgnoreCase))
                {
                    return style.ID;
                }
            }
            Errors.Add("VRChat has no avatar style named " + name
                       + "; the SDK requires a style ID and this "
                       + "factory will not invent one");
            return null;
        }

        // -------------------------------------------------------------
        // identity: never fabricated
        // -------------------------------------------------------------

        private static JsonObj IdentityFacts(GameObject root)
        {
            var facts = new JsonObj();
            var pipeline = root.GetComponent<PipelineManager>();
            if (pipeline == null)
            {
                Errors.Add("the avatar has no PipelineManager, so it "
                           + "has no identity and the SDK would refuse "
                           + "to upload it");
                return facts.Set("pipeline_manager", false);
            }
            facts.Set("pipeline_manager", true);

            var blueprint = pipeline.blueprintId;
            var hasId = !string.IsNullOrWhiteSpace(blueprint);

            // Measured from the SDK's own upload path:
            //   var firstTimeCreation =
            //       string.IsNullOrWhiteSpace(pM.blueprintId);
            // An empty id means VRCApi.CreateAvatarRecord makes a NEW
            // record. A populated one means this updates that avatar.
            facts.Set("blueprint_id", hasId ? blueprint : null);

            // WHAT THAT ID ACTUALLY IS. `BuildAndTest` self-assigns one
            // for local testing, so its presence proves nothing about
            // VRChat. Verified against the API rather than believed.
            if (hasId)
            {
                var answered = _identityState == IdentityPresent
                               || _identityState == IdentityAbsent;
                facts.Set("identity_state", _identityState);
                facts.Set("verified_against_vrchat", answered);
                facts.Set("exists_on_vrchat", _identityExists);
                facts.Set("owned_by_current_user", _identityOwned);
                if (!string.IsNullOrEmpty(_identityError))
                {
                    facts.Set("lookup_error", _identityError);
                }

                if (!answered)
                {
                    // NOT a claim about the avatar. The id stands, is
                    // not cleared, and nothing is created: an identity
                    // VRChat was never able to confirm must never
                    // silently become a new avatar.
                    Errors.Add(
                        "REFUSED: could not verify blueprint id "
                        + blueprint + " against VRChat ("
                        + _identityState
                        + (string.IsNullOrEmpty(_identityError)
                            ? "" : ": " + _identityError)
                        + "). This is NOT evidence the avatar is "
                        + "missing, so the id is left exactly as it "
                        + "is and nothing is uploaded. Re-run once "
                        + "VRChat can be reached.");
                }
                else if (!_identityExists)
                {
                    Errors.Add(
                        "AMBIGUOUS IDENTITY: the avatar carries "
                        + "blueprint id " + blueprint + ", but VRChat "
                        + "has no such avatar"
                        + (string.IsNullOrEmpty(_identityError)
                            ? "" : " (" + _identityError + ")")
                        + ". `BuildAndTest` SELF-ASSIGNS an id for "
                        + "local testing, so this is almost certainly a "
                        + "test id that never left this machine. "
                        + "Publishing would attempt to UPDATE an avatar "
                        + "that does not exist. Clear the blueprint id "
                        + "to publish this as a first creation -- this "
                        + "factory will not do that for you, because "
                        + "clearing an id that IS real would orphan a "
                        + "published avatar.");
                }
                else if (!_identityOwned)
                {
                    Errors.Add(
                        "REFUSED: avatar " + blueprint + " exists but "
                        + "is owned by another account. Uploading to "
                        + "it would fail with OwnershipException.");
                }
            }

            // `create` is only ever correct for an avatar that has no
            // id, or one VRChat CONFIRMED is absent. An unverified
            // lookup produces neither an update nor a create -- it
            // produces a refusal, above.
            var reallyExisting = hasId
                                 && _identityState == IdentityPresent
                                 && _identityOwned;
            var mayCreate = !hasId
                            || _identityState == IdentityAbsent;
            facts.Set("first_time_creation", !reallyExisting);
            facts.Set("operation",
                reallyExisting ? "update"
                    : (mayCreate ? "create" : "refused"));
            facts.Set("rule",
                "the SDK treats an empty blueprintId as a first "
                + "creation and assigns one; the factory never invents "
                + "an avatar id, and persists whatever the SDK returns "
                + "so the next publish updates rather than duplicates");
            return facts;
        }
    }
}
