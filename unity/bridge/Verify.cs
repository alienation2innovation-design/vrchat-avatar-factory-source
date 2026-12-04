// Read the avatar back from VRChat and compare it to the manifest.
//
// "It uploaded" is not the same as "it is right". This fetches the
// record VRChat actually holds -- the same data its website renders --
// and checks every field the factory claimed to send.
//
// Read-only. It uploads nothing and changes nothing.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using VRC.Core;
using VRC.SDKBase.Editor.Api;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        private static VRCAvatar _fetched;
        private static bool _fetchSettled;
        private static string _fetchError;
        private static bool _fetchStarted;
        private static string _verifyId;

        /// <summary>
        /// `-executeMethod AvatarFactory.Bridge.AvatarVerify`
        /// </summary>
        public static void AvatarVerify()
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
                _fetchStarted = false;
                _fetchSettled = false;

                StartWatchdog(_testDeadlineSeconds,
                    why => FinishVerify());
                SetStage("starting", "the SDK to restore the session");
                BeginAuthRestore();
                EditorApplication.update += PollVerify;
            }
            catch (Exception exc)
            {
                Errors.Add(exc.GetType().FullName + ": " + exc.Message);
                FinishVerify();
            }
        }

        private static void PollVerify()
        {
            if (_finished) return;
            try
            {
                if (!AuthSettled()) return;

                if (!_fetchStarted)
                {
                    _fetchStarted = true;
                    if (!APIUser.IsLoggedIn)
                    {
                        Errors.Add("not authenticated, so VRChat "
                                   + "cannot be asked");
                        FinishVerify();
                        return;
                    }
                    _verifyId = ReadBlueprintIdFromScene();
                    if (string.IsNullOrWhiteSpace(_verifyId))
                    {
                        // Say what actually happened. The old wording
                        // asserted the avatar had never been uploaded,
                        // which about a live avatar is simply false.
                        Errors.Add(
                            "no blueprint id could be resolved, so "
                            + "there is nothing to ask VRChat about");
                        FinishVerify();
                        return;
                    }
                    SetStage("fetching", "VRChat's record for "
                                         + _verifyId);
                    VRCApi.GetAvatar(_verifyId, true)
                        .ContinueWith(done =>
                        {
                            if (done.IsFaulted || done.IsCanceled)
                            {
                                _fetchError = done.Exception == null
                                    ? "not found"
                                    : done.Exception.GetBaseException()
                                        .GetType().Name;
                            }
                            else
                            {
                                _fetched = done.Result;
                            }
                            _fetchSettled = true;
                        });
                    return;
                }

                if (_fetchSettled) FinishVerify();
            }
            catch (Exception exc)
            {
                Errors.Add("while verifying: " + exc.GetType().FullName
                           + ": " + exc.Message);
                FinishVerify();
            }
        }

        private static void FinishVerify()
        {
            if (_finished) return;
            _finished = true;
            StopWatchdog();
            EditorApplication.update -= PollVerify;

            var report = new JsonObj()
                .Set("schema", "af-avatar-verify/1")
                .Set("generated_utc", UtcNow())
                .Set("blueprint_id", _verifyId)
                .Set("identity_source", _identitySource)
                .Set("progress", WatchdogFacts());

            if (!string.IsNullOrEmpty(_fetchError))
            {
                Errors.Add("VRChat returned no record for " + _verifyId
                           + " (" + _fetchError + ")");
            }
            else if (!string.IsNullOrEmpty(_verifyId))
            {
                report.Set("vrchat_record", RecordFacts());
                report.Set("comparison", CompareToManifest());
            }

            var ok = Errors.Count == 0;
            report.Set("result", ok ? "VERIFIED" : "MISMATCH")
                .SetStrings("errors", Errors)
                .SetStrings("warnings", Warnings);
            Write(_testOut, report.ToString());
            EditorApplication.Exit(ok ? 0 : 1);
        }

        /// <summary>What VRChat holds, as VRChat reports it.</summary>
        private static JsonObj RecordFacts()
        {
            var a = _fetched;
            var me = APIUser.CurrentUser;
            var facts = new JsonObj()
                .Set("id", a.ID)
                .Set("name", a.Name)
                .Set("description", a.Description)
                .SetStrings("tags", a.Tags ?? new List<string>())
                .Set("release_status", a.ReleaseStatus)
                .Set("version", a.Version)
                .Set("author_name", a.AuthorName)
                // The author ID is an account identifier, so only the
                // question that matters is recorded, not the value.
                .Set("owned_by_current_user",
                    me != null && a.AuthorId == me.id)
                .Set("primary_style", a.Styles.Primary)
                .Set("secondary_style", a.Styles.Secondary)
                .Set("has_thumbnail",
                    !string.IsNullOrEmpty(a.ThumbnailImageUrl))
                .Set("has_image", !string.IsNullOrEmpty(a.ImageUrl))
                .Set("pending_upload", a.PendingUpload)
                .Set("created_utc", a.CreatedAt.ToString("u"))
                .Set("updated_utc", a.UpdatedAt.ToString("u"));

            // EVERY FIELD VRCHAT GIVES US, because the ones this
            // method used to throw away are the ones that tell two
            // packages apart. It recorded platform, unity_version and
            // has_asset -- all three of which are identical for a
            // current bundle and for one four generations old. `ID`,
            // `AssetVersion`, `CreatedAt` and `UnitySortNumber` are
            // what distinguish them, and they were already in hand.
            //
            // WHAT IS STILL NOT HERE, and will not be invented: a
            // bundle hash. VRChat does not expose one. `created_at` is
            // therefore correlated against the factory's own
            // append-only publish ledger, and the factory calls that
            // `timestamp_correlation` so nobody reads it as content.
            var packages = new List<JsonObj>();
            foreach (var pkg in a.UnityPackages
                                ?? new List<VRCUnityPackage>())
            {
                packages.Add(new JsonObj()
                    .Set("platform", pkg.Platform)
                    .Set("unity_version", pkg.UnityVersion)
                    .Set("has_asset", !string.IsNullOrEmpty(
                        pkg.AssetUrl))
                    .Set("id", pkg.ID)
                    .Set("asset_version", pkg.AssetVersion)
                    .Set("created_at", pkg.CreatedAt.ToString("u"))
                    .Set("unity_sort_number", pkg.UnitySortNumber)
                    .Set("variant", pkg.Variant)
                    .Set("no_bundle_hash",
                        "VRChat exposes no content hash for a package. "
                        + "Binding to a build is by created_at against "
                        + "the factory's publish ledger, and that is "
                        + "correlation, not identity."));
            }
            facts.SetObjects("unity_packages", packages);
            facts.Set("package_count", packages.Count);
            facts.Set("platform_coverage", PlatformCoverage(a));
            return facts;
        }

        /// <summary>
        /// Which platforms can actually LOAD this avatar, and how OLD
        /// each one's bundle is relative to the others.
        ///
        /// VRChat keeps one avatar identity and one bundle per
        /// platform. A client that finds the record but no bundle for
        /// its own platform shows the name and thumbnail and then
        /// refuses to wear it -- which is exactly what a standalone
        /// Quest reports as "unavailable". So enumerating the packages
        /// is a FACT rather than an error: an avatar with no Android
        /// bundle is not broken, it is unfinished.
        ///
        /// PRESENCE IS NOT PARITY, and this method used to say
        /// otherwise. It printed
        ///
        ///     "cross-platform: PC and standalone Android/Quest
        ///      clients can both load it"
        ///
        /// whenever two package records existed. Measured on the tree
        /// that printed it, the Windows package was the FIRST upload
        /// -- created 02:22:50Z, four generations behind -- and put
        /// its wearer under the floor. Two records existed, so the
        /// sentence was true about records and false about the avatar,
        /// and that is the whole failure this file is being changed
        /// for.
        ///
        /// What replaces it is presence AND relative age, with UNKNOWN
        /// said out loud. This method cannot know which GENERATION a
        /// package carries -- nothing in the API says -- so it reports
        /// what it can observe (asset version, creation time, skew)
        /// and refuses to conclude. The factory's ledger answers the
        /// generation question, and it answers it by timestamp
        /// correlation, which it also says out loud.
        ///
        /// The platform keys come from the SDK's own
        /// CONTENT_PLATFORMS_MAP rather than from string literals here,
        /// so a platform VRChat adds later cannot go unnoticed.
        /// </summary>
        private static JsonObj PlatformCoverage(VRCAvatar a)
        {
            var present = new List<string>();
            foreach (var pkg in a.UnityPackages
                                ?? new List<VRCUnityPackage>())
            {
                // A package with no asset URL is a record without a
                // bundle behind it, which is not a loadable platform.
                if (string.IsNullOrEmpty(pkg.AssetUrl)) continue;
                if (string.IsNullOrEmpty(pkg.Platform)) continue;
                if (!present.Contains(pkg.Platform))
                {
                    present.Add(pkg.Platform);
                }
            }

            var missing = new List<string>();
            var facts = new JsonObj();
            foreach (var pair in VRCSdkControlPanel
                                 .CONTENT_PLATFORMS_MAP)
            {
                var has = present.Contains(pair.Key);
                facts.Set("has_" + pair.Key, has);
                if (!has) missing.Add(pair.Value);
            }

            facts.SetStrings("present", present);
            facts.SetStrings("missing", missing);

            var windows = present.Contains("standalonewindows");
            var android = present.Contains("android");
            facts.Set("pc_playable", windows);
            facts.Set("standalone_quest_playable", android);
            facts.Set("age", PackageAges(a));
            facts.Set("parity",
                "UNKNOWN from this report alone. Presence is not "
                + "parity: two package records prove two records, not "
                + "two builds of one generation. VRChat exposes no "
                + "bundle hash, so the generation each package carries "
                + "is decided by the factory's append-only ledger, by "
                + "timestamp correlation against created_at.");

            string diagnosis;
            if (windows && android)
            {
                // NOT "they can both load it". Both platforms have
                // SOMETHING, and this method cannot say whether the
                // two somethings are the same product.
                diagnosis = "a bundle exists for PC and for standalone "
                            + "Android/Quest. Whether they are the "
                            + "same generation is NOT decidable here "
                            + "-- see `age` for the observable skew "
                            + "and the factory's parity ledger for the "
                            + "verdict.";
            }
            else if (windows)
            {
                diagnosis = "Windows bundle only. A standalone "
                            + "Quest/Android client finds the record "
                            + "-- so the name and thumbnail appear -- "
                            + "and no bundle it can load, which it "
                            + "reports as unavailable. Through Link or "
                            + "Air Link VRChat runs on the PC and gets "
                            + "the Windows bundle, so it works there.";
            }
            else if (android)
            {
                diagnosis = "Android bundle only; PC clients cannot "
                            + "load it";
            }
            else
            {
                diagnosis = "no platform bundle at all; the record "
                            + "exists but nothing can load it";
            }
            facts.Set("diagnosis", diagnosis);
            return facts;
        }

        /// <summary>
        /// How far apart the platform bundles are, in the only two
        /// units VRChat gives us: asset version and creation time.
        ///
        /// This is OBSERVATION, not diagnosis. A large skew does not
        /// prove a stale platform -- a legitimate staged recovery
        /// looks exactly the same from here -- and a small skew does
        /// not prove parity either. It is reported so the factory can
        /// reason about it and so a human reading the raw report can
        /// see the thing the old sentence hid.
        /// </summary>
        private static JsonObj PackageAges(VRCAvatar a)
        {
            var rows = new List<JsonObj>();
            DateTime newest = DateTime.MinValue;
            DateTime oldest = DateTime.MaxValue;
            var counted = 0;
            foreach (var pkg in a.UnityPackages
                                ?? new List<VRCUnityPackage>())
            {
                if (string.IsNullOrEmpty(pkg.AssetUrl)) continue;
                counted++;
                if (pkg.CreatedAt > newest) newest = pkg.CreatedAt;
                if (pkg.CreatedAt < oldest) oldest = pkg.CreatedAt;
                rows.Add(new JsonObj()
                    .Set("platform", pkg.Platform)
                    .Set("asset_version", pkg.AssetVersion)
                    .Set("created_at", pkg.CreatedAt.ToString("u"))
                    .Set("unity_sort_number", pkg.UnitySortNumber));
            }
            var facts = new JsonObj().SetObjects("packages", rows);
            if (counted < 2)
            {
                return facts.Set("skew_hours", 0f)
                            .Set("note", "fewer than two loadable "
                                         + "packages; there is no skew "
                                         + "to measure");
            }
            var skew = (newest - oldest).TotalHours;
            return facts
                .Set("newest_created_at", newest.ToString("u"))
                .Set("oldest_created_at", oldest.ToString("u"))
                .Set("skew_hours", (float)Math.Round(skew, 3))
                .Set("note",
                    "observation only. A staged recovery legitimately "
                    + "shows skew; so does a stale platform. The "
                    + "factory's ledger decides which.");
        }

        /// <summary>Every field the factory claimed to send.</summary>
        private static JsonObj CompareToManifest()
        {
            var manifest = JsonUtility.FromJson<Manifest>(
                File.ReadAllText(Arg("-afManifest")));
            var a = _fetched;
            var rows = new List<JsonObj>();

            Compare(rows, "name", manifest.avatar.name, a.Name);

            var wantedDescription = manifest.publish != null
                                    && manifest.publish.description
                                    != null
                ? manifest.publish.description
                : manifest.avatar.description;
            Compare(rows, "description", wantedDescription,
                a.Description);

            Compare(rows, "release_status",
                manifest.publish == null
                    ? null : manifest.publish.release_status,
                a.ReleaseStatus);

            var wantedTags = manifest.publish != null
                             && manifest.publish.tags != null
                ? manifest.publish.tags : new string[0];
            var gotTags = a.Tags ?? new List<string>();
            foreach (var tag in wantedTags)
            {
                Compare(rows, "tag:" + tag, tag,
                    gotTags.Contains(tag) ? tag : "(absent)");
            }

            // Styles are SUBMITTED as ids and come back as display
            // names -- the SDK says so beside its own conversion.
            var styles = manifest.publish == null
                ? null : manifest.publish.styles;
            if (styles != null)
            {
                Compare(rows, "primary_style", styles.primary,
                    a.Styles.Primary);
                Compare(rows, "secondary_style", styles.secondary,
                    a.Styles.Secondary);
            }

            // A private avatar that came back public would be the one
            // mismatch that actually matters.
            if (a.ReleaseStatus != "private")
            {
                Errors.Add("VRChat reports release status '"
                           + a.ReleaseStatus
                           + "'; this avatar must be private");
            }
            if (a.PendingUpload)
            {
                Errors.Add("VRChat still marks this avatar as "
                           + "pending upload, so no build has landed");
            }

            var matched = rows.Count(r => r.Got("match"));
            return new JsonObj()
                .SetObjects("fields", rows)
                .Set("matched", matched)
                .Set("checked", rows.Count);
        }

        /// <summary>
        /// VRChat SUBSTITUTES PUNCTUATION on stored text. Measured on
        /// the live record: the description came back with U+2024 ONE
        /// DOT LEADER where a full stop was sent, and U+201A SINGLE
        /// LOW-9 QUOTATION MARK where a comma was. The text renders
        /// identically and is VRChat's own sanitisation, not a
        /// transmission fault -- so it is normalised for comparison and
        /// reported separately rather than called a mismatch. Observed
        /// again on the 2026-10-01 private upload: the ASCII slash in
        /// "Windows/PCVR" came back as U+2044 FRACTION SLASH.
        /// </summary>
        private static string Normalise(string text)
        {
            if (text == null) return "";
            return text
                .Replace('\u2024', '.')
                .Replace('\u2044', '/')
                .Replace('\u201a', ',')
                .Replace('\u2018', '\'')
                .Replace('\u2019', '\'');
        }

        private static void Compare(List<JsonObj> rows, string field,
                                    string wanted, string got)
        {
            var exact = string.Equals(wanted ?? "", got ?? "",
                StringComparison.Ordinal);
            var same = exact || string.Equals(Normalise(wanted),
                Normalise(got), StringComparison.Ordinal);
            rows.Add(new JsonObj()
                .Set("field", field)
                .Set("manifest", wanted)
                .Set("vrchat", got)
                .Set("match", same)
                .Set("exact", exact)
                .Set("note", same && !exact
                    ? "matches after normalising VRChat's own "
                      + "punctuation substitution"
                    : null));
            if (!same)
            {
                Errors.Add("MISMATCH " + field + ": manifest has '"
                           + (wanted ?? "") + "', VRChat has '"
                           + (got ?? "") + "'");
            }
        }
    }
}
