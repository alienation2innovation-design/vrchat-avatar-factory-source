// VRChat authentication: restored properly, or not claimed at all.
//
// WHY THE OLD CHECK WAS ALWAYS FALSE
//
// The SDK restores a session in two steps, and its own control panel
// says so in a comment:
//
//     if (!APIUser.IsLoggedIn && ApiCredentials.Load())
//     {
//         APIUser.InitialFetchCurrentUser(c => { ... }, null);
//     }
//     // This code proceeds without waiting for the user fetch above
//     // to complete
//
// `ApiCredentials.Load()` is SYNCHRONOUS and only loads the stored
// cookie -- it does not sign anyone in. `InitialFetchCurrentUser` is an
// ASYNCHRONOUS request, and `APIUser.IsLoggedIn` only becomes true when
// it returns.
//
// The old preflight called `Load()` and read `IsLoggedIn` on the very
// next line. That is false every time, however good the stored
// credentials are -- which is exactly what happened after Gary signed
// in successfully. His login had persisted; the check was wrong.
//
// So this is a bounded state machine driven by the SDK's own callbacks:
//
//     no_credentials -> nothing stored, a human must sign in
//     loading        -> credentials loaded, fetch in flight
//     authenticated  -> the fetch returned a user
//     failed         -> the SDK reported the fetch failed
//     timed_out      -> the deadline passed with no answer
//
// No sleeps, no polling of a clock hoping for the best: the terminal
// states come from the callbacks, and the deadline only bounds them.
//
// NOTHING SENSITIVE IS READ. `ApiCredentials.Load()` returns a bool and
// this code never touches the cookie it loaded. The only identity ever
// recorded is a display name, and only after the SDK says the session
// is real.
using System;
using UnityEditor;
using UnityEngine;
using VRC.Core;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        public const string AuthSchema = "af-avatar-auth/1";

        public const string AuthNoCredentials = "no_credentials";
        public const string AuthLoading = "loading";
        public const string AuthAuthenticated = "authenticated";
        public const string AuthFailed = "failed";
        public const string AuthTimedOut = "timed_out";

        private static string _authState;
        private static string _authFailure;
        private static bool _authFetchStarted;
        private static bool _authFetchAnswered;
        private static bool _credentialsLoaded;
        private static bool _onlineMode;
        private static bool _remoteConfigReady;

        /// <summary>
        /// Begin a restore. Returns immediately; the answer arrives on
        /// a callback and is read with <see cref="AuthSettled"/>.
        /// </summary>
        private static void BeginAuthRestore()
        {
            _authState = AuthLoading;
            _authFailure = null;
            _authFetchStarted = false;
            _authFetchAnswered = false;
            _credentialsLoaded = false;
            _onlineMode = false;
            _remoteConfigReady = false;

            if (APIUser.IsLoggedIn)
            {
                // Already signed in in this process.
                _authState = AuthAuthenticated;
                _authFetchAnswered = true;
                return;
            }

            // THE API LAYER STARTS OFFLINE. Measured: every SDK entry
            // point that touches the network does this first --
            //     API.SetOnlineMode(true);
            //     ConfigManager.RemoteConfig.Init();
            // -- and without it a request is accepted and simply never
            // answers. That is precisely what the first version of this
            // probe saw: `restore_attempted: true`,
            // `restore_answered: false`, for the full 120 seconds.
            try
            {
                API.SetOnlineMode(true);
                _onlineMode = true;
            }
            catch (Exception exc)
            {
                _authState = AuthFailed;
                _authFailure = "API.SetOnlineMode threw "
                               + exc.GetType().Name;
                _authFetchAnswered = true;
                return;
            }

            // The remote config is itself an async fetch, so the
            // credential step waits for it rather than racing it.
            try
            {
                if (ConfigManager.RemoteConfig.IsInitialized())
                {
                    _remoteConfigReady = true;
                    ContinueAuthRestore();
                }
                else
                {
                    ConfigManager.RemoteConfig.Init(() =>
                    {
                        _remoteConfigReady = true;
                        ContinueAuthRestore();
                    });
                }
            }
            catch (Exception exc)
            {
                _authState = AuthFailed;
                _authFailure = "RemoteConfig.Init threw "
                               + exc.GetType().Name;
                _authFetchAnswered = true;
            }
        }

        private static void ContinueAuthRestore()
        {
            try
            {
                _credentialsLoaded = ApiCredentials.Load();
            }
            catch (Exception exc)
            {
                _credentialsLoaded = false;
                _authFailure = "ApiCredentials.Load threw "
                               + exc.GetType().Name;
            }

            if (!_credentialsLoaded)
            {
                // Nothing stored. This is the honest "a human must
                // sign in" state, and it is NOT a failure.
                _authState = AuthNoCredentials;
                _authFetchAnswered = true;
                return;
            }

            try
            {
                // The step the old check skipped.
                APIUser.InitialFetchCurrentUser(
                    container =>
                    {
                        _authFetchAnswered = true;
                        if (container != null
                            && container.Model is APIUser)
                        {
                            _authState = AuthAuthenticated;
                        }
                        else
                        {
                            _authState = AuthFailed;
                            _authFailure = "the SDK returned no user "
                                           + "for the stored session";
                        }
                    },
                    container =>
                    {
                        _authFetchAnswered = true;
                        _authState = AuthFailed;
                        // The SDK's own error text, not ours. It never
                        // contains a credential; it is a status.
                        _authFailure = container == null
                            ? "the session could not be restored"
                            : SafeError(container);
                    });
                _authFetchStarted = true;
            }
            catch (Exception exc)
            {
                _authFetchAnswered = true;
                _authState = AuthFailed;
                _authFailure = "InitialFetchCurrentUser threw "
                               + exc.GetType().Name;
            }
        }

        /// <summary>Only a status string, never a payload.</summary>
        private static string SafeError(ApiModelContainer<APIUser> box)
        {
            try
            {
                var text = box.Error;
                return string.IsNullOrEmpty(text)
                    ? "the session could not be restored"
                    : text;
            }
            catch (Exception)
            {
                return "the session could not be restored";
            }
        }

        private static bool AuthSettled()
        {
            return _authFetchAnswered;
        }

        /// <summary>
        /// What the restore concluded, as evidence.
        /// </summary>
        private static JsonObj AuthReport(double waitedSeconds)
        {
            var facts = new JsonObj()
                .Set("schema_note",
                    "state machine: no_credentials | loading | "
                    + "authenticated | failed | timed_out")
                .Set("state", _authState ?? AuthLoading)
                .Set("online_mode_enabled", _onlineMode)
                .Set("remote_config_initialised", _remoteConfigReady)
                .Set("stored_credentials_found", _credentialsLoaded)
                .Set("restore_attempted", _authFetchStarted)
                .Set("restore_answered", _authFetchAnswered)
                .Set("waited_seconds", (float)waitedSeconds);

            if (!string.IsNullOrEmpty(_authFailure))
            {
                facts.Set("failure", _authFailure);
            }

            var loggedIn = APIUser.IsLoggedIn;
            facts.Set("logged_in", loggedIn);

            var user = APIUser.CurrentUser;
            if (loggedIn && user != null)
            {
                // A display name, and only after the SDK confirmed the
                // session. No id, no token, no email.
                facts.Set("display_name", user.displayName);
                facts.Set("can_publish_avatars", user.canPublishAvatars);
            }
            else
            {
                facts.Set("display_name", (string)null);
                facts.Set("can_publish_avatars", false);
            }

            // The one thing the publisher acts on.
            facts.Set("usable_for_publishing",
                loggedIn && user != null && user.canPublishAvatars);
            return facts;
        }

        /// <summary>
        /// `-executeMethod AvatarFactory.Bridge.AuthProbe`
        ///
        /// Restore a stored session and report what happened. Reads
        /// only; signs nobody in.
        /// </summary>
        public static void AuthProbe()
        {
            try
            {
                Errors.Clear();
                Warnings.Clear();
                _testOut = Arg("-afOut");
                _testClock = System.Diagnostics.Stopwatch.StartNew();
                _testDeadlineSeconds = ParseSeconds(
                    Arg("-afAuthTimeout"), 60.0);
                _finished = false;

                BeginAuthRestore();
                if (AuthSettled())
                {
                    FinishAuth();
                    return;
                }
                EditorApplication.update += PollAuth;
            }
            catch (Exception exc)
            {
                Errors.Add(exc.GetType().FullName + ": " + exc.Message);
                FinishAuth();
            }
        }

        /// <summary>
        /// `-executeMethod AvatarFactory.Bridge.AuthLoginGate`
        ///
        /// Visible Unity, VRChat's own Authentication tab, and a wait
        /// that ends only when the SDK itself says the session is real.
        ///
        /// The old `--login` opened Unity and ASSUMED the rest. This
        /// proves it: the gate is not complete until `IsLoggedIn` and
        /// `canPublishAvatars` are both true in this process, and then
        /// it closes Unity itself so nobody has to guess when it is
        /// safe to.
        ///
        /// Nothing here types anything, fills anything in, or sees a
        /// credential. VRChat's panel collects the password and the MFA
        /// code; this waits for its verdict.
        /// </summary>
        public static void AuthLoginGate()
        {
            try
            {
                Errors.Clear();
                Warnings.Clear();
                _testOut = Arg("-afOut");
                _testClock = System.Diagnostics.Stopwatch.StartNew();
                // Long enough for a human to find an authenticator app.
                _testDeadlineSeconds = ParseSeconds(
                    Arg("-afLoginTimeout"), 900.0);
                _finished = false;

                BeginAuthRestore();

                // The panel is what a person signs in on. Opening it is
                // Unity's own API, the same call its menu item makes.
                EnsureSdkPanel();

                EditorApplication.update += PollLoginGate;
            }
            catch (Exception exc)
            {
                Errors.Add(exc.GetType().FullName + ": " + exc.Message);
                FinishLoginGate();
            }
        }

        private static void PollLoginGate()
        {
            if (_finished) return;

            // The panel sets these when a sign-in succeeds. Asking the
            // SDK is the only honest completion signal available.
            if (APIUser.IsLoggedIn && APIUser.CurrentUser != null)
            {
                _authState = AuthAuthenticated;
                _authFetchAnswered = true;
                if (APIUser.CurrentUser.canPublishAvatars)
                {
                    FinishLoginGate();
                    return;
                }
                // Signed in, but not permitted to publish avatars.
                // That is a real answer and the gate must not hang on
                // it forever -- but give the panel a moment to settle.
                if (_testClock.Elapsed.TotalSeconds > 10.0)
                {
                    Errors.Add("signed in as "
                               + APIUser.CurrentUser.displayName
                               + ", but this account is not allowed to "
                               + "publish avatars");
                    FinishLoginGate();
                    return;
                }
            }

            if (_testClock.Elapsed.TotalSeconds > _testDeadlineSeconds)
            {
                if (_authState != AuthAuthenticated)
                {
                    _authState = AuthTimedOut;
                    _authFailure = "nobody signed in within "
                                   + _testDeadlineSeconds + "s";
                }
                FinishLoginGate();
            }
        }

        private static void FinishLoginGate()
        {
            if (_finished) return;
            _finished = true;
            EditorApplication.update -= PollLoginGate;

            var waited = _testClock == null
                ? 0.0 : _testClock.Elapsed.TotalSeconds;
            var auth = AuthReport(waited);
            var ok = auth.Got("usable_for_publishing");

            Write(_testOut, new JsonObj()
                .Set("schema", AuthSchema)
                .Set("generated_utc", UtcNow())
                .Set("unity", UnityFacts())
                .Set("gate", "AUTH_REQUIRED")
                .Set("authentication", auth)
                .Set("result", ok ? "AUTHENTICATED" : "NOT_AUTHENTICATED")
                .SetStrings("errors", Errors)
                .SetStrings("warnings", Warnings)
                .ToString());

            // Close Unity ourselves. The old flow left a window open
            // and a person guessing whether it had worked.
            EditorApplication.Exit(ok ? 0 : 1);
        }

        private static void PollAuth()
        {
            if (_finished) return;
            if (AuthSettled())
            {
                FinishAuth();
                return;
            }
            if (_testClock.Elapsed.TotalSeconds > _testDeadlineSeconds)
            {
                _authState = AuthTimedOut;
                _authFailure = "the SDK did not answer within "
                               + _testDeadlineSeconds + "s";
                FinishAuth();
            }
        }

        private static void FinishAuth()
        {
            if (_finished) return;
            _finished = true;
            EditorApplication.update -= PollAuth;

            var waited = _testClock == null
                ? 0.0 : _testClock.Elapsed.TotalSeconds;
            var auth = AuthReport(waited);

            var report = new JsonObj()
                .Set("schema", AuthSchema)
                .Set("generated_utc", UtcNow())
                .Set("unity", UnityFacts())
                .Set("authentication", auth)
                .Set("result", auth.Got("usable_for_publishing")
                    ? "AUTHENTICATED"
                    : "NOT_AUTHENTICATED")
                .SetStrings("errors", Errors)
                .SetStrings("warnings", Warnings);

            Write(_testOut, report.ToString());
            // Exit 0 means "the probe ran", not "authenticated". The
            // factory reads the state, never the code.
            EditorApplication.Exit(0);
        }
    }
}
