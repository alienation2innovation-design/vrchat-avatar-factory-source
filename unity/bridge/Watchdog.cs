// A run that stops progressing must SAY SO. Always.
//
// WHY THIS EXISTS
//
// The upload hung for 755 seconds with no output and no report. The
// cause was three lines:
//
//     EditorApplication.update -= PollUploadAuth;   // poller removed
//     if (!StartUpload()) { ... }                   // <-- threw
//     EditorApplication.update += PollUpload;       // never reached
//
// `StartUpload` threw `MissingReferenceException`, the auth poller had
// already been unsubscribed, and the build poller was never subscribed.
// Nothing was left driving the state machine, so nothing could reach
// its deadline, write a report, or exit. Unity simply idled.
//
// The lesson is not "add a try/catch there". It is that a state machine
// whose only liveness comes from the stage it is currently in can lose
// its own heartbeat during a transition. So the watchdog is installed
// ONCE at entry, is never removed by a transition, and answers one
// question on a timer: what is this run waiting for, and for how long?
using System;
using System.Collections.Generic;
using UnityEditor;
using UnityEngine;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        private static string _stage = "not started";
        private static string _waitingFor = "nothing yet";
        private static double _stageEnteredAt;
        private static bool _watchdogRunning;
        private static double _watchdogDeadline;
        private static double _lastHeartbeat;
        private static readonly List<JsonObj> StageLog =
            new List<JsonObj>();
        private static Action<string> _watchdogGiveUp;

        /// <summary>
        /// Name the current stage and what it is blocked on. Cheap, and
        /// it is what turns a silent hang into a sentence.
        /// </summary>
        private static void SetStage(string stage, string waitingFor)
        {
            var now = _testClock == null
                ? 0.0 : _testClock.Elapsed.TotalSeconds;
            if (_stage != stage)
            {
                StageLog.Add(new JsonObj()
                    .Set("stage", stage)
                    .Set("waiting_for", waitingFor)
                    .Set("entered_at_seconds", (float)now));
                Debug.Log($"[af-bridge] stage: {stage} -- waiting for "
                          + waitingFor);
                _stageEnteredAt = now;
            }
            _stage = stage;
            _waitingFor = waitingFor;
        }

        /// <summary>
        /// Start the one poller that a stage transition cannot lose.
        /// </summary>
        private static void StartWatchdog(double deadlineSeconds,
                                          Action<string> giveUp)
        {
            _watchdogDeadline = deadlineSeconds;
            _watchdogGiveUp = giveUp;
            _lastHeartbeat = 0.0;
            StageLog.Clear();
            if (_watchdogRunning) return;
            _watchdogRunning = true;
            EditorApplication.update += Watchdog;
        }

        private static void StopWatchdog()
        {
            if (!_watchdogRunning) return;
            _watchdogRunning = false;
            EditorApplication.update -= Watchdog;
        }

        private static void Watchdog()
        {
            if (_finished)
            {
                StopWatchdog();
                return;
            }
            var now = _testClock == null
                ? 0.0 : _testClock.Elapsed.TotalSeconds;

            // A heartbeat the factory can read from the log while the
            // run is still going, rather than a report it only sees
            // afterwards.
            if (now - _lastHeartbeat >= 15.0)
            {
                _lastHeartbeat = now;
                Debug.Log($"[af-bridge] alive {now:F0}s -- stage "
                          + $"'{_stage}', waiting for {_waitingFor} "
                          + $"({now - _stageEnteredAt:F0}s in stage)");
            }

            if (now > _watchdogDeadline)
            {
                var why = $"gave up after {now:F0}s in stage "
                          + $"'{_stage}', waiting for {_waitingFor}";
                Debug.LogError("[af-bridge] " + why);
                Errors.Add(why);
                StopWatchdog();
                if (_watchdogGiveUp != null) _watchdogGiveUp(why);
            }
        }

        /// <summary>The stage trail, for the report.</summary>
        private static JsonObj WatchdogFacts()
        {
            return new JsonObj()
                .Set("final_stage", _stage)
                .Set("waiting_for", _waitingFor)
                .SetObjects("stages", StageLog);
        }

        /// <summary>
        /// Run a stage transition so that a throw cannot leave the
        /// machine with nothing driving it.
        /// </summary>
        private static bool Guarded(string what, Func<bool> step)
        {
            try
            {
                return step();
            }
            catch (Exception exc)
            {
                Errors.Add(what + " threw "
                           + exc.GetType().FullName + ": "
                           + exc.Message);
                Debug.LogError("[af-bridge] " + what + " threw: "
                               + exc);
                return false;
            }
        }
    }
}
