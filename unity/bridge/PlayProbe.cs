// `-executeMethod AvatarFactory.Bridge.PlayProbe` -- the arm sweep in PLAY MODE.
//
// WHY. The twist helpers are VRC constraints. VRChat runs them through
// VRC.Dynamics' own player-loop stage (VRCConstraintPlayerLoopStage,
// established on RuntimeInitializeOnLoad). The edit-mode probe never runs a
// player-loop frame, and driving VRCConstraintManager by reflection there
// (twist-helpers-2/3: registered 4/4, grouped 4/4, 139 solves) never turned
// a helper. In Play Mode the SDK ticks its constraints exactly as it
// initialises them for a running avatar, with nothing driven by reflection.
//
// HOW. Enter Play Mode with domain and scene reload disabled (the avatar
// and this state survive); disable the Animator so no controller writes
// the pose; then per sweep step, on the editor-update tick: apply the
// step's muscles with a HumanPoseHandler (angle-targeted steps solved the
// same way the edit-mode probe solves them), WAIT until at least two player
// frames have run (the SDK's constraint stage is inside them), and record
// every bone -- helpers and up objects included -- into the SAME
// `af-unity-pose-transforms/1` dump the edit-mode probe writes, so the
// replay, the achieved angles and the helper evidence read it unchanged.
// Then leave Play Mode and exit.
//
// EVIDENCE CLASS: Unity 2022.3 Play Mode with the VRChat SDK's own
// constraint stage. Not the VRChat client.
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        private sealed class PlayState
        {
            public string RootName;
            public GameObject Root;
            public Animator Animator;
            public HandPlan Plan;
            public SweepStep[] Steps;
            public int Index = -1;
            public int AppliedAtFrame = -1;
            public int PlayFrames;
            public HumanPoseHandler Handler;
            public HumanPose Pose;
            public float[] RestMuscles;
            public double StartedAt;
            public JsonObj Report;
            public List<JsonObj> StepRows = new List<JsonObj>();
            public bool Finished;
            public int ExitCode;
        }

        private static PlayState _play;
        private const int PlayFramesPerStep = 2;
        private const double PlayTimeoutSeconds = 900;

        public static void PlayProbe()
        {
            try
            {
                Errors.Clear();
                Warnings.Clear();
                _testOut = Arg("-afOut");
                string planPath, planSha;
                var plan = LoadHandPlan(out planPath, out planSha);
                var prefab = plan == null ? null : ResolveAvatarRootForProbe();
                if (prefab == null)
                {
                    FinishPlay("no hand plan or no avatar prefab: nothing to sweep", 1);
                    return;
                }
                // the edit-mode probe edits the prefab ASSET; Play Mode runs a
                // SCENE: an instance in the open, unsaved scene (never saved)
                var root = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
                root.name = "AF_PlayProbe_" + prefab.name;
                _play = new PlayState
                {
                    RootName = root.name, Plan = plan,
                    Steps = BuildSweep(plan, new MuscleDrive[0]),
                    StartedAt = EditorApplication.timeSinceStartup,
                    Report = new JsonObj()
                        .Set("schema", "af-unity-play-probe/1")
                        .Set("probe_version", ProbeVersion)
                        .Set("generated_utc", UtcNow())
                        .Set("unity_version", Application.unityVersion)
                        .Set("avatar", prefab.name)
                        .Set("instance", root.name)
                        .Set("binding", BindingFacts(root, planPath, planSha))
                        .Set("evidence", "Unity Play Mode, the VRChat SDK's own constraint player-loop stage; "
                                         + "NOT the VRChat client"),
                };
                EditorSettings.enterPlayModeOptionsEnabled = true;
                EditorSettings.enterPlayModeOptions = EnterPlayModeOptions.DisableDomainReload
                                                      | EnterPlayModeOptions.DisableSceneReload;
                EditorApplication.update += PlayTick;
                EditorApplication.isPlaying = true;
            }
            catch (Exception exc)
            {
                Errors.Add(exc.GetType().FullName + ": " + exc.Message);
                FinishPlay("the play probe could not start", 1);
            }
        }

        private static void PlayTick()
        {
            var s = _play;
            if (s == null) return;
            try
            {
                if (s.Finished)
                {
                    if (!EditorApplication.isPlaying)
                    {
                        EditorApplication.update -= PlayTick;
                        EditorApplication.Exit(s.ExitCode);
                    }
                    return;
                }
                if (EditorApplication.timeSinceStartup - s.StartedAt > PlayTimeoutSeconds)
                {
                    Errors.Add("the play probe timed out after " + PlayTimeoutSeconds + " s at step " + s.Index);
                    EndPlay(1);
                    return;
                }
                if (!EditorApplication.isPlaying) return;
                if (s.Root == null)
                {
                    // the scene was not reloaded: the same object, found again by name
                    s.Root = GameObject.Find(s.RootName);
                    if (s.Root == null)
                    {
                        Errors.Add("the avatar root '" + s.RootName + "' is not in the play-mode scene");
                        EndPlay(1);
                        return;
                    }
                    s.Animator = s.Root.GetComponent<Animator>();
                    if (s.Animator == null || s.Animator.avatar == null || !s.Animator.avatar.isHuman)
                    {
                        Errors.Add("no humanoid Avatar on the root in play mode");
                        EndPlay(1);
                        return;
                    }
                    s.Animator.enabled = false;           // no controller may write the pose
                    s.PlayFrames = Time.frameCount;
                    return;
                }
                if (Time.frameCount - s.PlayFrames < PlayFramesPerStep) return;   // let the player loop start
                if (s.Handler == null)
                {
                    BeginPoseTransforms(s.Root, s.Plan);                        // records the `rest` row
                    s.Handler = new HumanPoseHandler(s.Animator.avatar, s.Root.transform);
                    s.Pose = new HumanPose();
                    s.Handler.GetHumanPose(ref s.Pose);
                    s.RestMuscles = (float[])s.Pose.muscles.Clone();
                    s.Report.Set("rest_frame", Time.frameCount);
                    s.Index = 0;
                    s.AppliedAtFrame = -1;
                }
                if (s.Index >= s.Steps.Length)
                {
                    s.Report.Set("pose_transforms", WritePoseTransforms());
                    s.Report.SetObjects("steps", s.StepRows);
                    EndPlay(Errors.Count == 0 ? 0 : 1);
                    return;
                }
                var step = s.Steps[s.Index];
                if (s.AppliedAtFrame < 0)
                {
                    var extra = step.Extra;
                    if (step.Angles != null && step.Angles.Length > 0)
                    {
                        var solves = SolveAngleStep(s.Handler, s.Pose, s.RestMuscles, step.Angles);
                        var drives = new List<MuscleDrive>();
                        foreach (var rec in solves)
                            if (rec.Drive) drives.Add(new MuscleDrive { Contains = rec.MuscleName, Value = (float)rec.Value });
                        extra = drives.ToArray();
                    }
                    for (var i = 0; i < s.Pose.muscles.Length; i++) s.Pose.muscles[i] = s.RestMuscles[i];
                    var driven = 0;
                    if (!string.IsNullOrEmpty(step.MuscleContains))
                        driven += DriveMuscles(s.Pose, step.MuscleContains, step.Value);
                    if (extra != null)
                        foreach (var d in extra) driven += DriveMuscles(s.Pose, d.Contains, d.Value);
                    s.Pose.bodyRotation = Quaternion.identity;
                    s.Handler.SetHumanPose(ref s.Pose);
                    s.AppliedAtFrame = Time.frameCount;
                    s.StepRows.Add(new JsonObj().Set("sweep", step.Sweep).Set("muscles_driven", driven)
                                                .Set("applied_frame", s.AppliedAtFrame));
                    return;
                }
                if (Time.frameCount - s.AppliedAtFrame < PlayFramesPerStep) return;
                RecordPoseTransforms(new JsonObj()
                    .Set("source", "sweep")
                    .Set("sweep", step.Sweep)
                    .Set("case", "play_mode")
                    .Set("recorded_frame", Time.frameCount));
                s.Index++;
                s.AppliedAtFrame = -1;
            }
            catch (Exception exc)
            {
                Errors.Add(exc.GetType().FullName + ": " + exc.Message);
                EndPlay(1);
            }
        }

        private static void EndPlay(int code)
        {
            var s = _play;
            s.Finished = true;
            s.ExitCode = code;
            s.Report.Set("result", code == 0 ? "PASS" : "FAILED")
                    .SetStrings("errors", Errors)
                    .SetStrings("warnings", Warnings)
                    .Set("play_frames", Time.frameCount);
            Write(_testOut, s.Report.ToString());
            if (EditorApplication.isPlaying) EditorApplication.isPlaying = false;
        }

        private static void FinishPlay(string why, int code)
        {
            Errors.Add(why);
            Write(_testOut, new JsonObj().Set("schema", "af-unity-play-probe/1").Set("result", "FAILED")
                                         .SetStrings("errors", Errors).ToString());
            EditorApplication.Exit(code);
        }
    }
}
