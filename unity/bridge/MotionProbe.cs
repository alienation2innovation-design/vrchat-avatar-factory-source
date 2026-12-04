// Ask the RETARGETER, not the mesh.
//
// Everything the source side measures about this rig is measured in
// Blender, and Blender is not what plays the animation. Unity's
// humanoid system takes the supplied rest pose as its muscle
// reference, derives a muscle space from it, and retargets every
// animation and every IK solve through that space. So a rig can be
// perfect in Blender and wrong in Unity, and only Unity can say.
//
// This probe drives a POSE SWEEP through `HumanPoseHandler` -- the
// same path a played animation takes -- and records what actually
// happened to the bones. It also records the things a source-side
// probe cannot see at all:
//
//   * which Humanoid slots the built Avatar ACTUALLY mapped, as
//     opposed to which ones the manifest asked for;
//   * the BONE ORDER Unity holds, which is part of the rig's identity
//     to the retargeter and invisible to a name-based comparison;
//   * the rest matrices as Unity resolved them;
//   * the muscle values the rest pose corresponds to;
//   * (limb-runtime-1) the RUNTIME SURFACE: Unity's own skinned bake of
//     the limb vertices at rest and after every pose, beside the probe's
//     linear-blend control and every matrix that relates them, the
//     helper bones as the runtime drove them, and the plan's limb steps
//     (elbow flexion x forearm twist, wrist/fist/overhead at the elbow);
//   * (limb-runtime-2) the REST MATRIX: the imported bind, a preserved
//     Get/SetHumanPose round trip, the same round trip with bodyRotation
//     reset (what the sweep's `unity.rest` step is) and the zero-muscle
//     neutral, as four labelled poses in both dumps, each beside the
//     HumanPose the handler was given, so the roll the sweep's rest step
//     puts on the arm can be traced to the ingredient that produces it.
//
// WHERE AN ASSUMPTION MEETS INSTALLED BEHAVIOUR, INSTALLED BEHAVIOUR
// WINS AND THE CONFLICT IS RECORDED. `RigPose.cs:19-21` already
// documents one such correction -- the first version of that probe
// zeroed every muscle and asserted the arms should come out
// horizontal, and Unity's all-zero muscle pose is a RELAXED pose, not
// a T-pose. A gate built on that premise would have failed every
// correctly configured avatar. This file inherits the correction:
// muscle-space measurements are recorded RELATIVE to the rest pose,
// never against an assumed absolute.
//
// SOURCE -> UNITY REACH PARITY. The same sweep is measured on both
// sides. A divergence is a finding about the IMPORT, not about the
// mesh, and it is reported as such rather than as a second opinion
// about the geometry.
//
// THE SCENE IS RESTORED EXACTLY. A probe that leaves the avatar posed
// is a probe that ships its own measurement into the build.
//
// Read-only. It uploads nothing and saves nothing.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using UnityEditor;
using UnityEngine;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        //: The Humanoid slots a sweep drives and measures. Read from
        //: HumanTrait rather than listed here, so a slot Unity adds
        //: later cannot go unmeasured.
        private static readonly HumanBodyBones[] MeasuredBones =
            Enumerable.Range(0, (int)HumanBodyBones.LastBone)
                      .Select(i => (HumanBodyBones)i)
                      .ToArray();

        //: One sweep step: a muscle name fragment and how far to drive
        //: it, in muscle units where 1.0 is the top of the range Unity
        //: itself defines for that muscle. Declared as data so a new
        //: pose is a table row rather than a branch.
        //:
        //: `Extra` drives further fragments in the same step, because a
        //: real hand pose is never one fragment: a point extends the
        //: index WHILE curling the others, and a pinch drives the thumb
        //: toward the index. A step with only `MuscleContains` behaves
        //: exactly as it always did.
        private struct SweepStep
        {
            public string Sweep;
            public string MuscleContains;
            public float Value;
            public MuscleDrive[] Extra;
            //: twist-helpers-1: an ANGLE-TARGETED step names achieved
            //: angles, not muscle values; SweepFacts solves each side's
            //: muscle by bisection (AchBisect) and drives the solution.
            public AngleTarget[] Angles;
        }

        //: One achieved-angle target: the muscle SUFFIX to solve per side
        //: ("Forearm Stretch" -> "Left Forearm Stretch"), the AchOutputs key
        //: it must reach, and the target in degrees.
        private struct AngleTarget
        {
            public string Muscle;
            public string Output;
            public double Degrees;
        }

        //: One further (fragment, value) pair inside a step.
        private struct MuscleDrive
        {
            public string Contains;
            public float Value;
        }

        //: THE PROBE HAS NO HAND OF ITS OWN. It used to carry
        //: `FourDigits = {Thumb, Index, Middle, Little}` -- Lord Zyvrax's
        //: paw -- and on the five-digit Lord Z (Replay R1 attempt 8) Unity
        //: mapped both Ring chains that no pose ever drove or read, and the
        //: run said PASS. The digits now come from the anatomy contract, via
        //: the hand plan `factory.motion.handprobe` writes (`-afHandPlan`),
        //: and a run without one refuses. A four-digit anatomy is a
        //: four-digit plan; nothing here assumes either.
        //:
        //: Must equal `factory.motion.handprobe.PROBE_VERSION`.
        private const string ProbeVersion = "2026-09-29.twist-helpers-3";

        [Serializable]
        public class HandPlanDigit
        {
            public string name;
            public string[] slots;
            public bool opposable;
        }

        [Serializable]
        public class HandPlanSide
        {
            public string side;
            public HandPlanDigit[] digits;
        }

        [Serializable]
        public class HandPlanPinch
        {
            public bool enabled;
            public string thumb;
            public string partner;
        }

        [Serializable]
        public class HandPlanAcceptance
        {
            public float pinch_max_penetration_mm;
            //: hand-plan-4: the pinch SELECTION reads acceptance's own
            //: contact and frame thresholds, so the probe cannot pick a
            //: winner by a rule acceptance does not share.
            public float pinch_contact_mm;
            public float pad_to_bone_max_mm;
        }

        [Serializable]
        public class HandPlan
        {
            public string schema;
            public string probe_version;
            public HandPlanSide[] hands;
            public HandPlanPinch pinch;
            public HandPlanAcceptance acceptance;
            //: limb-runtime-1: the plan's limb steps and its limb surface
            //: (slots, helpers, stride); both may be absent in an older plan
            public HandPlanLimbStep[] limb_steps;
            public HandPlanLimb limb;
        }

        private static readonly string[] HumanoidDigits =
            { "Thumb", "Index", "Middle", "Ring", "Little" };

        //: Unity's finger muscles are named per digit -- "Left Index 1
        //: Stretched", "Left Thumb Spread" -- and NOT ONE OF THE 95
        //: CONTAINS THE WORD "Finger". Measured 2026-09-04: the two
        //: hand steps of this sweep named "Finger", matched 0 of 95,
        //: drove nothing, and returned PASS with no warning for the
        //: whole life of the instrument. These fragments are the real
        //: ones, and `MuscleCensus` now refuses to let a fragment that
        //: matches nothing pass silently again. They are EXACT PER SIDE,
        //: so a digit one side lacks is never driven on the other's name.
        private static MuscleDrive[] Digits(HandPlan plan, float value,
                                            Func<string, bool> which)
        {
            var drives = new List<MuscleDrive>();
            foreach (var hand in plan.hands)
            {
                foreach (var digit in hand.digits)
                {
                    if (!which(digit.name)) continue;
                    for (var n = 1; n <= 3; n++)
                    {
                        drives.Add(new MuscleDrive
                        {
                            Contains = hand.side + " " + digit.name + " "
                                       + n + " Stretched",
                            Value = value,
                        });
                    }
                }
            }
            return drives.ToArray();
        }

        private static MuscleDrive[] Concat(params MuscleDrive[][] sets)
        {
            var drives = new List<MuscleDrive>();
            foreach (var set in sets) drives.AddRange(set);
            return drives.ToArray();
        }

        private static bool Planned(HandPlan plan, string digit)
        {
            return plan.hands.Any(h => h.digits.Any(d => d.name == digit));
        }

        private const string ResetBeforeSweep = "unity.rest";
        private const string ResetAfterSweep = "unity.rest.after";

        private static readonly SweepStep[] ArmSteps = new[]
        {
            new SweepStep { Sweep = "unity.rest",
                            MuscleContains = null, Value = 0f },
            new SweepStep { Sweep = "arm.forward",
                            MuscleContains = "Arm Front-Back",
                            Value = 1f },
            new SweepStep { Sweep = "arm.overhead",
                            MuscleContains = "Arm Down-Up",
                            Value = 1f },
            new SweepStep { Sweep = "arm.cross_body",
                            MuscleContains = "Arm Front-Back",
                            Value = -1f },
            new SweepStep { Sweep = "arm.lateral",
                            MuscleContains = "Arm Down-Up",
                            Value = 0f },
            new SweepStep { Sweep = "arm.pronation",
                            MuscleContains = "Forearm Twist",
                            Value = 1f },
            new SweepStep { Sweep = "arm.supination",
                            MuscleContains = "Forearm Twist",
                            Value = -1f },
            new SweepStep { Sweep = "arm.elbow_90",
                            MuscleContains = "Forearm Stretch",
                            Value = -1f },
            new SweepStep { Sweep = "wrist.flex",
                            MuscleContains = "Hand Down-Up",
                            Value = -1f },
            new SweepStep { Sweep = "wrist.extend",
                            MuscleContains = "Hand Down-Up",
                            Value = 1f },
            new SweepStep { Sweep = "wrist.lateral",
                            MuscleContains = "Hand In-Out",
                            Value = 1f },
        };

        //: The sweep for THIS anatomy. Negative Stretched is the curl.
        //: `pinchDrives` is the surface-searched pinch (PinchFacts), or
        //: null when the plan has no pinch pair.
        private static SweepStep[] BuildSweep(HandPlan plan,
                                              MuscleDrive[] pinchDrives)
        {
            var steps = new List<SweepStep>(ArmSteps);
            // THE PLAN'S LIMB STEPS, after the fixed arm table and before the
            // hand: elbow flexion x forearm twist, and the wrist, fist and
            // overhead at the elbow. Their muscle values are the plan's; the
            // angles they reach are MEASURED from the transforms dump.
            steps.AddRange(LimbSweepSteps(plan.limb_steps));
            // twist-helpers-1: the ANGLE-TARGETED steps, each muscle solved
            // against the achieved-angle definitions on both sides.
            // B13 diagnostic: the SAME elbow flexion with Arm Twist at the bind's own (rest) reading and
            // with Arm Twist driven to 0 -- the humanoid's canonical humeral zero. The synthetic harness
            // showed Unity absorbs a bind's off-forward bend plane into Arm Twist, so the flexion PLANE
            // should follow it; these steps measure that on the real rig (both sides).
            foreach (var v in new[] { -0.5f, -0.9f })
            {
                var tag = (v < 0 ? "m" : "p") + Math.Abs(v).ToString("0.0", System.Globalization.CultureInfo.InvariantCulture);
                steps.Add(new SweepStep { Sweep = "diag.elbow_" + tag + "_armtwist_rest",
                                          MuscleContains = "Forearm Stretch", Value = v });
                steps.Add(new SweepStep { Sweep = "diag.elbow_" + tag + "_armtwist_0",
                                          MuscleContains = "Forearm Stretch", Value = v,
                                          Extra = new[] { new MuscleDrive { Contains = "Arm Twist", Value = 0f } } });
            }
            steps.AddRange(AngleSweepSteps());
            steps.Add(new SweepStep { Sweep = "hand.fist",
                MuscleContains = null, Value = -1f,
                Extra = Digits(plan, -1f, d => true) });
            steps.Add(new SweepStep { Sweep = "hand.open",
                MuscleContains = null, Value = 1f,
                Extra = Digits(plan, 1f, d => true) });
            // A point extends ONE digit while the rest curl.
            if (Planned(plan, "Index"))
            {
                steps.Add(new SweepStep { Sweep = "hand.point",
                    MuscleContains = null, Value = 1f,
                    Extra = Concat(Digits(plan, 1f, d => d == "Index"),
                                   Digits(plan, -1f, d => d != "Index")) });
            }
            // THE PINCH IS SEARCHED, NOT ASSUMED. The old step drove the
            // fist's exact Thumb and Index values and differed only in
            // Middle/Little, which cannot move either bone -- so its
            // thumb-index figure was the fist's to the last digit. This
            // step drives the thumb/partner values PinchFacts found to
            // bring the two pads together on the skinned surface.
            if (pinchDrives != null && pinchDrives.Length > 0)
            {
                steps.Add(new SweepStep { Sweep = "hand.pinch",
                    MuscleContains = null, Value = 0f,
                    Extra = pinchDrives });
            }
            // Opposition is a SPREAD at the thumb base, not a curl.
            if (Planned(plan, "Thumb"))
            {
                steps.Add(new SweepStep { Sweep = "hand.opposition",
                    MuscleContains = "Thumb Spread", Value = -1f,
                    Extra = Digits(plan, -0.5f, d => d == "Thumb") });
                steps.Add(new SweepStep { Sweep = "hand.thumb_spread_out",
                    MuscleContains = "Thumb Spread", Value = 1f });
                // THE OTHER DIRECTION, driven alone: the one muscle that
                // could carry a CMC abduction.
                steps.Add(new SweepStep { Sweep = "hand.thumb_spread_in",
                    MuscleContains = "Thumb Spread", Value = -1f });
                // `Thumb 1 Stretched`, the CMC's other muscle, alone.
                steps.Add(new SweepStep { Sweep = "hand.thumb_stretch1_in",
                    MuscleContains = "Thumb 1 Stretched", Value = -1f });
            }
            // EVERY DIGIT ALONE. A digit that is mapped but cannot move, or
            // that only moves because a neighbour drags it, is visible here
            // and nowhere else.
            foreach (var name in HumanoidDigits)
            {
                if (!Planned(plan, name)) continue;
                var only = name;
                steps.Add(new SweepStep { Sweep = "hand.curl." + only,
                    MuscleContains = null, Value = -1f,
                    Extra = Digits(plan, -1f, d => d == only) });
            }
            // twist-helpers-1: THE RESET. The same commanded muscles as
            // `unity.rest`, after every limb and hand step; SweepFacts
            // compares the two (`reset_check`), so a pose that leaves
            // something behind -- a helper that does not return, a bone the
            // handler does not restore -- is measured, not assumed away.
            steps.Add(new SweepStep { Sweep = ResetAfterSweep,
                                      MuscleContains = null, Value = 0f });
            return steps.ToArray();
        }

        private static HandPlan LoadHandPlan(out string path,
                                             out string sha)
        {
            path = Arg("-afHandPlan");
            sha = null;
            if (string.IsNullOrEmpty(path) || !File.Exists(path))
            {
                Errors.Add("no hand plan (-afHandPlan): the probe will not "
                           + "assume a hand; factory.motion.handprobe "
                           + "derives one from the anatomy contract");
                return null;
            }
            var bytes = File.ReadAllBytes(path);
            sha = Sha256Hex(bytes);
            var plan = JsonUtility.FromJson<HandPlan>(
                System.Text.Encoding.UTF8.GetString(bytes));
            if (plan == null || plan.hands == null || plan.hands.Length == 0)
            {
                Errors.Add("the hand plan at " + path + " declares no hands");
                return null;
            }
            if (plan.probe_version != ProbeVersion)
            {
                Errors.Add("the hand plan was written for probe "
                           + plan.probe_version + ", this is "
                           + ProbeVersion);
                return null;
            }
            return plan;
        }

        private static string Sha256Hex(byte[] bytes)
        {
            using (var h = System.Security.Cryptography.SHA256.Create())
            {
                return BitConverter.ToString(h.ComputeHash(bytes))
                    .Replace("-", "").ToLowerInvariant();
            }
        }

        private static string FileSha(string path)
        {
            return File.Exists(path) ? Sha256Hex(File.ReadAllBytes(path))
                                     : null;
        }

        /// <summary>
        /// WHAT THIS RUN READ, by digest: the plan, the prefab, and every
        /// model asset a skinned mesh under the avatar comes from. A motion
        /// report that cannot say which bytes it measured cannot be bound
        /// to a candidate.
        /// </summary>
        private static JsonObj BindingFacts(GameObject root, string planPath,
                                            string planSha)
        {
            // callers that pass a prefab ASSET or an instance of it (PlayProbe instantiates the prefab into an unsaved scene)
            return BindingFacts(root, planPath, planSha,
                                AssetDatabase.GetAssetPath(root));
        }

        private static JsonObj BindingFacts(GameObject root, string planPath,
                                            string planSha, string prefabPath)
        {
            var assets = new List<JsonObj>();
            var seen = new HashSet<string>();
            foreach (var smr in root
                         .GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                if (smr.sharedMesh == null) continue;
                var assetPath = AssetDatabase.GetAssetPath(smr.sharedMesh);
                if (string.IsNullOrEmpty(assetPath) || !seen.Add(assetPath))
                    continue;
                assets.Add(new JsonObj().Set("path", assetPath)
                                        .Set("sha256", FileSha(assetPath)));
            }
            // `root` is a DISPOSABLE copy of the prefab contents, so it has no asset path of its own: the persistent
            // prefab is bound by the path it was loaded from, and its bytes are hashed before the first pose.
            return new JsonObj()
                .Set("hand_plan", new JsonObj().Set("path", planPath)
                                               .Set("sha256", planSha))
                .Set("prefab", new JsonObj().Set("path", prefabPath)
                                            .Set("sha256", FileSha(prefabPath)))
                .SetObjects("model_assets", assets);
        }

        /// <summary>
        /// THE PERSISTENT SOURCE, by digest: the prefab file and every model asset a skinned mesh under the avatar
        /// comes from. Taken before the first pose and again after the disposable copy is gone; any difference is a
        /// failure, because a probe that leaves the project different from what it measured has measured nothing
        /// that can be bound to a candidate. (2026-10-01: a PASS probe left the face-finish prefab changed on disk.)
        /// </summary>
        private static Dictionary<string, string> SourceDigests(
            GameObject root, string prefabPath)
        {
            var digests = new Dictionary<string, string>();
            digests[prefabPath] = FileSha(prefabPath);
            foreach (var smr in root
                         .GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                if (smr.sharedMesh == null) continue;
                var assetPath = AssetDatabase.GetAssetPath(smr.sharedMesh);
                if (string.IsNullOrEmpty(assetPath)) continue;
                if (!digests.ContainsKey(assetPath))
                    digests[assetPath] = FileSha(assetPath);
            }
            return digests;
        }

        private static JsonObj SourceIntegrity(
            Dictionary<string, string> before)
        {
            var rows = new List<JsonObj>();
            var changed = new List<string>();
            foreach (var pair in before)
            {
                var after = FileSha(pair.Key);
                var same = after == pair.Value;
                if (!same) changed.Add(pair.Key);
                rows.Add(new JsonObj().Set("path", pair.Key)
                                      .Set("sha256_before", pair.Value)
                                      .Set("sha256_after", after)
                                      .Set("unchanged", same));
            }
            if (changed.Count > 0)
                Errors.Add("the persistent source asset(s) changed while the "
                           + "probe ran, so this run cannot be bound to the "
                           + "candidate it measured: "
                           + string.Join(", ", changed.ToArray()));
            return new JsonObj()
                .Set("note", "hashes of the persistent prefab and model "
                     + "assets before the first pose and after the "
                     + "disposable copy was unloaded; the host re-hashes "
                     + "them again after Unity exits")
                .Set("unchanged", changed.Count == 0)
                .SetObjects("assets", rows)
                .SetStrings("changed", changed);
        }

        /// <summary>
        /// The probe measures a DISPOSABLE copy of the prefab contents (loaded into an isolated preview scene) and
        /// never the persistent asset: every pose and blend-shape write below lands on the copy, and the copy is
        /// unloaded without saving. Held here so the unload also runs when a probe step throws.
        /// </summary>
        private static GameObject _probeContents;

        private static void DisposeProbeContents()
        {
            var contents = _probeContents;
            _probeContents = null;
            _poseRoot = null;
            _rtRoot = null;
            if (contents == null) return;
            try
            {
                PrefabUtility.UnloadPrefabContents(contents);
            }
            catch (Exception exc)
            {
                // an unloadable copy is a FAILED probe, never a PASS with a warning
                Errors.Add("unloading the disposable prefab copy: "
                           + exc.GetType().Name + ": " + exc.Message);
            }
        }

        /// <summary>
        /// The planned digits against what Unity actually mapped: a
        /// required slot left empty, or a finger slot mapped for a digit
        /// the anatomy does not declare, is recorded for acceptance.
        /// </summary>
        private static JsonObj DigitMappingFacts(Animator animator,
                                                 HandPlan plan)
        {
            var required = new List<string>();
            var requiredUnmapped = new List<string>();
            var unexpected = new List<string>();
            foreach (var hand in plan.hands)
            {
                var planned = new HashSet<string>(
                    hand.digits.Select(d => d.name));
                foreach (var digit in HumanoidDigits)
                {
                    foreach (var joint in new[] { "Proximal", "Intermediate",
                                                  "Distal" })
                    {
                        HumanBodyBones slot;
                        if (!Enum.TryParse<HumanBodyBones>(
                                hand.side + digit + joint, out slot))
                            continue;
                        var mapped = animator != null
                            && animator.GetBoneTransform(slot) != null;
                        if (planned.Contains(digit))
                        {
                            required.Add(slot.ToString());
                            if (!mapped) requiredUnmapped.Add(slot.ToString());
                        }
                        else if (mapped)
                        {
                            unexpected.Add(slot.ToString());
                        }
                    }
                }
            }
            return new JsonObj()
                .SetStrings("required", required)
                .SetStrings("required_unmapped", requiredUnmapped)
                .SetStrings("unexpected_mapped", unexpected);
        }

        /// <summary>
        /// `-executeMethod AvatarFactory.Bridge.MotionProbe`
        /// </summary>
        public static void MotionProbe()
        {
            try
            {
                Errors.Clear();
                Warnings.Clear();
                _testOut = Arg("-afOut");
                _poseRows = null;
                _probeBinding = null;
                _poseRoot = null;
                _rtRows = null;
                _rtRoot = null;

                var report = new JsonObj()
                    .Set("schema", "af-unity-motion/1")
                    .Set("probe_version", ProbeVersion)
                    .Set("generated_utc", UtcNow())
                    .Set("unity_version", Application.unityVersion)
                    .Set("generation", Arg("-afGeneration"));

                string planPath, planSha;
                var plan = LoadHandPlan(out planPath, out planSha);
                // THE PERSISTENT PREFAB IS NEVER POSED. Its path is resolved, its bytes are hashed, and a DISPOSABLE copy of
                // its contents (an isolated preview scene) is what every pose and blend-shape write below lands on.
                var prefabPath = plan == null ? null : ResolveProbePrefabPath();
                Dictionary<string, string> sourceBefore = null;
                GameObject root = null;
                if (plan != null && prefabPath != null)
                {
                    _probeContents = PrefabUtility.LoadPrefabContents(prefabPath);
                    root = _probeContents;
                }
                if (plan != null && root == null)
                {
                    Errors.Add("no avatar root could be resolved, so "
                               + "there is nothing to sweep");
                }
                else if (root != null)
                {
                    var animator = root.GetComponent<Animator>();
                    sourceBefore = SourceDigests(root, prefabPath);
                    report.Set("avatar", root.name);
                    _probeBinding =
                        BindingFacts(root, planPath, planSha, prefabPath);
                    report.Set("binding", _probeBinding);
                    report.Set("humanoid", HumanoidFacts(animator));
                    report.Set("digit_mapping",
                        DigitMappingFacts(animator, plan));
                    report.Set("articulation",
                        ArticulationFacts(root, animator));
                    BeginPoseTransforms(root, plan);
                    BeginRuntimeMesh(root, animator, plan);
                    // limb-runtime-2: BEFORE any other HumanPoseHandler is
                    // constructed, so the scene the matrix starts from is
                    // the one the `rest` rows above recorded
                    report.Set("rest_matrix", RestMatrixFacts(root, animator));
                    MuscleDrive[] pinchDrives;
                    report.Set("pinch", PinchFacts(root, animator, plan,
                                                   out pinchDrives));
                    var steps = BuildSweep(plan, pinchDrives);
                    report.Set("muscles", MuscleCensus(steps));
                    report.Set("thumb_dof",
                        ThumbDofCensus(root, animator));
                    report.Set("thumb_frame",
                        ThumbFrameCensus(root, animator));
                    report.Set("sweep",
                        SweepFacts(root, animator, steps, plan));
                    try
                    {
                        report.Set("pose_transforms", WritePoseTransforms());
                    }
                    catch (Exception exc)
                    {
                        Errors.Add("while writing the pose transforms: "
                                   + exc.GetType().Name + ": " + exc.Message);
                    }
                    try
                    {
                        report.Set("runtime_mesh", WriteRuntimeMesh());
                    }
                    catch (Exception exc)
                    {
                        Errors.Add("while writing the runtime mesh: "
                                   + exc.GetType().Name + ": " + exc.Message);
                    }
                }

                // the disposable copy is gone BEFORE the persistent source is hashed again and before the report is written
                DisposeProbeContents();
                if (sourceBefore != null)
                    report.Set("source_integrity",
                               SourceIntegrity(sourceBefore));
                var ok = Errors.Count == 0;
                report.Set("result", ok ? "PASS" : "FAILED")
                      .SetStrings("errors", Errors)
                      .SetStrings("warnings", Warnings);
                Write(_testOut, report.ToString());
                EditorApplication.Exit(ok ? 0 : 1);
            }
            catch (Exception exc)
            {
                DisposeProbeContents();
                Errors.Add(exc.GetType().FullName + ": " + exc.Message);
                var failed = new JsonObj()
                    .Set("schema", "af-unity-motion/1")
                    .Set("result", "FAILED");
                // the binding computed before the failure is kept when there is one; the HOST guard never depends on it
                if (_probeBinding != null) failed.Set("binding", _probeBinding);
                Write(_testOut, failed
                    .SetStrings("errors", Errors)
                    .ToString());
                EditorApplication.Exit(1);
            }
        }

        private static JsonObj _probeBinding;

        /// <summary>
        /// The prefab ASSET, for the PLAY probe only: it instantiates the asset into an unsaved scene and poses that
        /// instance. The EDIT-mode MotionProbe must never use this (it poses what it is given); it uses
        /// ResolveProbePrefabPath and a disposable copy.
        /// </summary>
        private static GameObject ResolveAvatarRootForProbe()
        {
            var path = ResolveProbePrefabPath();
            return path == null
                ? null : AssetDatabase.LoadAssetAtPath<GameObject>(path);
        }

        /// <summary>
        /// The persistent prefab's asset path, or null. It is a PATH only: the asset itself is never loaded for posing
        /// (loading it with LoadAssetAtPath and posing the returned object is what changed the face-finish prefab).
        /// </summary>
        private static string ResolveProbePrefabPath()
        {
            var manifestPath = Arg("-afManifest");
            if (!string.IsNullOrEmpty(manifestPath)
                && File.Exists(manifestPath))
            {
                var manifest = JsonUtility.FromJson<Manifest>(
                    File.ReadAllText(manifestPath));
                if (manifest != null && manifest.unity != null
                    && !string.IsNullOrEmpty(manifest.unity.prefab)
                    && File.Exists(manifest.unity.prefab))
                    return manifest.unity.prefab;
            }
            return null;
        }

        /// <summary>
        /// WHICH SLOTS UNITY ACTUALLY MAPPED, not which ones were
        /// asked for.
        ///
        /// The two are different questions and the factory has only
        /// ever answered the first. A bone the importer silently
        /// declined to map is a bone the retargeter will not drive,
        /// and nothing downstream would notice: the prefab loads, the
        /// SDK is happy, and the finger does not move.
        ///
        /// The INTENTIONALLY unmapped slots are reported separately
        /// from the accidentally unmapped ones. Lord Zyvrax's six Ring
        /// slots are empty by design and must never read as a defect;
        /// a seventh empty slot nobody declared must never read as
        /// design.
        /// </summary>
        private static JsonObj HumanoidFacts(Animator animator)
        {
            var facts = new JsonObj();
            if (animator == null || animator.avatar == null)
            {
                Errors.Add("no Animator with an Avatar; the "
                           + "retargeter cannot be asked anything");
                return facts.Set("is_human", false);
            }
            facts.Set("is_human", animator.avatar.isHuman)
                 .Set("avatar_valid", animator.avatar.isValid);
            if (!animator.avatar.isHuman)
            {
                Errors.Add("the built Avatar is not humanoid");
                return facts;
            }

            var mapped = new List<JsonObj>();
            var empty = new List<string>();
            foreach (var bone in MeasuredBones)
            {
                var transform = animator.GetBoneTransform(bone);
                if (transform == null)
                {
                    empty.Add(bone.ToString());
                    continue;
                }
                mapped.Add(new JsonObj()
                    .Set("slot", bone.ToString())
                    .Set("bone", transform.name)
                    .Set("path", PathOf(animator.transform, transform)));
            }
            facts.SetObjects("mapped", mapped)
                 .Set("mapped_count", mapped.Count)
                 .SetStrings("empty_slots", empty)
                 .Set("empty_count", empty.Count);

            var declared = DeclaredUnmapped();
            facts.SetStrings("declared_unmapped", declared);
            var undeclared = empty.Where(
                slot => !declared.Contains(slot)).ToList();
            facts.SetStrings("empty_but_not_declared", undeclared);
            facts.Set("undeclared_empty_count", undeclared.Count);
            facts.Set("note",
                "an empty slot is a slot the retargeter will not "
                + "drive. Declared-empty is design; undeclared-empty "
                + "is a bone the importer silently declined to map, "
                + "and nothing downstream would notice.");
            return facts;
        }

        private static List<string> DeclaredUnmapped()
        {
            var manifestPath = Arg("-afManifest");
            var declared = new List<string>();
            if (string.IsNullOrEmpty(manifestPath)
                || !File.Exists(manifestPath))
            {
                return declared;
            }
            var manifest = JsonUtility.FromJson<Manifest>(
                File.ReadAllText(manifestPath));
            if (manifest != null && manifest.rig != null
                && manifest.rig.unmapped_bones != null)
            {
                declared.AddRange(manifest.rig.unmapped_bones);
            }
            return declared;
        }

        private static string PathOf(Transform root, Transform node)
        {
            var parts = new List<string>();
            var walk = node;
            while (walk != null && walk != root)
            {
                parts.Add(walk.name);
                walk = walk.parent;
            }
            parts.Reverse();
            return string.Join("/", parts);
        }

        /// <summary>
        /// The articulation-relevant description, as UNITY holds it.
        ///
        /// This is the Unity half of `factory.motion.fingerprint`.
        /// BONE ORDER IS PART OF IT and is recorded in hierarchy
        /// order, unsorted: Unity's retargeter reads a skeleton array,
        /// and two rigs with the same bones in a different order are
        /// not the same rig to it. A name-based comparison cannot see
        /// that, which is exactly why it is recorded here.
        /// </summary>
        private static JsonObj ArticulationFacts(GameObject root,
                                                 Animator animator)
        {
            var facts = new JsonObj();
            var transforms = root
                .GetComponentsInChildren<Transform>(true);
            var paths = new List<string>();
            var rest = new JsonObj();
            foreach (var node in transforms)
            {
                if (node == root.transform) continue;
                var path = PathOf(root.transform, node);
                paths.Add(path);
                // Local TRS, quantised the same way the source side
                // quantises: finer than any headset resolves and
                // coarser than float32 noise, so a re-export that
                // changed nothing cannot move the comparison.
                rest.Set(path, string.Join(",", new[]
                {
                    Q(node.localPosition.x), Q(node.localPosition.y),
                    Q(node.localPosition.z),
                    Q(node.localRotation.x), Q(node.localRotation.y),
                    Q(node.localRotation.z), Q(node.localRotation.w),
                    Q(node.localScale.x), Q(node.localScale.y),
                    Q(node.localScale.z),
                }));
            }
            facts.SetStrings("bone_paths_in_order", paths)
                 .Set("bone_count", paths.Count)
                 .Set("rest_local_trs", rest);

            var skinned = root
                .GetComponentsInChildren<SkinnedMeshRenderer>(true);
            var bindposes = new JsonObj();
            foreach (var renderer in skinned)
            {
                if (renderer.sharedMesh == null) continue;
                var poses = renderer.sharedMesh.bindposes;
                var bones = renderer.bones;
                for (var i = 0; i < poses.Length && i < bones.Length; i++)
                {
                    if (bones[i] == null) continue;
                    bindposes.Set(
                        renderer.name + "/" + bones[i].name,
                        MatrixText(poses[i]));
                }
            }
            facts.Set("bindposes", bindposes);
            facts.Set("quantum", "1e-6");
            facts.Set("note",
                "bone_paths_in_order is UNSORTED on purpose: order is "
                + "part of the rig's identity to the retargeter, and a "
                + "name-based comparison cannot see it.");
            return facts;
        }

        private static string Q(float value)
        {
            return ((float)(Math.Round(value / 1e-6) * 1e-6))
                .ToString("R");
        }

        private static string MatrixText(Matrix4x4 m)
        {
            var parts = new string[16];
            for (var i = 0; i < 16; i++) parts[i] = Q(m[i]);
            return string.Join(",", parts);
        }

        /// <summary>
        /// WHICH MUSCLES EACH SWEEP STEP ACTUALLY SELECTED.
        ///
        /// A step names a substring and drives every muscle whose
        /// `HumanTrait.MuscleName` contains it. Nothing checked that
        /// the substring matched ANYTHING, so a step that selected an
        /// empty set drove nothing, moved nothing, and reported PASS
        /// with no warning -- the whole hand half of this probe did
        /// exactly that, measured on 2026-09-04.
        ///
        /// This census is the evidence, not the inference: it names
        /// Unity's own muscle list and how many each step matched, so
        /// "the sweep saw nothing" is a number rather than a theory.
        /// </summary>
        /// <summary>
        /// WHAT THE RETARGETER CAN ACTUALLY CARRY AT THE THUMB.
        ///
        /// `z20-humanoid-dof-feasibility` established from source that a
        /// thumb has four muscles and none of them is a roll, and named
        /// what it could not settle without an editor. This is that run,
        /// and every item is read from Unity rather than inferred:
        ///
        ///   1. the bone-to-muscle grouping, via MuscleFromBone and its
        ///      inverse, turning an INFERRED (2,1,1) into a measurement;
        ///   2. the SIZE of the degrees of freedom, via
        ///      GetMuscleDefaultMin/Max -- the number the fixture lane
        ///      cannot obtain any other way, because every bone ships
        ///      useDefaultValues = true so the range is Unity own;
        ///   4. the projection, measured directly: set a known 3-axis
        ///      rotation, round-trip it through Get/SetHumanPose, and
        ///      read back what survived. That turns a REASONED failure
        ///      mode into a measured one.
        ///
        /// Item 3, the one-sided spread, is a sweep step and lives in
        /// the table above as `hand.thumb_spread_in`.
        ///
        /// Read-only with respect to the project: every transform is
        /// restored in a finally block and nothing is saved.
        /// </summary>
        private static JsonObj ThumbDofCensus(GameObject root,
                                              Animator animator)
        {
            var facts = new JsonObj();
            if (animator == null || animator.avatar == null
                || !animator.avatar.isHuman)
            {
                return facts.Set("checked", false)
                            .Set("reason", "no humanoid Avatar");
            }

            var names = HumanTrait.MuscleName;
            var bones = new[]
            {
                HumanBodyBones.LeftThumbProximal,
                HumanBodyBones.LeftThumbIntermediate,
                HumanBodyBones.LeftThumbDistal,
                HumanBodyBones.RightThumbProximal,
                HumanBodyBones.RightThumbIntermediate,
                HumanBodyBones.RightThumbDistal,
            };

            var rows = new List<JsonObj>();
            foreach (var bone in bones)
            {
                var row = new JsonObj().Set("bone", bone.ToString());
                var idx = new List<string>();
                var driven = 0;
                for (var d = 0; d < 3; d++)
                {
                    var m = HumanTrait.MuscleFromBone((int)bone, d);
                    idx.Add(m.ToString());
                    if (m < 0) continue;
                    driven++;
                    var back = HumanTrait.BoneFromMuscle(m);
                    row.Set("dof" + d + "_muscle", m)
                       .Set("dof" + d + "_name",
                            m < names.Length ? names[m] : "?")
                       .Set("dof" + d + "_min",
                            HumanTrait.GetMuscleDefaultMin(m))
                       .Set("dof" + d + "_max",
                            HumanTrait.GetMuscleDefaultMax(m))
                       .Set("dof" + d + "_inverse_bone", back)
                       .Set("dof" + d + "_inverse_agrees",
                            back == (int)bone);
                }
                row.Set("driven_dof_count", driven);
                row.SetStrings("muscle_index_by_dof", idx);
                rows.Add(row);
            }
            facts.SetObjects("bones", rows);
            facts.Set("projection", ThumbProjection(root, animator));
            facts.Set("checked", true);
            return facts;
        }

        /// <summary>
        /// Set a known three-axis rotation on the thumb metacarpal, put
        /// it through the humanoid pose round trip, and read back what
        /// survived. The residual IS the dropped-and-clamped component,
        /// measured rather than reasoned.
        /// </summary>
        private static JsonObj ThumbProjection(GameObject root,
                                               Animator animator)
        {
            var facts = new JsonObj();
            var bone = animator.GetBoneTransform(
                HumanBodyBones.LeftThumbProximal);
            if (bone == null)
            {
                return facts.Set("measured", false)
                            .Set("reason",
                                 "no LeftThumbProximal transform");
            }

            var all = root.GetComponentsInChildren<Transform>(true);
            var savedPos = new List<Vector3>();
            var savedRot = new List<Quaternion>();
            foreach (var node in all)
            {
                savedPos.Add(node.localPosition);
                savedRot.Add(node.localRotation);
            }

            HumanPoseHandler handler = null;
            try
            {
                handler = new HumanPoseHandler(animator.avatar,
                                               root.transform);
                var rest = bone.localRotation;

                // Deliberately three-axis: 20 degrees about each local
                // axis, so a retargeter that keeps only two of them
                // leaves a residual this can see.
                var applied = Quaternion.Euler(20f, 20f, 20f);
                bone.localRotation = rest * applied;
                var wanted = bone.localRotation;

                var pose = new HumanPose();
                handler.GetHumanPose(ref pose);
                handler.SetHumanPose(ref pose);
                var got = bone.localRotation;

                facts.Set("measured", true)
                     .Set("applied_local_euler", "20,20,20")
                     .Set("wanted_local", QuatText(wanted))
                     .Set("recovered_local", QuatText(got))
                     .Set("residual_deg",
                          RoundF(Quaternion.Angle(wanted, got), 6))
                     .Set("moved_from_rest_deg",
                          RoundF(Quaternion.Angle(rest, got), 6))
                     .Set("commanded_from_rest_deg",
                          RoundF(Quaternion.Angle(rest, wanted), 6))
                     .Set("note",
                          "residual_deg is what the humanoid round trip "
                          + "DID NOT carry. Near zero means the rotation "
                          + "survived; a large value is the dropped and "
                          + "clamped component.");
            }
            catch (Exception exc)
            {
                facts.Set("measured", false)
                     .Set("reason",
                          exc.GetType().Name + ": " + exc.Message);
            }
            finally
            {
                if (handler != null) handler.Dispose();
                for (var i = 0; i < all.Length; i++)
                {
                    all[i].localPosition = savedPos[i];
                    all[i].localRotation = savedRot[i];
                }
            }
            return facts;
        }

        /// <summary>
        /// Plan item 1 from `docs/r14/ZYVRAX-HUMANLIMIT-AUTHORING.md`:
        /// the muscle FRAME and the SIGN, read-only, authoring nothing.
        ///
        /// It must run before any limit is authored. Section 4 of that
        /// report computes authored values for a decomposition it has
        /// only inferred -- if the palm normal turns out not to lie in
        /// the CMC 2-plane at all, those values describe a rotation the
        /// rig cannot make, and the rest of the plan changes shape.
        ///
        /// TWO INDEPENDENT ROUTES, deliberately, and they check each
        /// other:
        ///
        ///   * the REFLECTION route (1b/1c/1e) reads Unity's internal
        ///     GetPreRotation / GetLimitSign / GetAxisLength. It is
        ///     cheap and complete, and it assumes a frame convention.
        ///   * the MODEL-FREE route drives one muscle to a small value
        ///     -- far inside every limit, so no clamp can engage -- and
        ///     takes the axis of the delta quaternion. That axis IS the
        ///     muscle axis, with no convention assumed.
        ///
        /// Agreement between them validates the reflection route for
        /// future use. DISAGREEMENT IS THE FINDING, and this method
        /// reports both rather than preferring one.
        ///
        /// Axes are emitted in WORLD space and in the Hand bone's
        /// frame. They are deliberately NOT emitted in the palm frame:
        /// the palm frame is Python's (factory.motion.hand.palm_frame,
        /// which flips S and N together per side), and a second
        /// implementation here is exactly how a component-wise mirror
        /// would get in.
        ///
        /// Read-only with respect to the project: every transform is
        /// restored in a finally block and nothing is saved.
        /// </summary>
        private static JsonObj ThumbFrameCensus(GameObject root,
                                                Animator animator)
        {
            var facts = new JsonObj();
            if (animator == null || animator.avatar == null
                || !animator.avatar.isHuman)
            {
                return facts.Set("checked", false)
                            .Set("reason", "no humanoid Avatar");
            }

            var avatar = animator.avatar;
            var type = avatar.GetType();
            const BindingFlags FLAGS = BindingFlags.Instance
                                     | BindingFlags.Public
                                     | BindingFlags.NonPublic;

            var preRotation = type.GetMethod("GetPreRotation", FLAGS);
            var postRotation = type.GetMethod("GetPostRotation", FLAGS);
            var limitSign = type.GetMethod("GetLimitSign", FLAGS);
            var axisLength = type.GetMethod("GetAxisLength", FLAGS);

            facts.Set("reflection", new JsonObj()
                .Set("GetPreRotation", preRotation != null)
                .Set("GetPostRotation", postRotation != null)
                .Set("GetLimitSign", limitSign != null)
                .Set("GetAxisLength", axisLength != null)
                .Set("note",
                     "false means this Unity does not expose the "
                     + "accessor under that name. A missing accessor is "
                     + "UNMEASURED. Nothing is inferred from absence, "
                     + "and the model-free route below does not depend "
                     + "on any of them."));

            var bones = new[]
            {
                HumanBodyBones.LeftThumbProximal,
                HumanBodyBones.LeftThumbIntermediate,
                HumanBodyBones.LeftThumbDistal,
                HumanBodyBones.RightThumbProximal,
                HumanBodyBones.RightThumbIntermediate,
                HumanBodyBones.RightThumbDistal,
            };

            var rows = new List<JsonObj>();
            foreach (var bone in bones)
            {
                var row = new JsonObj().Set("bone", bone.ToString());
                var id = new object[] { (int)bone };
                AddQuat(row, "pre_rotation", preRotation, avatar, id);
                AddQuat(row, "post_rotation", postRotation, avatar, id);
                AddVec3(row, "limit_sign", limitSign, avatar, id);
                AddFloat(row, "axis_length", axisLength, avatar, id);

                // 1d: dof0 is the roll slot. -1 confirms there is no
                // roll muscle, which is what makes a roll-carried
                // opposition undrivable.
                row.Set("dof0_muscle",
                        HumanTrait.MuscleFromBone((int)bone, 0));
                rows.Add(row);
            }
            facts.SetObjects("bones", rows);
            facts.Set("model_free",
                      MuscleAxisProbe(root, animator, bones));
            facts.Set("palm_inputs", PalmFrameInputs(animator));
            facts.Set("cmc_reach", CmcReachSweep(root, animator));
            facts.Set("checked", true);
            return facts;
        }

        /// <summary>
        /// The CMC's reachable set, SAMPLED rather than modelled.
        ///
        /// Drives `Thumb Spread` and `Thumb 1 Stretched` over a grid and
        /// records what the metacarpal actually did. Each row is the
        /// rotation of `{side}ThumbProximal` relative to the rest pose,
        /// as an axis and an angle in world space.
        ///
        /// WHY SAMPLED. The two muscle axes span a plane, and an
        /// axis-in-plane test on a desired rotation looks like the right
        /// question. It is not: composing two LARGE rotations about
        /// fixed axes gives a net axis outside their span, so that test
        /// rejects configurations Unity can really execute. The
        /// reachable set is a 2-manifold in SO(3) and this samples it.
        ///
        /// Muscle values are grid points in [-1, 1]. A muscle unit maps
        /// linearly onto whichever limit applies on that side, so the
        /// same sample answers the authored-range question too: widening
        /// a limit scales the degrees a unit buys.
        /// </summary>
        private static JsonObj CmcReachSweep(GameObject root,
                                             Animator animator)
        {
            var facts = new JsonObj();
            var all = root.GetComponentsInChildren<Transform>(true);
            var savedPos = new List<Vector3>();
            var savedRot = new List<Quaternion>();
            foreach (var node in all)
            {
                savedPos.Add(node.localPosition);
                savedRot.Add(node.localRotation);
            }

            HumanPoseHandler handler = null;
            try
            {
                handler = new HumanPoseHandler(animator.avatar,
                                               root.transform);
                var sides = new List<JsonObj>();

                foreach (var side in new[] { "Left", "Right" })
                {
                    var bone = animator.GetBoneTransform(
                        side == "Left"
                            ? HumanBodyBones.LeftThumbProximal
                            : HumanBodyBones.RightThumbProximal);
                    if (bone == null) continue;

                    var spread = MuscleNamed(side + " Thumb Spread");
                    var stretch1 = MuscleNamed(side + " Thumb 1 Stretched");
                    if (spread < 0 || stretch1 < 0) continue;

                    // Rest, taken through the pose round trip so the
                    // baseline is in pose space like every sample.
                    var pose = new HumanPose();
                    handler.GetHumanPose(ref pose);
                    var restSpread = pose.muscles[spread];
                    var restStretch1 = pose.muscles[stretch1];
                    handler.SetHumanPose(ref pose);
                    var w0 = bone.rotation;

                    var rows = new List<JsonObj>();
                    for (var i = 0; i <= 8; i++)
                    {
                        var a = -1f + i * 0.25f;
                        for (var j = 0; j <= 8; j++)
                        {
                            var b = -1f + j * 0.25f;
                            var q = new HumanPose();
                            handler.GetHumanPose(ref q);
                            q.muscles[spread] = a;
                            q.muscles[stretch1] = b;
                            handler.SetHumanPose(ref q);

                            var delta = bone.rotation
                                        * Quaternion.Inverse(w0);
                            float angle;
                            Vector3 axis;
                            delta.ToAngleAxis(out angle, out axis);
                            if (angle > 180f)
                            {
                                angle = 360f - angle;
                                axis = -axis;
                            }
                            if (axis.sqrMagnitude > 1e-12f)
                                axis = axis.normalized;
                            else axis = Vector3.zero;

                            rows.Add(new JsonObj()
                                .Set("spread", RoundF(a, 4))
                                .Set("stretch1", RoundF(b, 4))
                                .Set("angle_deg", RoundF(angle, 6))
                                .SetRaw("axis_world", Vec3Json(axis)));

                            handler.SetHumanPose(ref pose);
                        }
                    }

                    sides.Add(new JsonObj()
                        .Set("side", side)
                        .Set("rest_spread", RoundF(restSpread, 6))
                        .Set("rest_stretch1", RoundF(restStretch1, 6))
                        .Set("grid", "muscle value -1..1 step 0.25")
                        .SetObjects("samples", rows));
                }

                facts.SetObjects("sides", sides)
                     .Set("measured", true)
                     .Set("relative_to",
                          "the rest pose, after one Get/Set round trip")
                     .Set("why_sampled",
                          "the reachable set is a 2-manifold in SO(3); "
                          + "an axis-in-plane test is valid only for "
                          + "infinitesimal rotations and would reject "
                          + "configurations Unity can execute");
            }
            catch (Exception exc)
            {
                facts.Set("measured", false)
                     .Set("reason",
                          exc.GetType().Name + ": " + exc.Message);
            }
            finally
            {
                if (handler != null) handler.Dispose();
                for (var i = 0; i < all.Length; i++)
                {
                    all[i].localPosition = savedPos[i];
                    all[i].localRotation = savedRot[i];
                }
            }
            return facts;
        }

        private static int MuscleNamed(string name)
        {
            var names = HumanTrait.MuscleName;
            for (var i = 0; i < names.Length; i++)
            {
                if (names[i] == name) return i;
            }
            return -1;
        }

        /// <summary>
        /// The four bones `factory.motion.hand.palm_frame` consumes, in
        /// Unity WORLD metres, per side.
        ///
        /// This does not compute a palm frame. It emits the inputs, so
        /// that the one existing implementation can be called on Unity
        /// data exactly as it is called on Blender data. That keeps a
        /// single source of truth for a frame whose S and N flip
        /// together per side -- and a second implementation here is
        /// precisely how a component-wise mirror would get in.
        ///
        /// `direction` is head-to-child, matching the Blender side's
        /// meaning of a bone direction. Positions are world, so the
        /// avatar root transform, the FBX axis conversion and the
        /// import orientation are all already baked in and none of them
        /// has to be modelled.
        /// </summary>
        private static JsonObj PalmFrameInputs(Animator animator)
        {
            var facts = new JsonObj();
            var sides = new List<JsonObj>();

            foreach (var side in new[] { "Left", "Right" })
            {
                var row = new JsonObj().Set("side", side);
                var bones = new List<JsonObj>();
                var ok = true;

                // The wrist. palm_frame needs its head only.
                var hand = animator.GetBoneTransform(
                    side == "Left" ? HumanBodyBones.LeftHand
                                   : HumanBodyBones.RightHand);
                if (hand == null) ok = false;
                else bones.Add(new JsonObj()
                    .Set("name", "Hand")
                    .SetRaw("head", Vec3Json(hand.position)));

                foreach (var finger in new[] { "Index", "Middle",
                                               "Little" })
                {
                    var prox = FindBone(animator, side, finger,
                                        "Proximal");
                    var inter = FindBone(animator, side, finger,
                                         "Intermediate");
                    if (prox == null || inter == null)
                    {
                        ok = false;
                        continue;
                    }
                    bones.Add(new JsonObj()
                        .Set("name", finger + "Proximal")
                        .SetRaw("head", Vec3Json(prox.position))
                        .SetRaw("direction",
                                Vec3Json(inter.position
                                         - prox.position)));
                }

                row.SetObjects("bones", bones)
                   .Set("complete", ok)
                   .Set("units", "metres, Unity world space");
                if (!ok)
                {
                    row.Set("note",
                            "INCOMPLETE: a bone this frame needs is "
                            + "unmapped. palm_frame must not be called "
                            + "on a partial set.");
                }
                sides.Add(row);
            }

            facts.Set("thumb_chain", ThumbChain(animator));
            return facts.SetObjects("sides", sides)
                .Set("consumed_by", "factory.motion.hand.palm_frame")
                .Set("why",
                     "emitted as INPUTS rather than as a computed "
                     + "frame, so that Unity and Blender data go "
                     + "through one implementation");
        }

        /// <summary>
        /// The thumb chain's world positions, so the CMC swing plane can
        /// be checked against the metacarpal it belongs to.
        ///
        /// The measured reachable set is planar to 0.002 degrees, which
        /// is the signature of a SWING joint -- its axis is constrained
        /// to a plane, and if that plane is perpendicular to the bone,
        /// the rule generalises beyond this rig instead of being one
        /// avatar's coincidence.
        /// </summary>
        private static JsonObj ThumbChain(Animator animator)
        {
            var facts = new JsonObj();
            var rows = new List<JsonObj>();
            foreach (var side in new[] { "Left", "Right" })
            {
                foreach (var seg in new[] { "Proximal", "Intermediate",
                                            "Distal" })
                {
                    HumanBodyBones bone;
                    if (!Enum.TryParse<HumanBodyBones>(
                            side + "Thumb" + seg, out bone)) continue;
                    var x = animator.GetBoneTransform(bone);
                    if (x == null) continue;
                    var row = new JsonObj()
                        .Set("bone", side + "Thumb" + seg)
                        .SetRaw("head", Vec3Json(x.position));
                    if (x.childCount > 0)
                    {
                        row.SetRaw("child",
                                   Vec3Json(x.GetChild(0).position));
                    }
                    rows.Add(row);
                }
            }
            return facts.SetObjects("bones", rows)
                .Set("units", "metres, Unity world space");
        }

        private static Transform FindBone(Animator animator, string side,
                                          string finger, string segment)
        {
            HumanBodyBones bone;
            if (!Enum.TryParse<HumanBodyBones>(
                    side + finger + segment, out bone))
            {
                return null;
            }
            return animator.GetBoneTransform(bone);
        }

        /// <summary>
        /// Drive each thumb muscle to a SMALL value and take the axis of
        /// the resulting rotation. Small twice over: 0.05 and 0.10, so
        /// that a clamp -- which would break linearity -- is visible as
        /// such rather than silently biasing the axis.
        ///
        /// The baseline is taken AFTER a Get/Set round trip of the
        /// unmodified pose. Without that, the difference would include
        /// the gap between the scene transforms and the humanoid pose
        /// they resolve to, and would be attributed to the muscle.
        /// </summary>
        private static JsonObj MuscleAxisProbe(GameObject root,
                                               Animator animator,
                                               HumanBodyBones[] bones)
        {
            var facts = new JsonObj();
            var all = root.GetComponentsInChildren<Transform>(true);
            var savedPos = new List<Vector3>();
            var savedRot = new List<Quaternion>();
            foreach (var node in all)
            {
                savedPos.Add(node.localPosition);
                savedRot.Add(node.localRotation);
            }

            HumanPoseHandler handler = null;
            try
            {
                handler = new HumanPoseHandler(animator.avatar,
                                               root.transform);
                var names = HumanTrait.MuscleName;
                var rows = new List<JsonObj>();

                foreach (var bone in bones)
                {
                    var xform = animator.GetBoneTransform(bone);
                    if (xform == null) continue;
                    var hand = animator.GetBoneTransform(
                        bone.ToString().StartsWith("Left")
                            ? HumanBodyBones.LeftHand
                            : HumanBodyBones.RightHand);

                    for (var d = 0; d < 3; d++)
                    {
                        var m = HumanTrait.MuscleFromBone((int)bone, d);
                        if (m < 0) continue;

                        var row = new JsonObj()
                            .Set("bone", bone.ToString())
                            .Set("dof", d)
                            .Set("muscle", m)
                            .Set("muscle_name",
                                 m < names.Length ? names[m] : "?");

                        // Baseline in POSE SPACE, not scene space.
                        var pose = new HumanPose();
                        handler.GetHumanPose(ref pose);
                        var baseline = pose.muscles[m];
                        handler.SetHumanPose(ref pose);
                        var w0 = xform.rotation;

                        float ang05, ang10, angNeg;
                        Vector3 axis05, axis10, axisNeg;
                        var a05 = DriveOne(handler, m, baseline + 0.05f,
                                           xform, hand, w0,
                                           out ang05, out axis05);
                        var a10 = DriveOne(handler, m, baseline + 0.10f,
                                           xform, hand, w0,
                                           out ang10, out axis10);
                        var neg = DriveOne(handler, m, baseline - 0.05f,
                                           xform, hand, w0,
                                           out angNeg, out axisNeg);

                        row.Set("baseline_muscle_value",
                                RoundF(baseline, 6))
                           .Set("at_plus_005", a05)
                           .Set("at_plus_010", a10)
                           .Set("at_minus_005", neg);

                        row.Set("angle_ratio_10_over_05",
                                ang05 > 1e-6f
                                    ? RoundF(ang10 / ang05, 6) : 0f)
                           .Set("linear_note",
                                "a ratio near 2.0 means no clamp "
                                + "engaged and the axis is well "
                                + "defined; a ratio below 2 means "
                                + "something limited the larger drive");

                        // And the negative direction must be the SAME
                        // axis reversed. Anything else is not a hinge.
                        row.Set("negative_dot_positive",
                                RoundF(Vector3.Dot(axis05, axisNeg), 6))
                           .Set("negative_note",
                                "a hinge gives about -1.0 here: the "
                                + "same axis, traversed backwards");

                        // Restore before the next muscle.
                        handler.SetHumanPose(ref pose);
                        rows.Add(row);
                    }
                }
                facts.SetObjects("muscles", rows);
                facts.Set("measured", true)
                     .Set("frames",
                          "axis_world is in world space; axis_hand is "
                          + "the same axis expressed in the Hand bone's "
                          + "frame. Neither is a palm frame: that "
                          + "transform is Python's, per side, and is "
                          + "deliberately not duplicated here.");
            }
            catch (Exception exc)
            {
                facts.Set("measured", false)
                     .Set("reason",
                          exc.GetType().Name + ": " + exc.Message);
            }
            finally
            {
                if (handler != null) handler.Dispose();
                for (var i = 0; i < all.Length; i++)
                {
                    all[i].localPosition = savedPos[i];
                    all[i].localRotation = savedRot[i];
                }
            }
            return facts;
        }

        // DriveOne returns JSON, but the caller also needs the raw axis
        // and angle for its linearity and reversal checks. They come
        // back as out-parameters rather than by re-parsing the JSON
        // just built, which would be a second source of truth.
        private static JsonObj DriveOne(HumanPoseHandler handler,
                                        int muscle, float value,
                                        Transform bone, Transform hand,
                                        Quaternion w0,
                                        out float angleOut,
                                        out Vector3 axisOut)
        {
            var pose = new HumanPose();
            handler.GetHumanPose(ref pose);
            pose.muscles[muscle] = value;
            handler.SetHumanPose(ref pose);

            var w1 = bone.rotation;
            var delta = w1 * Quaternion.Inverse(w0);
            float angle;
            Vector3 axis;
            delta.ToAngleAxis(out angle, out axis);
            // ToAngleAxis returns [0,360); fold so the axis sign is the
            // rotation's own and not an artefact of the wrap.
            if (angle > 180f) { angle = 360f - angle; axis = -axis; }
            if (axis.sqrMagnitude > 1e-12f) axis = axis.normalized;
            else axis = Vector3.zero;

            var inHand = hand != null
                ? Quaternion.Inverse(hand.rotation) * axis
                : Vector3.zero;

            angleOut = angle;
            axisOut = axis;

            return new JsonObj()
                .Set("commanded_muscle_value", RoundF(value, 6))
                .Set("angle_deg", RoundF(angle, 6))
                .SetRaw("axis_world", Vec3Json(axis))
                .SetRaw("axis_hand", Vec3Json(inHand))
                .Set("hand_frame_available", hand != null);
        }

        private static string Vec3Json(Vector3 v)
        {
            return "[" + Q(RoundF(v.x, 8)) + "," + Q(RoundF(v.y, 8))
                   + "," + Q(RoundF(v.z, 8)) + "]";
        }

        private static void AddQuat(JsonObj row, string key,
                                    MethodInfo method, object target,
                                    object[] args)
        {
            if (method == null)
            {
                row.Set(key, "UNMEASURED: accessor absent");
                return;
            }
            try
            {
                var q = (Quaternion)method.Invoke(target, args);
                row.Set(key, QuatText(q));
            }
            catch (Exception exc)
            {
                row.Set(key, "UNMEASURED: " + exc.GetType().Name);
            }
        }

        private static void AddVec3(JsonObj row, string key,
                                    MethodInfo method, object target,
                                    object[] args)
        {
            if (method == null)
            {
                row.Set(key, "UNMEASURED: accessor absent");
                return;
            }
            try
            {
                var v = (Vector3)method.Invoke(target, args);
                row.SetRaw(key, Vec3Json(v));
            }
            catch (Exception exc)
            {
                row.Set(key, "UNMEASURED: " + exc.GetType().Name);
            }
        }

        private static void AddFloat(JsonObj row, string key,
                                     MethodInfo method, object target,
                                     object[] args)
        {
            if (method == null)
            {
                row.Set(key, "UNMEASURED: accessor absent");
                return;
            }
            try
            {
                var f = Convert.ToSingle(method.Invoke(target, args));
                row.Set(key, RoundF(f, 6));
            }
            catch (Exception exc)
            {
                row.Set(key, "UNMEASURED: " + exc.GetType().Name);
            }
        }

        private static string QuatText(Quaternion q)
        {
            return Q(q.x) + "," + Q(q.y) + "," + Q(q.z) + "," + Q(q.w);
        }

        /// <summary>
        /// A PINCH, MEASURED ON THE SKIN -- and the measurement validated.
        ///
        /// The old `thumb_index_tip_*_m` is the distance between two Distal
        /// bone HEADS; it touches no mesh and depends only on the Thumb and
        /// Index muscles, which is why a "pinch" that drove the fist's values
        /// read exactly the fist's figure.
        ///
        /// Per side:
        ///   * the thumb pad is the skinned vertices whose dominant weight is
        ///     the thumb Distal bone; the partner pad is the triangles wholly
        ///     dominated by the partner Distal bone. Skinning is computed in
        ///     world space from bones and bindposes (BakeMesh was wrong by
        ///     ~100x both ways on this rig);
        ///   * CONTROLS on the real partner triangles, at the rest pose: points
        ///     placed a known distance OUTSIDE and INSIDE each sampled triangle
        ///     must read back as that separation and that penetration. A run
        ///     whose controls fail reports its gaps as UNVALIDATED;
        ///   * EIGHT INDEPENDENT CONTROLS -- thumb Spread, thumb 1/2/3, partner
        ///     Spread, partner 1/2/3 -- inside Unity's own ranges: a
        ///     deterministic 800-pose sample, then coordinate descent from the
        ///     six best DISTINCT starts;
        ///   * EVERY refined start is re-posed and cross-checked on the WHOLE
        ///     chains: every thumb-dominated vertex against every
        ///     partner-dominated triangle, and the count of edges of either
        ///     chain passing through a triangle of the other (a real
        ///     intersection test). hand-plan-4: the winner is no longer the
        ///     smallest gap. Among starts that ACHIEVE CONTACT (gap within the
        ///     plan's pinch_contact_mm) and pass the FRAME CHECK, the winner
        ///     is the lexicographic minimum of (edge_triangle_crossings,
        ///     penetration_mm, gap_mm) -- `RankPinchStarts`; the rule and the
        ///     ranked list are reported, and `best` carries its own check;
        ///   * every refined start's bone transforms go to the pose-transforms
        ///     file (`RecordPoseTransforms`) for Blender replay;
        ///   * the chosen pose's skinned hand (positions, triangles, region
        ///     labels, the closest pair) is written beside the report
        ///     (`<report>-pinch-poses.json`) so it can be SHOWN, not described.
        ///
        /// Read-only: every transform is restored in a finally block.
        /// </summary>
        private static JsonObj PinchFacts(GameObject root, Animator animator,
                                          HandPlan plan,
                                          out MuscleDrive[] best)
        {
            best = null;
            var facts = new JsonObj();
            if (plan.pinch == null || !plan.pinch.enabled)
            {
                return facts.Set("measured", false)
                            .Set("reason", "the plan declares no pinch pair");
            }
            if (animator == null || animator.avatar == null
                || !animator.avatar.isHuman)
            {
                return facts.Set("measured", false)
                            .Set("reason", "no humanoid Avatar");
            }
            var maxPen = plan.acceptance != null
                ? plan.acceptance.pinch_max_penetration_mm : 2f;
            // The SELECTION thresholds are acceptance's own, read from the
            // plan and never defaulted: a plan without them is refused.
            var contactMm = plan.acceptance != null ? plan.acceptance.pinch_contact_mm : 0f;
            var frameMax = plan.acceptance != null ? plan.acceptance.pad_to_bone_max_mm : 0f;
            if (!(contactMm > 0f) || !(frameMax > 0f))
            {
                return facts.Set("measured", false)
                            .Set("reason", "the hand plan carries no acceptance.pinch_contact_mm / "
                                 + "pad_to_bone_max_mm, so no pinch start can be selected by the "
                                 + "rule acceptance applies");
            }

            var all = root.GetComponentsInChildren<Transform>(true);
            var savedPos = all.Select(n => n.localPosition).ToArray();
            var savedRot = all.Select(n => n.localRotation).ToArray();
            HumanPoseHandler handler = null;
            var drives = new List<MuscleDrive>();
            var sides = new JsonObj();
            // JsonObj.Set SERIALISES a child at the moment it is attached, so
            // each side's row is attached only after it is complete.
            var rows = new List<KeyValuePair<string, JsonObj>>();
            var dump = new List<string>();
            var ctlDump = new List<string>();
            try
            {
                handler = new HumanPoseHandler(animator.avatar, root.transform);
                var rest = new HumanPose();
                handler.GetHumanPose(ref rest);
                var restMuscles = (float[])rest.muscles.Clone();

                foreach (var hand in plan.hands)
                {
                    var side = hand.side;
                    var row = new JsonObj();
                    rows.Add(new KeyValuePair<string, JsonObj>(side, row));
                    var T = plan.pinch.thumb;
                    var P = plan.pinch.partner;
                    Func<string, string, Transform> bone = (d, j) =>
                    {
                        HumanBodyBones hb;
                        return Enum.TryParse<HumanBodyBones>(side + d + j, out hb)
                            ? animator.GetBoneTransform(hb) : null;
                    };
                    var tBone = bone(T, "Distal");
                    var pBone = bone(P, "Distal");
                    SkinnedMeshRenderer smr = null;
                    foreach (var r in root
                        .GetComponentsInChildren<SkinnedMeshRenderer>(true))
                    {
                        if (r.sharedMesh != null && tBone != null && pBone != null
                            && Array.IndexOf(r.bones, tBone) >= 0
                            && Array.IndexOf(r.bones, pBone) >= 0)
                        {
                            smr = r;
                            break;
                        }
                    }
                    if (smr == null)
                    {
                        row.Set("measured", false).Set("reason",
                            "no skinned mesh is weighted to both pads");
                        continue;
                    }
                    var mesh = smr.sharedMesh;
                    var weights = mesh.boneWeights;
                    var tris = mesh.triangles;
                    Func<Transform[], HashSet<int>> dominated = bs =>
                    {
                        var idx = new HashSet<int>(bs.Where(b => b != null)
                            .Select(b => Array.IndexOf(smr.bones, b))
                            .Where(i => i >= 0));
                        var set = new HashSet<int>();
                        for (var v = 0; v < weights.Length; v++)
                            if (idx.Contains(weights[v].boneIndex0)) set.Add(v);
                        return set;
                    };
                    Func<HashSet<int>, List<int>> trisOf = set =>
                    {
                        var list = new List<int>();
                        for (var k = 0; k + 2 < tris.Length; k += 3)
                            if (set.Contains(tris[k]) && set.Contains(tris[k + 1])
                                && set.Contains(tris[k + 2])) list.Add(k);
                        return list;
                    };
                    var thumbPad = dominated(new[] { tBone }).ToList();
                    var partnerPadTris = trisOf(dominated(new[] { pBone }));
                    var thumbChain = dominated(new[] { bone(T, "Proximal"), bone(T, "Intermediate"), tBone });
                    var partnerChain = dominated(new[] { bone(P, "Proximal"), bone(P, "Intermediate"), pBone });
                    var thumbChainTris = trisOf(thumbChain);
                    var partnerChainTris = trisOf(partnerChain);
                    row.Set("thumb_pad_vertices", thumbPad.Count)
                       .Set("partner_pad_triangles", partnerPadTris.Count)
                       .Set("thumb_chain_vertices", thumbChain.Count)
                       .Set("partner_chain_triangles", partnerChainTris.Count);
                    if (thumbPad.Count == 0 || partnerPadTris.Count == 0)
                    {
                        row.Set("measured", false).Set("reason",
                            "a pad region is empty in the skin weights");
                        continue;
                    }
                    var names = new[]
                    {
                        side + " " + T + " Spread",
                        side + " " + T + " 1 Stretched",
                        side + " " + T + " 2 Stretched",
                        side + " " + T + " 3 Stretched",
                        side + " " + P + " Spread",
                        side + " " + P + " 1 Stretched",
                        side + " " + P + " 2 Stretched",
                        side + " " + P + " 3 Stretched",
                    };
                    var idxM = names.Select(MuscleNamed).ToArray();
                    if (idxM.Any(i => i < 0))
                    {
                        row.Set("measured", false).Set("reason",
                            "a pinch muscle name matched nothing: "
                            + string.Join(", ", names.Where((n, m) => idxM[m] < 0)));
                        continue;
                    }
                    Func<float[], Func<int, Vector3>> pose = values =>
                    {
                        var q = new HumanPose();
                        handler.GetHumanPose(ref q);
                        Array.Copy(restMuscles, q.muscles, restMuscles.Length);
                        if (values != null)
                            for (var m = 0; m < idxM.Length; m++) q.muscles[idxM[m]] = values[m];
                        q.bodyRotation = Quaternion.identity;
                        handler.SetHumanPose(ref q);
                        return Skinner(smr);
                    };
                    Func<float[], float[]> measure = values =>
                        PadGap(pose(values), thumbPad, tris, partnerPadTris, tBone, pBone);

                    // --- CONTROLS: known separation and penetration ---------
                    var W0 = pose(null);
                    var ctl = ContactControls(W0, tris, partnerPadTris);
                    row.Set("controls", ctl.Key);
                    var validated = ctl.Value;

                    // --- search: sample, then refine several starts ----------
                    var rng = new System.Random(20260927 + (side == "Left" ? 0 : 1));
                    var pool = new List<KeyValuePair<float[], float[]>>();
                    for (var i = 0; i < 800; i++)
                    {
                        var v = new float[8];
                        for (var m = 0; m < 8; m++) v[m] = (float)(rng.NextDouble() * 2.0 - 1.0);
                        pool.Add(new KeyValuePair<float[], float[]>(v, measure(v)));
                    }
                    Func<float[], float[], bool> better = (g, h) =>
                    {
                        var ok = g[1] <= maxPen;
                        var hok = h[1] <= maxPen;
                        if (ok != hok) return ok;
                        return ok ? g[0] < h[0] - 1e-4f : g[1] < h[1] - 1e-4f;
                    };
                    // a SCALAR key: a threshold comparator is not a strict
                    // ordering and List.Sort may throw on it
                    pool = pool.OrderBy(x => x.Value[1] <= maxPen ? x.Value[0] : 1e6f + x.Value[1]).ToList();
                    var starts = new List<float[]>();
                    foreach (var kv in pool)
                    {
                        if (starts.All(s => s.Zip(kv.Key, (u, w) => Math.Abs(u - w)).Max() >= 0.5f))
                            starts.Add(kv.Key);
                        if (starts.Count == 6) break;
                    }
                    var samples = pool.Count;
                    var refined = new List<float[]>();
                    var gaps = new List<float[]>();
                    foreach (var start in starts)
                    {
                        var cur = (float[])start.Clone();
                        var g = measure(cur);
                        samples++;
                        foreach (var step in new[] { 0.5f, 0.25f, 0.1f, 0.05f })
                        {
                            var improved = true;
                            while (improved)
                            {
                                improved = false;
                                for (var k = 0; k < 8; k++)
                                    foreach (var dir in new[] { -1f, 1f })
                                    {
                                        var trial = (float[])cur.Clone();
                                        trial[k] = Mathf.Clamp(trial[k] + dir * step, -1f, 1f);
                                        if (trial[k] == cur[k]) continue;
                                        var gt = measure(trial);
                                        samples++;
                                        if (better(gt, g)) { g = gt; cur = trial; improved = true; }
                                    }
                            }
                        }
                        refined.Add(cur);
                        gaps.Add(g);
                    }

                    // --- EVERY refined start re-posed and cross-checked -------
                    // Until hand-plan-4 only the smallest-gap winner was
                    // cross-checked. On e98e90a6 the Left winner (gap 0,
                    // penetration 0.224 mm) crossed 23 edges while another
                    // start touched at 0.003 mm with no penetration, and
                    // nothing could see it.
                    var thumbChainList = thumbChain.ToList();
                    var partnerChainSet = new HashSet<int>(partnerChain);
                    var crossings = new List<int>();
                    var checks = new List<JsonObj>();
                    for (var i = 0; i < refined.Count; i++)
                    {
                        var Wi = pose(refined[i]);
                        RecordPoseTransforms(new JsonObj()
                            .Set("source", "pinch.refined_start")
                            .Set("case", CaseDrivenBodyRotationReset)
                            .Set("side", side)
                            .Set("start", i)
                            .Set("muscles", Values(names, refined[i])));
                        RecordRuntimeMesh(new JsonObj()
                            .Set("source", "pinch.refined_start")
                            .Set("case", CaseDrivenBodyRotationReset)
                            .Set("side", side)
                            .Set("start", i));
                        int n;
                        checks.Add(ChainCheck(Wi, thumbChainList, tris, partnerChainTris,
                                              thumbChainTris, partnerChainSet, out n));
                        crossings.Add(n);
                    }

                    // --- selection: contact + frame, then fewest crossings ----
                    var ranked = RankPinchStarts(gaps, crossings, contactMm, frameMax, maxPen);
                    int bestIdx;
                    string rule;
                    if (ranked.Count > 0)
                    {
                        bestIdx = ranked[0];
                        rule = "CONTACT_THEN_CROSSINGS: among refined starts with gap_mm <= "
                               + contactMm.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + ", penetration_mm <= "
                               + maxPen.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + " and both pad centroids <= "
                               + frameMax.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + " mm from their Distal heads, the "
                               + "lexicographic minimum of (edge_triangle_crossings, penetration_mm, "
                               + "gap_mm) on the reported (1 um) figures; ties keep search order";
                    }
                    else
                    {
                        bestIdx = 0;
                        for (var i = 1; i < gaps.Count; i++)
                            if (better(gaps[i], gaps[bestIdx])) bestIdx = i;
                        rule = "NO_START_IN_CONTACT: no refined start reached gap_mm <= "
                               + contactMm.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + " inside the frame; best is the "
                               + "smallest-gap start (the search's own order) and cannot be a pinch";
                    }
                    var bestValues = refined[bestIdx];
                    var bestGap = gaps[bestIdx];
                    for (var m = 0; m < names.Length; m++)
                        drives.Add(new MuscleDrive { Contains = names[m], Value = bestValues[m] });

                    var outcomes = new List<JsonObj>();
                    for (var i = 0; i < refined.Count; i++)
                    {
                        outcomes.Add(GapJson(gaps[i])
                            .Set("start", i)
                            .Set("contact", RoundF(gaps[i][0], 3) <= contactMm)
                            .Set("in_frame", RoundF(gaps[i][2], 3) <= frameMax
                                             && RoundF(gaps[i][3], 3) <= frameMax)
                            .Set("rank", ranked.IndexOf(i))
                            .Set("selected", i == bestIdx)
                            .Set("muscles", Values(names, refined[i]))
                            .Set("chain_cross_check", checks[i]));
                    }

                    // the chosen pose's skinned hand, for display
                    var Wb = pose(bestValues);
                    dump.Add(PoseDump(side, Wb, smr, weights, tris, thumbPad, partnerPadTris,
                                      thumbChain, partnerChain, root, animator));
                    // the pose the CONTROLS ran on (rest muscles), so a failed
                    // control can be reproduced off-line on the exact pad
                    ctlDump.Add(PoseDump(side, W0, smr, weights, tris, thumbPad, partnerPadTris,
                                         thumbChain, partnerChain, root, animator));

                    row.Set("measured", true)
                       .Set("validated", validated)
                       .Set("samples", samples)
                       .Set("rest", GapJson(measure(null)))
                       .SetObjects("refined_starts", outcomes)
                       .Set("selection_rule", rule)
                       .SetRaw("ranked_starts", "[" + string.Join(",", ranked.Select(i => i.ToString())) + "]")
                       .Set("best", GapJson(bestGap)
                           .Set("start", bestIdx)
                           .Set("muscles", Values(names, bestValues))
                           .Set("chain_cross_check", checks[bestIdx]))
                       // kept at the row for readers of hand-plan-3 reports;
                       // it is the SELECTED start's check
                       .Set("chain_cross_check", checks[bestIdx])
                       .SetStrings("at_range_limit", names
                           .Where((n, m) => Mathf.Abs(bestValues[m]) >= 0.999f).ToList());
                }
                foreach (var kv in rows) sides.Set(kv.Key, kv.Value);
                var dumpPath = string.IsNullOrEmpty(_testOut) ? null
                    : Path.Combine(Path.GetDirectoryName(_testOut),
                                   Path.GetFileNameWithoutExtension(_testOut) + "-pinch-poses.json");
                if (dumpPath != null)
                    File.WriteAllText(dumpPath, "{\"sides\":[" + string.Join(",", dump) + "]}");
                if (dumpPath != null)
                    File.WriteAllText(dumpPath.Replace("-pinch-poses.json", "-pinch-control-pose.json"),
                                      "{\"pose\":\"the rest muscles the contact controls ran on\",\"sides\":["
                                      + string.Join(",", ctlDump) + "]}");
                facts.Set("measured", true)
                     .Set("thumb", plan.pinch.thumb)
                     .Set("partner", plan.pinch.partner)
                     .Set("max_penetration_mm", maxPen)
                     .Set("controls_used", "8 independent: thumb Spread, 1, 2, 3; partner Spread, 1, 2, 3 -- Unity default ranges")
                     .Set("search", "800 deterministic uniform samples in [-1,1]^8, then coordinate descent "
                          + "(0.5/0.25/0.1/0.05) from the 6 best starts at least 0.5 apart")
                     .Set("method", "linear-blend skinned in world space from the bones and bindposes; "
                          + "thumb pad = vertices dominated by the thumb Distal bone; partner pad = triangles "
                          + "wholly dominated by the partner Distal bone; gap = nearest point-to-triangle "
                          + "distance; penetration = depth behind a partner triangle's outward face within 10 mm")
                     .Set("poses_file", dumpPath ?? "")
                     .Set("sides", sides);
            }
            catch (Exception exc)
            {
                facts.Set("measured", false)
                     .Set("reason", exc.GetType().Name + ": " + exc.Message);
            }
            finally
            {
                if (handler != null) handler.Dispose();
                for (var i = 0; i < all.Length; i++)
                {
                    all[i].localPosition = savedPos[i];
                    all[i].localRotation = savedRot[i];
                }
            }
            best = drives.ToArray();
            return facts;
        }

        private static JsonObj Values(string[] names, float[] v)
        {
            var o = new JsonObj();
            for (var m = 0; m < names.Length; m++) o.Set(names[m], RoundF(v[m], 3));
            return o;
        }

        private static JsonObj GapJson(float[] g)
        {
            return new JsonObj()
                .Set("gap_mm", RoundF(g[0], 3))
                .Set("penetration_mm", RoundF(g[1], 3))
                .Set("thumb_pad_to_distal_head_mm", RoundF(g[2], 3))
                .Set("partner_pad_to_distal_head_mm", RoundF(g[3], 3))
                .SetRaw("thumb_point", Vec3Json(new Vector3(g[4], g[5], g[6])))
                .SetRaw("partner_point", Vec3Json(new Vector3(g[7], g[8], g[9])));
        }

        //: World positions of skinned vertices, sum_i w_i (bone_i.l2w *
        //: bindpose_i) v, for the pose the scene currently holds. Blend shapes
        //: are not applied; none acts on the hands.
        private static Func<int, Vector3> Skinner(SkinnedMeshRenderer smr)
        {
            var mesh = smr.sharedMesh;
            var src = mesh.vertices;
            var bw = mesh.boneWeights;
            var bind = mesh.bindposes;
            var bones = smr.bones;
            var mats = new Dictionary<int, Matrix4x4>();
            var cache = new Dictionary<int, Vector3>();
            Func<int, Matrix4x4> M = b =>
            {
                Matrix4x4 m;
                if (!mats.TryGetValue(b, out m))
                {
                    m = bones[b].localToWorldMatrix * bind[b];
                    mats[b] = m;
                }
                return m;
            };
            return i =>
            {
                Vector3 r;
                if (cache.TryGetValue(i, out r)) return r;
                var w = bw[i];
                var v = src[i];
                r = Vector3.zero;
                if (w.weight0 > 0f) r += w.weight0 * M(w.boneIndex0).MultiplyPoint3x4(v);
                if (w.weight1 > 0f) r += w.weight1 * M(w.boneIndex1).MultiplyPoint3x4(v);
                if (w.weight2 > 0f) r += w.weight2 * M(w.boneIndex2).MultiplyPoint3x4(v);
                if (w.weight3 > 0f) r += w.weight3 * M(w.boneIndex3).MultiplyPoint3x4(v);
                cache[i] = r;
                return r;
            };
        }

        //: {gap_mm, penetration_mm, thumb pad centroid -> its Distal head mm,
        //: partner pad centroid -> its Distal head mm, closest thumb point
        //: xyz, closest partner point xyz}. The two head distances are the
        //: FRAME CHECK acceptance reads.
        private static float[] PadGap(Func<int, Vector3> W, List<int> thumbVerts,
                                      int[] tris, List<int> partnerTris,
                                      Transform tBone, Transform pBone)
        {
            var gap = float.MaxValue;
            var pen = 0f;
            var bestP = Vector3.zero;
            var bestQ = Vector3.zero;
            var tc = Vector3.zero;
            foreach (var v in thumbVerts)
            {
                var p = W(v);
                tc += p;
                float d, s;
                Vector3 q;
                NearestOnTris(p, W, tris, partnerTris, out d, out s, out q);
                if (d < gap) { gap = d; bestP = p; bestQ = q; }
                if (d < 0.010f && s < 0f && d > pen) pen = d;
            }
            tc /= thumbVerts.Count;
            var pc = Vector3.zero;
            foreach (var k in partnerTris) pc += W(tris[k]);
            pc /= partnerTris.Count;
            return new[]
            {
                gap * 1000f, pen * 1000f,
                Vector3.Distance(tc, tBone.position) * 1000f,
                Vector3.Distance(pc, pBone.position) * 1000f,
                bestP.x, bestP.y, bestP.z, bestQ.x, bestQ.y, bestQ.z,
            };
        }

        //: nearest point on the listed triangles; `side` < 0 when p lies
        //: behind that triangle's outward face
        private static void NearestOnTris(Vector3 p, Func<int, Vector3> W, int[] tris,
                                          List<int> list, out float dist, out float side,
                                          out Vector3 nearest)
        {
            dist = float.MaxValue;
            side = 1f;
            nearest = p;
            var bestK = -1;
            foreach (var k in list)
            {
                var a = W(tris[k]);
                var b = W(tris[k + 1]);
                var c = W(tris[k + 2]);
                var q = ClosestOnTriangle(p, a, b, c);
                var d = Vector3.Distance(p, q);
                if (d < dist)
                {
                    dist = d;
                    nearest = q;
                    bestK = k;
                }
            }
            if (bestK < 0) return;
            // INSIDE OR OUTSIDE by the ANGLE-WEIGHTED PSEUDO-NORMAL of the
            // feature the nearest point lies on (Baerentzen & Aanaes): the
            // face normal when it is inside a face, the sum of the two face
            // normals on an edge, the angle-weighted sum at a vertex. The
            // plain face normal of whichever triangle came first gave the
            // wrong side at edges and vertices of a curved pad -- the known
            // contact controls caught it (62/77 and 56/77 read correctly).
            side = Vector3.Dot(p - nearest, PseudoNormal(nearest, bestK, W, tris, list));
        }

        //: unit vector at ANY scale. Unity's .normalized and Normalize()
        //: return ZERO below a magnitude of 1e-5 (Vector3.kEpsilon), and the
        //: cross product of two 2 mm edges in metres is ~4e-6: every small
        //: pad triangle had no normal, its side read 0 and its inside
        //: control sat on the centroid. Divide by the largest component
        //: first so the magnitude is never below 1; zero only for zero.
        private static Vector3 Unit(Vector3 v)
        {
            var m = Mathf.Max(Mathf.Abs(v.x), Mathf.Max(Mathf.Abs(v.y), Mathf.Abs(v.z)));
            if (m <= 0f) return Vector3.zero;
            v /= m;
            return v / v.magnitude;
        }

        private static Vector3 FaceNormal(int k, Func<int, Vector3> W, int[] tris)
        {
            var a = W(tris[k]);
            return Unit(Vector3.Cross(W(tris[k + 1]) - a, W(tris[k + 2]) - a));
        }

        private static Vector3 PseudoNormal(Vector3 q, int k, Func<int, Vector3> W,
                                            int[] tris, List<int> list)
        {
            var ids = new[] { tris[k], tris[k + 1], tris[k + 2] };
            var a = W(ids[0]);
            var b = W(ids[1]);
            var c = W(ids[2]);
            var v0 = b - a;
            var v1 = c - a;
            var v2 = q - a;
            var d00 = Vector3.Dot(v0, v0);
            var d01 = Vector3.Dot(v0, v1);
            var d11 = Vector3.Dot(v1, v1);
            var d20 = Vector3.Dot(v2, v0);
            var d21 = Vector3.Dot(v2, v1);
            var den = d00 * d11 - d01 * d01;
            if (Mathf.Abs(den) < 1e-20f) return FaceNormal(k, W, tris);
            var bv = (d11 * d20 - d01 * d21) / den;
            var bw = (d00 * d21 - d01 * d20) / den;
            var bary = new[] { 1f - bv - bw, bv, bw };
            const float eps = 1e-3f;
            var zero = bary.Count(x => x < eps);
            if (zero == 0) return FaceNormal(k, W, tris);
            var n = Vector3.zero;
            // THE FAN IS THE MESH'S, matched BY POSITION. Over `list` alone a
            // pad-boundary edge has one face and its pseudo-normal is that
            // face's normal, and by index a UV seam splits every fan: the
            // Right pad's 2.0 mm control on its boundary read -0.020 mm
            // (inside) from one face and +0.035 mm with the full fan.
            var fan = FanPool(W, tris, list);
            Func<int, Vector3, bool> at0 = (v, p) => (W(v) - p).sqrMagnitude < 1e-12f;
            if (zero == 1)
            {
                var e = Enumerable.Range(0, 3).Where(i => bary[i] >= eps).Select(i => W(ids[i])).ToArray();
                foreach (var t in fan)
                {
                    var tv = new[] { tris[t], tris[t + 1], tris[t + 2] };
                    if (tv.Any(v => at0(v, e[0])) && tv.Any(v => at0(v, e[1]))) n += FaceNormal(t, W, tris);
                }
            }
            else
            {
                var vtx = ids[Array.IndexOf(bary, bary.Max())];
                var pv = W(vtx);
                foreach (var t in fan)
                {
                    var tv = new[] { tris[t], tris[t + 1], tris[t + 2] };
                    var at = Array.FindIndex(tv, v => at0(v, pv));
                    if (at < 0) continue;
                    var e1 = W(tv[(at + 1) % 3]) - pv;
                    var e2 = W(tv[(at + 2) % 3]) - pv;
                    n += Vector3.Angle(e1, e2) * FaceNormal(t, W, tris);
                }
            }
            return n.sqrMagnitude > 1e-24f ? Unit(n) : FaceNormal(k, W, tris);
        }

        //: every mesh triangle with a vertex within 1 um of a vertex of
        //: `list` -- the candidates for a listed feature's fan. Topology
        //: does not change with the pose, so it is built once per list.
        private static readonly Dictionary<List<int>, List<int>> Fans = new Dictionary<List<int>, List<int>>();

        private static List<int> FanPool(Func<int, Vector3> W, int[] tris, List<int> list)
        {
            List<int> pool;
            if (Fans.TryGetValue(list, out pool)) return pool;
            if (Fans.Count > 16) Fans.Clear();
            var mine = new HashSet<int>();
            foreach (var k in list)
                for (var e = 0; e < 3; e++) mine.Add(tris[k + e]);
            var pts = mine.Select(W).ToArray();
            var near = new Dictionary<int, bool>();
            Func<int, bool> isNear = v =>
            {
                bool r;
                if (near.TryGetValue(v, out r)) return r;
                var p = W(v);
                r = mine.Contains(v) || pts.Any(x => (x - p).sqrMagnitude < 1e-12f);
                near[v] = r;
                return r;
            };
            pool = new List<int>();
            for (var k = 0; k + 2 < tris.Length; k += 3)
                if (isNear(tris[k]) || isNear(tris[k + 1]) || isNear(tris[k + 2])) pool.Add(k);
            Fans[list] = pool;
            return pool;
        }

        /// <summary>
        /// KNOWN CONTACT AND SEPARATION on the real partner triangles. For up
        /// to 40 sampled triangles, a point 2.0 mm and 0.5 mm OUTSIDE (along
        /// the outward face normal) and 0.5 mm INSIDE the centroid must read
        /// back through the same nearest-triangle routine the gap uses: the
        /// outside points as no penetration and a gap of at most their offset,
        /// the inside point as penetration. Value = every control agreed.
        /// </summary>
        private static KeyValuePair<JsonObj, bool> ContactControls(
            Func<int, Vector3> W, int[] tris, List<int> partner)
        {
            var step = Math.Max(1, partner.Count / 40);
            int n = 0, outOk = 0, inOk = 0, unknown = 0, known = 0;
            var worstOut = 0f;
            // EVERY failing control is named (2026-09-28: one of 134 failed on
            // the Right with nothing recorded to say which check it failed)
            var fails = new List<JsonObj>();
            for (var t = 0; t < partner.Count; t += step)
            {
                var k = partner[t];
                var a = W(tris[k]);
                var b = W(tris[k + 1]);
                var c = W(tris[k + 2]);
                var nrm = Vector3.Cross(b - a, c - a);
                if (nrm.sqrMagnitude < 1e-18f) continue;
                nrm = Unit(nrm);
                var cen = (a + b + c) / 3f;
                n++;
                foreach (var off in new[] { 0.002f, 0.0005f })
                {
                    var ctl = cen + nrm * off;
                    // ANSWER NOT KNOWN, decided INDEPENDENTLY of the reader and
                    // per offset: the segment from this face out to its control
                    // point passes through another pad face, so the pad folds
                    // back over it and "outside" is not true of that point.
                    // Counted apart and capped below, never read as a pass.
                    // Over the pad's FAN -- every mesh triangle touching a pad vertex
                    // position -- not the pad alone: on 365a8304 (2026-09-29) the Right
                    // pad's triangle 1144 sent its 2.0 mm control out through a NON-pad
                    // boundary triangle of the same finger, the pad-only test called the
                    // answer known, and the reader rightly read the point 0.29 mm INSIDE
                    // (133/134; tests/csharp/pinch_controls, control-pose-365a8304).
                    var folded = false;
                    foreach (var t2 in FanPool(W, tris, partner))
                    {
                        if (t2 == k) continue;
                        if (SegmentHitsTriangle(cen, ctl, W(tris[t2]), W(tris[t2 + 1]), W(tris[t2 + 2])))
                        {
                            folded = true;
                            break;
                        }
                    }
                    if (folded)
                    {
                        unknown++;
                        continue;
                    }
                    float d, s;
                    Vector3 q;
                    NearestOnTris(ctl, W, tris, partner, out d, out s, out q);
                    known++;
                    worstOut = Math.Max(worstOut, (d - off) * 1000f);
                    var consistent = ReaderConsistent(ctl, d, q, W, tris, partner);
                    if (d <= off + 1e-5f && s >= 0f && consistent) outOk++;
                    else if (fails.Count < 20)
                        fails.Add(new JsonObj()
                            .Set("kind", "outside")
                            .Set("triangle", k / 3)
                            .Set("offset_mm", RoundF(off * 1000f, 3))
                            .Set("read_distance_mm", RoundF(d * 1000f, 5))
                            .Set("read_side", RoundF(s * 1000f, 6))
                            .Set("reader_consistent", consistent)
                            .Set("why", d > off + 1e-5f ? "gap over offset"
                                        : s < 0f ? "read as INSIDE" : "reader inconsistent"));
                }
                {
                    float d, s;
                    Vector3 q;
                    NearestOnTris(cen - nrm * 0.0005f, W, tris, partner, out d, out s, out q);
                    if (s < 0f && d <= 0.0005f + 1e-5f) inOk++;
                    else if (fails.Count < 20)
                        fails.Add(new JsonObj()
                            .Set("kind", "inside")
                            .Set("triangle", k / 3)
                            .Set("read_distance_mm", RoundF(d * 1000f, 5))
                            .Set("read_side", RoundF(s * 1000f, 6)));
                }
            }
            var ok = n > 0 && unknown <= (2 * n) / 10 && outOk == known
                     && inOk >= (int)Math.Ceiling(0.9 * n);
            return new KeyValuePair<JsonObj, bool>(new JsonObj()
                .Set("triangles_tested", n)
                .Set("outside_controls", 2 * n)
                .Set("outside_controls_answer_unknown_fold", unknown)
                .Set("outside_controls_known", known)
                .Set("outside_controls_read_as_separation", outOk)
                .Set("inside_controls_read_as_penetration", inOk)
                .Set("worst_outside_overread_mm", RoundF(worstOut, 5))
                .SetObjects("failed_controls", fails)
                .Set("rule", "outside points (2.0 and 0.5 mm) must read no penetration and a gap no larger than "
                     + "their offset wherever the answer is known, the reader's nearest point lying ON a pad "
                     + "triangle at the distance it reports; a control whose segment from its face passes "
                     + "through another pad face (a fold, tested independently of the reader, per offset) has no "
                     + "known answer, is counted apart and may be at most 10% of the outside controls; the 0.5 mm "
                     + "inside point must read as penetration on >= 90% of the triangles")
                .Set("passed", ok), ok);
        }

        /// <summary>
        /// The winning pose on the WHOLE chains: nearest distance from every
        /// thumb-chain vertex to every partner-chain triangle, and the number
        /// of edges of either chain that pass through a triangle of the other
        /// (Moller-Trumbore on the segment) -- a true intersection count, not
        /// a vertex sign.
        /// </summary>
        private static JsonObj ChainCheck(Func<int, Vector3> W, List<int> thumbVerts,
                                          int[] tris, List<int> partnerTris,
                                          List<int> thumbTris, HashSet<int> partnerVerts,
                                          out int crossingCount)
        {
            var gap = float.MaxValue;
            foreach (var v in thumbVerts)
            {
                float d, s;
                Vector3 q;
                NearestOnTris(W(v), W, tris, partnerTris, out d, out s, out q);
                if (d < gap) gap = d;
            }
            Func<List<int>, List<KeyValuePair<int, int>>> edgesOf = list =>
            {
                var set = new HashSet<long>();
                var outE = new List<KeyValuePair<int, int>>();
                foreach (var k in list)
                    for (var e = 0; e < 3; e++)
                    {
                        var u = tris[k + e];
                        var w = tris[k + (e + 1) % 3];
                        var key = ((long)Math.Min(u, w) << 32) | (uint)Math.Max(u, w);
                        if (set.Add(key)) outE.Add(new KeyValuePair<int, int>(u, w));
                    }
                return outE;
            };
            var crossings = 0;
            foreach (var pair in new[]
            {
                new KeyValuePair<List<int>, List<int>>(thumbTris, partnerTris),
                new KeyValuePair<List<int>, List<int>>(partnerTris, thumbTris),
            })
            {
                foreach (var e in edgesOf(pair.Key))
                {
                    var p0 = W(e.Key);
                    var p1 = W(e.Value);
                    foreach (var k in pair.Value)
                    {
                        if (tris[k] == e.Key || tris[k] == e.Value || tris[k + 1] == e.Key
                            || tris[k + 1] == e.Value || tris[k + 2] == e.Key || tris[k + 2] == e.Value)
                            continue;
                        if (SegmentHitsTriangle(p0, p1, W(tris[k]), W(tris[k + 1]), W(tris[k + 2])))
                            crossings++;
                    }
                }
            }
            crossingCount = crossings;
            return new JsonObj()
                .Set("thumb_chain_to_partner_chain_mm", RoundF(gap * 1000f, 3))
                .Set("edge_triangle_crossings", crossings)
                .Set("thumb_chain_triangles", thumbTris.Count)
                .Set("partner_chain_triangles", partnerTris.Count);
        }

        //: THE PINCH SELECTION RULE (hand-plan-4). A refined start is ELIGIBLE
        //: when it ACHIEVES CONTACT (gap_mm <= contactMm) and passes the
        //: FRAME CHECK (both pad centroids <= frameMaxMm from their Distal
        //: heads). Eligible starts are ranked by (edge_triangle_crossings,
        //: penetration_mm, gap_mm), lexicographically, on the figures AS
        //: REPORTED (rounded to 1 um) so `factory.motion.handprobe.evaluate`
        //: re-derives the same order from the report; ties keep search
        //: order. A start with a negative crossing count was not checked and
        //: is never eligible. Empty: no start achieved contact in frame.
        //: `gaps[i]` is PadGap's array: [0] gap, [1] penetration, [2]/[3]
        //: the two pad-to-Distal-head distances, all mm.
        private static List<int> RankPinchStarts(IList<float[]> gaps, IList<int> crossings,
                                                 float contactMm, float frameMaxMm, float maxPenMm)
        {
            // a start past the penetration limit is not a pinch acceptance
            // could pass, so it is never ELIGIBLE: selecting it would reject
            // the hand while a passing alternative existed
            var eligible = new List<int>();
            for (var i = 0; i < gaps.Count && i < crossings.Count; i++)
            {
                var g = gaps[i];
                if (g == null || g.Length < 4 || crossings[i] < 0) continue;
                if (RoundF(g[0], 3) <= contactMm && RoundF(g[1], 3) <= maxPenMm
                    && RoundF(g[2], 3) <= frameMaxMm && RoundF(g[3], 3) <= frameMaxMm)
                    eligible.Add(i);
            }
            return eligible.OrderBy(i => crossings[i])
                           .ThenBy(i => RoundF(gaps[i][1], 3))
                           .ThenBy(i => RoundF(gaps[i][0], 3))
                           .ThenBy(i => i)
                           .ToList();
        }

        //: THE READER'S ANSWER MUST BE A POINT OF THE PAD at the distance it
        //: reports: `q` within 1 um of some pad triangle, and |ctl - q| = d.
        //: Without it a reader answering d = 0 passed every outside control
        //: (offline harness, 2026-09-27): nothing bounded d from below.
        private static bool ReaderConsistent(Vector3 ctl, float d, Vector3 q, Func<int, Vector3> W,
                                             int[] tris, List<int> list)
        {
            if (Mathf.Abs(Vector3.Distance(ctl, q) - d) > 1e-6f) return false;
            foreach (var k in list)
            {
                var c = ClosestOnTriangle(q, W(tris[k]), W(tris[k + 1]), W(tris[k + 2]));
                if ((c - q).sqrMagnitude < 1e-12f) return true;
            }
            return false;
        }

        private static bool SegmentHitsTriangle(Vector3 p0, Vector3 p1, Vector3 a,
                                                Vector3 b, Vector3 c)
        {
            var dir = p1 - p0;
            var e1 = b - a;
            var e2 = c - a;
            var h = Vector3.Cross(dir, e2);
            var det = Vector3.Dot(e1, h);
            if (Mathf.Abs(det) < 1e-14f) return false;
            var f = 1f / det;
            var s = p0 - a;
            var u = f * Vector3.Dot(s, h);
            if (u < 0f || u > 1f) return false;
            var q = Vector3.Cross(s, e1);
            var v = f * Vector3.Dot(dir, q);
            if (v < 0f || u + v > 1f) return false;
            var t = f * Vector3.Dot(e2, q);
            return t > 0f && t < 1f;
        }

        //: the posed hand for DISPLAY: every vertex dominated by this side's
        //: Hand or finger bones, their triangles, the region each belongs
        //: to, and the closest thumb/partner pair.
        private static string PoseDump(string side, Func<int, Vector3> W,
                                       SkinnedMeshRenderer smr, BoneWeight[] weights,
                                       int[] tris, List<int> thumbPad,
                                       List<int> partnerPadTris, HashSet<int> thumbChain,
                                       HashSet<int> partnerChain, GameObject root,
                                       Animator animator)
        {
            var handBones = new HashSet<int>();
            foreach (var hb in Enum.GetValues(typeof(HumanBodyBones)).Cast<HumanBodyBones>())
            {
                var name = hb.ToString();
                if (!name.StartsWith(side) || hb == HumanBodyBones.LastBone) continue;
                if (!(name == side + "Hand" || HumanoidDigits.Any(d => name.StartsWith(side + d)))) continue;
                var t = animator.GetBoneTransform(hb);
                var i = t != null ? Array.IndexOf(smr.bones, t) : -1;
                if (i >= 0) handBones.Add(i);
            }
            var keep = new HashSet<int>();
            for (var v = 0; v < weights.Length; v++)
                if (handBones.Contains(weights[v].boneIndex0)) keep.Add(v);
            var map = new Dictionary<int, int>();
            var pos = new List<string>();
            var region = new List<string>();
            var thumbPadSet = new HashSet<int>(thumbPad);
            var partnerPadVerts = new HashSet<int>();
            foreach (var k in partnerPadTris)
                for (var e = 0; e < 3; e++) partnerPadVerts.Add(tris[k + e]);
            foreach (var v in keep)
            {
                map[v] = map.Count;
                var p = W(v);
                pos.Add(Q(p.x) + "," + Q(p.y) + "," + Q(p.z));
                region.Add(thumbPadSet.Contains(v) ? "2" : partnerPadVerts.Contains(v) ? "3"
                           : thumbChain.Contains(v) ? "4" : partnerChain.Contains(v) ? "5" : "0");
            }
            var faces = new List<string>();
            for (var k = 0; k + 2 < tris.Length; k += 3)
                if (keep.Contains(tris[k]) && keep.Contains(tris[k + 1]) && keep.Contains(tris[k + 2]))
                    faces.Add(map[tris[k]] + "," + map[tris[k + 1]] + "," + map[tris[k + 2]]);
            return "{\"side\":\"" + side + "\",\"space\":\"Unity world, metres\","
                   + "\"regions\":\"0 other hand, 2 thumb pad, 3 partner pad, 4 thumb chain, 5 partner chain\","
                   + "\"positions\":[" + string.Join(",", pos.Select(s => "[" + s + "]")) + "],"
                   + "\"region\":[" + string.Join(",", region) + "],"
                   + "\"triangles\":[" + string.Join(",", faces.Select(s => "[" + s + "]")) + "]}";
        }

        //: POSE TRANSFORMS FOR BLENDER REPLAY (hand-plan-4). Every pose the
        //: probe applies -- the rest pose as loaded, every sweep step and
        //: every refined pinch start -- is recorded as the WORLD position and
        //: rotation of every transform in the skinned meshes' bones arrays,
        //: so Blender can pose the exact candidate the way Unity did instead
        //: of re-deriving it from muscle values. Written beside the report as
        //: `<report stem>-pose-transforms.json`, the way PoseDump is.
        //:
        //: Rows are serialised to strings as each is COMPLETED (JsonObj.Set
        //: serialises a child at the moment it is attached).
        private static Transform _poseRoot;
        private static List<Transform> _poseBones;
        private static List<string> _poseRows;
        private static string _poseRenderers;
        //: limb-runtime-2: the world rotation and position of every pose bone
        //: at the moment the `rest` row was recorded, so a later case can be
        //: CHECKED against that row rather than assumed to start from it
        private static Quaternion[] _poseRestRot;
        private static Vector3[] _poseRestPos;

        private static JsonObj _constraintDriver;

        private static void BeginPoseTransforms(GameObject root, HandPlan plan)
        {
            // edit mode only: in Play Mode the SDK's own player-loop stage solves them
            if (!Application.isPlaying) _constraintDriver = ConstraintDriver.Setup(root);
            _poseRoot = root.transform;
            _poseBones = new List<Transform>();
            _poseRows = new List<string>();
            var seen = new HashSet<Transform>();
            var renderers = new List<JsonObj>();
            foreach (var smr in root.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                var names = new List<string>();
                foreach (var b in smr.bones)
                {
                    names.Add(b == null ? null : b.name);
                    if (b != null && seen.Add(b)) _poseBones.Add(b);
                }
                renderers.Add(new JsonObj()
                    .Set("path", PathOf(root.transform, smr.transform))
                    .Set("mesh", smr.sharedMesh != null ? smr.sharedMesh.name : null)
                    .Set("root_bone", smr.rootBone != null ? smr.rootBone.name : null)
                    .Set("root_bone_path", smr.rootBone != null
                        ? PathOf(root.transform, smr.rootBone) : null)
                    .SetStrings("bones", names));
            }
            var sb = new List<string>();
            foreach (var r in renderers) sb.Add(r.ToString());
            _poseRenderers = "[" + string.Join(",", sb) + "]";
            // twist-helpers-1: the transforms the achieved angles read (both
            // arm chains, the UpperArm's PARENT, the digit proximals) and the
            // declared helpers, APPENDED when no skinned mesh lists them, so
            // factory.motion.achieved can read the same bones from the dump
            // that the probe's angle steps bisect against
            _poseSkinnedCount = _poseBones.Count;
            BeginAchieved(root, plan);
            foreach (var extra in AchievedAndHelperTransforms(root, plan))
                if (extra != null && seen.Add(extra)) _poseBones.Add(extra);
            _poseRestRot = _poseBones.Select(b => b.rotation).ToArray();
            _poseRestPos = _poseBones.Select(b => b.position).ToArray();
            RecordPoseTransforms(new JsonObj()
                .Set("source", "rest")
                .Set("case", CaseBindImported)
                .Set("what", "the scene as loaded, before the probe applied any muscle pose; "
                     + "no HumanPoseHandler existed yet (rest-matrix case 1, bind.imported)"));
        }

        //: limb-runtime-2. How far every pose bone now stands from the `rest`
        //: row: the worst world rotation (deg) and head displacement (mm).
        //: null when there is no rest snapshot to compare against.
        private static JsonObj PoseRestDrift()
        {
            if (_poseBones == null || _poseRestRot == null || _poseRestPos == null
                || _poseRestRot.Length != _poseBones.Count) return null;
            var worstDeg = 0f;
            var worstMm = 0f;
            string worstBone = null;
            for (var i = 0; i < _poseBones.Count; i++)
            {
                var deg = Quaternion.Angle(_poseRestRot[i], _poseBones[i].rotation);
                var mm = 1000f * Vector3.Distance(_poseRestPos[i], _poseBones[i].position);
                if (deg > worstDeg || (deg == worstDeg && mm > worstMm)) worstBone = _poseBones[i].name;
                worstDeg = Math.Max(worstDeg, deg);
                worstMm = Math.Max(worstMm, mm);
            }
            return new JsonObj()
                .Set("bone_count", _poseBones.Count)
                .Set("max_rotation_from_rest_row_deg", RoundF(worstDeg, 6))
                .Set("max_position_from_rest_row_mm", RoundF(worstMm, 6))
                .Set("worst_bone", worstBone);
        }

        private static string TransformRow(Transform t)
        {
            var p = t.position;
            var q = t.rotation;
            return "[" + Q(p.x) + "," + Q(p.y) + "," + Q(p.z) + ","
                   + Q(q.x) + "," + Q(q.y) + "," + Q(q.z) + "," + Q(q.w) + "]";
        }

        //: `label` must be complete; the row is serialised here.
        private static void RecordPoseTransforms(JsonObj label)
        {
            if (_poseRows == null || _poseRoot == null) return;
            ConstraintDriver.Solve(_poseRoot.gameObject);
            var rows = new List<string>();
            foreach (var b in _poseBones) rows.Add(TransformRow(b));
            label.SetRaw("root", TransformRow(_poseRoot))
                 .SetRaw("transforms", "[" + string.Join(",", rows) + "]");
            _poseRows.Add(label.ToString());
        }

        //: Writes the file (when the run has an -afOut) and returns the
        //: report's pointer to it. Clears the collector.
        private static JsonObj WritePoseTransforms()
        {
            var facts = new JsonObj();
            if (_poseRows == null || _poseRoot == null)
            {
                return facts.Set("recorded", false)
                            .Set("reason", "no avatar root: nothing was posed");
            }
            var path = string.IsNullOrEmpty(_testOut) ? null
                : Path.Combine(Path.GetDirectoryName(_testOut),
                               Path.GetFileNameWithoutExtension(_testOut) + "-pose-transforms.json");
            var bones = new List<string>();
            foreach (var b in _poseBones)
                bones.Add(new JsonObj().Set("name", b.name)
                                       .Set("path", PathOf(_poseRoot, b)).ToString());
            var s = _poseRoot.lossyScale;
            var body = new JsonObj()
                .Set("schema", "af-unity-pose-transforms/1")
                .Set("probe_version", ProbeVersion)
                .Set("space", "Unity world, metres; rotation is a quaternion x,y,z,w; "
                     + "each row is px,py,pz,qx,qy,qz,qw quantised to 1e-6")
                .Set("avatar_root", new JsonObj()
                    .Set("name", _poseRoot.name)
                    .SetRaw("lossy_scale", "[" + Q(s.x) + "," + Q(s.y) + "," + Q(s.z) + "]"))
                .SetRaw("renderers", _poseRenderers)
                .Set("bones_are", "the union of every SkinnedMeshRenderer.bones array under the "
                     + "avatar root, in first-seen order, THEN (twist-helpers-1) every transform the "
                     + "achieved angles read and every declared helper and up object that no mesh "
                     + "lists; poses[].transforms is aligned with it")
                .Set("skinned_bone_count", _poseSkinnedCount)
                .Set("humanoid_slots", _poseSlots)
                .SetRaw("bones", "[" + string.Join(",", bones) + "]")
                .SetRaw("poses", "[" + string.Join(",", _poseRows) + "]");
            var count = _poseRows.Count;
            _poseRows = null;
            _poseRoot = null;
            if (path != null) File.WriteAllText(path, body.ToString());
            return facts.Set("recorded", true)
                        .Set("file", path ?? "")
                        .Set("pose_count", count)
                        .Set("bone_count", bones.Count);
        }

        //: Ericson, Real-Time Collision Detection, 5.1.5.
        private static Vector3 ClosestOnTriangle(Vector3 p, Vector3 a,
                                                 Vector3 b, Vector3 c)
        {
            var ab = b - a;
            var ac = c - a;
            var ap = p - a;
            var d1 = Vector3.Dot(ab, ap);
            var d2 = Vector3.Dot(ac, ap);
            if (d1 <= 0f && d2 <= 0f) return a;
            var bp = p - b;
            var d3 = Vector3.Dot(ab, bp);
            var d4 = Vector3.Dot(ac, bp);
            if (d3 >= 0f && d4 <= d3) return b;
            var vc = d1 * d4 - d3 * d2;
            if (vc <= 0f && d1 >= 0f && d3 <= 0f)
                return a + ab * (d1 / (d1 - d3));
            var cp = p - c;
            var d5 = Vector3.Dot(ab, cp);
            var d6 = Vector3.Dot(ac, cp);
            if (d6 >= 0f && d5 <= d6) return c;
            var vb = d5 * d2 - d1 * d6;
            if (vb <= 0f && d2 >= 0f && d6 <= 0f)
                return a + ac * (d2 / (d2 - d6));
            var va = d3 * d6 - d5 * d4;
            if (va <= 0f && (d4 - d3) >= 0f && (d5 - d6) >= 0f)
                return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
            var denom = 1f / (va + vb + vc);
            return a + ab * (vb * denom) + ac * (vc * denom);
        }

        private static JsonObj MuscleCensus(SweepStep[] steps)
        {
            var facts = new JsonObj();
            var names = HumanTrait.MuscleName;
            facts.Set("muscle_count", names.Length);
            facts.SetStrings("muscle_names", names);

            var rows = new List<JsonObj>();
            foreach (var step in steps)
            {
                var matched = new List<string>();
                var fragments = new List<string>();
                if (!string.IsNullOrEmpty(step.MuscleContains))
                {
                    fragments.Add(step.MuscleContains);
                }
                if (step.Extra != null)
                {
                    foreach (var drive in step.Extra)
                    {
                        fragments.Add(drive.Contains);
                    }
                }
                foreach (var fragment in fragments)
                {
                    for (var i = 0; i < names.Length; i++)
                    {
                        if (names[i].IndexOf(fragment,
                                StringComparison.Ordinal) >= 0
                            && !matched.Contains(names[i]))
                        {
                            matched.Add(names[i]);
                        }
                    }

                    // A fragment that matches NOTHING measures
                    // nothing. It must never be silent, because
                    // silence here reads as a pass.
                    var hit = false;
                    for (var i = 0; i < names.Length && !hit; i++)
                    {
                        hit = names[i].IndexOf(fragment,
                            StringComparison.Ordinal) >= 0;
                    }
                    if (!hit)
                    {
                        Warnings.Add("sweep step '" + step.Sweep
                            + "' selects muscles containing '"
                            + fragment + "' and MATCHED ZERO of the "
                            + names.Length + " muscles Unity defines, "
                            + "so that fragment drove nothing");
                    }
                }
                var row = new JsonObj()
                    .Set("sweep", step.Sweep)
                    .Set("matched_count", matched.Count);
                row.SetStrings("fragments", fragments);
                row.SetStrings("matched", matched);
                rows.Add(row);
            }
            facts.SetObjects("steps", rows);
            return facts;
        }

        /// <summary>
        /// The sweep, driven through the retargeter.
        ///
        /// MEASURED RELATIVE TO THE REST POSE, never against an
        /// assumed absolute. `RigPose.cs` established why: Unity's
        /// all-zero muscle pose is a RELAXED pose, and the first
        /// version of that probe asserted the arms should come out
        /// horizontal. They do not, they should not, and a gate built
        /// on that premise would fail every correct avatar.
        /// </summary>
        private static JsonObj SweepFacts(GameObject root,
                                          Animator animator,
                                          SweepStep[] steps,
                                          HandPlan plan)
        {
            var facts = new JsonObj();
            if (animator == null || animator.avatar == null
                || !animator.avatar.isHuman)
            {
                return facts.Set("checked", false)
                            .Set("reason", "no humanoid Avatar");
            }

            var all = root.GetComponentsInChildren<Transform>(true);
            var savedPos = new List<Vector3>();
            var savedRot = new List<Quaternion>();
            foreach (var node in all)
            {
                savedPos.Add(node.localPosition);
                savedRot.Add(node.localRotation);
            }

            HumanPoseHandler handler = null;
            var rows = new List<JsonObj>();
            try
            {
                handler = new HumanPoseHandler(animator.avatar,
                    root.transform);
                var pose = new HumanPose();
                handler.GetHumanPose(ref pose);
                var restMuscles = (float[])pose.muscles.Clone();
                var restPositions = Endpoints(animator);

                Dictionary<string, Quaternion> restLocal = null;
                Dictionary<string, Vector3> restDistal = null;
                ResetState resetBefore = null, resetAfter = null;
                foreach (var step in steps)
                {
                    // twist-helpers-1: an angle-targeted step is SOLVED
                    // first (its own SetHumanPose calls), then driven below
                    // through the same path as every other step
                    List<AngleSolveRecord> angleSolves = null;
                    var extra = step.Extra;
                    if (step.Angles != null && step.Angles.Length > 0)
                    {
                        angleSolves = SolveAngleStep(handler, pose, restMuscles, step.Angles);
                        var solvedDrives = new List<MuscleDrive>();
                        foreach (var rec in angleSolves)
                            if (rec.Drive) solvedDrives.Add(new MuscleDrive {
                                Contains = rec.MuscleName, Value = (float)rec.Value });
                        extra = solvedDrives.ToArray();
                    }
                    for (var i = 0; i < pose.muscles.Length; i++)
                    {
                        pose.muscles[i] = restMuscles[i];
                    }
                    var driven = 0;
                    var digitsDriven = new List<string>();
                    if (!string.IsNullOrEmpty(step.MuscleContains))
                    {
                        var n = DriveMuscles(pose,
                            step.MuscleContains, step.Value);
                        driven += n;
                        NoteDigit(digitsDriven, step.MuscleContains, n);
                    }
                    if (extra != null)
                    {
                        foreach (var drive in extra)
                        {
                            var n = DriveMuscles(pose,
                                drive.Contains, drive.Value);
                            driven += n;
                            NoteDigit(digitsDriven, drive.Contains, n);
                        }
                    }
                    // limb-runtime-2: WHICH REST-MATRIX CASE this step is.
                    // Every sweep step resets bodyRotation before
                    // SetHumanPose; the step that drives nothing is the
                    // matrix's `roundtrip.bodyrotation_reset`, and it is
                    // neither the imported bind nor the zero-muscle neutral.
                    var stepCase = driven == 0 ? CaseRoundtripBodyRotationReset
                                               : CaseDrivenBodyRotationReset;
                    pose.bodyRotation = Quaternion.identity;
                    handler.SetHumanPose(ref pose);
                    RecordPoseTransforms(new JsonObj()
                        .Set("source", "sweep")
                        .Set("sweep", step.Sweep)
                        .Set("case", stepCase));
                    RecordRuntimeMesh(new JsonObj()
                        .Set("source", "sweep")
                        .Set("sweep", step.Sweep)
                        .Set("case", stepCase));

                    var row = new JsonObj()
                        .Set("sweep", step.Sweep)
                        .Set("case", stepCase)
                        .Set("muscle_group",
                            step.MuscleContains ?? "(rest)")
                        .Set("muscle_value", step.Value)
                        // HOW MANY MUSCLES THIS STEP ACTUALLY DROVE.
                        // A landmark that did not move is ambiguous
                        // between "the rig cannot" and "the step
                        // asked nothing"; this number separates them.
                        .Set("muscles_driven", driven);
                    if (driven == 0)
                    {
                        row.Set("case_note", "this step drives no muscle and resets bodyRotation to "
                            + "identity before SetHumanPose: it is rest_matrix case "
                            + CaseRoundtripBodyRotationReset + ", NOT the imported bind ("
                            + CaseBindImported + ", the dumps' rest row) and NOT the zero-muscle "
                            + "neutral (" + CaseNeutralZeroMuscles + ")");
                    }
                    // WHICH PLANNED DIGITS this step drove, by name, and
                    // what each one did: the summed rotation of its three
                    // joints from the Unity rest (the first step) and where
                    // its Distal bone went. A digit the plan requires that
                    // is absent here, or present and still, is a failure
                    // `factory.motion.handprobe.evaluate` can name.
                    // twist-helpers-1: the angles this pose ACHIEVED, per side,
                    // from the bones (factory.motion.achieved's definitions),
                    // so no label is ever read as a measurement
                    var achievedNow = new double[2][];
                    for (var s = 0; s < 2; s++) achievedNow[s] = AchievedNow(s);
                    row.Set("achieved", AchievedJson(achievedNow));
                    if (angleSolves != null)
                    {
                        row.Set("angle_solve", AngleSolveJson(angleSolves, achievedNow));
                    }
                    if (step.Sweep == ResetBeforeSweep) resetBefore = ResetSnapshot();
                    if (step.Sweep == ResetAfterSweep) resetAfter = ResetSnapshot();
                    row.SetStrings("digits_driven", digitsDriven);
                    if (restLocal == null)
                    {
                        restLocal = DigitLocalRotations(animator, plan);
                        restDistal = DigitDistalHeads(animator, plan);
                    }
                    row.Set("digits", DigitFacts(animator, plan,
                                                 restLocal, restDistal));
                    var here = Endpoints(animator);
                    foreach (var pair in here)
                    {
                        row.Set(pair.Key, VectorText(pair.Value));
                    }
                    // The displacement FROM REST is the measurement.
                    // An absolute endpoint depends on where the avatar
                    // is standing; the displacement does not.
                    row.Set("wrist_travel_left_m", RoundF(
                        Travel(restPositions, here, "wrist_left"), 5));
                    row.Set("wrist_travel_right_m", RoundF(
                        Travel(restPositions, here, "wrist_right"), 5));
                    row.Set("reach_left_m", RoundF(
                        Span(here, "shoulder_left", "wrist_left"), 5));
                    row.Set("reach_right_m", RoundF(
                        Span(here, "shoulder_right", "wrist_right"), 5));
                    row.Set("mirror_delta_m", RoundF(
                        MirrorDelta(here), 5));
                    // BONE-TIP separation, and it is NOT the pinch
                    // gap. `pad_gap_mm` is a surface-to-surface
                    // distance measured in Blender on real vertices;
                    // this is a distance between two Distal bone
                    // transforms and touches no mesh. The two must
                    // never be quoted as each other. What this CAN
                    // settle is whether the retargeter is able to
                    // bring them together at all.
                    row.Set("thumb_index_tip_left_m", RoundF(
                        Span(here, "thumb_left", "index_left"), 5));
                    row.Set("thumb_index_tip_right_m", RoundF(
                        Span(here, "thumb_right", "index_right"), 5));
                    rows.Add(row);
                }
                facts.Set("checked", true);
                facts.Set("reset_check", ResetCheck(resetBefore, resetAfter));
            }
            catch (Exception exc)
            {
                facts.Set("checked", false)
                     .Set("reason", exc.ToString());
                Errors.Add("while sweeping: " + exc.GetType().Name
                           + ": " + exc.Message);
            }
            finally
            {
                if (handler != null) handler.Dispose();
                // Put the avatar back EXACTLY as it was found.
                for (var i = 0; i < all.Length; i++)
                {
                    all[i].localPosition = savedPos[i];
                    all[i].localRotation = savedRot[i];
                }
            }

            facts.SetObjects("poses", rows);
            facts.Set("pose_count", rows.Count);
            facts.Set("measured_relative_to",
                "the REST pose, never an assumed absolute. Unity's "
                + "all-zero muscle pose is a relaxed pose, not a "
                + "T-pose -- measured, it tracks the rest pose at a "
                + "roughly fixed ~35 degree offset.");
            return facts;
        }

        private static void NoteDigit(List<string> seen, string fragment,
                                      int matched)
        {
            if (matched <= 0 || fragment == null) return;
            foreach (var digit in HumanoidDigits)
            {
                if (fragment.IndexOf(digit, StringComparison.Ordinal) >= 0
                    && !seen.Contains(digit))
                {
                    seen.Add(digit);
                }
            }
        }

        private static Dictionary<string, Quaternion> DigitLocalRotations(
            Animator animator, HandPlan plan)
        {
            var found = new Dictionary<string, Quaternion>();
            foreach (var hand in plan.hands)
                foreach (var digit in hand.digits)
                    foreach (var slot in digit.slots)
                    {
                        HumanBodyBones bone;
                        if (!Enum.TryParse<HumanBodyBones>(slot, out bone))
                            continue;
                        var x = animator.GetBoneTransform(bone);
                        if (x != null) found[slot] = x.localRotation;
                    }
            return found;
        }

        private static Dictionary<string, Vector3> DigitDistalHeads(
            Animator animator, HandPlan plan)
        {
            var found = new Dictionary<string, Vector3>();
            foreach (var hand in plan.hands)
                foreach (var digit in hand.digits)
                {
                    HumanBodyBones bone;
                    if (!Enum.TryParse<HumanBodyBones>(
                            hand.side + digit.name + "Distal", out bone))
                        continue;
                    var x = animator.GetBoneTransform(bone);
                    if (x != null)
                        found[hand.side + "." + digit.name] = x.position;
                }
            return found;
        }

        //: Per planned digit: the rotation of each joint from rest, their
        //: sum (`curl_deg`), and the Distal head's travel. Joint rotation,
        //: not a tip distance, is what separates "this digit moved" from
        //: "a neighbour moved past it".
        private static JsonObj DigitFacts(Animator animator, HandPlan plan,
            Dictionary<string, Quaternion> restLocal,
            Dictionary<string, Vector3> restDistal)
        {
            var facts = new JsonObj();
            var heads = DigitDistalHeads(animator, plan);
            foreach (var hand in plan.hands)
            {
                foreach (var digit in hand.digits)
                {
                    var key = hand.side + "." + digit.name;
                    var joints = new List<string>();
                    var sum = 0f;
                    var complete = true;
                    foreach (var slot in digit.slots)
                    {
                        HumanBodyBones bone;
                        Transform x = null;
                        if (Enum.TryParse<HumanBodyBones>(slot, out bone))
                            x = animator.GetBoneTransform(bone);
                        if (x == null || !restLocal.ContainsKey(slot))
                        {
                            complete = false;
                            joints.Add("null");
                            continue;
                        }
                        var a = Quaternion.Angle(restLocal[slot],
                                                 x.localRotation);
                        sum += a;
                        joints.Add(Q(RoundF(a, 4)));
                    }
                    var row = new JsonObj()
                        .Set("complete", complete)
                        .Set("joint_deg", string.Join(",", joints));
                    if (complete) row.Set("curl_deg", RoundF(sum, 4));
                    if (heads.ContainsKey(key))
                    {
                        row.Set("distal_head", VectorText(heads[key]));
                        if (restDistal.ContainsKey(key))
                        {
                            row.Set("distal_travel_mm", RoundF(1000f
                                * Vector3.Distance(restDistal[key],
                                                   heads[key]), 3));
                        }
                    }
                    facts.Set(key, row);
                }
            }
            return facts;
        }

        //: Drive every muscle whose Unity name contains `fragment`,
        //: and return HOW MANY were driven. The count is the whole
        //: point: the caller cannot otherwise tell a rig that will not
        //: move from a step that asked nothing to.
        private static int DriveMuscles(HumanPose pose,
                                        string fragment, float value)
        {
            var driven = 0;
            for (var i = 0; i < pose.muscles.Length; i++)
            {
                if (HumanTrait.MuscleName[i].IndexOf(
                        fragment, StringComparison.Ordinal) >= 0)
                {
                    pose.muscles[i] = value;
                    driven++;
                }
            }
            return driven;
        }

        private static Dictionary<string, Vector3> Endpoints(
            Animator animator)
        {
            var wanted = new Dictionary<string, HumanBodyBones>
            {
                { "shoulder_left", HumanBodyBones.LeftUpperArm },
                { "shoulder_right", HumanBodyBones.RightUpperArm },
                { "elbow_left", HumanBodyBones.LeftLowerArm },
                { "elbow_right", HumanBodyBones.RightLowerArm },
                { "wrist_left", HumanBodyBones.LeftHand },
                { "wrist_right", HumanBodyBones.RightHand },
                { "index_left", HumanBodyBones.LeftIndexDistal },
                { "index_right", HumanBodyBones.RightIndexDistal },
                // THE THUMB, which this probe has never looked at.
                // The campaign's whole question is whether the thumb
                // pad can reach the index pad, and the instrument
                // sampled only the index.
                { "thumb_left", HumanBodyBones.LeftThumbDistal },
                { "thumb_right", HumanBodyBones.RightThumbDistal },
                { "middle_left", HumanBodyBones.LeftMiddleDistal },
                { "middle_right", HumanBodyBones.RightMiddleDistal },
                { "ring_left", HumanBodyBones.LeftRingDistal },
                { "ring_right", HumanBodyBones.RightRingDistal },
                { "little_left", HumanBodyBones.LeftLittleDistal },
                { "little_right", HumanBodyBones.RightLittleDistal },
                { "head", HumanBodyBones.Head },
            };
            var found = new Dictionary<string, Vector3>();
            foreach (var pair in wanted)
            {
                var transform = animator.GetBoneTransform(pair.Value);
                if (transform != null)
                {
                    found[pair.Key] = transform.position;
                }
            }
            return found;
        }

        private static float Travel(
            Dictionary<string, Vector3> from,
            Dictionary<string, Vector3> to, string key)
        {
            if (!from.ContainsKey(key) || !to.ContainsKey(key))
            {
                return -1f;
            }
            return Vector3.Distance(from[key], to[key]);
        }

        private static float Span(Dictionary<string, Vector3> points,
                                  string a, string b)
        {
            if (!points.ContainsKey(a) || !points.ContainsKey(b))
            {
                return -1f;
            }
            return Vector3.Distance(points[a], points[b]);
        }

        /// <summary>
        /// How far the two wrists are from being each other's mirror.
        ///
        /// MEASURED IN THE AVATAR'S OWN FRAME, about the root, so an
        /// avatar standing off-origin does not read as asymmetric.
        /// </summary>
        private static float MirrorDelta(
            Dictionary<string, Vector3> points)
        {
            if (!points.ContainsKey("wrist_left")
                || !points.ContainsKey("wrist_right")
                || !points.ContainsKey("head"))
            {
                return -1f;
            }
            var centreX = points["head"].x;
            var left = points["wrist_left"];
            var right = points["wrist_right"];
            var mirrored = new Vector3(
                2f * centreX - right.x, right.y, right.z);
            return Vector3.Distance(left, mirrored);
        }

        private static string VectorText(Vector3 v)
        {
            return Q(v.x) + "," + Q(v.y) + "," + Q(v.z);
        }

        // ==================================================================
        // THE REST MATRIX (limb-runtime-2). Gary's review of limb-runtime-1:
        // "Do not call the existing bodyRotation-reset sweep untouched
        // neutral. Separate: imported bind; Get/SetHumanPose with muscles,
        // bodyPosition and bodyRotation preserved; zero-muscle neutral;
        // deliberately driven poses."
        //
        // Measured on e98e90a6, the sweep's `unity.rest` step -- which drives
        // NO muscle and resets bodyRotation to identity before SetHumanPose --
        // left UpperArm 45.6 deg and LowerArm 61.3 deg from the imported bind
        // about their own axes, the LowerArm head 9 mm away, and Hand, Hips
        // and Chest unchanged. Nothing in that one step could say which of
        // its ingredients produced the roll: the Get/Set round trip itself,
        // the bodyRotation reset, or the handler's own idea of the bind.
        //
        // So the probe applies FOUR labelled cases, in this order, each put
        // back to the imported bind before the next, and records every one in
        // BOTH dumps (pose transforms and runtime mesh) beside the HumanPose
        // it handed the handler (bodyPosition, bodyRotation, the seven arm
        // muscles per side):
        //
        //   1. bind.imported                the scene as imported; NO handler
        //                                   call. This IS the dumps' `rest`
        //                                   row, recorded before any handler
        //                                   existed; it is VERIFIED here
        //                                   against a snapshot of that row and
        //                                   referenced, never duplicated.
        //   2. roundtrip.preserved          GetHumanPose, SetHumanPose of the
        //                                   SAME struct: muscles, bodyPosition
        //                                   and bodyRotation untouched.
        //   3. roundtrip.bodyrotation_reset GetHumanPose, bodyRotation =
        //                                   identity, SetHumanPose -- exactly
        //                                   the sweep's `unity.rest` step,
        //                                   which keeps its name and is now
        //                                   labelled with this case.
        //   4. neutral.zero_muscles         GetHumanPose, every muscle 0,
        //                                   bodyPosition and bodyRotation
        //                                   preserved, SetHumanPose.
        //
        // The report carries a per-case summary of the arm chain (rotation
        // from the bind, head displacement). The per-bone answer with the
        // roll fraction about each bone's own axis is the reader's:
        // `factory.motion.handprobe.rest_matrix` on the transforms dump.
        // ==================================================================

        private const string CaseBindImported = "bind.imported";
        private const string CaseRoundtripPreserved = "roundtrip.preserved";
        private const string CaseRoundtripBodyRotationReset = "roundtrip.bodyrotation_reset";
        private const string CaseNeutralZeroMuscles = "neutral.zero_muscles";
        //: every deliberately driven pose the probe applies (sweep steps and
        //: pinch refined starts) resets bodyRotation the way the rest step does
        private const string CaseDrivenBodyRotationReset = "driven.bodyrotation_reset";

        //: the seven arm muscles per side, by EXACT HumanTrait name
        private static readonly string[] ArmMuscleSuffixes =
        {
            "Arm Down-Up", "Arm Front-Back", "Arm Twist In-Out", "Forearm Stretch",
            "Forearm Twist In-Out", "Hand Down-Up", "Hand In-Out",
        };
        private static readonly string[] ArmChainSegments = { "UpperArm", "LowerArm", "Hand" };
        private static readonly string[] BodySides = { "Left", "Right" };

        //: what the handler holds for the arm: a muscle the trait table lacks
        //: is recorded as such, never skipped
        private static JsonObj ArmMuscles(HumanPose pose)
        {
            var o = new JsonObj();
            foreach (var side in BodySides)
            {
                foreach (var suffix in ArmMuscleSuffixes)
                {
                    var name = side + " " + suffix;
                    var i = MuscleNamed(name);
                    if (i < 0 || pose.muscles == null || i >= pose.muscles.Length)
                        o.Set(name, "UNMEASURED: no such muscle");
                    else
                        o.Set(name, RoundF(pose.muscles[i], 6));
                }
            }
            return o;
        }

        //: bodyPosition, bodyRotation and the arm muscles of one HumanPose
        private static JsonObj HumanPoseJson(HumanPose pose)
        {
            return new JsonObj()
                .SetRaw("body_position", Vec3Text(pose.bodyPosition))
                .Set("body_rotation", QuatText(pose.bodyRotation))
                .Set("muscle_count", pose.muscles == null ? 0 : pose.muscles.Length)
                .Set("arm_muscles", ArmMuscles(pose));
        }

        //: pure. One arm-chain bone's row for a rest-matrix case: its world
        //: rotation from the bind and how far its head moved. The AXIS of that
        //: rotation against the bone's own axis is the reader's figure
        //: (factory.motion.handprobe.rest_matrix), not this row's.
        private static JsonObj RestCaseRow(string slot, string bone, Quaternion bindRot, Vector3 bindPos,
                                           Quaternion nowRot, Vector3 nowPos)
        {
            return new JsonObj()
                .Set("slot", slot)
                .Set("bone", bone)
                // double precision: Quaternion.Angle printed B9's 0.102 deg as 0
                .SetRaw("delta_from_bind_deg", PreciseAngle.Deg(bindRot, nowRot).ToString("0.######", System.Globalization.CultureInfo.InvariantCulture))
                .Set("head_moved_mm", RoundF(1000f * Vector3.Distance(bindPos, nowPos), 4))
                .Set("bind_rotation", QuatText(bindRot))
                .Set("rotation", QuatText(nowRot))
                .SetRaw("bind_position", Vec3Text(bindPos))
                .SetRaw("position", Vec3Text(nowPos));
        }

        //: every transform under the root as found, and the means to put it
        //: back EXACTLY -- the rule SweepFacts and PinchFacts follow inline
        private sealed class LocalSnapshot
        {
            private readonly Transform[] _all;
            private readonly Vector3[] _pos;
            private readonly Quaternion[] _rot;

            public LocalSnapshot(GameObject root)
            {
                _all = root.GetComponentsInChildren<Transform>(true);
                _pos = _all.Select(t => t.localPosition).ToArray();
                _rot = _all.Select(t => t.localRotation).ToArray();
            }

            public void Restore()
            {
                for (var i = 0; i < _all.Length; i++)
                {
                    _all[i].localPosition = _pos[i];
                    _all[i].localRotation = _rot[i];
                }
            }

            public float MaxLocalRotationDeg()
            {
                var worst = 0f;
                for (var i = 0; i < _all.Length; i++)
                    worst = Math.Max(worst, Quaternion.Angle(_rot[i], _all[i].localRotation));
                return worst;
            }

            public float MaxLocalPositionMm()
            {
                var worst = 0f;
                for (var i = 0; i < _all.Length; i++)
                    worst = Math.Max(worst, 1000f * Vector3.Distance(_pos[i], _all[i].localPosition));
                return worst;
            }
        }

        //: a fresh, complete dump label for one rest-matrix case (each dump
        //: mutates the label it is given, so the two dumps never share one)
        private static JsonObj RestCaseLabel(string name, int order, string what, JsonObj applied, JsonObj slots)
        {
            return new JsonObj()
                .Set("source", "rest_matrix")
                .Set("case", name)
                .Set("order", order)
                .Set("what", what)
                .Set("human_pose_applied", applied)
                .Set("arm_chain_slots", slots);
        }

        private static JsonObj RestMatrixFacts(GameObject root, Animator animator)
        {
            var facts = new JsonObj()
                .SetStrings("cases_in_order", new[]
                {
                    CaseBindImported, CaseRoundtripPreserved,
                    CaseRoundtripBodyRotationReset, CaseNeutralZeroMuscles,
                })
                .Set("rows_in_dumps", "source \"rest\" (case " + CaseBindImported + ") and source "
                     + "\"rest_matrix\" with a \"case\" field, in the pose-transforms and runtime-mesh dumps")
                .Set("restored_between_cases", true);
            if (animator == null || animator.avatar == null || !animator.avatar.isHuman)
            {
                return facts.Set("checked", false).Set("reason", "no humanoid Avatar");
            }

            // the arm chain, by Humanoid slot, as Unity mapped it
            var chain = new List<KeyValuePair<string, Transform>>();
            var slots = new JsonObj();
            foreach (var side in BodySides)
            {
                foreach (var seg in ArmChainSegments)
                {
                    var slot = side + seg;
                    HumanBodyBones hb;
                    var t = Enum.TryParse<HumanBodyBones>(slot, out hb)
                        ? animator.GetBoneTransform(hb) : null;
                    slots.Set(slot, t == null ? null : t.name);
                    if (t != null) chain.Add(new KeyValuePair<string, Transform>(slot, t));
                }
            }
            facts.Set("arm_chain_slots", slots);
            var bindRot = chain.Select(c => c.Value.rotation).ToArray();
            var bindPos = chain.Select(c => c.Value.position).ToArray();

            // 1. bind.imported: the dumps' rest row. VERIFIED, not duplicated.
            var snapshot = new LocalSnapshot(root);
            var drift = PoseRestDrift();
            var bind = new JsonObj()
                .Set("order", 1)
                .Set("handler_calls", 0)
                .Set("recorded_as", "the dumps' `rest` row (source \"rest\"), written before any "
                     + "HumanPoseHandler was constructed")
                .Set("duplicated", false);
            if (drift == null)
            {
                bind.Set("verified_against_rest_row", false)
                    .Set("reason", "no rest snapshot: BeginPoseTransforms did not run");
            }
            else
            {
                bind.Set("verified_against_rest_row", true)
                    .Set("drift_from_rest_row", drift)
                    // Unity's Quaternion/Vector3 equality is within its own
                    // epsilon; the drift figures above are the exact numbers
                    .Set("identical_to_rest_row", PoseRestDriftIsZero());
            }
            facts.Set(CaseBindImported, bind);

            HumanPoseHandler handler = null;
            var cases = new List<JsonObj>();
            try
            {
                handler = new HumanPoseHandler(animator.avatar, root.transform);
                var asRead = new HumanPose();
                handler.GetHumanPose(ref asRead);
                // the read itself must move nothing; that is measured, not assumed
                facts.Set("handler_reads_bind_as", HumanPoseJson(asRead))
                     .Set("gethumanpose_moved_max_local_deg", RoundF(snapshot.MaxLocalRotationDeg(), 6))
                     .Set("gethumanpose_moved_max_local_mm", RoundF(snapshot.MaxLocalPositionMm(), 6));

                for (var k = 0; k < 3; k++)
                {
                    var pose = new HumanPose();
                    handler.GetHumanPose(ref pose);
                    string name, what;
                    if (k == 0)
                    {
                        name = CaseRoundtripPreserved;
                        what = "GetHumanPose then SetHumanPose of the SAME struct: muscles, "
                               + "bodyPosition and bodyRotation preserved";
                    }
                    else if (k == 1)
                    {
                        name = CaseRoundtripBodyRotationReset;
                        what = "GetHumanPose, bodyRotation = identity, SetHumanPose: exactly what "
                               + "the sweep's unity.rest step does (muscles and bodyPosition as read)";
                        pose.bodyRotation = Quaternion.identity;
                    }
                    else
                    {
                        name = CaseNeutralZeroMuscles;
                        what = "GetHumanPose, every muscle = 0, bodyPosition and bodyRotation "
                               + "preserved, SetHumanPose";
                        for (var i = 0; i < pose.muscles.Length; i++) pose.muscles[i] = 0f;
                    }
                    var order = k + 2;
                    var applied = HumanPoseJson(pose);
                    handler.SetHumanPose(ref pose);
                    var readBack = new HumanPose();
                    handler.GetHumanPose(ref readBack);

                    RecordPoseTransforms(RestCaseLabel(name, order, what, applied, slots));
                    RecordRuntimeMesh(RestCaseLabel(name, order, what, applied, slots));

                    var rows = new List<JsonObj>();
                    for (var c = 0; c < chain.Count; c++)
                    {
                        rows.Add(RestCaseRow(chain[c].Key, chain[c].Value.name, bindRot[c], bindPos[c],
                                             chain[c].Value.rotation, chain[c].Value.position));
                    }
                    var movedDeg = snapshot.MaxLocalRotationDeg();
                    var movedMm = snapshot.MaxLocalPositionMm();
                    // put the avatar back EXACTLY before the next case, and
                    // record that the restore took
                    snapshot.Restore();
                    cases.Add(new JsonObj()
                        .Set("case", name)
                        .Set("order", order)
                        .Set("what", what)
                        .Set("human_pose_applied", applied)
                        .Set("human_pose_read_back", HumanPoseJson(readBack))
                        .SetObjects("arm_chain", rows)
                        .Set("max_local_rotation_from_bind_deg", RoundF(movedDeg, 4))
                        .Set("max_local_position_from_bind_mm", RoundF(movedMm, 4))
                        .Set("restored_max_local_deg", RoundF(snapshot.MaxLocalRotationDeg(), 6))
                        .Set("restored_max_local_mm", RoundF(snapshot.MaxLocalPositionMm(), 6)));
                }
                facts.Set("checked", true);
            }
            catch (Exception exc)
            {
                facts.Set("checked", false).Set("reason", exc.ToString());
                Errors.Add("while applying the rest matrix: " + exc.GetType().Name + ": " + exc.Message);
            }
            finally
            {
                if (handler != null) handler.Dispose();
                snapshot.Restore();
            }
            facts.SetObjects("cases", cases);
            facts.Set("reader", "factory.motion.handprobe.rest_matrix(<report>-pose-transforms.json): per bone "
                 + "per case the rotation from bind.imported in degrees, its axis against the bone's own axis, "
                 + "the head displacement, and the HumanPose each case applied");
            return facts;
        }

        //: limb-runtime-2. Strictly no pose bone has moved from the rest row.
        private static bool PoseRestDriftIsZero()
        {
            if (_poseBones == null || _poseRestRot == null || _poseRestPos == null) return false;
            for (var i = 0; i < _poseBones.Count; i++)
            {
                if (_poseBones[i].rotation != _poseRestRot[i]) return false;
                if (_poseBones[i].position != _poseRestPos[i]) return false;
            }
            return true;
        }

        // ==================================================================
        // THE RUNTIME SURFACE (limb-runtime-1): what Unity's own skinning
        // puts on screen, beside what the solver's linear blend says.
        //
        // Every limb gate so far has judged the SOLVER: bones, muscles, and
        // a linear-blend skin the probe computes itself (`Skinner`). What a
        // wearer sees is `SkinnedMeshRenderer`'s skin -- blend shapes,
        // whatever bake frame the renderer resolves, and any constraint the
        // runtime drives. The two were never compared, and when BakeMesh
        // was tried as the pinch surface it was ~100x wrong BOTH ways
        // (docs/r14/evidence/replay-r1/pinch-frame-false-green.json):
        // BakeMesh(m, true) with the renderer TRS put the pads 100x small,
        // BakeMesh(m, false) with localToWorldMatrix put them 100x large,
        // because the import scale sits on the armature PARENT.
        //
        // So this file does not decide which bake frame is right. At rest
        // and after EVERY pose the probe applies it records, for the limb
        // vertex set, BOTH bakes exactly as Unity returns them, the control
        // linear blend in world space, and every matrix a reader could need
        // to relate them: renderer, root, root bone, their scales and every
        // scaled ancestor. `factory.motion.runtimemesh` finds the transform
        // that reproduces the control at rest within 0.01 mm and reports it;
        // a frame nothing reproduces is UNMEASURED, never guessed.
        //
        // Blend shapes are a CONTROL for the reader: at rest one bake with
        // every weight at 0 and one with exactly one shape at 100, beside
        // that shape's own delta, so the reader can prove it reads the bake
        // in the frame it claims. Weights are restored and never otherwise
        // touched.
        //
        // Helpers are NEVER posed by hand. After SetHumanPose the helper
        // transforms are READ, with their VRC constraint components' state
        // through reflection (a project without the VRC SDK still compiles
        // this file), so a helper that did not follow its source is a
        // recorded fact about the runtime, not a hidden one about the probe.
        // ==================================================================

        [Serializable]
        public class HandPlanMuscle
        {
            //: an EXACT HumanTrait.MuscleName; driven through the same
            //: substring path as every other step, so the muscle census
            //: warns when it matches nothing
            public string name;
            public float value;
        }

        //: One planned limb step. `muscles` is an ARRAY of {name, value}
        //: and not an object keyed by name because JsonUtility cannot
        //: deserialise a dictionary (Manifest.cs, human_bones, same reason).
        [Serializable]
        public class HandPlanLimbStep
        {
            public string sweep;
            public HandPlanMuscle[] muscles;
        }

        [Serializable]
        public class HandPlanHelper
        {
            public string bone;
            public string source;
            public float weight;
            public string axes;
            public bool local;
            //: twist-helpers-1: "rotation" (also when absent, the plans
            //: written before aim helpers existed) or "aim"; an aim helper
            //: rolls with `up_object`
            public string kind;
            public string up_object;
            public string world_up;
        }

        [Serializable]
        public class HandPlanLimb
        {
            //: the Humanoid slots whose dominant-weighted vertices ARE the
            //: limb surface; empty means derive from the hands
            public string[] humanoid_slots;
            public HandPlanHelper[] helpers;
            //: 1 records every limb vertex; n records every nth (0 = 1)
            public int vertex_stride;
        }

        //: pure. The Humanoid slots whose dominant-weighted vertices are the
        //: limb surface: the plan's own list when it carries one, otherwise
        //: UpperArm, LowerArm, Hand and every planned digit slot, per side.
        private static List<string> LimbSlotNames(HandPlan plan)
        {
            var slots = new List<string>();
            if (plan.limb != null && plan.limb.humanoid_slots != null
                && plan.limb.humanoid_slots.Length > 0)
            {
                foreach (var s in plan.limb.humanoid_slots)
                    if (!string.IsNullOrEmpty(s) && !slots.Contains(s)) slots.Add(s);
                return slots;
            }
            if (plan.hands == null) return slots;
            foreach (var hand in plan.hands)
            {
                foreach (var seg in new[] { "UpperArm", "LowerArm", "Hand" })
                {
                    var s = hand.side + seg;
                    if (!slots.Contains(s)) slots.Add(s);
                }
                if (hand.digits == null) continue;
                foreach (var digit in hand.digits)
                {
                    if (digit.slots == null) continue;
                    foreach (var s in digit.slots)
                        if (!string.IsNullOrEmpty(s) && !slots.Contains(s)) slots.Add(s);
                }
            }
            return slots;
        }

        //: pure. Vertex ids whose DOMINANT bone is one of `limbBones`, every
        //: `stride`th of them in index order. Unity sorts the four influences
        //: by weight, so boneIndex0 is the dominant one -- the same rule the
        //: pinch pads use. A vertex with weight0 = 0 has no dominant bone.
        private static List<int> DominantVertexSet(BoneWeight[] weights, HashSet<int> limbBones, int stride)
        {
            var ids = new List<int>();
            if (weights == null || limbBones == null) return ids;
            if (stride < 1) stride = 1;
            var n = 0;
            for (var v = 0; v < weights.Length; v++)
            {
                var w = weights[v];
                if (w.weight0 <= 0f || !limbBones.Contains(w.boneIndex0)) continue;
                if (n++ % stride == 0) ids.Add(v);
            }
            return ids;
        }

        //: pure. Vertex ids with ANY positive weight on bone index `bone`
        //: (twist-helpers-1: the vertices a helper can move at all).
        private static List<int> WeightedVertexSet(BoneWeight[] weights, int bone)
        {
            var ids = new List<int>();
            if (weights == null || bone < 0) return ids;
            for (var v = 0; v < weights.Length; v++)
            {
                var w = weights[v];
                if ((w.weight0 > 0f && w.boneIndex0 == bone) || (w.weight1 > 0f && w.boneIndex1 == bone)
                    || (w.weight2 > 0f && w.boneIndex2 == bone) || (w.weight3 > 0f && w.boneIndex3 == bone))
                    ids.Add(v);
            }
            return ids;
        }

        //: pure. Linear-blend positions of the listed vertices: sum over the
        //: four influences of w_i * (skin[b_i] * v), where skin[b] is the
        //: caller's bone_l2w[b] * bindpose[b]. The same arithmetic as
        //: `Skinner`, on arrays, so it can be run offline against an
        //: analytic answer; a zero weight contributes nothing.
        private static Vector3[] LinearBlend(Vector3[] src, BoneWeight[] bw, Matrix4x4[] skin, IList<int> ids)
        {
            var count = ids == null ? src.Length : ids.Count;
            var outP = new Vector3[count];
            for (var k = 0; k < count; k++)
            {
                var i = ids == null ? k : ids[k];
                var w = bw[i];
                var v = src[i];
                var r = Vector3.zero;
                if (w.weight0 > 0f) r += w.weight0 * skin[w.boneIndex0].MultiplyPoint3x4(v);
                if (w.weight1 > 0f) r += w.weight1 * skin[w.boneIndex1].MultiplyPoint3x4(v);
                if (w.weight2 > 0f) r += w.weight2 * skin[w.boneIndex2].MultiplyPoint3x4(v);
                if (w.weight3 > 0f) r += w.weight3 * skin[w.boneIndex3].MultiplyPoint3x4(v);
                outP[k] = r;
            }
            return outP;
        }

        //: pure. "[x,y,z,x,y,z,...]" of the listed vertices (all when `ids`
        //: is null), each coordinate quantised the way TransformRow is (Q,
        //: 1e-6): a re-export that changed nothing cannot move the file.
        private static string PositionsJson(Vector3[] pos, IList<int> ids)
        {
            var sb = new System.Text.StringBuilder("[");
            var count = ids == null ? pos.Length : ids.Count;
            for (var k = 0; k < count; k++)
            {
                var p = pos[ids == null ? k : ids[k]];
                if (k > 0) sb.Append(',');
                sb.Append(Q(p.x)).Append(',').Append(Q(p.y)).Append(',').Append(Q(p.z));
            }
            return sb.Append(']').ToString();
        }

        private static string Vec3Text(Vector3 v)
        {
            return "[" + Q(v.x) + "," + Q(v.y) + "," + Q(v.z) + "]";
        }

        //: pure. One helper's row: how far it turned from its rest world
        //: rotation, how far its source turned, and the ratio a constraint
        //: of `weight` should produce. `ratio` is NOT a verdict: a helper
        //: constrained on one axis in local space turns less than its source
        //: does in world space, and the reader judges against the declared
        //: axes. A source that did not move leaves the ratio unmeasured.
        private static JsonObj HelperRow(string name, Quaternion rest, Quaternion now,
                                         string source, Quaternion sourceRest, Quaternion sourceNow,
                                         float weight)
        {
            var delta = Quaternion.Angle(rest, now);
            var sourceDelta = Quaternion.Angle(sourceRest, sourceNow);
            var row = new JsonObj()
                .Set("name", name)
                .Set("rest_rotation", QuatText(rest))
                .Set("pose_rotation", QuatText(now))
                .Set("delta_deg", RoundF(delta, 4))
                .Set("source_bone", source)
                .Set("source_rest_rotation", QuatText(sourceRest))
                .Set("source_pose_rotation", QuatText(sourceNow))
                .Set("source_delta_deg", RoundF(sourceDelta, 4))
                .Set("declared_weight", RoundF(weight, 4));
            if (sourceDelta > 1e-3f)
                row.Set("delta_over_source", RoundF(delta / sourceDelta, 4));
            else
                row.Set("delta_over_source", "UNMEASURED: the source did not move");
            return row;
        }

        //: pure. The plan's limb steps as sweep steps: every muscle is an
        //: `Extra` drive, so DriveMuscles counts it and MuscleCensus warns
        //: when a name matches nothing. A step with no muscles is kept --
        //: it measures the rest through the same path and reports
        //: muscles_driven = 0, which is what makes an empty step visible.
        private static SweepStep[] LimbSweepSteps(HandPlanLimbStep[] steps)
        {
            var outS = new List<SweepStep>();
            if (steps == null) return outS.ToArray();
            foreach (var step in steps)
            {
                if (step == null || string.IsNullOrEmpty(step.sweep)) continue;
                var drives = new List<MuscleDrive>();
                if (step.muscles != null)
                    foreach (var m in step.muscles)
                        if (m != null && !string.IsNullOrEmpty(m.name))
                            drives.Add(new MuscleDrive { Contains = m.name, Value = m.value });
                outS.Add(new SweepStep { Sweep = step.sweep, MuscleContains = null,
                                         Value = 0f, Extra = drives.ToArray() });
            }
            return outS.ToArray();
        }

        private sealed class RuntimeRenderer
        {
            public SkinnedMeshRenderer Smr;
            public string Path;
            public List<int> Ids;
            public Vector3[] Src;
            public BoneWeight[] Bw;
            public Matrix4x4[] Bind;
            public List<int> LimbBones;
            public string BlendControl;
            //: twist-helpers-1: per declared helper, the vertices with ANY
            //: weight on it and its index in this renderer's bones[]
            public Dictionary<string, List<int>> HelperIds;
            public Dictionary<string, int> HelperBone;
        }

        private sealed class RuntimeHelper
        {
            public string Name;
            public string SourceName;
            public Transform Bone;
            public Transform Source;
            public float Weight;
            public string Axes;
            public bool Local;
            public Quaternion RestBone;
            public Quaternion RestSource;
            public bool InPoseTransforms;
            // twist-helpers-1
            public string Kind;
            public string UpName;
            public string WorldUp;
            public Transform Up;
            public Quaternion RestUp;
            //: aim: the helper's parent relative to the up-object's carrier at rest
            public Quaternion RestCarrierRel = Quaternion.identity;
            //: the helper's rest LOCAL transform: the influence control
            //: holds the helper here under its parent's CURRENT matrix
            public Vector3 RestLocalPos;
            public Quaternion RestLocalRot;
            public Vector3 RestLocalScale;
            public Matrix4x4 RestWorld;
            //: aim helpers: the aim axis in the helper's rest frame, and the
            //: same world direction in the up object's rest frame (the axis
            //: the up object's roll is measured about); null when degenerate
            public double[] AimLocal;
            public double[] UpRollAxisLocal;
            //: influence, accumulated over every recorded pose
            public int WeightedVertices;
            public int DrivenPoses;
            public double MaxInfluenceMm;
            public double MaxInfluenceWhenDrivenMm;
            public string MaxInfluencePose;
        }

        private sealed class RuntimeJoint
        {
            public string Slot;
            public Transform Bone;
            public Quaternion Rest;
        }

        private static Transform _rtRoot;
        private static List<RuntimeRenderer> _rtRenderers;
        private static List<RuntimeHelper> _rtHelpers;
        private static List<RuntimeJoint> _rtJoints;
        private static List<string> _rtRows;
        private static string _rtRest;
        private static List<string> _rtSlots;
        private static List<string> _rtSlotsUnmapped;
        private static int _rtStride;

        private static Manifest ProbeManifest()
        {
            var manifestPath = Arg("-afManifest");
            if (string.IsNullOrEmpty(manifestPath) || !File.Exists(manifestPath)) return null;
            return JsonUtility.FromJson<Manifest>(File.ReadAllText(manifestPath));
        }

        //: The helpers to READ: the plan's when it names any, else the
        //: manifest's rig.helper_constraints (the same list
        //: HelperConstraints.cs built from). A declared helper whose
        //: transform is absent is recorded as absent, never skipped.
        //: pure. Which declared helpers the probe reads: the plan's when it
        //: names any, else the manifest's -- both kinds, "rotation" and
        //: "aim". A plan row without a kind is a pre-aim plan: rotation. Any
        //: other kind is kept and reported as unsupported, never dropped.
        private static List<HandPlanHelper> DeclaredHelpers(HandPlan plan, Manifest manifest)
        {
            var declared = new List<HandPlanHelper>();
            if (plan != null && plan.limb != null && plan.limb.helpers != null)
                foreach (var h in plan.limb.helpers)
                    if (h != null && !string.IsNullOrEmpty(h.bone))
                    {
                        if (string.IsNullOrEmpty(h.kind)) h.kind = "rotation";
                        declared.Add(h);
                    }
            if (declared.Count == 0 && manifest != null && manifest.rig != null
                && manifest.rig.helper_constraints != null)
                foreach (var h in manifest.rig.helper_constraints)
                    if (h != null && (h.kind == "rotation" || h.kind == "aim") && !string.IsNullOrEmpty(h.bone))
                        declared.Add(new HandPlanHelper { bone = h.bone, source = h.source,
                            weight = h.weight, axes = h.axes, local = h.local, kind = h.kind,
                            up_object = h.up_object, world_up = h.world_up });
            return declared;
        }

        private static List<RuntimeHelper> ResolveHelpers(GameObject root, HandPlan plan)
        {
            var declared = DeclaredHelpers(plan, ProbeManifest());
            var all = root.GetComponentsInChildren<Transform>(true);
            var helpers = new List<RuntimeHelper>();
            foreach (var h in declared)
            {
                var bone = all.FirstOrDefault(t => t.name == h.bone);
                var source = string.IsNullOrEmpty(h.source) ? null : all.FirstOrDefault(t => t.name == h.source);
                var up = string.IsNullOrEmpty(h.up_object) ? null : all.FirstOrDefault(t => t.name == h.up_object);
                if (h.kind != "rotation" && h.kind != "aim")
                    Errors.Add("runtime mesh: helper " + h.bone + " has kind '" + h.kind
                               + "'; the probe reads 'rotation' and 'aim'");
                if (h.kind == "aim" && up == null && h.world_up != "none")
                    Errors.Add("runtime mesh: aim helper " + h.bone + " names up_object '"
                               + h.up_object + "', which is not under the avatar root");
                var rh = new RuntimeHelper
                {
                    Name = h.bone, SourceName = h.source ?? "", Bone = bone, Source = source,
                    Weight = h.weight <= 0f ? 1f : h.weight, Axes = (h.axes ?? "xyz").ToLowerInvariant(),
                    Local = h.local,
                    RestBone = bone != null ? bone.rotation : Quaternion.identity,
                    RestSource = source != null ? source.rotation : Quaternion.identity,
                    InPoseTransforms = bone != null && _poseBones != null && _poseBones.Contains(bone),
                    Kind = h.kind, UpName = h.up_object ?? "", Up = up,
                    WorldUp = string.IsNullOrEmpty(h.world_up) ? "object_up" : h.world_up,
                    RestUp = up != null ? up.rotation : Quaternion.identity,
                };
                if (bone != null && up != null && bone.parent != null && up.parent != null)
                    rh.RestCarrierRel = Quaternion.Inverse(up.parent.rotation) * bone.parent.rotation;
                else if (bone != null && up == null && source != null && bone.parent != null && source.parent != null)
                    // swing-only: the limb it follows (the source's parent) against its own parent
                    rh.RestCarrierRel = Quaternion.Inverse(bone.parent.rotation) * source.parent.rotation;
                if (bone != null)
                {
                    rh.RestLocalPos = bone.localPosition;
                    rh.RestLocalRot = bone.localRotation;
                    rh.RestLocalScale = bone.localScale;
                    rh.RestWorld = bone.localToWorldMatrix;
                }
                if (h.kind == "aim" && bone != null && source != null && up != null)
                {
                    // the axes HelperConstraints.cs gave the constraint, from
                    // the same rest pose (AimAxesAtRest is the SAME function)
                    double[] aimLocal, upLocal;
                    var refused = AimAxesAtRest(D3(bone.position), D4(bone.rotation),
                                                D3(source.position), D3(up.position),
                                                out aimLocal, out upLocal);
                    if (refused == null)
                    {
                        rh.AimLocal = aimLocal;
                        var aimWorld = AchRot(AchQNorm(D4(bone.rotation)), aimLocal);
                        rh.UpRollAxisLocal = AchUnit(AchInvRot(AchQNorm(D4(up.rotation)), aimWorld));
                    }
                    else
                    {
                        Errors.Add("runtime mesh: aim helper " + h.bone + ": " + refused);
                    }
                }
                helpers.Add(rh);
            }
            return helpers;
        }

        private static double[] D3(Vector3 v)
        {
            return new double[] { v.x, v.y, v.z };
        }

        private static double[] D4(Quaternion q)
        {
            return new double[] { q.x, q.y, q.z, q.w };
        }

        //: Called with the scene AS LOADED, after BeginPoseTransforms. Picks
        //: the limb vertex set of every skinned renderer, records the rest
        //: row and the blend-shape control, and restores the weights.
        private static void BeginRuntimeMesh(GameObject root, Animator animator, HandPlan plan)
        {
            _rtRoot = root.transform;
            _rtRows = new List<string>();
            _rtRest = null;
            _rtRenderers = new List<RuntimeRenderer>();
            _rtJoints = new List<RuntimeJoint>();
            _rtSlots = LimbSlotNames(plan);
            _rtSlotsUnmapped = new List<string>();
            _rtStride = plan.limb != null && plan.limb.vertex_stride > 1 ? plan.limb.vertex_stride : 1;
            _rtHelpers = ResolveHelpers(root, plan);

            var limbTransforms = new HashSet<Transform>();
            foreach (var slot in _rtSlots)
            {
                HumanBodyBones hb;
                Transform t = null;
                if (Enum.TryParse<HumanBodyBones>(slot, out hb) && animator != null)
                    t = animator.GetBoneTransform(hb);
                if (t == null) { _rtSlotsUnmapped.Add(slot); continue; }
                limbTransforms.Add(t);
                _rtJoints.Add(new RuntimeJoint { Slot = slot, Bone = t, Rest = t.rotation });
            }
            foreach (var h in _rtHelpers)
                if (h.Bone != null) limbTransforms.Add(h.Bone);

            foreach (var smr in root.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                if (smr.sharedMesh == null) continue;
                var limbBones = new HashSet<int>();
                for (var b = 0; b < smr.bones.Length; b++)
                    if (smr.bones[b] != null && limbTransforms.Contains(smr.bones[b])) limbBones.Add(b);
                if (limbBones.Count == 0) continue;
                var weights = smr.sharedMesh.boneWeights;
                var ids = DominantVertexSet(weights, limbBones, _rtStride);
                if (ids.Count == 0) continue;
                var helperIds = new Dictionary<string, List<int>>();
                var helperBone = new Dictionary<string, int>();
                foreach (var h in _rtHelpers)
                {
                    if (h.Bone == null) continue;
                    var bi = Array.IndexOf(smr.bones, h.Bone);
                    if (bi < 0) continue;
                    helperBone[h.Name] = bi;
                    var weighted = WeightedVertexSet(weights, bi);
                    helperIds[h.Name] = weighted;
                    h.WeightedVertices += weighted.Count;
                }
                _rtRenderers.Add(new RuntimeRenderer
                {
                    Smr = smr, Path = PathOf(root.transform, smr.transform), Ids = ids,
                    Src = smr.sharedMesh.vertices, Bw = weights, Bind = smr.sharedMesh.bindposes,
                    LimbBones = limbBones.OrderBy(b => b).ToList(),
                    HelperIds = helperIds, HelperBone = helperBone,
                });
            }
            if (_rtRenderers.Count == 0)
            {
                Errors.Add("runtime mesh: no skinned vertex under " + root.name
                           + " is dominated by a limb bone (" + string.Join(",", _rtSlots)
                           + "), so the runtime surface cannot be recorded");
                return;
            }
            _rtRest = RuntimeRow(new JsonObj()
                .Set("source", "rest")
                .Set("case", CaseBindImported)
                .Set("what", "the scene as loaded, before the probe applied any muscle pose; "
                     + "no HumanPoseHandler existed yet (rest-matrix case 1, bind.imported)"));
            foreach (var r in _rtRenderers) r.BlendControl = BlendShapeControl(r);
        }

        //: THE READER'S CONTROL. All weights at 0, then exactly one shape at
        //: 100, both baked, beside that shape's own delta from the mesh: the
        //: difference of the two bakes must be that delta carried through
        //: whatever frame the bake is in. Weights are restored in a finally.
        private static string BlendShapeControl(RuntimeRenderer r)
        {
            var mesh = r.Smr.sharedMesh;
            var count = mesh.blendShapeCount;
            var row = new JsonObj().Set("blendshape_count", count);
            if (count == 0)
            {
                return row.Set("measured", false).Set("reason", "the mesh has no blend shape").ToString();
            }
            var saved = new float[count];
            for (var i = 0; i < count; i++) saved[i] = r.Smr.GetBlendShapeWeight(i);
            try
            {
                for (var i = 0; i < count; i++) r.Smr.SetBlendShapeWeight(i, 0f);
                var zero = BakePair(r);
                var frames = mesh.GetBlendShapeFrameCount(0);
                var frameWeight = mesh.GetBlendShapeFrameWeight(0, frames - 1);
                var delta = new Vector3[mesh.vertexCount];
                mesh.GetBlendShapeFrameVertices(0, frames - 1, delta, null, null);
                // the shape's delta carried through the probe's OWN linear
                // blend: LBS is affine per vertex, so blend(v + d) - blend(v)
                // is the world-space delta under exactly the bones and
                // weights the control uses, with no assumption about frames
                var moved = new Vector3[mesh.vertexCount];
                for (var i = 0; i < moved.Length; i++) moved[i] = r.Src[i] + delta[i];
                var skin = SkinMatrices(r);
                var w0 = LinearBlend(r.Src, r.Bw, skin, r.Ids);
                var w1 = LinearBlend(moved, r.Bw, skin, r.Ids);
                var worldDelta = new Vector3[w0.Length];
                for (var k = 0; k < w0.Length; k++) worldDelta[k] = w1[k] - w0[k];
                r.Smr.SetBlendShapeWeight(0, 100f);
                var one = BakePair(r);
                row.Set("measured", true)
                   .Set("shape", mesh.GetBlendShapeName(0))
                   .Set("shape_index", 0)
                   .Set("driven_weight", 100f)
                   .Set("frame_weight", frameWeight)
                   .Set("saved_weights_were_all_zero", saved.All(w => w == 0f))
                   .Set("zero", BakeJson(zero, r.Ids))
                   .Set("one", BakeJson(one, r.Ids))
                   .SetRaw("shape_delta_mesh_space", PositionsJson(delta, r.Ids))
                   .SetRaw("shape_delta_world_lbs", PositionsJson(worldDelta, null))
                   .Set("rule", "the LINEAR part of the bake frame the reader fitted at rest, applied to "
                        + "(one.bake_x - zero.bake_x), must equal shape_delta_world_lbs * (driven_weight / "
                        + "frame_weight); a reader that cannot reproduce this has not found the frame");
            }
            catch (Exception exc)
            {
                row.Set("measured", false).Set("reason", exc.GetType().Name + ": " + exc.Message);
            }
            finally
            {
                for (var i = 0; i < count; i++) r.Smr.SetBlendShapeWeight(i, saved[i]);
            }
            return row.ToString();
        }

        private sealed class BakeResult
        {
            public Vector3[] Scaled;
            public Vector3[] Unscaled;
        }

        //: BOTH bakes, verbatim, from ONE scene state. `useScale` is Unity's
        //: own parameter; which of the two, through which matrix, lands in
        //: world space is the reader's finding and is not decided here.
        private static BakeResult BakePair(RuntimeRenderer r)
        {
            var mesh = new Mesh();
            try
            {
                r.Smr.BakeMesh(mesh, true);
                var scaled = mesh.vertices;
                r.Smr.BakeMesh(mesh, false);
                var unscaled = mesh.vertices;
                return new BakeResult { Scaled = scaled, Unscaled = unscaled };
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(mesh);
            }
        }

        private static JsonObj BakeJson(BakeResult bake, IList<int> ids)
        {
            return new JsonObj()
                .Set("bake_vertex_count", bake.Scaled.Length)
                .SetRaw("bake_scaled", PositionsJson(bake.Scaled, ids))
                .SetRaw("bake_unscaled", PositionsJson(bake.Unscaled, ids));
        }

        private static JsonObj MatrixFacts(RuntimeRenderer r)
        {
            var smr = r.Smr;
            var m = new JsonObj()
                .Set("renderer_local_to_world", MatrixText(smr.transform.localToWorldMatrix))
                .Set("renderer_world_to_local", MatrixText(smr.transform.worldToLocalMatrix))
                .SetRaw("renderer_lossy_scale", Vec3Text(smr.transform.lossyScale))
                .SetRaw("renderer_local_scale", Vec3Text(smr.transform.localScale))
                .Set("root_local_to_world", MatrixText(_rtRoot.localToWorldMatrix))
                .SetRaw("root_lossy_scale", Vec3Text(_rtRoot.lossyScale));
            var parent = smr.transform.parent;
            m.Set("renderer_parent", parent == null ? null : PathOf(_rtRoot, parent))
             .SetRaw("renderer_parent_lossy_scale", parent == null ? null : Vec3Text(parent.lossyScale));
            var rb = smr.rootBone;
            m.Set("root_bone", rb == null ? null : PathOf(_rtRoot, rb))
             .Set("root_bone_local_to_world", rb == null ? null : MatrixText(rb.localToWorldMatrix))
             .SetRaw("root_bone_lossy_scale", rb == null ? null : Vec3Text(rb.lossyScale));
            var rbp = rb == null ? null : rb.parent;
            m.Set("root_bone_parent", rbp == null ? null : PathOf(_rtRoot, rbp))
             .Set("root_bone_parent_local_to_world", rbp == null ? null : MatrixText(rbp.localToWorldMatrix))
             .SetRaw("root_bone_parent_lossy_scale", rbp == null ? null : Vec3Text(rbp.lossyScale));
            // every ancestor of the renderer or the root bone whose LOCAL
            // scale is not 1: the import scale lives on one of these
            var scaled = new List<JsonObj>();
            var seen = new HashSet<Transform>();
            foreach (var start in new[] { smr.transform, rb })
            {
                var walk = start;
                while (walk != null)
                {
                    if (seen.Add(walk) && (walk.localScale - Vector3.one).sqrMagnitude > 1e-12f)
                        scaled.Add(new JsonObj().Set("path", PathOf(_rtRoot, walk))
                                                .SetRaw("local_scale", Vec3Text(walk.localScale))
                                                .SetRaw("lossy_scale", Vec3Text(walk.lossyScale))
                                                .Set("local_to_world", MatrixText(walk.localToWorldMatrix)));
                    if (walk == _rtRoot) break;
                    walk = walk.parent;
                }
            }
            return m.SetObjects("scaled_ancestors", scaled);
        }

        //: VRC constraint state, by TYPE NAME through reflection: the VRC
        //: SDK may be absent from a project this bridge is copied into, and
        //: HelperConstraints.cs is the only file that names those types.
        //: Unity's own RotationConstraint property names are tried too.
        private static List<JsonObj> ConstraintRows(Transform t)
        {
            var rows = new List<JsonObj>();
            if (t == null) return rows;
            foreach (var c in t.GetComponents<Component>())
            {
                if (c == null) continue;
                var type = c.GetType();
                if (type.Name.IndexOf("Constraint", StringComparison.Ordinal) < 0) continue;
                var row = new JsonObj()
                    .Set("component", type.FullName)
                    .Set("target", t.name)
                    .Set("is_active", Reflect(c, "IsActive", "constraintActive"))
                    .Set("locked", Reflect(c, "Locked", "locked"))
                    .Set("weight", Reflect(c, "GlobalWeight", "weight"))
                    .Set("solve_in_local_space", Reflect(c, "SolveInLocalSpace"))
                    .Set("affects_x", Reflect(c, "AffectsRotationX"))
                    .Set("affects_y", Reflect(c, "AffectsRotationY"))
                    .Set("affects_z", Reflect(c, "AffectsRotationZ"))
                    .Set("rotation_at_rest", Reflect(c, "RotationAtRest"))
                    .Set("rotation_offset", Reflect(c, "RotationOffset"));
                var sources = new List<JsonObj>();
                var list = Member(c, "Sources") as System.Collections.IEnumerable;
                if (list != null)
                {
                    foreach (var s in list)
                    {
                        if (s == null) continue;
                        var st = Member(s, "SourceTransform") as Transform;
                        sources.Add(new JsonObj()
                            .Set("source", st == null ? null : st.name)
                            .Set("weight", Reflect(s, "Weight")));
                    }
                }
                rows.Add(row.SetObjects("sources", sources));
            }
            return rows;
        }

        private static object Member(object target, string name)
        {
            if (target == null) return null;
            const BindingFlags FLAGS = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
            var type = target.GetType();
            var prop = type.GetProperty(name, FLAGS);
            if (prop != null && prop.CanRead)
            {
                try { return prop.GetValue(target, null); } catch (Exception) { return null; }
            }
            var field = type.GetField(name, FLAGS);
            if (field != null)
            {
                try { return field.GetValue(target); } catch (Exception) { return null; }
            }
            return null;
        }

        //: the first of `names` the object has, as text; "UNMEASURED" when
        //: it has none, so absence is never read as false or zero
        private static string Reflect(object target, params string[] names)
        {
            foreach (var name in names)
            {
                var type = target.GetType();
                const BindingFlags FLAGS = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
                if (type.GetProperty(name, FLAGS) == null && type.GetField(name, FLAGS) == null) continue;
                var v = Member(target, name);
                if (v == null) return "null";
                if (v is Vector3) return Vec3Text((Vector3)v);
                if (v is Quaternion) return QuatText((Quaternion)v);
                if (v is float) return Q((float)v);
                return Convert.ToString(v, System.Globalization.CultureInfo.InvariantCulture);
            }
            return "UNMEASURED: no such member";
        }

        //: bone_l2w * bindpose for every bone of the renderer, as the scene
        //: stands now -- the matrices `Skinner` builds, as an array.
        private static Matrix4x4[] SkinMatrices(RuntimeRenderer r)
        {
            var bones = r.Smr.bones;
            var skin = new Matrix4x4[bones.Length];
            for (var b = 0; b < bones.Length; b++)
                skin[b] = bones[b] == null ? Matrix4x4.identity
                                           : bones[b].localToWorldMatrix * r.Bind[b];
            return skin;
        }

        //: One complete pose row, serialised. `label` must be complete.
        private static string RuntimeRow(JsonObj label)
        {
            var renderers = new List<JsonObj>();
            foreach (var r in _rtRenderers)
            {
                var bones = r.Smr.bones;
                var skin = SkinMatrices(r);
                var control = LinearBlend(r.Src, r.Bw, skin, r.Ids);
                var bake = BakePair(r);
                var bonesWorld = new List<JsonObj>();
                foreach (var b in r.LimbBones)
                    bonesWorld.Add(new JsonObj().Set("index", b).Set("name", bones[b].name)
                        .Set("local_to_world", MatrixText(bones[b].localToWorldMatrix))
                        .SetRaw("lossy_scale", Vec3Text(bones[b].lossyScale)));
                var shapes = new List<JsonObj>();
                var mesh = r.Smr.sharedMesh;
                for (var i = 0; i < mesh.blendShapeCount; i++)
                    shapes.Add(new JsonObj().Set("name", mesh.GetBlendShapeName(i))
                                            .Set("weight", r.Smr.GetBlendShapeWeight(i)));
                renderers.Add(new JsonObj()
                    .Set("path", r.Path)
                    .Set("bake_vertex_count", bake.Scaled.Length)
                    .SetRaw("bake_scaled", PositionsJson(bake.Scaled, r.Ids))
                    .SetRaw("bake_unscaled", PositionsJson(bake.Unscaled, r.Ids))
                    .SetRaw("control_lbs", PositionsJson(control, null))
                    .Set("matrices", MatrixFacts(r))
                    .SetObjects("bones_world_of_dominant", bonesWorld)
                    .SetObjects("blendshapes", shapes));
            }
            var helpers = new List<JsonObj>();
            var constraints = new List<JsonObj>();
            foreach (var h in _rtHelpers)
            {
                if (h.Bone == null)
                {
                    helpers.Add(new JsonObj().Set("name", h.Name).Set("found", false)
                        .Set("reason", "no transform of that name under the avatar root"));
                    continue;
                }
                var row = HelperRow(h.Name, h.RestBone, h.Bone.rotation, h.SourceName,
                                    h.RestSource, h.Source != null ? h.Source.rotation : h.RestSource,
                                    h.Weight)
                    .Set("found", true)
                    .Set("source_found", h.Source != null)
                    .Set("declared_axes", h.Axes)
                    .Set("declared_local", h.Local)
                    .Set("in_pose_transforms_bones", h.InPoseTransforms)
                    .SetRaw("position", Vec3Text(h.Bone.position))
                    // twist-helpers-1: which kind, and what drives it
                    .Set("kind", h.Kind ?? "")
                    .Set("driver_delta_deg", RoundF(DriverDeltaDeg(h), 4))
                    // the constraint's RESPONSE: the helper against its own
                    // parent (a helper that only rides its parent reads 0)
                    .Set("helper_local_delta_deg",
                         RoundF(Quaternion.Angle(h.RestLocalRot, h.Bone.localRotation), 4));
                if (h.Kind == "aim") row.Set("aim", AimTwistFacts(h));
                helpers.Add(row);
                constraints.AddRange(ConstraintRows(h.Bone));
            }
            var poseName = label.ToString();
            var joints = new List<JsonObj>();
            foreach (var j in _rtJoints)
                joints.Add(new JsonObj().Set("slot", j.Slot)
                    .Set("delta_from_rest_deg", RoundF(Quaternion.Angle(j.Rest, j.Bone.rotation), 4))
                    .Set("rotation", QuatText(j.Bone.rotation))
                    .SetRaw("position", Vec3Text(j.Bone.position)));
            label.SetObjects("renderers", renderers)
                 .SetObjects("helpers", helpers)
                 .SetObjects("constraints", constraints)
                 .SetObjects("limb_joints", joints)
                 .SetObjects("helper_influence", HelperInfluence(poseName));
            return label.ToString();
        }

        private static void RecordRuntimeMesh(JsonObj label)
        {
            if (_rtRows == null || _rtRoot == null || _rtRenderers == null || _rtRenderers.Count == 0) return;
            ConstraintDriver.Solve(_rtRoot.gameObject);
            try
            {
                _rtRows.Add(RuntimeRow(label));
            }
            catch (Exception exc)
            {
                Errors.Add("while recording the runtime surface: " + exc.GetType().Name + ": " + exc.Message);
            }
        }

        //: Writes `<report stem>-runtime-mesh.json` beside the report and
        //: returns the report's pointer to it. Clears the collector.
        private static JsonObj WriteRuntimeMesh()
        {
            var facts = new JsonObj();
            if (_rtRows == null || _rtRoot == null || _rtRenderers == null || _rtRenderers.Count == 0 || _rtRest == null)
            {
                _rtRows = null; _rtRoot = null;
                return facts.Set("recorded", false)
                            .Set("reason", "no limb-dominated skinned vertices were found, or nothing was posed");
            }
            var path = string.IsNullOrEmpty(_testOut) ? null
                : Path.Combine(Path.GetDirectoryName(_testOut),
                               Path.GetFileNameWithoutExtension(_testOut) + "-runtime-mesh.json");
            var renderers = new List<string>();
            var vertexTotal = 0;
            foreach (var r in _rtRenderers)
            {
                var mesh = r.Smr.sharedMesh;
                var bones = new List<JsonObj>();
                foreach (var b in r.LimbBones)
                    bones.Add(new JsonObj().Set("index", b).Set("name", r.Smr.bones[b].name)
                        .Set("path", PathOf(_rtRoot, r.Smr.bones[b]))
                        .Set("bindpose", MatrixText(r.Bind[b])));
                var names = new List<string>();
                for (var i = 0; i < mesh.blendShapeCount; i++) names.Add(mesh.GetBlendShapeName(i));
                vertexTotal += r.Ids.Count;
                renderers.Add(new JsonObj()
                    .Set("path", r.Path)
                    .Set("mesh", mesh.name)
                    .Set("mesh_vertex_count", mesh.vertexCount)
                    .Set("limb_vertex_count", r.Ids.Count)
                    .SetRaw("vertex_ids", "[" + string.Join(",", r.Ids.Select(i => i.ToString())) + "]")
                    .SetObjects("dominant_bones", bones)
                    .SetStrings("blendshape_names", names)
                    .SetRaw("blendshape_control", r.BlendControl)
                    .ToString());
            }
            var helpers = new List<JsonObj>();
            foreach (var h in _rtHelpers)
                helpers.Add(new JsonObj().Set("name", h.Name).Set("source", h.SourceName)
                    .Set("weight", h.Weight).Set("axes", h.Axes).Set("local", h.Local)
                    .Set("found", h.Bone != null).Set("source_found", h.Source != null)
                    .Set("in_pose_transforms_bones", h.InPoseTransforms)
                    .Set("kind", h.Kind ?? "")
                    .Set("up_object", h.UpName ?? "")
                    .Set("world_up", h.WorldUp ?? "")
                    .Set("up_object_found", h.Up != null)
                    .Set("weighted_vertex_count", h.WeightedVertices));
            var influence = HelperInfluenceSummary();
            var body = new JsonObj()
                .Set("schema", "af-unity-runtime-mesh/1")
                .Set("probe_version", ProbeVersion)
                .Set("space", "bake_scaled and bake_unscaled are SkinnedMeshRenderer.BakeMesh(mesh, true / false) "
                     + "vertices EXACTLY as returned, in whatever frame Unity resolves; control_lbs is the "
                     + "probe's linear blend in Unity world metres; every coordinate quantised to 1e-6; "
                     + "the frame of the bakes is the reader's finding (factory.motion.runtimemesh), not this file's")
                .Set("vertex_stride", _rtStride)
                .Set("limb_vertex_count", vertexTotal)
                .SetStrings("limb_slots", _rtSlots)
                .SetStrings("limb_slots_unmapped", _rtSlotsUnmapped)
                .SetObjects("helpers", helpers)
                .Set("helpers_note", "helper rotations are READ after SetHumanPose and never set by the probe; "
                     + "in_pose_transforms_bones says whether the same transform is also a row of the "
                     + "pose-transforms dump (it is exactly when some skinned mesh lists it in bones[])")
                .SetObjects("helper_influence", influence)
                .Set("constraint_driver", ConstraintDriver.Report())
                .SetRaw("renderers", "[" + string.Join(",", renderers) + "]")
                .SetRaw("rest", _rtRest)
                .SetRaw("poses", "[" + string.Join(",", _rtRows) + "]");
            var count = _rtRows.Count;
            _rtRows = null;
            _rtRoot = null;
            _rtRest = null;
            if (path != null) File.WriteAllText(path, body.ToString());
            return facts.Set("recorded", true)
                        .Set("file", path ?? "")
                        .Set("pose_count", count)
                        .Set("renderer_count", renderers.Count)
                        .Set("limb_vertex_count", vertexTotal)
                        .SetObjects("helper_influence", influence);
        }

        // ==================================================================
        // TWIST HELPERS IN THE PROBE (twist-helpers-1)
        //
        //  * the ACHIEVED angles of every sweep row, per side, from the bones
        //    (the achieved-angles region below), so a label is never quoted
        //    as a measurement;
        //  * ANGLE-TARGETED steps: each muscle SOLVED by bisection against an
        //    achieved angle on both sides; a target outside the muscle range
        //    is UNREACHED and that muscle stays at rest -- never clamped;
        //  * the RESET: `unity.rest.after`, commanded exactly like
        //    `unity.rest`, compared bone by bone, helper by helper and vertex
        //    by vertex (`reset_check`);
        //  * HELPER INFLUENCE: every recorded pose skinned twice -- as the
        //    runtime has it, and with each helper held at its REST local
        //    transform under its parent's current matrix -- so what the
        //    constraint moved on the surface is a number per helper, and a
        //    helper that is driven and moves nothing is INERT in the data.
        // ==================================================================
        //: a driver (rotation: the source; aim: the up object) counts as
        //: having moved in a pose past this, in world rotation
        private const float HelperDriverMovedDeg = 5f;
        //: a driven helper that moves no weighted vertex past this in any
        //: pose is INERT
        private const double HelperInertMm = 0.5;
        //: an up object that rolled less than this leaves twist_follow
        //: unmeasured
        private const double UpRollMinDeg = 5.0;
        //: angle steps: residual target and iteration cap
        private const double AngleTolDeg = 0.1;
        private const int AngleMaxIter = 24;
        private const double MuscleMin = -1.0;
        private const double MuscleMax = 1.0;

        private static int _poseSkinnedCount;
        private static JsonObj _poseSlots;
        private static readonly string[] AchSides = { "Left", "Right" };
        //: [0 Left / 1 Right][AchSlots index], bound at the `rest` row
        private static Transform[][] _achBones;
        private static double[][][] _achBindPos;
        private static double[][][] _achBindRot;

        //: Binds the achieved-angle transforms and their BIND values at the
        //: moment the dumps' `rest` row is recorded (the scene as loaded),
        //: and every mapped Humanoid slot's transform name for the dump.
        private static void BeginAchieved(GameObject root, HandPlan plan)
        {
            var animator = root.GetComponent<Animator>();
            var human = animator != null && animator.avatar != null && animator.avatar.isHuman;
            _poseSlots = new JsonObj();
            _achBones = new Transform[2][];
            _achBindPos = new double[2][][];
            _achBindRot = new double[2][][];
            if (human)
            {
                foreach (var hb in MeasuredBones)
                {
                    var t = animator.GetBoneTransform(hb);
                    if (t != null) _poseSlots.Set(hb.ToString(), t.name);
                }
            }
            for (var side = 0; side < 2; side++)
            {
                var bones = new Transform[AchSlots.Length];
                for (var i = 1; i < AchSlots.Length; i++)
                {
                    HumanBodyBones hb;
                    if (human && Enum.TryParse<HumanBodyBones>(AchSides[side] + AchSlots[i], out hb))
                        bones[i] = animator.GetBoneTransform(hb);
                }
                bones[0] = bones[1] != null ? bones[1].parent : null;
                _achBones[side] = bones;
                _achBindPos[side] = new double[AchSlots.Length][];
                _achBindRot[side] = new double[AchSlots.Length][];
                for (var i = 0; i < AchSlots.Length; i++)
                {
                    if (bones[i] == null) continue;
                    _achBindPos[side][i] = D3(bones[i].position);
                    _achBindRot[side][i] = D4(bones[i].rotation);
                }
            }
        }

        //: every transform the achieved angles read, then every declared
        //: helper, source and up object present under the root
        private static List<Transform> AchievedAndHelperTransforms(GameObject root, HandPlan plan)
        {
            var list = new List<Transform>();
            if (_achBones != null)
                foreach (var side in _achBones)
                    if (side != null) list.AddRange(side.Where(t => t != null));
            var all = root.GetComponentsInChildren<Transform>(true);
            foreach (var h in DeclaredHelpers(plan, ProbeManifest()))
                foreach (var name in new[] { h.bone, h.source, h.up_object })
                {
                    if (string.IsNullOrEmpty(name)) continue;
                    var t = all.FirstOrDefault(x => x.name == name);
                    if (t != null) list.Add(t);
                }
            return list;
        }

        //: the nine achieved angles of one side as the scene stands now
        private static double[] AchievedNow(int side)
        {
            var nan = new double[AchOutputs.Length];
            for (var i = 0; i < nan.Length; i++) nan[i] = double.NaN;
            if (_achBones == null || _achBones[side] == null) return nan;
            var bones = _achBones[side];
            var pos = new double[AchSlots.Length][];
            var rot = new double[AchSlots.Length][];
            for (var i = 0; i < AchSlots.Length; i++)
            {
                if (bones[i] == null) continue;
                pos[i] = D3(bones[i].position);
                rot[i] = D4(bones[i].rotation);
            }
            return AchCore(_achBindPos[side], _achBindRot[side], pos, rot, side == 1 ? 1 : -1, 1);
        }

        //: a double as raw JSON (4 places), NaN as the string UNMEASURED
        private static JsonObj AchNum(JsonObj o, string key, double v)
        {
            if (double.IsNaN(v) || double.IsInfinity(v)) return o.Set(key, "UNMEASURED");
            return o.SetRaw(key, Math.Round(v, 4).ToString("R", System.Globalization.CultureInfo.InvariantCulture));
        }

        private static JsonObj AchievedJson(double[][] bySide)
        {
            var o = new JsonObj();
            for (var side = 0; side < 2; side++)
            {
                var row = new JsonObj();
                for (var i = 0; i < AchOutputs.Length; i++) AchNum(row, AchOutputs[i], bySide[side][i]);
                o.Set(AchSides[side], row);
            }
            return o.Set("relative_to", "the imported bind (the dumps' rest row): bind = 0; "
                         + "definitions in factory/motion/achieved.py; left-handed Unity world");
        }

        //: The angle-targeted steps. Each drives NOTHING until solved.
        private static SweepStep[] AngleSweepSteps()
        {
            var steps = new List<SweepStep>();
            Func<string, AngleTarget[], SweepStep> step = (name, targets) =>
                new SweepStep { Sweep = name, MuscleContains = null, Value = 0f, Angles = targets };
            Func<string, string, double, AngleTarget> t = (muscle, output, deg) =>
                new AngleTarget { Muscle = muscle, Output = output, Degrees = deg };
            foreach (var deg in new[] { 30, 60, 90, 120 })
                steps.Add(step("angle.elbow_" + deg, new[] { t("Forearm Stretch", "elbow_flexion_deg", deg) }));
            // B13: the elbow flexion LADDER (bind-relative degrees; absolute = this + the bind's own
            // bend). Finer than 30/60/90/120 so the FIRST flexion at which the bend goes wrong can be
            // located; 140 is the muscle's own maximum end (reachable range -19.8..140.2 on Lord Z).
            foreach (var deg in new[] { 15, 45, 75, 105, 135, 140 })
                steps.Add(step("angle.elbow_ladder_" + deg, new[] { t("Forearm Stretch", "elbow_flexion_deg", deg) }));
            foreach (var deg in new[] { 45, 90 })
                steps.Add(step("angle.pronate_" + deg, new[] { t("Forearm Twist In-Out", "forearm_roll_deg", deg) }));
            foreach (var deg in new[] { 45, 90 })
                steps.Add(step("angle.supinate_" + deg, new[] { t("Forearm Twist In-Out", "forearm_roll_deg", -deg) }));
            steps.Add(step("angle.elbow_90+pronate_90", new[] {
                t("Forearm Stretch", "elbow_flexion_deg", 90), t("Forearm Twist In-Out", "forearm_roll_deg", 90) }));
            steps.Add(step("angle.elbow_90+supinate_90", new[] {
                t("Forearm Stretch", "elbow_flexion_deg", 90), t("Forearm Twist In-Out", "forearm_roll_deg", -90) }));
            steps.Add(step("angle.wrist_flex_60", new[] { t("Hand Down-Up", "wrist_flex_deg", 60) }));
            steps.Add(step("angle.wrist_extend_60", new[] { t("Hand Down-Up", "wrist_flex_deg", -60) }));
            steps.Add(step("angle.upperarm_twist_in_45", new[] { t("Arm Twist In-Out", "upperarm_roll_deg", 45) }));
            steps.Add(step("angle.upperarm_twist_out_45", new[] { t("Arm Twist In-Out", "upperarm_roll_deg", -45) }));
            return steps.ToArray();
        }

        private sealed class AngleSolveRecord
        {
            public int Side;
            public string MuscleName;
            public int Index;
            public string Output;
            public int OutputIndex;
            public double Target;
            public AchSolve Solve;
            public int Passes;
            public double Value;
            public bool Drive;
            public string Status;
        }

        //: Solves every target of one step, per side, by bisection on its
        //: muscle over [MuscleMin, MuscleMax] with every other muscle at the
        //: rest values (and the step's other solved muscles held). A step
        //: with two targets alternates twice, so each is solved with the
        //: other in place. An unreached target leaves its muscle at REST.
        private static List<AngleSolveRecord> SolveAngleStep(HumanPoseHandler handler, HumanPose pose,
                                                             float[] restMuscles, AngleTarget[] targets)
        {
            var records = new List<AngleSolveRecord>();
            for (var side = 0; side < 2; side++)
            {
                var recs = new List<AngleSolveRecord>();
                foreach (var target in targets)
                {
                    var name = AchSides[side] + " " + target.Muscle;
                    var rec = new AngleSolveRecord
                    {
                        Side = side, MuscleName = name, Index = MuscleNamed(name), Output = target.Output,
                        OutputIndex = Array.IndexOf(AchOutputs, target.Output), Target = target.Degrees,
                    };
                    rec.Value = rec.Index >= 0 ? restMuscles[rec.Index] : double.NaN;
                    rec.Status = rec.Index < 0 ? "NO_SUCH_MUSCLE"
                        : rec.OutputIndex < 0 ? "NO_SUCH_ANGLE" : "PENDING";
                    recs.Add(rec);
                }
                var passes = targets.Length > 1 ? 2 : 1;
                for (var pass = 0; pass < passes; pass++)
                {
                    foreach (var rec in recs)
                    {
                        if (rec.Index < 0 || rec.OutputIndex < 0) continue;
                        var held = recs.Where(r => r != rec && r.Drive && r.Index >= 0).ToList();
                        var current = rec;
                        var sideNow = side;
                        Func<double, double> measure = x =>
                        {
                            var p = pose;
                            p.muscles = (float[])restMuscles.Clone();
                            foreach (var h in held) p.muscles[h.Index] = (float)h.Value;
                            p.muscles[current.Index] = (float)x;
                            p.bodyRotation = Quaternion.identity;
                            handler.SetHumanPose(ref p);
                            return AchievedNow(sideNow)[current.OutputIndex];
                        };
                        rec.Solve = AchBisect(measure, rec.Target, MuscleMin, MuscleMax, AngleTolDeg, AngleMaxIter);
                        rec.Passes = pass + 1;
                        rec.Status = rec.Solve.Status;
                        rec.Drive = rec.Solve.Status == "SOLVED" || rec.Solve.Status == "SOLVED_TO_ITERATION_LIMIT";
                        rec.Value = rec.Drive ? rec.Solve.Muscle : restMuscles[rec.Index];
                    }
                }
                records.AddRange(recs);
            }
            return records;
        }

        //: the solve, and the angle the FINAL pose (both sides, every solved
        //: muscle) actually reached, beside its residual
        private static JsonObj AngleSolveJson(List<AngleSolveRecord> records, double[][] achievedNow)
        {
            var rows = new List<JsonObj>();
            var all = true;
            var unreached = false;
            foreach (var rec in records)
            {
                var row = new JsonObj()
                    .Set("side", AchSides[rec.Side])
                    .Set("muscle", rec.MuscleName)
                    .Set("angle", rec.Output)
                    .Set("status", rec.Status)
                    .Set("driven", rec.Drive);
                AchNum(row, "target_deg", rec.Target);
                AchNum(row, "commanded_muscle_value", rec.Value);
                row.SetRaw("muscle_range", "[" + MuscleMin.ToString("R", System.Globalization.CultureInfo.InvariantCulture)
                           + "," + MuscleMax.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + "]");
                if (rec.Solve != null)
                {
                    row.Set("iterations", rec.Solve.Iterations).Set("passes", rec.Passes);
                    AchNum(row, "achieved_at_solve_deg", rec.Solve.Achieved);
                    AchNum(row, "residual_at_solve_deg", rec.Solve.Residual);
                    AchNum(row, "achieved_at_muscle_min_deg", rec.Solve.AtLo);
                    AchNum(row, "achieved_at_muscle_max_deg", rec.Solve.AtHi);
                }
                var final = rec.OutputIndex >= 0 ? achievedNow[rec.Side][rec.OutputIndex] : double.NaN;
                AchNum(row, "achieved_deg", final);
                AchNum(row, "residual_deg", final - rec.Target);
                if (rec.Status == "UNREACHED")
                    row.Set("why", "the target lies outside the achieved range the muscle's [" + MuscleMin
                            + ", " + MuscleMax + "] produces; the muscle stays at its rest value -- NOT clamped");
                all &= rec.Drive;
                unreached |= rec.Status == "UNREACHED";
                rows.Add(row);
            }
            return new JsonObj()
                .Set("status", all ? "SOLVED" : unreached ? "UNREACHED" : "UNMEASURED")
                .Set("tolerance_deg", (float)AngleTolDeg)
                .Set("max_iterations", AngleMaxIter)
                .Set("method", "bisection on one muscle per target and side, against the achieved-angle "
                     + "definitions of factory/motion/achieved.py, every other muscle at the unity.rest values")
                .SetObjects("targets", rows);
        }

        //: One snapshot of the scene for the reset check.
        private sealed class ResetState
        {
            public Dictionary<Transform, Quaternion> Rot = new Dictionary<Transform, Quaternion>();
            public List<Vector3[]> Control = new List<Vector3[]>();
            public List<Vector3[]> BakeScaled = new List<Vector3[]>();
            public List<Vector3[]> BakeUnscaled = new List<Vector3[]>();
        }

        private static ResetState ResetSnapshot()
        {
            var st = new ResetState();
            if (_poseBones != null)
                foreach (var b in _poseBones)
                    if (b != null) st.Rot[b] = b.rotation;
            if (_rtHelpers != null)
                foreach (var h in _rtHelpers)
                    foreach (var t in new[] { h.Bone, h.Up })
                        if (t != null) st.Rot[t] = t.rotation;
            if (_rtRenderers != null)
                foreach (var r in _rtRenderers)
                {
                    st.Control.Add(LinearBlend(r.Src, r.Bw, SkinMatrices(r), null));
                    var bake = BakePair(r);
                    st.BakeScaled.Add(bake.Scaled);
                    st.BakeUnscaled.Add(bake.Unscaled);
                }
            return st;
        }

        private static double MaxDelta(Vector3[] a, Vector3[] b, IEnumerable<int> ids)
        {
            var worst = 0.0;
            foreach (var i in ids)
                if (i < a.Length && i < b.Length) worst = Math.Max(worst, Vector3.Distance(a[i], b[i]));
            return worst;
        }

        //: `unity.rest` against `unity.rest.after`: per bone and per helper
        //: the rotation difference (deg) and the worst vertex difference (mm,
        //: on the probe's world linear blend of the vertices that bone
        //: dominates, or that carry the helper's weight); the raw bake
        //: differences beside them in the bakes' own (unfitted) units.
        private static JsonObj ResetCheck(ResetState before, ResetState after)
        {
            var facts = new JsonObj();
            if (before == null || after == null)
                return facts.Set("checked", false)
                            .Set("reason", "the sweep has no " + (before == null ? ResetBeforeSweep : ResetAfterSweep)
                                 + " row to compare");
            var perBoneMm = new Dictionary<Transform, double>();
            var perBoneCount = new Dictionary<Transform, int>();
            var bakeScaled = 0.0;
            var bakeUnscaled = 0.0;
            var helperMm = new Dictionary<RuntimeHelper, double>();
            for (var k = 0; k < _rtRenderers.Count && k < before.Control.Count && k < after.Control.Count; k++)
            {
                var r = _rtRenderers[k];
                var bones = r.Smr.bones;
                for (var v = 0; v < r.Bw.Length; v++)
                {
                    var w = r.Bw[v];
                    if (w.weight0 <= 0f || w.boneIndex0 >= bones.Length || bones[w.boneIndex0] == null) continue;
                    var b = bones[w.boneIndex0];
                    var d = 1000.0 * Vector3.Distance(before.Control[k][v], after.Control[k][v]);
                    double cur;
                    perBoneMm[b] = perBoneMm.TryGetValue(b, out cur) ? Math.Max(cur, d) : d;
                    int n;
                    perBoneCount[b] = perBoneCount.TryGetValue(b, out n) ? n + 1 : 1;
                }
                var all = Enumerable.Range(0, r.Bw.Length);
                bakeScaled = Math.Max(bakeScaled, MaxDelta(before.BakeScaled[k], after.BakeScaled[k], all));
                bakeUnscaled = Math.Max(bakeUnscaled, MaxDelta(before.BakeUnscaled[k], after.BakeUnscaled[k], all));
                foreach (var h in _rtHelpers)
                {
                    List<int> ids;
                    if (r.HelperIds == null || !r.HelperIds.TryGetValue(h.Name, out ids)) continue;
                    var d = 1000.0 * MaxDelta(before.Control[k], after.Control[k], ids);
                    double cur;
                    helperMm[h] = helperMm.TryGetValue(h, out cur) ? Math.Max(cur, d) : d;
                }
            }
            var boneRows = new List<JsonObj>();
            var worstDeg = 0f;
            var worstMm = 0.0;
            string worstBone = null;
            foreach (var pair in before.Rot)
            {
                Quaternion q;
                if (!after.Rot.TryGetValue(pair.Key, out q)) continue;
                var deg = Quaternion.Angle(pair.Value, q);
                double mm;
                var hasMm = perBoneMm.TryGetValue(pair.Key, out mm);
                if (deg > worstDeg) worstBone = pair.Key.name;
                worstDeg = Math.Max(worstDeg, deg);
                if (hasMm) worstMm = Math.Max(worstMm, mm);
                var row = new JsonObj().Set("bone", pair.Key.name)
                                       .Set("rotation_deg", RoundF(deg, 6));
                if (hasMm)
                {
                    AchNum(row, "max_vertex_mm", mm);
                    row.Set("dominated_vertices", perBoneCount[pair.Key]);
                }
                else row.Set("max_vertex_mm", "UNMEASURED: dominates no recorded vertex");
                boneRows.Add(row);
            }
            var helperRows = new List<JsonObj>();
            foreach (var h in _rtHelpers)
            {
                var row = new JsonObj().Set("helper", h.Name).Set("kind", h.Kind ?? "");
                Quaternion qa, qb;
                if (h.Bone != null && before.Rot.TryGetValue(h.Bone, out qb) && after.Rot.TryGetValue(h.Bone, out qa))
                    row.Set("rotation_deg", RoundF(Quaternion.Angle(qb, qa), 6));
                else row.Set("rotation_deg", "UNMEASURED: the helper is not in the hierarchy");
                double mm;
                if (helperMm.TryGetValue(h, out mm)) AchNum(row, "max_vertex_mm", mm);
                else row.Set("max_vertex_mm", "UNMEASURED: no vertex carries its weight");
                helperRows.Add(row);
            }
            facts.Set("checked", true)
                 .Set("before", ResetBeforeSweep)
                 .Set("after", ResetAfterSweep)
                 .Set("max_rotation_deg", RoundF(worstDeg, 6))
                 .Set("worst_bone", worstBone);
            AchNum(facts, "max_vertex_mm", worstMm);
            AchNum(facts, "max_bake_scaled_delta_raw", bakeScaled);
            AchNum(facts, "max_bake_unscaled_delta_raw", bakeUnscaled);
            return facts
                .Set("vertex_space", "max_vertex_mm is on the probe's world linear blend (mm); the bake deltas "
                     + "are in the bakes' own unfitted units (factory.motion.runtimemesh fits the frame)")
                .SetObjects("bones", boneRows)
                .SetObjects("helpers", helperRows);
        }

        //: pure-ish: the aim helper's twist facts for one pose -- its roll
        //: about its own aim axis and the up object's roll about the same
        //: world direction, both relative to rest (swing-twist), and the
        //: ratio when the up object rolled enough to measure one.
        private static JsonObj AimTwistFacts(RuntimeHelper h)
        {
            var row = new JsonObj().Set("up_object", h.UpName).Set("world_up", h.WorldUp)
                                   .Set("up_object_found", h.Up != null);
            if (h.Bone == null || h.AimLocal == null)
                return row.Set("roll_about_aim_deg", "UNMEASURED: no aim axis (missing transform or degenerate)")
                          .Set("twist_follow", "UNMEASURED: no aim axis");
            var local = AchQMul(AchQConj(AchQNorm(D4(h.RestBone))), AchQNorm(D4(h.Bone.rotation)));
            var roll = AchTwistDeg(local, h.AimLocal);
            AchNum(row, "roll_about_aim_deg", roll);
            row.SetRaw("aim_axis_local", "[" + string.Join(",", h.AimLocal.Select(
                v => Math.Round(v, 6).ToString("R", System.Globalization.CultureInfo.InvariantCulture))) + "]");
            if (h.Up == null || h.UpRollAxisLocal == null)
                return row.Set("up_object_roll_deg", "UNMEASURED: no up object")
                          .Set("twist_follow", "UNMEASURED: no up object");
            row.Set("up_object_delta_deg", RoundF(Quaternion.Angle(h.RestUp, h.Up.rotation), 4));
            var upLocal = AchQMul(AchQConj(AchQNorm(D4(h.RestUp))), AchQNorm(D4(h.Up.rotation)));
            var upRoll = AchTwistDeg(upLocal, h.UpRollAxisLocal);
            AchNum(row, "up_object_roll_deg", upRoll);
            if (Math.Abs(upRoll) > UpRollMinDeg) AchNum(row, "twist_follow", roll / upRoll);
            else row.Set("twist_follow", "UNMEASURED: up object did not roll");
            return row;
        }

        //: The world rotation of whatever DRIVES the helper, from rest: the
        //: source for a rotation helper, the up object for an aim helper
        //: (its roll is what the aim constraint turns into the helper's).
        private static float DriverDeltaDeg(RuntimeHelper h)
        {
            if (h.Kind == "aim")
            {
                // what an aim twist helper ABSORBS: its parent's rotation
                // relative to the up-object's carrier (LowerArm against
                // UpperArm; UpperArm against Shoulder). The up object's own
                // world rotation barely moves for a shoulder-carried helper
                // and read every upper-arm helper as NEVER_DRIVEN.
                if (h.Bone == null || h.Bone.parent == null) return 0f;
                if (h.Up == null)
                {
                    if (h.Source == null || h.Source.parent == null) return 0f;
                    return Quaternion.Angle(h.RestCarrierRel,
                        Quaternion.Inverse(h.Bone.parent.rotation) * h.Source.parent.rotation);
                }
                if (h.Up.parent == null) return 0f;
                var now = Quaternion.Inverse(h.Up.parent.rotation) * h.Bone.parent.rotation;
                return Quaternion.Angle(h.RestCarrierRel, now);
            }
            return h.Source != null ? Quaternion.Angle(h.RestSource, h.Source.rotation) : 0f;
        }

        //: The runtime skin of the helper-weighted vertices, against the same
        //: skin with the helper held at its REST local transform under its
        //: parent's CURRENT matrix (every other bone as the runtime has it):
        //: the surface the constraint moved. Accumulates the per-helper
        //: summary WriteRuntimeMesh reports.
        private static List<JsonObj> HelperInfluence(string pose)
        {
            var rows = new List<JsonObj>();
            if (_rtHelpers == null) return rows;
            foreach (var h in _rtHelpers)
            {
                var row = new JsonObj().Set("helper", h.Name).Set("kind", h.Kind ?? "");
                if (h.Bone == null)
                {
                    rows.Add(row.Set("status", "NOT_FOUND"));
                    continue;
                }
                var count = 0;
                var worst = 0.0;
                var sum = 0.0;
                foreach (var r in _rtRenderers)
                {
                    List<int> ids;
                    int bi;
                    if (r.HelperIds == null || !r.HelperIds.TryGetValue(h.Name, out ids) || ids.Count == 0) continue;
                    if (r.HelperBone == null || !r.HelperBone.TryGetValue(h.Name, out bi)) continue;
                    var skin = SkinMatrices(r);
                    var held = (Matrix4x4[])skin.Clone();
                    var parent = h.Bone.parent;
                    var restNow = parent != null
                        ? parent.localToWorldMatrix * Matrix4x4.TRS(h.RestLocalPos, h.RestLocalRot, h.RestLocalScale)
                        : h.RestWorld;
                    held[bi] = restNow * r.Bind[bi];
                    var real = LinearBlend(r.Src, r.Bw, skin, ids);
                    var ctl = LinearBlend(r.Src, r.Bw, held, ids);
                    for (var k = 0; k < real.Length; k++)
                    {
                        var d = 1000.0 * Vector3.Distance(real[k], ctl[k]);
                        worst = Math.Max(worst, d);
                        sum += d;
                    }
                    count += ids.Count;
                }
                var driver = DriverDeltaDeg(h);
                row.Set("weighted_vertex_count", count)
                   .Set("driver", h.Kind == "aim" ? h.UpName : h.SourceName)
                   .Set("driver_delta_deg", RoundF(driver, 4));
                AchNum(row, "max_mm", worst);
                AchNum(row, "mean_mm", count > 0 ? sum / count : 0.0);
                if (worst > h.MaxInfluenceMm)
                {
                    h.MaxInfluenceMm = worst;
                    h.MaxInfluencePose = pose;
                }
                if (driver > HelperDriverMovedDeg)
                {
                    h.DrivenPoses += 1;
                    h.MaxInfluenceWhenDrivenMm = Math.Max(h.MaxInfluenceWhenDrivenMm, worst);
                }
                rows.Add(row);
            }
            return rows;
        }

        //: the per-helper influence verdict over the whole run
        private static List<JsonObj> HelperInfluenceSummary()
        {
            var rows = new List<JsonObj>();
            if (_rtHelpers == null) return rows;
            foreach (var h in _rtHelpers)
            {
                string status;
                if (h.Bone == null) status = "NOT_FOUND";
                else if (h.WeightedVertices == 0) status = "NO_WEIGHTED_VERTICES";
                else if (h.DrivenPoses == 0) status = "NEVER_DRIVEN";
                else if (h.MaxInfluenceWhenDrivenMm <= HelperInertMm) status = "INERT";
                else status = "MOVES_VERTICES";
                if (status == "INERT" || status == "NO_WEIGHTED_VERTICES" || status == "NOT_FOUND")
                    Warnings.Add("helper " + h.Name + " (" + (h.Kind ?? "") + "): " + status
                                 + (status == "INERT" ? " -- driven in " + h.DrivenPoses + " poses and moved no weighted "
                                    + "vertex more than " + HelperInertMm + " mm" : ""));
                var row = new JsonObj().Set("helper", h.Name).Set("kind", h.Kind ?? "")
                    .Set("status", status)
                    .Set("weighted_vertex_count", h.WeightedVertices)
                    .Set("driven_pose_count", h.DrivenPoses)
                    .Set("max_influence_pose", h.MaxInfluencePose);
                AchNum(row, "max_influence_mm", h.MaxInfluenceMm);
                AchNum(row, "max_influence_when_driven_mm", h.MaxInfluenceWhenDrivenMm);
                rows.Add(row.Set("rule", "INERT = its driver turned > " + HelperDriverMovedDeg + " deg in some pose "
                                 + "and no weighted vertex ever moved > " + HelperInertMm + " mm against the "
                                 + "helper-held-at-rest control"));
            }
            return rows;
        }

        // ==================================================================
        // ACHIEVED ANGLES (twist-helpers-1). The geometry of
        // factory/motion/achieved.py `core()`, LINE FOR LINE, on doubles, so
        // the probe's angle-targeted steps bisect against the SAME
        // definitions the Python reader applies to the transforms dump.
        // tests/csharp/twist_helpers compiles this region verbatim and checks
        // it against the Python module on shared fixtures. Inputs are indexed
        // by AchSlots; a missing entry is null; NaN is unmeasured.
        // ==================================================================
        // ---- achieved-angles:begin (pure; compiled VERBATIM by tests/csharp/twist_helpers) ----
        internal static readonly string[] AchSlots = {
            "UpperArmParent", "UpperArm", "LowerArm", "Hand",
            "IndexProximal", "MiddleProximal", "RingProximal", "LittleProximal" };
        internal static readonly string[] AchOutputs = {
            "elbow_flexion_deg", "elbow_flexion_abs_deg", "elbow_flexion_signed_deg",
            "elbow_bend_sign", "elbow_backward_bend_deg", "forearm_roll_deg",
            "upperarm_roll_deg", "wrist_flex_deg", "wrist_dev_deg" };
        internal const double AchHingeMinDeg = 1.0;
        internal const double AchBendSignDeadbandDeg = 0.5;
        private const double AchRad2Deg = 180.0 / Math.PI;

        private static double[] AchSub(double[] a, double[] b)
        {
            return new double[] { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
        }

        private static double AchDot(double[] a, double[] b)
        {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        }

        private static double[] AchCross(double[] a, double[] b)
        {
            return new double[] { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                                  a[0] * b[1] - a[1] * b[0] };
        }

        private static double AchNorm(double[] a)
        {
            return Math.Sqrt(AchDot(a, a));
        }

        private static double[] AchUnit(double[] a)
        {
            var n = AchNorm(a);
            if (!(n > 1e-12)) return null;
            return new double[] { a[0] / n, a[1] / n, a[2] / n };
        }

        private static double[] AchQNorm(double[] q)
        {
            var n = Math.Sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
            if (!(n > 1e-12)) return null;
            return new double[] { q[0] / n, q[1] / n, q[2] / n, q[3] / n };
        }

        private static double[] AchQConj(double[] q)
        {
            return new double[] { -q[0], -q[1], -q[2], q[3] };
        }

        private static double[] AchQMul(double[] a, double[] b)
        {
            return new double[] {
                a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
                a[3] * b[1] + a[1] * b[3] + a[2] * b[0] - a[0] * b[2],
                a[3] * b[2] + a[2] * b[3] + a[0] * b[1] - a[1] * b[0],
                a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2] };
        }

        //: v rotated by the unit quaternion q (Unity's q * v)
        private static double[] AchRot(double[] q, double[] v)
        {
            double x = q[0], y = q[1], z = q[2], w = q[3];
            double tx = 2.0 * (y * v[2] - z * v[1]);
            double ty = 2.0 * (z * v[0] - x * v[2]);
            double tz = 2.0 * (x * v[1] - y * v[0]);
            return new double[] {
                v[0] + w * tx + (y * tz - z * ty),
                v[1] + w * ty + (z * tx - x * tz),
                v[2] + w * tz + (x * ty - y * tx) };
        }

        private static double[] AchInvRot(double[] q, double[] v)
        {
            return AchRot(AchQConj(q), v);
        }

        private static double AchAngleDeg(double[] a, double[] b)
        {
            double na = AchNorm(a), nb = AchNorm(b);
            if (!(na > 1e-12 && nb > 1e-12)) return double.NaN;
            return AchRad2Deg * Math.Atan2(AchNorm(AchCross(a, b)), AchDot(a, b));
        }

        //: signed twist of q about the unit axis (swing-twist), (-180, 180]
        private static double AchTwistDeg(double[] q, double[] axis)
        {
            var p = q[0] * axis[0] + q[1] * axis[1] + q[2] * axis[2];
            var w = q[3];
            if (w < 0.0)
            {
                p = -p;
                w = -w;
            }
            return AchRad2Deg * 2.0 * Math.Atan2(p, w);
        }

        //: the twist part of q about the unit axis, as a unit quaternion
        private static double[] AchTwistQ(double[] q, double[] axis)
        {
            var p = q[0] * axis[0] + q[1] * axis[1] + q[2] * axis[2];
            var n = Math.Sqrt(p * p + q[3] * q[3]);
            if (!(n > 1e-12)) return new double[] { 0.0, 0.0, 0.0, 1.0 };
            return new double[] { axis[0] * p / n, axis[1] * p / n, axis[2] * p / n, q[3] / n };
        }

        private static double[] AchHandPoint(double[][] pos)
        {
            if (pos[5] != null) return pos[5];
            double x = 0.0, y = 0.0, z = 0.0;
            var count = 0;
            foreach (var i in new[] { 4, 6, 7 })
            {
                if (pos[i] == null) continue;
                x += pos[i][0];
                y += pos[i][1];
                z += pos[i][2];
                count += 1;
            }
            if (count == 0) return null;
            return new double[] { x / count, y / count, z / count };
        }

        //: pure. The nine AchOutputs for one side (achieved.py `core`).
        //: sideSign +1 Right / -1 Left; handed +1 left-handed (Unity) data.
        internal static double[] AchCore(double[][] bindPos, double[][] bindRot,
                                         double[][] nowPos, double[][] nowRot,
                                         int sideSign, int handed)
        {
            var output = new double[9];
            for (var i = 0; i < 9; i++) output[i] = double.NaN;
            double s = sideSign * handed;
            var br = new double[8][];
            var nr = new double[8][];
            for (var i = 0; i < 8; i++)
            {
                br[i] = bindRot[i] == null ? null : AchQNorm(bindRot[i]);
                nr[i] = nowRot[i] == null ? null : AchQNorm(nowRot[i]);
            }
            var have = bindPos[1] != null && bindPos[2] != null && bindPos[3] != null
                       && nowPos[1] != null && nowPos[2] != null && nowPos[3] != null;
            double[] ub = null, fb = null;
            if (have)
            {
                ub = AchSub(bindPos[2], bindPos[1]);
                fb = AchSub(bindPos[3], bindPos[2]);
                var un = AchSub(nowPos[2], nowPos[1]);
                var fn = AchSub(nowPos[3], nowPos[2]);
                var ab = AchAngleDeg(ub, fb);
                var an = AchAngleDeg(un, fn);
                if (!(double.IsNaN(ab) || double.IsNaN(an)))
                {
                    output[1] = an;
                    output[0] = an - ab;
                    var hb = AchCross(ub, fb);
                    if (br[1] != null && nr[1] != null
                        && AchNorm(hb) >= Math.Sin(AchHingeMinDeg / AchRad2Deg) * AchNorm(ub) * AchNorm(fb)
                        && AchNorm(hb) > 1e-12)
                    {
                        var hn = AchRot(nr[1], AchInvRot(br[1], AchUnit(hb)));
                        var sn = AchRad2Deg * Math.Atan2(AchDot(AchCross(un, fn), hn), AchDot(un, fn));
                        output[2] = sn - ab;
                        output[3] = output[2] > AchBendSignDeadbandDeg ? 1.0
                            : (output[2] < -AchBendSignDeadbandDeg ? -1.0 : 0.0);
                        output[4] = Math.Max(0.0, -sn);
                    }
                }
            }
            // forearm roll: the LowerArm's twist in the UpperArm frame plus the
            // Hand's twist in the LowerArm frame, about the bind forearm axis
            if (fb != null && br[1] != null && br[2] != null && br[3] != null
                && nr[1] != null && nr[2] != null && nr[3] != null)
            {
                var au = AchUnit(AchInvRot(br[1], fb));
                var al = AchUnit(AchInvRot(br[2], fb));
                if (au != null && al != null)
                {
                    var dlu = AchQMul(AchQMul(AchQConj(nr[1]), nr[2]), AchQConj(AchQMul(AchQConj(br[1]), br[2])));
                    var dhl = AchQMul(AchQMul(AchQConj(nr[2]), nr[3]), AchQConj(AchQMul(AchQConj(br[2]), br[3])));
                    output[5] = s * (AchTwistDeg(dlu, au) + AchTwistDeg(dhl, al));
                }
            }
            // upper-arm roll: the UpperArm in its parent's frame
            if (ub != null && br[0] != null && br[1] != null && nr[0] != null && nr[1] != null)
            {
                var a0 = AchUnit(AchInvRot(br[0], ub));
                if (a0 != null)
                {
                    var d = AchQMul(AchQMul(AchQConj(nr[0]), nr[1]), AchQConj(AchQMul(AchQConj(br[0]), br[1])));
                    output[6] = s * AchTwistDeg(d, a0);
                }
            }
            // wrist: the hand axis in the LowerArm frame against the bind palm
            // and index side, both carried by the Hand's own twist
            if (br[2] != null && nr[2] != null && br[3] != null && nr[3] != null
                && bindPos[3] != null && nowPos[3] != null)
            {
                var bp = (double[][])bindPos.Clone();
                var np = (double[][])nowPos.Clone();
                foreach (var i in new[] { 4, 5, 6, 7 })
                {
                    if (bp[i] == null || np[i] == null)
                    {
                        bp[i] = null;
                        np[i] = null;
                    }
                }
                var mb = AchHandPoint(bp);
                var mn = AchHandPoint(np);
                var ib = bp[4];
                var kb = bp[7] != null ? bp[7] : bp[6];
                if (mb != null && mn != null && ib != null && kb != null)
                {
                    var wb = AchUnit(AchSub(mb, bindPos[3]));
                    var wn = AchUnit(AchSub(mn, nowPos[3]));
                    var c = AchSub(ib, kb);
                    if (wb != null && wn != null)
                    {
                        var cd = AchDot(c, wb);
                        var cp = AchUnit(new double[] { c[0] - cd * wb[0], c[1] - cd * wb[1], c[2] - cd * wb[2] });
                        if (cp != null)
                        {
                            var pc = AchCross(wb, cp);
                            var pb = new double[] { s * pc[0], s * pc[1], s * pc[2] };
                            var wbl = AchInvRot(br[2], wb);
                            var dh = AchQMul(AchQMul(AchQConj(nr[2]), nr[3]), AchQConj(AchQMul(AchQConj(br[2]), br[3])));
                            var tq = AchTwistQ(dh, wbl);
                            var cbl = AchRot(tq, AchInvRot(br[2], cp));
                            var pbl = AchRot(tq, AchInvRot(br[2], pb));
                            var wnl = AchInvRot(nr[2], wn);
                            output[7] = AchRad2Deg * Math.Atan2(AchDot(wnl, pbl), AchDot(wnl, wbl));
                            output[8] = AchRad2Deg * Math.Atan2(AchDot(wnl, cbl), AchDot(wnl, wbl));
                        }
                    }
                }
            }
            return output;
        }

        //: pure. One angle target solved by BISECTION on one muscle value in
        //: [lo, hi]. `measure(x)` drives the muscle to x and returns the
        //: achieved angle (NaN = unmeasured). The target must lie between the
        //: two ENDPOINT values or the solve is UNREACHED -- never clamped to
        //: the nearer end. Stops at |residual| <= tol or maxIter halvings.
        internal sealed class AchSolve
        {
            public string Status;
            public double Muscle;
            public double Achieved;
            public double Residual;
            public int Iterations;
            public double AtLo;
            public double AtHi;
        }

        internal static AchSolve AchBisect(Func<double, double> measure, double target,
                                           double lo, double hi, double tol, int maxIter)
        {
            var result = new AchSolve { Muscle = double.NaN, Achieved = double.NaN,
                                        Residual = double.NaN };
            var flo = measure(lo);
            var fhi = measure(hi);
            result.AtLo = flo;
            result.AtHi = fhi;
            if (double.IsNaN(flo) || double.IsNaN(fhi))
            {
                result.Status = "UNMEASURED";
                return result;
            }
            var glo = flo - target;
            var ghi = fhi - target;
            if (Math.Abs(glo) <= tol || Math.Abs(ghi) <= tol)
            {
                var atLo = Math.Abs(glo) <= Math.Abs(ghi);
                result.Status = "SOLVED";
                result.Muscle = atLo ? lo : hi;
                result.Achieved = atLo ? flo : fhi;
                result.Residual = result.Achieved - target;
                return result;
            }
            if ((glo > 0.0) == (ghi > 0.0))
            {
                result.Status = "UNREACHED";
                return result;
            }
            double a = lo, b = hi, ga = glo;
            double x = lo, fx = flo;
            for (var k = 0; k < maxIter; k++)
            {
                x = 0.5 * (a + b);
                fx = measure(x);
                result.Iterations = k + 1;
                if (double.IsNaN(fx))
                {
                    result.Status = "UNMEASURED";
                    return result;
                }
                var gx = fx - target;
                if (Math.Abs(gx) <= tol) break;
                if ((gx > 0.0) == (ga > 0.0))
                {
                    a = x;
                    ga = gx;
                }
                else
                {
                    b = x;
                }
            }
            result.Status = Math.Abs(fx - target) <= tol ? "SOLVED" : "SOLVED_TO_ITERATION_LIMIT";
            result.Muscle = x;
            result.Achieved = fx;
            result.Residual = fx - target;
            return result;
        }
        // ---- achieved-angles:end ----
    }
}
