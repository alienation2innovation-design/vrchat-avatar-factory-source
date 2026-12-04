// `rig.humanoid_reference`: which pose the HumanDescription.skeleton
// describes when the Humanoid Avatar is built.
//
//   "modelled"        (default, and today's behaviour) every transform's
//                     LIVE local pose. On an A-posed rig Unity takes the
//                     A-pose as its T-pose muscle reference.
//   "computed_tpose"  the arm and leg chains' LOCAL ROTATIONS replaced by
//                     a T-pose computed from the modelled bone directions
//                     (TPoseSolver.cs): arms on the lateral axis, elbows
//                     straight, palms down, legs straight down. Positions,
//                     scales and every other rotation stay as modelled.
//
// NOTHING IN THE SCENE MOVES. The skeleton list is a DESCRIPTION handed to
// `AvatarBuilder.BuildHumanAvatar`; the transforms the mesh is skinned to
// are read, never written, and this file snapshots them before the solve
// and after the build to record that as a measurement rather than a
// promise. ONE EXCEPTION, bounded and proved: `ReferenceMuscleReadback`
// poses the live rotations to the supplied skeleton for a single
// GetHumanPose after the build, restores them, and records the restore as
// bit-exact or stops the assembly (`reference_muscle_readback.restore`). The bind pose of the SkinnedMeshRenderers is untouched by
// construction: no code path here reaches a mesh.
//
// OPT-IN AND FAIL CLOSED. Absent means modelled. `computed_tpose` that
// cannot be honoured -- a missing arm slot, too few digits for a palm
// frame, a degenerate hinge -- is an ERROR that stops the assembly, never
// a quiet fall back to the modelled skeleton: an operator who asked for a
// T-pose reference and received an A-pose reference with a green report
// is the failure this factory exists to prevent.
//
// WHAT IS REPORTED, as `humanoid_reference` at the top of the assemble
// report: the mode, what was actually supplied, the solver's full facts
// (modelled arm angles and palm normals, per-bone world deltas and local
// rotations, the T-pose skeleton's world positions, refusals) whether or
// not the mode applied them -- so an M0 report already shows what M1
// would do -- and the live-transform snapshots. `rig_pose.*` is measured
// on the LIVE transforms and says so; it is not a measurement of this
// skeleton.
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        public const string HumanoidReferenceModelled = "modelled";
        public const string HumanoidReferenceComputedTPose = "computed_tpose";
        public const string HumanoidReferenceComputedTPoseSwing = "computed_tpose_swing";
        /// <summary>EXPERIMENT: reference-3 with the modelled elbow bend kept (TPoseSolver keepElbowBend).</summary>
        public const string HumanoidReferenceComputedTPoseSwingBent = "computed_tpose_swing_bent";
        /// <summary>EXPERIMENT B4: reference-3 with the hand carried by the forearm (TPoseSolver handCarried).</summary>
        public const string HumanoidReferenceComputedTPoseSwingHandCarried = "computed_tpose_swing_handcarried";
        /// <summary>EXPERIMENT (hinge lane): reference-3 with the elbow bent in the plane perpendicular to the AUTHORED hinge (rig.humanoid_reference_hinge).</summary>
        public const string HumanoidReferenceComputedTPoseSwingPlanar = "computed_tpose_swing_planar";

        //: the block RunAssembly files as `humanoid_reference`. Reset at the
        //: start of every BuildHumanoid so a previous run can never speak.
        private static JsonObj _humanoidReference;

        private static JsonObj NoHumanoidReference(string why)
        {
            return new JsonObj()
                .Set("mode", (string)null)
                .Set("applied", false)
                .Set("note", why);
        }

        /// <summary>
        /// The declared mode, defaulted to modelled; null (and an error)
        /// for a value that is neither.
        /// </summary>
        private static string HumanoidReferenceMode(MRig rig)
        {
            var declared = rig == null ? null : rig.humanoid_reference;
            if (string.IsNullOrWhiteSpace(declared))
            {
                return HumanoidReferenceModelled;
            }
            var mode = declared.Trim();
            if (mode == HumanoidReferenceModelled
                || mode == HumanoidReferenceComputedTPose
                || mode == HumanoidReferenceComputedTPoseSwing
                || mode == HumanoidReferenceComputedTPoseSwingBent
                || mode == HumanoidReferenceComputedTPoseSwingHandCarried
                || mode == HumanoidReferenceComputedTPoseSwingPlanar)
            {
                return mode;
            }
            Errors.Add("rig.humanoid_reference '" + declared + "' is neither '"
                       + HumanoidReferenceModelled + "' nor '"
                       + HumanoidReferenceComputedTPose + "'");
            return null;
        }

        private struct TPoseLocalSnapshot
        {
            public Vector3[] Position;
            public Quaternion[] Rotation;
        }

        private static TPoseLocalSnapshot SnapshotLocals(Transform[] transforms)
        {
            return new TPoseLocalSnapshot
            {
                Position = transforms.Select(t => t.localPosition).ToArray(),
                Rotation = transforms.Select(t => t.localRotation).ToArray(),
            };
        }

        /// <summary>
        /// Worst local displacement (metres) and rotation (degrees) of the
        /// live transforms against a snapshot. Both must read 0: this file
        /// never moves anything, and the number is how that is known.
        /// </summary>
        private static JsonObj LocalsAgainst(TPoseLocalSnapshot before, Transform[] transforms)
        {
            var worstM = 0f;
            var worstDeg = 0f;
            for (var i = 0; i < transforms.Length; i++)
            {
                worstM = Mathf.Max(worstM,
                    (transforms[i].localPosition - before.Position[i]).magnitude);
                worstDeg = Mathf.Max(worstDeg, TPoseSolver.AngleDeg(
                    TPoseSolver.Mul(TPoseSolver.Inv(before.Rotation[i]),
                                    transforms[i].localRotation)));
            }
            return new JsonObj()
                .Set("transforms", transforms.Length)
                .Set("worst_local_position_change_m", RoundF(worstM, 7))
                .Set("worst_local_rotation_change_deg", RoundF(worstDeg, 5))
                .Set("changed", worstM > 1e-6f || worstDeg > 1e-4f);
        }

        /// <summary>
        /// The solver's view of the hierarchy: every transform, its parent
        /// index, its LIVE local pose, and the humanoid slots the manifest
        /// mapped, by HumanBodyBones spelling. No bone name appears here;
        /// the slots come from `rig.human_bones`.
        /// </summary>
        private static TPoseSolver.Input SolverInput(Transform[] transforms,
                                                     Dictionary<string, Transform> slots,
                                                     MRig rig = null, bool planar = false)
        {
            var index = new Dictionary<Transform, int>();
            for (var i = 0; i < transforms.Length; i++) index[transforms[i]] = i;
            var input = new TPoseSolver.Input
            {
                Names = transforms.Select(t => t.name).ToArray(),
                Parent = transforms.Select(t =>
                    t.parent != null && index.ContainsKey(t.parent)
                        ? index[t.parent] : -1).ToArray(),
                LocalPosition = transforms.Select(t => t.localPosition).ToArray(),
                LocalRotation = transforms.Select(t => t.localRotation).ToArray(),
            };
            var roll = rig == null ? null : rig.humanoid_reference_roll_deg;
            if (roll != null)
            {
                input.LeftRollDeg = roll.Left;
                input.RightRollDeg = roll.Right;
                input.LeftForearmRollDeg = roll.LeftForearm;
                input.RightForearmRollDeg = roll.RightForearm;
            }
            if (planar)
            {
                input.PlanarAuthored = true;
                var hinge = rig == null ? null : rig.humanoid_reference_hinge;
                if (hinge != null && hinge.Left != null && hinge.Left.Length == 3)
                    input.LeftAuthoredHinge = new Vector3(hinge.Left[0], hinge.Left[1], hinge.Left[2]);
                if (hinge != null && hinge.Right != null && hinge.Right.Length == 3)
                    input.RightAuthoredHinge = new Vector3(hinge.Right[0], hinge.Right[1], hinge.Right[2]);
            }
            foreach (var pair in slots)
            {
                int i;
                if (index.TryGetValue(pair.Value, out i)) input.Slots[pair.Key] = i;
            }
            return input;
        }

        /// <summary>
        /// The skeleton handed to BuildHumanAvatar for the declared mode,
        /// or null after an error. Files `_humanoidReference` either way.
        /// </summary>
        private static SkeletonBone[] ReferenceSkeleton(string mode, MRig rig,
                                                        Transform[] transforms,
                                                        Dictionary<string, Transform> slots)
        {
            var before = SnapshotLocals(transforms);
            var block = new JsonObj()
                .Set("mode", mode)
                .Set("declared", rig == null || string.IsNullOrWhiteSpace(rig.humanoid_reference)
                    ? null : rig.humanoid_reference)
                .Set("default_when_absent", HumanoidReferenceModelled)
                .Set("scene_transforms_changed", false)
                .Set("mesh_bind_changed", false)
                .Set("rig_pose_measures",
                    "rig_pose.* (rest angles, rest muscles, neutral, sweep) is "
                    + "measured on the LIVE scene transforms -- the modelled "
                    + "pose -- never on this skeleton. In computed_tpose mode "
                    + "the rest muscles are the modelled pose expressed against "
                    + "the computed T-pose reference.");

            // The solve runs in BOTH modes so a modelled build reports what
            // computed_tpose would have done; only computed_tpose applies it.
            TPoseSolver.Result solved = null;
            string solveError = null;
            try
            {
                solved = TPoseSolver.Solve(SolverInput(transforms, slots, rig,
                                                       mode == HumanoidReferenceComputedTPoseSwingPlanar),
                                           mode == HumanoidReferenceComputedTPoseSwing,
                                           mode == HumanoidReferenceComputedTPoseSwingBent
                                               || mode == HumanoidReferenceComputedTPoseSwingPlanar,
                                           mode == HumanoidReferenceComputedTPoseSwingHandCarried);
            }
            catch (Exception exc)
            {
                solveError = exc.ToString();
            }
            block.Set("solver", solved == null ? null : solved.Facts)
                 .Set("solver_exception", solveError);

            var modelled = transforms.Select(t => new SkeletonBone
            {
                name = t.name,
                position = t.localPosition,
                rotation = t.localRotation,
                scale = t.localScale,
            }).ToArray();

            if (mode == HumanoidReferenceModelled)
            {
                block.Set("applied", false)
                     .Set("skeleton_supplied",
                         "every transform's LIVE local pose (the modelled bind); "
                         + "Unity takes it as the T-pose reference")
                     .Set("computed_tpose_would_solve", solved != null && solved.Ok)
                     .Set("live_transforms_after_solve", LocalsAgainst(before, transforms));
                _humanoidReference = block;
                return modelled;
            }

            if (solved == null || !solved.Ok)
            {
                var why = solved == null
                    ? "the solver threw: " + (solveError ?? "unknown")
                    : string.Join(" | ", solved.Refusals.ToArray());
                Errors.Add("rig.humanoid_reference is " + HumanoidReferenceComputedTPose
                           + " but no T-pose reference could be computed: " + why
                           + ". The modelled skeleton is NOT substituted.");
                block.Set("applied", false)
                     .Set("skeleton_supplied", (string)null)
                     .Set("live_transforms_after_solve", LocalsAgainst(before, transforms));
                _humanoidReference = block;
                return null;
            }

            var skeleton = new SkeletonBone[transforms.Length];
            var replaced = 0;
            for (var i = 0; i < transforms.Length; i++)
            {
                var preserved = solved.Kind[i] == "local_preserved";
                if (!preserved) replaced += 1;
                skeleton[i] = new SkeletonBone
                {
                    name = transforms[i].name,
                    position = transforms[i].localPosition,
                    rotation = preserved ? transforms[i].localRotation
                                         : solved.LocalRotation[i],
                    scale = transforms[i].localScale,
                };
            }
            block.Set("applied", true)
                 .Set("skeleton_supplied",
                     "computed T-pose LOCAL ROTATIONS for " + replaced + " arm/leg "
                     + "chain bones (TPoseSolver " + TPoseSolver.Version + "); every "
                     + "other rotation and every position and scale as modelled")
                 .Set("rotations_replaced", replaced)
                 .Set("live_transforms_after_solve", LocalsAgainst(before, transforms));
            _humanoidReference = block;
            return skeleton;
        }

        public const string ReferenceReadbackKey = "reference_muscle_readback";

        /// <summary>
        /// THE TWIST THE SUPPLIED REFERENCE ITSELF SPENDS -- the subject of
        /// the `twist_consumed_at_rest` gate (factory/motion/gates.py).
        ///
        /// RigPose.cs reads the muscles of the LIVE bind. In modelled mode
        /// the bind IS the supplied skeleton, so that reading is this one.
        /// With a computed reference it is not: an A-pose bind read against
        /// a T-pose reference reports the bind's palm roll as twist, which
        /// is a POSE, not range the Avatar's rest definition has spent. So
        /// this poses the live transforms to the supplied SkeletonBone local
        /// rotations, reads GetHumanPose, and puts every transform back --
        /// and PROVES the restore bit-exact, component by component, because
        /// every later measurement and the saved prefab read this scene.
        ///
        /// Only transforms whose rotation differs bitwise from the supplied
        /// one are written (in modelled mode: none). Positions are never
        /// written; the skeleton carries the live positions by construction
        /// and that is checked, not assumed. A restore that is not bit-exact
        /// is an ERROR, never a warning. The block says `measured: false`
        /// with a reason whenever it cannot measure; the Python reader then
        /// files the gated fact ABSENT, never a substitute.
        ///
        /// Not a statement about Unity's zero-muscle neutral (its RELAXED
        /// pose) and not a demand that a T-pose read all-zero muscles: only
        /// the Twist values are gated; the rest are carried as measured.
        /// </summary>
        private static JsonObj ReferenceMuscleReadback(Animator animator, Transform root,
                                                       Transform[] transforms,
                                                       SkeletonBone[] skeleton)
        {
            var block = new JsonObj()
                .Set("at", "the live transforms posed to the supplied "
                           + "HumanDescription.skeleton local rotations, then "
                           + "HumanPoseHandler.GetHumanPose; restored afterwards")
                .Set("measured_by", "unity/bridge/TPoseReference.cs ReferenceMuscleReadback");
            if (animator == null || animator.avatar == null
                || !animator.avatar.isValid || !animator.avatar.isHuman)
            {
                return block.Set("measured", false)
                            .Set("reason", "no valid humanoid Avatar on the Animator");
            }
            if (transforms == null || skeleton == null || skeleton.Length != transforms.Length)
            {
                return block.Set("measured", false)
                            .Set("reason", "the supplied skeleton does not align with the live "
                                           + "transforms index for index");
            }
            for (var i = 0; i < transforms.Length; i++)
            {
                if (skeleton[i].name != transforms[i].name)
                {
                    return block.Set("measured", false)
                                .Set("reason", "skeleton[" + i + "] is '" + skeleton[i].name
                                               + "' but the live transform is '"
                                               + transforms[i].name + "'");
                }
                if (!SameBits(skeleton[i].position, transforms[i].localPosition))
                {
                    return block.Set("measured", false)
                                .Set("reason", "skeleton[" + i + "] '" + skeleton[i].name
                                               + "' carries a position that is not the live "
                                               + "one; only rotations are posed here");
                }
            }

            var before = SnapshotLocals(transforms);
            var written = new List<int>();
            HumanPoseHandler handler = null;
            JsonObj muscles = null;
            JsonObj control = null;
            string failure = null;
            try
            {
                for (var i = 0; i < transforms.Length; i++)
                {
                    if (SameBits(skeleton[i].rotation, transforms[i].localRotation)) continue;
                    transforms[i].localRotation = skeleton[i].rotation;
                    written.Add(i);
                }
                handler = new HumanPoseHandler(animator.avatar, root);
                var pose = new HumanPose();
                handler.GetHumanPose(ref pose);
                muscles = ArmMuscles(pose.muscles);
            }
            catch (Exception exc)
            {
                failure = exc.ToString();
            }
            finally
            {
                foreach (var i in written)
                {
                    transforms[i].localRotation = before.Rotation[i];
                }
            }

            // THE PROOF: every live local position and rotation, bit for bit.
            var mismatched = new List<string>();
            for (var i = 0; i < transforms.Length; i++)
            {
                if (!SameBits(before.Position[i], transforms[i].localPosition)
                    || !SameBits(before.Rotation[i], transforms[i].localRotation))
                {
                    mismatched.Add(transforms[i].name);
                }
            }
            var restore = new JsonObj()
                .Set("transforms", transforms.Length)
                .Set("rotations_posed", written.Count)
                .Set("bit_exact", mismatched.Count == 0)
                .SetStrings("mismatched", mismatched)
                .Set("worst_after_restore", LocalsAgainst(before, transforms));
            if (mismatched.Count > 0)
            {
                Errors.Add("the reference muscle readback did not restore the live "
                           + "transforms bit-exactly (" + mismatched.Count + " differ, first '"
                           + mismatched[0] + "'); the imported bind is no longer known "
                           + "to be what the scene holds");
            }

            // A CONTROL on the restored scene: the same handler reading the
            // bind, which RigPose.cs reports as rest_arm_muscles.
            if (failure == null && mismatched.Count == 0 && handler != null)
            {
                try
                {
                    var bindPose = new HumanPose();
                    handler.GetHumanPose(ref bindPose);
                    control = ArmMuscles(bindPose.muscles);
                }
                catch (Exception exc)
                {
                    failure = "control readback: " + exc;
                }
            }
            if (handler != null) handler.Dispose();

            block.Set("restore", restore);
            if (failure != null || muscles == null)
            {
                return block.Set("measured", false)
                            .Set("reason", failure ?? "no muscles were read");
            }
            return block.Set("measured", mismatched.Count == 0)
                        .Set("reason", mismatched.Count == 0 ? (string)null
                                 : "the restore was not bit-exact")
                        .Set("muscles", muscles)
                        .Set("control_bind_muscles", control);
        }

        /// <summary>
        /// Arm, forearm and hand muscles by HumanTrait name. "Forearm" does
        /// NOT contain "Arm" under an ordinal match -- the first version
        /// dropped both Forearm Twist In-Out muscles and left the twist fact
        /// ABSENT (verify-d5f8fe43-20260929T063802Z).
        /// </summary>
        public static JsonObj ArmMuscles(float[] values)
        {
            var o = new JsonObj();
            for (var i = 0; i < values.Length && i < HumanTrait.MuscleName.Length; i++)
            {
                var name = HumanTrait.MuscleName[i];
                if (name.IndexOf("Arm", StringComparison.Ordinal) < 0
                    && name.IndexOf("Forearm", StringComparison.Ordinal) < 0
                    && name.IndexOf(" Hand ", StringComparison.Ordinal) < 0)
                {
                    continue;
                }
                o.Set(name, values[i]);
            }
            return o;
        }

        private static int Bits(float f)
        {
            return BitConverter.ToInt32(BitConverter.GetBytes(f), 0);
        }

        private static bool SameBits(Vector3 a, Vector3 b)
        {
            return Bits(a.x) == Bits(b.x) && Bits(a.y) == Bits(b.y) && Bits(a.z) == Bits(b.z);
        }

        private static bool SameBits(Quaternion a, Quaternion b)
        {
            return Bits(a.x) == Bits(b.x) && Bits(a.y) == Bits(b.y)
                   && Bits(a.z) == Bits(b.z) && Bits(a.w) == Bits(b.w);
        }
    }
}
