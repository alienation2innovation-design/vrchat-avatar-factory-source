// A T-pose REFERENCE skeleton computed from a modelled rest pose.
//
// WHAT THIS IS FOR. `Assemble.BuildHumanoid` hands `AvatarBuilder.
// BuildHumanAvatar` a `HumanDescription.skeleton`, and Unity documents
// every `SkeletonBone` as "the T-pose position/rotation of the bone in
// local space". Until `rig.humanoid_reference: computed_tpose`, that
// list was every transform's LIVE local pose -- the modelled A-pose --
// so Unity took a 30.6 / 46.7 degree droop as its T-pose muscle
// reference and 136 % of the forearm twist range was spent at rest
// (RigPose.cs, e98e90a6: rest_is_t_pose false, rest_twist_worst 1.361).
// The FBX importer's "Enforce T-Pose" exists to fix exactly this on the
// importer path, which this factory does not use.
//
// WHAT THIS DOES NOT DO. It never moves a scene transform and never
// touches the skinned mesh bind. The output is a list of LOCAL ROTATIONS
// for the description only; local positions and scales stay as
// modelled, so every bone keeps its length and the skeleton keeps its
// proportions.
//
// WHICH WAY IS LEFT IS MEASURED, NOT ASSUMED (reference-2, 2026-09-29).
// Reference-1 hard-coded "+X is the avatar's left". The first Unity run
// (365a8304, verify-365a8304-20260929T004513Z) showed the rig the other
// way round -- LeftUpperArm at x = -0.2568 m, eyes toward +Z, Unity's
// ordinary facing -- and the supplied "T-pose" folded each arm ACROSS the
// chest (LeftHand from x -0.00536 to +0.00102, root-local), the palm
// normal pointed out of the back of the hand (thumb 31-51 mm on its far
// side), and the arm muscles at rest went past their range. Its own
// cross-check agreed with it, because the checker shared the convention.
// Now the side of the midline each UpperArm sits on, on the MODELLED
// pose, gives `LeftSign`; the lateral axis and the palm chirality both
// follow from it; two UpperArms at one x is a refusal; and where a thumb
// is mapped the palm normal must put the thumb on the palm's side, or the
// solve refuses.
//
// THE RULE, per side, on the MODELLED pose (root-local, Unity axes, +Y
// up, +Z forward; whether +X is the avatar's left is measured):
//
//   u  = UpperArm -> LowerArm,  f = LowerArm -> Hand         (unit)
//   h  = unit(cross(u, f))     the elbow hinge, undefined when the
//                              elbow is straighter than StraightElbowDeg
//   a  = Hand -> centroid of the non-thumb digit MCP heads   (unit)
//   row = principal direction of the MCP heads, run Index -> Little
//   n  = chirality * unit(cross(a, row))    palm normal, out of the palm
//
//   target: u, f, a  -> L  (the side's measured lateral); n -> -Y
//
//   dH = frame(a, n  -> L, -Y)                the hand: axis AND palm
//   hT = perp_L(dH * h)                        the hinge as the hand carries it
//   dF = frame(f, h  -> L, hT)                 forearm: axis AND hinge
//   dU = frame(u, h  -> L, hT)                 upper arm: axis AND hinge
//
// `frame(x, r -> X, R)` is the rotation taking axis x onto X and then
// rolling about X until r's perpendicular part lies on R's. Because all
// three bones map the SAME modelled hinge onto the SAME target hinge,
// their relative roll is preserved: the elbow's rest bend becomes pure
// swing about the hinge and no twist is manufactured between bones. The
// palm-down roll comes from the hand alone and propagates upward.
//
// The palm rule is `factory/limbs/frames.py hand_frame_from_rig`
// (wrist = palm bone head, MCP heads = each digit's first bone, thumb
// excluded, row oriented first digit -> last, normal = cross(axis,
// row)), ported here with one addition that Python leaves to its caller:
// the cyclic cross product is dorsal on one hand and palmar on the
// other, so `chirality` is -1 for Left and +1 for Right in Unity's
// frame. Both the raw and the signed normal are reported so the sign
// can be checked against the modelled pose rather than believed.
//
// Legs: UpperLeg and LowerLeg are aligned to -Y (straight down), the
// knee hinge carried like the elbow when it is defined and the minimal
// rotation used when it is not; the Foot keeps its WORLD rotation. Every
// other bone keeps its LOCAL rotation, so digits ride with the hand as a
// rigid body and helper bones ride with their parents.
//
// FAIL CLOSED. A missing arm slot, fewer than two non-thumb digits, a
// degenerate palm (row parallel to the axis) or a hinge that lands on
// the lateral axis is a REFUSAL with its reason, not a fallback to the
// modelled pose. `computed_tpose` was asked for; silently building the
// other thing is the failure this whole factory exists to prevent.
//
// PURE. Arrays in, arrays out, no Unity object touched: this file is
// compiled verbatim against a Vector3/Quaternion shim in
// tests/csharp/tpose_reference and run on a synthetic A-pose chain.
// Quaternion products, rotations and inverses are written out here
// rather than taken from UnityEngine so the harness and the editor run
// the same arithmetic (Hamilton product; world = parent * local).
using System;
using System.Collections.Generic;
using UnityEngine;

namespace AvatarFactory
{
    public static class TPoseSolver
    {
        public const string Version = "2026-09-29.tpose-reference-2";

        //: Below this elbow/knee bend the hinge is undefined and the
        //: palm-normal fallback (arm) or the minimal rotation (leg) is used.
        public const float StraightJointDeg = 1.0f;

        //: A reference vector whose part perpendicular to the axis is
        //: shorter than this carries no roll information.
        public const float DegenerateReference = 1e-3f;

        //: A segment shorter than this (metres) has no direction.
        public const float MinSegmentM = 1e-4f;

        //: Digits whose first bone marks the MCP row, in anatomical order,
        //: as `HumanBodyBones` spells them. The thumb is excluded because
        //: its MCP sits off the row (frames.py, `exclude=("Thumb",)`).
        public static readonly string[] RowDigits =
            { "Index", "Middle", "Ring", "Little" };

        public static readonly string[] Sides = { "Left", "Right" };

        public sealed class Input
        {
            public string[] Names;
            //: parent index, -1 for the root; parents need not precede
            //: children in the arrays
            public int[] Parent;
            public Vector3[] LocalPosition;
            public Quaternion[] LocalRotation;
            //: humanoid slot (HumanBodyBones spelling) -> index
            public Dictionary<string, int> Slots = new Dictionary<string, int>();
            //: rig.humanoid_reference_roll_deg (package B6 calibration): an
            //: extra roll of the reference's UPPER ARM about the side's lateral
            //: axis, degrees, right-handed about that axis. LowerArm and hand
            //: are untouched. 0 = none. Unity writes the round-trip
            //: UpperArm roll as reference roll + upperArmTwist x bend-plane twist
            //: (unity/tests/HumanoidRoundTrip), so this is the one term a rig
            //: can set; its value is CALIBRATED from the rig's own round trip.
            public float LeftRollDeg;
            public float RightRollDeg;
            //: B11: the same kind of roll for the LowerArm reference ONLY (the
            //: hand stays palm-down, so the digit hinges are untouched --
            //: a hand-carried reference tilted them 19-29 deg, E3). 0 = none.
            public float LeftForearmRollDeg;
            public float RightForearmRollDeg;
            //: EXPERIMENT computed_tpose_swing_planar: the AUTHORED elbow hinge per
            //: side (rig.humanoid_reference_hinge, avatar-root frame, Unity axes),
            //: used INSTEAD of the modelled rest triangle's normal, and the
            //: reference forearm is put in the plane perpendicular to it at the
            //: modelled flexion (the bind's carrying component removed from the
            //: REFERENCE only; the live bind is untouched). A zero vector refuses.
            public bool PlanarAuthored;
            public Vector3 LeftAuthoredHinge;
            public Vector3 RightAuthoredHinge;
        }

        public sealed class Result
        {
            public bool Ok;
            public List<string> Refusals = new List<string>();
            //: the T-pose skeleton, local; positions/scales are the input's
            public Quaternion[] LocalRotation;
            public Vector3[] WorldPosition;
            public Quaternion[] WorldRotation;
            public Vector3[] ModelledWorldPosition;
            public Quaternion[] ModelledWorldRotation;
            //: per bone: the world-space delta applied ("world_delta"),
            //: "world_preserved" or "local_preserved"
            public string[] Kind;
            public Quaternion[] Delta;
            public JsonObj Facts;
        }

        // -------------------------------------------------------------
        // quaternion arithmetic, written out
        // -------------------------------------------------------------

        public static Quaternion Mul(Quaternion a, Quaternion b)
        {
            return new Quaternion(
                a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                a.w * b.y + a.y * b.w + a.z * b.x - a.x * b.z,
                a.w * b.z + a.z * b.w + a.x * b.y - a.y * b.x,
                a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
        }

        /// <summary>Inverse of a unit quaternion (the conjugate), renormalised.</summary>
        public static Quaternion Inv(Quaternion q)
        {
            var n = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
            if (n <= 0f) return new Quaternion(0f, 0f, 0f, 1f);
            return new Quaternion(-q.x / n, -q.y / n, -q.z / n, q.w / n);
        }

        public static Quaternion Normalized(Quaternion q)
        {
            var n = (float)Math.Sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
            if (n <= 0f) return new Quaternion(0f, 0f, 0f, 1f);
            return new Quaternion(q.x / n, q.y / n, q.z / n, q.w / n);
        }

        public static Vector3 Rotate(Quaternion q, Vector3 v)
        {
            var u = new Vector3(q.x, q.y, q.z);
            var t = Vector3.Cross(u, v) * 2f;
            return v + t * q.w + Vector3.Cross(u, t);
        }

        public static Quaternion AxisAngle(Vector3 axis, float degrees)
        {
            var a = Unit(axis);
            var half = degrees * 0.5f * (float)(Math.PI / 180.0);
            var s = (float)Math.Sin(half);
            return new Quaternion(a.x * s, a.y * s, a.z * s, (float)Math.Cos(half));
        }

        /// <summary>
        /// Angle of a unit quaternion in [0, 180] degrees. atan2, not
        /// acos: in single precision acos(|w|) cannot resolve below
        /// ~0.02 degrees, and a residual that small would read as 0.02.
        /// </summary>
        public static float AngleDeg(Quaternion q)
        {
            var n = Normalized(q);
            var s = Math.Sqrt((double)n.x * n.x + (double)n.y * n.y + (double)n.z * n.z);
            return (float)(2.0 * Math.Atan2(s, Math.Abs((double)n.w)) * 180.0 / Math.PI);
        }

        public static Vector3 Axis(Quaternion q)
        {
            var v = new Vector3(q.x, q.y, q.z);
            if (q.w < 0f) v = -v;
            return v.sqrMagnitude > 0f ? Unit(v) : Vector3.zero;
        }

        /// <summary>Unit vector, or zero when the input is shorter than 1e-9.</summary>
        public static Vector3 Unit(Vector3 v)
        {
            var m = (float)Math.Sqrt((double)v.x * v.x + (double)v.y * v.y + (double)v.z * v.z);
            if (m < 1e-9f) return Vector3.zero;
            return new Vector3(v.x / m, v.y / m, v.z / m);
        }

        public static bool IsZero(Vector3 v)
        {
            return v.x == 0f && v.y == 0f && v.z == 0f;
        }

        public static float Len(Vector3 v)
        {
            return (float)Math.Sqrt((double)v.x * v.x + (double)v.y * v.y + (double)v.z * v.z);
        }

        /// <summary>The part of v perpendicular to unit axis a (NOT normalised).</summary>
        public static Vector3 Perp(Vector3 v, Vector3 a)
        {
            return v - a * Vector3.Dot(v, a);
        }

        public static float AngleBetweenDeg(Vector3 a, Vector3 b)
        {
            var ua = Unit(a);
            var ub = Unit(b);
            if (IsZero(ua) || IsZero(ub)) return 0f;
            // atan2(|cross|, dot): exact near 0 and 180 where acos is not
            var c = Vector3.Cross(ua, ub);
            var s = Math.Sqrt((double)c.x * c.x + (double)c.y * c.y + (double)c.z * c.z);
            return (float)(Math.Atan2(s, (double)Vector3.Dot(ua, ub)) * 180.0 / Math.PI);
        }

        /// <summary>Signed degrees from a to b about unit axis n, in (-180, 180].</summary>
        public static float SignedAngleDeg(Vector3 a, Vector3 b, Vector3 n)
        {
            var s = Vector3.Dot(Vector3.Cross(a, b), n);
            var c = Vector3.Dot(a, b);
            return (float)(Math.Atan2(s, c) * 180.0 / Math.PI);
        }

        /// <summary>
        /// Signed degrees between a direction and the horizontal plane;
        /// 0 is level, negative points down. The same figure RigPose.cs
        /// `BoneFromHorizontal` reads, on whichever pose is handed in.
        /// </summary>
        public static float FromHorizontalDeg(Vector3 direction)
        {
            var d = Unit(direction);
            var y = d.y;
            if (y > 1f) y = 1f;
            if (y < -1f) y = -1f;
            return (float)(Math.Asin(y) * 180.0 / Math.PI);
        }

        /// <summary>The shortest rotation taking unit a onto unit b.</summary>
        public static Quaternion ShortestArc(Vector3 a, Vector3 b)
        {
            var ua = Unit(a);
            var ub = Unit(b);
            var d = Vector3.Dot(ua, ub);
            if (d >= 1f - 1e-7f) return new Quaternion(0f, 0f, 0f, 1f);
            if (d <= -1f + 1e-7f)
            {
                // 180 degrees about any axis perpendicular to a
                var ortho = Math.Abs(ua.x) < 0.9f
                    ? Vector3.Cross(ua, new Vector3(1f, 0f, 0f))
                    : Vector3.Cross(ua, new Vector3(0f, 1f, 0f));
                return AxisAngle(ortho, 180f);
            }
            var c = Vector3.Cross(ua, ub);
            return Normalized(new Quaternion(c.x, c.y, c.z, 1f + d));
        }

        /// <summary>
        /// The rotation taking axis `fromAxis` onto `toAxis` and rolling
        /// about `toAxis` until `fromRef`'s perpendicular part lies on
        /// `toRef`'s. False when either reference is parallel to its axis
        /// (no roll information); `why` says which.
        /// </summary>
        public static bool FrameRotation(Vector3 fromAxis, Vector3 fromRef,
                                         Vector3 toAxis, Vector3 toRef,
                                         out Quaternion rotation, out string why)
        {
            rotation = new Quaternion(0f, 0f, 0f, 1f);
            why = null;
            var x = Unit(fromAxis);
            var X = Unit(toAxis);
            if (IsZero(x) || IsZero(X))
            {
                why = "an axis has no direction";
                return false;
            }
            var q1 = ShortestArc(x, X);
            var r1 = Perp(Rotate(q1, fromRef), X);
            var t = Perp(toRef, X);
            if (Len(r1) < DegenerateReference)
            {
                why = "the source reference is parallel to the axis";
                return false;
            }
            if (Len(t) < DegenerateReference)
            {
                why = "the target reference is parallel to the axis";
                return false;
            }
            var roll = SignedAngleDeg(Unit(r1), Unit(t), X);
            rotation = Normalized(Mul(AxisAngle(X, roll), q1));
            return true;
        }

        // -------------------------------------------------------------
        // the palm frame (frames.py hand_frame_from_rig, ported)
        // -------------------------------------------------------------

        public sealed class PalmFrame
        {
            public Vector3 Wrist;
            public Vector3 Centroid;
            public Vector3 Axis;        // wrist -> MCP centroid, unit
            public Vector3 Row;         // first -> last digit, unit
            public Vector3 RawNormal;   // cross(axis, row), unit
            public Vector3 Normal;      // chirality * RawNormal
            public float RowRmsOffLineM;
            public float Chirality;
            public List<string> Digits = new List<string>();
        }

        /// <summary>
        /// Principal direction of a few points by power iteration on their
        /// scatter matrix, seeded with and oriented along first -> last.
        /// </summary>
        public static Vector3 PrincipalDirection(IList<Vector3> pts, out float rmsOffLine)
        {
            rmsOffLine = 0f;
            var c = Vector3.zero;
            foreach (var p in pts) c += p;
            c = c / pts.Count;
            var span = pts[pts.Count - 1] - pts[0];
            var v = Unit(span);
            if (IsZero(v)) return Vector3.zero;
            // scatter matrix, upper triangle
            float xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
            foreach (var p in pts)
            {
                var r = p - c;
                xx += r.x * r.x; xy += r.x * r.y; xz += r.x * r.z;
                yy += r.y * r.y; yz += r.y * r.z; zz += r.z * r.z;
            }
            for (var i = 0; i < 32; i++)
            {
                var mv = new Vector3(xx * v.x + xy * v.y + xz * v.z,
                                     xy * v.x + yy * v.y + yz * v.z,
                                     xz * v.x + yz * v.y + zz * v.z);
                var nv = Unit(mv);
                if (IsZero(nv)) break;
                v = nv;
            }
            if (Vector3.Dot(v, span) < 0f) v = -v;
            var sum = 0.0;
            foreach (var p in pts)
            {
                var r = p - c;
                var off = Perp(r, v);
                sum += (double)off.sqrMagnitude;
            }
            rmsOffLine = (float)Math.Sqrt(sum / pts.Count);
            return v;
        }

        /// <summary>
        /// The cyclic cross product is dorsal on one hand and palmar on the
        /// other, and which depends on which way +X points relative to the
        /// avatar: -1 Left / +1 Right when +X is the avatar's left
        /// (leftSign +1), mirrored when it is the right.
        /// </summary>
        public static float Chirality(string side, float leftSign)
        {
            return (side == "Left" ? -1f : 1f) * leftSign;
        }

        /// <summary>The side's lateral direction: (+leftSign, 0, 0) for Left.</summary>
        public static Vector3 Lateral(string side, float leftSign)
        {
            return new Vector3((side == "Left" ? 1f : -1f) * leftSign, 0f, 0f);
        }

        /// <summary>
        /// +1 when the avatar's left is +X, -1 when it is -X, measured on
        /// the MODELLED pose from the two UpperArm positions. Refuses when
        /// an UpperArm is unmapped or both sit at one x.
        /// </summary>
        public static bool LeftSign(Input input, Vector3[] wp, out float sign, out string why)
        {
            sign = 0f;
            why = null;
            int iL, iR;
            if (!Slot(input, "LeftUpperArm", out iL) || !Slot(input, "RightUpperArm", out iR))
            {
                why = "the lateral axis needs both UpperArm slots mapped";
                return false;
            }
            var dx = wp[iL].x - wp[iR].x;
            if (Math.Abs(dx) < MinSegmentM)
            {
                why = "LeftUpperArm and RightUpperArm sit at the same x; which way is "
                      + "left cannot be measured";
                return false;
            }
            sign = dx > 0f ? 1f : -1f;
            return true;
        }

        /// <summary>
        /// The most distal mapped thumb bone's offset along the palm normal
        /// from the MCP centroid, metres; NaN when no thumb bone is mapped.
        /// Positive is the palm's side.
        /// </summary>
        public static float ThumbSide(string side, Input input, Vector3[] wp, PalmFrame palm)
        {
            foreach (var part in new[] { "Distal", "Intermediate", "Proximal" })
            {
                int i;
                if (Slot(input, side + "Thumb" + part, out i))
                {
                    return Vector3.Dot(wp[i] - palm.Centroid, palm.Normal);
                }
            }
            return float.NaN;
        }

        /// <summary>
        /// The palm frame for one side from world positions. `mcp` is in
        /// RowDigits order, thumb excluded, at least two entries.
        /// </summary>
        public static bool Palm(string side, float leftSign, Vector3 wrist, IList<Vector3> mcp,
                                IList<string> digits, out PalmFrame frame, out string why)
        {
            frame = null;
            why = null;
            if (mcp.Count < 2)
            {
                why = side + " hand: a palm frame needs at least two non-thumb "
                      + "digit MCP heads, got " + mcp.Count;
                return false;
            }
            var centroid = Vector3.zero;
            foreach (var p in mcp) centroid += p;
            centroid = centroid / mcp.Count;
            var axisRaw = centroid - wrist;
            if (Len(axisRaw) < MinSegmentM)
            {
                why = side + " hand: the MCP centroid coincides with the wrist";
                return false;
            }
            var axis = Unit(axisRaw);
            float rms;
            var row = PrincipalDirection(mcp, out rms);
            if (IsZero(row))
            {
                why = side + " hand: the MCP heads coincide; no row";
                return false;
            }
            var raw = Vector3.Cross(axis, row);
            if (Len(raw) < DegenerateReference)
            {
                why = side + " hand: the MCP row is parallel to the palm axis; "
                      + "no palm normal";
                return false;
            }
            var rawUnit = Unit(raw);
            frame = new PalmFrame
            {
                Wrist = wrist,
                Centroid = centroid,
                Axis = axis,
                Row = row,
                RawNormal = rawUnit,
                Chirality = Chirality(side, leftSign),
                Normal = rawUnit * Chirality(side, leftSign),
                RowRmsOffLineM = rms,
            };
            frame.Digits.AddRange(digits);
            return true;
        }

        // -------------------------------------------------------------
        // forward kinematics
        // -------------------------------------------------------------

        public static void Forward(int[] parent, Vector3[] localPos, Quaternion[] localRot,
                                   out Vector3[] worldPos, out Quaternion[] worldRot)
        {
            var n = parent.Length;
            worldPos = new Vector3[n];
            worldRot = new Quaternion[n];
            var done = new bool[n];
            for (var i = 0; i < n; i++) Resolve(i, parent, localPos, localRot, worldPos, worldRot, done, 0);
        }

        private static void Resolve(int i, int[] parent, Vector3[] lp, Quaternion[] lr,
                                    Vector3[] wp, Quaternion[] wr, bool[] done, int depth)
        {
            if (done[i]) return;
            if (depth > parent.Length)
            {
                throw new InvalidOperationException("the parent chain of bone " + i + " is cyclic");
            }
            var p = parent[i];
            if (p < 0)
            {
                wp[i] = lp[i];
                wr[i] = Normalized(lr[i]);
            }
            else
            {
                Resolve(p, parent, lp, lr, wp, wr, done, depth + 1);
                wr[i] = Normalized(Mul(wr[p], lr[i]));
                wp[i] = wp[p] + Rotate(wr[p], lp[i]);
            }
            done[i] = true;
        }

        // -------------------------------------------------------------
        // the solve
        // -------------------------------------------------------------

        private static bool Slot(Input input, string slot, out int index)
        {
            return input.Slots.TryGetValue(slot, out index);
        }

        /// <summary>
        /// Compute the T-pose reference. `Result.Ok` false means a refusal
        /// and `Result.Refusals` says why; the arrays are still filled with
        /// the MODELLED values so a caller can report, never apply.
        /// </summary>
        public static Result Solve(Input input)
        {
            return Solve(input, false);
        }

        /// <summary>
        /// `humerusSwing` (rig.humanoid_reference computed_tpose_swing): the
        /// elbow hinge target is the modelled hinge carried by the HUMERUS'S
        /// minimal swing onto the lateral axis, not by the palm-down hand.
        /// Reference-2 took the arm's roll from the hand, rolling the whole
        /// humerus to put the palm down, and Unity read the bind as Arm Twist
        /// -0.565 -- a static 73 deg humerus roll on every round trip at
        /// upperArmTwist 1 (verify-7988c601-...040024Z). With the swing the
        /// bind keeps its humerus roll; palm-down comes from forearm and hand.
        /// </summary>
        public static Result Solve(Input input, bool humerusSwing)
        {
            return Solve(input, humerusSwing, false);
        }

        /// <summary>
        /// `keepElbowBend` (rig.humanoid_reference computed_tpose_swing_bent,
        /// EXPERIMENT, package B 2026-09-29): exactly reference-3 except that
        /// the forearm is carried by the SAME humerus swing, so the reference
        /// keeps the modelled elbow bend in the swing-carried hinge plane.
        /// One variable against reference-3: whether the reference's elbow
        /// GEOMETRY (not its bone roll, which Unity was shown to ignore: a
        /// 16.4 deg hinge roll moved bind Arm Twist 0.009) sets the humanoid
        /// arm-twist zero. The hand target is unchanged (palm down).
        /// </summary>
        public static Result Solve(Input input, bool humerusSwing, bool keepElbowBend)
        {
            return Solve(input, humerusSwing, keepElbowBend, false);
        }

        /// <summary>
        /// `handCarried` (rig.humanoid_reference computed_tpose_swing_handcarried,
        /// EXPERIMENT B4, 2026-09-29): reference-3 with the HAND carried
        /// rigidly by the forearm -- its bind roll against the forearm kept --
        /// instead of forced palm-down. Tests whether Unity reconstructs the
        /// arm twist muscles from the hand's orientation (HB-hand).
        /// </summary>
        public static Result Solve(Input input, bool humerusSwing, bool keepElbowBend, bool handCarried)
        {
            var n = input.Names.Length;
            var result = new Result();
            Vector3[] wp;
            Quaternion[] wr;
            Forward(input.Parent, input.LocalPosition, input.LocalRotation, out wp, out wr);
            result.ModelledWorldPosition = wp;
            result.ModelledWorldRotation = wr;
            result.Kind = new string[n];
            result.Delta = new Quaternion[n];
            for (var i = 0; i < n; i++)
            {
                result.Kind[i] = "local_preserved";
                result.Delta[i] = new Quaternion(0f, 0f, 0f, 1f);
            }

            var facts = new JsonObj()
                .Set("solver_version", Version)
                .Set("frame", "avatar root local, metres, Unity axes (+Y up, +Z forward, "
                              + "left-handed); which way +X points is measured (left_sign)")
                .Set("conventions", new JsonObj()
                    .Set("lateral_axis", "Left (+left_sign, 0, 0), Right (-left_sign, 0, 0)")
                    .Set("palm_down", "palm normal -> (0,-1,0)")
                    .Set("palm_normal", "chirality * cross(hand axis, MCP row); row runs "
                                        + "Index -> Little (frames.py hand_frame_from_rig); "
                                        + "chirality (-1 Left, +1 Right) * left_sign so the normal "
                                        + "leaves the PALM; a mapped thumb must lie on its side")
                    .Set("hinge", "unit(cross(UpperArm->LowerArm, LowerArm->Hand)) on the "
                                  + "modelled pose; carried through the hand's rotation and "
                                  + "used as the roll reference of UpperArm and LowerArm")
                    .Set("straight_joint_deg", StraightJointDeg)
                    .Set("legs", "UpperLeg/LowerLeg -> (0,-1,0); knee hinge carried when "
                                 + "defined, minimal rotation otherwise; Foot world rotation "
                                 + "preserved")
                    .Set("unlisted_bones", "local rotation preserved (digits ride with the "
                                           + "hand; helpers ride with their parent)")
                    .Set("positions", "local positions and scales unchanged everywhere"));

            float leftSign;
            string lateralWhy;
            if (!LeftSign(input, wp, out leftSign, out lateralWhy))
            {
                result.Refusals.Add(lateralWhy);
                leftSign = 1f;   // reported beside the refusal; the solve is not Ok
            }
            facts.Set("left_sign", leftSign)
                .Set("left_sign_from", "sign(LeftUpperArm.x - RightUpperArm.x) on the modelled pose");
            var sides = new JsonObj();
            foreach (var side in Sides)
            {
                sides.Set(side, SolveArm(side, leftSign, input, wp, wr, result,
                                         humerusSwing || keepElbowBend || handCarried, keepElbowBend,
                                         handCarried));
            }
            var legs = new JsonObj();
            foreach (var side in Sides)
            {
                legs.Set(side, SolveLeg(side, input, wp, wr, result));
            }
            facts.Set("arms", sides).Set("legs", legs);

            // Compose the new skeleton whether or not the solve is
            // acceptable: a refused solve reports what it WOULD have done
            // with identity deltas where it could not decide.
            result.LocalRotation = new Quaternion[n];
            result.WorldPosition = new Vector3[n];
            result.WorldRotation = new Quaternion[n];
            var done = new bool[n];
            for (var i = 0; i < n; i++) Compose(i, input, result, done, 0);

            // PROVE IT on the composed skeleton, not on the deltas: the
            // arm figures below are recomputed from the T-pose world
            // positions the same way RigPose.cs would read them.
            var proof = new JsonObj();
            var worstArmDeg = 0f;
            var worstPalmDeg = 0f;
            foreach (var side in Sides)
            {
                var row = Measure(side, leftSign, input, result.WorldPosition, "tpose");
                proof.Set(side, row.Key);
                worstArmDeg = Math.Max(worstArmDeg, row.Value[0]);
                worstPalmDeg = Math.Max(worstPalmDeg, row.Value[1]);
            }
            facts.Set("tpose_measured", proof)
                .Set("tpose_worst_arm_from_lateral_deg", RoundF(worstArmDeg, 4))
                .Set("tpose_worst_palm_from_down_deg", RoundF(worstPalmDeg, 4));

            facts.Set("bones", BoneRows(input, result));
            facts.Set("tpose_world_positions_m", Positions(input, result.WorldPosition));
            facts.Set("modelled_world_positions_m", Positions(input, wp));
            facts.SetStrings("refusals", result.Refusals);
            result.Ok = result.Refusals.Count == 0;
            facts.Set("ok", result.Ok);
            result.Facts = facts;
            return result;
        }

        private static void Compose(int i, Input input, Result r, bool[] done, int depth)
        {
            if (done[i]) return;
            if (depth > input.Parent.Length)
            {
                throw new InvalidOperationException("the parent chain of bone " + i + " is cyclic");
            }
            var p = input.Parent[i];
            var parentRot = new Quaternion(0f, 0f, 0f, 1f);
            var parentPos = Vector3.zero;
            if (p >= 0)
            {
                Compose(p, input, r, done, depth + 1);
                parentRot = r.WorldRotation[p];
                parentPos = r.WorldPosition[p];
            }
            if (r.Kind[i] == "local_preserved")
            {
                r.LocalRotation[i] = input.LocalRotation[i];
                r.WorldRotation[i] = Normalized(Mul(parentRot, r.LocalRotation[i]));
            }
            else
            {
                // world_delta or world_preserved (delta identity)
                r.WorldRotation[i] = Normalized(Mul(r.Delta[i], r.ModelledWorldRotation[i]));
                r.LocalRotation[i] = Normalized(Mul(Inv(parentRot), r.WorldRotation[i]));
            }
            r.WorldPosition[i] = p < 0
                ? input.LocalPosition[i]
                : parentPos + Rotate(parentRot, input.LocalPosition[i]);
            done[i] = true;
        }

        private static bool ArmSlots(string side, Input input, out int iU, out int iF, out int iH,
                                     List<string> refusals)
        {
            var ok = true;
            if (!Slot(input, side + "UpperArm", out iU)) { refusals.Add(side + "UpperArm is not mapped"); ok = false; }
            if (!Slot(input, side + "LowerArm", out iF)) { refusals.Add(side + "LowerArm is not mapped"); ok = false; }
            if (!Slot(input, side + "Hand", out iH)) { refusals.Add(side + "Hand is not mapped"); ok = false; }
            return ok;
        }

        private static void Digits(string side, Input input, Vector3[] wp,
                                   List<Vector3> mcp, List<string> names)
        {
            foreach (var digit in RowDigits)
            {
                int idx;
                if (Slot(input, side + digit + "Proximal", out idx))
                {
                    mcp.Add(wp[idx]);
                    names.Add(digit);
                }
            }
        }

        private static JsonObj SolveArm(string side, float leftSign, Input input, Vector3[] wp,
                                        Quaternion[] wr, Result result, bool humerusSwing = false,
                                        bool keepElbowBend = false, bool handCarried = false)
        {
            var facts = new JsonObj();
            int iU, iF, iH;
            if (!ArmSlots(side, input, out iU, out iF, out iH, result.Refusals))
            {
                return facts.Set("solved", false);
            }
            var uRaw = wp[iF] - wp[iU];
            var fRaw = wp[iH] - wp[iF];
            if (Len(uRaw) < MinSegmentM || Len(fRaw) < MinSegmentM)
            {
                result.Refusals.Add(side + " arm: a segment has no length");
                return facts.Set("solved", false);
            }
            var u = Unit(uRaw);
            var f = Unit(fRaw);
            var elbowDeg = AngleBetweenDeg(u, f);

            var mcp = new List<Vector3>();
            var digits = new List<string>();
            Digits(side, input, wp, mcp, digits);
            PalmFrame palm;
            string why;
            if (!Palm(side, leftSign, wp[iH], mcp, digits, out palm, out why))
            {
                result.Refusals.Add(why);
                return facts.Set("solved", false);
            }
            var thumbSide = ThumbSide(side, input, wp, palm);
            if (!float.IsNaN(thumbSide) && thumbSide <= 0f)
            {
                result.Refusals.Add(side + " hand: the palm normal puts the thumb "
                                    + RoundF(-thumbSide * 1000f, 3) + " (root-local mm) on the "
                                    + "BACK of the hand; the palm side is contradicted, not guessed");
                return facts.Set("solved", false);
            }
            var wristDeg = AngleBetweenDeg(f, palm.Axis);

            Vector3 hinge;
            string hingeSource;
            if (elbowDeg >= StraightJointDeg)
            {
                hinge = Unit(Vector3.Cross(u, f));
                hingeSource = "elbow_bend";
            }
            else
            {
                // a straight elbow flexes toward the palm: the hinge is
                // perpendicular to the upper arm and to the palm normal
                hinge = Unit(Vector3.Cross(u, palm.Normal));
                hingeSource = "palm_normal_fallback (elbow straighter than "
                              + StraightJointDeg + " deg)";
                if (IsZero(hinge))
                {
                    result.Refusals.Add(side + " arm: the elbow is straight and the palm "
                                        + "normal is parallel to the upper arm; no hinge");
                    return facts.Set("solved", false);
                }
            }

            var authoredOffPerpDeg = 0f;
            if (input.PlanarAuthored)
            {
                var authored = side == "Left" ? input.LeftAuthoredHinge : input.RightAuthoredHinge;
                var perp = Unit(Perp(authored, u));
                if (IsZero(perp) || elbowDeg < StraightJointDeg)
                {
                    result.Refusals.Add(side + " arm: computed_tpose_swing_planar needs a declared "
                                        + "rig.humanoid_reference_hinge perpendicular to the upper arm and a "
                                        + "bent modelled elbow");
                    return facts.Set("solved", false);
                }
                authoredOffPerpDeg = AngleBetweenDeg(authored, perp);
                // orient to the modelled bend (polar vs pseudovector: the sense that bends the way the bind does)
                if (Vector3.Dot(perp, Unit(Vector3.Cross(u, f))) < 0f) perp = -perp;
                hinge = perp;
                hingeSource = "authored (rig.humanoid_reference_hinge)";
            }

            var lateral = Lateral(side, leftSign);
            var down = new Vector3(0f, -1f, 0f);

            Quaternion dH, dF, dU;
            if (!FrameRotation(palm.Axis, palm.Normal, lateral, down, out dH, out why))
            {
                result.Refusals.Add(side + " hand: " + why);
                return facts.Set("solved", false);
            }
            var carried = humerusSwing ? Rotate(ShortestArc(u, lateral), hinge) : Rotate(dH, hinge);
            var hingeT = Perp(carried, lateral);
            var hingeTiltDeg = AngleBetweenDeg(carried, hingeT);
            if (Len(hingeT) < DegenerateReference)
            {
                result.Refusals.Add(side + " arm: the hinge lands on the lateral axis once the "
                                    + "palm is down; the elbow bend has no roll reference");
                return facts.Set("solved", false);
            }
            hingeT = Unit(hingeT);
            var rollDeg = side == "Left" ? input.LeftRollDeg : input.RightRollDeg;
            var foreRollDeg = side == "Left" ? input.LeftForearmRollDeg : input.RightForearmRollDeg;
            if (keepElbowBend && input.PlanarAuthored)
            {
                // the forearm at the modelled flexion, IN THE PLANE PERPENDICULAR TO THE AUTHORED HINGE
                var plus = Rotate(AxisAngle(hinge, elbowDeg), u);
                var minus = Rotate(AxisAngle(hinge, -elbowDeg), u);
                var target = Vector3.Dot(plus, f) >= Vector3.Dot(minus, f) ? plus : minus;
                dF = Mul(ShortestArc(u, lateral), ShortestArc(f, target));
            }
            else if (keepElbowBend)
            {
                // the forearm rides the humerus's swing: bend kept, in its plane
                dF = ShortestArc(u, lateral);
            }
            else if (!FrameRotation(f, hinge, lateral, hingeT, out dF, out why))
            {
                result.Refusals.Add(side + " forearm: " + why);
                return facts.Set("solved", false);
            }
            if (!FrameRotation(u, hinge, lateral, hingeT, out dU, out why))
            {
                result.Refusals.Add(side + " upper arm: " + why);
                return facts.Set("solved", false);
            }
            if (rollDeg != 0f)
            {
                // the UPPER ARM's reference only: rolling the shared hinge also
                // rolled the forearm against the hand and raised its round trip
                // 17.7 -> 47.7 deg (verify-d5f8fe43-20260929T072500Z)
                dU = Quaternion.AngleAxis(rollDeg, lateral) * dU;
            }
            if (foreRollDeg != 0f)
            {
                // the LowerArm reference only; the hand keeps its palm-down target
                dF = Quaternion.AngleAxis(foreRollDeg, lateral) * dF;
            }

            if (handCarried)
            {
                // the hand rides the forearm: its bind roll against the forearm kept
                dH = dF;
            }
            result.Kind[iU] = "world_delta"; result.Delta[iU] = dU;
            result.Kind[iF] = "world_delta"; result.Delta[iF] = dF;
            result.Kind[iH] = "world_delta"; result.Delta[iH] = dH;

            var modelled = new JsonObj()
                .Set("upper_arm_from_horizontal_deg", RoundF(FromHorizontalDeg(u), 4))
                .Set("lower_arm_from_horizontal_deg", RoundF(FromHorizontalDeg(f), 4))
                .Set("hand_from_horizontal_deg", RoundF(FromHorizontalDeg(palm.Axis), 4))
                .Set("upper_arm_from_lateral_deg", RoundF(AngleBetweenDeg(u, lateral), 4))
                .Set("lower_arm_from_lateral_deg", RoundF(AngleBetweenDeg(f, lateral), 4))
                .Set("elbow_flexion_deg", RoundF(elbowDeg, 4))
                .Set("wrist_flexion_deg", RoundF(wristDeg, 4))
                .Set("upper_arm_dir", Vec(u))
                .Set("lower_arm_dir", Vec(f))
                .Set("hand_axis", Vec(palm.Axis))
                .Set("palm_normal", Vec(palm.Normal))
                .Set("palm_normal_raw_cross", Vec(palm.RawNormal))
                .Set("palm_normal_from_down_deg", RoundF(AngleBetweenDeg(palm.Normal, down), 4))
                .Set("hinge", Vec(hinge))
                .Set("hinge_source", hingeSource)
                .Set("mcp_row", Vec(palm.Row))
                .Set("mcp_row_rms_off_line_mm", RoundF(palm.RowRmsOffLineM * 1000f, 4))
                .SetStrings("mcp_digits", palm.Digits)
                .Set("chirality", palm.Chirality)
                .Set("lateral", Vec(lateral))
                .Set("measured_on", "modelled pose (the live scene transforms)");
            if (float.IsNaN(thumbSide)) modelled.Set("thumb_on_palm_side", "no thumb mapped; unchecked");
            else modelled.Set("thumb_on_palm_side", RoundF(thumbSide * 1000f, 4));
            // only in the planar experiment: every other mode's facts stay byte-identical to the fixtures
            if (input.PlanarAuthored) facts.Set("authored_hinge_off_perpendicular_deg", RoundF(authoredOffPerpDeg, 6));
            return facts.Set("solved", true)
                .Set("modelled", modelled)
                .Set("target_hinge", Vec(hingeT))
                .Set("hinge_tilt_off_lateral_deg", RoundF(hingeTiltDeg, 4))
                .Set("reference_roll_offset_deg", RoundF(rollDeg, 6))
                .Set("reference_forearm_roll_offset_deg", RoundF(foreRollDeg, 6))
                .Set("reference_hand", handCarried
                    ? "carried by the forearm (bind roll kept; not palm-down)"
                    : "palm down")
                .Set("reference_elbow", keepElbowBend && input.PlanarAuthored
                    ? "bent: planar about the authored hinge (modelled flexion kept, carrying removed)"
                    : keepElbowBend
                    ? "bent: the forearm carried by the humerus swing (modelled flexion kept)"
                    : "straight")
                .Set("hinge_target_from", humerusSwing ? "the humerus's minimal swing onto the lateral axis"
                                                       : "the palm-down hand")
                .Set("delta_world", new JsonObj()
                    .Set("UpperArm", Quat(dU))
                    .Set("LowerArm", Quat(dF))
                    .Set("Hand", Quat(dH)));
        }

        private static JsonObj SolveLeg(string side, Input input, Vector3[] wp, Quaternion[] wr,
                                        Result result)
        {
            var facts = new JsonObj();
            int iU, iL, iFoot;
            var haveU = Slot(input, side + "UpperLeg", out iU);
            var haveL = Slot(input, side + "LowerLeg", out iL);
            var haveFoot = Slot(input, side + "Foot", out iFoot);
            if (!haveU || !haveL)
            {
                result.Refusals.Add(side + " leg: UpperLeg and LowerLeg must both be mapped");
                return facts.Set("solved", false);
            }
            var down = new Vector3(0f, -1f, 0f);
            var tRaw = wp[iL] - wp[iU];
            if (Len(tRaw) < MinSegmentM)
            {
                result.Refusals.Add(side + " thigh has no length");
                return facts.Set("solved", false);
            }
            var t = Unit(tRaw);
            var dU = ShortestArc(t, down);
            result.Kind[iU] = "world_delta"; result.Delta[iU] = dU;
            facts.Set("thigh_from_vertical_deg_modelled", RoundF(AngleBetweenDeg(t, down), 4));

            if (haveFoot)
            {
                var sRaw = wp[iFoot] - wp[iL];
                if (Len(sRaw) < MinSegmentM)
                {
                    result.Refusals.Add(side + " shin has no length");
                    return facts.Set("solved", false);
                }
                var s = Unit(sRaw);
                var kneeDeg = AngleBetweenDeg(t, s);
                Quaternion dL;
                string hingeSource;
                if (kneeDeg >= StraightJointDeg)
                {
                    var k = Unit(Vector3.Cross(t, s));
                    var kT = Perp(Rotate(dU, k), down);
                    string why;
                    if (Len(kT) >= DegenerateReference
                        && FrameRotation(s, k, down, Unit(kT), out dL, out why))
                    {
                        hingeSource = "knee_bend";
                    }
                    else
                    {
                        dL = ShortestArc(s, down);
                        hingeSource = "minimal_rotation (knee hinge degenerate)";
                    }
                }
                else
                {
                    dL = ShortestArc(s, down);
                    hingeSource = "minimal_rotation (knee straighter than " + StraightJointDeg + " deg)";
                }
                result.Kind[iL] = "world_delta"; result.Delta[iL] = dL;
                result.Kind[iFoot] = "world_preserved";
                facts.Set("shin_from_vertical_deg_modelled", RoundF(AngleBetweenDeg(s, down), 4))
                    .Set("knee_flexion_deg_modelled", RoundF(kneeDeg, 4))
                    .Set("hinge_source", hingeSource)
                    .Set("foot", "world rotation preserved");
            }
            else
            {
                // no Foot slot: the shin has no measurable direction, so the
                // LowerLeg rides with the thigh and this is said
                facts.Set("shin", "no Foot slot mapped; LowerLeg keeps its local rotation");
            }
            return facts.Set("solved", true)
                .Set("delta_world", new JsonObj()
                    .Set("UpperLeg", Quat(result.Delta[iU]))
                    .Set("LowerLeg", Quat(result.Delta[iL])));
        }

        /// <summary>
        /// Arm figures recomputed from a set of world positions: value[0]
        /// is the worst |angle from the lateral axis| over UpperArm,
        /// LowerArm and hand axis; value[1] the palm normal's angle from
        /// straight down (or 0 when there is no palm).
        /// </summary>
        public static KeyValuePair<JsonObj, float[]> Measure(string side, float leftSign, Input input,
                                                             Vector3[] wp, string poseName)
        {
            var row = new JsonObj().Set("measured_on", poseName);
            var worst = new float[] { 0f, 0f };
            int iU, iF, iH;
            var scratch = new List<string>();
            if (!ArmSlots(side, input, out iU, out iF, out iH, scratch))
            {
                return new KeyValuePair<JsonObj, float[]>(row.Set("measured", false), worst);
            }
            var lateral = Lateral(side, leftSign);
            var down = new Vector3(0f, -1f, 0f);
            var u = Unit(wp[iF] - wp[iU]);
            var f = Unit(wp[iH] - wp[iF]);
            row.Set("measured", true)
                .Set("upper_arm_from_horizontal_deg", RoundF(FromHorizontalDeg(u), 4))
                .Set("lower_arm_from_horizontal_deg", RoundF(FromHorizontalDeg(f), 4))
                .Set("upper_arm_from_lateral_deg", RoundF(AngleBetweenDeg(u, lateral), 4))
                .Set("lower_arm_from_lateral_deg", RoundF(AngleBetweenDeg(f, lateral), 4))
                .Set("elbow_flexion_deg", RoundF(AngleBetweenDeg(u, f), 4));
            worst[0] = Math.Max(AngleBetweenDeg(u, lateral), AngleBetweenDeg(f, lateral));
            var mcp = new List<Vector3>();
            var digits = new List<string>();
            Digits(side, input, wp, mcp, digits);
            PalmFrame palm;
            string why;
            if (Palm(side, leftSign, wp[iH], mcp, digits, out palm, out why))
            {
                row.Set("hand_from_horizontal_deg", RoundF(FromHorizontalDeg(palm.Axis), 4))
                    .Set("hand_from_lateral_deg", RoundF(AngleBetweenDeg(palm.Axis, lateral), 4))
                    .Set("palm_normal", Vec(palm.Normal))
                    .Set("palm_normal_from_down_deg", RoundF(AngleBetweenDeg(palm.Normal, down), 4))
                    .Set("wrist_flexion_deg", RoundF(AngleBetweenDeg(f, palm.Axis), 4));
                worst[0] = Math.Max(worst[0], AngleBetweenDeg(palm.Axis, lateral));
                worst[1] = AngleBetweenDeg(palm.Normal, down);
            }
            else
            {
                row.Set("palm", "not measurable: " + why);
            }
            return new KeyValuePair<JsonObj, float[]>(row, worst);
        }

        private static JsonObj BoneRows(Input input, Result r)
        {
            var bySlot = new Dictionary<int, string>();
            foreach (var pair in input.Slots) bySlot[pair.Value] = pair.Key;
            var rows = new List<JsonObj>();
            for (var i = 0; i < input.Names.Length; i++)
            {
                if (r.Kind[i] == "local_preserved") continue;
                string slot;
                bySlot.TryGetValue(i, out slot);
                rows.Add(new JsonObj()
                    .Set("slot", slot)
                    .Set("bone", input.Names[i])
                    .Set("kind", r.Kind[i])
                    .Set("delta_world", Quat(r.Delta[i]))
                    .Set("local_rotation_modelled", Quat(input.LocalRotation[i]))
                    .Set("local_rotation_tpose", Quat(r.LocalRotation[i]))
                    .Set("local_rotation_change_deg",
                        RoundF(AngleDeg(Mul(Inv(input.LocalRotation[i]), r.LocalRotation[i])), 4))
                    .Set("world_position_modelled_m", Vec(r.ModelledWorldPosition[i]))
                    .Set("world_position_tpose_m", Vec(r.WorldPosition[i])));
            }
            var o = new JsonObj();
            o.SetObjects("changed", rows);
            o.Set("changed_count", rows.Count);
            o.Set("total", input.Names.Length);
            return o;
        }

        private static JsonObj Positions(Input input, Vector3[] wp)
        {
            var o = new JsonObj();
            var slots = new List<string>(input.Slots.Keys);
            slots.Sort(StringComparer.Ordinal);
            foreach (var slot in slots) o.Set(slot, Pos(wp[input.Slots[slot]]));
            return o;
        }

        public static JsonObj Vec(Vector3 v)
        {
            return new JsonObj().Set("x", RoundF(v.x, 6)).Set("y", RoundF(v.y, 6)).Set("z", RoundF(v.z, 6));
        }

        /// <summary>
        /// A POSITION the Python reader recomputes angles from, at full single
        /// precision. Six decimals was a 1e-6 quantum; Unity records Lord Z's
        /// root-local positions in FBX units (x0.01), where an MCP row spans
        /// ~3e-4, so rounding alone moved the recomputed palm normal 0.02-0.03
        /// deg -- past the 0.01 deg claim check (verify-365a8304-20260929T004513Z).
        /// </summary>
        public static JsonObj Pos(Vector3 v)
        {
            return new JsonObj().Set("x", RoundF(v.x, 9)).Set("y", RoundF(v.y, 9)).Set("z", RoundF(v.z, 9));
        }

        public static JsonObj Quat(Quaternion q)
        {
            var axis = Axis(q);
            return new JsonObj()
                .Set("x", RoundF(q.x, 7)).Set("y", RoundF(q.y, 7))
                .Set("z", RoundF(q.z, 7)).Set("w", RoundF(q.w, 7))
                .Set("angle_deg", RoundF(AngleDeg(q), 4))
                .Set("axis", Vec(axis));
        }

        private static float RoundF(float value, int places)
        {
            return (float)Math.Round(value, places);
        }
    }
}
