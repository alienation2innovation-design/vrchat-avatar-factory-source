// Port of tests/csharp/tpose_reference (Program.cs + the pytest wrapper's
// fixture comparisons) into Unity EditMode. The LIVE AvatarFactory.TPoseSolver
// is public and is called directly, on Unity's own Vector3/Quaternion; the
// frozen reference-1 solver is AvatarFactoryBefore.TPoseSolver
// (Frozen/TPoseSolverBeforeLateral.g.cs). Every former Expect is one test or
// one TestCase; the inventory is unity/tests/PORT-INVENTORY.md.
//
// Known-answer: a synthetic humanoid rests in the A-pose e98e90a6 measured
// (UpperArm -30.6 deg, LowerArm -46.7 deg from horizontal), palms 20 deg off
// palm-down, knees 3 deg bent. The solver must hand back straight arms on the
// lateral axis with palms down, carry the modelled elbow hinge to ONE target
// hinge, leave every other bone's local rotation and every local position
// untouched, mirror Left and Right, be idempotent on a T-pose, refuse when it
// cannot decide, and write the same JSON twice. Reference-2: the same A-pose
// MIRRORED (left at -X) and the real 365a8304 modelled positions; the frozen
// reference-1 solver must FOLD that rig's arms across the chest.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using AfBridgeTests.Support;
using AvatarFactory;
using NUnit.Framework;
using UnityEngine;

namespace AfBridgeTests.TPoseReference
{
    public class TPoseReferenceTests
    {
        const string RealRigFixture = "tests/csharp/tpose_reference/fixture/lord-z-365a8304-modelled.json";
        const string FactsFixtureDir = "tests/fixtures/humanoid_reference/";

        // ------------------------------------------------------------------
        // the harness's rig builder, unchanged except Unity's own types
        // ------------------------------------------------------------------
        static Vector3 V(double x, double y, double z) { return new Vector3((float)x, (float)y, (float)z); }

        sealed class Bone
        {
            public string Name;
            public string Slot;
            public int Parent;
            public Vector3 WorldPos;
            public Quaternion WorldRot;
        }

        static Quaternion Frame(Vector3 dir, float rollDeg)
        {
            var q = TPoseSolver.ShortestArc(new Vector3(0f, 1f, 0f), TPoseSolver.Unit(dir));
            return TPoseSolver.Normalized(TPoseSolver.Mul(TPoseSolver.AxisAngle(TPoseSolver.Unit(dir), rollDeg), q));
        }

        static Vector3 Dir(float fromHorizontalDeg, float lateralSign)
        {
            var r = fromHorizontalDeg * Math.PI / 180.0;
            return V(lateralSign * Math.Cos(r), Math.Sin(r), 0.0);
        }

        static Vector3 Rot(Vector3 v, Vector3 axis, float deg) { return TPoseSolver.Rotate(TPoseSolver.AxisAngle(axis, deg), v); }

        sealed class Rig
        {
            public List<Bone> Bones = new List<Bone>();
            public int Add(string name, string slot, int parent, Vector3 pos, Quaternion rot)
            {
                Bones.Add(new Bone { Name = name, Slot = slot, Parent = parent, WorldPos = pos, WorldRot = rot });
                return Bones.Count - 1;
            }
            public int Index(string slot) { return Bones.FindIndex(b => b.Slot == slot); }

            public TPoseSolver.Input ToInput()
            {
                var input = new TPoseSolver.Input
                {
                    Names = Bones.Select(b => b.Name).ToArray(),
                    Parent = Bones.Select(b => b.Parent).ToArray(),
                    LocalPosition = new Vector3[Bones.Count],
                    LocalRotation = new Quaternion[Bones.Count],
                };
                for (var i = 0; i < Bones.Count; i++)
                {
                    var b = Bones[i];
                    if (b.Parent < 0)
                    {
                        input.LocalPosition[i] = b.WorldPos;
                        input.LocalRotation[i] = b.WorldRot;
                    }
                    else
                    {
                        var p = Bones[b.Parent];
                        var inv = TPoseSolver.Inv(p.WorldRot);
                        input.LocalPosition[i] = TPoseSolver.Rotate(inv, b.WorldPos - p.WorldPos);
                        input.LocalRotation[i] = TPoseSolver.Normalized(TPoseSolver.Mul(inv, b.WorldRot));
                    }
                    if (b.Slot != null) input.Slots[b.Slot] = i;
                }
                return input;
            }
        }

        static Rig Build(float upperDeg, float lowerDeg, float palmOffDeg, int digits, float kneeDeg,
                         bool wristBend = true, float leftSign = 1f)
        {
            var rig = new Rig();
            var root = rig.Add("root", null, -1, V(0, 0, 0), Quaternion.identity);
            var hips = rig.Add("Hips", "Hips", root, V(0, 0.95, 0), Frame(V(0, 1, 0), 0f));
            var spine = rig.Add("Spine", "Spine", hips, V(0, 1.05, 0), Frame(V(0, 1, 0), 3f));
            var chest = rig.Add("Chest", "Chest", spine, V(0, 1.25, 0), Frame(V(0, 1, 0), -2f));
            var neck = rig.Add("Neck", "Neck", chest, V(0, 1.45, 0), Frame(V(0, 1, 0), 0f));
            rig.Add("Head", "Head", neck, V(0, 1.55, 0), Frame(V(0, 1, 0), 0f));
            foreach (var side in TPoseSolver.Sides)
            {
                var s = (side == "Left" ? 1f : -1f) * leftSign;
                var shoulder = rig.Add(side + "Shoulder", side + "Shoulder", chest,
                                       V(s * 0.06, 1.42, 0), Frame(V(s, 0, 0), 10f));
                var pU = V(s * 0.17, 1.42, 0);
                var u = Dir(upperDeg, s);
                var upper = rig.Add(side + "UpperArm", side + "UpperArm", shoulder, pU, Frame(u, 15f));
                var pF = pU + u * 0.28f;
                var f = Dir(lowerDeg, s);
                var lower = rig.Add(side + "LowerArm", side + "LowerArm", upper, pF, Frame(f, -25f));
                var pH = pF + f * 0.26f;
                var hand = rig.Add(side + "Hand", side + "Hand", lower, pH, Frame(f, 40f));
                var hinge = TPoseSolver.Unit(Vector3.Cross(u, f));
                var a = wristBend ? Rot(f, hinge, 6f) : f;
                var down = V(0, -1, 0);
                var nBase = TPoseSolver.Unit(TPoseSolver.Perp(down, a));
                var n = Rot(nBase, a, palmOffDeg);
                var row = Vector3.Cross(n, a) * TPoseSolver.Chirality(side, leftSign);
                var centroid = pH + a * 0.085f;
                var offsets = new[] { -0.03f, -0.01f, 0.01f, 0.03f };
                for (var d = 0; d < digits && d < TPoseSolver.RowDigits.Length; d++)
                {
                    var digit = TPoseSolver.RowDigits[d];
                    var jitter = n * ((d == 0 || d == 3) ? 0.0008f : -0.0008f);
                    var mcp = centroid + row * offsets[d] + jitter;
                    var prox = rig.Add(side + digit + "Proximal", side + digit + "Proximal", hand, mcp, Frame(a, 5f * d));
                    rig.Add(side + digit + "Intermediate", side + digit + "Intermediate", prox,
                            mcp + a * 0.03f, Frame(a, 0f));
                }
                var thumb = rig.Add(side + "ThumbProximal", side + "ThumbProximal", hand,
                                    pH + a * 0.03f + n * 0.02f - row * 0.02f, Frame(a, 0f));
                rig.Add(side + "ThumbIntermediate", side + "ThumbIntermediate", thumb,
                        pH + a * 0.06f + n * 0.03f - row * 0.03f, Frame(a, 0f));
                rig.Add(side + "LowerArmTwist", null, lower, pF + f * 0.13f, Frame(f, 0f));

                var pT = V(s * 0.1, 0.95, 0);
                var t = V(0, -1, 0);
                var upperLeg = rig.Add(side + "UpperLeg", side + "UpperLeg", hips, pT, Frame(t, 0f));
                var pK = pT + t * 0.45f;
                var sh = Rot(t, V(s, 0, 0), -s * kneeDeg);
                var lowerLeg = rig.Add(side + "LowerLeg", side + "LowerLeg", upperLeg, pK, Frame(sh, 0f));
                var pA = pK + sh * 0.45f;
                var foot = rig.Add(side + "Foot", side + "Foot", lowerLeg, pA, Frame(V(0, 0, 1), 0f));
                rig.Add(side + "Toes", side + "Toes", foot, pA + V(0, -0.05, 0.15), Frame(V(0, 0, 1), 0f));
            }
            return rig;
        }

        static float AngleDeg(Vector3 a, Vector3 b) { return TPoseSolver.AngleBetweenDeg(a, b); }
        static bool SameQ(Quaternion a, Quaternion b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; }
        static float QDeg(Quaternion a, Quaternion b) { return TPoseSolver.AngleDeg(TPoseSolver.Mul(TPoseSolver.Inv(a), b)); }

        /// The harness read `slot x y z` lines that run.sh wrote from this JSON
        /// with Python's repr; json.dump already wrote repr, so the raw number
        /// text is the same string and float.Parse sees the same input.
        static Rig RealRig(string jsonPath)
        {
            var doc = (Dictionary<string, object>)MiniJson.Parse(File.ReadAllText(jsonPath));
            var positions = (Dictionary<string, object>)doc["positions"];
            var pos = new Dictionary<string, Vector3>();
            foreach (var kv in positions.OrderBy(k => k.Key, StringComparer.Ordinal))
            {
                var p = (Dictionary<string, object>)kv.Value;
                Func<string, float> F = k => float.Parse(((JNum)p[k]).Raw, NumberStyles.Float, CultureInfo.InvariantCulture);
                pos[kv.Key] = new Vector3(F("x"), F("y"), F("z"));
            }
            Func<string, string[]> parentOf = slot =>
            {
                foreach (var side in TPoseSolver.Sides)
                {
                    if (!slot.StartsWith(side)) continue;
                    var rest = slot.Substring(side.Length);
                    switch (rest)
                    {
                        case "Shoulder": return new[] { "UpperChest", "Chest" };
                        case "UpperArm": return new[] { side + "Shoulder" };
                        case "LowerArm": return new[] { side + "UpperArm" };
                        case "Hand": return new[] { side + "LowerArm" };
                        case "UpperLeg": return new[] { "Hips" };
                        case "LowerLeg": return new[] { side + "UpperLeg" };
                        case "Foot": return new[] { side + "LowerLeg" };
                        case "Toes": return new[] { side + "Foot" };
                        case "Eye": return new[] { "Head" };
                    }
                    if (rest.EndsWith("Proximal")) return new[] { side + "Hand" };
                    if (rest.EndsWith("Intermediate")) return new[] { slot.Replace("Intermediate", "Proximal") };
                    if (rest.EndsWith("Distal")) return new[] { slot.Replace("Distal", "Intermediate") };
                }
                switch (slot)
                {
                    case "Spine": return new[] { "Hips" };
                    case "Chest": return new[] { "Spine" };
                    case "UpperChest": return new[] { "Chest" };
                    case "Neck": return new[] { "UpperChest", "Chest" };
                    case "Head": return new[] { "Neck" };
                    case "Jaw": return new[] { "Head" };
                }
                return new string[0];
            };
            var rig = new Rig();
            var root = rig.Add("root", null, -1, V(0, 0, 0), Quaternion.identity);
            var added = new Dictionary<string, int>();
            var pending = new List<string>(pos.Keys);
            pending.Sort(StringComparer.Ordinal);
            while (pending.Count > 0)
            {
                var progressed = false;
                foreach (var slot in pending.ToArray())
                {
                    var parents = parentOf(slot);
                    var parent = parents.FirstOrDefault(pos.ContainsKey);
                    if (slot != "Hips" && parent == null) return null;
                    if (parent != null && !added.ContainsKey(parent)) continue;
                    added[slot] = rig.Add(slot, slot, parent == null ? root : added[parent], pos[slot], Quaternion.identity);
                    pending.Remove(slot);
                    progressed = true;
                }
                if (!progressed) return null;
            }
            return rig;
        }

        static AvatarFactoryBefore.TPoseSolver.Input ToBefore(TPoseSolver.Input i)
        {
            var o = new AvatarFactoryBefore.TPoseSolver.Input
            {
                Names = i.Names, Parent = i.Parent, LocalPosition = i.LocalPosition, LocalRotation = i.LocalRotation,
            };
            foreach (var kv in i.Slots) o.Slots[kv.Key] = kv.Value;
            return o;
        }

        static string Refusals(TPoseSolver.Result r) { return string.Join(" | ", r.Refusals.ToArray()); }

        // ------------------------------------------------------------------
        // the solves, made once per run
        // ------------------------------------------------------------------
        static Rig aRig, tRig, mirRig;
        static TPoseSolver.Input aInput;
        static TPoseSolver.Result aRes, tRes, mirRes;

        [OneTimeSetUp]
        public void SolveTheSyntheticRigs()
        {
            aRig = Build(-30.6f, -46.7f, 20f, 4, 3f);
            aInput = aRig.ToInput();
            aRes = TPoseSolver.Solve(aInput);
            tRig = Build(0f, 0f, 0f, 4, 0f, wristBend: false);
            tRes = TPoseSolver.Solve(tRig.ToInput());
            mirRig = Build(-30.6f, -46.7f, 20f, 4, 3f, leftSign: -1f);
            mirRes = TPoseSolver.Solve(mirRig.ToInput());
        }

        static Rig realRig;
        static TPoseSolver.Result realRes;

        static void SolveReal()
        {
            if (realRes != null) return;
            realRig = RealRig(Env.Fixture(RealRigFixture));
            Assert.IsNotNull(realRig, "the real-rig fixture was read");
            realRes = TPoseSolver.Solve(realRig.ToInput());
        }

        static TPoseSolver.Result RefusedOneDigit(out Rig rig)
        {
            rig = Build(-30.6f, -46.7f, 20f, 1, 3f);
            return TPoseSolver.Solve(rig.ToInput());
        }

        // ================== the e98e90a6 A-pose ==================
        [Test]
        public void APoseSolves() { Assert.IsTrue(aRes.Ok, "solves (" + Refusals(aRes) + ")"); }

        static void Arm(string side, out int iU, out int iF, out int iH, out Vector3 L)
        {
            iU = aRig.Index(side + "UpperArm"); iF = aRig.Index(side + "LowerArm"); iH = aRig.Index(side + "Hand");
            L = V(side == "Left" ? 1f : -1f, 0, 0);
        }

        static Vector3 ModelledU(string side)
        {
            int iU, iF, iH; Vector3 L; Arm(side, out iU, out iF, out iH, out L);
            return TPoseSolver.Unit(aRes.ModelledWorldPosition[iF] - aRes.ModelledWorldPosition[iU]);
        }

        static Vector3 ModelledF(string side)
        {
            int iU, iF, iH; Vector3 L; Arm(side, out iU, out iF, out iH, out L);
            return TPoseSolver.Unit(aRes.ModelledWorldPosition[iH] - aRes.ModelledWorldPosition[iF]);
        }

        [TestCase("Left")] [TestCase("Right")]
        public void ModelledUpperArmReadsMinus30_6FromHorizontal(string side)
        {
            var h = TPoseSolver.FromHorizontalDeg(ModelledU(side));
            Assert.IsTrue(Math.Abs(h + 30.6f) < 0.01f, side + " modelled UpperArm reads -30.6 from horizontal (" + h + ")");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void ModelledLowerArmReadsMinus46_7FromHorizontal(string side)
        {
            var h = TPoseSolver.FromHorizontalDeg(ModelledF(side));
            Assert.IsTrue(Math.Abs(h + 46.7f) < 0.01f, side + " modelled LowerArm reads -46.7 from horizontal (" + h + ")");
        }

        static void TArm(string side, out Vector3 u, out Vector3 f, out Vector3 L)
        {
            int iU, iF, iH; Arm(side, out iU, out iF, out iH, out L);
            u = aRes.WorldPosition[iF] - aRes.WorldPosition[iU];
            f = aRes.WorldPosition[iH] - aRes.WorldPosition[iF];
        }

        [TestCase("Left")] [TestCase("Right")]
        public void TPoseUpperArmOnTheLateralAxis(string side)
        {
            Vector3 u, f, L; TArm(side, out u, out f, out L);
            Assert.IsTrue(AngleDeg(u, L) < 1e-3f, side + " T-pose UpperArm on the lateral axis (" + AngleDeg(u, L) + " deg off)");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void TPoseLowerArmOnTheLateralAxis(string side)
        {
            Vector3 u, f, L; TArm(side, out u, out f, out L);
            Assert.IsTrue(AngleDeg(f, L) < 1e-3f, side + " T-pose LowerArm on the lateral axis (" + AngleDeg(f, L) + " deg off)");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void TPoseElbowStraight(string side)
        {
            Vector3 u, f, L; TArm(side, out u, out f, out L);
            Assert.IsTrue(AngleDeg(u, f) < 1e-3f, side + " T-pose elbow straight (" + AngleDeg(u, f) + " deg)");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void BoneLengthsPreserved(string side)
        {
            Vector3 u, f, L; TArm(side, out u, out f, out L);
            Assert.IsTrue(Math.Abs(TPoseSolver.Len(u) - 0.28f) < 1e-5f && Math.Abs(TPoseSolver.Len(f) - 0.26f) < 1e-5f,
                          side + " bone lengths preserved (" + TPoseSolver.Len(u) + ", " + TPoseSolver.Len(f) + ")");
        }

        static bool TPalm(string side, out TPoseSolver.PalmFrame palm)
        {
            int iU, iF, iH; Vector3 L; Arm(side, out iU, out iF, out iH, out L);
            var mcp = new List<Vector3>();
            var digits = new List<string>();
            foreach (var d in TPoseSolver.RowDigits)
            {
                var idx = aRig.Index(side + d + "Proximal");
                if (idx >= 0) { mcp.Add(aRes.WorldPosition[idx]); digits.Add(d); }
            }
            string why;
            return TPoseSolver.Palm(side, 1f, aRes.WorldPosition[iH], mcp, digits, out palm, out why);
        }

        [TestCase("Left")] [TestCase("Right")]
        public void TPosePalmFrameMeasurable(string side)
        {
            TPoseSolver.PalmFrame palm;
            Assert.IsTrue(TPalm(side, out palm), side + " T-pose palm frame measurable");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void TPoseHandAxisOnTheLateralAxis(string side)
        {
            TPoseSolver.PalmFrame palm; TPalm(side, out palm);
            // the harness guarded this Expect with `if (palm != null)`; a null
            // palm is already the failure of TPosePalmFrameMeasurable
            if (palm == null) Assert.Fail(side + " no palm frame to measure (see TPosePalmFrameMeasurable)");
            var L = V(side == "Left" ? 1f : -1f, 0, 0);
            Assert.IsTrue(AngleDeg(palm.Axis, L) < 1e-3f, side + " T-pose hand axis on the lateral axis (" + AngleDeg(palm.Axis, L) + " deg off)");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void TPosePalmNormalStraightDown(string side)
        {
            TPoseSolver.PalmFrame palm; TPalm(side, out palm);
            if (palm == null) Assert.Fail(side + " no palm frame to measure (see TPosePalmFrameMeasurable)");
            var down = V(0, -1, 0);
            Assert.IsTrue(AngleDeg(palm.Normal, down) < 1e-3f, side + " T-pose palm normal straight down (" + AngleDeg(palm.Normal, down) + " deg off)");
        }

        static TPoseSolver.PalmFrame ModelledPalm(string side)
        {
            int iU, iF, iH; Vector3 L; Arm(side, out iU, out iF, out iH, out L);
            var mmcp = new List<Vector3>();
            var digits = new List<string>();
            foreach (var d in TPoseSolver.RowDigits)
            {
                mmcp.Add(aRes.ModelledWorldPosition[aRig.Index(side + d + "Proximal")]);
                if (aRig.Index(side + d + "Proximal") >= 0) digits.Add(d);
            }
            TPoseSolver.PalmFrame mpalm; string why;
            TPoseSolver.Palm(side, 1f, aRes.ModelledWorldPosition[iH], mmcp, digits, out mpalm, out why);
            return mpalm;
        }

        [TestCase("Left")] [TestCase("Right")]
        public void ModelledPalmRolled20DegFromTheDownMostNormal(string side)
        {
            var mpalm = ModelledPalm(side);
            var downMost = TPoseSolver.Unit(TPoseSolver.Perp(V(0, -1, 0), mpalm.Axis));
            Assert.IsTrue(Math.Abs(AngleDeg(mpalm.Normal, downMost) - 20f) < 0.01f,
                          side + " modelled palm rolled 20 deg from the down-most normal (" + AngleDeg(mpalm.Normal, downMost) + ")");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void ModelledPalmNormalFarFromDown(string side)
        {
            var mpalm = ModelledPalm(side);
            var down = V(0, -1, 0);
            Assert.IsTrue(AngleDeg(mpalm.Normal, down) > 50f,
                          side + " modelled palm normal far from down (" + AngleDeg(mpalm.Normal, down) + " deg), as an A-pose hand is");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void HingeCarriedConsistently(string side)
        {
            int iU, iF, iH; Vector3 L; Arm(side, out iU, out iF, out iH, out L);
            var hinge = TPoseSolver.Unit(Vector3.Cross(ModelledU(side), ModelledF(side)));
            var hU = TPoseSolver.Rotate(aRes.Delta[iU], hinge);
            var hF = TPoseSolver.Rotate(aRes.Delta[iF], hinge);
            var hH = TPoseSolver.Perp(TPoseSolver.Rotate(aRes.Delta[iH], hinge), L);
            Assert.IsTrue(AngleDeg(hU, hF) < 1e-3f && AngleDeg(hF, hH) < 1e-3f,
                          side + " hinge carried consistently (U-F " + AngleDeg(hU, hF) + ", F-H " + AngleDeg(hF, hH) + " deg)");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void ArmChainKindsAreWorldDelta(string side)
        {
            int iU, iF, iH; Vector3 L; Arm(side, out iU, out iF, out iH, out L);
            Assert.IsTrue(aRes.Kind[iU] == "world_delta" && aRes.Kind[iF] == "world_delta" && aRes.Kind[iH] == "world_delta",
                          side + " arm chain kinds are world_delta");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void IndexProximalRidesRigidlyWithTheHand(string side)
        {
            var iH = aRig.Index(side + "Hand");
            var idx = aRig.Index(side + "IndexProximal");
            var expected = TPoseSolver.Mul(aRes.Delta[iH], aRes.ModelledWorldRotation[idx]);
            Assert.IsTrue(QDeg(expected, aRes.WorldRotation[idx]) < 1e-3f, side + " IndexProximal rides rigidly with the hand");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void IndexProximalLocalRotationUntouched(string side)
        {
            var idx = aRig.Index(side + "IndexProximal");
            Assert.IsTrue(aRes.Kind[idx] == "local_preserved" && SameQ(aInput.LocalRotation[idx], aRes.LocalRotation[idx]),
                          side + " IndexProximal local rotation untouched");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void LowerArmTwistHelperRidesWithTheForearm(string side)
        {
            var iF = aRig.Index(side + "LowerArm");
            var twist = aRig.Bones.FindIndex(b => b.Name == side + "LowerArmTwist");
            Assert.IsTrue(QDeg(TPoseSolver.Mul(aRes.Delta[iF], aRes.ModelledWorldRotation[twist]), aRes.WorldRotation[twist]) < 1e-3f,
                          side + " LowerArmTwist helper rides with the forearm");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void LegStraightDown(string side)
        {
            int iT = aRig.Index(side + "UpperLeg"), iK = aRig.Index(side + "LowerLeg"), iA = aRig.Index(side + "Foot");
            var down = V(0, -1, 0);
            var thigh = aRes.WorldPosition[iK] - aRes.WorldPosition[iT];
            var shin = aRes.WorldPosition[iA] - aRes.WorldPosition[iK];
            Assert.IsTrue(AngleDeg(thigh, down) < 1e-3f && AngleDeg(shin, down) < 1e-3f,
                          side + " leg straight down (" + AngleDeg(thigh, down) + ", " + AngleDeg(shin, down) + " deg)");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void FootWorldRotationPreserved(string side)
        {
            var iA = aRig.Index(side + "Foot");
            Assert.IsTrue(aRes.Kind[iA] == "world_preserved" && QDeg(aRes.WorldRotation[iA], aRes.ModelledWorldRotation[iA]) < 1e-3f,
                          side + " Foot world rotation preserved");
        }

        [TestCase("root")] [TestCase("Hips")] [TestCase("Spine")] [TestCase("Chest")] [TestCase("Neck")]
        [TestCase("Head")] [TestCase("LeftShoulder")] [TestCase("RightShoulder")]
        public void BoneUntouched(string name)
        {
            var i = aRig.Bones.FindIndex(b => b.Name == name);
            Assert.IsTrue(aRes.Kind[i] == "local_preserved" && SameQ(aInput.LocalRotation[i], aRes.LocalRotation[i])
                          && (aRes.WorldPosition[i] - aRes.ModelledWorldPosition[i]).sqrMagnitude == 0f,
                          name + " untouched");
        }

        [Test]
        public void ForwardKinematicsConsistentAndEverySegmentLengthPreserved()
        {
            var worstFk = 0f;
            for (var i = 0; i < aInput.Names.Length; i++)
            {
                var p = aInput.Parent[i];
                if (p < 0) continue;
                var expect = aRes.WorldPosition[p] + TPoseSolver.Rotate(aRes.WorldRotation[p], aInput.LocalPosition[i]);
                worstFk = Math.Max(worstFk, (expect - aRes.WorldPosition[i]).magnitude);
                var len0 = (aRes.ModelledWorldPosition[i] - aRes.ModelledWorldPosition[p]).magnitude;
                var len1 = (aRes.WorldPosition[i] - aRes.WorldPosition[p]).magnitude;
                worstFk = Math.Max(worstFk, Math.Abs(len0 - len1));
            }
            Assert.IsTrue(worstFk < 1e-5f, "forward kinematics consistent and every segment length preserved (worst " + worstFk + " m)");
        }

        [Test]
        public void RightMirrorsLeftInTheTPoseSkeleton()
        {
            var worst = 0f;
            foreach (var slot in new[] { "UpperArm", "LowerArm", "Hand", "IndexProximal", "LittleProximal", "UpperLeg", "LowerLeg", "Foot" })
            {
                var l = aRes.WorldPosition[aRig.Index("Left" + slot)];
                var rr = aRes.WorldPosition[aRig.Index("Right" + slot)];
                worst = Math.Max(worst, Math.Max(Math.Abs(l.x + rr.x), Math.Max(Math.Abs(l.y - rr.y), Math.Abs(l.z - rr.z))));
            }
            Assert.IsTrue(worst < 1e-5f, "Right mirrors Left in the T-pose skeleton (worst " + worst + " m)");
        }

        [Test]
        public void FactsJsonCarriesTheTPosePositionsAndAnEmptyRefusalList()
        {
            var json = aRes.Facts.ToString();
            Assert.IsTrue(json.StartsWith("{") && json.Contains("\"tpose_world_positions_m\"") && json.Contains("\"refusals\":[]"),
                          "facts JSON carries the T-pose positions and an empty refusal list");
        }

        [Test]
        public void SolvingTwiceWritesByteIdenticalFacts()
        {
            Assert.IsTrue(TPoseSolver.Solve(aRig.ToInput()).Facts.ToString() == aRes.Facts.ToString(),
                          "solving twice writes byte-identical facts");
        }

        // ================== already in T-pose ==================
        [Test]
        public void TPoseInputSolves() { Assert.IsTrue(tRes.Ok, "solves (" + Refusals(tRes) + ")"); }

        [Test]
        public void TPoseInputEveryDeltaIsIdentity()
        {
            var worst = 0f;
            for (var i = 0; i < tRes.Delta.Length; i++) worst = Math.Max(worst, TPoseSolver.AngleDeg(tRes.Delta[i]));
            Assert.IsTrue(worst < 1e-3f, "worst delta " + worst + " deg");
        }

        [Test]
        public void APoseHingeFromTheElbowBendStraightElbowFallsBackToThePalmNormal()
        {
            Assert.IsTrue(aRes.Facts.ToString().Contains("\"hinge_source\":\"elbow_bend\"") && tRes.Facts.ToString().Contains("palm_normal_fallback"),
                          "A-pose hinge from the elbow bend; straight elbow falls back to the palm normal and says so");
        }

        // ================== mirrored facing: left at -X ==================
        [Test]
        public void MirroredSolves() { Assert.IsTrue(mirRes.Ok, "solves (" + Refusals(mirRes) + ")"); }

        [Test]
        public void MirroredLeftSignMeasuredAsMinus1() { Assert.IsTrue(mirRes.Facts.ToString().Contains("\"left_sign\":-1"), "left_sign measured as -1"); }

        [TestCase("Left")] [TestCase("Right")]
        public void MirroredTPoseArmOnItsOwnSidesLateralAxis(string side)
        {
            var L = TPoseSolver.Lateral(side, -1f);
            int iU = mirRig.Index(side + "UpperArm"), iF = mirRig.Index(side + "LowerArm"), iH = mirRig.Index(side + "Hand");
            var u = mirRes.WorldPosition[iF] - mirRes.WorldPosition[iU];
            var f = mirRes.WorldPosition[iH] - mirRes.WorldPosition[iF];
            Assert.IsTrue(AngleDeg(u, L) < 1e-3f && AngleDeg(f, L) < 1e-3f,
                          side + " T-pose arm on ITS OWN side's lateral axis (" + AngleDeg(u, L) + ", " + AngleDeg(f, L) + " deg off)");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void MirroredTPoseHandStaysOnTheArmsSideOfTheMidline(string side)
        {
            int iU = mirRig.Index(side + "UpperArm"), iH = mirRig.Index(side + "Hand");
            Assert.IsTrue(Math.Sign(mirRes.WorldPosition[iH].x) == Math.Sign(mirRes.ModelledWorldPosition[iU].x),
                          side + " T-pose hand stays on the arm's side of the midline (x " + mirRes.WorldPosition[iH].x + ")");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void MirroredTPosePalmNormalStraightDown(string side)
        {
            var iH = mirRig.Index(side + "Hand");
            var mcp = new List<Vector3>();
            var digits = new List<string>();
            foreach (var d in TPoseSolver.RowDigits) { mcp.Add(mirRes.WorldPosition[mirRig.Index(side + d + "Proximal")]); digits.Add(d); }
            TPoseSolver.PalmFrame palm; string why;
            TPoseSolver.Palm(side, -1f, mirRes.WorldPosition[iH], mcp, digits, out palm, out why);
            Assert.IsTrue(palm != null && AngleDeg(palm.Normal, V(0, -1, 0)) < 1e-3f,
                          side + " T-pose palm normal straight down (" + (palm == null ? why : AngleDeg(palm.Normal, V(0, -1, 0)).ToString()) + ")");
        }

        [Test]
        public void TheMirroredRigsTPoseIsTheMirrorOfTheOriginals()
        {
            var worst = 0f;
            foreach (var slot in new[] { "UpperArm", "LowerArm", "Hand", "IndexProximal", "LittleProximal" })
            {
                var a0 = aRes.WorldPosition[aRig.Index("Left" + slot)];
                var b0 = mirRes.WorldPosition[mirRig.Index("Left" + slot)];
                worst = Math.Max(worst, Math.Max(Math.Abs(a0.x + b0.x), Math.Max(Math.Abs(a0.y - b0.y), Math.Abs(a0.z - b0.z))));
            }
            Assert.IsTrue(worst < 1e-5f, "the mirrored rig's T-pose is the mirror of the original's (worst " + worst + ")");
        }

        // ================== the real rig: 365a8304 ==================
        [Test]
        public void RealRigFixtureWasRead()
        {
            var rig = RealRig(Env.Fixture(RealRigFixture));
            Assert.IsTrue(rig != null, "the real-rig fixture was read");
        }

        [Test]
        public void RealRigSolves() { SolveReal(); Assert.IsTrue(realRes.Ok, "solves (" + Refusals(realRes) + ")"); }

        [Test]
        public void RealRigLeftSignMeasuredAsMinus1()
        {
            SolveReal();
            Assert.IsTrue(realRes.Facts.ToString().Contains("\"left_sign\":-1"), "left_sign measured as -1 (LeftUpperArm at -X)");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void RealRigTPoseHandOnItsOwnSide(string side)
        {
            SolveReal();
            int iU = realRig.Index(side + "UpperArm"), iH = realRig.Index(side + "Hand");
            Assert.IsTrue(Math.Sign(realRes.WorldPosition[iH].x) == Math.Sign(realRes.ModelledWorldPosition[iU].x),
                          side + " T-pose hand on its own side (x " + realRes.WorldPosition[iH].x + ")");
        }

        [Test]
        public void RealRigBothThumbsOnThePalmSide()
        {
            SolveReal();
            var facts = realRes.Facts.ToString();
            Assert.IsTrue(facts.Contains("\"thumb_on_palm_side\":") && !facts.Contains("BACK of the hand"),
                          "both thumbs on the palm side of the solved palm normal");
        }

        [Test]
        public void NegativeFrozenReference1SolverFoldsBothArmsOfTheRealRig()
        {
            SolveReal();
            var before = AvatarFactoryBefore.TPoseSolver.Solve(ToBefore(realRig.ToInput()));
            var foldedL = Math.Sign(before.WorldPosition[realRig.Index("LeftHand")].x) != Math.Sign(before.ModelledWorldPosition[realRig.Index("LeftUpperArm")].x);
            var foldedR = Math.Sign(before.WorldPosition[realRig.Index("RightHand")].x) != Math.Sign(before.ModelledWorldPosition[realRig.Index("RightUpperArm")].x);
            Assert.IsTrue(before.Ok && foldedL && foldedR,
                          "NEGATIVE: the frozen reference-1 solver called it Ok and folded BOTH arms across the chest (" + foldedL + ", " + foldedR + ")");
        }

        // ================== refusals: report, never apply ==================
        [Test]
        public void AThumbOnTheBackOfTheHandIsRefused()
        {
            var thumbBack = Build(-30.6f, -46.7f, 20f, 4, 3f);
            var iH = thumbBack.Index("LeftHand");
            var mcp = new List<Vector3>();
            var digits = new List<string>();
            foreach (var d in TPoseSolver.RowDigits) { mcp.Add(thumbBack.Bones[thumbBack.Index("Left" + d + "Proximal")].WorldPos); digits.Add(d); }
            TPoseSolver.PalmFrame palm; string why;
            TPoseSolver.Palm("Left", 1f, thumbBack.Bones[iH].WorldPos, mcp, digits, out palm, out why);
            foreach (var part in new[] { "Proximal", "Intermediate" })
            {
                var b = thumbBack.Bones[thumbBack.Index("LeftThumb" + part)];
                b.WorldPos = b.WorldPos - palm.Normal * (2f * Vector3.Dot(b.WorldPos - palm.Centroid, palm.Normal));
            }
            var rtb = TPoseSolver.Solve(thumbBack.ToInput());
            Assert.IsTrue(!rtb.Ok && rtb.Refusals.Any(x => x.StartsWith("Left hand") && x.Contains("BACK of the hand")),
                          "a thumb on the back of the hand contradicts the palm side and is refused: " + Refusals(rtb));
        }

        [Test]
        public void TwoUpperArmsAtOneXAreRefused()
        {
            var sameX = Build(-30.6f, -46.7f, 20f, 4, 3f);
            sameX.Bones[sameX.Index("RightUpperArm")].WorldPos = sameX.Bones[sameX.Index("LeftUpperArm")].WorldPos;
            var rsx = TPoseSolver.Solve(sameX.ToInput());
            Assert.IsTrue(!rsx.Ok && rsx.Refusals.Any(x => x.Contains("same x")), "two UpperArms at one x: which way is left is refused, not assumed");
        }

        [Test]
        public void TwoNonThumbDigitsAreEnoughForAPalmFrame()
        {
            Assert.IsTrue(TPoseSolver.Solve(Build(-30.6f, -46.7f, 20f, 2, 3f).ToInput()).Ok, "two non-thumb digits are enough for a palm frame");
        }

        [Test]
        public void OneDigitPerHandIsRefused()
        {
            Rig one; var ro = RefusedOneDigit(out one);
            Assert.IsTrue(!ro.Ok && ro.Refusals.Any(x => x.Contains("at least two non-thumb")), "one digit per hand is refused: " + Refusals(ro));
        }

        [Test]
        public void ARefusedArmKeepsIdentityDeltas()
        {
            Rig one; var ro = RefusedOneDigit(out one);
            var iLU = one.Index("LeftUpperArm");
            Assert.IsTrue(ro.Kind[iLU] == "local_preserved" && TPoseSolver.AngleDeg(ro.Delta[iLU]) == 0f, "a refused arm keeps identity deltas (nothing half-applied)");
        }

        [Test]
        public void RefusedFactsSayOkFalse()
        {
            Rig one; var ro = RefusedOneDigit(out one);
            Assert.IsTrue(ro.Facts.ToString().Contains("\"ok\":false"), "refused facts say ok:false");
        }

        static TPoseSolver.Result NoRightHand(out Rig rig)
        {
            rig = Build(-30.6f, -46.7f, 20f, 4, 3f);
            rig.Bones[rig.Index("RightHand")].Slot = null;
            return TPoseSolver.Solve(rig.ToInput());
        }

        [Test]
        public void AnUnmappedRightHandIsRefusedByName()
        {
            Rig rig; var rn = NoRightHand(out rig);
            Assert.IsTrue(!rn.Ok && rn.Refusals.Any(x => x.Contains("RightHand is not mapped")), "an unmapped RightHand is refused by name");
        }

        [Test]
        public void TheOtherArmStillSolvedAndIsReported()
        {
            Rig rig; var rn = NoRightHand(out rig);
            Assert.IsTrue(rn.Kind[rig.Index("LeftHand")] == "world_delta", "the other arm still solved and is reported");
        }

        [Test]
        public void ALegWithoutLowerLegIsRefused()
        {
            var noLeg = Build(-30.6f, -46.7f, 20f, 4, 3f);
            noLeg.Bones[noLeg.Index("LeftLowerLeg")].Slot = null;
            Assert.IsFalse(TPoseSolver.Solve(noLeg.ToInput()).Ok, "a leg without LowerLeg is refused");
        }

        // ================== the pytest wrapper's output comparisons ==================
        // run.sh wrote each case's facts to out_dir and the wrapper compared them
        // with the committed fixtures (`_close`, 1e-6) and read them back through
        // factory/avatar/humanoid_reference.py. The comparison runs HERE; the
        // facts are also emitted to AF_UNITY_TEST_OUT/tpose_reference so the
        // Python reader still reads what this C# actually wrote.

        static Dictionary<string, object> Facts(TPoseSolver.Result r) { return new JsonView(r.Facts).Values; }

        static void CloseToFixture(string name, TPoseSolver.Result r)
        {
            var fixture = MiniJson.Parse(File.ReadAllText(Env.Fixture(FactsFixtureDir + name + ".solver.json")));
            var diff = JsonClose.Diff(Facts(r), fixture, 1e-6);
            Assert.IsNull(diff, name + ": the emitted facts differ from the committed fixture (regenerate it when the solver changes): " + diff);
        }

        [Test]
        public void APoseFactsMatchTheCommittedFixture() { CloseToFixture("a-pose", aRes); }

        [Test]
        public void MirroredFactsMatchTheCommittedFixture() { CloseToFixture("a-pose-mirrored", mirRes); }

        [Test]
        public void RealRigFactsMatchTheCommittedFixture() { SolveReal(); CloseToFixture("lord-z-365a8304", realRes); }

        [Test]
        public void EmittedRefusedFactsAreNotOkAndCarryRefusals()
        {
            Rig one; var f = Facts(RefusedOneDigit(out one));
            var refusals = f["refusals"] as List<object>;
            Assert.IsTrue(false.Equals(f["ok"]) && refusals != null && refusals.Count > 0, "refused-one-digit: ok false with refusals");
        }

        [Test]
        public void EmittedTPoseFactsAreOkWithAWorstArmUnder1e3()
        {
            var f = Facts(tRes);
            var worst = f["tpose_worst_arm_from_lateral_deg"] as JNum;
            Assert.IsTrue(true.Equals(f["ok"]) && worst != null && worst.Value < 1e-3, "t-pose: ok and worst arm from lateral < 1e-3 (" + worst + ")");
        }

        [Test]
        public void EmittedMirroredAndRealFactsAreOkWithLeftSignMinus1()
        {
            SolveReal();
            foreach (var kv in new[] { new KeyValuePair<string, TPoseSolver.Result>("a-pose-mirrored", mirRes),
                                       new KeyValuePair<string, TPoseSolver.Result>("lord-z-365a8304", realRes) })
            {
                var f = Facts(kv.Value);
                var sign = f["left_sign"] as JNum;
                Assert.IsTrue(true.Equals(f["ok"]) && sign != null && sign.Value == -1.0, kv.Key + ": ok and left_sign -1");
            }
        }

        // ====== reference-4 EXPERIMENT: swing with the elbow bend kept ======
        // package B 2026-09-29: reference-3 exactly, except the forearm rides
        // the humerus swing, so the reference keeps the modelled flexion
        static TPoseSolver.Result bentRes, swingRes;

        static void SolveBent()
        {
            if (bentRes != null) return;
            bentRes = TPoseSolver.Solve(aInput, true, true);
            swingRes = TPoseSolver.Solve(aInput, true);
        }

        [TestCase("Left")] [TestCase("Right")]
        public void SwingBentUpperArmOnTheLateralAxisAndIdenticalToReference3(string side)
        {
            SolveBent();
            Assert.IsTrue(bentRes.Ok, "solves (" + Refusals(bentRes) + ")");
            int iU, iF, iH; Vector3 L; Arm(side, out iU, out iF, out iH, out L);
            var u = bentRes.WorldPosition[iF] - bentRes.WorldPosition[iU];
            Assert.IsTrue(AngleDeg(u, L) < 1e-3f, side + " UpperArm on the lateral axis (" + AngleDeg(u, L) + ")");
            var q = Quaternion.Inverse(swingRes.WorldRotation[iU]) * bentRes.WorldRotation[iU];
            Assert.IsTrue(Quaternion.Angle(Quaternion.identity, q) < 1e-3f,
                          side + " UpperArm reference identical to reference-3 (" + Quaternion.Angle(Quaternion.identity, q) + " deg)");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void SwingBentKeepsTheModelledElbowFlexionInItsPlane(string side)
        {
            SolveBent();
            int iU, iF, iH; Vector3 L; Arm(side, out iU, out iF, out iH, out L);
            var u = bentRes.WorldPosition[iF] - bentRes.WorldPosition[iU];
            var f = bentRes.WorldPosition[iH] - bentRes.WorldPosition[iF];
            var modelled = AngleDeg(ModelledU(side), ModelledF(side));
            Assert.IsTrue(modelled > 10f, side + " the fixture's elbow is bent (" + modelled + ")");
            Assert.IsTrue(Math.Abs(AngleDeg(u, f) - modelled) < 1e-2f,
                          side + " reference flexion " + AngleDeg(u, f) + " = modelled " + modelled);
            // the forearm is the modelled forearm carried by the humerus swing
            var carried = TPoseSolver.Rotate(TPoseSolver.ShortestArc(ModelledU(side), L), ModelledF(side));
            Assert.IsTrue(AngleDeg(f, carried) < 1e-2f, side + " forearm in the swing-carried plane (" + AngleDeg(f, carried) + ")");
        }

        [TestCase("Left")] [TestCase("Right")]
        public void SwingBentHandTargetUnchangedFromReference3(string side)
        {
            SolveBent();
            int iU, iF, iH; Vector3 L; Arm(side, out iU, out iF, out iH, out L);
            var q = Quaternion.Inverse(swingRes.WorldRotation[iH]) * bentRes.WorldRotation[iH];
            Assert.IsTrue(Quaternion.Angle(Quaternion.identity, q) < 1e-3f,
                          side + " Hand world rotation identical to reference-3 (" + Quaternion.Angle(Quaternion.identity, q) + " deg)");
        }

        // ====== B4 EXPERIMENT: swing with the hand carried by the forearm ======
        static TPoseSolver.Result carriedRes;

        static void SolveCarried()
        {
            SolveBent();
            if (carriedRes == null) carriedRes = TPoseSolver.Solve(aInput, true, false, true);
        }

        [TestCase("Left")] [TestCase("Right")]
        public void HandCarriedArmChainIdenticalToReference3(string side)
        {
            SolveCarried();
            Assert.IsTrue(carriedRes.Ok, "solves (" + Refusals(carriedRes) + ")");
            int iU, iF, iH; Vector3 L; Arm(side, out iU, out iF, out iH, out L);
            foreach (var i in new[] { iU, iF })
            {
                var q = Quaternion.Inverse(swingRes.WorldRotation[i]) * carriedRes.WorldRotation[i];
                Assert.IsTrue(Quaternion.Angle(Quaternion.identity, q) < 1e-3f,
                              side + " bone " + i + " identical to reference-3 (" + Quaternion.Angle(Quaternion.identity, q) + " deg)");
            }
        }

        [TestCase("Left")] [TestCase("Right")]
        public void HandCarriedKeepsTheBindHandRelativeToTheForearm(string side)
        {
            SolveCarried();
            int iU, iF, iH; Vector3 L; Arm(side, out iU, out iF, out iH, out L);
            var bindRel = Quaternion.Inverse(carriedRes.ModelledWorldRotation[iF]) * carriedRes.ModelledWorldRotation[iH];
            var refRel = Quaternion.Inverse(carriedRes.WorldRotation[iF]) * carriedRes.WorldRotation[iH];
            var d = Quaternion.Angle(bindRel, refRel);
            Assert.IsTrue(d < 1e-2f, side + " hand-vs-forearm rotation kept (" + d + " deg)");
            // and it is NOT palm-down: the fixture's palm is rolled 20 deg
            var palmDown = Quaternion.Inverse(swingRes.WorldRotation[iF]) * swingRes.WorldRotation[iH];
            Assert.IsTrue(Quaternion.Angle(palmDown, refRel) > 5f, side + " differs from the palm-down hand");
        }

        // ====== B6 calibration: an extra reference roll about the lateral axis ======
        [TestCase("Left:30")] [TestCase("Right:-45")]
        public void ReferenceRollOffsetRollsOnlyTheUpperArmAboutTheLateralAxis(string sideDeg)
        {
            var parts = sideDeg.Split(':');
            var side = parts[0];
            var deg = float.Parse(parts[1], CultureInfo.InvariantCulture);
            SolveBent();
            var input = aRig.ToInput();
            if (side == "Left") input.LeftRollDeg = deg; else input.RightRollDeg = deg;
            var rolled = TPoseSolver.Solve(input, true);
            Assert.IsTrue(rolled.Ok, "solves (" + Refusals(rolled) + ")");
            int iU, iF, iH; Vector3 L; Arm(side, out iU, out iF, out iH, out L);
            var lat = TPoseSolver.Unit(swingRes.WorldPosition[iF] - swingRes.WorldPosition[iU]);
            Assert.IsTrue(Quaternion.Angle(swingRes.WorldRotation[iF], rolled.WorldRotation[iF]) < 1e-3f,
                          side + " LowerArm untouched");
            foreach (var i in new[] { iU })
            {
                // rolled = AngleAxis(deg, lateral) * reference-3, the rotation applied in world space
                var d = rolled.WorldRotation[i] * Quaternion.Inverse(swingRes.WorldRotation[i]);
                float a; Vector3 ax; d.ToAngleAxis(out a, out ax);
                if (Vector3.Dot(ax, lat) < 0f) { a = -a; ax = -ax; }
                if (a > 180f) a -= 360f;
                Assert.IsTrue(Math.Abs(Math.Abs(a) - Math.Abs(deg)) < 1e-2f && AngleDeg(ax, lat) < 1e-2f,
                              side + " bone " + i + " rolled " + a + " deg about " + ax + ", expected " + deg + " about the lateral axis");
            }
            var h = Quaternion.Inverse(swingRes.WorldRotation[iH]) * rolled.WorldRotation[iH];
            Assert.IsTrue(Quaternion.Angle(Quaternion.identity, h) < 1e-3f, side + " hand untouched");
            Assert.IsTrue((rolled.WorldPosition[iH] - swingRes.WorldPosition[iH]).magnitude < 1e-5f, side + " positions untouched");
            var other = side == "Left" ? "Right" : "Left";
            int jU, jF, jH; Vector3 L2; Arm(other, out jU, out jF, out jH, out L2);
            Assert.IsTrue(Quaternion.Angle(swingRes.WorldRotation[jU], rolled.WorldRotation[jU]) < 1e-3f, other + " side untouched");
        }

        // ====== B11: a forearm (LowerArm-only) reference roll ======
        [TestCase("Left:25")] [TestCase("Right:-35")]
        public void ForearmRollOffsetRollsOnlyTheLowerArmAboutTheLateralAxis(string sideDeg)
        {
            SolveBent();
            var parts = sideDeg.Split(':');
            var side = parts[0];
            var deg = float.Parse(parts[1], CultureInfo.InvariantCulture);
            var input = aRig.ToInput();
            if (side == "Left") input.LeftForearmRollDeg = deg; else input.RightForearmRollDeg = deg;
            var rolled = TPoseSolver.Solve(input, true);
            Assert.IsTrue(rolled.Ok, "solves (" + Refusals(rolled) + ")");
            int iU, iF, iH; Vector3 L; Arm(side, out iU, out iF, out iH, out L);
            var lat = TPoseSolver.Unit(swingRes.WorldPosition[iF] - swingRes.WorldPosition[iU]);
            var d = rolled.WorldRotation[iF] * Quaternion.Inverse(swingRes.WorldRotation[iF]);
            float a; Vector3 ax; d.ToAngleAxis(out a, out ax);
            if (Vector3.Dot(ax, lat) < 0f) { a = -a; ax = -ax; }
            if (a > 180f) a -= 360f;
            Assert.IsTrue(Math.Abs(Math.Abs(a) - Math.Abs(deg)) < 1e-2f && AngleDeg(ax, lat) < 1e-2f,
                          side + " LowerArm rolled " + a + " about " + ax + ", expected " + deg);
            Assert.IsTrue(AvatarFactory.PreciseAngle.Deg(swingRes.WorldRotation[iU], rolled.WorldRotation[iU]) < 1e-3,
                          side + " UpperArm untouched");
            Assert.IsTrue(AvatarFactory.PreciseAngle.Deg(swingRes.WorldRotation[iH], rolled.WorldRotation[iH]) < 1e-3,
                          side + " Hand untouched (palm-down kept)");
            Assert.IsTrue((rolled.WorldPosition[iH] - swingRes.WorldPosition[iH]).magnitude < 1e-5f, side + " positions untouched");
        }

        [Test]
        public void ReferenceReadbackKeepsEveryArmForearmAndHandTwistMuscle()
        {
            var values = new float[HumanTrait.MuscleCount];
            for (var i = 0; i < values.Length; i++) values[i] = i;
            var s = AvatarFactory.Bridge.ArmMuscles(values).ToString();
            foreach (var side in new[] { "Left", "Right" })
                foreach (var m in new[] { " Arm Twist In-Out", " Forearm Twist In-Out", " Forearm Stretch",
                                          " Arm Down-Up", " Hand Down-Up" })
                    Assert.IsTrue(s.Contains("\"" + side + m + "\""), side + m + " is in the readback");
            Assert.IsFalse(s.Contains("Leg"), "no leg muscle in the arm readback");
        }

        [Test]
        public void PreciseAngleReadsASmallRotationThatQuaternionAngleCallsZero()
        {
            var q = Quaternion.AngleAxis(0.1f, new Vector3(0.3f, 0.8f, 0.52f).normalized);
            var d = AvatarFactory.PreciseAngle.Deg(Quaternion.identity, q);
            Assert.IsTrue(Math.Abs(d - 0.1) < 0.002, "0.1 deg reads " + d);
            Assert.IsTrue(Math.Abs(AvatarFactory.PreciseAngle.Deg(q, q)) < 1e-6, "identity reads 0");
            var big = Quaternion.AngleAxis(170f, Vector3.up);
            Assert.IsTrue(Math.Abs(AvatarFactory.PreciseAngle.Deg(Quaternion.identity, big) - 170.0) < 1e-3, "170 deg");
        }

        [Test]
        public void EmitTheFactsForThePythonReader()
        {
            SolveReal();
            Rig one;
            var dir = Env.OutDir("tpose_reference");
            var cases = new Dictionary<string, TPoseSolver.Result>
            {
                { "a-pose", aRes }, { "t-pose", tRes }, { "a-pose-mirrored", mirRes },
                { "lord-z-365a8304", realRes }, { "refused-one-digit", RefusedOneDigit(out one) },
            };
            SolveBent();
            cases["a-pose-swing-bent"] = bentRes;
            SolveCarried();
            cases["a-pose-swing-handcarried"] = carriedRes;
            foreach (var kv in cases)
                File.WriteAllText(Path.Combine(dir, kv.Key + ".solver.json"), kv.Value.Facts.ToString());
            foreach (var kv in cases)
                Assert.IsTrue(File.Exists(Path.Combine(dir, kv.Key + ".solver.json")), kv.Key + " emitted");
        }
    }
}
