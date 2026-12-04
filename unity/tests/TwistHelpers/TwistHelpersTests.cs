// Port of tests/csharp/twist_helpers/Program.cs (twist-helpers-1) into Unity
// EditMode. The achieved-angle geometry of the LIVE MotionProbe.cs (AchCore,
// AchBisect, AchSlots/AchOutputs and the constants) and the aim-axis
// computation of the LIVE HelperConstraints.cs (AimAxesAtRest) are internal
// statics of AvatarFactory.Bridge, called by reflection, and checked against
//   * factory/motion/achieved.py on the shared fixture
//     tests/fixtures/twist_helpers/achieved-cases.txt (make_cases.py's output,
//     committed; pytest proves it is still exactly what make_cases.py writes):
//     every output within 1e-6 deg, every NaN exactly, both sides and
//     handednesses;
//   * known answers for the aim axes and their refusals;
//   * known answers for the bisection: solved, UNREACHED (never clamped),
//     UNMEASURED.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using AfBridgeTests.Support;
using NUnit.Framework;

namespace AfBridgeTests.TwistHelpers
{
    public class TwistHelpersTests
    {
        const string CasesFixture = "tests/fixtures/twist_helpers/achieved-cases.txt";

        delegate string AimFn(double[] helperPos, double[] helperRot, double[] sourcePos, double[] upPos,
                              out double[] aimLocal, out double[] upLocal);

        static double[] AchCore(double[][] bp, double[][] br, double[][] np, double[][] nr, int side, int handed)
        {
            return LiveBridge.Fn<Func<double[][], double[][], double[][], double[][], int, int, double[]>>("AchCore")(bp, br, np, nr, side, handed);
        }

        static string AimAxesAtRest(double[] hp, double[] hr, double[] sp, double[] up, out double[] aim, out double[] upL)
        {
            return LiveBridge.Fn<AimFn>("AimAxesAtRest")(hp, hr, sp, up, out aim, out upL);
        }

        sealed class Solve
        {
            public string Status;
            public double Muscle, Achieved, Residual, AtLo, AtHi;
            public int Iterations;
        }

        static Solve AchBisect(Func<double, double> measure, double target, double lo, double hi, double tol, int maxIter)
        {
            var m = LiveBridge.Method("AchBisect", typeof(Func<double, double>), typeof(double), typeof(double), typeof(double),
                                      typeof(double), typeof(int));
            var r = m.Invoke(null, new object[] { measure, target, lo, hi, tol, maxIter });
            return new Solve
            {
                Status = (string)LiveBridge.Get(r, "Status"), Muscle = (double)LiveBridge.Get(r, "Muscle"),
                Achieved = (double)LiveBridge.Get(r, "Achieved"), Residual = (double)LiveBridge.Get(r, "Residual"),
                Iterations = (int)LiveBridge.Get(r, "Iterations"), AtLo = (double)LiveBridge.Get(r, "AtLo"),
                AtHi = (double)LiveBridge.Get(r, "AtHi"),
            };
        }

        static double P(string s) { return double.Parse(s, CultureInfo.InvariantCulture); }

        static double[] Vec(string[] parts, int start, int n)
        {
            if (parts[start] == "-") return null;
            var v = new double[n];
            for (var i = 0; i < n; i++) v[i] = P(parts[start + i]);
            return v;
        }

        static string[] Line(string head)
        {
            var line = File.ReadAllLines(Env.Fixture(CasesFixture)).FirstOrDefault(l => l.StartsWith(head + " "));
            if (line == null) Assert.Fail(CasesFixture + " has no " + head + " line");
            return line.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
        }

        // ================== achieved angles: C# against factory/motion/achieved.py ==================
        [Test]
        public void AchSlotsEqualsAchievedSlots()
        {
            var want = Line("SLOTS").Skip(1).ToArray();
            var got = (string[])LiveBridge.Static("AchSlots");
            Assert.IsTrue(want.SequenceEqual(got), "AchSlots equals achieved.SLOTS");
        }

        [Test]
        public void AchOutputsEqualsAchievedOutputs()
        {
            var want = Line("OUTPUTS").Skip(1).ToArray();
            var got = (string[])LiveBridge.Static("AchOutputs");
            Assert.IsTrue(want.SequenceEqual(got), "AchOutputs equals achieved.OUTPUTS");
        }

        [Test]
        public void HingeMinimumAndBendDeadBandEqualThePythonConstants()
        {
            var parts = Line("CONST");
            Assert.IsTrue(P(parts[1]) == (double)LiveBridge.Static("AchHingeMinDeg") && P(parts[2]) == (double)LiveBridge.Static("AchBendSignDeadbandDeg"),
                          "hinge minimum and bend dead band equal the Python constants");
        }

        static int count, bad = -1;
        static double worst;
        static readonly List<string> badCases = new List<string>();

        static void RunCases()
        {
            if (bad >= 0) return;
            count = 0; bad = 0; worst = 0.0; badCases.Clear();
            string name = null;
            int side = 0, handed = 0;
            double[][] bp = null, br = null, np = null, nr = null;
            foreach (var raw in File.ReadAllLines(Env.Fixture(CasesFixture)))
            {
                var parts = raw.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length == 0) continue;
                switch (parts[0])
                {
                    case "CASE":
                        name = parts[1];
                        side = int.Parse(parts[2], CultureInfo.InvariantCulture);
                        handed = int.Parse(parts[3], CultureInfo.InvariantCulture);
                        bp = new double[8][]; br = new double[8][]; np = new double[8][]; nr = new double[8][];
                        break;
                    case "B":
                    case "N":
                    {
                        var i = int.Parse(parts[1], CultureInfo.InvariantCulture);
                        var pos = Vec(parts, 2, 3);
                        var rot = Vec(parts, 5, 4);
                        if (parts[0] == "B") { bp[i] = pos; br[i] = rot; } else { np[i] = pos; nr[i] = rot; }
                        break;
                    }
                    case "E":
                    {
                        var got = AchCore(bp, br, np, nr, side, handed);
                        count++;
                        var ok = got.Length == parts.Length - 1;
                        for (var k = 0; ok && k < got.Length; k++)
                        {
                            var want = P(parts[k + 1]);
                            if (double.IsNaN(want) || double.IsNaN(got[k]))
                            {
                                ok = double.IsNaN(want) && double.IsNaN(got[k]);
                                continue;
                            }
                            var d = Math.Abs(want - got[k]);
                            worst = Math.Max(worst, d);
                            ok = d <= 1e-6;
                        }
                        if (!ok)
                        {
                            bad++;
                            badCases.Add("case " + name + ": C# " + string.Join(" ", got.Select(
                                v => v.ToString("R", CultureInfo.InvariantCulture)).ToArray()) + " vs Python " + raw.Substring(2));
                        }
                        break;
                    }
                }
            }
        }

        [Test]
        public void TheFixtureHoldsAtLeast50Cases()
        {
            RunCases();
            Assert.IsTrue(count >= 50, "the fixture holds " + count + " cases (>= 50)");
        }

        [Test]
        public void EveryCaseMatchesPythonWithin1e6Deg()
        {
            RunCases();
            Assert.IsTrue(bad == 0, count + " cases, " + bad + " differ; worst |C# - Python| = "
                                    + worst.ToString("E2", CultureInfo.InvariantCulture) + " deg\n" + string.Join("\n", badCases.ToArray()));
        }

        // ================== aim axes on the rest pose (HelperConstraints.cs) ==================
        static double[] AA(double deg, double[] axis)
        {
            var n = Math.Sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
            var h = deg * Math.PI / 360.0;
            var s = Math.Sin(h) / n;
            return new[] { axis[0] * s, axis[1] * s, axis[2] * s, Math.Cos(h) };
        }

        static bool Near(double[] a, double[] b, double tol)
        {
            return a != null && b != null && Math.Abs(a[0] - b[0]) <= tol && Math.Abs(a[1] - b[1]) <= tol
                   && Math.Abs(a[2] - b[2]) <= tol;
        }

        // identity helper at the elbow, source (hand) straight down, up object in front of the forearm
        static string Clean(out double[] aim, out double[] up)
        {
            return AimAxesAtRest(new[] { 0.2, 1.1, 0.0 }, new[] { 0.0, 0.0, 0.0, 1.0 },
                                 new[] { 0.2, 0.85, 0.0 }, new[] { 0.2, 1.0, 0.05 }, out aim, out up);
        }

        [Test]
        public void ACleanFrameIsAccepted() { double[] aim, up; Assert.IsTrue(Clean(out aim, out up) == null, "a clean frame is accepted"); }

        [Test]
        public void AimAxisIsTheUnitHelperToSourceDirection()
        {
            double[] aim, up; Clean(out aim, out up);
            Assert.IsTrue(Near(aim, new[] { 0.0, -1.0, 0.0 }, 1e-12), "AimAxis is the unit helper->source direction");
        }

        [Test]
        public void UpAxisIsThePerpendicularPartTowardTheUpObject()
        {
            double[] aim, up; Clean(out aim, out up);
            Assert.IsTrue(Near(up, new[] { 0.0, 0.0, 1.0 }, 1e-12), "UpAxis is the perpendicular part toward the up object");
        }

        [Test]
        public void ARotatedHelperGetsItsAxesInItsOwnFrame()
        {
            double[] aim, up;
            var q = AA(90.0, new[] { 0.0, 1.0, 0.0 });
            var why = AimAxesAtRest(new[] { 0.2, 1.1, 0.0 }, q, new[] { 0.2, 0.85, 0.0 },
                                    new[] { 0.2, 1.0, 0.05 }, out aim, out up);
            Assert.IsTrue(why == null && Near(aim, new[] { 0.0, -1.0, 0.0 }, 1e-12) && Near(up, new[] { -1.0, 0.0, 0.0 }, 1e-12),
                          "a rotated helper gets its axes in its OWN frame (inverse(rotation) * world)");
        }

        [Test]
        public void ANonUnitRestRotationIsNormalisedAndTheUpAxisOrthogonalised()
        {
            double[] aim, up;
            var why = AimAxesAtRest(new[] { 0.0, 0.0, 0.0 }, new[] { 0.0, 0.0, 0.0, 2.0 },
                                    new[] { 0.0, 0.0, 3.0 }, new[] { 0.0, 2.0, 1.0 }, out aim, out up);
            Assert.IsTrue(why == null && Near(aim, new[] { 0.0, 0.0, 1.0 }, 1e-12) && Near(up, new[] { 0.0, 1.0, 0.0 }, 1e-12),
                          "a non-unit rest rotation is normalised and the up axis is orthogonalised");
        }

        [Test]
        public void ASourceOnTheHelperIsRefusedDegenerateAim()
        {
            double[] aim, up;
            var why = AimAxesAtRest(new[] { 0.2, 1.1, 0.0 }, new[] { 0.0, 0.0, 0.0, 1.0 },
                                    new[] { 0.2, 1.1, 0.0 }, new[] { 0.2, 1.0, 0.05 }, out aim, out up);
            Assert.IsTrue(why != null && why.StartsWith("degenerate aim") && aim == null && up == null,
                          "a source on the helper is REFUSED (degenerate aim), no axes");
        }

        [Test]
        public void AnUpObject0_19OffTheAimLineIsRefused()
        {
            double[] aim, up;
            var why = AimAxesAtRest(new[] { 0.0, 0.0, 0.0 }, new[] { 0.0, 0.0, 0.0, 1.0 },
                                    new[] { 0.0, -1.0, 0.0 }, new[] { 0.0, -1.0, 0.1937 }, out aim, out up);
            Assert.IsTrue(why != null && why.StartsWith("degenerate up"), "an up object 0.19 off the aim line is REFUSED (" + why + ")");
        }

        [Test]
        public void AnUpObject0_24OffTheAimLineIsAccepted()
        {
            double[] aim, up;
            var why = AimAxesAtRest(new[] { 0.0, 0.0, 0.0 }, new[] { 0.0, 0.0, 0.0, 1.0 },
                                    new[] { 0.0, -1.0, 0.0 }, new[] { 0.0, -1.0, 0.25 }, out aim, out up);
            Assert.IsTrue(why == null, "an up object 0.24 off the aim line is accepted (" + why + ")");
        }

        [Test]
        public void AnUpObjectOnTheHelperIsRefused()
        {
            double[] aim, up;
            var why = AimAxesAtRest(new[] { 0.0, 0.0, 0.0 }, new[] { 0.0, 0.0, 0.0, 1.0 },
                                    new[] { 0.0, -1.0, 0.0 }, new[] { 0.0, 0.0, 0.0 }, out aim, out up);
            Assert.IsTrue(why != null && why.StartsWith("degenerate up"), "an up object ON the helper is REFUSED (" + why + ")");
        }

        [Test]
        public void AZeroRestRotationIsRefused()
        {
            double[] aim, up;
            var why = AimAxesAtRest(new[] { 0.0, 0.0, 0.0 }, new[] { 0.0, 0.0, 0.0, 0.0 },
                                    new[] { 0.0, -1.0, 0.0 }, new[] { 0.0, 0.0, 1.0 }, out aim, out up);
            Assert.IsTrue(why != null, "a zero rest rotation is REFUSED");
        }

        // ================== angle-step bisection (MotionProbe.cs) ==================
        [Test]
        public void AReachable90DegOnA142DegMuscleSolves()
        {
            Func<double, double> lin = x => -142.0 * x;   // Forearm Stretch -1 -> 142 deg
            var r = AchBisect(lin, 90.0, -1.0, 1.0, 0.1, 24);
            Assert.IsTrue(r.Status == "SOLVED" && Math.Abs(r.Achieved - 90.0) <= 0.1 && Math.Abs(r.Muscle + 90.0 / 142.0) < 1e-3,
                          "a reachable 90 deg on a 142-deg muscle solves to " + r.Muscle.ToString("F4", CultureInfo.InvariantCulture) + " (" + r.Status + ")");
        }

        [Test]
        public void AtMost24HalvingsPlusTheTwoEndpoints()
        {
            var calls = 0;
            Func<double, double> lin = x => { calls++; return -142.0 * x; };
            var r = AchBisect(lin, 90.0, -1.0, 1.0, 0.1, 24);
            Assert.IsTrue(r.Iterations <= 24 && calls == r.Iterations + 2, "<= 24 halvings plus the two endpoints (" + r.Iterations + ", " + calls + " calls)");
        }

        [Test]
        public void ATargetPastTheMuscleRangeIsUnreachedNeverClamped()
        {
            Func<double, double> lin = x => -142.0 * x;
            var r = AchBisect(lin, 150.0, -1.0, 1.0, 0.1, 24);
            Assert.IsTrue(r.Status == "UNREACHED" && double.IsNaN(r.Muscle) && double.IsNaN(r.Achieved)
                          && r.AtLo == 142.0 && r.AtHi == -142.0,
                          "a target past the muscle range is UNREACHED with the endpoint angles recorded -- never clamped (" + r.Status + ")");
        }

        [Test]
        public void AnUnmeasuredEndpointIsUnmeasuredNotSolved()
        {
            var r = AchBisect(x => x > 0.3 ? double.NaN : x * 100.0, 20.0, -1.0, 1.0, 0.1, 24);
            Assert.IsTrue(r.Status == "UNMEASURED", "an unmeasured endpoint is UNMEASURED, not solved (" + r.Status + ")");
        }

        [Test]
        public void ATolTighterThan24HalvingsStopsAtTheCapAndSaysSo()
        {
            var r = AchBisect(x => 60.0 * x * x * x, 7.0, -1.0, 1.0, 1e-9, 24);
            Assert.IsTrue(r.Status == "SOLVED_TO_ITERATION_LIMIT" && r.Iterations == 24 && Math.Abs(r.Residual) < 1e-3,
                          "a tolerance tighter than 24 halvings reach stops at the cap and says so (" + r.Status + ", " + r.Iterations + ")");
        }

        [Test]
        public void ATargetAtAnEndpointIsSolvedThere()
        {
            var r = AchBisect(x => 30.0 * x, 30.0, -1.0, 1.0, 0.1, 24);
            Assert.IsTrue(r.Status == "SOLVED" && r.Muscle == 1.0 && r.Iterations == 0, "a target AT an endpoint is solved there (" + r.Status + ")");
        }
    }
}
