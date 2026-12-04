// Twist-helper regression (twist-helpers-1): the achieved-angle geometry of
// MotionProbe.cs and the aim-axis computation of HelperConstraints.cs,
// compiled VERBATIM (extract.py), checked against
//   * factory/motion/achieved.py on shared fixtures (make_cases.py): every
//     output within 1e-6 deg, every NaN exactly, both sides, both handednesses;
//   * known answers for the aim axes and their refusals;
//   * known answers for the bisection: solved, UNREACHED (never clamped),
//     UNMEASURED.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;

static class Program
{
    static int failures;

    static void Check(bool ok, string what)
    {
        Console.WriteLine((ok ? "  ok    " : "  FAIL  ") + what);
        if (!ok) failures++;
    }

    static double P(string s)
    {
        return double.Parse(s, CultureInfo.InvariantCulture);
    }

    static double[] Vec(string[] parts, int start, int n)
    {
        if (parts[start] == "-") return null;
        var v = new double[n];
        for (var i = 0; i < n; i++) v[i] = P(parts[start + i]);
        return v;
    }

    static void Cases(string path)
    {
        Console.WriteLine("== achieved angles: C# (verbatim) against factory/motion/achieved.py ==");
        var lines = File.ReadAllLines(path);
        string name = null;
        int side = 0, handed = 0, count = 0, bad = 0;
        double[][] bp = null, br = null, np = null, nr = null;
        var worst = 0.0;
        foreach (var raw in lines)
        {
            var parts = raw.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length == 0) continue;
            switch (parts[0])
            {
                case "SLOTS":
                    Check(parts.Skip(1).SequenceEqual(Live.AchSlots), "AchSlots equals achieved.SLOTS");
                    break;
                case "OUTPUTS":
                    Check(parts.Skip(1).SequenceEqual(Live.AchOutputs), "AchOutputs equals achieved.OUTPUTS");
                    break;
                case "CONST":
                    Check(P(parts[1]) == Live.AchHingeMinDeg && P(parts[2]) == Live.AchBendSignDeadbandDeg,
                          "hinge minimum and bend dead band equal the Python constants");
                    break;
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
                    var got = Live.AchCore(bp, br, np, nr, side, handed);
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
                        Console.WriteLine("  FAIL  case " + name + ": C# " + string.Join(" ", got.Select(
                            v => v.ToString("R", CultureInfo.InvariantCulture))) + " vs Python " + raw.Substring(2));
                    }
                    break;
                }
            }
        }
        Check(count >= 50, "the fixture holds " + count + " cases (>= 50)");
        Check(bad == 0, count + " cases, " + bad + " differ; worst |C# - Python| = "
              + worst.ToString("E2", CultureInfo.InvariantCulture) + " deg");
        if (bad > 0) failures++;
    }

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

    static void AimAxes()
    {
        Console.WriteLine("== aim axes on the rest pose (HelperConstraints.cs, verbatim) ==");
        double[] aim, up;
        // identity helper at the elbow, source (hand) straight down, up
        // object in front of the forearm
        var why = Live.AimAxesAtRest(new[] { 0.2, 1.1, 0.0 }, new[] { 0.0, 0.0, 0.0, 1.0 },
                                     new[] { 0.2, 0.85, 0.0 }, new[] { 0.2, 1.0, 0.05 }, out aim, out up);
        Check(why == null, "a clean frame is accepted");
        Check(Near(aim, new[] { 0.0, -1.0, 0.0 }, 1e-12), "AimAxis is the unit helper->source direction");
        Check(Near(up, new[] { 0.0, 0.0, 1.0 }, 1e-12), "UpAxis is the perpendicular part toward the up object");
        // the same frame with the helper rotated 90 deg about +y: the LOCAL
        // axes are the world ones carried by the inverse rotation
        var q = AA(90.0, new[] { 0.0, 1.0, 0.0 });
        why = Live.AimAxesAtRest(new[] { 0.2, 1.1, 0.0 }, q, new[] { 0.2, 0.85, 0.0 },
                                 new[] { 0.2, 1.0, 0.05 }, out aim, out up);
        Check(why == null && Near(aim, new[] { 0.0, -1.0, 0.0 }, 1e-12)
              && Near(up, new[] { -1.0, 0.0, 0.0 }, 1e-12),
              "a rotated helper gets its axes in its OWN frame (inverse(rotation) * world)");
        // a non-unit quaternion is normalised, not trusted
        why = Live.AimAxesAtRest(new[] { 0.0, 0.0, 0.0 }, new[] { 0.0, 0.0, 0.0, 2.0 },
                                 new[] { 0.0, 0.0, 3.0 }, new[] { 0.0, 2.0, 1.0 }, out aim, out up);
        Check(why == null && Near(aim, new[] { 0.0, 0.0, 1.0 }, 1e-12) && Near(up, new[] { 0.0, 1.0, 0.0 }, 1e-12),
              "a non-unit rest rotation is normalised and the up axis is orthogonalised");
        why = Live.AimAxesAtRest(new[] { 0.2, 1.1, 0.0 }, new[] { 0.0, 0.0, 0.0, 1.0 },
                                 new[] { 0.2, 1.1, 0.0 }, new[] { 0.2, 1.0, 0.05 }, out aim, out up);
        Check(why != null && why.StartsWith("degenerate aim") && aim == null && up == null,
              "a source on the helper is REFUSED (degenerate aim), no axes");
        // the up object 0.19 of its distance off the aim line: refused
        why = Live.AimAxesAtRest(new[] { 0.0, 0.0, 0.0 }, new[] { 0.0, 0.0, 0.0, 1.0 },
                                 new[] { 0.0, -1.0, 0.0 }, new[] { 0.0, -1.0, 0.1937 }, out aim, out up);
        Check(why != null && why.StartsWith("degenerate up"), "an up object 0.19 off the aim line is REFUSED");
        why = Live.AimAxesAtRest(new[] { 0.0, 0.0, 0.0 }, new[] { 0.0, 0.0, 0.0, 1.0 },
                                 new[] { 0.0, -1.0, 0.0 }, new[] { 0.0, -1.0, 0.25 }, out aim, out up);
        Check(why == null, "an up object 0.24 off the aim line is accepted");
        why = Live.AimAxesAtRest(new[] { 0.0, 0.0, 0.0 }, new[] { 0.0, 0.0, 0.0, 1.0 },
                                 new[] { 0.0, -1.0, 0.0 }, new[] { 0.0, 0.0, 0.0 }, out aim, out up);
        Check(why != null && why.StartsWith("degenerate up"), "an up object ON the helper is REFUSED");
        why = Live.AimAxesAtRest(new[] { 0.0, 0.0, 0.0 }, new[] { 0.0, 0.0, 0.0, 0.0 },
                                 new[] { 0.0, -1.0, 0.0 }, new[] { 0.0, 0.0, 1.0 }, out aim, out up);
        Check(why != null, "a zero rest rotation is REFUSED");
    }

    static void Bisection()
    {
        Console.WriteLine("== angle-step bisection (MotionProbe.cs, verbatim) ==");
        var calls = 0;
        Func<double, double> lin = x => { calls++; return -142.0 * x; };   // Forearm Stretch -1 -> 142 deg
        var r = Live.AchBisect(lin, 90.0, -1.0, 1.0, 0.1, 24);
        Check(r.Status == "SOLVED" && Math.Abs(r.Achieved - 90.0) <= 0.1 && Math.Abs(r.Muscle + 90.0 / 142.0) < 1e-3,
              "a reachable 90 deg on a 142-deg muscle solves to " + r.Muscle.ToString("F4", CultureInfo.InvariantCulture));
        Check(r.Iterations <= 24 && calls == r.Iterations + 2, "<= 24 halvings plus the two endpoints");
        r = Live.AchBisect(lin, 150.0, -1.0, 1.0, 0.1, 24);
        Check(r.Status == "UNREACHED" && double.IsNaN(r.Muscle) && double.IsNaN(r.Achieved)
              && r.AtLo == 142.0 && r.AtHi == -142.0,
              "a target past the muscle range is UNREACHED with the endpoint angles recorded -- never clamped");
        r = Live.AchBisect(x => x > 0.3 ? double.NaN : x * 100.0, 20.0, -1.0, 1.0, 0.1, 24);
        Check(r.Status == "UNMEASURED", "an unmeasured endpoint is UNMEASURED, not solved");
        r = Live.AchBisect(x => 60.0 * x * x * x, 7.0, -1.0, 1.0, 1e-9, 24);
        Check(r.Status == "SOLVED_TO_ITERATION_LIMIT" && r.Iterations == 24 && Math.Abs(r.Residual) < 1e-3,
              "a tolerance tighter than 24 halvings reach stops at the cap and says so");
        r = Live.AchBisect(x => 30.0 * x, 30.0, -1.0, 1.0, 0.1, 24);
        Check(r.Status == "SOLVED" && r.Muscle == 1.0 && r.Iterations == 0, "a target AT an endpoint is solved there");
    }

    static int Main(string[] args)
    {
        Cases(args[0]);
        AimAxes();
        Bisection();
        Console.WriteLine(failures == 0 ? "ALL EXPECTATIONS HOLD" : failures + " EXPECTATION(S) FAILED");
        Console.WriteLine("NOT HARNESSED (needs Unity): VRCAimConstraint activation, HumanPoseHandler, "
                          + "BakeMesh -- proved by the probe's own reset_check and helper_influence at run time");
        return failures == 0 ? 0 : 1;
    }
}
