using System;
public static class SolverTests
{
    static int fails = 0;
    static void Check(bool ok, string what) { Console.WriteLine((ok ? "ok   " : "FAIL ") + what); if (!ok) fails++; }
    static bool Near(float a, float b, float t) { return Math.Abs(a - b) <= t; }
    public static int Main()
    {
        // increasing branch: f = 60 + 60 m, target 90 -> m = 0.5
        var r = AFAngleSolver.Solve(m => 60f + 60f * m, 90f); Check(r.status == "REACHED" && Near(r.muscle, 0.5f, 1e-3f) && r.residual < 0.01f && Near(r.atMuscleZero, 60f, 1e-3f), "increasing: " + r);
        // decreasing branch (angle falls as the muscle rises): f = 60 - 60 m, target 30 -> m = 0.5
        r = AFAngleSolver.Solve(m => 60f - 60f * m, 30f); Check(r.status == "REACHED" && Near(r.muscle, 0.5f, 1e-3f), "decreasing: " + r);
        // the knee shape: rest 10 at m = 0, bends the NEGATIVE way up to 150 and straightens (clamped at 0) the positive way
        Func<float, float> knee = m => m <= 0 ? 10f + 140f * (-m) : Math.Max(0f, 10f - 40f * m);
        r = AFAngleSolver.Solve(knee, 45f); Check(r.status == "REACHED" && Near(r.achieved, 45f, 0.25f) && Near(r.muscle, -0.25f, 1e-3f), "knee-like 45: " + r);
        r = AFAngleSolver.Solve(knee, 150f); Check(r.status == "REACHED" && Near(r.achieved, 150f, 0.25f), "knee-like 150 (end of range): " + r);
        r = AFAngleSolver.Solve(knee, 0f); Check(r.Met && Near(r.achieved, 0f, 0.25f), "knee-like straight 0 (clamped plateau): " + r);
        // unreachable target is not a solver failure and not a pass
        r = AFAngleSolver.Solve(knee, 170f); Check(r.status == "UNREACHABLE" && !r.Met && r.residual > 15f && Near(r.rangeMax, 150f, 0.01f), "unreachable: " + r);
        r = AFAngleSolver.Solve(m => 60f + 60f * m, -10f); Check(r.status == "UNREACHABLE" && !r.Met, "unreachable below: " + r);
        // non-monotonic: f = 100 - 400 (m - 0.5)^2 peaks at 100 on m = 0.5; target 36 has roots 0.1 and 0.9 (and the range is negative far left)
        r = AFAngleSolver.Solve(m => 100f - 400f * (m - 0.5f) * (m - 0.5f), 36f);
        Check(r.status == "NON_MONOTONIC_REACHED" && !r.monotonic && r.roots.Count == 2 && Near(r.muscle, 0.1f, 2e-3f) && r.Met, "non-monotonic keeps both roots, nearest to rest: " + r);
        // a target above the peak of a non-monotonic response is unreachable
        r = AFAngleSolver.Solve(m => 100f - 400f * (m - 0.5f) * (m - 0.5f), 120f); Check(r.status == "UNREACHABLE" && !r.Met && Near(r.rangeMax, 100f, 0.1f), "non-monotonic unreachable: " + r);
        // peak exactly touched (tangent) is reached only within tolerance
        r = AFAngleSolver.Solve(m => 100f - 400f * (m - 0.5f) * (m - 0.5f), 100f); Check(r.Met && Near(r.achieved, 100f, 0.25f), "tangent at the peak: " + r);
        // a discontinuity is a solver failure, never a pass
        r = AFAngleSolver.Solve(m => m < 0.3f ? 20f : 80f, 50f); Check(r.status == "SOLVER_FAILED" && !r.Met && r.residual > 20f, "step discontinuity: " + r);
        // NaN anywhere is a solver failure
        r = AFAngleSolver.Solve(m => m > 0.5f ? float.NaN : 10f + 100f * m, 40f); Check(r.status == "SOLVER_FAILED" && !r.Met, "NaN response: " + r);
        // the old assumption (angle rises with BOTH signed searches) fails here: this response only rises on the negative side and the +1 search never reaches 45
        r = AFAngleSolver.Solve(m => 10f + 140f * Math.Max(0f, -m), 45f); Check(r.Met && Near(r.achieved, 45f, 0.25f), "one-sided rise: " + r);
        // the real failure: the knee reads 70.1 at muscle 0 (A-pose), falls to 5 at +1 and rises to 150 at -1; a target of 45 lies on the +side, below the value at 0 (the old bisection from 0 never moved)
        Func<float, float> a = m => m >= 0 ? 70.1f - 65f * m : 70.1f + 79.5f * (-m);
        r = AFAngleSolver.Solve(a, 45f); Check(r.Met && Near(r.achieved, 45f, 0.25f) && r.muscle > 0 && Near(r.atMuscleZero, 70.1f, 0.01f), "bent at muscle 0, target below it: " + r);
        r = AFAngleSolver.Solve(a, 110f); Check(r.Met && r.muscle < 0, "bent at muscle 0, target above it: " + r);
        Console.WriteLine(fails == 0 ? "ALL PASSED" : fails + " FAILED");
        return fails == 0 ? 0 : 1;
    }
}
