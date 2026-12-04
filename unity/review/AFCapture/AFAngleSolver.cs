// Reusable pose-angle solver (no UnityEngine dependency, so it is unit-tested outside the Editor: tests/unit/pipeline/test_af_angle_solver.py).
//
// Finds the muscle value m in [-1, 1] at which a MEASURED angle f(m) equals a target.  It makes no monotonicity assumption:
//   1. f is sampled over the whole range (default 81 points) and the resting value f(0) is recorded.
//   2. Every interval where f - target changes sign is a bracket; each is refined by bisection, which is valid on an increasing OR a decreasing branch.
//   3. Several brackets (a non-monotonic response) are reported, never hidden: the root closest to rest (smallest |m|) is returned and status is NON_MONOTONIC_REACHED.
//   4. No bracket: the sampled minimum of |f - target| is refined by golden section.  Within tolerance it is REACHED; beyond it the target is UNREACHABLE (the response range is reported), not a solver failure.
//   5. A bracket whose refined residual stays above tolerance (a discontinuity, NaN) is SOLVER_FAILED.
// Result: requested, achieved, residual, muscle, status, resting angle, response range and every root.  Only status REACHED (or NON_MONOTONIC_REACHED, flagged) may count as a met pose.
using System;
using System.Collections.Generic;

public static class AFAngleSolver
{
    public const string Reached = "REACHED", NonMonotonicReached = "NON_MONOTONIC_REACHED", Unreachable = "UNREACHABLE", SolverFailed = "SOLVER_FAILED";

    public class Result
    {
        public string status; public float requested, achieved, residual, muscle, atMuscleZero, rangeMin, rangeMax; public bool monotonic; public List<float> roots = new List<float>();
        public bool Met { get { return status == Reached || status == NonMonotonicReached; } }
        public override string ToString() { return string.Format("{0} requested {1:0.0} achieved {2:0.0} residual {3:0.00} muscle {4:0.000} at-muscle-0 {5:0.0} range [{6:0.0}, {7:0.0}] roots {8}", status, requested, achieved, residual, muscle, atMuscleZero, rangeMin, rangeMax, roots.Count); }
    }

    public static Result Solve(Func<float, float> f, float target, float tol = 0.25f, int samples = 81, int bisections = 40)
    {
        var r = new Result { requested = target };
        var xs = new float[samples]; var ys = new float[samples];
        for (int i = 0; i < samples; i++) { xs[i] = -1f + 2f * i / (samples - 1); ys[i] = f(xs[i]); }
        r.atMuscleZero = f(0f);   // the response at muscle value 0, NOT the avatar's resting pose (the A-pose bind can sit away from 0: the knee reads 70.1 here, the bind pose 11.6)
        r.rangeMin = float.MaxValue; r.rangeMax = float.MinValue;
        bool bad = false; int turns = 0; int dir = 0;
        for (int i = 0; i < samples; i++)
        {
            if (float.IsNaN(ys[i]) || float.IsInfinity(ys[i])) { bad = true; continue; }
            r.rangeMin = Math.Min(r.rangeMin, ys[i]); r.rangeMax = Math.Max(r.rangeMax, ys[i]);
            if (i > 0 && !float.IsNaN(ys[i - 1])) { int d = Math.Sign(ys[i] - ys[i - 1]); if (d != 0) { if (dir != 0 && d != dir) turns++; dir = d; } }
        }
        r.monotonic = turns == 0;
        if (bad) { r.status = SolverFailed; r.achieved = float.NaN; r.residual = float.NaN; return r; }
        // brackets
        var roots = new List<float>();
        for (int i = 0; i + 1 < samples; i++)
        {
            float a = ys[i] - target, b = ys[i + 1] - target;
            if (a == 0f) { roots.Add(xs[i]); continue; }
            if (a * b < 0f)
            {
                float lo = xs[i], hi = xs[i + 1]; float flo = a;
                for (int it = 0; it < bisections; it++)
                {
                    float mid = 0.5f * (lo + hi); float fm = f(mid) - target;
                    if (fm == 0f) { lo = hi = mid; break; }
                    if (flo * fm < 0f) hi = mid; else { lo = mid; flo = fm; }
                }
                roots.Add(0.5f * (lo + hi));
            }
        }
        if (ys[samples - 1] - target == 0f) roots.Add(xs[samples - 1]);
        if (roots.Count > 0)
        {
            // a repeated sample at the same root (a == 0 then a sign change) is one root
            roots.Sort((p, q) => Math.Abs(p).CompareTo(Math.Abs(q)));
            var uniq = new List<float>(); foreach (var x in roots) if (uniq.Count == 0 || Math.Abs(x - uniq[uniq.Count - 1]) > 1e-4f) uniq.Add(x);
            r.roots = uniq; r.muscle = uniq[0]; r.achieved = f(r.muscle); r.residual = Math.Abs(r.achieved - target);
            r.status = r.residual > tol ? SolverFailed : (r.monotonic && uniq.Count == 1 ? Reached : NonMonotonicReached);
            if (r.status == NonMonotonicReached && r.monotonic) r.status = Reached;
            return r;
        }
        // no crossing: nearest sample, refined
        int bi = 0; for (int i = 1; i < samples; i++) if (Math.Abs(ys[i] - target) < Math.Abs(ys[bi] - target)) bi = i;
        float L = xs[Math.Max(0, bi - 1)], H = xs[Math.Min(samples - 1, bi + 1)];
        float g = 0.5f * (float)(Math.Sqrt(5) - 1);
        for (int it = 0; it < 60; it++)
        {
            float c = H - g * (H - L), d = L + g * (H - L);
            if (Math.Abs(f(c) - target) < Math.Abs(f(d) - target)) H = d; else L = c;
        }
        r.muscle = 0.5f * (L + H); r.achieved = f(r.muscle); r.residual = Math.Abs(r.achieved - target);
        r.status = r.residual <= tol ? (r.monotonic ? Reached : NonMonotonicReached) : Unreachable;
        return r;
    }
}
