// PreciseAngle: the rotation angle between two quaternions in DOUBLE precision.
//
// UnityEngine.Quaternion.Angle returns 0 for any rotation below roughly
// 0.16 deg (its float dot-product clamp), so a rest summary built on it
// reported the B9 round trip as "exactly 0" while the raw dump measured
// LowerArm 0.102 deg (verify-d5f8fe43-20260929T103509Z; Codex B9 review).
// A small, real residual must never print as zero.
using System;
using UnityEngine;

namespace AvatarFactory
{
    public static class PreciseAngle
    {
        /// <summary>Degrees in [0, 180] of the rotation taking a to b.</summary>
        public static double Deg(Quaternion a, Quaternion b)
        {
            // d = conj(a) * b, in double
            double aw = a.w, ax = -a.x, ay = -a.y, az = -a.z;
            double bw = b.w, bx = b.x, by = b.y, bz = b.z;
            var w = aw * bw - ax * bx - ay * by - az * bz;
            var x = aw * bx + ax * bw + ay * bz - az * by;
            var y = aw * by - ax * bz + ay * bw + az * bx;
            var z = aw * bz + ax * by - ay * bx + az * bw;
            var n = Math.Sqrt(w * w + x * x + y * y + z * z);
            if (!(n > 0)) return double.NaN;
            var v = Math.Sqrt(x * x + y * y + z * z) / n;
            return 2.0 * Math.Atan2(v, Math.Abs(w) / n) * 180.0 / Math.PI;
        }
    }
}
