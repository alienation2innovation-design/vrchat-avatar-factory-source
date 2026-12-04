// UnityEngine semantics the runtime-surface pure members depend on,
// reproduced from UnityCsReference (Runtime/Export/Math): single precision;
// Vector3.normalized ZERO at magnitude <= 1e-5; Quaternion.Angle through the
// dot product with its 1e-6 equality epsilon; Matrix4x4 COLUMN-MAJOR with
// this[index] = m[index % 4, index / 4] and MultiplyPoint3x4 ignoring the
// last row. BoneWeight is the four (index, weight) pairs, weight-sorted by
// Unity's importer. Nothing here is "improved" into plain maths.
using System;
using System.Collections.Generic;
using System.Globalization;

namespace UnityEngine
{
    public struct Vector3
    {
        public const float kEpsilon = 0.00001F;
        public float x, y, z;
        public Vector3(float x, float y, float z) { this.x = x; this.y = y; this.z = z; }
        public static Vector3 zero { get { return new Vector3(0f, 0f, 0f); } }
        public static Vector3 one { get { return new Vector3(1f, 1f, 1f); } }
        public float sqrMagnitude { get { return x * x + y * y + z * z; } }
        public float magnitude { get { return (float)Math.Sqrt(x * x + y * y + z * z); } }
        public Vector3 normalized
        {
            get { var m = magnitude; return m > kEpsilon ? this / m : zero; }
        }
        public static float Dot(Vector3 a, Vector3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
        public static float Distance(Vector3 a, Vector3 b)
        {
            float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
            return (float)Math.Sqrt(dx * dx + dy * dy + dz * dz);
        }
        public static Vector3 operator +(Vector3 a, Vector3 b) { return new Vector3(a.x + b.x, a.y + b.y, a.z + b.z); }
        public static Vector3 operator -(Vector3 a, Vector3 b) { return new Vector3(a.x - b.x, a.y - b.y, a.z - b.z); }
        public static Vector3 operator -(Vector3 a) { return new Vector3(-a.x, -a.y, -a.z); }
        public static Vector3 operator *(Vector3 a, float d) { return new Vector3(a.x * d, a.y * d, a.z * d); }
        public static Vector3 operator *(float d, Vector3 a) { return new Vector3(a.x * d, a.y * d, a.z * d); }
        public static Vector3 operator /(Vector3 a, float d) { return new Vector3(a.x / d, a.y / d, a.z / d); }
        public override string ToString() { return string.Format(CultureInfo.InvariantCulture, "({0}, {1}, {2})", x, y, z); }
    }

    public struct Quaternion
    {
        public const float kEpsilon = 0.000001F;
        public float x, y, z, w;
        public Quaternion(float x, float y, float z, float w) { this.x = x; this.y = y; this.z = z; this.w = w; }
        public static Quaternion identity { get { return new Quaternion(0f, 0f, 0f, 1f); } }
        public static float Dot(Quaternion a, Quaternion b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
        private static bool IsEqualUsingDot(float dot) { return dot > 1.0f - kEpsilon; }
        public static float Angle(Quaternion a, Quaternion b)
        {
            float dot = Mathf.Min(Mathf.Abs(Dot(a, b)), 1.0F);
            return IsEqualUsingDot(dot) ? 0.0f : (Mathf.Acos(dot) * 2.0F * Mathf.Rad2Deg);
        }
        public static Quaternion AngleAxis(float degrees, Vector3 axis)
        {
            var n = axis.normalized;
            var half = degrees * Mathf.Deg2Rad * 0.5f;
            var s = (float)Math.Sin(half);
            return new Quaternion(n.x * s, n.y * s, n.z * s, (float)Math.Cos(half));
        }
        public static Quaternion operator *(Quaternion lhs, Quaternion rhs)
        {
            return new Quaternion(
                lhs.w * rhs.x + lhs.x * rhs.w + lhs.y * rhs.z - lhs.z * rhs.y,
                lhs.w * rhs.y + lhs.y * rhs.w + lhs.z * rhs.x - lhs.x * rhs.z,
                lhs.w * rhs.z + lhs.z * rhs.w + lhs.x * rhs.y - lhs.y * rhs.x,
                lhs.w * rhs.w - lhs.x * rhs.x - lhs.y * rhs.y - lhs.z * rhs.z);
        }
        public static Vector3 operator *(Quaternion rotation, Vector3 point)
        {
            float x = rotation.x * 2F, y = rotation.y * 2F, z = rotation.z * 2F;
            float xx = rotation.x * x, yy = rotation.y * y, zz = rotation.z * z;
            float xy = rotation.x * y, xz = rotation.x * z, yz = rotation.y * z;
            float wx = rotation.w * x, wy = rotation.w * y, wz = rotation.w * z;
            Vector3 res;
            res.x = (1F - (yy + zz)) * point.x + (xy - wz) * point.y + (xz + wy) * point.z;
            res.y = (xy + wz) * point.x + (1F - (xx + zz)) * point.y + (yz - wx) * point.z;
            res.z = (xz - wy) * point.x + (yz + wx) * point.y + (1F - (xx + yy)) * point.z;
            return res;
        }
    }

    public struct Matrix4x4
    {
        public float m00, m10, m20, m30, m01, m11, m21, m31, m02, m12, m22, m32, m03, m13, m23, m33;
        public static Matrix4x4 identity
        {
            get { var m = new Matrix4x4(); m.m00 = m.m11 = m.m22 = m.m33 = 1f; return m; }
        }
        // column-major: index = row + 4 * column, as UnityCsReference indexes it
        public float this[int index]
        {
            get { return this[index % 4, index / 4]; }
            set { this[index % 4, index / 4] = value; }
        }
        public float this[int row, int column]
        {
            get
            {
                switch (row + column * 4)
                {
                    case 0: return m00; case 1: return m10; case 2: return m20; case 3: return m30;
                    case 4: return m01; case 5: return m11; case 6: return m21; case 7: return m31;
                    case 8: return m02; case 9: return m12; case 10: return m22; case 11: return m32;
                    case 12: return m03; case 13: return m13; case 14: return m23; default: return m33;
                }
            }
            set
            {
                switch (row + column * 4)
                {
                    case 0: m00 = value; break; case 1: m10 = value; break; case 2: m20 = value; break; case 3: m30 = value; break;
                    case 4: m01 = value; break; case 5: m11 = value; break; case 6: m21 = value; break; case 7: m31 = value; break;
                    case 8: m02 = value; break; case 9: m12 = value; break; case 10: m22 = value; break; case 11: m32 = value; break;
                    case 12: m03 = value; break; case 13: m13 = value; break; case 14: m23 = value; break; default: m33 = value; break;
                }
            }
        }
        public Vector3 MultiplyPoint3x4(Vector3 p)
        {
            Vector3 r;
            r.x = m00 * p.x + m01 * p.y + m02 * p.z + m03;
            r.y = m10 * p.x + m11 * p.y + m12 * p.z + m13;
            r.z = m20 * p.x + m21 * p.y + m22 * p.z + m23;
            return r;
        }
        public static Matrix4x4 operator *(Matrix4x4 a, Matrix4x4 b)
        {
            var r = new Matrix4x4();
            for (var i = 0; i < 4; i++)
                for (var j = 0; j < 4; j++)
                {
                    var s = 0f;
                    for (var k = 0; k < 4; k++) s += a[i, k] * b[k, j];
                    r[i, j] = s;
                }
            return r;
        }
        public static Matrix4x4 Translate(Vector3 t)
        {
            var m = identity; m.m03 = t.x; m.m13 = t.y; m.m23 = t.z; return m;
        }
        public static Matrix4x4 TRS(Vector3 pos, Quaternion q, Vector3 s)
        {
            var m = identity;
            var cx = q * new Vector3(s.x, 0f, 0f);
            var cy = q * new Vector3(0f, s.y, 0f);
            var cz = q * new Vector3(0f, 0f, s.z);
            m.m00 = cx.x; m.m10 = cx.y; m.m20 = cx.z;
            m.m01 = cy.x; m.m11 = cy.y; m.m21 = cy.z;
            m.m02 = cz.x; m.m12 = cz.y; m.m22 = cz.z;
            m.m03 = pos.x; m.m13 = pos.y; m.m23 = pos.z;
            return m;
        }
    }

    public struct BoneWeight
    {
        public int boneIndex0, boneIndex1, boneIndex2, boneIndex3;
        public float weight0, weight1, weight2, weight3;
    }

    public static class Mathf
    {
        public const float Rad2Deg = 57.29578f;
        public const float Deg2Rad = 0.017453292f;
        public static float Abs(float f) { return Math.Abs(f); }
        public static float Min(float a, float b) { return a < b ? a : b; }
        public static float Max(float a, float b) { return a > b ? a : b; }
        public static float Acos(float f) { return (float)Math.Acos(f); }
        public static float Sqrt(float f) { return (float)Math.Sqrt(f); }
        public static float Clamp(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }
    }
}

// unity/bridge/Json.cs JsonObj, reduced to the chained Set the members use;
// values are kept, not serialised, so a test can read them back
public sealed class JsonObj
{
    public readonly List<KeyValuePair<string, object>> Fields = new List<KeyValuePair<string, object>>();
    private JsonObj Put(string key, object value) { Fields.Add(new KeyValuePair<string, object>(key, value)); return this; }
    public JsonObj Set(string key, string value) { return Put(key, value); }
    public JsonObj Set(string key, bool value) { return Put(key, value); }
    public JsonObj Set(string key, int value) { return Put(key, value); }
    public JsonObj Set(string key, float value) { return Put(key, value); }
    public JsonObj Set(string key, JsonObj value) { return Put(key, value); }
    public JsonObj SetRaw(string key, string rawJson) { return Put(key, rawJson); }
    public JsonObj SetStrings(string key, IEnumerable<string> items) { return Put(key, new List<string>(items)); }
    public JsonObj SetObjects(string key, IEnumerable<JsonObj> items) { return Put(key, new List<JsonObj>(items)); }
    public object Get(string key)
    {
        foreach (var f in Fields) if (f.Key == key) return f.Value;
        return null;
    }
    public float F(string key) { var v = Get(key); return v is float ? (float)v : float.NaN; }
    public string S(string key) { var v = Get(key); return v as string; }
}

// what RigPose.cs supplies to the partial class
static partial class Live
{
    private static float RoundF(float value, int places) { return (float)Math.Round(value, places); }

    public static List<string> Slots(HandPlan p) { return LimbSlotNames(p); }
    public static List<int> Dominant(UnityEngine.BoneWeight[] w, HashSet<int> limb, int stride) { return DominantVertexSet(w, limb, stride); }
    public static UnityEngine.Vector3[] Blend(UnityEngine.Vector3[] s, UnityEngine.BoneWeight[] w, UnityEngine.Matrix4x4[] k, IList<int> ids) { return LinearBlend(s, w, k, ids); }
    public static string Positions(UnityEngine.Vector3[] p, IList<int> ids) { return PositionsJson(p, ids); }
    public static JsonObj Helper(string n, UnityEngine.Quaternion r, UnityEngine.Quaternion now, string src,
                                 UnityEngine.Quaternion sr, UnityEngine.Quaternion sn, float w)
    { return HelperRow(n, r, now, src, sr, sn, w); }
    public static JsonObj RestCase(string slot, string bone, UnityEngine.Quaternion br, UnityEngine.Vector3 bp,
                                   UnityEngine.Quaternion nr, UnityEngine.Vector3 np)
    { return RestCaseRow(slot, bone, br, bp, nr, np); }
    // SweepStep/MuscleDrive are private to the probe: read out as plain data
    public sealed class StepView
    {
        public string Sweep;
        public string MuscleContains;
        public KeyValuePair<string, float>[] Drives;
    }
    public static StepView[] Steps(HandPlanLimbStep[] s)
    {
        var steps = LimbSweepSteps(s);
        var views = new StepView[steps.Length];
        for (var i = 0; i < steps.Length; i++)
        {
            var drives = new List<KeyValuePair<string, float>>();
            if (steps[i].Extra != null)
                foreach (var d in steps[i].Extra) drives.Add(new KeyValuePair<string, float>(d.Contains, d.Value));
            views[i] = new StepView { Sweep = steps[i].Sweep, MuscleContains = steps[i].MuscleContains, Drives = drives.ToArray() };
        }
        return views;
    }
    public static string Quant(float f) { return Q(f); }
}
