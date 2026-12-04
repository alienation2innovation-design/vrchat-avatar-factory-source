// UnityEngine semantics the pinch path depends on, reproduced from
// UnityCsReference Runtime/Export/Math/Vector3.cs: single precision,
// normalized/Normalize() ZERO at magnitude <= kEpsilon (1e-5), Angle 0 below
// kEpsilonNormalSqrt (1e-15). The whole regression exists because of the first
// of these, so the shim must never be "improved" into plain maths.
using System;
using System.Collections.Generic;

namespace UnityEngine
{
    public struct Vector3
    {
        public const float kEpsilon = 0.00001F;
        public const float kEpsilonNormalSqrt = 1e-15F;
        public float x, y, z;

        public Vector3(float x, float y, float z) { this.x = x; this.y = y; this.z = z; }

        public static Vector3 zero { get { return new Vector3(0f, 0f, 0f); } }
        public float sqrMagnitude { get { return x * x + y * y + z * z; } }
        public float magnitude { get { return (float)Math.Sqrt(x * x + y * y + z * z); } }
        public static float Magnitude(Vector3 v) { return (float)Math.Sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }

        public static Vector3 Normalize(Vector3 value)
        {
            float mag = Magnitude(value);
            if (mag > kEpsilon) return value / mag;
            return zero;
        }

        public void Normalize()
        {
            float mag = Magnitude(this);
            if (mag > kEpsilon) this = this / mag;
            else this = zero;
        }

        public Vector3 normalized { get { return Normalize(this); } }
        public static float Dot(Vector3 a, Vector3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
        public static Vector3 Cross(Vector3 l, Vector3 r)
        {
            return new Vector3(l.y * r.z - l.z * r.y, l.z * r.x - l.x * r.z, l.x * r.y - l.y * r.x);
        }
        public static float Distance(Vector3 a, Vector3 b)
        {
            float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
            return (float)Math.Sqrt(dx * dx + dy * dy + dz * dz);
        }
        public static float Angle(Vector3 from, Vector3 to)
        {
            float denominator = (float)Math.Sqrt(from.sqrMagnitude * to.sqrMagnitude);
            if (denominator < kEpsilonNormalSqrt) return 0F;
            float dot = Mathf.Clamp(Dot(from, to) / denominator, -1F, 1F);
            return ((float)Math.Acos(dot)) * Mathf.Rad2Deg;
        }

        public static Vector3 operator +(Vector3 a, Vector3 b) { return new Vector3(a.x + b.x, a.y + b.y, a.z + b.z); }
        public static Vector3 operator -(Vector3 a, Vector3 b) { return new Vector3(a.x - b.x, a.y - b.y, a.z - b.z); }
        public static Vector3 operator -(Vector3 a) { return new Vector3(-a.x, -a.y, -a.z); }
        public static Vector3 operator *(Vector3 a, float d) { return new Vector3(a.x * d, a.y * d, a.z * d); }
        public static Vector3 operator *(float d, Vector3 a) { return new Vector3(a.x * d, a.y * d, a.z * d); }
        public static Vector3 operator /(Vector3 a, float d) { return new Vector3(a.x / d, a.y / d, a.z / d); }
    }

    public static class Mathf
    {
        public const float Rad2Deg = 57.29578f;
        public static float Abs(float f) { return Math.Abs(f); }
        public static float Max(float a, float b) { return a > b ? a : b; }
        public static float Sqrt(float f) { return (float)Math.Sqrt(f); }
        public static float Clamp(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }
    }

    public class Transform
    {
        public Vector3 position;
    }
}

// unity/bridge/Json.cs JsonObj, reduced to the chained Set the probe uses
public sealed class JsonObj
{
    public readonly Dictionary<string, object> Values = new Dictionary<string, object>();
    public JsonObj Set(string key, object value) { Values[key] = value; return this; }
    public int Int(string key) { object v; return Values.TryGetValue(key, out v) ? (int)v : -1; }
    public JsonObj SetObjects(string key, List<JsonObj> items) { Values[key] = items; return this; }
    public List<JsonObj> Objects(string key) { object v; return Values.TryGetValue(key, out v) ? (List<JsonObj>)v : null; }
}

public delegate void ReaderFn(UnityEngine.Vector3 p, Func<int, UnityEngine.Vector3> W, int[] tris, List<int> list,
                              out float dist, out float side, out UnityEngine.Vector3 nearest);

static partial class Live
{
    private static float RoundF(float value, int places) { return (float)Math.Round(value, places); }
    public static KeyValuePair<JsonObj, bool> Controls(Func<int, UnityEngine.Vector3> W, int[] t, List<int> p) { return ContactControls(W, t, p); }
    public static void Read(UnityEngine.Vector3 q, Func<int, UnityEngine.Vector3> W, int[] t, List<int> p, out float d, out float s, out UnityEngine.Vector3 n) { NearestOnTris(q, W, t, p, out d, out s, out n); }
}

// the live members minus NearestOnTris: every read goes through Reader
static partial class LiveInj
{
    public static ReaderFn Reader;
    private static float RoundF(float value, int places) { return (float)Math.Round(value, places); }
    private static void NearestOnTris(UnityEngine.Vector3 p, Func<int, UnityEngine.Vector3> W, int[] tris, List<int> list,
                                      out float dist, out float side, out UnityEngine.Vector3 nearest)
    { Reader(p, W, tris, list, out dist, out side, out nearest); }
    public static KeyValuePair<JsonObj, bool> Controls(Func<int, UnityEngine.Vector3> W, int[] t, List<int> p) { return ContactControls(W, t, p); }
}

static partial class Before
{
    private static float RoundF(float value, int places) { return (float)Math.Round(value, places); }
    public static KeyValuePair<JsonObj, bool> Controls(Func<int, UnityEngine.Vector3> W, int[] t, List<int> p) { return ContactControls(W, t, p); }
}

// the pinch path as it stood before the fold-test fix (2026-09-28)
static partial class BeforeFold
{
    private static float RoundF(float value, int places) { return (float)Math.Round(value, places); }
    public static KeyValuePair<JsonObj, bool> Controls(Func<int, UnityEngine.Vector3> W, int[] t, List<int> p) { return ContactControls(W, t, p); }
}
