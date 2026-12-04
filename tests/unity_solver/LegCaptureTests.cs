// Host helper proof only. Minimal stubs do not qualify Unity APIs, Animator,
// import settings, renderers, Humanoid solving, or VRChat runtime behavior.
using System;
using System.Collections.Generic;
using UnityEngine;

namespace UnityEngine
{
    public struct Vector3
    {
        public float x, y, z;
        public Vector3(float x, float y, float z) { this.x = x; this.y = y; this.z = z; }
        public static Vector3 operator +(Vector3 a, Vector3 b) { return new Vector3(a.x + b.x, a.y + b.y, a.z + b.z); }
        public static Vector3 operator -(Vector3 a, Vector3 b) { return new Vector3(a.x - b.x, a.y - b.y, a.z - b.z); }
    }

    public struct Quaternion
    {
        public float x, y, z, w;
        public Quaternion(float x, float y, float z, float w) { this.x = x; this.y = y; this.z = z; this.w = w; }
        public static Quaternion identity { get { return new Quaternion(0, 0, 0, 1); } }
        public static Quaternion Inverse(Quaternion q)
        {
            float n = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w;
            return new Quaternion(-q.x/n, -q.y/n, -q.z/n, q.w/n);
        }
        public static Quaternion operator *(Quaternion a, Quaternion b)
        {
            return new Quaternion(a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
                a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
                a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w,
                a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z);
        }
        public static Vector3 operator *(Quaternion q, Vector3 v)
        {
            var p = q * new Quaternion(v.x, v.y, v.z, 0) * Inverse(q);
            return new Vector3(p.x, p.y, p.z);
        }
    }

    public enum HumanBodyBones
    {
        Hips, LeftUpperLeg, LeftLowerLeg, LeftFoot, LeftToes,
        RightUpperLeg, RightLowerLeg, RightFoot, RightToes
    }
    public class Transform
    {
        public Vector3 position;
        public Quaternion rotation = Quaternion.identity;
        public Transform(Vector3 p) { position = p; }
    }
    public class Animator
    {
        public readonly Dictionary<HumanBodyBones, Transform> Bones = new Dictionary<HumanBodyBones, Transform>();
        public Transform GetBoneTransform(HumanBodyBones bone)
        {
            Transform value;
            return Bones.TryGetValue(bone, out value) ? value : null;
        }
    }
}

public static class LegCaptureTests
{
    static readonly HumanBodyBones[][] Legs = {
        new[] { HumanBodyBones.LeftUpperLeg, HumanBodyBones.LeftLowerLeg, HumanBodyBones.LeftFoot, HumanBodyBones.LeftToes },
        new[] { HumanBodyBones.RightUpperLeg, HumanBodyBones.RightLowerLeg, HumanBodyBones.RightFoot, HumanBodyBones.RightToes }
    };
    static string Side(int side) { return side == 0 ? "Left" : "Right"; }
    static void Check(bool ok, string message) { if (!ok) throw new Exception(message); }
    static void Near(float actual, float expected, string message)
    {
        Check(!float.IsNaN(actual) && !float.IsInfinity(actual) && Math.Abs(actual - expected) < 0.00002f,
            message + ": expected " + expected + ", got " + actual);
    }
    static float[] XYZ(Vector3 v) { return new[] { v.x, v.y, v.z }; }
    static float[] XYZW(Quaternion q) { return new[] { q.x, q.y, q.z, q.w }; }
    static void ArrayNear(object value, float[] expected, string message)
    {
        var actual = value as float[];
        Check(actual != null && actual.Length == expected.Length, message + " array shape");
        for (int i = 0; i < expected.Length; ++i) Near(actual[i], expected[i], message + "[" + i + "]");
    }
    static Dictionary<string, object> Row(Dictionary<string, object> capture, int side)
    {
        return (Dictionary<string, object>)capture[Side(side)];
    }
    static Quaternion AxisAngle(float degrees, Vector3 axis)
    {
        double half = degrees * Math.PI / 360.0;
        double scale = Math.Sin(half) / Math.Sqrt(axis.x*axis.x + axis.y*axis.y + axis.z*axis.z);
        return new Quaternion((float)(axis.x*scale), (float)(axis.y*scale), (float)(axis.z*scale), (float)Math.Cos(half));
    }
    static Animator Fixture()
    {
        var anim = new Animator();
        anim.Bones[HumanBodyBones.Hips] = new Transform(new Vector3(0, 1.2f, 0));
        // Deliberately asymmetric lengths and placement expose accidental side reuse.
        for (int side = 0; side < 2; ++side)
        {
            float x = side == 0 ? -0.2f : 0.2f;
            float kneeY = side == 0 ? 0.6f : 0.5f;
            float ankleY = side == 0 ? 0.4f : 0.2f;
            float ankleZ = side == 0 ? 0.3f : 0.4f;
            anim.Bones[Legs[side][0]] = new Transform(new Vector3(x, 1, 0));
            anim.Bones[Legs[side][1]] = new Transform(new Vector3(x, kneeY, 0));
            anim.Bones[Legs[side][2]] = new Transform(new Vector3(x, ankleY, ankleZ));
            anim.Bones[Legs[side][3]] = new Transform(new Vector3(x, ankleY, ankleZ + (side == 0 ? 0.2f : 0.25f)));
        }
        return anim;
    }
    static void Baseline()
    {
        var anim = Fixture();
        var capture = AFLegs.CaptureLegMotion(anim);
        Check(capture.Count == 2, "exactly two sides");
        for (int side = 0; side < 2; ++side)
        {
            var row = Row(capture, side);
            Check((string)row["frame"] == "pelvis_rotation_local_metres", Side(side) + " frame identity");
            ArrayNear(row["thigh_local"], new[] { 0f, side == 0 ? -0.4f : -0.5f, 0f }, Side(side) + " thigh");
            ArrayNear(row["shin_local"], new[] { 0f, side == 0 ? -0.2f : -0.3f, side == 0 ? 0.3f : 0.4f }, Side(side) + " shin");
            ArrayNear(row["foot_local"], new[] { 0f, 0f, side == 0 ? 0.2f : 0.25f }, Side(side) + " foot");
            string[] keys = { "hip_world_m", "knee_world_m", "ankle_world_m" };
            for (int bone = 0; bone < keys.Length; ++bone)
                ArrayNear(row[keys[bone]], XYZ(anim.Bones[Legs[side][bone]].position), Side(side) + " " + keys[bone]);
            ArrayNear(row["upper_rotation_world_xyzw"], new[] { 0f, 0f, 0f, 1f }, Side(side) + " upper rotation");
            ArrayNear(row["pelvis_rotation_world_xyzw"], new[] { 0f, 0f, 0f, 1f }, Side(side) + " pelvis rotation");
        }
    }
    static void Unverified(Dictionary<string, object> row, string name)
    {
        Check((string)row["status"] == "UNVERIFIED", name + " status");
        Check(!String.IsNullOrWhiteSpace((string)row["reason"]), name + " reason");
        Check(!row.ContainsKey("shin_local") && !row.ContainsKey("frame"), name + " must not fabricate measurements");
    }
    static void MissingBones()
    {
        var noPelvis = Fixture();
        noPelvis.Bones.Remove(HumanBodyBones.Hips);
        var capture = AFLegs.CaptureLegMotion(noPelvis);
        for (int side = 0; side < 2; ++side) Unverified(Row(capture, side), "missing pelvis " + Side(side));
        for (int side = 0; side < 2; ++side)
        {
            for (int bone = 0; bone < 3; ++bone)
            {
                var anim = Fixture();
                anim.Bones.Remove(Legs[side][bone]);
                capture = AFLegs.CaptureLegMotion(anim);
                Unverified(Row(capture, side), "missing " + Legs[side][bone]);
                Check(Row(capture, 1 - side).ContainsKey("shin_local"), "missing bone must not erase other side");
            }
            var noToes = Fixture();
            noToes.Bones.Remove(Legs[side][3]);
            capture = AFLegs.CaptureLegMotion(noToes);
            var row = Row(capture, side);
            Check(row["foot_local"] == null && row.ContainsKey("shin_local") && !row.ContainsKey("status"), "optional toes " + Side(side));
            Check(Row(capture, 1 - side)["foot_local"] != null, "toes on other side remain captured");
        }
    }
    static void RigidTransform()
    {
        var original = AFLegs.CaptureLegMotion(Fixture());
        var rotations = new[] { Quaternion.identity, AxisAngle(90, new Vector3(0, 1, 0)), AxisAngle(67, new Vector3(1, 2, 3)) };
        foreach (var rotation in rotations)
        {
            var anim = Fixture();
            var translation = new Vector3(3.25f, -2.4f, 5.75f);
            foreach (var bone in anim.Bones.Values)
            {
                bone.position = rotation * bone.position + translation;
                bone.rotation = rotation * bone.rotation;
            }
            var transformed = AFLegs.CaptureLegMotion(anim);
            for (int side = 0; side < 2; ++side)
            {
                var row = Row(transformed, side);
                foreach (string key in new[] { "thigh_local", "shin_local", "foot_local" })
                    ArrayNear(row[key], (float[])Row(original, side)[key], "rigid invariance " + Side(side) + " " + key);
                foreach (string key in new[] { "upper_rotation_world_xyzw", "pelvis_rotation_world_xyzw" })
                    ArrayNear(row[key], XYZW(rotation), "world rotation " + Side(side) + " " + key);
                string[] worldKeys = { "hip_world_m", "knee_world_m", "ankle_world_m" };
                for (int bone = 0; bone < worldKeys.Length; ++bone)
                    ArrayNear(row[worldKeys[bone]], XYZ(anim.Bones[Legs[side][bone]].position), "transformed world " + Side(side) + " " + worldKeys[bone]);
            }
        }
    }
    static void AxialTwist()
    {
        var rotation = AxisAngle(90, new Vector3(0, 1, 0));
        ArrayNear(XYZ(rotation * new Vector3(0, 0, 1)), new[] { 1f, 0f, 0f }, "stub quarter-turn convention");
        for (int side = 0; side < 2; ++side)
        {
            var anim = Fixture();
            var before = AFLegs.CaptureLegMotion(anim);
            var pivot = anim.Bones[Legs[side][0]].position;
            foreach (var id in Legs[side])
            {
                var bone = anim.Bones[id];
                bone.position = pivot + rotation * (bone.position - pivot);
                bone.rotation = rotation * bone.rotation;
            }
            var after = AFLegs.CaptureLegMotion(anim);
            var row = Row(after, side);
            ArrayNear(row["shin_local"], new[] { side == 0 ? 0.3f : 0.4f, side == 0 ? -0.2f : -0.3f, 0f }, "axial twist " + Side(side) + " shin");
            ArrayNear(row["foot_local"], new[] { side == 0 ? 0.2f : 0.25f, 0f, 0f }, "axial twist " + Side(side) + " foot");
            ArrayNear(row["thigh_local"], (float[])Row(before, side)["thigh_local"], "axial twist unchanged thigh");
            ArrayNear(row["upper_rotation_world_xyzw"], XYZW(rotation), "upper rotation must change with leg");
            ArrayNear(row["pelvis_rotation_world_xyzw"], new[] { 0f, 0f, 0f, 1f }, "pelvis must not follow leg twist");
            ArrayNear(Row(after, 1 - side)["shin_local"], (float[])Row(before, 1 - side)["shin_local"], "untwisted opposite leg");
        }
    }
    public static int Main()
    {
        try
        {
            Baseline(); MissingBones(); RigidTransform(); AxialTwist();
            Console.WriteLine("ALL PASSED: host CaptureLegMotion helper proof only; not Unity qualification");
            return 0;
        }
        catch (Exception e) { Console.Error.WriteLine(e.Message); return 1; }
    }
}
