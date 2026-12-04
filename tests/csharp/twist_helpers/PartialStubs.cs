// The members MotionProbe.cs and HelperConstraints.cs use from the OTHER
// partial files of Bridge (Bridge.cs, RigPose.cs, Save.cs, Test.cs,
// Assemble.cs), stubbed so the whole-file compile reports only what the
// Unity/VRC assemblies would supply.
using System;
using System.Collections.Generic;
namespace AvatarFactory
{
    public static partial class Bridge
    {
        private static readonly List<string> Errors = new List<string>();
        private static readonly List<string> Warnings = new List<string>();
        private static string _testOut;
        private static string Arg(string name) { return null; }
        private static void Write(string path, string text) { }
        private static string UtcNow() { return ""; }
        private static float RoundF(float value, int places) { return (float)Math.Round(value, places); }
        //: RigPose.cs; typed object here so the stub itself needs no Unity type
        private static string TransformPath(object root, object t) { return ""; }
    }
}
