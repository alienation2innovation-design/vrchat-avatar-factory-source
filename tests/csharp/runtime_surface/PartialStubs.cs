// The members MotionProbe.cs uses from the OTHER partial files of Bridge
// (Bridge.cs, RigPose.cs, Save.cs, Test.cs), stubbed so the full-file
// compile reports only what the Unity/VRC assemblies would supply.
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
    }
}
