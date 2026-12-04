// The members TPoseReference.cs and Assemble.cs use from the OTHER partial
// files of Bridge, stubbed so the full-file compile reports only what the
// Unity/VRC assemblies would supply. Every Unity-typed signature here is
// itself a missing-type error, which is the allowed kind.
using System;
using System.Collections.Generic;
namespace AvatarFactory
{
    public static partial class Bridge
    {
        private static readonly List<string> Errors = new List<string>();
        private static readonly List<string> Warnings = new List<string>();
        private static string Arg(string name) { return null; }
        private static void Write(string path, string text) { }
        private static string UtcNow() { return ""; }
        private static bool InBatchMode() { return true; }
        private static float RoundF(float value, int places) { return (float)Math.Round(value, places); }
        private static JsonObj UnityFacts() { return new JsonObj(); }
        private static JsonObj EnsurePlatformBuildSettings() { return new JsonObj(); }
        private static JsonObj BuildHelperConstraints(GameObject root, Manifest manifest) { return new JsonObj(); }
        private static JsonObj ConfigureDescriptor(VRCAvatarDescriptor d, GameObject root, Manifest manifest) { return new JsonObj(); }
        private static JsonObj BuildCorrectives(GameObject root, Manifest manifest, string path, VRCAvatarDescriptor d) { return new JsonObj(); }
        private static JsonObj ApplyMobileMaterials(GameObject root, Manifest manifest) { return new JsonObj(); }
        private static JsonObj SaveEverything(Scene scene, GameObject root, Manifest manifest) { return new JsonObj(); }
        private static JsonObj Validate(GameObject root, Manifest manifest) { return new JsonObj(); }
        private static JsonObj AlertInventory(GameObject root, JsonObj validation) { return new JsonObj(); }
        private static JsonObj PlacementFacts(GameObject root) { return new JsonObj(); }
        private static JsonObj RigPoseFacts(GameObject root, Animator animator) { return new JsonObj(); }
        private static JsonObj CorrectiveProbe(GameObject root, Manifest manifest, string path) { return new JsonObj(); }
    }
}
