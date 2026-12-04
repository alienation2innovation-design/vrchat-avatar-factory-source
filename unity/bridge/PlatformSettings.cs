// Project build settings that a platform REQUIRES, not merely prefers.
//
// WHY THIS EXISTS
//
// The VRChat SDK treats Android texture compression as an ERROR, not a
// warning. Measured in VRCSdkControlPanelBuilder:
//
//     if (EditorUserBuildSettings.activeBuildTarget == BuildTarget.Android &&
//         EditorUserBuildSettings.androidBuildSubtarget != MobileTextureSubtarget.ASTC)
//     {
//         OnGUIError(null, "Default texture format on Android should be
//                           set to the newer ASTC format ...");
//     }
//
// The factory never hit it because `Build(GameObject)` does not run the
// panel's validation pass -- so an Android bundle built fine while the
// project was still set to whatever the default was. That is exactly
// the kind of gap that surfaces at UPLOAD time instead, on the one run
// that is hardest to retry.
//
// Setting it here also changes what the bundle costs. ASTC is why a
// mobile texture budget is reachable at all; the alternative formats
// are substantially larger in VRAM for the same image.
//
// Changing the subtarget makes Unity reimport textures. That is slow
// and it is correct: it is the reimport that produces the compressed
// data the build then packs.
using UnityEditor;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        /// <summary>
        /// Apply, and report, the build settings the active platform
        /// requires. Returns what it found and what it changed, so a
        /// run that needed no change and a run that silently skipped
        /// the check cannot look the same in the evidence.
        /// </summary>
        private static JsonObj EnsurePlatformBuildSettings()
        {
            var facts = new JsonObj();
            var target = EditorUserBuildSettings.activeBuildTarget;
            facts.Set("build_target", target.ToString());

            if (target != BuildTarget.Android)
            {
                return facts
                    .Set("android_texture_format_applies", false)
                    .Set("note",
                        "the ASTC requirement is an Android rule; this "
                        + "target is unaffected");
            }

            var before = EditorUserBuildSettings.androidBuildSubtarget;
            facts.Set("android_texture_format_applies", true)
                 .Set("android_texture_format_before", before.ToString())
                 .Set("required", MobileTextureSubtarget.ASTC.ToString());

            if (before != MobileTextureSubtarget.ASTC)
            {
                EditorUserBuildSettings.androidBuildSubtarget =
                    MobileTextureSubtarget.ASTC;
                // The reimport is the point: it is what produces the
                // compressed texture data the bundle will carry.
                AssetDatabase.Refresh();
                facts.Set("changed", true);
            }
            else
            {
                facts.Set("changed", false);
            }

            var after = EditorUserBuildSettings.androidBuildSubtarget;
            facts.Set("android_texture_format", after.ToString());
            var ok = after == MobileTextureSubtarget.ASTC;
            facts.Set("satisfied", ok);
            if (!ok)
            {
                // Fail closed. The SDK would refuse this at upload, and
                // finding that out during the upload is finding it out
                // at the worst possible moment.
                Errors.Add(
                    "Android requires the ASTC default texture format "
                    + "and the project is set to " + after
                    + "; the SDK treats this as an error at upload");
            }
            return facts;
        }
    }
}
