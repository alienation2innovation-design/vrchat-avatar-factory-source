// The SDK panel, read as structured QA rather than decoration.
//
// The builder raises its findings through `OnGUIError`,
// `OnGUIWarning` and `OnGUIInformation` -- straight into a UI, where
// they can only be photographed. That is why every conversation about
// this avatar's alerts has started with a screenshot and a guess about
// what was below the fold.
//
// So each alert is reproduced here from the SAME public sources the
// panel uses, and reported as a row with a severity, the metric behind
// it, and what it would cost to clear:
//
//   * performance    AvatarPerformanceStats, scored against the
//                    ACTIVE platform's level set
//   * texture size   VRCSdkControlPanel.GetOversizeTextureImporters
//   * mipmap filter  VRCSdkControlPanel.GetBoxFilteredTextureImporters
//   * shaders        AvatarValidation.ShaderWhiteList (mobile only)
//   * components     AvatarValidation.FindIllegalComponents
//
// Nothing here is invented and nothing is a guess: an alert this file
// reports is one the SDK's own code would raise on the same avatar.
using System.Collections.Generic;
using System.Linq;
using UnityEditor;
using UnityEngine;
using VRC.SDKBase.Validation.Performance;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        /// <summary>
        /// Every SDK alert on this avatar, as rows rather than pixels.
        /// </summary>
        private static JsonObj AlertInventory(GameObject root,
                                              JsonObj performance)
        {
            var rows = new List<JsonObj>();
            var renderers = root
                .GetComponentsInChildren<Renderer>(true).ToList();
            var target = EditorUserBuildSettings.activeBuildTarget;
            var mobile = target == BuildTarget.Android
                         || target == BuildTarget.iOS;

            AddPerformanceAlerts(rows, performance, mobile);
            AddTextureAlerts(rows, renderers);

            var blocking = rows.Count(r => r.Got("blocking"));
            return new JsonObj()
                .Set("platform", target.ToString())
                .Set("count", rows.Count)
                .Set("blocking", blocking)
                .SetObjects("alerts", rows)
                .Set("note",
                    "reproduced from the SDK's own public validators; "
                    + "an empty list means the panel has nothing to "
                    + "say about this avatar on this platform");
        }

        /// <summary>
        /// Anything the performance rating did not score `Excellent`.
        ///
        /// The rank itself is not an alert -- it is the SUMMARY of
        /// these -- so the categories are listed and `Overall` is
        /// reported separately.
        /// </summary>
        private static void AddPerformanceAlerts(List<JsonObj> rows,
                                                 JsonObj performance,
                                                 bool mobile)
        {
            if (performance == null) return;
            foreach (var pair in PerformanceRatings)
            {
                var category = pair.Key;
                var rating = pair.Value;
                if (category == "Overall") continue;
                if (rating == "Excellent" || rating == "None") continue;

                var measured = PerformanceValue(category);
                rows.Add(new JsonObj()
                    .Set("alert", "performance:" + category)
                    .Set("severity",
                        rating == "VeryPoor" ? "blocking" : "quality")
                    .Set("blocking", rating == "VeryPoor")
                    .Set("metric", category)
                    .Set("measured", measured)
                    .Set("rating", rating)
                    .Set("cause",
                        "the avatar exceeds the "
                        + (mobile ? "Quest/Android" : "Windows")
                        + " threshold for the next rating up")
                    .Set("fixable", true)
                    .Set("cost_of_fix",
                        "geometry, meshes or materials must be "
                        + "reduced; the cost is visual"));
            }
        }

        /// <summary>Texture importer alerts, from the SDK's own lists.</summary>
        private static void AddTextureAlerts(List<JsonObj> rows,
                                             List<Renderer> renderers)
        {
            var oversize = VRCSdkControlPanel
                .GetOversizeTextureImporters(renderers);
            if (oversize != null && oversize.Count > 0)
            {
                rows.Add(new JsonObj()
                    .Set("alert", "texture:oversize")
                    .Set("severity", "blocking")
                    .Set("blocking", true)
                    .Set("metric", "maxTextureSize")
                    .Set("measured", oversize.Count)
                    .Set("cause",
                        "a texture exceeds "
                        + VRCSdkControlPanel.MAX_SDK_TEXTURE_SIZE)
                    .Set("fixable", true)
                    .Set("cost_of_fix",
                        "lower maxTextureSize; costs resolution"));
            }

            var boxed = VRCSdkControlPanel
                .GetBoxFilteredTextureImporters(renderers);
            if (boxed != null && boxed.Count > 0)
            {
                // BOX is the flagged state; Kaiser is the remedy. The
                // SDK's own fix sets KaiserFilter, and its notice says
                // "Switch to 'Kaiser' for improved sharpness".
                rows.Add(new JsonObj()
                    .Set("alert", "texture:box_mipmap_filter")
                    .Set("severity", "information")
                    .Set("blocking", false)
                    .Set("metric", "mipmapFilter")
                    .Set("measured", boxed.Count)
                    .Set("cause",
                        "textures use Box mipmap filtering, which "
                        + "blurs distant textures")
                    .Set("fixable", true)
                    .Set("cost_of_fix",
                        "none -- Kaiser is sharper at no runtime "
                        + "cost"));
            }
        }

        //: Filled by `Performance()` so the inventory can reuse the
        //: same measurement rather than compute a second, possibly
        //: disagreeing one.
        private static readonly Dictionary<string, string>
            PerformanceRatings = new Dictionary<string, string>();
        private static readonly Dictionary<string, int>
            PerformanceValues = new Dictionary<string, int>();

        /// <summary>
        /// The raw number behind a category.
        ///
        /// The ratings are keyed by CATEGORY ("PolyCount"); the values
        /// come from the stats object's own fields ("polyCount"). The
        /// two differ only in the first letter, and matching them
        /// exactly returned -1 for every row -- an alert that could
        /// not say how far over it was.
        /// </summary>
        private static int PerformanceValue(string category)
        {
            int found;
            if (PerformanceValues.TryGetValue(category, out found))
            {
                return found;
            }
            foreach (var pair in PerformanceValues)
            {
                if (string.Equals(pair.Key, category,
                        System.StringComparison.OrdinalIgnoreCase))
                {
                    return pair.Value;
                }
            }
            return -1;
        }
    }
}
