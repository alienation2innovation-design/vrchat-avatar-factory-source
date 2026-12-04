// Which ownership-agreement UI will VRChat actually use?
//
// `VRCCopyrightAgreement.CheckCopyrightAgreement` chooses between two
// completely different interactions, and the choice is made by probing
// the SDK panel's visual tree:
//
//     var buildSectionBlock = VRCSdkControlPanel.window
//         ?.rootVisualElement?.Q("builder-panel")?.Q("section-3");
//     if (buildSectionBlock != null)
//         Modal.CreateAndShow(..., buildSectionBlock);   // in-panel
//     else
//         agreementTask.SetResult(
//             EditorUtility.DisplayDialog(...));         // native
//     await agreementTask.Task;
//
// Both branches explain a failure we actually had:
//
//   * headless -- `section-3` is absent, so the NATIVE dialog is used,
//     and Unity auto-cancels dialogs in batch mode. That returned
//     `OwnershipException` in 2.19 seconds.
//   * visible -- `section-3` exists, so an IN-PANEL modal is created.
//     If that modal is attached to a subtree nobody is looking at,
//     `await agreementTask.Task` never completes and the run waits
//     forever.
//
// So the factory reports which branch VRChat will take, BEFORE handing
// control to the SDK. A run that is about to depend on a human clicking
// something should be able to say where that something will appear.
using UnityEditor;
using UnityEngine.UIElements;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        private static JsonObj AgreementUiFacts()
        {
            var facts = new JsonObj();
            var window = VRCSdkControlPanel.window;
            facts.Set("panel_open", window != null);
            if (window == null)
            {
                return facts
                    .Set("branch", "native")
                    .Set("why",
                        "no SDK panel, so CheckCopyrightAgreement uses "
                        + "EditorUtility.DisplayDialog")
                    .Set("clickable_by_a_human", !InBatchMode());
            }

            var root = window.rootVisualElement;
            var builderPanel = root == null
                ? null : root.Q("builder-panel");
            var section = builderPanel == null
                ? null : builderPanel.Q("section-3");

            facts.Set("builder_panel_found", builderPanel != null);
            facts.Set("section_3_found", section != null);

            if (section == null)
            {
                return facts
                    .Set("branch", "native")
                    .Set("why",
                        "the panel is open but its builder section is "
                        + "not built, so the SDK falls back to "
                        + "EditorUtility.DisplayDialog")
                    .Set("clickable_by_a_human", !InBatchMode());
            }

            // The in-panel modal will be used. Whether a person can
            // actually see it depends on the builder panel being
            // displayed, so that is measured rather than hoped for.
            var displayed = builderPanel.resolvedStyle.display
                            != DisplayStyle.None;
            var visible = builderPanel.visible;
            facts.Set("builder_panel_displayed", displayed);
            facts.Set("builder_panel_visible", visible);
            facts.Set("builder_panel_classes",
                string.Join(" ", builderPanel.GetClasses()));

            return facts
                .Set("branch", "in-panel modal")
                .Set("clickable_by_a_human",
                    displayed && visible && !InBatchMode())
                .Set("why", displayed && visible
                    ? "the SDK will show its own modal inside the "
                      + "builder panel"
                    : "the SDK will attach its modal to a builder "
                      + "panel that is NOT displayed, so nobody can "
                      + "click it and the upload would wait forever");
        }

        /// <summary>
        /// Make sure a human can reach the agreement, or refuse.
        /// </summary>
        private static bool AgreementIsReachable(JsonObj facts)
        {
            if (facts.Got("clickable_by_a_human")) return true;
            Errors.Add(
                "REFUSED: VRChat will ask for its ownership agreement "
                + "through an interaction nobody can answer in this "
                + "mode (" + facts.ToString()
                + "). Uploading would hang waiting for a click that "
                + "cannot happen.");
            return false;
        }
    }
}
