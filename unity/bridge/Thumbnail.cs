// A deterministic QA thumbnail, rendered from the assembled avatar.
//
// The SDK crops whatever it is given to 800x600
// (`VRC_EditorTools.CropImage(path, 800, 600, true)` in the avatar
// builder), so that is what this renders: no crop, no resample, no
// surprise about which pixels survive.
//
// DETERMINISTIC ON PURPOSE. Fixed camera framing derived from the
// avatar's own bounds, fixed lights, fixed background, no skybox, no
// post-processing, no scene lighting. Two runs of the same avatar
// produce the same bytes, which is what makes the digest in the publish
// evidence worth recording.
//
// This is an internal QA image for a private upload, not product art.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        //: What the SDK crops to, measured from its own call.
        public const int ThumbWidth = 800;
        public const int ThumbHeight = 600;

        private static JsonObj RenderThumbnail(GameObject root,
                                               Manifest manifest,
                                               string outputPath)
        {
            var facts = new JsonObj()
                .Set("width", ThumbWidth)
                .Set("height", ThumbHeight)
                .Set("path", outputPath);

            GameObject rig = null;
            RenderTexture target = null;
            var previousActive = RenderTexture.active;
            try
            {
                var bounds = AvatarBounds(root);
                facts.Set("framed_on", new JsonObj()
                    .Set("center_y", bounds.center.y)
                    .Set("height", bounds.size.y));

                rig = new GameObject("af-thumbnail-rig");
                rig.hideFlags = HideFlags.HideAndDontSave;

                var camera = new GameObject("af-thumb-camera")
                    .AddComponent<Camera>();
                camera.transform.SetParent(rig.transform);
                camera.clearFlags = CameraClearFlags.SolidColor;
                // A dark, cool, cosmic-neutral ground. Not black --
                // black eats a dark silhouette -- and deliberately
                // desaturated so a VIOLET character reads against it
                // instead of competing with it.
                camera.backgroundColor = new Color(0.09f, 0.08f, 0.13f,
                    1f);
                camera.orthographic = true;
                camera.nearClipPlane = 0.01f;
                camera.farClipPlane = 100f;
                camera.allowHDR = false;
                camera.allowMSAA = true;
                camera.renderingPath = RenderingPath.Forward;

                // FRAMED ON THE HEAD, NOT THE WHOLE BODY. A thumbnail
                // that fits a 1.9 m avatar into 800x600 renders the
                // face about forty pixels tall, which is not a
                // portrait of anything. The head is located from the
                // humanoid rig -- the avatar's own skeleton, not a
                // guess about proportions -- and the frame is built
                // around it with the upper torso for context.
                var head = HeadPoint(root, bounds);
                var height = Mathf.Max(bounds.size.y, 0.1f);
                var framed = head.HasValue;
                var focus = head ?? bounds.center;

                // Head-and-shoulders when the rig tells us where the
                // head is; the whole avatar when it does not.
                var halfHeight = framed
                    ? Mathf.Max(height * 0.16f, 0.12f)
                    : height * 0.56f;
                camera.orthographicSize = halfHeight;

                // Sit the eyeline slightly above centre, as a portrait
                // does, so the chin and shoulders stay in frame.
                focus += new Vector3(0f, -halfHeight * 0.18f, 0f);
                // IN FRONT OF THE AVATAR, using its own forward axis
                // rather than a guess about which way -Z points. The
                // first render put the camera behind the head and
                // produced a very tidy portrait of the back of a skull.
                var facing = root.transform.forward;
                if (facing.sqrMagnitude < 0.01f) facing = Vector3.forward;
                camera.transform.position = focus + facing * height * 2f;
                camera.transform.LookAt(focus);
                facts.Set("camera_from", "avatar forward axis");
                facts.Set("framing",
                    framed ? "head-and-shoulders (humanoid Head bone)"
                        : "full body (no Head bone found)");

                // Two lights, fixed. Ambient is set explicitly because
                // an empty scene's ambient depends on project settings.
                var key = new GameObject("af-thumb-key")
                    .AddComponent<Light>();
                key.transform.SetParent(rig.transform);
                key.type = LightType.Directional;
                key.intensity = 1.15f;
                key.color = Color.white;
                key.transform.rotation = Quaternion.Euler(35f, 155f, 0f);

                var fill = new GameObject("af-thumb-fill")
                    .AddComponent<Light>();
                fill.transform.SetParent(rig.transform);
                fill.type = LightType.Directional;
                fill.intensity = 0.45f;
                fill.color = new Color(0.85f, 0.88f, 1f);
                fill.transform.rotation = Quaternion.Euler(20f, -35f, 0f);

                var previousAmbientMode = RenderSettings.ambientMode;
                var previousAmbient = RenderSettings.ambientLight;
                var previousSkybox = RenderSettings.skybox;
                RenderSettings.ambientMode =
                    UnityEngine.Rendering.AmbientMode.Flat;
                RenderSettings.ambientLight = new Color(0.35f, 0.35f,
                    0.38f);
                RenderSettings.skybox = null;

                target = new RenderTexture(ThumbWidth, ThumbHeight, 24,
                    RenderTextureFormat.ARGB32,
                    RenderTextureReadWrite.sRGB);
                target.antiAliasing = 8;
                camera.targetTexture = target;
                camera.Render();

                RenderTexture.active = target;
                var image = new Texture2D(ThumbWidth, ThumbHeight,
                    TextureFormat.RGB24, false, false);
                image.ReadPixels(
                    new Rect(0, 0, ThumbWidth, ThumbHeight), 0, 0);
                image.Apply();

                // IS THERE ANYTHING IN IT? `rendered: true` and a
                // valid sha256 said yes while the file was a flat grey
                // rectangle: with `-nographics` there is no graphics
                // device, `camera.Render()` draws nothing, and
                // ReadPixels returns a blank buffer. A hash is not
                // picture identity -- so the pixels are inspected.
                var pixels = image.GetPixels32();
                var distinct = new HashSet<int>();
                var minLuma = 1f;
                var maxLuma = 0f;
                foreach (var pixel in pixels)
                {
                    distinct.Add((pixel.r << 16) | (pixel.g << 8)
                                 | pixel.b);
                    var luma = (0.2126f * pixel.r + 0.7152f * pixel.g
                                + 0.0722f * pixel.b) / 255f;
                    if (luma < minLuma) minLuma = luma;
                    if (luma > maxLuma) maxLuma = luma;
                }
                var contrast = maxLuma - minLuma;
                facts.Set("distinct_colours", distinct.Count);
                facts.Set("luma_range", contrast);
                facts.Set("graphics_device",
                    SystemInfo.graphicsDeviceType.ToString());

                var png = image.EncodeToPNG();
                UnityEngine.Object.DestroyImmediate(image);

                if (distinct.Count < 32 || contrast < 0.05f)
                {
                    Errors.Add(
                        "the thumbnail render produced a blank image ("
                        + distinct.Count + " distinct colours, luma "
                        + "range " + contrast.ToString("F3")
                        + ", graphics device "
                        + SystemInfo.graphicsDeviceType
                        + "). Unity cannot render with `-nographics`; "
                        + "this verb needs a graphics device.");
                    facts.Set("rendered", false);
                    facts.Set("blank", true);
                    return facts;
                }

                var folder = Path.GetDirectoryName(outputPath);
                if (!string.IsNullOrEmpty(folder))
                {
                    Directory.CreateDirectory(folder);
                }
                File.WriteAllBytes(outputPath, png);

                RenderSettings.ambientMode = previousAmbientMode;
                RenderSettings.ambientLight = previousAmbient;
                RenderSettings.skybox = previousSkybox;

                facts.Set("bytes", png.Length);
                facts.Set("sha256", Sha256(png));
                facts.Set("rendered", true);
                facts.Set("deterministic",
                    "orthographic camera framed on the avatar's own "
                    + "bounds, two fixed directional lights, flat "
                    + "ambient, no skybox");
            }
            catch (Exception exc)
            {
                Errors.Add("the thumbnail could not be rendered: "
                           + exc.GetType().Name + ": " + exc.Message);
                facts.Set("rendered", false);
            }
            finally
            {
                RenderTexture.active = previousActive;
                if (target != null)
                {
                    target.Release();
                    UnityEngine.Object.DestroyImmediate(target);
                }
                if (rig != null)
                {
                    UnityEngine.Object.DestroyImmediate(rig);
                }
            }
            return facts;
        }

        /// <summary>
        /// Where the head is, from the avatar's own humanoid rig.
        ///
        /// `Animator.GetBoneTransform(HumanBodyBones.Head)` is the
        /// avatar's own statement about its anatomy. Guessing "the top
        /// 15% of the bounding box" would put the frame on an ear tip
        /// or a tail, depending on the character.
        /// </summary>
        private static Vector3? HeadPoint(GameObject root,
                                          Bounds bounds)
        {
            var animator = root.GetComponent<Animator>();
            if (animator == null || !animator.isHuman) return null;
            var head = animator.GetBoneTransform(HumanBodyBones.Head);
            if (head == null) return null;

            // A little above the head bone: that bone sits at the base
            // of the skull, and the face is in front of and above it.
            var eyes = animator.GetBoneTransform(
                HumanBodyBones.LeftEye);
            if (eyes != null)
            {
                return new Vector3(bounds.center.x, eyes.position.y,
                    head.position.z);
            }
            return new Vector3(bounds.center.x,
                head.position.y + bounds.size.y * 0.04f,
                head.position.z);
        }

        private static Bounds AvatarBounds(GameObject root)
        {
            var renderers = root.GetComponentsInChildren<Renderer>(true)
                .Where(r => r.enabled)
                .ToList();
            if (renderers.Count == 0)
            {
                return new Bounds(root.transform.position,
                    Vector3.one * 2f);
            }
            var bounds = renderers[0].bounds;
            foreach (var renderer in renderers.Skip(1))
            {
                bounds.Encapsulate(renderer.bounds);
            }
            return bounds;
        }

        private static string Sha256(byte[] data)
        {
            using (var sha = System.Security.Cryptography.SHA256
                       .Create())
            {
                return BitConverter.ToString(sha.ComputeHash(data))
                    .Replace("-", "").ToLowerInvariant();
            }
        }
    }
}
