// The manifest, mirrored as plain [Serializable] classes.
//
// `JsonUtility` cannot deserialise a dictionary, which is exactly why
// the schema declares `rig.human_bones` as an ARRAY of {human, bone}
// pairs rather than an object. That is not a workaround: an ordered,
// explicit list is also what makes a mapping reviewable in a diff.
using System;

namespace AvatarFactory
{
    [Serializable]
    public class MAvatar
    {
        public string id;
        public string name;
        public string description;
    }

    [Serializable]
    public class MModelImport
    {
        public bool readable;
        public string blend_shape_normals;
    }

    [Serializable]
    public class MTextureImport
    {
        public bool streaming_mipmaps;
        public int streaming_mipmaps_priority;
        //: "Kaiser" or "Box". VRChat asks for Kaiser: Box blurs
        //: distant textures. Empty means leave the importer alone.
        public string mipmap_filter;
        //: true = every texture a material binds to `_BumpMap` is
        //: imported as a Normal map (TextureImporterType.NormalMap:
        //: sRGB off, normal-map decode). Off (default) leaves them
        //: alone. Each change is reported; a texture that is ALSO
        //: bound to a non-normal slot is never converted.
        public bool normal_maps;
        //: TextureImporter.maxTextureSize for every texture a material
        //: binds (0 = leave the importer alone). A cap, never an upscale.
        public int max_texture_size;
    }

    /// <summary>
    /// A new material cloned from a named FBX material, with declared
    /// textures, applied to the renderers that carry the source material
    /// (except `exclude_renderers`). See MaterialOverrides.cs.
    /// </summary>
    [Serializable]
    public class MMaterialOverride
    {
        public string name;
        public string source_material;
        public string[] exclude_renderers;
        public string main_texture;
        public string metallic_smoothness_map;
    }

    [Serializable]
    public class MUnity
    {
        public MRelayBlinkDeclaration relay_blink_frames;
        public MSourcePlacement source_placement;
        public MModelImport model_import;
        public MTextureImport texture_import;
        public MMaterialOverride[] material_overrides;
        public string project;
        public string scene;
        public string prefab;
        public string import_root;
    }

    [Serializable]
    public class MSourcePlacementPin { public string path; public string sha256; }
    [Serializable]
    public class MSourcePlacement
    {
        public MSourcePlacementPin measurement;
        public float[] translation;
    }
    [Serializable]
    public class MSourceSoleSupport
    {
        public string side;
        public string renderer;
        public float[] position;
    }
    [Serializable]
    public class MSourceSole
    {
        public string schema;
        public string avatar_id;
        public string source_fbx_sha256;
        public string coordinate_frame;
        public string method;
        public float sole_y;
        public MSourceSoleSupport[] supports;
    }

    [Serializable]
    public class MSourceAssets
    {
        public string fbx;
        public string fbx_as;
        public string[] textures;
    }

    [Serializable]
    public class MHumanBone
    {
        public string human;
        public string bone;
    }

    [Serializable]
    public class MRename
    {
        public string path;
        public string to;
        public string why;
    }

    [Serializable]
    public class MHelperConstraint
    {
        public string bone;
        public string kind;
        public string source;
        public float weight;
        //: kind "rotation" only: VRCRotationConstraint.GlobalWeight, in
        //: (0, 1]. -1 = absent -> 1.0 (the behaviour before this field;
        //: JsonUtility cannot tell an absent float from 0, so the sentinel
        //: says it). It is the ONLY weight that fractions a single-source
        //: rotation: VRC constraints normalise source weights, so a lone
        //: source at Weight 0.5 follows fully (measured in Play Mode at
        //: verify-c493fe6c: node-vs-LowerArm twist 0.00 deg in every pose).
        public float global_weight = -1f;
        public string axes;
        public bool local;
        //: kind "aim" only: the transform the helper's up axis points
        //: toward, and "object_up" (default) or "object_rotation_up".
        //: The aim and up AXES are never declared: HelperConstraints.cs
        //: computes them from the imported rest pose.
        public string up_object;
        public string world_up;
        public string why;
    }

    [Serializable]
    public class MCorrectives
    {
        //: repo-relative path of the driver document the Blender
        //: corrective stage wrote (marker bones, radius, thresholds,
        //: keys, renderers); Correctives.cs builds exactly what it says
        public string driver;
        //: asset path of the FX AnimatorController to create
        public string controller;
        public string why;
    }

    //: One authored muscle value inside a gesture clip: the Humanoid muscle
    //: name exactly as HumanTrait.MuscleName spells it ("Left Index 1 Stretched",
    //: "Right Little 2 Stretched", "Left Ring Spread") and its value.
    [Serializable]
    public class MGestureMuscle
    {
        public string name;
        public float value;
    }

    //: Replace the muscle curves of the clip(s) that state `state` plays in the
    //: copied gesture controller. The clip is a COPY of the SDK clip with only
    //: the named finger muscles rewritten; nothing else in it changes.
    [Serializable]
    public class MGestureOverride
    {
        public string state;
        public string clip_name;
        public MGestureMuscle[] muscles;
        public string why;
    }

    //: A custom Gesture playable layer: COPY the SDK controller, swap named
    //: states' clips for authored copies, declare the copy on the descriptor
    //: (customizeAnimationLayers, Gesture slot). Assemble.cs GestureLayer.cs.
    [Serializable]
    public class MGestureLayer
    {
        //: asset path of the SDK hands-layer controller to copy
        public string base_controller;
        //: asset folder that receives the controller copy and the clips
        public string output_folder;
        public MGestureOverride[] overrides;
        public string why;
    }

    [Serializable]
    public class MRig
    {
        public string animation_type;
        public string avatar_definition;
        public MHumanBone[] human_bones;
        public string[] unmapped_bones;
        public MRename[] disambiguate;
        public MHelperConstraint[] helper_constraints;
        public MCorrectives correctives;
        public MGestureLayer gesture_layer;
        public MHumanLimit[] human_limits;
        //: "modelled" (default) or "computed_tpose": which pose the
        //: HumanDescription.skeleton describes. TPoseReference.cs.
        public string humanoid_reference;
        //: HumanDescription twist distribution; each absent value is
        //: Unity's 0.5 and is reported as the default, not as declared.
        public MHumanoidTwist humanoid_twist;
        //: per-side reference hinge roll, degrees (TPoseSolver.Input.LeftRollDeg);
        //: absent = 0 on both sides
        public MReferenceRoll humanoid_reference_roll_deg;
        //: EXPERIMENT computed_tpose_swing_planar: the authored elbow hinge per side
        //: (avatar-root frame, Unity axes). TPoseSolver.Input.LeftAuthoredHinge.
        public MReferenceHinge humanoid_reference_hinge;
    }

    [Serializable]
    public class MReferenceHinge
    {
        public float[] Left;
        public float[] Right;
    }

    [Serializable]
    public class MReferenceRoll
    {
        public float Left;
        public float Right;
        //: B11: the LowerArm reference roll per side; absent = 0 = none
        public float LeftForearm;
        public float RightForearm;
    }

    //: How Unity spreads a limb's twist between the joints at its two ends
    //: (HumanDescription.upperArmTwist ...). -1 = absent (JsonUtility
    //: cannot tell an absent float from 0, so the sentinel says it).
    [Serializable]
    public class MHumanoidTwist
    {
        public float upper_arm = -1f;
        public float lower_arm = -1f;
        public float upper_leg = -1f;
        public float lower_leg = -1f;
    }

    //: One authored muscle range: the Humanoid bone, the DOF INDEX of the
    //: muscle on that bone, and the new range in degrees (min < 0; max > 0,
    //: or 0/absent to keep Unity's default extension).
    [Serializable]
    public class MHumanLimit
    {
        public string human;
        public int dof;
        public float min;
        public float max;
        //: B7: the dof's HumanLimit CENTER, degrees -- a rotational offset
        //: from the skeleton's initial orientation that the muscle's
        //: excursions (min/max) are relative to. JsonUtility cannot tell an
        //: absent float from 0, so CenterAbsent says "not authored" (centre
        //: stays zero, as before); an explicit 0 is recorded as authored.
        public float center = CenterAbsent;
        //: B8: shift this dof's WHOLE window by `shift` degrees from Unity's
        //: own default (min = defaultMin + shift, max = defaultMax + shift),
        //: so a bind that sits off Unity's twist zero sits mid-window. The
        //: shift is MEASURED per avatar (the bind's twist muscle x range at
        //: its reference), never copied. Exclusive with min/max on an entry.
        public float shift = CenterAbsent;
        public string why;
        public const float CenterAbsent = -9999f;
    }

    [Serializable]
    public class MLipSync
    {
        public string mode;
        public string mesh;
        public string jaw_bone;
        public string[] viseme_blend_shapes;
        //: renderers whose identically-named viseme shapes follow the SDK's
        //: Viseme/Voice parameters through a generated FX layer (FaceFx.cs);
        //: the descriptor itself only drives `mesh`.
        public string[] companion_meshes;
        public string companion_controller;
    }

    [Serializable]
    public class MEyeLimits
    {
        public float up;
        public float down;
        public float inner;
        public float outer;
    }

    [Serializable]
    public class MEyeLook
    {
        public bool enabled;
        public string left_eye_bone;
        public string right_eye_bone;
        public MEyeLimits limits;
        public string eyelid_type;
        public string eyelids_mesh;
        public string blink_blend_shape;
        public string looking_up_blend_shape;
        public string looking_down_blend_shape;
        //: an ADOPTED prefab's own descriptor is the authority and the adoption refuses to change it.  Setting this true lets the adoption ENABLE eye look (and only that) on a prefab that has it off, because the manifest
        //: declares it explicitly; the report says so (`eye_look_enabled_by_manifest`).  It never changes lip sync, the viewpoint or an eye look that is already on.
        public bool adopt_may_enable;
    }

    [Serializable]
    public class MDescriptor
    {
        public float[] view_position;
        //: "unity" (default) or "blender". Blender is Z-up with -Y
        //: forward; Unity is Y-up with +Z forward. A triple measured
        //: in one and read as the other puts the viewpoint somewhere
        //: impossible, which is exactly what happened.
        public string view_position_space;
        public MLipSync lip_sync;
        public MEyeLook eye_look;
    }

    [Serializable]
    public class MStyles
    {
        public string primary;
        public string secondary;
    }

    [Serializable]
    public class MPublish
    {
        public MStyles styles;
        public string acknowledgement;
        public string release_status;
        public string blueprint_id;
        public string thumbnail;
        public string[] tags;
        public string description;
        public string[] content_warnings;
    }

    [Serializable]
    /// <summary>
    /// The mobile port's decisions, present only for a platform build
    /// that has them. `shader` is a VRChat mobile shader name; nothing
    /// else is legal on Android, and the SDK enforces that.
    /// </summary>
    public class MMobile
    {
        public string shader;
        public string performance_target;
        public int max_texture_size;
    }

    public class Manifest
    {
        public MRelayBlinkBinding relay_blink_binding;
        public string manifest_version;
        public MAvatar avatar;
        public MUnity unity;
        public MSourceAssets source_assets;
        public MRig rig;
        public MDescriptor descriptor;
        public MPublish publish;
        public MMobile mobile;
    }
}
