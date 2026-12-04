// Helper bones driven by VRC Constraints, declared in the manifest.
//
// The arm correction (docs/r14/evidence/z28-arm-divergence/FINDINGS.md
// section 15) adds two deform bones per side to the Blender rig: an
// elbow support that follows HALF the LowerArm's rotation, and a
// forearm twist that follows the Hand's twist about the forearm axis.
// In Blender they are Copy Rotation constraints. Constraints do not
// travel through an FBX -- only the bones do -- so on the Unity side
// each one is a VRCRotationConstraint, which is the constraint system
// the VRChat SDK (3.7+) ships and runs on every platform.
//
// DECLARED, NOT DISCOVERED. `manifests/<avatar>.json` lists every helper
// under `rig.helper_constraints` with its source bone, weight, affected
// axes and space (and, kind "rotation", its GLOBAL weight -- the only
// weight that fractions a single-source rotation, because VRC constraints
// normalise source weights: verify-c493fe6c, a node at Weight 0.5 /
// GlobalWeight 1 followed its LowerArm completely), so the wiring is
// reviewable in a diff and a bridge
// that found a bone named "Twist" and guessed what to do with it would
// be exactly the automapper this bridge exists to replace. A declared
// helper whose transform is missing from the imported FBX is an error,
// not a skipped entry.
//
// WHAT IS RECORDED. For every helper: the component's settings as set,
// the rotation-at-rest the SDK baked when the constraint was activated,
// and the source bone's path. `factory.qa.armunity` compares the helper
// bones' imported positions against the FBX bind like every other arm
// bone; this file is what says they are also DRIVEN.
//
// AIM HELPERS (kind "aim"). A twist helper `Z<Bone>Twist` aims at its
// `source` with its up vector toward `up_object` (`Z<Bone>TwistUp`, a
// transform that rolls with the bone whose twist it carries), so it
// ROLLS when the up object rolls and swings when the source moves. The
// manifest declares NO axis vectors: an axis typed into a manifest is a
// guess about which local axis the FBX import produced, and the import is
// what decides. The axes are computed here, on the IMPORTED REST POSE:
//   AimAxis = normalize(inverse(helper.rotation) * (source - helper))
//   UpAxis  = normalize(the part of inverse(helper.rotation) *
//             (up_object - helper) perpendicular to AimAxis)
// and a degenerate frame (a zero aim distance, or an up object closer
// to the aim line than 0.2 of its distance) is REFUSED, never skipped.
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using VRC.Dynamics;
using VRC.SDK3.Dynamics.Constraint.Components;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        private static JsonObj BuildHelperConstraints(GameObject root,
                                                      Manifest manifest)
        {
            var facts = new JsonObj();
            var declared = manifest.rig == null
                ? null : manifest.rig.helper_constraints;
            if (declared == null || declared.Length == 0)
            {
                return facts.Set("declared", 0).Set("added", 0);
            }

            var all = root.GetComponentsInChildren<Transform>(true);
            var rows = new List<JsonObj>();
            var added = 0;
            var anyAim = false;
            foreach (var helper in declared)
            {
                var row = new JsonObj()
                    .Set("bone", helper.bone ?? "")
                    .Set("kind", helper.kind ?? "")
                    .Set("source", helper.source ?? "");
                if (helper.kind == "aim" && helper.global_weight != -1f)
                {
                    // global_weight is a rotation-only field; an aim that
                    // declares one would have it silently ignored
                    Errors.Add("rig.helper_constraints." + helper.bone
                               + ": global_weight is declared on an aim helper; "
                               + "it applies to kind 'rotation' only");
                    rows.Add(row.Set("ok", false));
                    continue;
                }
                if (helper.kind == "aim")
                {
                    anyAim = true;
                    if (AddAimHelper(root, all, helper, row)) added += 1;
                    rows.Add(row);
                    continue;
                }
                if (helper.kind != "rotation")
                {
                    Errors.Add("rig.helper_constraints." + helper.bone
                               + ": kind '" + helper.kind + "' is not "
                               + "supported; only 'rotation' and 'aim' are");
                    rows.Add(row.Set("ok", false));
                    continue;
                }
                var target = all.FirstOrDefault(t => t.name == helper.bone);
                var source = all.FirstOrDefault(t => t.name == helper.source);
                if (target == null || source == null)
                {
                    Errors.Add("rig.helper_constraints." + helper.bone
                               + ": " + (target == null ? "the bone" : "the source")
                               + " is not in the imported hierarchy");
                    rows.Add(row.Set("ok", false));
                    continue;
                }
                // GLOBAL WEIGHT: the only weight that fractions a single-
                // source rotation. VRC constraints normalise source weights,
                // so one source at Weight 0.5 follows it FULLY (Play Mode,
                // verify-c493fe6c: node-vs-LowerArm twist 0.00 deg in every
                // pose). GlobalWeight blends between the bone's unconstrained
                // rotation (riding its parent) and the constrained one.
                // -1 = absent -> 1 (unchanged behaviour); anything else must
                // lie in (0, 1] -- refused, never clamped.
                var gwDeclared = helper.global_weight != -1f;
                if (gwDeclared && !(helper.global_weight > 0f && helper.global_weight <= 1f))
                {
                    // the value as TEXT: a non-finite float is not JSON
                    var said = helper.global_weight.ToString(
                        "R", System.Globalization.CultureInfo.InvariantCulture);
                    Errors.Add("rig.helper_constraints." + helper.bone
                               + ": global_weight " + said
                               + " is not in (0, 1]; refused, never clamped");
                    rows.Add(row.Set("ok", false)
                        .Set("refused", "global_weight " + said + " is not in (0, 1]"));
                    continue;
                }
                var globalWeight = gwDeclared ? helper.global_weight : 1f;
                var axes = (helper.axes ?? "xyz").ToLowerInvariant();
                var constraint = target.GetComponent<VRCRotationConstraint>();
                if (constraint == null)
                {
                    constraint = target.gameObject
                        .AddComponent<VRCRotationConstraint>();
                }
                constraint.Sources.Clear();
                constraint.Sources.Add(new VRCConstraintSource
                {
                    SourceTransform = source,
                    Weight = helper.weight <= 0f ? 1f : helper.weight,
                });
                constraint.AffectsRotationX = axes.Contains("x");
                constraint.AffectsRotationY = axes.Contains("y");
                constraint.AffectsRotationZ = axes.Contains("z");
                constraint.SolveInLocalSpace = helper.local;
                constraint.GlobalWeight = globalWeight;
                // Bakes the rest rotation and offset from the CURRENT
                // (rest) pose, so the helper stays where the FBX put it
                // until its source moves. Locked + active is the shipped
                // state of every hand-built VRChat twist bone.
                constraint.ActivateConstraint();
                constraint.IsActive = true;
                constraint.Locked = true;
                added += 1;
                rows.Add(row.Set("ok", true)
                    .Set("weight", helper.weight <= 0f ? 1f : helper.weight)
                    // what the component was SET to, read back, and whether
                    // the manifest declared it (absent -> 1)
                    .Set("global_weight", constraint.GlobalWeight)
                    .Set("global_weight_declared", gwDeclared)
                    .Set("axes", axes)
                    .Set("solve_in_local_space", helper.local)
                    .Set("is_active", constraint.IsActive)
                    .Set("locked", constraint.Locked)
                    .Set("sources", constraint.Sources.Count)
                    .Set("rotation_at_rest_euler", new JsonObj()
                        .Set("x", RoundF(constraint.RotationAtRest.x, 4))
                        .Set("y", RoundF(constraint.RotationAtRest.y, 4))
                        .Set("z", RoundF(constraint.RotationAtRest.z, 4)))
                    .Set("target_path", TransformPath(root.transform, target))
                    .Set("source_path", TransformPath(root.transform, source))
                    .Set("why", helper.why ?? ""));
            }
            facts.Set("declared", declared.Length)
                .Set("added", added)
                .SetObjects("helpers", rows)
                .Set("component", "VRC.SDK3.Dynamics.Constraint.Components."
                                  + "VRCRotationConstraint");
            // A rotation-only manifest reports exactly what it always did;
            // the per-kind component list appears when an aim is declared.
            if (anyAim)
            {
                facts.Set("components_by_kind", new JsonObj()
                    .Set("rotation", "VRC.SDK3.Dynamics.Constraint.Components."
                                     + "VRCRotationConstraint")
                    .Set("aim", "VRC.SDK3.Dynamics.Constraint.Components."
                                + "VRCAimConstraint"));
            }
            return facts;
        }

        //: One kind-"aim" helper: resolve the three transforms, compute the
        //: axes on the imported rest pose, add and activate the
        //: VRCAimConstraint. Returns whether it was added; every refusal is
        //: an Errors entry and an ok=false row, never a skip.
        private static bool AddAimHelper(GameObject root, Transform[] all,
                                         MHelperConstraint helper, JsonObj row)
        {
            var where = "rig.helper_constraints." + helper.bone;
            var worldUp = string.IsNullOrEmpty(helper.world_up)
                ? "object_up" : helper.world_up;
            row.Set("up_object", helper.up_object ?? "")
               .Set("world_up", worldUp);
            if (worldUp != "object_up" && worldUp != "object_rotation_up" && worldUp != "none")
            {
                Errors.Add(where + ": world_up '" + worldUp + "' is not "
                           + "object_up, object_rotation_up or none");
                row.Set("ok", false);
                return false;
            }
            var target = all.FirstOrDefault(t => t.name == helper.bone);
            var source = all.FirstOrDefault(t => t.name == helper.source);
            var up = string.IsNullOrEmpty(helper.up_object) ? null
                : all.FirstOrDefault(t => t.name == helper.up_object);
            // world_up NONE (a swing-only helper on a ball joint, factory/limbs/twist.py):
            // no up object at all; the minimal rotation from rest, solved in the
            // helper's PARENT space so the avatar's yaw cannot enter it
            var noUp = worldUp == "none";
            if (noUp && up != null)
            {
                Errors.Add(where + ": world_up none must not name an up_object");
                row.Set("ok", false);
                return false;
            }
            if (target == null || source == null || (up == null && !noUp))
            {
                Errors.Add(where + ": " + (target == null ? "the bone"
                           : source == null ? "the source" : "the up_object")
                           + " is not in the imported hierarchy");
                row.Set("ok", false);
                return false;
            }
            double[] aimLocal, upLocal;
            string refused = null;
            if (noUp)
            {
                var aimV = Quaternion.Inverse(target.rotation) * (source.position - target.position);
                if (aimV.magnitude < 1e-6f) refused = "degenerate aim: the source sits on the helper";
                aimV = aimV.normalized;
                var any = Mathf.Abs(aimV.x) < 0.9f ? Vector3.right : Vector3.up;
                var upV = (any - aimV * Vector3.Dot(any, aimV)).normalized;
                aimLocal = new double[] { aimV.x, aimV.y, aimV.z };
                upLocal = new double[] { upV.x, upV.y, upV.z };
            }
            else
            {
                refused = AimAxesAtRest(
                    new double[] { target.position.x, target.position.y, target.position.z },
                    new double[] { target.rotation.x, target.rotation.y,
                                   target.rotation.z, target.rotation.w },
                    new double[] { source.position.x, source.position.y, source.position.z },
                    new double[] { up.position.x, up.position.y, up.position.z },
                    out aimLocal, out upLocal);
            }
            if (refused != null)
            {
                Errors.Add(where + ": " + refused);
                row.Set("ok", false).Set("refused", refused);
                return false;
            }
            var weight = helper.weight <= 0f ? 1f : helper.weight;
            var constraint = target.GetComponent<VRCAimConstraint>();
            if (constraint == null)
            {
                constraint = target.gameObject.AddComponent<VRCAimConstraint>();
            }
            constraint.Sources.Clear();
            constraint.Sources.Add(new VRCConstraintSource
            {
                SourceTransform = source,
                Weight = weight,
            });
            constraint.AimAxis = new Vector3((float)aimLocal[0],
                (float)aimLocal[1], (float)aimLocal[2]);
            constraint.UpAxis = new Vector3((float)upLocal[0],
                (float)upLocal[1], (float)upLocal[2]);
            constraint.WorldUp = noUp ? VRCConstraintBase.WorldUpType.None
                : worldUp == "object_rotation_up"
                ? VRCConstraintBase.WorldUpType.ObjectRotationUp
                : VRCConstraintBase.WorldUpType.ObjectUp;
            constraint.WorldUpTransform = up;
            constraint.AffectsRotationX = true;
            constraint.AffectsRotationY = true;
            constraint.AffectsRotationZ = true;
            // WORLD space for every aim helper. A local solve reads the SOURCE's
            // local values -- the LowerArm's position under its own parent never
            // changes -- and the swing-only helper never moved (920586cc, 0.00
            // deg against a 130 deg humerus). Whether the up-less world solve is
            // the minimal swing in the Shoulder's frame is MEASURED
            // (factory.limbs.helperevidence.swing_helper_error), not assumed.
            constraint.SolveInLocalSpace = false;
            constraint.GlobalWeight = 1f;
            // Bakes RotationAtRest / RotationOffset from the CURRENT (rest)
            // pose, so the helper stays where the FBX put it until its
            // source or up object moves: the rotation path's shipped state.
            constraint.ActivateConstraint();
            constraint.IsActive = true;
            constraint.Locked = true;
            row.Set("ok", true)
               .Set("weight", weight)
               .Set("aim_axis_local", AimVecJson(aimLocal))
               .Set("up_axis_local", AimVecJson(upLocal))
               .Set("axes_from", "the imported rest pose: inverse(helper.rotation) * "
                    + "(source - helper), and the part of inverse(helper.rotation) * "
                    + "(up_object - helper) perpendicular to it")
               .Set("solve_in_local_space", false)
               .Set("is_active", constraint.IsActive)
               .Set("locked", constraint.Locked)
               .Set("sources", constraint.Sources.Count)
               .Set("rotation_at_rest", new JsonObj()
                    .Set("x", RoundF(constraint.RotationAtRest.x, 4))
                    .Set("y", RoundF(constraint.RotationAtRest.y, 4))
                    .Set("z", RoundF(constraint.RotationAtRest.z, 4)))
               .Set("rotation_offset", new JsonObj()
                    .Set("x", RoundF(constraint.RotationOffset.x, 4))
                    .Set("y", RoundF(constraint.RotationOffset.y, 4))
                    .Set("z", RoundF(constraint.RotationOffset.z, 4)))
               .Set("target_path", TransformPath(root.transform, target))
               .Set("source_path", TransformPath(root.transform, source))
               .Set("up_object_path", up == null ? "" : TransformPath(root.transform, up))
               .Set("why", helper.why ?? "");
            return true;
        }

        private static JsonObj AimVecJson(double[] v)
        {
            return new JsonObj()
                .Set("x", RoundF((float)v[0], 6))
                .Set("y", RoundF((float)v[1], 6))
                .Set("z", RoundF((float)v[2], 6));
        }

        // ---- aim-axes:begin (pure; compiled VERBATIM by tests/csharp/twist_helpers) ----
        //: The minimum |UpAxis before normalising| as a fraction of the up
        //: object's distance: below it the up object sits (nearly) on the
        //: aim line and the roll it defines is noise.
        internal const double AimUpMinPerpFraction = 0.2;

        //: pure. v rotated by the INVERSE of the unit quaternion q (x,y,z,w).
        internal static double[] AimInvRotate(double[] q, double[] v)
        {
            double x = -q[0], y = -q[1], z = -q[2], w = q[3];
            // t = 2 cross(q.xyz, v); v' = v + w t + cross(q.xyz, t)
            double tx = 2.0 * (y * v[2] - z * v[1]);
            double ty = 2.0 * (z * v[0] - x * v[2]);
            double tz = 2.0 * (x * v[1] - y * v[0]);
            return new double[] {
                v[0] + w * tx + (y * tz - z * ty),
                v[1] + w * ty + (z * tx - x * tz),
                v[2] + w * tz + (x * ty - y * tx) };
        }

        //: pure. The helper-LOCAL aim and up axes on the rest pose (null on
        //: success), or the reason they cannot be computed. Positions are
        //: world; the rotation is the helper's world rotation x,y,z,w.
        internal static string AimAxesAtRest(double[] helperPos, double[] helperRot,
                                             double[] sourcePos, double[] upPos,
                                             out double[] aimLocal, out double[] upLocal)
        {
            aimLocal = null;
            upLocal = null;
            var qn = Math.Sqrt(helperRot[0] * helperRot[0] + helperRot[1] * helperRot[1]
                               + helperRot[2] * helperRot[2] + helperRot[3] * helperRot[3]);
            if (!(qn > 1e-9)) return "the helper's rest rotation is not a rotation";
            var q = new double[] { helperRot[0] / qn, helperRot[1] / qn,
                                   helperRot[2] / qn, helperRot[3] / qn };
            var a = AimInvRotate(q, new double[] { sourcePos[0] - helperPos[0],
                sourcePos[1] - helperPos[1], sourcePos[2] - helperPos[2] });
            var an = Math.Sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
            if (!(an > 1e-6))
                return "degenerate aim: the source sits on the helper at rest (distance "
                       + an.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + ")";
            a = new double[] { a[0] / an, a[1] / an, a[2] / an };
            var u = AimInvRotate(q, new double[] { upPos[0] - helperPos[0],
                upPos[1] - helperPos[1], upPos[2] - helperPos[2] });
            var un = Math.Sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
            var d = u[0] * a[0] + u[1] * a[1] + u[2] * a[2];
            var p = new double[] { u[0] - d * a[0], u[1] - d * a[1], u[2] - d * a[2] };
            var pn = Math.Sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
            if (!(un > 1e-6) || !(pn >= AimUpMinPerpFraction * un))
                return "degenerate up: the up_object is "
                       + pn.ToString("R", System.Globalization.CultureInfo.InvariantCulture)
                       + " off the aim line at a distance of "
                       + un.ToString("R", System.Globalization.CultureInfo.InvariantCulture)
                       + ", under " + AimUpMinPerpFraction.ToString(System.Globalization.CultureInfo.InvariantCulture)
                       + " of it";
            aimLocal = a;
            upLocal = new double[] { p[0] / pn, p[1] / pn, p[2] / pn };
            return null;
        }
        // ---- aim-axes:end ----
    }
}
