"""The v2 HEAD STAGE — spec-selected character heads in `build_v2()`.

AF-R9, lane `k-headstage`. Blocker 2 of the three K-ASSEMBLE named.

`schema/avatar-spec-0.2.0.schema.json` grew an optional `head` object
(blocker 1, applied by the Lead) and NOTHING CONSUMED IT. This module
is the consumer: it turns `spec["head"]` into a welded head+body
avatar through the `head_presets` registry and the pre-existing
`beeruz_assembly.build_beeruz_avatar(head_module=...)` door.

WHY THIS IS A MODULE AND NOT FIVE LINES IN `blender_scripts/entry.py`
--------------------------------------------------------------------
Two things K-ASSEMBLE could not see without building the weighted
avatar, both measured in `docs/r9/KAIRO-HEAD-STAGE.md`:

1. **The armature has to change too.** `build_v2()` builds the
   armature from `skeleton2.compute_layout_v2(spec["body"])`, but a
   welded avatar's weights are generated against
   `skeleton_fit.fit_skeleton()` of the MORPHED body. Those two
   armatures disagree by 770.9 mm at `Middle3.L`. Binding the welded
   mesh to the spec-derived armature would not crash — it would
   silently ship a catastrophically mis-rigged avatar. So the head
   branch cannot sit *between* `armature` and `body`; the avatar must
   exist BEFORE the armature is built.

2. **`spec["body"]` does not drive a welded mesh at all.**
   `build_beeruz_avatar()` morphs the canonical `lb1-r9-body` by a
   26-field `body_presets` vector. The 0.2.0 `body` object is a
   different, smaller space (8 scalars + `build` + `figure`) and there
   is no translator between them. A spec that carries both a `body`
   block and a `head` module is making two claims the builder cannot
   jointly satisfy.

This module therefore REFUSES rather than guesses, and names every
unreconciled claim. A silently mis-rigged avatar that reports PASS is
exactly the false green the worker protocol forbids.

HOST-TESTABLE BY CONSTRUCTION
-----------------------------
Nothing here imports bpy at module level. `head_request`,
`reconcile_spec_with_avatar`, `head_stage_preflight` and
`head_stage_report` are pure; only `build_head_stage_object` touches
Blender, and it delegates to `assemble.build_welded_avatar_object`.
"""

from __future__ import annotations

from builder import BuilderError
from builder.v2 import assemble, beeruz_assembly, body_presets, head_presets
from builder.v2.skeleton2 import (
    BONE_NAMES_V2,
    BONE_PARENTS_V2,
    UNWEIGHTED_BONES_M1A,
)

HEAD_STAGE_VERSION = "k-headstage-1.0.0"

#: How close the mesh's own top must land to `spec.body.height_m`
#: before the declared height counts as honoured. Same tolerance
#: `inspect2` applies to the generic body, deliberately: a head stage
#: must not be graded more leniently than the path it parallels.
HEIGHT_TOLERANCE_M = 1e-4


class HeadStageError(BuilderError):
    """A refusal: a claim the spec makes that a welded avatar cannot
    honour. Never a value to substitute."""


# ---------------------------------------------------------------------------
# 1. Reading the selection out of the spec
# ---------------------------------------------------------------------------

def head_request(spec: dict):
    """`spec["head"]` -> a validated selection, or None.

    None means the generic humanoid path, and is the ONLY thing this
    module may say about a spec that carries no `head` key: every
    0.2.0 spec in the repo today is in that state and must keep
    building byte-for-byte as it does now.

    An unregistered module or an unknown rung is a REFUSAL here, at
    build time, with the same message `head_presets` would give — the
    schema enum and the registry are two lists that can drift, and the
    registry is the one that decides whether a build can happen.
    """
    block = spec.get("head")
    if block is None:
        return None
    if not isinstance(block, dict) or "module" not in block:
        raise HeadStageError(
            f"spec['head'] must be an object carrying 'module'; got "
            f"{block!r}")
    name = block["module"]
    rung = block.get("crown_rung")
    # Both of these raise HeadModuleError on an unknown name/rung.
    head_presets.resolve_head_module(name)
    params = head_presets.resolve_head_params(name, rung)
    return {
        "head_stage_version": HEAD_STAGE_VERSION,
        "module": name,
        "crown_rung": rung,
        "params": params,
        "selection": head_presets.head_selection(name, rung),
        "selection_digest": head_presets.selection_digest(name, rung),
    }


def build_head_avatar(request: dict) -> dict:
    """Build the welded head+body avatar for a validated request.

    Pure math — no bpy. This is the pre-existing injection point and
    not a new pipeline: `build_beeruz_avatar` has accepted an injected
    head module since LB-2R2; the registry supplies the NAME -> MODULE
    half. WITH WEIGHTS, because a measurement build must never reach a
    package.
    """
    return beeruz_assembly.build_beeruz_avatar(
        head_module=head_presets.resolve_head_module(request["module"]),
        head_params=request["params"],
        with_weights=True)


# ---------------------------------------------------------------------------
# 2. The refusal gate — every claim the spec and the mesh must agree on
# ---------------------------------------------------------------------------

def _check(checks, name, ok, expected, actual, detail=None):
    entry = {"name": name, "ok": bool(ok), "expected": expected,
             "actual": actual}
    if detail:
        entry["detail"] = detail
    checks.append(entry)


def reconcile_spec_with_avatar(spec: dict, avatar: dict) -> list:
    """Every claim that must hold before a welded avatar may be built,
    each carrying the value that proves it.

    Pure. Same shape as `head_presets.validate_head_registry()` and
    `inspect2`'s check list, so a failure reads the same way wherever
    it surfaces.
    """
    checks: list = []
    body = spec["body"]
    verts = avatar["verts"]
    zs = [v[2] for v in verts]
    top, bottom = max(zs), min(zs)

    # --- the weld itself: what K-ASSEMBLE proved, re-proved per build
    weld = beeruz_assembly.weld_report(avatar)
    _check(checks, "weld_ring_is_shared_not_stitched",
           weld["duplicated_vertices"] == 0
           and weld["worst_ring_delta_m"] == 0.0,
           {"duplicated_vertices": 0, "worst_ring_delta_m": 0.0},
           {"duplicated_vertices": weld["duplicated_vertices"],
            "worst_ring_delta_m": weld["worst_ring_delta_m"]})
    _check(checks, "weld_ring_width_is_the_frozen_54",
           weld["ring_vertex_count"] == 54
           and len(avatar["weld_k_to_j"]) == 54,
           54, weld["ring_vertex_count"])

    # --- the head actually arrived
    head_verts = assemble.welded_head_vertex_count(avatar["regions"])
    _check(checks, "head_module_contributed_geometry", head_verts > 1000,
           "> 1000", head_verts)

    # --- weights: complete, bounded, and on the frozen core
    weights = avatar.get("weights")
    _check(checks, "avatar_is_weighted", weights is not None,
           "weights present",
           "present" if weights is not None else "MISSING",
           "a with_weights=False avatar is a measurement build and "
           "must never reach a package")
    if weights is not None:
        used = {bone for entry in weights for bone in entry}
        _check(checks, "one_weight_entry_per_vertex",
               len(weights) == len(verts), len(verts), len(weights))
        _check(checks, "weights_only_on_the_frozen_core",
               not (used - set(BONE_NAMES_V2)), [],
               sorted(used - set(BONE_NAMES_V2)))
        over = sum(1 for e in weights
                   if len(e) > beeruz_assembly.MAX_INFLUENCES)
        _check(checks, "weights_within_max_influences", over == 0, 0, over)
        bad = sum(1 for e in weights
                  if abs(sum(e.values()) - 1.0) > 1e-4)
        _check(checks, "weights_normalized", bad == 0, 0, bad)

    # --- the armature the weights actually belong to
    layout = avatar.get("skeleton_layout")
    _check(checks, "avatar_carries_its_own_fitted_skeleton",
           layout is not None, "skeleton_layout present",
           "present" if layout else "MISSING")
    if layout is not None:
        bones = layout["bones"]
        _check(checks, "fitted_skeleton_covers_the_48_bone_core",
               sorted(bones) == sorted(BONE_NAMES_V2),
               len(BONE_NAMES_V2), len(bones),
               "54 is the MESH weld ring; the bone core is 48")
        wrong = {b: [bones[b].get("parent"), BONE_PARENTS_V2[b]]
                 for b in BONE_NAMES_V2 if b in bones
                 and bones[b].get("parent") != BONE_PARENTS_V2[b]}
        _check(checks, "fitted_skeleton_matches_the_frozen_hierarchy",
               not wrong, {}, wrong)

    # --- the soles still touch the floor
    _check(checks, "soles_on_ground_plane", abs(bottom) <= HEIGHT_TOLERANCE_M,
           0.0, round(bottom, 6))

    # --- THE TWO CLAIMS A WELDED AVATAR CANNOT HONOUR TODAY ---------
    #
    # These are not defects in this module. They are two real product
    # questions the repo has never answered, surfaced here because a
    # build is the first thing that ever had to answer them.

    _check(checks, "spec_body_vector_drives_the_mesh",
           False,
           "spec['body'] drives the built geometry",
           f"IGNORED — the welded mesh is canonical lb1-r9-body morphed "
           f"by body_presets.{body_presets.APPROVED_BODY!r}",
           "the 0.2.0 body object (height_m, shoulder_width, chest, "
           "waist, hip_width, arm_length, leg_length, head_scale, "
           "build, figure) and the 26-field body_presets morph vector "
           "are different spaces with NO translator. "
           "body_morphology.resolve_stature() bridges HEIGHT alone and "
           "raises rather than clamping when a target is unreachable. "
           "Until the Lead decides which space owns a head-module "
           "spec's body, a welded build honours neither claim fully")

    _check(checks, "declared_height_is_honoured",
           abs(top - body["height_m"]) <= HEIGHT_TOLERANCE_M,
           body["height_m"], round(top, 6),
           f"delta {round((top - body['height_m']) * 1000, 3)} mm. "
           f"NOTE: the mesh's top vertex is the CROWN TIP, not the "
           f"skull, so this number MOVES WITH THE UNDECIDED RUNG "
           f"(18.59 mm across K-CROWN-A..E). A height_m that satisfies "
           f"one rung fails the other four, so pinning it would answer "
           f"GD-K-4 through the back door")

    return checks


def head_stage_preflight(spec: dict, avatar: dict) -> dict:
    """READY or REFUSED, with the itemised reason for each.

    Missing or ambiguous evidence stays REFUSED. A head stage that
    shipped a mis-rigged avatar with a green report would be worse
    than one that does not build.
    """
    checks = reconcile_spec_with_avatar(spec, avatar)
    failed = [c for c in checks if not c["ok"]]
    return {
        "head_stage_version": HEAD_STAGE_VERSION,
        "status": "READY" if not failed else "REFUSED",
        "checks": checks,
        "unreconciled": [c["name"] for c in failed],
    }


def head_stage_layout(spec: dict, avatar: dict) -> dict:
    """The armature layout the welded mesh must be bound to.

    NOT `skeleton2.compute_layout_v2(spec["body"])`: the welded mesh's
    weights were generated against `skeleton_fit.fit_skeleton()` of
    the morphed body, and the two disagree by 770.9 mm at `Middle3.L`.
    The armature that the weights belong to is the only correct one.

    Refuses on any unreconciled claim, so a mis-rigged avatar can
    never be instantiated by accident.
    """
    verdict = head_stage_preflight(spec, avatar)
    if verdict["status"] != "READY":
        failed = [c for c in verdict["checks"] if not c["ok"]]
        raise HeadStageError(
            "the head stage refuses this spec; "
            f"{len(failed)} unreconciled claim(s): "
            + "; ".join(f"{c['name']}: expected {c['expected']!r}, "
                        f"got {c['actual']!r}"
                        + (f" ({c['detail']})" if c.get("detail") else "")
                        for c in failed))
    return avatar["skeleton_layout"]


# ---------------------------------------------------------------------------
# 3. The bpy half
# ---------------------------------------------------------------------------

def build_head_stage_object(spec: dict, avatar: dict, armature_obj,
                            materials_by_name: dict):
    """Instantiate the welded avatar. Thin: `assemble` owns the shell.

    NOT EXECUTED BY THIS LANE — no Blender lease. `assemble
    .build_welded_avatar_object()` has still never run inside Blender
    (K-ASSEMBLE wrote it without a lease either), so treat the bpy
    half of this path as UNVERIFIED.
    """
    return assemble.build_welded_avatar_object(
        spec, avatar, armature_obj, materials_by_name)


# ---------------------------------------------------------------------------
# 4. What the report must carry
# ---------------------------------------------------------------------------

def head_stage_report(spec: dict, avatar: dict, request: dict) -> dict:
    """The evidence block a welded build's report.json must carry.

    `crown_decision_decided` is reported deliberately and must never
    be dropped: a report that shows a rendered crown while omitting
    that GD-K-4 is open is a report that can turn a picture into an
    approval.
    """
    selection = request["selection"]
    zs = [v[2] for v in avatar["verts"]]
    skull_top = max(
        z for (_x, _y, z), region in zip(avatar["verts"], avatar["regions"])
        if region != "crown_growth")
    return {
        "head_stage_version": HEAD_STAGE_VERSION,
        "head_module": request["module"],
        "crown_rung": request["crown_rung"],
        "selection_digest": request["selection_digest"],
        "crown_decision": selection["crown_decision"],
        "crown_decision_decided": selection["crown_decision_decided"],
        "registry_version": selection["registry_version"],
        "assembly_version": avatar["version"],
        "head_version": avatar["head"]["version"],
        "mesh_hash": beeruz_assembly.mesh_hash(avatar),
        "counts": dict(avatar["counts"]),
        "weld": beeruz_assembly.weld_report(avatar),
        "region_summary": beeruz_assembly.region_summary(avatar),
        "head_vertex_count":
            assemble.welded_head_vertex_count(avatar["regions"]),
        "mesh_top_m": round(max(zs), 6),
        "skull_top_m": round(skull_top, 6),
        "crown_above_skull_mm": round((max(zs) - skull_top) * 1000, 3),
        "declared_height_m": spec["body"]["height_m"],
        "finger_bones_weighted": sorted(
            {b for entry in avatar.get("weights", []) for b in entry}
            & set(UNWEIGHTED_BONES_M1A)),
        "preflight": head_stage_preflight(spec, avatar),
    }
