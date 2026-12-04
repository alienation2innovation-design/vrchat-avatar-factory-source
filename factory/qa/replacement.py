"""The Replacement Contract: what a stage removes, and what remains visible.

THE DEFECT THIS EXISTS FOR. Lord Z's wrist cuff was rebuilt as a clean
separate object, refitted onto the body and re-textured -- and the OLD
CUFF, fused into `Beeruz_Body`, was never removed. The refit pushed the
new cuff outward until it ENCLOSED the old one and recorded that as a
virtue: `vertices_written_to_body: 0`. Two complete cuff bands per
forearm reached a visual review, each with its own rims and ornament,
under a report that said `one_body_one_cuff_per_side: true` -- because
that check counted OBJECTS NAMED `ArmCuff` (two) and full-figure meshes
(one). A name census cannot see a fused instance, and a collision check
cannot see a nested one.

Three operation classes exist in the pipeline and only one removes
anything:

    REPLACE   old faces deleted from the receiving object
    RESHAPE   old faces survive, re-formed, `faces_deleted: 0` asserted
    ADD       nothing removed

RESHAPE is the subtler half of the same bug: re-forming garment faces
into "skin" leaves the garment's TEXELS on them, so a reshaped band still
reads as a cuff. On foundation B, 244,095 of the wrist band's 427,199
texels are garment-class. For this contract RESHAPE is not a third
category -- it is an ADD that claims to be a REPLACE, and it is judged as
ADD until the old feature is measurably absent.

PURE PYTHON, NO `bpy`. A Blender instrument measures
(`blender_scripts/qa/feature_layer_census.py`); this module judges. That
split is what lets the regression fixtures be synthetic records rather
than a headless render, and it is why the rejected candidate and a
one-line invented control can be tested by the same function.

THE TEN RULES ARE GARY'S, IN HIS ORDER. `contract_refusals` returns one
string per violated rule and `[]` for a clean declaration; the gates in
`factory/qa/replacementgates.py` are thin wrappers over the same
predicates so that a gate and this function can never disagree.
"""
from __future__ import annotations

#: The only two operations a stage may declare.
OPERATIONS = ("ADD", "REPLACE")

#: The evidence that is allowed to answer "how many of this feature are
#: visible". Anything else -- above all a census of object names -- is
#: refused by rule 7, because the duplicated cuff passed exactly such a
#: census.
UNIQUENESS_EVIDENCE = "feature_layer_census"

#: What a REPLACE stage's preservation may cover.
PRESERVATION_SCOPE = "outside_the_mask"

#: A feature region on a limb is an annulus: one connected component
#: with exactly two boundary loops. A mask that is neither is confetti,
#: and confetti is what colour-mask face selection produced every time
#: it was tried on this forearm (31-35 components, 13-14 single-face
#: islands).
MASK_COMPONENTS = 1
MASK_BOUNDARY_LOOPS = 2


def _sides(block):
    if not isinstance(block, dict):
        return {}
    return {k: v for k, v in block.items() if isinstance(v, dict)}


def declared_operation(declaration):
    """The stage's declared operation, or None if it did not declare one.

    `None` is not ADD. A stage that says nothing is refused by rule 1
    rather than defaulting to the weaker of the two, because every one of
    the scripts that produced a duplicate would have defaulted to ADD and
    passed.
    """
    op = (declaration or {}).get("operation")
    return op if op in OPERATIONS else None


def mask_is_exact(mask_side):
    """Is one side's ownership mask an EXACT face set?

    A count is not a mask. The mask has to name the faces by digest, be
    one connected component, and close with exactly two boundary loops,
    or a later stage cannot delete it and prove it deleted the same thing
    that was measured.
    """
    if not isinstance(mask_side, dict):
        return False
    faces = mask_side.get("faces")
    if not isinstance(faces, int) or faces <= 0:
        return False
    if not mask_side.get("face_index_sha256"):
        return False
    if mask_side.get("components") != MASK_COMPONENTS:
        return False
    if mask_side.get("boundary_loops") != MASK_BOUNDARY_LOOPS:
        return False
    return True


def instances_of(census, feature, side):
    """The visible instances the census attributes, as a list of dicts."""
    feat = ((census or {}).get("features") or {}).get(feature) or {}
    ent = feat.get(side) or {}
    rows = ent.get("instances")
    return list(rows) if isinstance(rows, list) else []


def visible_instance_count(census, feature, side):
    """How many instances the census MEASURED, not how many were claimed.

    Read from the instance list rather than from a summary integer, so a
    report cannot carry a flattering count beside its own contradicting
    detail.
    """
    ent = (((census or {}).get("features") or {}).get(feature)
           or {}).get(side)
    if not isinstance(ent, dict):
        return None
    rows = instances_of(census, feature, side)
    if rows:
        return len(rows)
    count = ent.get("visible_instances")
    return count if isinstance(count, int) else None


def fused_instances(census, feature, side, receiving_object):
    """Instances that are part of the receiving object itself.

    Rule 6. A feature fused into `Beeruz_Body` is an instance. It has no
    object of its own to be counted by name, which is exactly why the
    name census could not see it.
    """
    return [row for row in instances_of(census, feature, side)
            if row.get("owner") == receiving_object]


def stacked_samples(census, feature, side):
    """Samples where two or more layers of the feature were crossed."""
    ent = (((census or {}).get("features") or {}).get(feature)
           or {}).get(side)
    if not isinstance(ent, dict):
        return None
    n = ent.get("stacked_samples")
    return n if isinstance(n, int) else None


def contract_refusals(declaration, census, *, target=None):
    """Every Replacement Contract rule this declaration violates.

    Returns a list of refusal strings in Gary's rule order, or `[]`. An
    empty list is a PASS of this contract and of nothing else.

    `target` is the approved visual target's sha256 when the caller knows
    it; rule 9 then checks the declaration names that exact target rather
    than merely naming something.
    """
    declaration = declaration or {}
    out = []
    feature = declaration.get("feature")
    receiving = declaration.get("receiving_object")
    op = declared_operation(declaration)

    # -- 1. every stage declares ADD or REPLACE ------------------------
    if op is None:
        out.append(
            "rule 1: the stage declares no operation; `operation` must be "
            "exactly ADD or REPLACE and an absent declaration is not ADD")

    # the sides the census actually measured; if it measured none, the
    # rules below have nothing to read and say so rather than passing
    feat_block = ((census or {}).get("features") or {}).get(feature) or {}
    sides = sorted(_sides(feat_block))
    if not sides:
        out.append(
            "rule 5: no feature layer census was measured for %r, so the "
            "visible instance count is UNMEASURED, which is not one"
            % (feature,))

    mask = declaration.get("ownership_mask") or {}

    if op == "REPLACE":
        # -- 2. REPLACE requires an exact old-face ownership mask ------
        if not mask:
            out.append(
                "rule 2: REPLACE carries no ownership_mask; a stage that "
                "cannot name the faces it removes cannot prove it removed "
                "them")
        else:
            for side in sorted(_sides(mask)) or sides:
                if not mask_is_exact(mask.get(side)):
                    out.append(
                        "rule 2: %s ownership mask is not exact -- it needs "
                        "a positive face count, a face-index digest, %d "
                        "connected component and exactly %d boundary loops"
                        % (side, MASK_COMPONENTS, MASK_BOUNDARY_LOOPS))

        # -- 3. preservation applies only outside that mask ------------
        scope = declaration.get("preservation_scope")
        if scope != PRESERVATION_SCOPE:
            out.append(
                "rule 3: preservation_scope is %r; a REPLACE stage may "
                "preserve only %r" % (scope, PRESERVATION_SCOPE))
        inside = declaration.get("preserved_inside_mask")
        if not isinstance(inside, int):
            out.append(
                "rule 3: preserved_inside_mask is not a count, so whether "
                "anything survived inside the mask is UNMEASURED")
        elif inside > 0:
            out.append(
                "rule 3: %d elements were preserved INSIDE the ownership "
                "mask; that is the old feature surviving its own "
                "replacement" % inside)

        # -- 4. the old visible feature must be absent afterward -------
        for side in sides:
            left = fused_instances(census, feature, side, receiving)
            if left:
                out.append(
                    "rule 4: %s still carries the old %s fused into %s "
                    "after a REPLACE (%d instance(s))"
                    % (side, feature, receiving, len(left)))

    # -- 5. exactly one visible instance may remain --------------------
    for side in sides:
        n = visible_instance_count(census, feature, side)
        if n is None:
            out.append(
                "rule 5: %s visible instance count is UNMEASURED" % side)
        elif n != 1:
            out.append(
                "rule 5: %s shows %d visible instances of %s; exactly one "
                "may remain" % (side, n, feature))

    # -- 6. a fused feature counts as an instance ----------------------
    if not (census or {}).get("counts_fused_as_an_instance"):
        out.append(
            "rule 6: the census does not declare that it counts a fused "
            "feature as an instance, so a cuff living inside "
            "Beeruz_Body would not appear in its count at all")
    for side in sides:
        fused = fused_instances(census, feature, side, receiving)
        separate = [r for r in instances_of(census, feature, side)
                    if r.get("owner") != receiving]
        if fused and separate:
            out.append(
                "rule 6: %s carries %s both fused into %s and as %d "
                "separate object(s); the fused one is an instance"
                % (side, feature, receiving,
                   len({r.get("owner") for r in separate})))

    # -- 7. object names are not proof of uniqueness -------------------
    evidence = declaration.get("uniqueness_evidence")
    if evidence != UNIQUENESS_EVIDENCE:
        out.append(
            "rule 7: uniqueness_evidence is %r; only %r may answer how "
            "many instances are visible, because a name census reported "
            "one_body_one_cuff_per_side on a candidate with two"
            % (evidence, UNIQUENESS_EVIDENCE))

    # -- 8. nested or stacked surfaces, even collision-free ------------
    for side in sides:
        n = stacked_samples(census, feature, side)
        if n is None:
            out.append(
                "rule 8: %s stacked_samples is UNMEASURED" % side)
        elif n > 0:
            out.append(
                "rule 8: %s has %d samples crossing two or more layers of "
                "%s; stacked surfaces are refused even at zero collisions"
                % (side, n, feature))

    # -- 9. compared with the approved target, not the last candidate --
    compared = declaration.get("compared_with")
    approved = declaration.get("approved_target") or {}
    if compared != "approved_target":
        out.append(
            "rule 9: renders were compared with %r; the comparison must be "
            "against the approved visual target" % (compared,))
    if not approved.get("sha256"):
        out.append(
            "rule 9: no approved_target sha256 is named, so what the "
            "candidate was compared against is unverifiable")
    elif target and approved.get("sha256") != target:
        out.append(
            "rule 9: approved_target sha256 %s is not the bound target %s"
            % (approved.get("sha256")[:12], target[:12]))

    # -- 10. a numeric PASS cannot override a visible duplicate --------
    visible_duplicate = any(
        r.startswith(("rule 4:", "rule 5:", "rule 6:", "rule 8:"))
        for r in out)
    if visible_duplicate and declaration.get("numeric_verdict") == "PASS":
        out.append(
            "rule 10: the stage reports numeric_verdict PASS beside a "
            "visibly duplicated feature; the numeric verdict does not "
            "override it and asserting it is itself the refusal")

    return out


# --------------------------------------------------------------------
# Controls. A refusal list that is never empty proves nothing, so the
# positive control is part of the module rather than only of the tests.
# --------------------------------------------------------------------

def positive_control():
    """A synthetic SINGLE-CUFF candidate that must pass.

    Invented, not measured -- that is the point. It is the shape a
    correct REPLACE produces: the old fused cuff named by an exact mask,
    absent afterward, one separate cuff object per side, no stacked
    samples, and the approved target named by hash.
    """
    target = ("7f6fdab0ffaedf699669b6374038921f8cf9ebba954c046af0d5cf941"
              "ec03d1f")
    declaration = {
        "stage": "SYNTHETIC single-cuff control",
        "entrypoint": "none -- this record is invented",
        "operation": "REPLACE",
        "feature": "arm_cuff",
        "receiving_object": "Beeruz_Body",
        "ownership_mask": {
            "Left": {"faces": 1463, "face_index_sha256": "a" * 64,
                     "components": 1, "boundary_loops": 2},
            "Right": {"faces": 1437, "face_index_sha256": "b" * 64,
                      "components": 1, "boundary_loops": 2}},
        "preservation_scope": PRESERVATION_SCOPE,
        "preserved_inside_mask": 0,
        "uniqueness_evidence": UNIQUENESS_EVIDENCE,
        "compared_with": "approved_target",
        "approved_target": {
            "blend": "lord-beeruz-0.1.0-meshy-master.blend",
            "sha256": target},
        "numeric_verdict": "PASS",
    }
    census = {
        "schema": "af-feature-layer-census/1",
        "counts_fused_as_an_instance": True,
        "features": {
            "arm_cuff": {
                side: {"samples": 1152, "stacked_samples": 0,
                       "visible_instances": 1,
                       "instances": [
                           {"owner": "Beeruz_ArmCuff_%s" % side,
                            "fused": False, "samples": 1152}]}
                for side in ("Left", "Right")}},
    }
    return declaration, census, target
