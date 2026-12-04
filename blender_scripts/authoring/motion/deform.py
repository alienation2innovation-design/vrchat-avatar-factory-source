"""What the mesh does when the rig moves, measured from the contract.

`hand_sweep` poses digits and `arm_sweep` poses chains; neither of
them looks at a single vertex. This is the pass that does, and it is
the difference between a sweep that records where a bone went and one
that records what the wearer sees.

WHY IT IS NOT `c4_hand_pose_probe`. That probe already computes most
of this arithmetic and it is imported from nowhere, because it takes
its digits from `lb_correct.common.DIGITS` -- a four-name tuple with a
comment saying no correction adds a fifth. Right about Lord Zyvrax,
useless about the next avatar. The maths below is the same maths; what
changed is that every anatomical question -- which digits exist, which
bones belong to them, which bone is the palm, which side is which --
is asked of the ANATOMY CONTRACT.

THE SPIKE MEASUREMENT IS THE ONE WORTH READING TWICE.

`no_spike_edge` measures a stray vertex AT REST, and it caught v19908
and v462 only after `c1_tpose` changed the rest pose. Before that the
master was A-posed, the mesh was modelled in that pose, and the two
vertices weighted 1.000 to a stranger bone sat exactly where they were
drawn. Nothing deformed, so nothing was visible.

So a rest-pose measurement is a measurement of one pose, and the gate
`posed_deformation_spike` exists to ask the same question in every
pose of the sweep. It is measured as NEIGHBOURHOOD DEVIATION GROWTH:

    deviation(v)  = | P(v) - centroid(P(neighbours of v)) |
    spike(v)      = deviation_posed(v) - deviation_rest(v)

The subtraction is what makes it usable. A fingertip on a rounded
surface sits some distance from its neighbours' centroid at rest and
should sit about the same distance from it in every pose; a knuckle on
a tight curl legitimately sits further. What no correct vertex does is
GROW that distance by tens of millimetres, and a vertex carried away
by a bone its neighbours do not share does exactly that. Measuring the
absolute deviation instead would score the shape of the hand; measuring
its growth scores the skinning.

WHAT THE SPIKE MEASUREMENT DOES NOT SEE, and what filled the gap.
`self_intersections` used to be left absent here with a note saying an
honest one needs a BVH pass per pose per digit. That note was correct
and it was also the hole a promoted build went through: at the pinch
pose the four digits collapsed into one another, a hole opened
mid-hand, and every gate passed, because O1-O5 measure BONE geometry
and the mesh gates measure WEIGHTS and TOPOLOGY INVARIANTS. A vertex
can sit exactly where its neighbours expect while the sheet it belongs
to is inside the next finger.

So the BVH pass exists now. `integrity_facts` builds
`mathutils.bvhtree.BVHTree` over the POSED hand triangles and asks it
to overlap itself; the decision about whether a candidate pair
actually crosses is made in `factory.motion.topology`, where a unit
test can construct the exact pair with no Blender in the room. Two
more facts come with it and are REPORTED rather than gated -- crease
growth, which is what a hole mid-hand is to a renderer that culls
backfaces, and the worst per-face area ratio, which is what a digit
reading as a stub is. A count of zero crossings is a limit the hand
contract already argued. A crease angle is not, and inventing one to
make a known-bad build fail would be tuning the measurement to the
verdict.
"""
from __future__ import annotations

try:                                              # pragma: no cover
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
except ImportError:                               # pragma: no cover
    bpy = None
    Vector = None
    BVHTree = None

from factory.motion import topology

#: A weight below this drives nothing an animator would see. The same
#: floor `hand_sweep` and `q10_hand_forensics` use, deliberately: three
#: thresholds for one question is three answers.
WEIGHT_FLOOR = 0.05

#: A face whose area is below this is degenerate. Square millimetres
#: divided by a million: a triangle smaller than a thousandth of a
#: square millimetre has no interior a renderer can shade.
DEGENERATE_AREA_M2 = 1e-9

#: How many worst rows to keep in a report. Enough to diagnose, few
#: enough that a sweep report stays readable.
WORST_ROWS = 12


def _skin_matrices(armature, mesh_obj) -> dict:
    """Per bone: the matrix taking a rest vertex to its posed place.

    Object space in, object space out, so no caller has to reason
    about the two objects' world transforms separately. Identical in
    form to `c4_hand_pose_probe._skin_matrices`; kept here because
    importing that module would import its hard-coded digit list too.
    """
    to_world = mesh_obj.matrix_world
    from_world = mesh_obj.matrix_world.inverted()
    arm_world = armature.matrix_world
    matrices = {}
    for pose_bone in armature.pose.bones:
        rest = pose_bone.bone.matrix_local
        matrices[pose_bone.name] = (
            from_world @ arm_world @ pose_bone.matrix
            @ rest.inverted() @ to_world)
    return matrices


def _influences(obj):
    """Per vertex: [(bone, weight)] normalised, dominant first, and
    the RAW sum before normalisation.

    The raw sum is kept because `min_normalised_weight_sum` is a real
    gate: a vertex whose weights sum to 0.6 is a vertex the exporter
    will normalise for you, and where it puts the missing 0.4 is not
    something the rig author decided.
    """
    names = {group.index: group.name for group in obj.vertex_groups}
    rows, sums = [], []
    for vertex in obj.data.vertices:
        pairs = []
        for element in vertex.groups:
            name = names.get(element.group)
            weight = float(element.weight)
            if name is None or weight <= 0.0:
                continue
            pairs.append((name, weight))
        total = sum(weight for _name, weight in pairs)
        sums.append(round(total, 6))
        if total > 0:
            pairs = [(name, weight / total) for name, weight in pairs]
        pairs.sort(key=lambda pair: -pair[1])
        rows.append(pairs)
    return rows, sums


def _blend(co, pairs, matrices):
    """Linear blend skinning: where this vertex actually goes."""
    if not pairs:
        return co.copy()
    out = Vector((0.0, 0.0, 0.0))
    used = 0.0
    for name, weight in pairs:
        matrix = matrices.get(name)
        if matrix is None:
            continue
        out += (matrix @ co) * weight
        used += weight
    if used <= 0.0:
        return co.copy()
    return out / used


def _aspect(a, b, c):
    """Longest edge over shortest altitude, and the area.

    A sliver is a triangle with a large ratio; `inf` is returned for a
    triangle with no area at all rather than a very large float, so
    "degenerate" and "very thin" stay distinguishable.
    """
    edges = [(b - a).length, (c - b).length, (a - c).length]
    longest = max(edges)
    area = ((b - a).cross(c - a)).length / 2.0
    if area <= 0.0:
        return float("inf"), 0.0
    shortest_altitude = 2.0 * area / longest
    if shortest_altitude <= 0.0:
        return float("inf"), area
    return longest / shortest_altitude, area


class HandSkin:
    """One body mesh, one armature, and the contract that names them.

    Built once per blend and reused for every pose, because the parts
    that do not change with the pose -- the influences, the digit
    label of each vertex, the edge neighbourhood, the rest geometry --
    are the expensive parts.
    """

    def __init__(self, anatomy, armature, mesh):
        self.anatomy = anatomy
        self.armature = armature
        self.mesh = mesh
        self.influences, self.weight_sums = _influences(mesh)
        self.bone_digit = self._bone_digit_map()
        self.bone_side = self._bone_side_map()
        self.labels = self._vertex_labels()
        self.hand_vertices = sorted(
            index for index, label in enumerate(self.labels)
            if label is not None)
        self.neighbours = self._neighbours()
        self.rest = [vertex.co.copy() for vertex in mesh.data.vertices]
        self.rest_deviation = self._deviation(self.rest)
        self.rest_edge_length = self._edge_lengths(self.rest)
        self.digit_axis = self._digit_axes()
        # THE INTEGRITY REGION, resolved once. Which faces belong to
        # the hand and who owns each vertex do not change with the
        # pose; only where the vertices are does.
        self.region_faces, self.region_owner = self._hand_region()
        self.region_triangles = topology.triangulate(self.region_faces)
        self.region_fraction = self._digit_fractions()

    # -- the contract, resolved into vertex labels --------------------
    def _bone_digit_map(self) -> dict:
        """bone name -> (side, digit). The PALM is deliberately
        absent: q10's finding, kept. A vertex dominated by the palm
        bone belongs to no digit, so it can never raise a cross-digit
        false positive."""
        out = {}
        for side in self.anatomy.sides:
            for digit in self.anatomy.digits_on(side):
                for joint in self.anatomy.joints(digit):
                    out[self.anatomy.bone(side, digit, joint)] = (
                        side, digit)
        return out

    def _bone_side_map(self) -> dict:
        """bone name -> side, for the digits AND the palms. Cross-hand
        weighting is a question about hands, not about digits: a
        vertex carrying the other hand's PALM bone is exactly as
        wrong as one carrying its fingertip."""
        out = {}
        for bone, (side, _digit) in self.bone_digit.items():
            out[bone] = side
        for side in self.anatomy.sides:
            out[self._palm_bone(side)] = side
        return out

    def _palm_bone(self, side: str) -> str:
        template = (self.anatomy.contract.data["hands"].get("palm_bone")
                    or "{side}Hand")
        return template.format(side=side)

    def _vertex_labels(self):
        """(side, digit) for every vertex whose DOMINANT bone is a
        digit bone; None for everything else, palm included."""
        return [self.bone_digit.get(pairs[0][0]) if pairs else None
                for pairs in self.influences]

    def _neighbours(self) -> dict:
        out = {}
        for edge in self.mesh.data.edges:
            a, b = edge.vertices
            out.setdefault(a, set()).add(b)
            out.setdefault(b, set()).add(a)
        return out

    def _digit_axes(self) -> dict:
        """(side, digit) -> (root point, unit direction along the
        digit), in mesh object space and at REST.

        This is what makes the webbing measurement SIGNED. A face
        bridging two digits behind their roots is a crotch; the same
        face up the fingers is a web, and only the sign along this
        axis tells them apart.
        """
        out = {}
        to_mesh = self.mesh.matrix_world.inverted()
        arm_world = self.armature.matrix_world
        for side in self.anatomy.sides:
            for digit in self.anatomy.digits_on(side):
                joints = self.anatomy.joints(digit)
                bones = self.armature.data.bones
                root = bones.get(self.anatomy.bone(side, digit,
                                                   joints[0]))
                tip = bones.get(self.anatomy.bone(side, digit,
                                                  joints[-1]))
                if root is None or tip is None:
                    continue
                start = to_mesh @ (arm_world @ Vector(root.head_local))
                end = to_mesh @ (arm_world @ Vector(tip.tail_local))
                direction = end - start
                length = direction.length
                if length <= 0.0:
                    continue
                out[(side, digit)] = (start, direction / length, length)
        return out

    # -- geometry, per pose -------------------------------------------
    def _deviation(self, points) -> dict:
        """How far each hand vertex sits from its neighbours' centroid."""
        out = {}
        for index in self.hand_vertices:
            near = self.neighbours.get(index)
            if not near:
                continue
            centroid = Vector((0.0, 0.0, 0.0))
            for other in near:
                centroid += points[other]
            centroid /= float(len(near))
            out[index] = (points[index] - centroid).length
        return out

    def _edge_lengths(self, points) -> dict:
        out = {}
        for edge in self.mesh.data.edges:
            a, b = edge.vertices
            if self.labels[a] is None and self.labels[b] is None:
                continue
            out[(a, b)] = (points[a] - points[b]).length
        return out

    def posed(self) -> list:
        """Every vertex, where linear blend skinning puts it NOW."""
        matrices = _skin_matrices(self.armature, self.mesh)
        return [_blend(self.rest[index], self.influences[index],
                       matrices)
                for index in range(len(self.rest))]

    # -- the facts a sample carries ------------------------------------
    def measure(self, points=None, at_rest=False,
                is_fist=False) -> dict:
        """The mesh facts for the pose the rig is in right now.

        Every key here is one a gate reads. A measurement that could
        not be taken is OMITTED rather than defaulted, so the gate
        reports UNMEASURED instead of passing on a zero nobody
        measured.

        TWO FACTS ARE POSE-SCOPED, and getting that wrong turns each
        of them into a number about a different question:

          * `distal_gap_mm` is a REST measurement. The gate asks
            whether the digits were modelled as separate geometry, and
            in a closed fist adjacent fingers touch BY DESIGN --
            measured across the sweep this rig reads 3.305mm against a
            5mm floor and every correctly modelled hand in the world
            fails with it. At rest it reads 6.283mm, which is the same
            number `c9_verify` records.

          * `worst_cross_digit_aspect` is a FIST measurement, and the
            gate that reads it is named for the fist. Taken across all
            eight gestures this rig reads 23.83; at the fist it is the
            10.39 the motion contract's own tolerance argument quotes.
            A certificate carrying the first number would not be
            answering the question the contract asked.

        Both are also emitted unscoped, under `posed_*` names, so the
        harder reading is on the record rather than discarded.
        """
        points = self.posed() if points is None else points
        facts = {}

        # -- the spike: neighbourhood deviation GROWTH ---------------
        deviation = self._deviation(points)
        worst_spike, worst_vertex = 0.0, None
        for index, value in deviation.items():
            growth = (value - self.rest_deviation.get(index, 0.0)) * 1000.0
            if growth > worst_spike:
                worst_spike, worst_vertex = growth, index
        facts["spike_mm"] = round(worst_spike, 5)
        if worst_vertex is not None:
            facts["spike_vertex"] = int(worst_vertex)

        # -- edge stretch --------------------------------------------
        worst_stretch = 0.0
        for (a, b), rest_length in self.rest_edge_length.items():
            if rest_length <= 0.0:
                continue
            worst_stretch = max(worst_stretch,
                                (points[a] - points[b]).length
                                / rest_length)
        if self.rest_edge_length:
            facts["worst_edge_stretch"] = round(worst_stretch, 5)

        # -- triangles: aspect, cross-digit faces, degenerates --------
        facts.update(self._triangle_facts(points, is_fist))

        # -- the surface passing through itself, folding, collapsing --
        facts.update(self.integrity_facts(points))

        # -- the gap between adjacent digits, ABOVE the crotch --------
        gap = self._distal_gap(points)
        if gap is not None:
            facts["posed_digit_gap_mm"] = round(gap * 1000.0, 5)
            if at_rest:
                facts["distal_gap_mm"] = round(gap * 1000.0, 5)
        return facts

    # -- the surface passing through itself ---------------------------
    def _hand_region(self):
        """The faces to measure integrity over, and who owns each
        vertex.

        WIDER THAN `hand_vertices` BY ONE BONE, deliberately. The palm
        is excluded from `labels` because q10 established that a palm
        vertex belongs to no digit and must never raise a cross-digit
        finding. That is right about WEIGHTS and wrong about SURFACE:
        a thumb driven across the palm penetrates the palm, and a
        region that stops at the finger roots cannot see it.

        So the region is every face touching a vertex dominated by a
        digit bone OR a palm bone, and the OWNER map stays digits-only
        -- which keeps `cross_digit_self_intersections` a statement
        about two digits and not about a digit and a palm.
        """
        dominant = [pairs[0][0] if pairs else None
                    for pairs in self.influences]
        region = {index for index, bone in enumerate(dominant)
                  if bone in self.bone_side}
        faces = []
        for polygon in self.mesh.data.polygons:
            indices = list(polygon.vertices)
            if any(index in region for index in indices):
                faces.append(indices)
        owner = {index: f"{label[0]}:{label[1]}"
                 for index, label in enumerate(self.labels)
                 if label is not None}
        return faces, owner

    def _digit_fractions(self) -> dict:
        """vertex -> how far up its own digit it sits, at REST.

        The same projection `_distal_gap` and `_bridge_fraction`
        already take, computed once so the integrity pass can apply
        `distal_gap`'s "above the crotch" cut without measuring the
        same fraction a third time. Rest, not posed, for the reason
        `_bridge_fraction` gives: how far up a finger a vertex sits is
        a property of the mesh, and posing cannot change which.
        """
        out = {}
        for index in self.hand_vertices:
            axis = self.digit_axis.get(self.labels[index])
            if axis is None:
                continue
            start, direction, length = axis
            if length <= 0.0:
                continue
            out[index] = ((self.rest[index] - start).dot(direction)
                          / length)
        return out

    def _bvh_pairs(self, points):
        """Candidate triangle pairs, from Blender's own BVH.

        `BVHTree.FromPolygons(...).overlap(self)` is the honest broad
        phase deform.py's own header said this fact needed. The
        DECISION about whether a candidate pair actually crosses, and
        by how deep, is not made here -- `topology.triangle_overlap`
        makes it, so the rule can be exercised against a hand-built
        pair with no Blender in the room.

        Returns None when mathutils is not importable, and the caller
        then falls back to the pure grid, which is correct and slow.
        """
        if BVHTree is None:                       # pragma: no cover
            return None
        polygons = [tri for tri, _face in self.region_triangles]
        if not polygons:
            return []
        tree = BVHTree.FromPolygons(
            [tuple(point) for point in points], polygons,
            all_triangles=True, epsilon=0.0)
        pairs = set()
        for a, b in tree.overlap(tree):
            if a == b:
                continue
            pairs.add((a, b) if a < b else (b, a))
        return sorted(pairs)

    def integrity_facts(self, points) -> dict:
        """Whether the POSED surface is still a surface.

        Three questions, and the rollback record describes all three:

          * does the skin pass through itself, and where -- the
            crossing counts, of which
            `distal_cross_digit_self_intersections` is the release
            rule and the total is a diagnostic;
          * did posing FOLD it back on itself -- the crease growth,
            which is what a hole mid-hand looks like to a renderer
            with backface culling;
          * did a region lose its volume -- the worst per-face area
            ratio, which is what a digit reading as a stub is.

        ONLY THE FIRST IS GATED, and only half of it. A count of zero
        crossings between two DIFFERENT digits above the crotch is a
        limit with an argument behind it -- the same argument
        `distal_gap` makes about the crotch. A crease angle, an area
        ratio and the total crossing count are not, and the measured
        reason is on the record: the repaired master makes 21
        crossings with itself at a full fist and the build that was
        rolled back makes 111, so a limit that refused the second
        would refuse the first. Picking a number between them to make
        one build fail would be tuning the measurement to the verdict.
        """
        pairs = self._bvh_pairs(points)
        facts = topology.analyse_self_intersections(
            self.region_faces, points, self.region_owner,
            candidate_pairs=pairs,
            vertex_fraction=self.region_fraction)
        facts["self_intersection_broad_phase"] = (
            "mathutils.bvhtree" if pairs is not None else "grid")
        facts.pop("self_intersection_examples", None)
        facts.update({
            key: value for key, value in
            topology.analyse_creases(self.region_faces, self.rest,
                                     points).items()
            if key in ("worst_crease_growth_deg", "creased_edges",
                       "interior_edges_measured")})
        facts.update({
            key: value for key, value in
            topology.analyse_area_collapse(self.region_faces,
                                           self.rest, points).items()
            if key in ("worst_face_area_ratio", "collapsed_faces")})
        return facts

    def _triangle_facts(self, points, is_fist=False) -> dict:
        mesh = self.mesh.data
        mesh.calc_loop_triangles()
        worst_cross_aspect = None
        worst_bridge = None
        degenerate = 0
        # THE DENOMINATOR AND THE COUNT of the webbing measurement.
        # `hand_triangles` is every triangle with at least one vertex
        # owned by a digit (`labels[i] is not None`); `bridge_faces` is
        # those of them whose vertices are owned by TWO OR MORE
        # different (side, digit) groups. Both are emitted on every
        # measurement, so a hand with no bridge at all reports a
        # counted ZERO over a stated number of triangles instead of
        # omitting the fact and leaving `no_webbing` UNMEASURED.
        hand_triangles = 0
        bridge_faces = 0
        for tri in mesh.loop_triangles:
            labels = [self.labels[index] for index in tri.vertices]
            if all(label is None for label in labels):
                continue
            hand_triangles += 1
            corners = [points[index] for index in tri.vertices]
            ratio, area = _aspect(*corners)
            if area <= DEGENERATE_AREA_M2:
                degenerate += 1
            digits = {label for label in labels if label is not None}
            if len(digits) < 2:
                continue
            bridge_faces += 1
            if ratio != float("inf"):
                worst_cross_aspect = (
                    ratio if worst_cross_aspect is None
                    else max(worst_cross_aspect, ratio))
            fraction = self._bridge_fraction(tri.vertices, digits)
            if fraction is not None:
                worst_bridge = (fraction if worst_bridge is None
                                else max(worst_bridge, fraction))
        facts = {"degenerate_faces": degenerate,
                 "bridge_faces": bridge_faces,
                 "bridge_triangles_measured": hand_triangles}
        if worst_cross_aspect is not None:
            facts["posed_worst_cross_digit_aspect"] = round(
                worst_cross_aspect, 5)
            if is_fist:
                facts["worst_cross_digit_aspect"] = round(
                    worst_cross_aspect, 5)
        if worst_bridge is not None:
            facts["bridge_signed_fraction"] = round(worst_bridge, 5)
        return facts

    def _bridge_fraction(self, indexes, digits):
        """How far UP the digits a bridging face sits, signed.

        Measured at REST, because it is a question about the topology
        the modeller built and not about the pose: a face either
        joins two fingers above their roots or it does not, and posing
        the hand cannot change which. Negative is behind the root --
        a crotch. Positive is up the finger -- a web.
        """
        best = None
        for key in digits:
            axis = self.digit_axis.get(key)
            if axis is None:
                continue
            start, direction, length = axis
            for index in indexes:
                along = (self.rest[index] - start).dot(direction)
                fraction = along / length if length else 0.0
                best = fraction if best is None else min(best, fraction)
        return best

    def _distal_gap(self, points):
        """Closest approach between two different digits, ABOVE the
        crotch.

        Measured through the crotch, where fingers meet by design,
        every hand ever modelled reads as welded -- so only vertices
        at a positive fraction along their own digit are considered.
        """
        buckets = {}
        for index in self.hand_vertices:
            key = self.labels[index]
            axis = self.digit_axis.get(key)
            if axis is None:
                continue
            start, direction, length = axis
            along = (self.rest[index] - start).dot(direction)
            if length <= 0.0 or along / length <= 0.0:
                continue
            buckets.setdefault(key, []).append(index)
        best = None
        keys = sorted(buckets)
        for i, left in enumerate(keys):
            for right in keys[i + 1:]:
                if left[0] != right[0]:
                    continue          # different hands: not a gap
                for a in buckets[left]:
                    for b in buckets[right]:
                        distance = (points[a] - points[b]).length
                        if best is None or distance < best:
                            best = distance
        return best

    # -- facts that do not depend on the pose --------------------------
    def static_facts(self) -> dict:
        """Weighting and topology: true of the rig, not of a pose.

        Sampled into every sweep sample so a gate reading them is
        satisfied by any sweep, and measured once because measuring
        them per pose would report the same number forty times.
        """
        facts = {}
        facts.update(self._weight_facts())
        facts.update(self._topology_facts())
        facts.update(self._stray_facts())
        return facts

    def _weight_facts(self) -> dict:
        worst_cross_digit, worst_cross_hand = 0.0, 0.0
        worst_digit_row, worst_hand_row = None, None
        minimum_sum = None
        for index in self.hand_vertices:
            own = self.labels[index]
            cross_digit, cross_hand = 0.0, 0.0
            for bone, weight in self.influences[index]:
                if weight < WEIGHT_FLOOR:
                    continue
                side = self.bone_side.get(bone)
                if side is None:
                    continue
                if side != own[0]:
                    cross_hand += weight
                    continue
                key = self.bone_digit.get(bone)
                if key is not None and key != own:
                    cross_digit += weight
            if cross_digit > worst_cross_digit:
                worst_cross_digit = cross_digit
                worst_digit_row = index
            if cross_hand > worst_cross_hand:
                worst_cross_hand = cross_hand
                worst_hand_row = index
            total = self.weight_sums[index]
            minimum_sum = (total if minimum_sum is None
                           else min(minimum_sum, total))
        facts = {"cross_digit_weight": round(worst_cross_digit, 5),
                 "cross_hand_weight": round(worst_cross_hand, 5)}
        if worst_digit_row is not None:
            facts["cross_digit_vertex"] = int(worst_digit_row)
        if worst_hand_row is not None:
            facts["cross_hand_vertex"] = int(worst_hand_row)
        if minimum_sum is not None:
            facts["normalised_weight_sum"] = round(minimum_sum, 5)
        return facts

    def _topology_facts(self) -> dict:
        """Non-manifold edges and bridges, over the hand region.

        NON-MANIFOLD MEANS MORE THAN TWO FACES ON ONE EDGE. A boundary
        edge -- one face -- is counted separately and is NOT a fault:
        a hand is part of an open shell here, and calling its border
        non-manifold would fail every correctly modelled avatar.

        `unexpected_bridges` compares this artefact's cross-digit
        faces against the reference master's. On the master itself the
        reference IS the artefact, so the count is zero by
        construction -- which is a true statement about a master and
        a weak one, and the report says which reference it used so
        nobody reads it as more than that.
        """
        mesh = self.mesh.data
        faces_per_edge = {}
        for polygon in mesh.polygons:
            keys = polygon.edge_keys
            for key in keys:
                a, b = key
                if self.labels[a] is None and self.labels[b] is None:
                    continue
                faces_per_edge[key] = faces_per_edge.get(key, 0) + 1
        non_manifold = sum(1 for count in faces_per_edge.values()
                           if count > 2)
        boundary = sum(1 for count in faces_per_edge.values()
                       if count == 1)
        return {"non_manifold_edges": non_manifold,
                "boundary_edges": boundary,
                "hand_edges_measured": len(faces_per_edge)}

    def _stray_facts(self) -> dict:
        """Vertices dominated by a bone that is a stranger to every
        neighbour of theirs.

        THE TEST IS TOPOLOGICAL, NOT SPATIAL, and that is the whole
        reason it works: "far from its bone" would accuse every
        long-boned region on a body. A vertex is a stray when none of
        its EDGE NEIGHBOURS is dominated by a bone within two joints
        of its own.
        """
        dominant = [pairs[0][0] if pairs else None
                    for pairs in self.influences]
        cache = {}

        def hops(a, b):
            if a is None or b is None:
                return None
            key = (a, b) if a <= b else (b, a)
            if key not in cache:
                cache[key] = _bone_hops(self.armature, a, b)
            return cache[key]

        strays = []
        for index in self.hand_vertices:
            own = dominant[index]
            near = self.neighbours.get(index)
            if own is None or not near:
                continue
            best = None
            for other in near:
                distance = hops(own, dominant[other])
                if distance is None:
                    continue
                if best is None or distance < best:
                    best = distance
            if best is None or best <= 2:
                continue
            longest = 0.0
            for other in near:
                longest = max(longest,
                              (self.rest[index]
                               - self.rest[other]).length)
            strays.append({
                "vertex": int(index),
                "dominant": own,
                "min_neighbour_bone_hops": best,
                "longest_incident_edge_mm": round(longest * 1000.0, 3),
            })
        strays.sort(key=lambda row: -row["longest_incident_edge_mm"])
        return {
            "stray_weight_vertices": len(strays),
            "stray_worst_incident_edge_mm": (
                strays[0]["longest_incident_edge_mm"] if strays
                else 0.0),
            "strays": strays[:WORST_ROWS],
        }


def _bone_hops(armature, a: str, b: str):
    """How many joints apart two bones are in the armature tree."""
    bones = armature.data.bones
    if a not in bones or b not in bones:
        return None

    def ancestry(name):
        chain, bone = [], bones[name]
        while bone is not None:
            chain.append(bone.name)
            bone = bone.parent
        return chain

    left, right = ancestry(a), ancestry(b)
    index = {name: position for position, name in enumerate(right)}
    for depth, name in enumerate(left):
        if name in index:
            return depth + index[name]
    return None


def body_mesh():
    """The body shell: the biggest skinned mesh in the file.

    By vertex count rather than by name, so this is not another place
    an avatar's object names are hard-coded. The same rule
    `arm_sweep._body_mesh` uses.
    """
    meshes = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    return max(meshes, key=lambda obj: len(obj.data.vertices)) \
        if meshes else None


def viseme_count(mesh) -> int:
    """How many of VRChat's fifteen `vrc.v_*` shape keys this mesh
    carries. Counted rather than assumed: a merge or a reduction that
    drops one is exactly what the gate exists to catch."""
    keys = getattr(mesh.data.shape_keys, "key_blocks", None)
    if not keys:
        return 0
    return sum(1 for key in keys if key.name.startswith("vrc.v_"))


def platform_budget(armature) -> dict:
    """What VRChat's performance rank is scored on, counted here.

    A budget is a DERIVATIVE property -- the master has no triangle
    ceiling to be inside of -- so on a master these numbers are
    recorded and the gate stays tolerated, and on a platform
    derivative they are what `quest_good_budget` reads.

    TRIANGULATED, NOT POLYGON-COUNTED. A quad is two triangles to
    every renderer that matters, and counting polygons would report a
    mesh as half its real cost.
    """
    triangles = meshes = materials = 0
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        obj.data.calc_loop_triangles()
        triangles += len(obj.data.loop_triangles)
        meshes += 1
        materials += len(obj.material_slots)
    return {"triangles": triangles,
            "skinned_meshes": meshes,
            "materials": materials,
            "bones": len(armature.data.bones)}


def digit_vertex_counts(skin) -> dict:
    """Vertices per digit, which is what `digit_density` divides.

    Keyed `Side:Digit` so a report is readable and a comparison
    against another artefact is unambiguous about which hand.
    """
    counts = {}
    for label in skin.labels:
        if label is None:
            continue
        counts[f"{label[0]}:{label[1]}"] = counts.get(
            f"{label[0]}:{label[1]}", 0) + 1
    return counts


def protected_region_counts(skin) -> dict:
    """Triangles on the geometry a reduction is required to protect:
    the digits and the eyes.

    ACROSS EVERY SKINNED MESH, not only the body shell. Measured on
    the shell alone this reported 2037 digit triangles and ZERO eye
    triangles on an avatar whose Quest pipeline protects 1248 of them
    -- because the eyeballs are their own objects, and a count that
    silently omits half the protected region is worse than no count.

    The anatomy comes from the contract's digit bones and from the
    armature's own eye bones, so a new avatar protects its own parts
    rather than this one's.
    """
    eye_bones = {bone.name for bone in skin.armature.data.bones
                 if bone.name.endswith("Eye")}
    digits = eyes = 0
    meshes = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.vertex_groups:
            continue
        influences, _sums = _influences(obj)
        dominant = [pairs[0][0] if pairs else None
                    for pairs in influences]
        mesh = obj.data
        mesh.calc_loop_triangles()
        here_digits = here_eyes = 0
        for tri in mesh.loop_triangles:
            owners = {dominant[index] for index in tri.vertices}
            if any(skin.bone_digit.get(name) for name in owners):
                here_digits += 1
            elif owners & eye_bones:
                here_eyes += 1
        digits += here_digits
        eyes += here_eyes
        meshes.append({"mesh": obj.name, "digits": here_digits,
                       "eyes": here_eyes})
    return {"digits": digits, "eyes": eyes, "all": digits + eyes,
            "per_mesh": sorted(meshes, key=lambda row: row["mesh"])}
