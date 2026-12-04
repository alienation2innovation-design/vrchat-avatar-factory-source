"""AF-R14 RENDER RECIPE — the Z2 job, specified rather than run.

Blender is capacity 1 and the lease is not this wave's. So this module
is a COMMITTED, RUNNABLE CONTRACT: every camera, framing, exposure and
output is named here, and Z2 executes it. Nothing in this lane launched
a Blender job.

WHY THE FRAMING IS A FORMULA AND NOT A LIST OF COORDINATES

The first draft of this recipe hard-coded camera positions derived
from the sheet's landmark fractions. That draft was WRONG and the
error is worth keeping visible, because it is the same class of error
the whole package is about.

`raw_model_audit.json` records the approved master's slab profile. Its
MAXIMUM WIDTH, 1.3832 m, occurs at z-fraction 0.438 — below the waist
— and the width DECREASES upward to 0.5556 m at the shoulder. A figure
with arms hanging has its maximum width at the shoulders. This one
does not: the master is in an A-POSE with the arms abducted, and
`renders/front.png` confirms it by eye. The concept sheet's figure is
in a relaxed hang.

So the sheet's landmark FRACTIONS DO NOT TRANSFER. A wrist at 0.4908
of stature is a fact about the sheet's pose, not about the master's.
Every framing below is therefore derived from the MASTER'S OWN
geometry at render time, and job 1 is the reconnaissance that makes
that possible.

THE TWO REFUSALS, both measured rather than precautionary

  NO POSING. `raw_model_audit.json` records `armatures: 0`. There is
  nothing to pose, and posing it after adding a rig would manufacture
  fist, pinch and opposition authority that no artwork contains — the
  brief forbids it and `contracts.rest_form_comparable` refuses it in
  code.

  NO HIDING THE JEWELLERY. `component_map.json` records ONE object,
  `Mesh_0`, whose 383 shells weld to a single closed manifold at one
  micron and are split only by the UV atlas. The cuffs, armbands and
  vest are not separable objects. Any recipe step of the form "hide
  the accessory and render the anatomy underneath" is impossible, and
  the anatomy underneath may never have been generated.

DO NOT CALL `rc1g_challenger_render.build_boards`. It carries a live
unconditional off-by-one path join — `out.parent.parent` at line 212
against `out.parent` at line 271 — so the board is written and then
the manifest that indexes it raises. It is also hard-wired to the
procedural head through `AF_RC1_FELINE_REGION_DIR`, which a
`.blend`-based limb candidate has no concept of. If any of it is
reused, pass ABSOLUTE paths.
"""

from __future__ import annotations

from factory.limbref import sourcelock
from factory.limbref.contracts import (
    AuthoritySource,
    LimbRegion,
    PoseClass,
    digest,
)

RENDER_RECIPE_VERSION = "af-limbref-render-recipe-0.1.0"

__all__ = [
    "RENDER_RECIPE_VERSION", "SUBJECT", "PRECONDITIONS",
    "RENDER_SETTINGS", "RECON_JOB", "VIEWS", "MEASUREMENT_JOBS",
    "OUTPUT", "recipe", "recipe_digest",
]


#: The subject's PATH and DIGEST are resolved from the source lock
#: rather than restated here. One string to change when a generation is
#: re-cut, and — the reason it is not optional — the approved original
#: lives in a directory named after the generation vendor, and
#: the provider-neutrality test
#: `test_only_this_package_names_the_vendor_inside_factory` forbids any
#: `factory/**/*.py` outside that provider's own package from naming
#: it. Provider neutrality is a real rule, not an inconvenience — and
#: it is strict enough that this comment may not name the test's own
#: FILE either, because the path contains the vendor.
SUBJECT: dict = {
    "source_lock_id": "master_blend_0_1_0",
    "path": sourcelock.path_of("master_blend_0_1_0"),
    "sha256": sourcelock.digest_of("master_blend_0_1_0"),
    "object": "Mesh_0",
    "authority_source": AuthoritySource.APPROVED_ORIGINAL.value,
    "pose": PoseClass.REST.value,
    "frame": "BLENDER world space, Z up, -Y forward, metres",
    "bounds_m": {"x": 1.383199, "y": 0.663201, "z": 1.901874,
                 "min": [-0.69167, -0.324092, -0.950973],
                 "max": [0.691529, 0.339109, 0.950901]},
    "convention": "+X is the CHARACTER'S LEFT, the project's existing "
                  "convention and the one rc1g.contracts rule 2 "
                  "encodes. Every output filename carries an "
                  "ANATOMICAL side, never a picture side.",
    "blender": "4.5.12 LTS, pinned at C:/Tools/Blender/4.5.12/"
               "blender.exe. Never fall back to PATH.",
}


PRECONDITIONS: tuple[dict, ...] = (
    {
        "id": "blend_bytes_match",
        "check": "sha256 of SUBJECT.path equals SUBJECT.sha256",
        "on_fail": "REFUSE. A campaign that starts against one file "
                   "and finishes against another has measured "
                   "nothing — the rule rc1g.views.verify_sheet "
                   "enforces for the sheet, applied to the master.",
    },
    {
        "id": "single_mesh_object",
        "check": "exactly one mesh object, named Mesh_0, with an "
                 "identity transform, no modifiers and no shape keys",
        "on_fail": "REFUSE. The master this recipe was written "
                   "against is a single unmodified object; anything "
                   "else is a different artefact wearing the same "
                   "filename.",
    },
    {
        "id": "no_armature",
        "check": "len([o for o in bpy.data.objects "
                 "if o.type == 'ARMATURE']) == 0",
        "on_fail": "REFUSE, AND SAY WHY LOUDLY. An armature on the "
                   "approved original means somebody rigged it, and a "
                   "rigged original can be posed. Deformed-pose "
                   "authority may not come from a posed design "
                   "authority — see contracts.DEFORMED_POSE_"
                   "ACCEPTANCE. This check is the guard that makes "
                   "that refusal enforceable rather than advisory.",
    },
    {
        "id": "nothing_is_written_to_the_master",
        "check": "the blend is opened read-only and never saved",
        "on_fail": "REFUSE. VERSION.json lists this file under "
                   "`next_stage_must_not_overwrite`, it is NOT "
                   "reproducible, and the vault copy plus this one "
                   "are the only two in existence.",
    },
)


#: Pinned so identical inputs give identical bytes. Every value here
#: is a determinism decision, not a taste decision.
RENDER_SETTINGS: dict = {
    "engine": "CYCLES",
    "device": "CPU",
    "device_why": "GPU tile scheduling is not bit-reproducible across "
                  "driver versions. A render whose bytes move is not "
                  "evidence, and this recipe's whole value is that "
                  "its outputs can be hashed and compared.",
    "samples": 128,
    "denoise": False,
    "denoise_why": "a denoiser is a learned filter; it invents "
                   "surface where there was noise, and surface is "
                   "exactly what is being measured.",
    "film_transparent": True,
    "film_transparent_why": "an alpha silhouette is the measurement. "
                            "A background colour turns a silhouette "
                            "extraction into a thresholding problem, "
                            "which is how an earring becomes an ear.",
    "view_transform": "Standard",
    "view_transform_why": "Filmic/AgX roll off the highlights, which "
                          "moves the apparent edge of a lit convex "
                          "surface — a deltoid cap most of all.",
    "look": "None",
    "exposure": 0.0,
    "world": "uniform white environment, strength 1.0, no HDRI",
    "world_why": "directional light carves shadow terminators that "
                 "read as anatomy. Flat lighting measures shape; lit "
                 "lighting measures lighting.",
    "colour_depth": 8,
    "file_format": "PNG",
    "compression": "write through factory.rc1.pngio.write_png where "
                   "the output is a mask, so identical pixels give "
                   "identical bytes",
    "ortho_scale_trap": "bpy Camera.ortho_scale sizes the LARGER "
                        "pixel dimension, not the width. Every "
                        "`ortho_scale` below is stated together with "
                        "its resolution and which dimension it "
                        "governs; getting this backwards silently "
                        "changes the mm-per-pixel of every "
                        "measurement taken on the frame.",
}


#: Job 0. Nothing else can be framed until this has run.
RECON_JOB: dict = {
    "id": "pose_recon",
    "why": "the master is in an A-pose and the sheet's figure is not, "
           "so the sheet's landmark fractions do not transfer. This "
           "job establishes the MASTER'S OWN arm landmarks so every "
           "later camera can be aimed perpendicular to the arm's own "
           "axis instead of to the world.",
    "steps": [
        "read the object bounds; sole_z = bbox.min.z, "
        "mesh_top_z = bbox.max.z",
        "locate the two hand extremities as the vertex clusters "
        "maximising |x| below mid-height; their centroids are the "
        "distal anchors",
        "locate the two shoulder anchors by fitting the lateral "
        "contour of each shoulder in the coronal silhouette, using "
        "the SAME least-squares circle fit docs/r10 section 3b ran "
        "on the sheet — so the two numbers are directly comparable",
        "the arm AXIS per side is shoulder anchor -> distal anchor",
        "locate the ELBOW anchor as the station of minimum "
        "cross-sectional area along the arm axis in its distal half; "
        "the supracondylar minimum is the narrowest point of the "
        "upper arm, which is what makes it findable without a "
        "skeleton",
        "locate the WRIST anchor the same way, as the minimum-area "
        "station between the elbow anchor and the distal anchor, and "
        "record that the value there is the CUFF, not the anatomical "
        "wrist — the jewellery is welded into Mesh_0",
        "locate the FINGERTIP anchor as the point on the hand "
        "cluster furthest from the wrist anchor along the arm axis",
        "report the abduction angle of each axis from vertical, the "
        "axis length, and every anchor above, in the recon record. "
        "EVERY `ortho_scale` in VIEWS is a multiple of one of these "
        "recon spans, so nothing is framed on a number this recipe "
        "guessed.",
    ],
    "outputs": ["limbref_pose_recon.json"],
    "spans_it_defines": {
        "arm_axis_length": "shoulder anchor -> distal anchor",
        "elbow_to_wrist": "elbow anchor -> wrist anchor",
        "wrist_to_fingertip": "wrist anchor -> fingertip anchor",
    },
    "refuses": "if the two arms' abduction angles differ by more than "
               "3 degrees, REPORT IT and continue — an asymmetric "
               "rest pose changes which side may be mirrored, and "
               "raw_model_audit.json already records a symmetry p99 "
               "of 3.4 mm with a max of 15.5 mm.",
}


def _v(**kw) -> dict:
    return kw


#: Every view is ORTHOGRAPHIC and aimed relative to the arm axis the
#: recon job measured, not to the world axes. `ortho_scale` is given
#: as a multiple of a measured span so it survives the recon rather
#: than pre-empting it.
VIEWS: tuple[dict, ...] = (
    _v(
        id="arm_anterior_l",
        side="L", regions=(LimbRegion.DELTOID, LimbRegion.UPPER_ARM,
                           LimbRegion.ELBOW, LimbRegion.FOREARM),
        camera="orthographic, optical axis perpendicular to the "
               "character's LEFT arm axis and lying in the coronal "
               "plane, looking at the arm's ANTERIOR face",
        up="the arm axis, distal end down",
        resolution=(1024, 2560),
        ortho_scale="1.15 x the recon span arm_axis_length, governing "
                    "the 2560 (larger) dimension",
        settles=("the front-view station radii, re-measured on the "
                 "approved original instead of on the sheet",),
    ),
    _v(
        id="arm_posterior_l",
        side="L", regions=(LimbRegion.DELTOID, LimbRegion.UPPER_ARM,
                           LimbRegion.ELBOW, LimbRegion.FOREARM),
        camera="the same camera rotated 180 degrees about the arm "
               "axis, looking at the POSTERIOR face",
        up="the arm axis, distal end down",
        resolution=(1024, 2560),
        ortho_scale="identical to arm_anterior_l — a matched pair. "
                    "The pair is the point: an anterior and a "
                    "posterior width at the same station, at the same "
                    "scale, is what separates a biceps from a triceps "
                    "instead of averaging them into one sausage.",
        settles=("triceps_belly", "forearm_extensor_prominence"),
    ),
    _v(
        id="arm_lateral_l",
        side="L", regions=(LimbRegion.DELTOID, LimbRegion.UPPER_ARM,
                           LimbRegion.ELBOW, LimbRegion.FOREARM),
        camera="orthographic, optical axis perpendicular to the arm "
               "axis AND to arm_anterior_l's axis — the arm's own "
               "sagittal view",
        up="the arm axis, distal end down",
        resolution=(1024, 2560),
        ortho_scale="identical to arm_anterior_l",
        settles=("forearm_ellipticity — with arm_anterior_l this is "
                 "the matched pair the sheet could never supply, "
                 "because its front and profile figures are painted "
                 "independently and share no camera",),
    ),
    _v(
        id="arm_anterior_r", side="R",
        regions=(LimbRegion.DELTOID, LimbRegion.UPPER_ARM,
                 LimbRegion.ELBOW, LimbRegion.FOREARM),
        camera="the mirror of arm_anterior_l about x=0, aimed from "
               "the recon's RIGHT arm axis",
        up="the arm axis, distal end down",
        resolution=(1024, 2560),
        ortho_scale="1.15 x the recon span arm_axis_length for the "
                    "RIGHT arm",
        settles=("bilateral corroboration. Rendered rather than "
                 "mirrored: raw_model_audit.json records a symmetry "
                 "p99 of 3.4 mm and a max of 15.5 mm, so the master "
                 "is not bit-symmetric and a mirrored render would "
                 "be a claim rather than a measurement.",),
    ),
    _v(
        id="hand_dorsal_l",
        side="L", regions=(LimbRegion.PALM, LimbRegion.INDEX,
                           LimbRegion.MIDDLE, LimbRegion.LITTLE),
        camera="orthographic, optical axis normal to the palm plane "
               "fitted through the MCP anchors, looking at the DORSUM",
        up="wrist -> middle fingertip",
        resolution=(2048, 2048),
        ortho_scale="1.30 x the recon span wrist_to_fingertip, "
                    "governing either dimension (square frame)",
        settles=("digit_segment_ratios", "digit_taper",
                 "the MCP row's relief"),
        caveat="it will NOT settle inter-digit separation. "
               "renders/hand_left.png shows the master's digits "
               "APPEARING PARTIALLY FUSED at their bases — "
               "OBSERVED, not measured — so a web taken here "
               "may be measuring a generation artefact.",
    ),
    _v(
        id="hand_palmar_l",
        side="L", regions=(LimbRegion.PALM,),
        camera="hand_dorsal_l rotated 180 degrees about its up axis, "
               "looking at the PALM",
        up="wrist -> middle fingertip",
        resolution=(2048, 2048),
        ortho_scale="identical to hand_dorsal_l",
        settles=("palm_transverse_arch", "palm_width_and_depth"),
        note="THE HIGHEST-VALUE VIEW IN THE RECIPE. The palmar "
             "surface appears in NO artwork at all — the WRIST & HAND "
             "callout is dorsal, the turnaround hands hang dorsum-out "
             "and the three-quarter is restricted. It is the one "
             "entry on the 'no reference authority exists' list that "
             "an artefact already in this repository can actually "
             "close, and it needs nothing but a camera.",
    ),
    _v(
        id="hand_lateral_l",
        side="L", regions=(LimbRegion.PALM, LimbRegion.INDEX,
                           LimbRegion.MIDDLE, LimbRegion.LITTLE,
                           LimbRegion.THUMB),
        camera="orthographic, in the palm plane, looking along the "
               "MCP row from the little-finger side",
        up="wrist -> middle fingertip",
        resolution=(2048, 2048),
        ortho_scale="identical to hand_dorsal_l",
        settles=("digit in-plane angle, which is the correction "
                 "docs/r10 section 5.4 had to apply across two "
                 "independently-calibrated sheet figures and which "
                 "one matched camera makes direct",),
        caveat="it does NOT settle thumb opposition. The master's "
               "thumb is in its own rest position and nothing "
               "may pose it.",
    ),
    _v(
        id="forearm_dorsal_l", side="L",
        regions=(LimbRegion.FOREARM,),
        camera="arm_posterior_l's camera, reframed on the forearm "
               "between the elbow and wrist anchors",
        up="the forearm axis, distal end down",
        resolution=(1536, 1536),
        ortho_scale="1.25 x the recon span elbow_to_wrist",
        settles=("forearm_extensor_prominence at usable resolution",),
    ),
    _v(
        id="forearm_lateral_l", side="L",
        regions=(LimbRegion.FOREARM,),
        camera="arm_lateral_l's camera, reframed identically to "
               "forearm_dorsal_l",
        up="the forearm axis, distal end down",
        resolution=(1536, 1536),
        ortho_scale="identical to forearm_dorsal_l",
        settles=("forearm_ellipticity",),
    ),
    _v(
        id="shoulder_coronal_l", side="L",
        regions=(LimbRegion.SHOULDER, LimbRegion.DELTOID),
        camera="orthographic, WORLD coronal (looking along +Y), "
               "framed on the shoulder",
        up="world +Z",
        resolution=(2048, 2048),
        ortho_scale="0.60 m, governing either dimension",
        settles=("deltoid_cap_depth, via MEASUREMENT_JOBS/"
                 "deltoid_circle_fit. World-aligned deliberately: it "
                 "must be the same projection docs/r10 section 3b "
                 "used on the sheet, or the two circle fits are not "
                 "comparable.",),
    ),
    _v(
        id="axilla_apose_l", side="L",
        regions=(LimbRegion.AXILLA,),
        camera="orthographic, coronal, framed on the axilla",
        up="world +Z",
        resolution=(1536, 1536),
        ortho_scale="0.35 m",
        authority="DIAGNOSTIC ONLY, reported and never authoritative",
        settles=(),
        note="the master's A-pose abducts the arm further than the "
             "sheet's hang, so more axilla is visible here than in "
             "any artwork. That makes it INFORMATION and not "
             "AUTHORITY: it is the shape of an axilla at an abduction "
             "nobody designed. It is rendered so the region is "
             "observable at all, and it is restricted so nothing "
             "cites it.",
    ),
)


#: Measurements Z2 takes on the blend itself, not on a render. These
#: are what actually answer the open questions; the renders are the
#: visual evidence that must accompany them.
MEASUREMENT_JOBS: tuple[dict, ...] = (
    {
        "id": "deltoid_circle_fit",
        "why": "THE ONE MEASUREMENT THAT SETTLES THE OPEN CONFLICT. "
               "sourcelock.AUTHORITY_CONFLICTS records that the "
               "concept sheet draws a measurable deltoid cap while "
               "the approved original appears to carry none. This "
               "lane could only OBSERVE that in a render; it holds no "
               "Blender lease. This job measures it.",
        "method": "re-run docs/r10 section 3b's procedure on the "
                  "MASTER: take the lateral shoulder contour from the "
                  "shoulder_coronal_l alpha silhouette, sample 24 "
                  "points over the same contour span, least-squares "
                  "fit a circle, and report centre, radius, rms "
                  "residual and max residual.",
        "report_beside": "the sheet's radius 40.21 px = 107.4 mm, rms "
                         "0.62 px, max 1.45 px. Convert the master's "
                         "radius through the render's OWN orthographic "
                         "scale — the master carries its own metres "
                         "and must not borrow the rig's stature.",
        "outcome_is_not_a_verdict": "whatever it says, it does not "
                                    "decide which artefact governs "
                                    "muscular volume. That is Gary's "
                                    "call and the measurement exists "
                                    "to let him make it on numbers.",
    },
    {
        "id": "arm_station_profile",
        "why": "docs/r10 section 5.3's station table is the arm spec. "
               "It was traced off the sheet with the armband relief "
               "removed by hand at 2 px. On the master the same "
               "stations can be measured directly.",
        "method": "sample the mesh on planes perpendicular to the "
                  "recon arm axis at s = 0.00 to 1.00 in steps of "
                  "0.05; report, per station, the anterior, "
                  "posterior, lateral and medial extents in metres.",
        "report_beside": "the sheet's table, and the three ratios "
                         "that decide whether it reads as an arm: "
                         "deltoid/supracondylar 1.75, "
                         "biceps/supracondylar 1.45, "
                         "forearm-belly/wrist 1.85. A tube has all "
                         "three at 1.00.",
        "caveat": "stations s=0.15-0.30 and s=0.75-1.00 sit under the "
                  "armband and the cuff, which are WELDED INTO THE "
                  "MESH. The measured extent there is the JEWELLERY, "
                  "and unlike the sheet there is no relief to "
                  "subtract — the surface beneath may not exist. "
                  "Report those stations as OCCLUDED, not as values.",
    },
    {
        "id": "hand_landmark_extents",
        "why": "digit lengths and the palm plane, on the approved "
               "original, at its own scale.",
        "method": "from the hand_dorsal_l and hand_lateral_l alpha "
                  "silhouettes plus a mesh-space cluster pass: wrist "
                  "anchor, MCP row, per-digit tip, palm plane normal, "
                  "transverse arch depth.",
        "report_beside": "digit/palm 0.85 and the 8.29 mm arch the "
                         "hand contract marks `preserve`.",
        "caveat": "the digits APPEAR partially fused, observed in "
                  "renders/hand_left.png and NOT measured. "
                  "Report per-digit "
                  "separability as a MEASURED fact before reporting "
                  "any per-digit length, because a length taken "
                  "across a fusion is not a digit.",
    },
)


OUTPUT: dict = {
    "root": sourcelock.path_of("master_renders").replace(
        "renders/", "limbref/"),
    "root_note": "the subject generation's own directory, resolved "
                 "through the source lock, plus a limbref/ subdir. "
                 "Outputs sit beside the artefact they measure.",
    "root_warning": "builds/ IS GITIGNORED. Anything that must "
                    "survive this wave belongs in a committed file "
                    "under docs/. The renders are evidence for the "
                    "wave; the NUMBERS and the digests must be "
                    "written into a document.",
    "per_view": "<view_id>.png plus <view_id>.alpha.png",
    "manifest": "limbref_render_manifest.json, carrying for every "
                "output: view id, sha256, bytes, resolution, "
                "ortho_scale in metres, the camera matrix, the recon "
                "record's digest, the subject blend's sha256, the "
                "Blender version string and the recipe digest below.",
    "manifest_why": "a render nobody can bind to the mesh it came "
                    "from is a picture, not evidence. The failure "
                    "mode this project has actually hit is a stale "
                    "artefact satisfying a newer generation.",
    "then": "hand the manifest back to the Lead. DO NOT promote, DO "
            "NOT write CURRENT-PC-MASTER.json, DO NOT record a visual "
            "approval and DO NOT ask Gary for a headset test. Gary is "
            "the visual gate and the pre-human-test gate is the only "
            "route to him.",
}


def recipe() -> dict:
    """The whole recipe as one serialisable record."""
    return {
        "recipe_version": RENDER_RECIPE_VERSION,
        "subject": SUBJECT,
        "preconditions": list(PRECONDITIONS),
        "render_settings": RENDER_SETTINGS,
        "recon_job": RECON_JOB,
        "views": [
            {**v,
             "regions": [r.value for r in v.get("regions", ())]}
            for v in VIEWS
        ],
        "measurement_jobs": list(MEASUREMENT_JOBS),
        "output": OUTPUT,
    }


def recipe_digest() -> str:
    return digest(recipe())
