"""AF-NEURAL WAVE N3 lane A — the MESHER sweep, driven from TRACKED code.

N2 answered "how much of the damage came from what we showed the
model". It held the mesher and the octree FIXED by design, so that its
comparison of conditioning rows would be attributable — which is
correct, and which means the mesher axis has never been touched.

This module moves it. Two hypotheses survive N2 and this sweep
separates them, one variable per row:

1. **MESHER** — the isosurface extraction produces a shell where a
   solid was available.
2. **VIEW DISAGREEMENT** — the close-up is near-frontal *with a slight
   turn* while the profile is a true profile, so a two-view set asks
   the model to reconcile two cameras that do not agree.

WHY THIS FILE IS TRACKED
------------------------
N2's sweep drivers lived in `builds/_agents/<task>/_scratch/`, which is
gitignored, so that sweep is not re-runnable from tracked code — N2's
own finding N2A-5. This one is a module in the tree, its judgement is
unit-tested with no GPU, and the wiring it performs is inspectable
without reading a build directory that may not exist.

PROVIDER NEUTRALITY — HOW THIS MODULE TALKS TO A GENERATOR
----------------------------------------------------------
No generator's name appears in this file, and none may: the stack order
is going to change and reordering it must cost almost nothing. The
provider is addressed by a string the CALLER supplies (`--provider`,
required — there is no default, because a default is a name), and its
modules are reached through `importlib` at run time, exactly as
`factory.generation.registry` resolves a provider package by directory
name.

A STATED DEVIATION, recorded rather than hidden: this module reaches
*inside* the resolved provider package for its batch entry point rather
than going through `GenerationProvider.generate()`. The shared
interface is one-request-shaped, and serving nine rows through it would
reload a multi-gigabyte checkpoint nine times — roughly a quarter of
the sweep's wall clock spent loading a model that never changed. The
missing seam is a *batch* capability on the shared provider interface;
that belongs to the Lead and to the shared-contracts lane, not to this
one. Everything provider-specific still travels as opaque values: this
module never reads a setting's meaning, only passes it through and
records its digest.

WHAT IT MEASURES, AND WHEN
--------------------------
Solidity is recorded at GENERATION time, before any picture is judged,
through the committed `factory.generation.meshclean` — called, never
reimplemented. Vertex-connectivity components and manifold-edge shells
are BOTH reported, each with its definition, because N2 was bitten by
quoting one without the other.

WHAT IT REFUSES
---------------
No ranking, no champion, no similarity score, no PASS, no promotion, no
visual approval. `commercial_use_cleared` and `usable_as_training_data`
are carried through from the provider's own licence record and are
never asserted here. Gary is the visual gate.

THE TWO CONTROLS ARE NOT SYMMETRIC
----------------------------------
`N3-M0` is a HARD GATE: N2 recorded complete conditioning provenance,
so a rebuild from the same tracked code at the same seed must reproduce
its mesh digest, and if it does not the sweep stops rather than
proceeding from an unknown baseline.

`N3-S0` is NOT a gate. It RECONSTRUCTS the single-view recipe that
produced the only solid this project has ever generated; the candidate
record of that run carries `image_sha256: null`, so a difference is
expected and is NOT a regression. What `N3-S0` is for is the
measurement — does single-view high-resolution conditioning produce a
SOLID — and that is answered by `2V/A` and `thin_area_fraction` on the
row's own output, hashes or no hashes.
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from factory.generation import conditioning as C
from factory.generation import meshclean as MC
from factory.generation.lease import GpuLease
from factory.generation.reference import write_rgba_png
from factory.rc1.contracts import digest, file_digest

MESHSWEEP_VERSION = "afgen-n3-meshsweep-0.1.0"

SWEEP_LEDGER_VERSION = "afgen-n3-mesher-sweep-ledger-0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The single accelerator slot on this machine. Deliberately the MAIN
#: repository's `builds/_gpu` and not a worktree's: a mutex inside a
#: worktree serializes nothing, and the whole point of the lease is
#: that one card has one holder across every session on this machine.
DEFAULT_LEASE_ROOT = Path("C:/Projects/vrchat-avatar-factory/builds/_gpu")

#: What this module APPROVES. Restated where a reader of the ledger
#: cannot miss it.
APPROVES = ("NOTHING. A sweep row is a measurement. No row here is a "
            "champion, no number here is a similarity score, and a "
            "higher score would not override an originality constraint "
            "if one existed. Gary is the visual gate.")


class MeshSweepError(RuntimeError):
    """The sweep cannot proceed defensibly."""


# =====================================================================
# 1. The conditioning this sweep holds fixed, and the one it rebuilds
# =====================================================================

#: The committed multi-view recipe. Rows 1-4 and 8-9 use it unchanged.
MV_RECIPE_ID = "R2-hires-mv"

#: The `front` slot of the multi-view recipe, fed ALONE. This is the
#: view-disagreement probe: the same pixels, minus the profile.
MV_FRONT_ONLY_RECIPE_ID = "R2-hires-front-only"

#: The single-view reconstruction. It has NO tracked recipe id and one
#: is not added here: `conditioning.RECIPE_IDS` belongs to a file this
#: lane does not own.
SV_RECIPE_ID = "S0-hires-single"

#: Which frozen source view fills which conditioning slot. Slot names
#: describe a camera, not a product.
MV_SLOTS = (("front", "sheet_closeup"), ("left", "sheet_profile"))

#: The single-view row's one slot, at its NATIVE crop.
SV_SLOT = ("front", "sheet_closeup")

#: N2's recorded conditioning provenance for the control row. These are
#: the bytes the champion was generated from, hashed at generation time.
#: A rebuild that does not reproduce them has changed what the model
#: sees, and no comparison downstream would mean anything.
N2C_SLOT_SHA256 = {
    "front": ("2405eb5f3bb85432fdba24cd67cd549c44b2baf8afdff16ea29c6ff1"
              "09b32ce7"),
    "left": ("41ec68f792e352bb6e72453f1fc1ccb33367447949bf67f0ff5097127"
             "17dd041"),
}

#: THE HARD GATE. N2-C's mesh, rebuilt from the same tracked code
#: against the same tracked masks at the same seed.
N2C_MESH_SHA256 = ("eff301a85f32877418dc81ef548672f7c8ff3d3e5c35129bfd4"
                   "9522ce512ba47")

#: N1-B's mesh — the only genuine solid this project has produced.
#: Recorded for orientation and EXPLICITLY NOT A GATE; see
#: `S0_IS_NOT_A_GATE`.
N1B_MESH_SHA256 = ("7f841485d89637373364d93f46b9a55949c716cdf410bb940db"
                   "74d015cbae828")

S0_IS_NOT_A_GATE = (
    "N3-S0 RECONSTRUCTS a recipe; it does not reproduce a run. The "
    "candidate record of the run that produced the only solid this "
    "project has ever generated carries `image_sha256: null` on its "
    "one slot, so the exact bytes that run fed are not pinned BY THAT "
    "RECORD. A difference from that mesh digest is EXPECTED and is NOT "
    "a regression. It is also not resolved: the same asymmetry appeared "
    "at N2 integration, where N2-A did not reproduce N1-A's mesh either "
    "at the same seed and the same generator parameters, and the cause "
    "cannot be settled from what exists. What this row is FOR is the "
    "measurement — 2V/A and thin_area_fraction on its own output — and "
    "that is answered whether or not any hash matches.")


# =====================================================================
# 2. The nine rows. One variable each, and each names its comparison.
# =====================================================================

#: The generator settings N2-C ran at. Rows move exactly one of these,
#: or the view set, or the seed — never two at once.
BASELINE_PARAMS = {
    "steps": 50,
    "guidance_scale": 5.0,
    "octree_resolution": 380,
    "num_chunks": 20000,
    "mc_algo": "mc",
}

BASELINE_SEED = 20260829

#: Rows 8 and 9 replicate "the most-solid row so far", which is not
#: knowable until rows 1-7 are measured. They are declared here with
#: `conditioning=None` / `params=None` and are BOUND by
#: `bind_replicate_rows()` from the measured ledger, which records
#: which row they replicate and why.
REPLICATE_ROW_IDS = ("N3-R1", "N3-R2")

ROWS = (
    {
        "id": "N3-M0",
        "conditioning": MV_RECIPE_ID,
        "params": {},
        "seed": BASELINE_SEED,
        "compare_to": None,
        "moves": "nothing",
        "isolates": ("CONTROL. Byte-for-byte the champion's row. It "
                     "must reproduce that mesh digest or the sweep "
                     "stops rather than proceed from an unknown "
                     "baseline."),
    },
    {
        "id": "N3-M1",
        "conditioning": MV_RECIPE_ID,
        "params": {"octree_resolution": 512},
        "seed": BASELINE_SEED,
        "compare_to": "N3-M0",
        "moves": "octree_resolution 380 -> 512",
        "isolates": "mesher resolution, up",
    },
    {
        "id": "N3-M2",
        "conditioning": MV_RECIPE_ID,
        "params": {"octree_resolution": 256},
        "seed": BASELINE_SEED,
        "compare_to": "N3-M0",
        "moves": "octree_resolution 380 -> 256",
        "isolates": "mesher resolution, down",
    },
    {
        "id": "N3-M3",
        "conditioning": MV_RECIPE_ID,
        "params": {"mc_algo": "dmc"},
        "seed": BASELINE_SEED,
        "compare_to": "N3-M0",
        "moves": "mc_algo -> the pipeline's other extractor",
        "isolates": "extraction algorithm",
    },
    {
        "id": "N3-M4",
        "conditioning": MV_FRONT_ONLY_RECIPE_ID,
        "params": {},
        "seed": BASELINE_SEED,
        "compare_to": "N3-M0",
        "moves": "the `left` slot is dropped; `front` is unchanged",
        "isolates": ("THE VIEW-DISAGREEMENT HYPOTHESIS. Identical "
                     "front pixels, identical mesher, one camera "
                     "instead of two."),
    },
    {
        "id": "N3-S0",
        "conditioning": SV_RECIPE_ID,
        "params": {},
        "seed": BASELINE_SEED,
        "compare_to": "N3-M0",
        "moves": ("the whole view set: one slot, at its NATIVE crop, "
                  "alpha-cut, with no canvas and no padding"),
        "isolates": ("RECONSTRUCTION of the only conditioning shape "
                     "that has ever produced a solid. NOT a hard gate; "
                     "see S0_IS_NOT_A_GATE."),
    },
    {
        "id": "N3-S1",
        "conditioning": SV_RECIPE_ID,
        "params": {"octree_resolution": 512},
        "seed": BASELINE_SEED,
        "compare_to": "N3-S0",
        "moves": "octree_resolution 380 -> 512",
        "isolates": "mesher resolution on the single-view path",
    },
    {
        "id": "N3-R1",
        "conditioning": None,
        "params": None,
        "seed": 20260830,
        "compare_to": None,
        "moves": "seed only",
        "isolates": ("seed replicate of the most-solid row measured in "
                     "rows 1-7; bound after they are measured"),
    },
    {
        "id": "N3-R2",
        "conditioning": None,
        "params": None,
        "seed": 20260831,
        "compare_to": None,
        "moves": "seed only",
        "isolates": ("second seed replicate of the same row; two "
                     "neighbouring seeds are what makes a result not a "
                     "fluke"),
    },
)

#: The ordering constraint, which is a constraint and not a hope.
GENERATION_ORDER = (("N3-M0",), ("N3-S0",),
                    ("N3-M1", "N3-M2", "N3-M3", "N3-M4", "N3-S1"),
                    REPLICATE_ROW_IDS)


def rows_by_id(rows=ROWS) -> dict:
    return {row["id"]: dict(row) for row in rows}


def resolved_params(row: dict) -> dict:
    """This row's generator settings: the baseline plus its one move."""
    if row.get("params") is None:
        raise MeshSweepError(
            f"{row['id']} is a replicate row and has not been bound to "
            f"the row it replicates; call bind_replicate_rows() first")
    return {**BASELINE_PARAMS, **row["params"]}


def row_differences(row: dict, other: dict) -> list:
    """Every axis on which two rows differ. The sweep's whole claim of
    attribution rests on this list having exactly one entry."""
    differences = []
    if row["conditioning"] != other["conditioning"]:
        differences.append("conditioning")
    if resolved_params(row) != resolved_params(other):
        differences.append("generator_params")
    if row["seed"] != other["seed"]:
        differences.append("seed")
    return differences


def check_one_variable_per_row(rows=ROWS) -> dict:
    """Prove, row by row, that exactly one thing moved.

    Reports ALL violations at once rather than raising on the first, in
    the `factory/validate.py` idiom.
    """
    table = rows_by_id(rows)
    violations, report = [], {}
    for row in rows:
        base_id = row.get("compare_to")
        if base_id is None:
            if row["id"] in REPLICATE_ROW_IDS:
                report[row["id"]] = "UNBOUND replicate"
                continue
            report[row["id"]] = "the control; nothing moves"
            if row["params"] or row["seed"] != BASELINE_SEED \
                    or row["conditioning"] != MV_RECIPE_ID:
                violations.append(
                    f"{row['id']} is the control but is not the "
                    f"baseline")
            continue
        if base_id not in table:
            violations.append(
                f"{row['id']} compares to unknown row {base_id!r}")
            continue
        differences = row_differences(row, table[base_id])
        report[row["id"]] = f"vs {base_id}: {differences}"
        if len(differences) != 1:
            violations.append(
                f"{row['id']} differs from {base_id} on "
                f"{differences}; exactly one variable may move")
    if violations:
        raise MeshSweepError("; ".join(violations))
    return report


def bind_replicate_rows(rows, *, replicates: str, why: str) -> tuple:
    """Bind rows 8-9 to the row they replicate, once it is measured.

    `replicates` is a row id chosen from MEASURED evidence. The reason
    travels with the binding so the ledger can say why these two seeds
    were spent on that row and not another.
    """
    table = rows_by_id(rows)
    if replicates not in table:
        raise MeshSweepError(f"unknown row {replicates!r}")
    source = table[replicates]
    if source["conditioning"] is None:
        raise MeshSweepError(
            f"{replicates!r} is itself unbound and cannot be replicated")
    bound = []
    for row in rows:
        row = dict(row)
        if row["id"] in REPLICATE_ROW_IDS:
            row["conditioning"] = source["conditioning"]
            row["params"] = dict(source["params"])
            row["compare_to"] = replicates
            row["replicates"] = replicates
            row["replicates_why"] = why
        bound.append(row)
    return tuple(bound)


# =====================================================================
# 3. Conditioning — built through the committed public API
# =====================================================================

def _slot_image(out_dir: Path, recipe_id: str, slot: str,
                rgb: np.ndarray, alpha: np.ndarray) -> dict:
    path = Path(out_dir) / f"{recipe_id}_{slot}_rgba.png"
    write_rgba_png(path, rgb, alpha)
    return {
        "path": path.name,
        "sha256": file_digest(path),
        "bytes": path.stat().st_size,
        "size": [int(rgb.shape[1]), int(rgb.shape[0])],
        "alpha_coverage": round(
            float((np.asarray(alpha, dtype=np.uint8) > 127).mean()), 6),
    }


def build_multi_view(out_dir, opened: dict, *, slots=MV_SLOTS,
                     recipe_id: str = MV_RECIPE_ID) -> dict:
    """The committed two-view recipe, rebuilt through the public API.

    Every step is a call into `factory.generation.conditioning`:
    `frozen_view` for the crop and the COMMITTED mask, `place_on_canvas`
    for the padding. Nothing is re-derived here and no hue is
    thresholded anywhere.

    The claim this function makes is checkable and is checked:
    `verify_control_conditioning` compares the emitted images against
    the hashes N2 recorded at generation time. Byte equality is a
    stronger statement than "the same function was called".
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images, slot_records = {}, {}
    for slot, view in slots:
        view_record = C.frozen_view(opened, view, refill_holes=True)
        colour, alpha, placement = C.place_on_canvas(
            view_record["rgb"], view_record["alpha"])
        images[slot] = _slot_image(out_dir, recipe_id, slot,
                                   colour, alpha)
        slot_records[slot] = {
            "source_view": view_record["view_id"],
            "source": "factory.rc1g.views (FROZEN), crop verbatim",
            "crop": view_record["crop"],
            "native_size": [view_record["crop"]["width"],
                            view_record["crop"]["height"]],
            "alpha_source": view_record["alpha_source"],
            "alpha_cut": True,
            "alpha_evidence": view_record["alpha_evidence"],
            "resized": placement,
        }
    return {
        "recipe_id": recipe_id,
        "what": (f"{len(slots)} slot(s) from the FROZEN head crops of "
                 f"the PRIMARY sheet, each alpha-cut with the committed "
                 f"subject mask and padded onto one "
                 f"{C.CANVAS_SIZE}x{C.CANVAS_SIZE} canvas at margin "
                 f"{C.SUBJECT_MARGIN}"),
        "reference_authority": C.PRIMARY,
        "may_auto_promote": False,
        "canvas": [C.CANVAS_SIZE, C.CANVAS_SIZE],
        "resampling_filter": C.RESAMPLING_FILTER,
        "margin": C.SUBJECT_MARGIN,
        "alpha_cut": True,
        "alpha_cut_reason": ("the committed AF-RC1G subject mask, "
                             "interior holes refilled"),
        "accessory_matte": None,
        "slots": slot_records,
        "slots_absent": {name: C.SLOT_ABSENCE_REASONS[name]
                         for name in C.SLOTS if name not in slot_records},
        "images": images,
    }


def build_single_view(out_dir, opened: dict, *, slot_spec=SV_SLOT,
                      recipe_id: str = SV_RECIPE_ID) -> dict:
    """The single-view recipe, at its NATIVE crop. No canvas, no pad.

    There is no tracked recipe for this shape — the run that produced
    the only solid this project has generated built its conditioning in
    a runtime fallback, not through the conditioning module — so it is
    composed here, in the file this lane owns, and no id is added to
    `conditioning.RECIPE_IDS`.

    `refill_holes=False` reproduces the RAW committed subject, which is
    what that fallback emitted. Colour outside the alpha is zeroed, so a
    consumer that ignores alpha still never sees backdrop.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slot, view = slot_spec
    view_record = C.frozen_view(opened, view, refill_holes=False)
    alpha = np.asarray(view_record["alpha"], dtype=bool)
    colour = (np.asarray(view_record["rgb"], dtype=np.uint8)
              * alpha[:, :, None])
    image = _slot_image(out_dir, recipe_id, slot, colour,
                        np.where(alpha, np.uint8(255), np.uint8(0)))
    return {
        "recipe_id": recipe_id,
        "what": ("ONE slot: the head close-up at its native crop, "
                 "alpha-cut with the committed subject mask, NOT placed "
                 "on a canvas and NOT padded"),
        "reference_authority": C.PRIMARY,
        "may_auto_promote": False,
        "canvas": None,
        "resampling_filter": None,
        "margin": None,
        "alpha_cut": True,
        "alpha_cut_reason": ("the committed AF-RC1G subject mask, "
                             "exactly as committed, interior holes NOT "
                             "refilled"),
        "accessory_matte": None,
        "reconstruction_note": S0_IS_NOT_A_GATE,
        "slots": {
            slot: {
                "source_view": view_record["view_id"],
                "source": "factory.rc1g.views (FROZEN), crop verbatim",
                "crop": view_record["crop"],
                "native_size": [view_record["crop"]["width"],
                                view_record["crop"]["height"]],
                "alpha_source": view_record["alpha_source"],
                "alpha_cut": True,
                "alpha_evidence": view_record["alpha_evidence"],
                "resized": None,
            }
        },
        "slots_absent": {name: C.SLOT_ABSENCE_REASONS[name]
                         for name in C.SLOTS if name != slot},
        "images": image and {slot: image},
    }


def recipe_digest(record: dict) -> str:
    """The whole declaration, its images' own hashes included."""
    return digest({k: v for k, v in record.items()
                   if k != "recipe_digest"})


def build_conditioning(out_dir, *, repo_root=None,
                       campaign: str = "afgen-n3-mesher-sweep") -> dict:
    """Every recipe this sweep needs, and the reference gate's proof.

    Only what a row consumes is built. The SECONDARY portrait is not
    read on any code path in this wave, so no recipe derived from it is
    emitted here.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opened = C.open_package(repo_root=repo_root, campaign=campaign)
    proof = {
        "door": ("factory.rc1.reference.build_package_from_manifest -> "
                 "design_target_views"),
        "package_digest": opened["package_digest"],
        "package_digest_note": (
            "rc1.reference records package['root'] as an ABSOLUTE path, "
            "so this digest is a function of WHERE it was computed. Two "
            "byte-identical packages built in different worktrees do "
            "not share it. Compare field by field, never by this number "
            "alone."),
        "excluded_hashes": list(opened["excluded_hashes"]),
        "excluded_proven_absent": True,
        "assets_never_globbed": True,
        "secondary_portrait_used": False,
        "secondary_portrait_note": (
            "The SECONDARY head portrait is NOT an input on any row in "
            "this wave and no recipe derived from it is built here. "
            "This wave moves the mesher, not the reference."),
    }
    recipes = {
        MV_RECIPE_ID: build_multi_view(out_dir, opened),
        MV_FRONT_ONLY_RECIPE_ID: build_multi_view(
            out_dir, opened, slots=(MV_SLOTS[0],),
            recipe_id=MV_FRONT_ONLY_RECIPE_ID),
        SV_RECIPE_ID: build_single_view(out_dir, opened),
    }
    for record in recipes.values():
        record["reference_gate"] = dict(proof)
        record["recipe_digest"] = recipe_digest(record)

    document = {
        "schema_version": MESHSWEEP_VERSION,
        "campaign": campaign,
        "rights": dict(opened["rights"]),
        "rights_note": (
            "TWO SEPARATE GATES. Authorisation to run a generator on "
            "our own source art says nothing about whether the produced "
            "character may be sold. A high similarity score never "
            "overrides the originality constraint."),
        "green_trap": ("no step in this module thresholds hue. The "
                       "eyes, tiara gems, necklace pendant and smoke "
                       "are all saturated green and are not separable "
                       "by colour."),
        "recipes": recipes,
    }
    path = out_dir / "recipes.json"
    _write_json(path, document)
    return document


def verify_control_conditioning(document: dict, *,
                                expected=None) -> dict:
    """Did the rebuild reproduce the champion's conditioning BYTES?

    This is the first half of the hard gate and it is cheap: it costs
    no GPU and it fails before a checkpoint is loaded.
    """
    expected = dict(expected or N2C_SLOT_SHA256)
    images = document["recipes"][MV_RECIPE_ID]["images"]
    per_slot, matched = {}, True
    for slot in sorted(set(expected) | set(images)):
        actual = images.get(slot, {}).get("sha256")
        want = expected.get(slot)
        ok = actual is not None and actual == want
        matched = matched and ok
        per_slot[slot] = {"expected": want, "actual": actual,
                          "match": ok}
    return {
        "gate": "N3-M0 CONDITIONING",
        "hard": True,
        "matched": matched,
        "slots": per_slot,
        "why_hard": (
            "N2 recorded image_sha256 per slot at generation time. "
            "Rebuilt from the same tracked code against the same "
            "tracked masks, the bytes must be identical or the sweep is "
            "comparing rows the model did not see the same way."),
    }


# =====================================================================
# 4. The generator — addressed by a name the caller supplies
# =====================================================================

#: The provider submodules this driver needs, by their neutral roles.
_PROVIDER_MODULES = ("provider", "runtime_env", "weights", "licence")

#: The batch entry point inside a provider's runtime directory. Named
#: as a role, not as a product.
BATCH_SCRIPT = "generate_batch.py"


def resolve_provider(name: str):
    """Import a provider package's modules, by a caller-supplied name.

    No provider name is spelled in this file. `factory.generation.
    registry` resolves a provider the same way — by the directory name
    under `providers/` — and this function refuses an unknown name
    rather than falling back to whichever package happens to be loaded.
    """
    from factory.generation import registry

    if name not in registry.available_names():
        raise MeshSweepError(
            f"no generation provider named {name!r}; available: "
            f"{list(registry.available_names())}")
    package = f"{registry.PROVIDERS_PACKAGE}.{name}"
    modules = {}
    for role in _PROVIDER_MODULES:
        try:
            modules[role] = importlib.import_module(f"{package}.{role}")
        except ImportError as exc:
            raise MeshSweepError(
                f"provider {name!r} carries no {role!r} module: {exc}"
            ) from exc
    return modules


def probe_backends(modules, names, *, timeout: float = 300.0) -> dict:
    """Does an OPTIONAL third-party backend import in the runtime?

    Probed once, cheaply, BEFORE a row is spent on it. A surface
    extractor that is a registered key but whose compiled backend is
    absent fails at EXTRACTION — after a full diffusion pass — so
    finding out by running the row costs roughly two minutes of GPU for
    a one-line answer.

    `names` is supplied by the CALLER, and is the name of a third-party
    library rather than of any generator: this module never learns which
    extractor needs which backend, it only reports whether a named
    module imports. No checkpoint is loaded and the GPU is not touched.
    """
    runtime_env = modules["runtime_env"]
    script = (
        "import json, sys\n"
        "out = {}\n"
        "for name in json.loads(sys.argv[1]):\n"
        "    try:\n"
        "        __import__(name)\n"
        "        out[name] = True\n"
        "    except Exception as exc:\n"
        "        out[name] = '%s: %s' % (type(exc).__name__, exc)\n"
        "print(json.dumps(out))\n")
    names = sorted(set(names))
    proc = subprocess.run(
        [str(runtime_env.runtime_python()), "-c", script,
         json.dumps(names)],
        capture_output=True, text=True, timeout=timeout)
    parsed = None
    for line in reversed((proc.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
            except ValueError:
                continue
            break
    return {
        "requested": names,
        "returncode": proc.returncode,
        "importable": parsed,
        "stderr_tail": (proc.stderr or "")[-2000:],
        "method": ("attempted the import in the isolated runtime "
                   "interpreter, without loading a checkpoint and "
                   "without touching the GPU"),
    }


def backend_verdict(probe: dict, setting: str, backend: str) -> dict:
    """Can a setting whose backend is `backend` produce a mesh here?

    A setting the pipeline ACCEPTS but whose backend will not import is
    REFUSED with the exact reason, and that refusal is a result: the row
    stays on the ledger carrying why it did not run, and no other
    variable is silently substituted for it.
    """
    state = (probe.get("importable") or {}).get(backend)
    if state is True:
        return {"setting": setting, "backend": backend, "usable": True,
                "reason": f"{backend!r} imports in the isolated runtime"}
    if state is None:
        return {"setting": setting, "backend": backend, "usable": None,
                "reason": (f"the probe did not report on {backend!r}: "
                           f"{probe.get('stderr_tail')}")}
    return {
        "setting": setting,
        "backend": backend,
        "usable": False,
        "reason": (f"the value {setting!r} needs the third-party "
                   f"backend {backend!r}, which does not import in the "
                   f"isolated runtime: {state}. Construction of that "
                   f"extractor raises, and it raises AFTER a full "
                   f"diffusion pass, so the row is refused before the "
                   f"GPU is spent on it."),
        "import_error": state,
    }


# =====================================================================
# 5. Requests — pure, so the wiring is testable with no GPU
# =====================================================================

def generation_requests(rows, document: dict, recipe_dir,
                        candidates_dir) -> list:
    """One runtime request per row. No side effects, no GPU, no model."""
    recipe_dir = Path(recipe_dir)
    candidates_dir = Path(candidates_dir)
    requests = []
    for row in rows:
        # `resolved_params` refuses an UNBOUND replicate row, and it is
        # called first on purpose: a row that does not yet know which
        # row it replicates must not reach a recipe lookup and fail
        # there with a KeyError that names nothing useful.
        params = resolved_params(row)
        if row["conditioning"] not in document["recipes"]:
            raise MeshSweepError(
                f"{row['id']} asks for conditioning "
                f"{row['conditioning']!r}, which this run did not "
                f"build; available: {sorted(document['recipes'])}")
        recipe = document["recipes"][row["conditioning"]]
        out_glb = candidates_dir / row["id"] / f"{row['id']}.glb"
        request = {
            "id": row["id"],
            "seed": int(row["seed"]),
            "images": C.conditioning_spec(recipe, recipe_dir),
            "output_glb": str(out_glb),
        }
        request.update(params)
        requests.append(request)
    return requests


def _write_json(path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False,
                   default=str) + "\n",
        encoding="utf-8", newline="\n")
    return path


def run_rows(rows, document, *, modules, recipe_dir, candidates_dir,
             task_id: str, lease_root=DEFAULT_LEASE_ROOT,
             env_report=None, timeout: float = 5400.0,
             lease_timeout: float = 1800.0) -> dict:
    """Generate every row in ONE model load, under ONE held lease.

    The lease is taken around the whole batch and released on EVERY
    exit path, including the exceptional ones. `gpu_lease_taken` is
    recorded on each candidate because it cannot be reconstructed
    afterwards.
    """
    provider = modules["provider"]
    runtime_env = modules["runtime_env"]
    weights = modules["weights"]
    licence = modules["licence"]

    if env_report is None:
        env_report = runtime_env.probe_environment()
    if not env_report.get("gate_passed"):
        raise MeshSweepError(
            f"STEP ZERO failed: {env_report.get('reason')}")

    lock = weights.load_lock()
    models_root = runtime_env.weights_root().parent
    entry = weights.model_entry(lock, provider.MODEL_KEY)
    model_root = provider.model_root_for(entry, models_root)
    problems = weights.verify_model(lock, provider.MODEL_KEY, model_root)
    if problems:
        raise MeshSweepError(
            "the weights on disk contradict the lock: "
            + "; ".join(problems))

    requests = generation_requests(rows, document, recipe_dir,
                                   candidates_dir)
    for request in requests:
        Path(request["output_glb"]).parent.mkdir(parents=True,
                                                 exist_ok=True)
    payload = {
        "model_root": str(model_root),
        "subfolder": provider.DEFAULT_SUBFOLDER,
        "use_safetensors": provider._weight_format(
            entry, provider.DEFAULT_SUBFOLDER),
        "defaults": dict(BASELINE_PARAMS),
        "requests": requests,
    }

    lease = GpuLease(task_id, root=Path(lease_root),
                     note="AF-NEURAL N3 mesher sweep")
    started = time.time()
    lease_taken = False
    try:
        lease.acquire(timeout=lease_timeout)
        lease_taken = True
        batch = runtime_env.run_script(BATCH_SCRIPT, payload,
                                       timeout=timeout)
        batch["lease_held_during_generation"] = bool(lease.held)
    finally:
        released = lease.release() if lease_taken else False
    batch["gpu_lease"] = {
        "taken": lease_taken,
        "released": released,
        "root": str(lease_root),
        "task_id": task_id,
        "why_it_matters": (
            "The single accelerator slot has one holder across every "
            "session on this machine. A run that skips the lease is not "
            "faster, it is unserialized."),
    }
    batch["wall_seconds"] = round(time.time() - started, 3)
    batch["environment"] = runtime_env.environment_quartet(env_report)
    batch["compute_capability"] = env_report.get("compute_capability")

    weight_digests = weights.weights_digests(lock, provider.MODEL_KEY)
    table = rows_by_id(rows)
    candidates = {}
    for record in batch.get("records", []):
        row_id = record.get("id")
        row = table.get(row_id)
        if row is None:
            continue
        recipe = document["recipes"][row["conditioning"]]
        full = {
            **record,
            "candidate_id": row_id,
            "row": {k: v for k, v in row.items()},
            "recipe_id": recipe["recipe_id"],
            "recipe_digest": recipe["recipe_digest"],
            "reference_authority": recipe["reference_authority"],
            "may_auto_promote": recipe["may_auto_promote"],
            "conditioning_image_sha256": {
                slot: image["sha256"]
                for slot, image in sorted(recipe["images"].items())},
            "seed": int(row["seed"]),
            "mesh_sha256": record.get("glb_sha256"),
            "mesh_bytes": record.get("glb_bytes"),
            "generator_params": resolved_params(row),
            "generator_params_digest": provider.params_digest(
                {**provider.DEFAULT_PARAMS, **resolved_params(row)}),
            "weights_digests": weight_digests,
            "gpu_lease_taken": lease_taken,
            "licence_key": licence.LICENCE_KEY,
            "commercial_use_cleared": licence.COMMERCIAL_USE_CLEARED,
            "usable_as_training_data": licence.USABLE_AS_TRAINING_DATA,
            "usable_as_training_data_reason": licence.VERBATIM_CLAUSES[
                "training_prohibition"],
            "run_environment": runtime_env.environment_quartet(
                env_report),
            "compute_capability": env_report.get("compute_capability"),
            "excluded_views_proven_absent":
                recipe["reference_gate"]["excluded_hashes"],
            "batch_loaded_once": True,
            "deterministic": False,
            "deterministic_note": (
                "Neural output is NOT deterministic and is never "
                "described as such. This candidate is pinned by "
                "mesh_sha256 + seed + weights_digests + "
                "generator_params_digest."),
            "generated_utc": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "approves": APPROVES,
        }
        _write_json(Path(candidates_dir) / row_id / f"{row_id}.json",
                    full)
        candidates[row_id] = full
    batch["candidates"] = sorted(candidates)
    return {"batch": batch, "candidates": candidates}


# =====================================================================
# 6. Solidity, measured at generation time
# =====================================================================

#: Operator statements, recorded as STATED and never as measured. Real
#: neural output does not resolve its own axes: the importer refuses on
#: measurement alone, exactly as it did at N1 and N2.
STATED_FRONT = "-Y"
STATED_UP = "+Z"


def solidity(glb_path, *, stated_front: str = STATED_FRONT,
             stated_up: str = STATED_UP, chunk: int = MC.WALL_CHUNK) -> dict:
    """Every solidity number this wave argues from, in ONE place.

    `factory.generation.meshclean` is committed and public; it is CALLED
    here and not reimplemented. Millimetres come from the head-frame
    scale, which is a STATED ASSUMPTION about a head-only candidate's
    size and is carried alongside every figure that depends on it.
    """
    outcome = MC.analyse(glb_path, stated_front=stated_front,
                         stated_up=stated_up, chunk=chunk)
    record = outcome["record"]
    thin = record.get("thin_sheet") or {}
    frame = record.get("head_frame") or {}
    scale = frame.get("scale")
    verts = outcome["verts"]
    extent = float((verts.max(axis=0) - verts.min(axis=0)).max())

    def mm(value):
        if value is None or scale is None:
            return None
        return round(float(value) * float(scale) * 1000.0, 4)

    connectivity = record.get("connectivity") or {}
    return {
        "source": str(glb_path),
        "source_sha256": record.get("source_sha256"),
        "meshclean_version": record.get("meshclean_version"),
        "units": {
            "mesh_units": "the generator's own normalized box",
            "mm": ("mesh units x head_frame.scale x 1000. The scale is "
                   "a STATED ASSUMPTION — a head-only candidate carries "
                   "no stature evidence, so it is scaled to the "
                   "procedural champion's measured head height — and "
                   "every mm figure inherits it."),
            "scale": scale,
            "scale_basis": frame.get("scale_basis"),
            "frame_confidence": frame.get("confidence"),
            "stated_front": stated_front,
            "stated_up": stated_up,
            "stated_axes_note": (
                "OPERATOR STATEMENTS, not measurements. They downgrade "
                "the frame to ESTIMATED."),
        },
        "frame_resolved": bool(frame.get("resolved")),
        "frame_refused": frame.get("refused"),
        "longest_extent_mesh_units": extent,
        "longest_extent_mm": mm(extent),
        # SCALE-FREE, and therefore available on EVERY row including the
        # ones whose axis frame the importer refuses. A millimetre
        # figure needs a resolved frame; a ratio does not, and the
        # question "is this a membrane or a solid" is a question about
        # the ratio. The published 10 mm floor restated on a ~476 mm
        # candidate is 0.021 here; the threshold is NOT moved, only
        # expressed in the units that survive a refused frame.
        "mean_wall_over_longest_extent": (
            float(thin["mean_wall_from_volume"]) / extent
            if thin.get("mean_wall_from_volume") is not None and extent
            else None),
        "median_thickness_over_longest_extent": (
            float(thin["median_thickness"]) / extent
            if thin.get("median_thickness") is not None and extent
            else None),
        "scale_free_note": (
            "`*_over_longest_extent` divide by the candidate's OWN "
            "longest extent, so they need no frame, no stated axis and "
            "no head-height assumption. They are how a row whose frame "
            "was refused stays comparable instead of becoming UNKNOWN."),
        "mean_wall_from_volume_mesh_units": thin.get(
            "mean_wall_from_volume"),
        "mean_wall_from_volume_mm": mm(thin.get("mean_wall_from_volume")),
        "mean_wall_definition": (
            "2V/A. For a closed thin shell this IS the mean wall "
            "thickness and it needs no neighbour search. Valid only for "
            "a closed, coherently wound surface."),
        "median_thickness_mesh_units": thin.get("median_thickness"),
        "median_thickness_mm": mm(thin.get("median_thickness")),
        "median_thickness_definition": (
            "the median of the per-face ray-cast wall measurement, over "
            "the faces where a facing wall was found within the search "
            "distance. An INDEPENDENT method from 2V/A; they are "
            "reported together so they can disagree in public."),
        "thin_area_fraction": thin.get("thin_area_fraction"),
        "thin_area_definition": (
            f"the share of total surface AREA whose wall is under "
            f"{MC.DEFAULT_WALL_FRACTION:.0%} of the mesh's longest "
            f"extent. THIN IS NOT TORN: an ear pinna is also a thin "
            f"wall, so this is an UPPER BOUND."),
        "max_thickness_searched_mm": mm(thin.get("max_thickness_searched")),
        "vertex_components": connectivity.get("vertex_components"),
        "vertex_components_definition": (
            "connected components of the VERTEX adjacency graph: two "
            "faces are in one component when a path of shared VERTICES "
            "joins them."),
        "manifold_edge_shells": connectivity.get("manifold_edge_shells"),
        "manifold_edge_shells_definition": (
            "components of the FACE adjacency graph across edges shared "
            "by exactly two faces. A pile of zero-area triangles at a "
            "non-manifold pinch raises this count without there being "
            "another shell, which is why both counts are quoted."),
        "definitions_differ": connectivity.get("definitions_differ"),
        "degenerate_faces": connectivity.get("degenerate_faces"),
        "boundary_edges": (record.get("largest_component_boundary_loops")
                           or {}).get("boundary_edges"),
        "boundary_loops": (record.get("largest_component_boundary_loops")
                           or {}).get("loops"),
        "non_manifold_edges": (record.get("inspection") or {}).get(
            "non_manifold_edges"),
        "is_watertight": (record.get("inspection") or {}).get(
            "is_watertight"),
        "loose_area_fraction": (record.get("cull") or {}).get(
            "removed_area_fraction"),
        "regions": record.get("regions"),
        "full_record": record,
    }


def _ear_band_thin_share(measured: dict):
    regions = measured.get("regions") or {}
    band = (regions.get("bands") or {}).get("ear_band") or {}
    return band.get("thin_share")


# =====================================================================
# 6b. Boards — through the COMMITTED renderer, never a new one
# =====================================================================

#: The committed candidate renderer, relative to the repository root.
#: It is driven as a CLI, exactly as its own brief requires, and no
#: renderer is written here.
RENDER_CLI = Path("blender_scripts") / "authoring" / \
    "afgen_candidate_render.py"

#: The four boards this lane must produce. They are `required_outputs`,
#: not prose: a board that exists only as a sentence in a report is the
#: invisible-progress hole this wave exists to close.
BOARD_VIEWS = ("sheet_front", "sheet_closeup", "sheet_profile",
               "sheet_three_quarter")


def render_boards(pairs, out_dir, *, repo_root=None, model_id: str,
                  weights_digest: str, seed: str,
                  stated_front: str = STATED_FRONT,
                  stated_up: str = STATED_UP,
                  timeout: float = 3600.0) -> dict:
    """Boards for `(title, glb_path)` pairs, through the committed CLI.

    Two recorded traps are avoided here rather than rediscovered.

    First, the renderer is invoked through a bootstrap that puts the
    REPOSITORY ROOT on `sys.path` ahead of everything: a script run BY
    PATH puts its own directory at `sys.path[0]`, an editable install of
    `factory` then wins the import, and the boards would be a picture
    produced by somebody else's code.

    Second, `normalize()` refuses these candidates on measurement alone,
    so the operator-stated axes are passed in the `=` form — a
    space-separated value beginning with a hyphen is read by argparse as
    a flag — and they are recorded as STATED, never as measured.

    No camera is fitted, adjusted or selected: the renderer consumes the
    ACCEPTED pose cameras and nothing else, `fits_in_frame` is reported
    faithfully, and a board that does not contain every vertex says so.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    script = (root / RENDER_CLI).resolve()
    argv = ["--out", str(out_dir.resolve()),
            "--model-id", model_id,
            "--weights-digest", weights_digest,
            "--seed", str(seed),
            "--usable-as-training-data", "false",
            "--subject-kind", "HEAD_LIKE",
            f"--assume-front={stated_front}",
            f"--assume-up={stated_up}"]
    for title, glb in pairs:
        argv += ["--glb", str(Path(glb).resolve()), "--title", title]
    bootstrap = (
        "import sys, runpy\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "sys.argv = [sys.argv[2]] + sys.argv[3:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n")
    proc = subprocess.run(
        [sys.executable, "-c", bootstrap, str(root), str(script)] + argv,
        capture_output=True, text=True, timeout=timeout, cwd=str(root))
    manifest_path = out_dir / "render_manifest.json"
    if proc.returncode != 0 or not manifest_path.is_file():
        raise MeshSweepError(
            f"the committed renderer failed (rc={proc.returncode}).\n"
            f"--- stdout tail ---\n{proc.stdout[-2000:]}\n"
            f"--- stderr tail ---\n{proc.stderr[-3000:]}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def publish_boards(source_dir, boards_dir) -> dict:
    """Copy a stage's four boards to the lane's required-output path.

    Each stage keeps its OWN directory and its own manifest, untouched.
    `boards/` always carries the newest complete set, so the lane's
    required outputs exist from the earliest stage onward rather than
    only at the end.
    """
    source_dir, boards_dir = Path(source_dir), Path(boards_dir)
    boards_dir.mkdir(parents=True, exist_ok=True)
    published = {}
    for view in BOARD_VIEWS:
        src = source_dir / f"{view}.png"
        if not src.is_file():
            raise MeshSweepError(f"the renderer produced no {src.name}")
        dst = boards_dir / f"{view}.png"
        dst.write_bytes(src.read_bytes())
        published[view] = {"from": str(src), "sha256": file_digest(dst)}
    _write_json(boards_dir / "published_from.json",
                {"source": str(source_dir), "boards": published,
                 "note": ("boards/ carries the NEWEST stage. Each "
                          "stage's own directory and manifest are kept "
                          "unaltered beside it.")})
    return published


# =====================================================================
# 7. The ledger
# =====================================================================

def ledger_row(row: dict, candidate: dict | None, measured: dict | None,
               *, refused: dict | None = None) -> dict:
    """One sweep row: what moved, what came out, and how solid it is.

    Anything not measured is `None`, never a plausible default. Absence
    of evidence is not success.
    """
    candidate = candidate or {}
    measured = measured or {}
    mesh = candidate.get("mesh") or {}
    return {
        "candidate_id": row["id"],
        "moves": row.get("moves"),
        "isolates": row.get("isolates"),
        "compare_to": row.get("compare_to"),
        "replicates": row.get("replicates"),
        "replicates_why": row.get("replicates_why"),
        "conditioning_recipe": row.get("conditioning"),
        "conditioning_slots": sorted(
            candidate.get("conditioning_image_sha256") or {}),
        "conditioning_image_sha256":
            candidate.get("conditioning_image_sha256"),
        "recipe_digest": candidate.get("recipe_digest"),
        "seed": row.get("seed"),
        "generator_params": (candidate.get("generator_params")
                             or (dict(row["params"] and
                                      {**BASELINE_PARAMS, **row["params"]})
                                 if row.get("params") is not None
                                 else None)),
        "generator_params_digest": candidate.get(
            "generator_params_digest"),
        "refused": bool(refused),
        "refused_reason": (refused or {}).get("reason"),
        "refused_evidence": (refused or {}).get("evidence"),
        "ok": bool(candidate.get("ok")) if candidate else False,
        "error": candidate.get("error"),
        "mesh_sha256": candidate.get("mesh_sha256"),
        "mesh_bytes": candidate.get("mesh_bytes"),
        "vertices": mesh.get("vertices"),
        "faces": mesh.get("faces"),
        "generate_seconds": candidate.get("generate_seconds"),
        "peak_vram_bytes": candidate.get("peak_vram_bytes"),
        "gpu_lease_taken": candidate.get("gpu_lease_taken"),
        "usable_as_training_data": candidate.get(
            "usable_as_training_data"),
        "commercial_use_cleared": candidate.get("commercial_use_cleared"),
        "solidity": {
            "mean_wall_from_volume_mm": measured.get(
                "mean_wall_from_volume_mm"),
            "median_thickness_mm": measured.get("median_thickness_mm"),
            "thin_area_fraction": measured.get("thin_area_fraction"),
            "ear_band_thin_share": _ear_band_thin_share(measured),
            "longest_extent_mm": measured.get("longest_extent_mm"),
            "vertex_components": measured.get("vertex_components"),
            "manifold_edge_shells": measured.get("manifold_edge_shells"),
            "boundary_edges": measured.get("boundary_edges"),
            "non_manifold_edges": measured.get("non_manifold_edges"),
            "is_watertight": measured.get("is_watertight"),
            "loose_area_fraction": measured.get("loose_area_fraction"),
            "scale": (measured.get("units") or {}).get("scale"),
        } if measured else None,
        "deterministic": False,
        "deterministic_note": (
            "Neural output is NOT deterministic and is never described "
            "as such. This row is pinned by mesh_sha256 + seed + "
            "weights digests + generator_params_digest."),
    }


def refusal_for(row: dict, probe: dict) -> dict | None:
    """Why this row will not be generated, from PROBED evidence only.

    A row is refused when the value it moves needs a backend the probe
    found absent. The refusal carries the verbatim import error, and the
    row stays on the ledger: a refused row is a result, and substituting
    a different variable for it would quietly destroy the one thing the
    row was for.
    """
    verdicts = (probe or {}).get("verdicts") or {}
    for key, value in (row.get("params") or {}).items():
        verdict = verdicts.get(str(value))
        if verdict is None or verdict.get("usable") is not False:
            continue
        return {
            "reason": verdict["reason"],
            "moved_setting": key,
            "moved_value": value,
            "evidence": {"probe_method": probe.get("method"),
                         "importable": probe.get("importable")},
        }
    return None


def assemble_rows(rows, *, candidates_dir, probe: dict) -> list:
    """The ledger's rows, read off disk. Nothing is invented here."""
    candidates_dir = Path(candidates_dir)
    assembled = []
    for row in rows:
        refused = refusal_for(row, probe)
        candidate = measured = None
        record_path = candidates_dir / row["id"] / f"{row['id']}.json"
        solidity_path = (candidates_dir / row["id"]
                         / f"{row['id']}_solidity.json")
        if record_path.is_file():
            candidate = json.loads(record_path.read_text("utf-8"))
        if solidity_path.is_file():
            measured = json.loads(solidity_path.read_text("utf-8"))
        assembled.append(ledger_row(row, candidate, measured,
                                    refused=refused))
    return assembled


def write_ledger(path, rows, *, held_fixed: dict, recipes: dict,
                 gates: dict, notes: dict) -> dict:
    """The ledger the Lead attributes every visible difference from."""
    document = {
        "schema_version": SWEEP_LEDGER_VERSION,
        "meshsweep_version": MESHSWEEP_VERSION,
        "held_fixed": dict(held_fixed),
        "held_fixed_note": (
            "CONDITIONING is held at the champion's on every row whose "
            "stated variable is not the view set, and the generator "
            "baseline is the champion's. This is a controlled test of "
            "the MESHER and of the view set; moving anything else at "
            "the same time would confound every comparison."),
        "one_variable_per_row": True,
        "one_variable_per_row_note": (
            "Each row names the row it is compared against and differs "
            "from it on exactly one axis; the check is "
            "meshsweep.check_one_variable_per_row and it runs before "
            "any GPU time is spent."),
        "no_hidden_aggregate": (
            "There is no blended solidity score, no ranking and no PASS "
            "in this ledger. Any ranking must go through a weighting "
            "the caller names and owns."),
        "originality": (
            "A higher similarity score NEVER overrides an originality "
            "constraint. Nothing here promotes anything, approves a "
            "head, or clears a character."),
        "gates": dict(gates),
        "recipes": {
            recipe_id: {
                "recipe_digest": recipe["recipe_digest"],
                "reference_authority": recipe["reference_authority"],
                "may_auto_promote": recipe["may_auto_promote"],
                "what": recipe["what"],
                "alpha_cut": recipe["alpha_cut"],
                "canvas": recipe["canvas"],
                "slots": sorted(recipe["images"]),
                "image_sha256": {slot: image["sha256"] for slot, image
                                 in sorted(recipe["images"].items())},
            }
            for recipe_id, recipe in sorted(recipes.items())},
        "notes": dict(notes),
        "approves": APPROVES,
        "rows": list(rows),
    }
    _write_json(path, document)
    return document


# =====================================================================
# 8. CLI
# =====================================================================

def _add_common(parser):
    parser.add_argument("--out-root", required=True,
                        help="the lane's output namespace; no build "
                             "location is baked into tracked code")
    parser.add_argument("--repo-root", default=None)


def main(argv: list | None = None) -> int:   # pragma: no cover - CLI
    parser = argparse.ArgumentParser(
        description="AF-NEURAL N3 lane A: the mesher sweep. Approves "
                    "nothing.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cond = sub.add_parser("conditioning",
                            help="build the recipes and check the "
                                 "control's bytes. No GPU.")
    _add_common(p_cond)

    p_probe = sub.add_parser("probe",
                             help="probe an optional third-party "
                                  "backend. No checkpoint, no GPU.")
    _add_common(p_probe)
    p_probe.add_argument("--provider", required=True)
    p_probe.add_argument("--backend", action="append", default=[],
                         metavar="SETTING=MODULE",
                         help="the caller states which setting needs "
                              "which third-party module, e.g. "
                              "`--backend dmc=diso`. This module never "
                              "learns that mapping for itself.")

    p_gen = sub.add_parser("generate", help="generate rows under the "
                                            "GPU lease")
    _add_common(p_gen)
    p_gen.add_argument("--provider", required=True)
    p_gen.add_argument("--task-id", required=True)
    p_gen.add_argument("rows", nargs="+")
    p_gen.add_argument("--replicates", default=None,
                       help="bind the replicate rows to this row id")
    p_gen.add_argument("--replicates-why", default=None)
    p_gen.add_argument("--timeout", type=float, default=5400.0)

    p_measure = sub.add_parser("measure", help="solidity for one .glb")
    _add_common(p_measure)
    p_measure.add_argument("rows", nargs="+")

    p_boards = sub.add_parser("boards",
                              help="boards through the COMMITTED "
                                   "renderer; publishes to boards/")
    _add_common(p_boards)
    p_boards.add_argument("rows", nargs="+")
    p_boards.add_argument("--stage", required=True,
                          help="this stage's own board directory")
    p_boards.add_argument("--model-id", default="UNKNOWN")
    p_boards.add_argument("--weights-digest", default="UNKNOWN")
    p_boards.add_argument("--seed", default=str(BASELINE_SEED))

    p_ledger = sub.add_parser("ledger",
                              help="assemble the sweep ledger from what "
                                   "is on disk. Invents nothing.")
    _add_common(p_ledger)
    p_ledger.add_argument("--replicates", default=None)
    p_ledger.add_argument("--replicates-why", default=None)
    p_ledger.add_argument("--notes-file", default=None,
                          help="JSON object of the lane's stated "
                               "findings; prose belongs to the worker, "
                               "not to this module")

    args = parser.parse_args(argv)
    out_root = Path(args.out_root)
    recipe_dir = out_root / "recipes"
    candidates_dir = out_root / "candidates"

    if args.command == "conditioning":
        document = build_conditioning(recipe_dir,
                                      repo_root=args.repo_root)
        gate = verify_control_conditioning(document)
        _write_json(out_root / "conditioning_gate.json", gate)
        print(json.dumps(gate, indent=2))
        return 0 if gate["matched"] else 1

    if args.command == "probe":
        pairs = {}
        for spec in args.backend:
            setting, _, backend = spec.partition("=")
            if not setting or not backend:
                parser.error(f"--backend takes SETTING=MODULE, got "
                             f"{spec!r}")
            pairs[setting] = backend
        modules = resolve_provider(args.provider)
        report = probe_backends(modules, pairs.values())
        report["verdicts"] = {
            setting: backend_verdict(report, setting, backend)
            for setting, backend in sorted(pairs.items())}
        _write_json(out_root / "backend_probe.json", report)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "generate":
        document = json.loads(
            (recipe_dir / "recipes.json").read_text("utf-8"))
        rows = ROWS
        if args.replicates:
            rows = bind_replicate_rows(
                rows, replicates=args.replicates,
                why=args.replicates_why or "bound from the CLI")
        check_one_variable_per_row(rows)
        table = rows_by_id(rows)
        selected = [table[name] for name in args.rows]
        modules = resolve_provider(args.provider)
        result = run_rows(selected, document, modules=modules,
                          recipe_dir=recipe_dir,
                          candidates_dir=candidates_dir,
                          task_id=args.task_id, timeout=args.timeout)
        _write_json(
            candidates_dir / f"batch_{'-'.join(args.rows)}.json",
            result["batch"])
        for row_id, candidate in sorted(result["candidates"].items()):
            mesh = candidate.get("mesh") or {}
            print(f"{row_id}: ok={candidate.get('ok')} "
                  f"sha={candidate.get('mesh_sha256')} "
                  f"verts={mesh.get('vertices')} "
                  f"faces={mesh.get('faces')} "
                  f"gen={candidate.get('generate_seconds')}s "
                  f"vram={candidate.get('peak_vram_bytes')} "
                  f"err={candidate.get('error')}")
        return 0 if result["batch"].get("ok") else 1

    if args.command == "measure":
        for row_id in args.rows:
            glb = candidates_dir / row_id / f"{row_id}.glb"
            measured = solidity(glb)
            _write_json(candidates_dir / row_id / f"{row_id}_solidity.json",
                        measured)
            print(f"{row_id}: 2V/A="
                  f"{measured['mean_wall_from_volume_mm']} mm  "
                  f"median={measured['median_thickness_mm']} mm  "
                  f"thin={measured['thin_area_fraction']}  "
                  f"comps={measured['vertex_components']}  "
                  f"shells={measured['manifold_edge_shells']}")
        return 0

    if args.command == "boards":
        pairs = [(row_id, candidates_dir / row_id / f"{row_id}.glb")
                 for row_id in args.rows]
        missing = [str(p) for _, p in pairs if not Path(p).is_file()]
        if missing:
            raise MeshSweepError(
                "no candidate mesh at: " + ", ".join(missing))
        stage_dir = out_root / args.stage
        manifest = render_boards(
            pairs, stage_dir, repo_root=args.repo_root,
            model_id=args.model_id, weights_digest=args.weights_digest,
            seed=args.seed)
        published = publish_boards(stage_dir, out_root / "boards")
        for key, per_view in sorted(
                (manifest.get("framing") or {}).items()):
            for view, report in sorted(per_view.items()):
                print(f"framing {key} {view}: "
                      f"fits_in_frame={report.get('fits_in_frame')} "
                      f"outside={report.get('vertices_outside')}")
        for view, entry in sorted(published.items()):
            print(f"board {view}: {entry['sha256'][:16]}")
        return 0

    if args.command == "ledger":
        document = json.loads(
            (recipe_dir / "recipes.json").read_text("utf-8"))
        rows = ROWS
        if args.replicates:
            rows = bind_replicate_rows(
                rows, replicates=args.replicates,
                why=args.replicates_why or "bound from the CLI")
        check_one_variable_per_row(rows)

        def _read(name):
            path = out_root / name
            return (json.loads(path.read_text("utf-8"))
                    if path.is_file() else {})

        probe = _read("backend_probe.json")
        gates = {
            "N3-M0_conditioning": _read("conditioning_gate.json"),
            "backend_probe": probe,
        }
        notes = (json.loads(Path(args.notes_file).read_text("utf-8"))
                 if args.notes_file else {})
        ledger = write_ledger(
            out_root / "sweep_ledger.json",
            assemble_rows(rows, candidates_dir=candidates_dir,
                          probe=probe),
            held_fixed=dict(BASELINE_PARAMS),
            recipes=document["recipes"], gates=gates, notes=notes)
        for entry in ledger["rows"]:
            solid = entry["solidity"] or {}
            print(f"{entry['candidate_id']:7s} "
                  f"refused={entry['refused']!s:5s} "
                  f"ok={entry['ok']!s:5s} "
                  f"2V/A={solid.get('mean_wall_from_volume_mm')} mm  "
                  f"thin={solid.get('thin_area_fraction')}  "
                  f"sha={(entry['mesh_sha256'] or '')[:12]}")
        return 0

    return 2


if __name__ == "__main__":   # pragma: no cover
    raise SystemExit(main())
