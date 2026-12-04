"""BATCH shape generation -- runs INSIDE the isolated runtime interpreter.

SHAPE ONLY, exactly like its one-shot sibling `generate.py`: neither
script ever imports the texture/paint half of the upstream package, so
neither ever builds the two compiled CUDA extensions behind every
Windows failure story.

WHY THIS IS A NEW FILE AND NOT AN EDIT TO `generate.py`

`generate.py` is one-shot: one stdin request, one `from_pretrained`,
one mesh, exit. Six candidates that way reload a 4.9 GB checkpoint six
times -- measured at ~18 s of load plus ~29 s of process and export
overhead per run, roughly 4.7 minutes of ~15.5 spent reloading a model
that never changed.

The fix is additive on purpose. `runtime_env.run_script(name, payload)`
resolves any script in this directory, so a new sibling needs no change
to any existing file, and:

1. `generate.py` belongs to another task, and this project does not let
   two tasks own one file;
2. and this is the reason that matters -- `generate.py` produced the
   only neural meshes this project has, every existing test drives it,
   and it is the CONTROL ROW of the sweep this script exists to run.
   Leaving it untouched keeps the control byte-identical **by
   construction rather than by discipline**. A refactor that "obviously"
   preserves behaviour is exactly how a control row stops being a
   control.

The duplication below is therefore correct, not laziness: `generate.py`
is a stdin-driven script and not a library, and importing it would
couple the control to the experiment.

WHAT THIS SCRIPT WILL NOT DO

* It will not silently fall back to CPU.
* It will not describe its output as deterministic. Two runs at the
  same seed on the same weights are *expected* to match, and this
  script reseeds per request so that a batch of six and six single runs
  agree -- but the artifact is pinned by hash + seed + model digest,
  never by a determinism claim.
* It will not lose the records of the requests that succeeded because a
  later one failed. Each request is caught individually and every
  record is printed in the one reply.
"""

import hashlib
import json
import os
import sys
import time
import traceback


def sha256_of(path):
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def load_conditioning(spec):
    """Load each conditioning view as RGBA with a real alpha channel.

    `spec` maps role -> {"image": path, "mask": path or None}. A view
    that arrives with its own alpha is used as-is; a view that arrives
    with a separate single-channel mask is composed here, in the one
    interpreter that has an imaging library.

    If a view ends up fully opaque, that is RECORDED rather than
    repaired. A cut invented at the last moment is exactly the failure
    that teaches the model the character has a rectangle of concept
    sheet welded to his shoulder.
    """
    from PIL import Image

    images, notes = {}, {}
    for role, entry in sorted(spec.items()):
        image_path = entry["image"] if isinstance(entry, dict) else entry
        mask_path = entry.get("mask") if isinstance(entry, dict) else None

        img = Image.open(image_path).convert("RGBA")
        source = "own alpha channel"
        if mask_path:
            mask = Image.open(mask_path).convert("L").resize(
                img.size, Image.NEAREST)
            rgb = Image.new("RGB", img.size, (0, 0, 0))
            rgb.paste(img.convert("RGB"), mask=mask)
            img = rgb.convert("RGBA")
            img.putalpha(mask)
            source = "separate single-channel mask, composed here"

        alpha = img.getchannel("A")
        lo, hi = alpha.getextrema()
        opaque = sum(1 for value in alpha.getdata() if value > 127)
        notes[role] = {
            "image_path": str(image_path),
            "image_sha256": sha256_of(image_path),
            "mask_path": str(mask_path) if mask_path else None,
            "alpha_source": source,
            "size": list(img.size),
            "alpha_min": int(lo),
            "alpha_max": int(hi),
            "alpha_present": bool(lo < 255),
            "subject_coverage": round(
                opaque / float(img.size[0] * img.size[1]), 4),
        }
        images[role] = img
    return images, notes


def describe(mesh):
    """Everything about a mesh that can fail independently.

    Each property is computed in its own try: on unusual topology, or
    without an optional graph engine installed, any one of them can
    raise. An unmeasurable property is UNKNOWN, with no value -- never a
    plausible-looking default.
    """
    vertices = getattr(mesh, "vertices", None)
    faces = getattr(mesh, "faces", None)
    described = {
        "vertices": int(len(vertices)) if vertices is not None else None,
        "faces": int(len(faces)) if faces is not None else None,
    }
    for key, compute in (
        ("bounds", lambda: [[float(v) for v in row]
                            for row in mesh.bounds.tolist()]),
        ("extents", lambda: [float(v) for v in mesh.extents.tolist()]),
        ("is_watertight", lambda: bool(mesh.is_watertight)),
        ("components", lambda: int(len(mesh.split(only_watertight=False)))),
    ):
        try:
            described[key] = compute()
        except Exception as exc:
            described[key] = None
            described.setdefault("unmeasurable", {})[key] = (
                f"{type(exc).__name__}: {exc}")
    return described


def unwrap(result):
    """Upstream types its return as List[List[Trimesh]] while its own
    demo indexes it once. Unwrap until we hold a mesh rather than
    trusting either -- the failure mode otherwise is an unhelpful
    AttributeError several lines later."""
    mesh, depth = result, 0
    while isinstance(mesh, (list, tuple)):
        if not mesh:
            return None, depth
        mesh = mesh[0]
        depth += 1
    return mesh, depth


def run_one(pipeline, torch, request, defaults):
    """One request against an already-loaded pipeline.

    Reseeds from this request's own seed, so a batch of N and N single
    runs produce the same meshes: without the reseed, request k would
    inherit whatever RNG state request k-1 left behind and the batch
    would silently stop being comparable to the control.
    """
    record = {"id": request.get("id"), "ok": False, "error": None,
              "stage": "start"}
    started = time.time()
    try:
        seed = int(request["seed"])
        steps = int(request.get("steps", defaults.get("steps", 50)))
        guidance = float(request.get(
            "guidance_scale", defaults.get("guidance_scale", 5.0)))
        octree = int(request.get(
            "octree_resolution", defaults.get("octree_resolution", 380)))
        chunks = int(request.get(
            "num_chunks", defaults.get("num_chunks", 20000)))
        mc_algo = request.get("mc_algo", defaults.get("mc_algo", "mc"))
        out_glb = request["output_glb"]

        record["stage"] = "load_images"
        images, image_notes = load_conditioning(request["images"])
        record["conditioning"] = image_notes
        if not images:
            record["error"] = "no conditioning views were supplied"
            return record

        record["stage"] = "generate"
        torch.cuda.reset_peak_memory_stats()
        gen_started = time.time()
        generator = torch.manual_seed(seed)
        result = pipeline(
            image=images,
            num_inference_steps=steps,
            guidance_scale=guidance,
            octree_resolution=octree,
            num_chunks=chunks,
            generator=generator,
            output_type="trimesh",
            mc_algo=mc_algo,
        )
        mesh, depth = unwrap(result)
        if mesh is None:
            record["error"] = "the pipeline returned an empty result"
            return record
        record["result_nesting_depth"] = depth
        record["generate_seconds"] = round(time.time() - gen_started, 3)
        record["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())

        # Export FIRST. Everything below is description, and losing a
        # generated mesh because a metadata call raised would throw away
        # minutes of GPU time for a number nobody needed.
        record["stage"] = "export"
        os.makedirs(os.path.dirname(out_glb) or ".", exist_ok=True)
        mesh.export(out_glb)

        record["stage"] = "describe"
        record["mesh"] = describe(mesh)
        record["glb_sha256"] = sha256_of(out_glb)
        record["glb_bytes"] = os.path.getsize(out_glb)
        record["output_glb"] = out_glb
        record["params_used"] = {
            "seed": seed, "steps": steps, "guidance_scale": guidance,
            "octree_resolution": octree, "num_chunks": chunks,
            "mc_algo": mc_algo,
            "conditioning_roles": sorted(images),
        }
        record["deterministic"] = False
        record["deterministic_note"] = (
            "Neural output is not deterministic and is never described "
            "as such. This artifact is pinned by glb_sha256 + seed + "
            "weights digests, the way a non-reproducible .blend is "
            "pinned by a structural fingerprint.")
        record["stage"] = "done"
        record["ok"] = True
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()[-6000:]
    record["elapsed_seconds"] = round(time.time() - started, 3)
    return record


def main() -> None:
    request = json.loads(sys.stdin.read() or "{}")
    out = {"ok": False, "error": None, "stage": "start", "records": []}
    started = time.time()
    try:
        out["stage"] = "import_torch"
        import torch

        out["runtime"] = {
            "torch_version": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "gpu_name": None,
            "compute_capability": None,
        }
        if not torch.cuda.is_available():
            out["error"] = ("no CUDA device; this provider does not fall "
                            "back to CPU")
            print(json.dumps(out))
            return
        out["runtime"]["gpu_name"] = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        out["runtime"]["compute_capability"] = [int(cap[0]), int(cap[1])]
        props = torch.cuda.get_device_properties(0)
        out["runtime"]["total_vram_bytes"] = int(props.total_memory)

        out["stage"] = "import_pipeline"
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        requests = request.get("requests")
        if not isinstance(requests, list) or not requests:
            out["error"] = "payload carries no `requests` list"
            print(json.dumps(out))
            return
        seen = [entry.get("id") for entry in requests]
        if len(set(seen)) != len(seen) or any(x is None for x in seen):
            out["error"] = (f"every request needs a unique id; got "
                            f"{seen!r}")
            print(json.dumps(out))
            return

        out["stage"] = "from_pretrained"
        load_kwargs = {"subfolder": request["subfolder"], "device": "cuda"}
        # Only stated when the caller knows which weight format is on
        # disk. Asserting safetensors for a checkpoint that ships as
        # .ckpt turns a working load into a confusing file-not-found.
        if request.get("use_safetensors") is not None:
            load_kwargs["use_safetensors"] = bool(request["use_safetensors"])
        load_started = time.time()
        pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            request["model_root"], **load_kwargs)
        out["load_seconds"] = round(time.time() - load_started, 3)
        out["load_kwargs"] = {k: str(v) for k, v in load_kwargs.items()}
        out["loads"] = 1
        out["loads_avoided"] = max(0, len(requests) - 1)

        defaults = request.get("defaults") or {}
        out["stage"] = "generate"
        for entry in requests:
            # One request failing must not lose the records of the ones
            # that succeeded -- that is the whole reason a batch is
            # riskier than six processes, and the only thing that makes
            # it worth doing anyway.
            out["records"].append(run_one(pipeline, torch, entry, defaults))

        out["succeeded"] = sum(1 for r in out["records"] if r["ok"])
        out["failed"] = sum(1 for r in out["records"] if not r["ok"])
        out["elapsed_seconds"] = round(time.time() - started, 3)
        out["stage"] = "done"
        out["ok"] = out["succeeded"] > 0
        if out["failed"]:
            out["error"] = (f"{out['failed']} of {len(requests)} requests "
                            f"failed; their records carry the reason")
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()[-6000:]
        out["elapsed_seconds"] = round(time.time() - started, 3)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
