"""Shape generation -- runs INSIDE the isolated runtime interpreter.

SHAPE ONLY. This script never imports the texture/paint half of the
upstream package, and that is the single largest de-risk in this lane:
the two compiled C++/CUDA extensions behind every Windows failure story
(`custom_rasterizer`, `DifferentiableRenderer`) belong to the texture
path. A shape-only run never builds them.

Reads a JSON request on stdin, prints one JSON object as its last line.
Everything the dependency tree prints on import is therefore harmless.

What this script will NOT do:

* It will not silently fall back to CPU. A CPU fallback turns a 90
  second run into an overnight one that nobody is watching, and it
  produces a candidate whose recorded runtime is a lie.
* It will not describe its output as deterministic. Two runs at the same
  seed on the same weights are *expected* to match, but the artifact is
  pinned by hash + seed + model digest, not by a determinism claim.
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


def main() -> None:
    request = json.loads(sys.stdin.read() or "{}")
    out = {"ok": False, "error": None, "stage": "start"}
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

        model_root = request["model_root"]
        subfolder = request["subfolder"]
        seed = int(request["seed"])
        steps = int(request.get("steps", 50))
        guidance = float(request.get("guidance_scale", 5.0))
        octree = int(request.get("octree_resolution", 380))
        chunks = int(request.get("num_chunks", 20000))
        mc_algo = request.get("mc_algo", "mc")
        out_glb = request["output_glb"]

        out["stage"] = "load_images"
        images, image_notes = load_conditioning(request["images"])
        out["conditioning"] = image_notes
        if not images:
            out["error"] = "no conditioning views were supplied"
            print(json.dumps(out))
            return

        out["stage"] = "from_pretrained"
        torch.cuda.reset_peak_memory_stats()
        load_started = time.time()
        load_kwargs = {"subfolder": subfolder, "device": "cuda"}
        # Only stated when the caller knows which weight format is on
        # disk. Asserting safetensors for a checkpoint that ships as
        # .ckpt turns a working load into a confusing file-not-found.
        if request.get("use_safetensors") is not None:
            load_kwargs["use_safetensors"] = bool(
                request["use_safetensors"])
        pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            model_root, **load_kwargs)
        out["load_seconds"] = round(time.time() - load_started, 3)
        out["load_kwargs"] = {k: str(v) for k, v in load_kwargs.items()}

        out["stage"] = "generate"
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
        # Upstream types this as List[List[Trimesh]] while its own demo
        # indexes it once. Unwrap until we hold a mesh rather than
        # trusting either, because the failure mode is an unhelpful
        # AttributeError several lines later.
        mesh = result
        depth = 0
        while isinstance(mesh, (list, tuple)):
            if not mesh:
                out["error"] = "the pipeline returned an empty result"
                print(json.dumps(out))
                return
            mesh = mesh[0]
            depth += 1
        out["result_nesting_depth"] = depth
        out["generate_seconds"] = round(time.time() - gen_started, 3)
        out["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())

        # Export FIRST. Everything below is description, and losing a
        # generated mesh because a metadata call raised would throw away
        # minutes of GPU time for a number nobody needed.
        out["stage"] = "export"
        os.makedirs(os.path.dirname(out_glb) or ".", exist_ok=True)
        mesh.export(out_glb)

        out["stage"] = "describe"
        vertices = getattr(mesh, "vertices", None)
        faces = getattr(mesh, "faces", None)
        described = {
            "vertices": int(len(vertices)) if vertices is not None else None,
            "faces": int(len(faces)) if faces is not None else None,
        }
        # Each of these can fail independently on a mesh with unusual
        # topology, or without an optional graph engine installed. An
        # unmeasurable property is UNKNOWN, with no value -- never a
        # plausible-looking default.
        for key, compute in (
            ("bounds", lambda: [[float(v) for v in row]
                                for row in mesh.bounds.tolist()]),
            ("extents", lambda: [float(v) for v in mesh.extents.tolist()]),
            ("is_watertight", lambda: bool(mesh.is_watertight)),
            ("components",
             lambda: int(len(mesh.split(only_watertight=False)))),
        ):
            try:
                described[key] = compute()
            except Exception as exc:
                described[key] = None
                described.setdefault("unmeasurable", {})[key] = (
                    f"{type(exc).__name__}: {exc}")
        out["mesh"] = described
        out["glb_sha256"] = sha256_of(out_glb)
        out["glb_bytes"] = os.path.getsize(out_glb)
        out["output_glb"] = out_glb
        out["params_used"] = {
            "seed": seed, "steps": steps, "guidance_scale": guidance,
            "octree_resolution": octree, "num_chunks": chunks,
            "mc_algo": mc_algo, "subfolder": subfolder,
            "conditioning_roles": sorted(images),
        }
        out["deterministic"] = False
        out["deterministic_note"] = (
            "Neural output is not deterministic and is never described "
            "as such. This artifact is pinned by glb_sha256 + seed + "
            "weights digests, the way a non-reproducible .blend is "
            "pinned by a structural fingerprint.")
        out["elapsed_seconds"] = round(time.time() - started, 3)
        out["stage"] = "done"
        out["ok"] = True
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()[-6000:]
        out["elapsed_seconds"] = round(time.time() - started, 3)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
