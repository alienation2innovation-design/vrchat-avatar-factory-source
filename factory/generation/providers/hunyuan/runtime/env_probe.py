"""STEP ZERO -- runs INSIDE the isolated runtime interpreter.

This file is never imported by the factory. It is executed by
`runtime_env.run_script` in the interpreter that owns torch, and it
prints one JSON object as its last line of stdout.

It exists because `torch.cuda.is_available()` is not evidence. On a
Blackwell (sm_120) card, a torch build without sm_120 kernels reports
availability happily and then raises at the first real kernel launch.
So this probe does a real 4096x4096 matmul and reads the result back to
the host, which is the cheapest operation that actually proves the
compiled kernels match the card.
"""

import json
import sys
import traceback


def main() -> None:
    out = {
        "gate_passed": False,
        "reason": None,
        "python_version": sys.version.split()[0],
        "torch_version": None,
        "torch_cuda": None,
        "cuda_available": None,
        "device_count": None,
        "gpu_name": None,
        "compute_capability": None,
        "total_vram_bytes": None,
        "driver_version": None,
        "matmul_ok": False,
        "matmul_checksum": None,
        "packages": {},
    }
    try:
        import torch
    except Exception as exc:
        out["reason"] = f"torch import failed: {type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()[-3000:]
        print(json.dumps(out))
        return

    out["torch_version"] = torch.__version__
    out["torch_cuda"] = torch.version.cuda

    try:
        out["cuda_available"] = bool(torch.cuda.is_available())
        out["device_count"] = int(torch.cuda.device_count())
    except Exception as exc:
        out["reason"] = f"cuda query failed: {type(exc).__name__}: {exc}"
        print(json.dumps(out))
        return

    if not out["cuda_available"] or not out["device_count"]:
        out["reason"] = "no CUDA device visible to this torch build"
        print(json.dumps(out))
        return

    try:
        out["gpu_name"] = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        out["compute_capability"] = [int(cap[0]), int(cap[1])]
        props = torch.cuda.get_device_properties(0)
        out["total_vram_bytes"] = int(props.total_memory)
    except Exception as exc:
        out["reason"] = f"device query failed: {type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()[-3000:]
        print(json.dumps(out))
        return

    # Driver version: torch does not expose it portably, so ask NVML.
    try:
        import ctypes

        nvml = ctypes.CDLL("nvml.dll") if sys.platform == "win32" \
            else ctypes.CDLL("libnvidia-ml.so.1")
        nvml.nvmlInit_v2()
        buf = ctypes.create_string_buffer(96)
        if nvml.nvmlSystemGetDriverVersion(buf, 96) == 0:
            out["driver_version"] = buf.value.decode()
    except Exception:
        out["driver_version"] = None  # UNKNOWN, never a guess

    # The part that actually decides the gate.
    try:
        a = torch.randn(4096, 4096, device="cuda")
        checksum = float((a @ a).sum().item())
        torch.cuda.synchronize()
        out["matmul_ok"] = True
        out["matmul_checksum"] = checksum
    except Exception as exc:
        out["reason"] = (
            f"cuda matmul failed on {out['gpu_name']} "
            f"(sm_{out['compute_capability'][0]}{out['compute_capability'][1]}) "
            f"with torch {out['torch_version']} / cuda {out['torch_cuda']}: "
            f"{type(exc).__name__}: {exc}")
        out["traceback"] = traceback.format_exc()[-3000:]
        print(json.dumps(out))
        return

    for name in ("torchvision", "diffusers", "transformers", "trimesh",
                 "numpy", "skimage", "scipy", "safetensors",
                 "huggingface_hub", "einops", "omegaconf", "PIL", "cv2",
                 "accelerate", "onnxruntime"):
        try:
            mod = __import__(name)
            out["packages"][name] = getattr(mod, "__version__", "unknown")
        except Exception:
            pass

    out["gate_passed"] = True
    out["reason"] = "ok"
    print(json.dumps(out))


if __name__ == "__main__":
    main()
