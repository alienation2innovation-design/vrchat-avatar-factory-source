"""The subprocess boundary between the factory and the neural runtime.

The factory's Python depends on `jsonschema` and nothing else, and it
stays that way: torch, CUDA and this model's dependency tree live in
their own interpreter, outside the repository, and are reached only by
running a script in that interpreter and reading its JSON back.

Nothing in this module imports torch. Nothing in this module may be
imported by a module that is not itself inside this provider package.

Locations are overridable so a different machine (or WSL2) can host the
runtime without a code change:

    AFGEN_HUNYUAN_RUNTIME   the venv root      default C:\\AF-Runtime\\afgen-hunyuan
    AFGEN_HUNYUAN_WEIGHTS   the weights root   default C:\\AF-Models\\hunyuan3d-2mv
    AFGEN_HUNYUAN_CODE      the upstream code  default <runtime>\\src

`probe_environment()` is STEP ZERO. It answers, with evidence, whether
this machine can run the model at all -- and a card that reports
`torch.cuda.is_available() == True` has NOT answered that question. The
sm_120 failure mode is a kernel launch error at first real use, so the
probe multiplies two 4096x4096 matrices and reads the result back.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

RUNTIME_SCRIPTS = Path(__file__).resolve().parent / "runtime"

#: The compute capability this machine's GPU must report. Blackwell.
REQUIRED_CAPABILITY = (12, 0)

#: A torch build for a card whose kernels the stock wheels omit.
REQUIRED_TORCH_CUDA_TAG = "cu128"


class RuntimeEnvError(RuntimeError):
    """The isolated runtime could not be reached or did not answer."""


def runtime_root() -> Path:
    return Path(os.environ.get(
        "AFGEN_HUNYUAN_RUNTIME", r"C:\AF-Runtime\afgen-hunyuan"))


def weights_root() -> Path:
    return Path(os.environ.get(
        "AFGEN_HUNYUAN_WEIGHTS", r"C:\AF-Models\hunyuan3d-2mv"))


def hf_home() -> Path:
    """The hub cache. Outside the repository, like the weights.

    Kept separate from `weights_root` because these are two different
    kinds of artifact: the model files we hashed into the lock, and the
    cache that an encoder named inside the model's own config resolves
    itself from.
    """
    override = os.environ.get("AFGEN_HUNYUAN_HF_HOME")
    if override:
        return Path(override)
    return weights_root().parent / "_hf-cache"


def code_root() -> Path:
    override = os.environ.get("AFGEN_HUNYUAN_CODE")
    if override:
        return Path(override)
    return runtime_root() / "src"


def runtime_python() -> Path:
    """The interpreter that owns torch. Never `sys.executable`."""
    root = runtime_root()
    for candidate in (root / "Scripts" / "python.exe", root / "bin" / "python"):
        if candidate.exists():
            return candidate
    raise RuntimeEnvError(
        f"no isolated runtime interpreter under {root}; expected "
        f"Scripts/python.exe (Windows) or bin/python (POSIX). Set "
        f"AFGEN_HUNYUAN_RUNTIME to the venv root.")


def runtime_available() -> bool:
    """True when the isolated interpreter exists. Does NOT mean the GPU
    works -- that is `probe_environment`."""
    try:
        runtime_python()
    except RuntimeEnvError:
        return False
    return True


def _child_env() -> dict:
    """The child's environment.

    The upstream package is put on PYTHONPATH rather than installed, so
    that nothing about it can leak into the factory's interpreter, and
    so that the exact source tree that produced a candidate is a path we
    recorded rather than a wheel we cannot inspect.
    """
    env = dict(os.environ)
    code = code_root()
    if code.exists():
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            str(code) + (os.pathsep + existing if existing else ""))
    env["HF_HOME"] = str(hf_home())
    # Upstream resolves a model path as
    # `join(HY3DGEN_MODELS, model_path, subfolder)`. We pass an absolute
    # path, which wins that join outright -- but pinning the base as well
    # means a relative path could only ever land inside our own weights
    # root, never in an unmanaged `~/.cache` copy we never hashed.
    env["HY3DGEN_MODELS"] = str(weights_root().parent)
    # Offline by default: a generation run must use the weights we
    # hashed, never quietly re-download a different revision. The fetch
    # scripts clear this for themselves; nothing else may.
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    return env


def run_script(script: str, payload: dict, *,
               timeout: float | None = None) -> dict:
    """Run one runtime script in the isolated interpreter.

    `payload` is delivered as JSON on stdin; the script's reply is the
    last line of stdout that parses as a JSON object. Anything the
    dependency tree prints to stdout on import -- and it prints a lot --
    is therefore harmless.
    """
    path = RUNTIME_SCRIPTS / script
    if not path.exists():
        raise RuntimeEnvError(f"runtime script {script!r} is missing at {path}")
    try:
        proc = subprocess.run(
            [str(runtime_python()), str(path)],
            input=json.dumps(payload),
            capture_output=True, text=True,
            env=_child_env(), timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeEnvError(
            f"runtime script {script!r} exceeded {timeout}s") from exc
    reply = _last_json_object(proc.stdout)
    if reply is None:
        raise RuntimeEnvError(
            f"runtime script {script!r} returned no JSON object "
            f"(exit {proc.returncode}).\n"
            f"--- stdout tail ---\n{proc.stdout[-4000:]}\n"
            f"--- stderr tail ---\n{proc.stderr[-4000:]}")
    reply.setdefault("returncode", proc.returncode)
    if proc.returncode != 0 and "error" not in reply:
        reply["error"] = f"exit {proc.returncode}"
    reply["stderr_tail"] = proc.stderr[-4000:]
    return reply


def _last_json_object(text: str):
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if not (line.startswith("{") and line.endswith("}")):
            continue
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def probe_environment(*, timeout: float = 600.0) -> dict:
    """STEP ZERO. Report the runtime quartet and whether the card works.

    Returns a record with `gate_passed` plus, always, the reason it did
    not. An unreachable runtime is reported, not raised, because "this
    machine cannot run the model" is a result the Lead needs in a file.
    """
    if not runtime_available():
        return {
            "gate": "STEP_ZERO",
            "gate_passed": False,
            "reason": "isolated runtime interpreter absent",
            "runtime_root": str(runtime_root()),
            "torch_version": None,
            "torch_cuda": None,
            "driver_version": None,
            "gpu_name": None,
            "compute_capability": None,
        }
    try:
        report = run_script("env_probe.py", {}, timeout=timeout)
    except RuntimeEnvError as exc:
        return {
            "gate": "STEP_ZERO",
            "gate_passed": False,
            "reason": str(exc),
            "runtime_root": str(runtime_root()),
            "torch_version": None,
            "torch_cuda": None,
            "driver_version": None,
            "gpu_name": None,
            "compute_capability": None,
        }
    report["gate"] = "STEP_ZERO"
    report["runtime_root"] = str(runtime_root())
    report["runtime_python"] = str(runtime_python())
    return report


def environment_quartet(report: dict) -> dict:
    """The four facts a candidate must carry to be evidence at all.

    A candidate that cannot say which runtime made it is not evidence,
    so absent facts are recorded as None and never as a plausible
    default.
    """
    return {
        "torch_version": report.get("torch_version"),
        "cuda_version": report.get("torch_cuda"),
        "driver_version": report.get("driver_version"),
        "gpu_name": report.get("gpu_name"),
    }


def host_python() -> dict:
    return {
        "executable": sys.executable,
        "version": sys.version.split()[0],
    }
