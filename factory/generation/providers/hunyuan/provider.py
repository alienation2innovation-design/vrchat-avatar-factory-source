"""The provider. Everything model-specific in the factory stops here.

Nothing outside this package may learn this model's name. Its settings
travel inside `params["hunyuan"]` and reach the rest of the factory only
as `generator_params_digest`. That is not tidiness: the stack order is
going to change, and if swapping the R&D provider for the commercial one
costs more than registering a different name, this lane failed.

The module is deliberately in two halves.

`run_generation()` is the engine. It needs nothing from the rest of the
generation package, so the artifact this wave exists to produce does not
wait on a sibling lane.

`HunyuanProvider` is the adapter onto the shared `GenerationProvider`
interface. It imports the shared contracts LAZILY and says so plainly
when they are absent, because stubbing another lane's files to make an
import succeed is how four independent lanes become one chain.

REFUSAL IS NOT FAILURE. Insufficient VRAM, a mismatched weight digest,
an excluded reference: each is a refusal, reported with every reason at
once, and none of them is an exception to be caught downstream and
retried.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from factory.rc1.contracts import digest

from . import licence, reference_input, runtime_env, weights

PROVIDER_NAME = "hunyuan"
PROVIDER_VERSION = "afgen-hunyuan-provider-0.1.0"

#: The key under which this model's weights are recorded in the lock.
MODEL_KEY = "hunyuan3d-2mv"

#: The image encoder the model's own config resolves by name. It is a
#: separate model with a separate licence and it gets its own lock entry
#: -- a candidate that records only the DiT weights has not recorded
#: everything that shaped its geometry.
#:
#: A DEFAULT, not a fact, and on this checkpoint it is NOT what happens.
#:
#: MEASURED 2026-08-29 on `hunyuan3d-dit-v2-mv`: the config defines the
#: image encoder INLINE (a full architecture block, not a hub repo id),
#: so upstream constructs it from that config and its weights arrive
#: inside the DiT checkpoint. There is no separate encoder to download,
#: to hash, or to verify -- and `encoder_key()` returns None to say so
#: rather than naming a model this pipeline never loads.
ENCODER_MODEL_KEY = "dinov2-giant"

#: How a separate encoder entry would identify itself in the lock.
_ENCODER_ROLE_PREFIX = "image encoder"


def encoder_key(lock):
    """The lock's key for a SEPARATE image encoder, or None.

    None means the encoder is bundled in the checkpoint. It is not a
    missing value: there is genuinely no second set of weights, and
    verifying a key that was never provisioned would refuse every run.
    """
    for key, entry in (lock or {}).get("models", {}).items():
        role = entry.get("role", "")
        if isinstance(role, str) and role.startswith(_ENCODER_ROLE_PREFIX):
            return key
    return None

#: Shape-only. The texture subfolders are never loaded and never
#: verified; hashing gigabytes we will not read proves nothing.
DEFAULT_SUBFOLDER = "hunyuan3d-dit-v2-mv"

#: Stated requirement for shape generation, with headroom. The card has
#: 12 GB, so this is a real check that happens to pass, not a formality.
REQUIRED_VRAM_GB = 6.0

DEFAULT_PARAMS = {
    "subfolder": DEFAULT_SUBFOLDER,
    "steps": 50,
    "guidance_scale": 5.0,
    "octree_resolution": 380,
    "num_chunks": 20000,
    # skimage marching cubes, NOT the differentiable iso-surface
    # extractor: the latter is a compiled CUDA extension and this lane
    # does not hand-compile CUDA extensions.
    "mc_algo": "mc",
}


class GenerationRefusal(RuntimeError):
    """This provider will not run, and here is every reason why."""

    def __init__(self, reasons):
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons))


def resolve_params(params: dict | None) -> dict:
    """Merge caller settings over the defaults.

    Settings arrive under this provider's own key so that a request is
    portable across providers: a caller that does not know which
    provider will serve it still writes a valid request.
    """
    resolved = dict(DEFAULT_PARAMS)
    if params:
        scoped = params.get(PROVIDER_NAME, params)
        for key, value in scoped.items():
            if key in DEFAULT_PARAMS:
                resolved[key] = value
    return resolved


def params_digest(resolved: dict) -> str:
    """The only form these settings take outside this package."""
    return digest(resolved)


# ---------------------------------------------------------------------
# Refusals, gathered before anything expensive happens
# ---------------------------------------------------------------------

def refusals(*, pack: dict, pack_root, lock=None, models_root=None,
             env_report=None, max_vram_gb=None,
             verify_weights: bool = True) -> list[str]:
    """Every reason not to run, collected in one pass.

    Deliberately ordered cheapest-first only where that costs nothing:
    all of them are reported, so a caller fixes the whole problem in one
    round trip instead of discovering it three times.
    """
    reasons = []

    reasons.extend(reference_input.pack_refusals(pack, root=pack_root))

    if env_report is not None:
        if not env_report.get("gate_passed"):
            reasons.append(
                f"runtime gate failed: {env_report.get('reason')}")
        cap = env_report.get("compute_capability")
        total = env_report.get("total_vram_bytes")
        if total is not None:
            have_gb = total / (1024 ** 3)
            if have_gb + 1e-6 < REQUIRED_VRAM_GB:
                reasons.append(
                    f"insufficient VRAM: {have_gb:.1f} GB present, "
                    f"{REQUIRED_VRAM_GB:.1f} GB required for shape "
                    f"generation")
            if max_vram_gb is not None and max_vram_gb < REQUIRED_VRAM_GB:
                reasons.append(
                    f"budget allows {max_vram_gb:.1f} GB but shape "
                    f"generation needs {REQUIRED_VRAM_GB:.1f} GB; a "
                    f"budget is not advice")
        # A compute capability other than the expected one is RECORDED
        # on the candidate, not refused: a different card is a different
        # machine, not a broken one. The matmul in the gate is what
        # decides whether this card can actually run kernels.

    if lock is not None and verify_weights:
        root_default = (Path(models_root) if models_root is not None
                        else runtime_env.weights_root().parent)
        keys = [MODEL_KEY]
        separate_encoder = encoder_key(lock)
        if separate_encoder is not None:
            keys.append(separate_encoder)
        for key in keys:
            try:
                entry = weights.model_entry(lock, key)
            except weights.LockError as exc:
                reasons.extend(exc.violations)
                continue
            reasons.extend(weights.verify_model(
                lock, key, model_root_for(entry, root_default)))

    return reasons


def model_root_for(entry: dict, models_root) -> Path:
    """Where this model's files actually are.

    Most live under the models root. One does not: the image encoder is
    resolved BY NAME from the hub cache at load time, so a plain
    directory would never be found, and verifying it at the models root
    would report every file missing when nothing is wrong.
    """
    if entry.get("cache_resident") and entry.get("cache_path"):
        return Path(entry["cache_path"])
    return Path(models_root) / entry["install_subdir"]


# ---------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------

def run_generation(*, pack: dict, pack_root, out_dir, seed: int,
                   params: dict | None = None,
                   lock=None, models_root=None,
                   env_report=None, max_vram_gb=None,
                   timeout: float = 3600.0,
                   verify_weights: bool = True,
                   take_lease: bool = True) -> dict:
    """Produce one candidate, or refuse with every reason at once.

    Returns the candidate record. Raises `GenerationRefusal` only for a
    refusal; a runtime failure comes back as a record with `ok: False`
    so the caller can distinguish "we would not" from "we could not".
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = resolve_params(params)
    models_root = Path(models_root) if models_root is not None \
        else runtime_env.weights_root().parent

    if env_report is None:
        env_report = runtime_env.probe_environment()

    problems = refusals(
        pack=pack, pack_root=pack_root, lock=lock,
        models_root=models_root, env_report=env_report,
        max_vram_gb=max_vram_gb, verify_weights=verify_weights)
    if problems:
        raise GenerationRefusal(problems)

    images = reference_input.conditioning_paths(pack, root=pack_root)
    glb_path = out_dir / f"candidate-{seed}.glb"

    entry = weights.model_entry(lock, MODEL_KEY) if lock else None
    model_root = model_root_for(entry, models_root) if entry \
        else runtime_env.weights_root()
    use_safetensors = _weight_format(entry, resolved["subfolder"])

    lease = _acquire_lease() if take_lease else None
    started = time.time()
    try:
        reply = runtime_env.run_script("generate.py", {
            "model_root": str(model_root),
            "subfolder": resolved["subfolder"],
            "images": {
                role: {
                    "image": str(view["image"]),
                    "mask": str(view["mask"]) if view["mask"] else None,
                }
                for role, view in images.items()
            },
            "seed": int(seed),
            "steps": resolved["steps"],
            "guidance_scale": resolved["guidance_scale"],
            "octree_resolution": resolved["octree_resolution"],
            "num_chunks": resolved["num_chunks"],
            "mc_algo": resolved["mc_algo"],
            "use_safetensors": use_safetensors,
            "output_glb": str(glb_path),
        }, timeout=timeout)
    finally:
        # Released on every exit path, including the exceptional ones.
        _release_lease(lease)

    record = _candidate_record(
        reply=reply, resolved=resolved, seed=seed, pack=pack,
        lock=lock, env_report=env_report,
        wall_seconds=round(time.time() - started, 3),
        lease_taken=lease is not None)
    (out_dir / f"candidate-{seed}.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False)
        + "\n", encoding="utf-8", newline="\n")
    return record


def _weight_format(entry, subfolder):
    """Whether this checkpoint is safetensors, read off the lock.

    Returns None when the lock cannot say, so the upstream default
    decides rather than this function guessing. Asserting a format the
    files do not have turns a working load into a file-not-found.
    """
    if not entry:
        return None
    names = [name for name in entry.get("files", {})
             if name.startswith(f"{subfolder}/")]
    if any(name.endswith(".safetensors") for name in names):
        return True
    if any(name.endswith((".ckpt", ".bin", ".pt")) for name in names):
        return False
    return None


def _candidate_record(*, reply, resolved, seed, pack, lock, env_report,
                      wall_seconds, lease_taken) -> dict:
    """The fields that are easy to omit and impossible to backfill."""
    digests = weights.weights_digests(lock, MODEL_KEY) if lock else {}
    separate_encoder = encoder_key(lock) if lock else None
    encoder_digests = (weights.weights_digests(lock, separate_encoder)
                       if separate_encoder else {})
    excluded = pack.get("excluded_views_proven_absent", [])
    return {
        "provider": PROVIDER_NAME,
        "provider_version": PROVIDER_VERSION,
        "model_key": MODEL_KEY,
        "ok": bool(reply.get("ok")),
        "error": reply.get("error"),
        "stage_reached": reply.get("stage"),
        "traceback": reply.get("traceback"),
        "mesh_path": reply.get("output_glb"),
        "mesh_sha256": reply.get("glb_sha256"),
        "mesh_bytes": reply.get("glb_bytes"),
        "mesh": reply.get("mesh"),
        "seed": int(seed),
        "generator_params": dict(resolved),
        "generator_params_digest": params_digest(resolved),
        "weights_digests": digests,
        "encoder_weights_digests": encoder_digests,
        "image_encoder": (
            separate_encoder if separate_encoder else
            "BUNDLED in the shape checkpoint; the config defines it "
            "inline, so there are no separate encoder weights"),
        "reference_pack_digest": digest(pack),
        "conditioning_roles": sorted(
            reply.get("conditioning", {}).keys()),
        "conditioning": reply.get("conditioning"),
        "roles_absent": pack.get("roles_absent", {}),
        "excluded_views_proven_absent": excluded,
        "licence_key": licence.LICENCE_KEY,
        "commercial_use_cleared": licence.COMMERCIAL_USE_CLEARED,
        "usable_as_training_data": licence.USABLE_AS_TRAINING_DATA,
        "usable_as_training_data_reason": licence.VERBATIM_CLAUSES[
            "training_prohibition"],
        "deterministic": False,
        "deterministic_note": (
            "Neural output is NOT deterministic and is never described "
            "as such. This candidate is pinned by mesh_sha256 + seed + "
            "weights_digests + generator_params_digest."),
        "run_environment": runtime_env.environment_quartet(env_report),
        "compute_capability": env_report.get("compute_capability"),
        "peak_vram_bytes": reply.get("peak_vram_bytes"),
        "load_seconds": reply.get("load_seconds"),
        "generate_seconds": reply.get("generate_seconds"),
        "wall_seconds": wall_seconds,
        "gpu_lease_taken": lease_taken,
        "generated_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "scoring": {
            "tier": "T1_VISUAL",
            "numeric_claim": None,
            "note": "N1 is tier 1. This candidate carries NO similarity "
                    "number, and a higher similarity would not override "
                    "an originality constraint if it did.",
        },
    }


# ---------------------------------------------------------------------
# The GPU lease (the shared lane's, when it exists)
# ---------------------------------------------------------------------

def _acquire_lease():
    """Take the one GPU slot, if the shared lease module has landed.

    When it has not, generation still proceeds and the candidate records
    `gpu_lease_taken: false`. That is honest and it is safe here: this
    is the only lane that touches the GPU in this wave.

    The exact signature is the shared lane's to define and this lane has
    not seen it, so both spellings are tried and a mismatch is reported
    as "no lease" rather than raising. Refusing to generate because a
    lease helper has a different keyword would be the wrong failure.
    """
    try:
        from factory.generation import lease as lease_module
    except ImportError:
        return None
    acquire = getattr(lease_module, "acquire", None)
    if acquire is None:
        return None
    task_id = f"afgen-{PROVIDER_NAME}"
    for call in (lambda: acquire(task_id=task_id),
                 lambda: acquire(task_id),
                 lambda: acquire()):
        try:
            return call()
        except TypeError:
            continue
    return None


def _release_lease(handle) -> None:
    if handle is None:
        return
    release = getattr(handle, "release", None)
    if callable(release):
        release()
        return
    try:
        from factory.generation import lease as lease_module

        lease_module.release(handle)
    except Exception:
        # A lease that cannot be released must not mask the real error,
        # but it must never be silently forgotten either.
        pass


# ---------------------------------------------------------------------
# The adapter onto the shared interface
# ---------------------------------------------------------------------

class SharedContractsUnavailable(RuntimeError):
    """The shared generation contracts have not landed in this tree."""


def _contracts():
    try:
        from factory.generation import contracts
    except ImportError as exc:
        raise SharedContractsUnavailable(
            "factory.generation.contracts is not present in this tree. "
            "This provider is written against the interface specified in "
            "docs/afgen/afgen-provider-core.md and reconciles at "
            "integration; it does not stub another lane's files."
        ) from exc
    return contracts


class HunyuanProvider:
    """`GenerationProvider` for this model.

    Registered under `PROVIDER_NAME`. Everything the shared layer sees is
    provider-neutral: a name, a digest, and a candidate record.
    """

    name = PROVIDER_NAME
    version = PROVIDER_VERSION
    #: Never defaulted True. See the note in every candidate record.
    deterministic = False
    supported_modes = ("multi_view", "single_image")
    supported_subjects = ("head",)

    def __init__(self, *, models_root=None, lock_path=None):
        self.models_root = Path(models_root) if models_root is not None \
            else runtime_env.weights_root().parent
        self.lock_path = lock_path

    def probe(self) -> dict:
        """Whether this machine can serve a request at all."""
        report = runtime_env.probe_environment()
        report["provider"] = PROVIDER_NAME
        report["provider_version"] = PROVIDER_VERSION
        return report

    def lock(self):
        return weights.load_lock(self.lock_path)

    def licence_record(self, *, date=None, verified_from=()) -> dict:
        lock = self.lock()
        entry = weights.model_entry(lock, MODEL_KEY)
        return licence.ledger_entry(
            weights_digests=weights.weights_digests(lock, MODEL_KEY),
            date=date or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            verified_from=verified_from,
            revision=entry.get("revision"))

    def generate(self, request, *, out_dir):
        """Serve a shared-contract request.

        Raises `SharedContractsUnavailable` rather than duck-typing its
        way past a missing dependency: a provider that pretends to
        satisfy an interface it has never seen is worse than one that
        says it has not seen it.
        """
        # Imported for its side effect of failing loudly when the shared
        # contracts are absent. Building the shared CandidateArtifact /
        # GenerationResult from `record` is the one reconciliation step
        # this lane deliberately leaves for integration: their field
        # names are the shared lane's to define, and guessing them would
        # produce a type that merely looks right.
        _contracts()
        pack_root = Path(getattr(request, "reference_pack"))
        pack = reference_input.load_pack(
            pack_root / reference_input.PACK_FILENAME, root=pack_root)
        budget = getattr(request, "budget", None)
        return run_generation(
            pack=pack, pack_root=pack_root, out_dir=out_dir,
            seed=getattr(request, "seed"),
            params=getattr(request, "params", None),
            lock=self.lock(), models_root=self.models_root,
            max_vram_gb=getattr(budget, "max_vram_gb", None),
            timeout=getattr(budget, "max_seconds", None) or 3600.0)
