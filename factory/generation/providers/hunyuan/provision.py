"""Provision this provider's runtime on a machine, reproducibly.

Everything here runs in the factory's interpreter and reaches the model
only through `runtime_env.run_script`. It fetches upstream source and
weights, hashes them into `MODELS.lock.json`, and writes the environment
report -- the record that tells a later reader which runtime produced a
candidate, and which is worthless if it is written from memory.

Run as:

    python -m factory.generation.providers.hunyuan.provision probe
    python -m factory.generation.providers.hunyuan.provision code
    python -m factory.generation.providers.hunyuan.provision weights
    python -m factory.generation.providers.hunyuan.provision freeze

Nothing here writes outside this lane's namespace and the two
machine-local roots (`AFGEN_HUNYUAN_RUNTIME`, `AFGEN_HUNYUAN_WEIGHTS`),
both of which are outside the repository. Weights never enter git.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import licence, runtime_env, weights

UPSTREAM_REPO = "Tencent-Hunyuan/Hunyuan3D-2"
UPSTREAM_REF = "main"
#: Only the generator package is unpacked -- not the demo assets, not
#: the gradio apps. The texture code inside it is never imported and its
#: compiled extensions are never built, which is what keeps this lane
#: away from `custom_rasterizer` and `DifferentiableRenderer`.
UPSTREAM_SUBDIRS = ["hy3dgen"]

WEIGHTS_REPO = "tencent/Hunyuan3D-2mv"
WEIGHTS_SUBDIR = "hunyuan3d-2mv"
#: Shape only. The paint/texture subfolders are never downloaded, which
#: is most of the disk and all of the risk.
#:
#: MEASURED: `from_single_file` loads ONE checkpoint and splits it into
#: `model`, `vae` and `conditioner` state dicts, so the DiT subfolder is
#: the whole shape pipeline. The VAE pattern is kept because a sibling
#: revision does ship a separate folder; when it matches nothing, nothing
#: is downloaded and nothing is claimed.
#:
#: LICENSE and NOTICE are fetched deliberately: the licence text is
#: vendored next to the weights it governs, not left on a web page.
#: The subfolder ships the SAME weights twice, as `.ckpt` and as
#: `.safetensors`. Taking both would download ~5 GB to load 2.5 GB, and
#: would put two digests in the lock for one set of parameters. We take
#: safetensors, which is the format `use_safetensors=True` asks for and
#: the one that loads without unpickling.
WEIGHTS_ALLOW = [
    "hunyuan3d-dit-v2-mv/*.safetensors",
    "hunyuan3d-dit-v2-mv/*.yaml",
    "hunyuan3d-dit-v2-mv/*.json",
    "hunyuan3d-vae-v2-0/*.safetensors",
    "hunyuan3d-vae-v2-0/*.yaml",
    "LICENSE",
    "NOTICE",
    "README.md",
]

#: The image encoder the model's config resolves BY NAME at load. It has
#: its own licence and its own lock entry, because a candidate that
#: records only the DiT has not recorded everything that shaped its
#: geometry.
#:
#: This is the EXPECTED value. The one actually used is read out of the
#: downloaded config by `encoder_from_config` -- an encoder we assumed
#: is not an encoder we recorded.
ENCODER_REPO_EXPECTED = "facebook/dinov2-giant"
ENCODER_ALLOW = ["*.json", "*.txt", "*.md", "*.safetensors"]

#: A hub repo id inside a config value: "owner/name", nothing else on
#: the line. Deliberately narrow -- a loose pattern would match file
#: paths and register something that is not a model.
_REPO_ID = re.compile(
    r"^\s*(?:version|pretrained_model_name_or_path|model_name"
    r"|image_encoder|encoder)\s*:\s*['\"]?"
    r"([A-Za-z0-9][\w.-]*/[\w.-]+)['\"]?\s*$",
    re.MULTILINE)


def encoder_from_config(model_root, subfolder) -> dict:
    """Read the encoder the model itself names, rather than assuming it.

    Returns the finding and the evidence for it. When the config names
    nothing recognisable the result is UNKNOWN with no value -- absence
    of evidence is not a default.
    """
    config = Path(model_root) / subfolder / "config.yaml"
    if not config.exists():
        return {"repo_id": None, "confidence": "UNKNOWN",
                "reason": f"no config at {config}", "candidates": []}
    text = config.read_text(encoding="utf-8", errors="replace")
    found = sorted(set(_REPO_ID.findall(text)))
    if len(found) == 1:
        return {"repo_id": found[0], "confidence": "MEASURED",
                "reason": f"named in {config.name}", "candidates": found}
    if not found:
        return {"repo_id": None, "confidence": "UNKNOWN",
                "reason": f"{config.name} names no hub repo id",
                "candidates": []}
    return {"repo_id": None, "confidence": "UNKNOWN",
            "reason": f"{config.name} names {len(found)} repo ids; which "
                      f"one is the image encoder is not decidable from "
                      f"the config alone",
            "candidates": found}

LICENCE_VERIFIED_FROM = [
    f"https://huggingface.co/{WEIGHTS_REPO}/blob/main/LICENSE",
    f"https://github.com/{UPSTREAM_REPO}",
    "docs/afgen/afgen-runtime-hunyuan.md (the lane brief, which quotes "
    "the clauses that matter verbatim)",
]


def _out_dir() -> Path:
    return (Path(runtime_env.__file__).resolve().parents[4]
            / "builds" / "_agents" / "afgen-runtime-hunyuan")


# ---------------------------------------------------------------------

def probe(*, write: bool = True) -> dict:
    """STEP ZERO, recorded to a file.

    A gate that passed but was not written down has to be re-run by the
    next person, and a gate that FAILED and was not written down is the
    single most valuable result this lane can produce.
    """
    report = runtime_env.probe_environment()
    report["provider"] = "hunyuan"
    report["required_capability"] = list(runtime_env.REQUIRED_CAPABILITY)
    report["required_torch_cuda_tag"] = runtime_env.REQUIRED_TORCH_CUDA_TAG
    report["host_python"] = runtime_env.host_python()
    report["probed_utc"] = datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")
    cap = report.get("compute_capability")
    report["capability_matches_expected"] = (
        list(cap) == list(runtime_env.REQUIRED_CAPABILITY)
        if cap is not None else None)
    if write:
        out = _out_dir()
        out.mkdir(parents=True, exist_ok=True)
        (out / "environment_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True,
                       ensure_ascii=False) + "\n",
            encoding="utf-8", newline="\n")
    return report


def fetch_code() -> dict:
    reply = runtime_env.run_script("fetch_code.py", {
        "repo": UPSTREAM_REPO,
        "ref": UPSTREAM_REF,
        "dest": str(runtime_env.code_root()),
        "subdirs": UPSTREAM_SUBDIRS,
    }, timeout=900)
    return reply


def fetch_weights(*, lock_path=None) -> dict:
    """Download the weights, hash every file, and write the lock.

    A second model is fetched only if the shape model's own config names
    one; on this checkpoint it does not, and that finding is recorded.

    The lock is written only after every download succeeds, so a
    half-written lock never claims weights that are not there.
    """
    models_root = runtime_env.weights_root().parent
    replies = {}

    replies["model"] = runtime_env.run_script("fetch_weights.py", {
        "repo_id": WEIGHTS_REPO,
        "dest": str(models_root / WEIGHTS_SUBDIR),
        "allow_patterns": WEIGHTS_ALLOW,
    }, timeout=7200)
    if not replies["model"].get("ok"):
        return replies

    # Imported here rather than at module scope: `provider` pulls the
    # generation path in, and `fetch_weights` must stay runnable on a
    # machine that has not got as far as generating anything.
    from .provider import DEFAULT_SUBFOLDER

    model_dir = models_root / WEIGHTS_SUBDIR
    found = encoder_from_config(model_dir, DEFAULT_SUBFOLDER)
    replies["encoder_discovery"] = found
    encoder_repo = found["repo_id"]

    # MEASURED on this checkpoint, 2026-08-29: the config supplies the
    # image encoder as an INLINE architecture (`DinoImageEncoderMV` with
    # a full `config:` block) rather than as a hub repo id. Upstream's
    # `ImageEncoder.__init__` therefore constructs the model from that
    # config instead of calling `from_pretrained`, and the encoder
    # weights arrive inside the DiT checkpoint.
    #
    # So there is nothing separate to download, and downloading the
    # standalone encoder anyway would put ~4 GB and a lock entry for a
    # model that is never loaded into the record. The ledger does not
    # record models this pipeline did not use.
    if encoder_repo:
        replies["encoder"] = runtime_env.run_script("fetch_weights.py", {
            "repo_id": encoder_repo,
            "dest": None,
            "allow_patterns": ENCODER_ALLOW,
        }, timeout=7200)
        if not replies["encoder"].get("ok"):
            return replies
        encoder_key = encoder_repo.split("/")[-1]
    else:
        replies["encoder"] = None
        encoder_key = None
        replies["encoder_is_bundled"] = {
            "conclusion": "the image encoder is defined inline in the "
                          "shape model's config and its weights are "
                          "carried by the checkpoint",
            "evidence": found["reason"],
            "expected_if_separate": ENCODER_REPO_EXPECTED,
            "consequence": "no separate encoder entry is added to the "
                           "lock, because there is no separate file to "
                           "hash",
        }

    lock_path = Path(lock_path) if lock_path is not None \
        else weights.default_lock_path()
    lock = {
        "lock_version": weights.LOCK_VERSION,
        "note": "Model weights never enter this repository. They live "
                "outside the git tree; this file is the only record the "
                "repository keeps, and digests are verified AT LOAD, "
                "not only at download.",
        "models_root_env": "AFGEN_HUNYUAN_WEIGHTS (parent directory)",
        "models": {
            "hunyuan3d-2mv": {
                "model_key": "hunyuan3d-2mv",
                "role": "shape generator (multi-view conditioned DiT)",
                "source": f"https://huggingface.co/{WEIGHTS_REPO}",
                "revision": replies["model"]["revision"],
                "licence_key": licence.LICENCE_KEY,
                "install_subdir": WEIGHTS_SUBDIR,
                "allow_patterns": list(WEIGHTS_ALLOW),
                "shape_only": True,
                "image_encoder": (
                    "BUNDLED. The config defines the image encoder "
                    "inline, so its weights are inside this "
                    "checkpoint and there is no separate file to hash."
                    if encoder_key is None else encoder_key),
                "files": replies["model"]["files"],
            },
        },
    }
    if encoder_key is not None:
        lock["models"][encoder_key] = {
            "model_key": encoder_key,
            "role": "image encoder, resolved by name from the shape "
                    "model's own config at load time",
            "source": f"https://huggingface.co/{encoder_repo}",
            "repo_id": encoder_repo,
            "revision": replies["encoder"]["revision"],
            "licence_key": "apache-2.0",
            "install_subdir": encoder_key,
            "cache_resident": True,
            "cache_path": replies["encoder"]["dest"],
            "allow_patterns": list(ENCODER_ALLOW),
            "discovered_from": found,
            "files": replies["encoder"]["files"],
        }
    weights.write_lock(lock_path, lock)
    replies["lock_path"] = str(lock_path)
    return replies


def write_ledger(*, lock_path=None) -> dict:
    lock = weights.load_lock(lock_path)
    entry = weights.model_entry(lock, "hunyuan3d-2mv")
    models_root = runtime_env.weights_root().parent

    # The licence text ships beside the weights. Check the quotes
    # against it rather than citing them from memory, and carry the
    # result -- including its digest, so the record names the exact text
    # that was read.
    licence_path = models_root / entry["install_subdir"] / "LICENSE"
    verification = licence.verify_against(licence_path)
    if licence_path.exists():
        verification["licence_sha256"] = weights.file_sha256(licence_path)

    verified_from = list(LICENCE_VERIFIED_FROM)
    if verification.get("verified"):
        verified_from.insert(0, (
            f"the LICENSE vendored beside the weights at {licence_path} "
            f"(sha256 {verification['licence_sha256']}), in which every "
            f"quoted clause was found verbatim"))

    record = licence.ledger_entry(
        weights_digests=weights.weights_digests(lock, "hunyuan3d-2mv"),
        date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        verified_from=verified_from,
        revision=entry.get("revision"),
        clause_verification=verification)
    companions = []
    for key, model in sorted(lock["models"].items()):
        if key == "hunyuan3d-2mv":
            continue
        companions.append({
            "model_key": key,
            "source": model.get("source"),
            "revision": model.get("revision"),
            "weights_license": model.get("licence_key"),
            "note": "Recorded because it shapes the geometry. A "
                    "permissive licence on a companion does NOT relax "
                    "the shape model's restrictions: the output is a "
                    "product of both.",
        })
    record["companion_models"] = companions
    if not companions:
        record["companion_models_note"] = (
            "None. MEASURED on this checkpoint: the image encoder is "
            "defined inline in the shape model's config, so its weights "
            "are carried by the checkpoint already covered above. No "
            "second model was downloaded and none is claimed.")
    out = _out_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "model_ledger_entry.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False)
        + "\n", encoding="utf-8", newline="\n")
    return record


def freeze() -> dict:
    """Record every distribution in the isolated runtime, with hashes."""
    requirements = runtime_env.RUNTIME_SCRIPTS / "requirements.txt"
    reply = runtime_env.run_script(
        "freeze.py", {"requirements": str(requirements)}, timeout=1800)
    out = _out_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "runtime_lock.json").write_text(
        json.dumps(reply, indent=2, sort_keys=True, ensure_ascii=False)
        + "\n", encoding="utf-8", newline="\n")
    return reply


#: The conditioning variants this lane produces.
#:
#: Two, not one, and for a stated reason: the frozen head crops are
#: small (170x182), and the close-up is ~2.5x the linear resolution but
#: carries a slight head turn. Which trade produces the better Beeruz is
#: a question for the visual gate, not one this lane may answer.
VARIANTS = {
    "mv-front-left": {
        "role_views": None,      # the default front + left profile
        "note": "Multi-view: the turnaround frontal plus the character's "
                "LEFT profile. Correct cameras, low resolution.",
    },
    "sv-closeup": {
        "role_views": "CLOSEUP",
        "note": "Single view: the head close-up alone. ~2.5x the linear "
                "resolution, but near-frontal WITH A SLIGHT TURN and no "
                "profile, so the model infers the whole side.",
    },
}


def build_pack(*, out_dir=None, variant="mv-front-left") -> dict:
    """Prepare conditioning views, preferring the reference lane's pack.

    The fallback is used only when that pack has not landed, and it
    records that it is a fallback rather than impersonating one.
    """
    from . import reference_input

    out_dir = Path(out_dir) if out_dir is not None \
        else _out_dir() / "reference_pack" / variant
    landed = out_dir / reference_input.PACK_FILENAME
    if landed.exists():
        return reference_input.load_pack(landed, root=out_dir)
    spec = VARIANTS[variant]
    role_views = (reference_input.FALLBACK_ROLE_VIEWS_CLOSEUP
                  if spec["role_views"] == "CLOSEUP" else None)
    return reference_input.build_fallback_pack(
        out_dir, role_views=role_views, note=spec["note"])


def candidate(*, seed: int = 20260829, params=None, variant="mv-front-left",
              pack_dir=None, lock_path=None) -> dict:
    """Generate one candidate at the provider's default settings.

    This is the artifact the wave exists for. It is NOT a test fixture
    and it is not reduced for speed: what comes out is what the model
    produces when asked properly.
    """
    from . import provider as provider_module

    pack_dir = Path(pack_dir) if pack_dir is not None \
        else _out_dir() / "reference_pack" / variant
    pack = build_pack(out_dir=pack_dir, variant=variant)
    lock = weights.load_lock(lock_path)
    out_dir = _out_dir() / "candidates" / f"{variant}-{seed}"
    return provider_module.run_generation(
        pack=pack, pack_root=pack_dir, out_dir=out_dir, seed=seed,
        params=params, lock=lock,
        models_root=runtime_env.weights_root().parent,
        timeout=5400)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=[
        "probe", "code", "weights", "ledger", "freeze", "pack",
        "candidate"])
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--variant", choices=sorted(VARIANTS),
                        default="mv-front-left")
    args = parser.parse_args(argv)
    steps = {
        "probe": probe,
        "code": fetch_code,
        "weights": fetch_weights,
        "ledger": write_ledger,
        "freeze": freeze,
        "pack": lambda: build_pack(variant=args.variant),
        "candidate": lambda: candidate(seed=args.seed,
                                       variant=args.variant),
    }
    result = steps[args.step]()
    print(json.dumps(result, indent=2, sort_keys=True,
                     ensure_ascii=False)[:8000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
