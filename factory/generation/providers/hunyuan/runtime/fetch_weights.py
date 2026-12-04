"""Download and hash model weights -- runs INSIDE the isolated runtime.

Weights never enter git. They land outside the tree and what comes back
from here is the record the repository does keep: per-file SHA-256, byte
size, source URL, and the resolved revision.

The revision is resolved and recorded because "we downloaded the model"
names nothing. A repository's `main` moves; a commit does not.

Reads a JSON request on stdin, prints one JSON object as its last line.

    {"repo_id": "org/name", "revision": "main", "dest": "<path>",
     "allow_patterns": ["subfolder/*"]}
"""

import hashlib
import json
import os
import sys
import traceback


def sha256_of(path):
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def main() -> None:
    request = json.loads(sys.stdin.read() or "{}")
    out = {"ok": False, "error": None}
    try:
        # A download is the one operation that must NOT be offline.
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        from huggingface_hub import HfApi, snapshot_download

        repo_id = request["repo_id"]
        revision = request.get("revision") or "main"
        # dest=None means "leave it in the HF cache". Anything resolved
        # by repo id at load time -- an image encoder named inside the
        # model's own config -- must be cache-resident, because a plain
        # directory is not something an offline `from_pretrained` can
        # find by name.
        dest = request.get("dest")
        allow = request.get("allow_patterns")
        repo_type = request.get("repo_type", "model")

        api = HfApi()
        info = api.repo_info(repo_id, revision=revision,
                             repo_type=repo_type)
        resolved = info.sha
        out["repo_id"] = repo_id
        out["requested_revision"] = revision
        out["revision"] = resolved
        out["hf_home"] = os.environ.get("HF_HOME")

        kwargs = dict(repo_id=repo_id, revision=resolved,
                      repo_type=repo_type, allow_patterns=allow,
                      max_workers=4)
        if dest:
            kwargs["local_dir"] = dest
        path = snapshot_download(**kwargs)
        out["dest"] = str(path)
        out["cache_resident"] = not bool(dest)

        files = {}
        for base, dirs, names in os.walk(path):
            dirs[:] = [d for d in dirs if d != ".cache"]
            for name in names:
                full = os.path.join(base, name)
                rel = os.path.relpath(full, path).replace(os.sep, "/")
                files[rel] = {
                    "sha256": sha256_of(full),
                    "bytes": os.path.getsize(full),
                    "url": (f"https://huggingface.co/{repo_id}/resolve/"
                            f"{resolved}/{rel}"),
                }
        out["files"] = files
        out["file_count"] = len(files)
        out["total_bytes"] = sum(f["bytes"] for f in files.values())
        out["ok"] = True
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()[-3000:]
    print(json.dumps(out))


if __name__ == "__main__":
    main()
