"""Fetch the upstream generator source -- runs INSIDE the isolated runtime.

The upstream package is not on PyPI, so it is fetched as a zipball at a
resolved commit and unpacked next to the venv. It is put on the child's
PYTHONPATH rather than installed, for two reasons: nothing about it can
then leak into the factory's interpreter, and the exact source tree that
produced a candidate stays a directory we can hash instead of a wheel we
cannot inspect.

Reads a JSON request on stdin, prints one JSON object as its last line.

    {"repo": "owner/name", "ref": "main", "dest": "<path>",
     "subdirs": ["hy3dgen"]}
"""

import hashlib
import io
import json
import os
import shutil
import sys
import traceback
import urllib.request
import zipfile


def _get(url, accept="application/vnd.github+json"):
    req = urllib.request.Request(url, headers={
        "Accept": accept,
        "User-Agent": "avatar-factory-afgen/0.1",
    })
    with urllib.request.urlopen(req, timeout=180) as handle:
        return handle.read()


def main() -> None:
    request = json.loads(sys.stdin.read() or "{}")
    out = {"ok": False, "error": None}
    try:
        repo = request["repo"]
        ref = request.get("ref", "main")
        dest = request["dest"]
        subdirs = request.get("subdirs")

        # Resolve the moving ref to an immutable commit BEFORE download,
        # so the record names bytes rather than a branch.
        info = json.loads(_get(
            f"https://api.github.com/repos/{repo}/commits/{ref}"))
        sha = info["sha"]
        out["repo"] = repo
        out["ref"] = ref
        out["commit"] = sha
        out["commit_date"] = info.get("commit", {}).get(
            "committer", {}).get("date")

        blob = _get(f"https://github.com/{repo}/archive/{sha}.zip",
                    accept="application/zip")
        out["zip_sha256"] = hashlib.sha256(blob).hexdigest()
        out["zip_bytes"] = len(blob)

        if os.path.isdir(dest):
            shutil.rmtree(dest)
        os.makedirs(dest, exist_ok=True)

        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            names = archive.namelist()
            root = names[0].split("/")[0]
            # Report the archive's real layout BEFORE filtering. An
            # upstream that restructured its packages would otherwise
            # show up as an empty extraction with no explanation.
            out["archive_top_level"] = sorted({
                n[len(root) + 1:].split("/")[0]
                for n in names if len(n) > len(root) + 1})
            for name in names:
                rel = name[len(root) + 1:]
                if not rel:
                    continue
                if subdirs and not any(
                        rel == d or rel.startswith(d + "/")
                        for d in subdirs):
                    continue
                target = os.path.join(dest, rel.replace("/", os.sep))
                if name.endswith("/"):
                    os.makedirs(target, exist_ok=True)
                    continue
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with archive.open(name) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)

        extracted = []
        for base, _dirs, files in os.walk(dest):
            for name in files:
                extracted.append(
                    os.path.relpath(os.path.join(base, name), dest))
        out["file_count"] = len(extracted)
        out["top_level"] = sorted({p.split(os.sep)[0] for p in extracted})
        out["dest"] = dest
        out["ok"] = True
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()[-3000:]
    print(json.dumps(out))


if __name__ == "__main__":
    main()
