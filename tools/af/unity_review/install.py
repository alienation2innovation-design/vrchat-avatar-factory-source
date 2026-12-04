"""Install / check the tracked AF Review sources in a Unity project.

    python -m tools.af.unity_review.install <unity project> [--check] [--force] [--template DIR]

Copies unity/review/AFReview/** into <project>/Assets/AFReview/ and records what it installed in
<project>/Assets/AFReview/.installed-manifest.json (sha256 per file; Unity ignores dot-files).

  * a file that does not exist yet is copied;
  * a file identical to the template is left alone (and recorded);
  * a file that differs from the template but still equals the hash recorded at its last install is UPDATED;
  * a file that differs from BOTH the template and its recorded installed hash was edited locally: nothing is written
    (all-or-nothing), the list is printed and the exit code is 2, unless --force overwrites it.
  --check writes nothing and reports drift (missing, locally modified, outdated, extra scripts): exit 0 only when clean.

Edit the TRACKED source (unity/review/AFReview) and sync; never the project copy. Variants, receipts, textures, scenes and .meta
files are not part of the template and are never touched.
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.af.unity_review.paths import TEMPLATE  # noqa: E402

MANIFEST = ".installed-manifest.json"
SCHEMA = "af-review-install/1"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def template_files(template):
    template = Path(template)
    return {f.relative_to(template).as_posix(): f for f in sorted(template.rglob("*")) if f.is_file()}


def load_manifest(dest):
    p = Path(dest) / MANIFEST
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8")).get("files", {})


def plan(template, project):
    """Classify every template file against the project copy and its recorded installed hash."""
    dest = Path(project) / "Assets" / "AFReview"
    rec = load_manifest(dest)
    rows = {"new": [], "same": [], "update": [], "modified_locally": [], "extra_scripts": []}
    files = template_files(template)
    for rel, src in files.items():
        d = dest / rel
        if not d.is_file():
            rows["new"].append(rel)
            continue
        s, h = sha(src), sha(d)
        if s == h:
            rows["same"].append(rel)
        elif rel in rec and rec[rel] == h:
            rows["update"].append(rel)
        else:
            rows["modified_locally"].append(rel)
    for sub in ("Runtime", "Editor", "Shaders"):
        for f in sorted((dest / sub).glob("*")) if (dest / sub).is_dir() else []:
            if f.is_file() and not f.name.endswith(".meta") and f.relative_to(dest).as_posix() not in files:
                rows["extra_scripts"].append(f.relative_to(dest).as_posix())
    return dest, files, rec, rows


def install(template, project, force=False):
    dest, files, rec, rows = plan(template, project)
    if rows["modified_locally"] and not force:
        return 2, rows, dest
    for rel in rows["new"] + rows["update"] + (rows["modified_locally"] if force else []):
        d = dest / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(files[rel], d)
    installed = {rel: sha(dest / rel) for rel in files}
    doc = {"schema": SCHEMA, "installed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "template": str(Path(template).resolve()),
           "template_sha256": {rel: sha(f) for rel, f in files.items()}, "files": installed}
    with open(dest / MANIFEST, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return 0, rows, dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("project")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite files edited locally since their last install")
    ap.add_argument("--template", default=str(TEMPLATE))
    a = ap.parse_args(argv)
    if a.check:
        dest, files, rec, rows = plan(a.template, a.project)
        drift = {k: v for k, v in rows.items() if k != "same" and v}
        print(json.dumps({"clean": not drift, "files": len(files), "drift": drift}, indent=1))
        return 0 if not drift else 1
    code, rows, dest = install(a.template, a.project, a.force)
    out = {"installed": code == 0, "new": rows["new"], "updated": rows["update"], "unchanged": len(rows["same"]), "extra_scripts_not_in_template": rows["extra_scripts"]}
    if code:
        out["refused"] = "locally edited files differ from the template AND from their recorded installed hash; nothing written (use --force to overwrite)"
        out["modified_locally"] = rows["modified_locally"]
    elif a.force:
        out["overwritten"] = rows["modified_locally"]
    print(json.dumps(out, indent=1))
    return code


if __name__ == "__main__":
    sys.exit(main())
