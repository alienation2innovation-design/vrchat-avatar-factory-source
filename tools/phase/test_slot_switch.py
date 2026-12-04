"""Put exactly ONE lord-z-ship bundle in VRChat's test folder: `current` (z4p or z4q).  The other is archived (hash-verified) by the existing localtest.archive_superseded; a bundle
that is in the archive and wanted is copied back and verified against its recorded sha256.  Nothing is deleted: a restored bundle's archive copy stays."""
import hashlib, json, shutil, sys
from pathlib import Path
from factory.avatar import localtest

cur = sys.argv[1]
active = Path("C:/Users/developer/AppData/LocalLow/VRChat/VRChat/Avatars")
arch = Path("C:/Projects/vrchat-avatar-factory/builds/_preserve/vrchat-test-bundles-archive")
man = Path("avatar-projects/lord-z/ship/vrchat-test-bundle-archive.json")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
name = "lord-z-ship-%s.vrca" % cur
if not (active / name).is_file():
    doc = json.loads(man.read_text(encoding="utf-8"))
    rec = (doc.get("entries") or {}).get(cur)
    src = arch / name
    assert src.is_file(), "no archived %s" % name
    want = (rec or {}).get("sha256")
    assert want and sha(src) == want, "archive copy does not match its recorded sha256"
    for n in (name, name + ".af-status.json"):
        if (arch / n).is_file():
            shutil.copy2(arch / n, active / n)
    assert sha(active / name) == want
    print("restored", name, want)
res = localtest.archive_superseded("lord-z-ship", cur, directory=active, archive_dir=arch, manifest_path=man)
print(json.dumps(res, indent=1, default=str)[:1500])
print("active now:", sorted(p.name for p in active.iterdir()))
