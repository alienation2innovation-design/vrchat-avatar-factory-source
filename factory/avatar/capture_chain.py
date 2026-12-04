"""Candidate -> export -> import -> capture: the relationship a capture must PROVE before an inspection of it counts for a candidate.

A capture-run record that merely says "candidate_sha256: X" is a claim.  `verify` re-derives the relationship from files:

  1. candidate   the candidate bytes (chain.candidate.path) hash to the candidate sha256
  2. export      a build report (chain.build_report) whose provenance_binding.candidate_blend.sha256 is the candidate names the exported file (provenance_binding.fbx {path, sha256}); that file exists and hashes to it
  3. import      the asset the Unity project imported (chain.import {project, asset}) hashes to the SAME export sha256
  4. capture     the Unity run record (chain.unity_run, status COMPLETED, project == chain.import.project) exists, and every captured image is no older than the imported asset and was written no later than that run record
                 (an old capture re-labelled to a newer candidate fails 2 or 3 or 4)
  5. images      every image listed in the run record exists and hashes to what the record says

Pure Python, no avatar names.  The chain is declared by the capture run; nothing in it is believed until the files agree."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _jload(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _abs(repo, p):
    p = Path(p)
    return p if p.is_absolute() else Path(repo) / p


def _norm(p):
    return str(p).replace("\\", "/").rstrip("/").lower()


def configuration_sha256(project):
    """The Unity-side CONFIGURATION identity of an imported candidate: sha256 of the project's `tpose-skeleton.json` (the rebuilt Humanoid skeleton,
    the applied upper-arm reference roll, the human[] mapping -- what TPoseSkeleton.Run wrote), or None when the project has none.  2026-11-03: z3z and
    z4a share the candidate blend sha (93f67f8b...) but differ exactly here; a capture from the z3z project must not count for z4a's obligations."""
    p = Path(project) / "tpose-skeleton.json"
    return _sha(p) if p.is_file() else None


def verify(repo, run_rec, candidate_sha256, configuration_sha256=None):
    """(ok, problems) for a capture-run record against a candidate sha256 and, when the caller knows it, the candidate's Unity configuration sha256
    (`configuration_sha256(project)` of the avatar's OWN project): the chain must then declare `configuration` and both the declared and the live
    tpose-skeleton.json must hash to it."""
    problems = []
    ch = run_rec.get("chain")
    if not isinstance(ch, dict):
        return False, ["the capture run declares no candidate->export->import->capture chain (a bare candidate hash is a claim, not a relationship)"]
    if run_rec.get("candidate_sha256") != candidate_sha256:
        problems.append("the capture run is bound to another candidate")
    if configuration_sha256:
        conf = ch.get("configuration") or {}
        if conf.get("sha256") != configuration_sha256:
            problems.append("chain.configuration: the capture declares %s, this candidate's Unity configuration is %s (same blend, different importer/Avatar reference/prefab state is a different thing to inspect)"
                            % (str(conf.get("sha256") or "nothing")[:12], configuration_sha256[:12]))
        elif conf.get("path"):
            live = _abs(repo, conf["path"])
            if not live.is_file() or _sha(live) != configuration_sha256:
                problems.append("chain.configuration: the project's tpose-skeleton.json is missing or has changed since the capture")
    cand = ch.get("candidate") or {}
    cp = _abs(repo, cand["path"]) if cand.get("path") else None
    if cp is None or not cp.is_file() or _sha(cp) != candidate_sha256:
        problems.append("chain.candidate: the candidate file is missing or does not hash to the candidate")
    rep = _jload(_abs(repo, ch["build_report"])) if ch.get("build_report") else None
    exp_sha = None
    if rep is None:
        problems.append("chain.build_report: missing")
    else:
        pb = rep.get("provenance_binding") or {}
        if (pb.get("candidate_blend") or {}).get("sha256") != candidate_sha256:
            problems.append("chain.build_report: it was built from another candidate (%s)" % str((pb.get("candidate_blend") or {}).get("sha256"))[:12])
        fbx = pb.get("fbx") or {}
        exp_sha = fbx.get("sha256")
        fp = _abs(repo, fbx["path"]) if fbx.get("path") else None
        if not exp_sha or fp is None or not fp.is_file() or _sha(fp) != exp_sha:
            problems.append("chain.export: the exported file named by the build report is missing or changed")
    imp = ch.get("import") or {}
    asset = (_abs(repo, imp["project"]) / imp["asset"]) if imp.get("project") and imp.get("asset") else None
    if asset is None or not asset.is_file():
        problems.append("chain.import: the imported asset is missing")
    elif exp_sha and _sha(asset) != exp_sha:
        problems.append("chain.import: the project imported a different file than the export")
    run = _jload(_abs(repo, ch["unity_run"])) if ch.get("unity_run") else None
    runp = _abs(repo, ch["unity_run"]) if ch.get("unity_run") else None
    if run is None or run.get("status") != "COMPLETED":
        problems.append("chain.unity_run: no COMPLETED capture run record")
    elif imp.get("project") and _norm(run.get("project", "")) != _norm(_abs(repo, imp["project"])):
        problems.append("chain.unity_run: the capture ran in another Unity project")
    for im in run_rec.get("images") or []:
        ip = _abs(repo, im["path"])
        if not ip.is_file() or _sha(ip) != im.get("sha256"):
            problems.append("image %s is missing or changed" % Path(im["path"]).name)
            continue
        if asset is not None and asset.is_file() and ip.stat().st_mtime + 1 < asset.stat().st_mtime:
            problems.append("image %s is older than the imported asset: it cannot show this import" % ip.name)
        if runp is not None and runp.is_file() and ip.stat().st_mtime > runp.stat().st_mtime + 10:
            problems.append("image %s was written after the capture run ended" % ip.name)
    return (not problems), problems


# --------------------------------------------------------------------------- the Unity ASSEMBLY identity (audit 2026-11-05 finding 5)
# Two things, kept apart:
#   assembly_sha256   everything the assembled avatar consumes in its project (model, importer settings, prefabs, controllers, animations, materials, textures, shaders, the rebuilt skeleton):
#                     PROVENANCE of a build or a capture -- any change makes it a different assembly.
#   classes{}         the same files grouped by what depends on them (model import, one class per material with the textures and shader it references, FX controller, avatar descriptor, PhysBones,
#                     renderers): a check inherits or stays valid when the classes IT depends on are unchanged, so an unrelated garment material does not invalidate the hands.
# The old single hash (configuration_sha256: tpose-skeleton.json only) let a changed prefab or controller pass as the same configuration.
ASSEMBLY_SCHEMA = "af-unity-assembly/1"
# 1 = raw file bytes per class; 2 = normalised content with generated ids MASKED and lines SORTED (a root bone or transition pointed at another object, swapped material slots and swapped bones compared
# equal: withdrawn 2026-11-05); 3 = references RESOLVED (a file-local id, and an id inside another prefab, becomes the identity of the object it names) and written order KEPT.
CLASS_IDENTITY_VERSION = 3
UNRESOLVED = "UNRESOLVED"                                         # a class that could not be resolved; it never equals anything, itself included (coverage.class_problems)
_RE = __import__("re")
_GUID = _RE.compile(r"guid:\s*([0-9a-f]{32})")
_BUILTIN = ("0000000000000000e000000000000000", "0000000000000000f000000000000000")       # Unity's built-in extra / default resources
_TIME = _RE.compile(r"timeCreated: \d+")
_HDR = _RE.compile(r"^--- !u!(\d+) &(-?\d+)( stripped)?[ \t]*$", _RE.M)
_LOCAL = _RE.compile(r"\{fileID: (-?\d+)\}")                      # a reference with no guid: null (0) or a document of the same file
_SRC = _RE.compile(r"m_CorrespondingSourceObject: (\{fileID: (?!0[,}])[^}]*\})")
_SRCPREFAB = _RE.compile(r"m_SourcePrefab: (\{[^}]*\})")
_SCRIPT = _RE.compile(r"m_Script: (\{[^}]*\})")
_OWNER = _RE.compile(r"m_GameObject: \{fileID: (-?\d+)\}")
_FATHER = _RE.compile(r"m_Father: \{fileID: (-?\d+)\}")
_NAME = _RE.compile(r"^  m_Name: (.*)$", _RE.M)
_PREFREF = _RE.compile(r"\{fileID: (-?\d+), guid: <([^>]*\.prefab)>")      # an object INSIDE another prefab of the project: its id is generated per build
_PATH = _RE.compile(r"guid: <([^>]*)>")
_M63 = 0x7fffffffffffffff
_PREFAB_ASSET = 100100000                                         # Unity's constant id for "the prefab asset itself"
TAG_MARK = "@tag"


class Unresolved(Exception):
    """A reference that names nothing, or documents that cannot be told apart: the asset has no identity that could be compared."""


def _mat_key(name):
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def _plain(label):
    """An identity written without braces or angle brackets, so it can stand where an id stood."""
    return str(label).replace("{", "(").replace("}", ")").replace("<", "[").replace(">", "]")


def _normalise(text, resolve, tag):
    """A Unity YAML asset with what differs between two builds of the SAME configuration removed, and nothing else: each guid becomes the asset it names (`resolve`; a guid that names nothing raises
    Unresolved), creation times are dropped and the candidate tag in names is replaced.  Ids are NOT touched here: `_canonical`, `_prefab_model` and the prefab resolver in `assembly_identity` resolve them."""
    lines, buf = [], ""
    for line in text.splitlines():                                # Unity wraps a long `{fileID: ..., guid: ..., type: 3}` over two lines depending on the id's digit count: re-join it
        buf = (buf + " " + line.strip()) if buf else line
        if buf.count("{") <= buf.count("}"):
            lines.append(buf)
            buf = ""
    if buf:
        lines.append(buf)
    text = chr(10).join(lines)
    text = _GUID.sub(lambda m: "guid: <%s>" % resolve(m.group(1)), text)
    text = _TIME.sub("timeCreated: <t>", text)
    if tag:
        text = text.replace("_%s" % tag, "_" + TAG_MARK).replace("-%s" % tag, "-" + TAG_MARK)
    return text


def _split(text):
    """The documents of a Unity YAML asset: ([{type, id, stripped, body, refs[index], anchor}], {id: index}), or None when the file has no `--- !u!` documents.  A repeated id, a reference to a document
    that is not in the file, or two documents with the same stable identity raise Unresolved."""
    heads = list(_HDR.finditer(text))
    if not heads:
        return None
    docs = []
    for n, m in enumerate(heads):
        docs.append({"type": m.group(1), "id": m.group(2), "stripped": bool(m.group(3)), "body": text[m.end():heads[n + 1].start() if n + 1 < len(heads) else len(text)].strip(chr(10))})
    index = {}
    for n, d in enumerate(docs):
        if d["id"] in index:
            raise Unresolved("two documents share the id %s" % d["id"])
        index[d["id"]] = n
    seen = set()
    for d in docs:
        d["refs"] = []
        for m in _LOCAL.finditer(d["body"]):
            if m.group(1) == "0":
                continue
            if m.group(1) not in index:
                raise Unresolved("a reference to %s names no document in the file" % m.group(1))
            d["refs"].append(index[m.group(1)])
        src = _SRC.search(d["body"])
        if src:                                                   # a stripped / overridden object of a prefab instance: it IS the source object it names (stable between builds)
            d["anchor"] = "source !u!%s %s" % (d["type"], src.group(1))
        elif d["type"] == "1001":
            sp = _SRCPREFAB.search(d["body"])
            d["anchor"] = "instance of %s" % (sp.group(1) if sp else "?")
        elif d["type"] == "91":
            d["anchor"] = "controller"
        else:
            d["anchor"] = "only" if len(docs) == 1 else None
        if d["anchor"] is not None:
            if d["anchor"] in seen:
                raise Unresolved("two documents are both '%s'" % d["anchor"][:120])
            seen.add(d["anchor"])
    return docs, index


def _head(d):
    return "!u!%s%s" % (d["type"], " stripped" if d["stripped"] else "")


def _canonical(text):
    """One asset whose documents reference each other (an animator controller): the documents in the order a walk from the root reaches them, following references in WRITTEN order, with each file-local id
    replaced by the position of the document it names.  Two files give the same text exactly when one is the other with its ids renumbered and its documents written in another order; every reference
    target and the order of every list (layers, parameters, states, transitions) is kept.  Documents that cannot be ordered without guessing raise Unresolved."""
    got = _split(text)
    if got is None:
        return text
    docs, index = got
    indeg = [0] * len(docs)
    for n, d in enumerate(docs):
        for r in set(d["refs"]):
            if r != n:
                indeg[r] += 1

    def masked(d):
        return _head(d) + chr(10) + _LOCAL.sub(lambda m: m.group(0) if m.group(1) == "0" else "{fileID: <local>}", d["body"])
    order, pos = [], {}

    def walk(start):
        stack = [start]
        while stack:
            n = stack.pop()
            if n in pos:
                continue
            pos[n] = len(order)
            order.append(n)
            for r in reversed(docs[n]["refs"]):
                if r not in pos:
                    stack.append(r)

    def in_turn(candidates):
        keyed = sorted(((0, docs[n]["anchor"]) if docs[n]["anchor"] is not None else (1, masked(docs[n])), n) for n in candidates)
        for a, b in zip(keyed, keyed[1:]):
            if a[0] == b[0]:
                raise Unresolved("two documents cannot be told apart (%s)" % _head(docs[a[1]]))
        for _, n in keyed:
            walk(n)
    in_turn([n for n, d in enumerate(docs) if d["anchor"] is not None or indeg[n] == 0])
    in_turn([n for n in range(len(docs)) if n not in pos])       # reference cycles with no root of their own
    out = []
    for n in order:
        d = docs[n]
        out.append(_head(d) + chr(10) + _LOCAL.sub(lambda m: m.group(0) if m.group(1) == "0" else "{fileID: #%d}" % pos[index[m.group(1)]], d["body"]))
    return (chr(10) + "---" + chr(10)).join(out)


def _prefab_model(text):
    """A prefab read as objects: {docs, index, ident(n), rendered[(type, text)]}.
    Every document gets an IDENTITY that does not depend on the ids a build happened to generate, and every file-local reference is replaced by the identity of what it names:
      * a stripped / overridden object      -> the source object it corresponds to;
      * the prefab instance                 -> the prefab it instantiates;
      * an added GameObject                 -> its name under the identity of its parent (hierarchy path);   its Transform -> "transform of" that object;
      * an added component                  -> its type and script, the object it sits on, and its position among the same kind in that object's component order;
      * anything else                       -> the digest of the document rendered the same way.
    Each rendered document states its own identity, and identities are unique, so the set of rendered documents is the prefab: which object a root bone, a PhysBone root or a slot names is compared, and
    written order inside every document is kept (material slots, bone lists, component and override lists).  Two objects that would get the same identity, a component its object does not list, or a
    reference cycle with no stable identity raise Unresolved."""
    got = _split(text)
    if got is None:
        return {"docs": [], "index": {}, "ident": None, "rendered": [("0", text)]}
    docs, index = got
    added = [r for d in docs if d["type"] == "1001" for r in d["refs"]]                  # what the prefab instance adds, in written order
    memo = {}

    def owner_of(n):
        m = _OWNER.search(docs[n]["body"])
        return index[m.group(1)] if m and m.group(1) != "0" else None

    def kind(n):
        s = _SCRIPT.search(docs[n]["body"])
        return (_head(docs[n]), s.group(1) if s else "-")

    def ident(n, active=()):
        if n in memo:
            return memo[n]
        if n in active:
            raise Unresolved("documents reference each other in a cycle with no stable identity (%s)" % _head(docs[n]))
        d, act = docs[n], active + (n,)
        own = owner_of(n)
        if d["anchor"] is not None:
            lab = d["anchor"]
        elif d["type"] == "1":
            tr = next((r for r in d["refs"] if docs[r]["type"] in ("4", "224") and owner_of(r) == n), None)
            if tr is None:
                raise Unresolved("an added GameObject has no Transform of its own")
            f = _FATHER.search(docs[tr]["body"])
            nm = _NAME.search(d["body"])
            lab = "object %r under %s" % (nm.group(1).strip() if nm else "", ident(index[f.group(1)], act) if f and f.group(1) != "0" else "the root")
        elif own is not None and d["type"] in ("4", "224"):
            lab = "transform of %s" % ident(own, act)
        elif own is not None:
            same = [r for r in (added if docs[own]["anchor"] is not None else docs[own]["refs"]) if owner_of(r) == own and kind(r) == kind(n)]
            if n not in same:
                raise Unresolved("a component (%s) is not listed by the object it sits on" % _head(d))
            lab = "component %s script=%s on %s #%d" % (kind(n)[0], kind(n)[1], ident(own, act), same.index(n) + 1)
        else:
            lab = "doc %s" % hashlib.sha256(body(n, act).encode("utf-8")).hexdigest()
        memo[n] = lab
        return lab

    def body(n, active=()):
        return _head(docs[n]) + chr(10) + _LOCAL.sub(lambda m: m.group(0) if m.group(1) == "0" else "{fileID: <%s>}" % ident(index[m.group(1)], active), docs[n]["body"])
    seen = {}
    rendered = []
    for n, d in enumerate(docs):
        lab = ident(n)
        if lab in seen:
            raise Unresolved("two documents are both '%s'" % lab[:120])
        seen[lab] = n
        rendered.append((d["type"], "# " + lab + chr(10) + (_override_set(body(n)) if d["type"] == "1001" else body(n))))
    return {"docs": docs, "index": index, "ident": ident, "rendered": rendered}


def _override_set(doc):
    """THE ONE LIST WHOSE WRITTEN ORDER IS NOT COMPARED, and why: a prefab instance's `m_Modifications`.  Unity writes its entries grouped by the generated id of the object each one targets, so two
    builds of the same configuration list them in different orders (seen on z4c vs z4d, 2026-11-05).  Each entry is self-contained -- target, propertyPath (which carries the array index, e.g.
    `m_Materials.Array.data[1]`), value, objectReference -- so the entries are compared as a SET OF WHOLE ENTRIES: an exchanged material slot is still a different entry.  Two entries for the same
    target and property would make the order matter, so that raises Unresolved.  Every other list keeps its written order."""
    lines = doc.split(chr(10))
    try:
        start = lines.index("    m_Modifications:")
    except ValueError:
        return doc
    end = start + 1
    entries = []
    while end < len(lines) and (lines[end].startswith("    - ") or lines[end].startswith("      ")):
        if lines[end].startswith("    - "):
            entries.append([])
        if not entries:
            return doc
        entries[-1].append(lines[end])
        end += 1
    keys = set()
    for e in entries:
        key = (e[0], next((ln for ln in e if ln.strip().startswith("propertyPath:")), ""))
        if key in keys:
            raise Unresolved("a prefab instance overrides the same property of the same object twice (%s)" % key[1].strip()[:80])
        keys.add(key)
    return chr(10).join(lines[:start + 1] + [ln for e in sorted(entries) for ln in e] + lines[end:])


def _prefab_classes(text):
    """A prefab's rendered documents filed under what they configure: {descriptor, physbones, renderers}.  `renderers` is the prefab instance (its ordered overrides, material slots included), every
    renderer, and every document that is neither the avatar descriptor nor a PhysBone -- so a component of a kind this function does not know reaches every part.  The documents of a class are a set:
    they are ordered by their rendered text, never by the order the file lists them."""
    out = {"descriptor": [], "physbones": [], "renderers": []}
    for _, doc in _prefab_model(text)["rendered"]:
        if "baseAnimationLayers" in doc or "VisemeBlendShapes" in doc or "customEyeLookSettings" in doc:
            out["descriptor"].append(doc)
        elif "allowGrabbing" in doc or "integrationType" in doc and "pull:" in doc:
            out["physbones"].append(doc)
        else:
            out["renderers"].append(doc)
    return {k: (chr(10) + "---" + chr(10)).join(sorted(v)) for k, v in out.items()}


def _project_guids(project, asset_root):
    """guid -> project-relative path for every asset OUTSIDE the avatar's asset folder (packages, other Assets folders), read once and only when a reference leaves the folder."""
    out = {}
    project = Path(project)
    for top in ("Assets", "Packages"):
        base = project / top
        if not base.is_dir():
            continue
        for p in base.rglob("*.meta"):
            rel = str(p.relative_to(project)).replace("\\", "/")
            if rel.startswith(asset_root.rstrip("/") + "/"):
                continue
            try:
                with open(p, "r", encoding="utf-8", errors="replace") as fh:
                    m = _GUID.search(fh.read(400))
            except OSError:
                continue
            if m:
                out.setdefault(m.group(1), rel[:-5])
    return out


def assembly_identity(project, asset_root="Assets/LordZ"):
    """{schema, project, assembly_sha256, classes{name: sha256 | "UNRESOLVED: why"}, files{relative path: sha256}} of an avatar's Unity project, or None when the project or its asset folder does not exist.
    Read-only; hashes the files as they are on disk now.
      assembly_sha256  the RAW bytes of every consumed file: provenance of this build / capture (any rebuild is a different assembly).
      classes          each dependency class over content in which every reference is RESOLVED and every list keeps its WRITTEN ORDER (_normalise, _canonical, _prefab_model): the same configuration
                       rebuilt in another project compares equal; a changed setting, a reference pointed at another object, a swapped slot, bone or layer does not.  A class with a reference that names
                       nothing is "UNRESOLVED: ..." and equals nothing."""
    project = Path(project)
    root = project / asset_root
    if not root.is_dir():
        return None
    tag = project.name.rsplit("-ship-", 1)[1] if "-ship-" in project.name else None
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.name.lower().endswith((".unity", ".unity.meta")) and ".stale-" not in p.name:      # review scenes are capture scaffolding (a capture job creates them), not the avatar
            files[str(p.relative_to(project)).replace("\\", "/")] = _sha(p)
    for extra in ("tpose-skeleton.json",):
        if (project / extra).is_file():
            files[extra] = _sha(project / extra)

    def name(rel):
        return rel.replace("_%s" % tag, "_" + TAG_MARK) if tag else rel

    def text(rel):
        return (project / rel).read_text(encoding="utf-8", errors="replace")
    guid_of = {}
    for rel in files:
        if rel.endswith(".meta"):
            m = _GUID.search(text(rel))
            if m:
                guid_of[m.group(1)] = name(rel[:-5])
    raw_of = {name(r): r for r in files}
    raw_guid = {g: raw_of[pth] for g, pth in guid_of.items() if pth in raw_of}
    elsewhere = {}

    def resolve(g):
        if g in guid_of:
            return guid_of[g]
        if g in _BUILTIN:
            return "builtin:" + g
        if not elsewhere:
            elsewhere.update(_project_guids(project, asset_root) or {"": ""})
        if g in elsewhere:
            return "project:" + elsewhere[g]
        raise Unresolved("guid %s names no asset in the project" % g)
    models = {}

    def object_in(x, path, stack):
        """The identity of the object a reference `{fileID: x, guid: <prefab>}` names.  Inside a prefab that instantiates another, Unity derives an object's id as (instance id XOR source id) & 2^63-1
        (verified on the z4c prefabs, 2026-11-05), so the chain is followed down to an object that has an identity of its own."""
        if x == _PREFAB_ASSET:
            return str(x)
        rel = raw_of.get(path)
        if rel is None or rel in stack:
            raise Unresolved("a reference into %s cannot be followed" % path)
        if rel not in models:
            models[rel] = _prefab_model(norm(rel, stack))
        mod = models[rel]
        for n, d in enumerate(mod["docs"]):
            if int(d["id"]) & _M63 == x & _M63:
                return "[%s]" % _plain(mod["ident"](n))
        inst = [d for d in mod["docs"] if d["type"] == "1001"]
        sp = _SRCPREFAB.search(inst[0]["body"]) if len(inst) == 1 else None
        src = _PATH.search(sp.group(1)) if sp else None
        if src is None:
            raise Unresolved("object %d is not in %s and the prefab does not instantiate exactly one source" % (x, path))
        s = (x ^ int(inst[0]["id"])) & _M63
        if src.group(1).endswith(".prefab") and src.group(1) in raw_of:
            return object_in(s, src.group(1), stack + (rel,))
        return "[object %d of %s]" % (s, src.group(1))

    def norm(rel, stack=()):
        t = _normalise(text(rel), resolve, tag)
        return _PREFREF.sub(lambda m: "{fileID: %s, guid: <%s>" % (object_in(int(m.group(1)), m.group(2), stack + (rel,)), m.group(2)), t)
    groups = {"model": [], "fx_controller": [], "descriptor": [], "physbones": [], "renderers": []}
    broken = {}

    def put(keys, rel, make):
        try:
            got = make()
        except Unresolved as exc:
            for k in keys:
                broken.setdefault(k, "%s: %s" % (rel, exc))
            return
        for k in keys:
            groups.setdefault(k, []).append((name(rel), got[k] if isinstance(got, dict) else got))
    for rel in sorted(files):
        low = rel.lower()
        if low.endswith(".fbx.meta"):
            put(["model"], rel, lambda: norm(rel))
        elif rel == "tpose-skeleton.json":
            groups["model"].append((rel, files[rel]))
        elif low.endswith((".controller", "_parameters.asset", "_menu.asset", ".anim")):
            put(["fx_controller"], rel, lambda: _canonical(norm(rel)))
        elif low.endswith((".controller.meta", ".anim.meta")):
            put(["fx_controller"], rel, lambda: norm(rel))
        elif low.endswith(".prefab"):
            put(["descriptor", "physbones", "renderers"], rel, lambda: _prefab_classes(norm(rel)))
        elif low.endswith(".mat"):
            key = "material:" + _mat_key(Path(rel).stem)
            groups.setdefault(key, [])

            def material():
                deps = [(name(rel), _canonical(norm(rel)))]
                for g in sorted(set(_GUID.findall(text(rel)))):
                    dep = raw_guid.get(g)
                    if dep and dep in files:
                        deps.append((name(dep), files[dep]))                               # a texture or shader the material references: its exact bytes
                        if dep + ".meta" in files:
                            deps.append((name(dep) + ".meta", norm(dep + ".meta")))
                return deps
            try:
                groups[key] = sorted(set(material()))
            except Unresolved as exc:
                broken[key] = "%s: %s" % (rel, exc)
    classes = {k: hashlib.sha256(json.dumps(sorted(items)).encode("utf-8")).hexdigest() for k, items in groups.items()}
    for k, why in broken.items():
        classes[k] = "%s: %s" % (UNRESOLVED, why[:200])
    return {"schema": ASSEMBLY_SCHEMA, "project": str(project).replace("\\", "/"), "asset_root": asset_root, "assembly_sha256": hashlib.sha256(json.dumps(sorted(files.items())).encode()).hexdigest(),
            "classes": classes, "files": files,
            "class_identity": "version %d: guids resolved to the assets they name, file-local and cross-prefab ids resolved to the objects they name, written order kept; creation times and the candidate tag removed" % CLASS_IDENTITY_VERSION}


def assembly_binding(identity):
    """The compact form an evidence document records: {assembly_sha256, classes}."""
    return None if not identity else {"assembly_sha256": identity["assembly_sha256"], "classes": dict(identity["classes"]), "class_identity_version": CLASS_IDENTITY_VERSION}


def assembly_diff(old, new):
    """Relative paths whose bytes differ between two identities (added, removed or changed): what makes them different assemblies."""
    a, b = (old or {}).get("files") or {}, (new or {}).get("files") or {}
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
