"""Launch gate for every Lord Z unified-body writer (director, 2026-10-14).

Called by `writer_progress.run_visible_writer` BEFORE any window, state file, viewer release or Blender process exists.  A launch request (`launch` in the writer spec) carries:

  task_id  - a NON-EMPTY node of contracts/pipeline/lord-z-components.json that the profile permits, whose transitive dependencies each have COMMITTED (git-tracked) evidence
  profile  - "shoulder" | "head": selects the region-specific compatibility profile
  sources  - [{role, path, sha256}] exact hashes, verified against the file on disk; required roles per profile; reference-only sources (nkK1, ifcK1) are refused in any production role
  metrics  - the profile's measurements (see c5_compat)

The mission check (live DAG + lineage) runs first.  Pure functions take injectable `tracked` / `file_sha` so every refusal has a must-fail fixture.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from factory.avatar import c5_compat, mission_check

PIPELINE_REL = "contracts/pipeline/lord-z-components.json"
MILESTONE, LINEAGE = "AF-R15", "lord-z-full-rebuild-v1"
SHOULDER_MASTER = "7f6fdab0ffaedf699669b6374038921f8cf9ebba954c046af0d5cf941ec03d1f"
HEAD_IDENTITY = "fd9ece107935d4d4fcc6db06e598b5645061848fc3ea36e142ab0d59d8fb2110"
REFERENCE_ONLY = {
    "9d881b61c7a2fba4160ef9e669e21bb9bbfc1ca125f7a871666f93366d727ffa": "c4_nkK1 (REJECTED_HEAD_IDENTITY)",
    "a8588fcee16205dc0c95458c0c397d22f3708d3de3534d85779464e266ea9194": "c4_ifcK1 (rejected interface evidence)",
    "2044eaee573a5cf409a92456a01af17b27c24549803f565b9977068b5651322d": "c5 template-wrap t1 (diagnostic)",
    "7b532e1b9dc67f57e0505ea3b92b2604a5741f21464c511d34fc4fcdb6029035": "c5 template-wrap t2 (diagnostic)",
    "8a91d0f7e5b2aa2ab3a47b741785f68f3911e999be30cd3a9d3d9769b5d184c4": "c5 template-wrap t3 (diagnostic)",
    "3ddec5fe0be14d62c1065c020c45c43d5246b9b0d8a614c2e7805d869d8a6e4a": "c5 nkK1-derived reference (reference-only)",
}
# Historical wrong-source fixture retained for regression tests only.  Production
# resolves the live value from factory.source_authority on every launch.
TORSO_MASTER = "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037"
SOURCE_AUTHORITY = "$SOURCE_AUTHORITY"
TEMPLATE_BODY_A = "1dbcb8e9d355c0760dc9960125d10e4cc9fdd271a3f9c6e5bad720c0d20c1ed6"        # builds/_work/base-v1/template-muscular/body_a.npz (BEERUZ_BODY_A topology donor)
TEMPLATE_SKELETON = "5d0e705b9c7c0c1615eacfd9e8ddb70e771abeae6b71ea13e11d08ba7003497e"     # ... body_a_skeleton.json
PROFILES = {
    "shoulder": {"task_id": "r15-neck-shoulders", "roles": {"shoulder_master": SHOULDER_MASTER}, "check": c5_compat.shoulder_problems},
    "head": {"task_id": "r15-head-face-ears", "roles": {"head_identity": HEAD_IDENTITY}, "check": c5_compat.head_problems},
    "torso": {"task_id": "r15-torso-back-pelvis", "roles": {"torso_master": SOURCE_AUTHORITY, "rig_skeleton": HEAD_IDENTITY, "template_topology": TEMPLATE_BODY_A, "template_skeleton": TEMPLATE_SKELETON},
              "allowed_roles": ("torso_master", "rig_skeleton", "template_topology", "template_skeleton", "reference"), "check": c5_compat.torso_problems},
    # neck-shoulders (rev 1 order R4): the same ONE Blender writer with a region parameter.  Its derivation is checked by factory.avatar.neck_launch; its metrics by the region gate profile of the frozen limits table.
    "neck-shoulders": {"task_id": "r15-neck-shoulders", "roles": {"neck_master": SOURCE_AUTHORITY}, "allowed_roles": ("neck_master", "reference"),
                       "check": lambda m: __import__("factory.avatar.region_gates", fromlist=["problems"]).problems("neck-shoulders", m)},
    # Part B regions (overnight order): the same ONE Blender writer, a region parameter, the derivation / pins checked by factory.avatar.region_launch, the metrics by the region gate of the frozen limits table.
    **{region: {"task_id": "r15-" + {"lower-legs-ankles-feet": "lower-legs-feet"}.get(region, region), "roles": {"region_master": SOURCE_AUTHORITY}, "allowed_roles": ("region_master", "reference"),
                "check": (lambda m, _r=region: __import__("factory.avatar.region_gates", fromlist=["problems"]).problems(_r, m))}
       for region in ("upper-arms-elbows", "forearms-wrists", "thighs-knees", "lower-legs-ankles-feet", "tail", "head-face-ears")},
    # Part C step 4: the whole-body assembly.  One Blender writer joins the region candidates (pinned rings weld by exact coincidence) and bakes the normal map ONCE over the assembled body.  Only a labelled
    # DIAGNOSTIC assembly exists so far: its parts are pinned by sha256 (`parts`), never by a dependency edge.
    "assembly": {"task_id": "r15-final-assembly", "roles": {"assembly_source": SOURCE_AUTHORITY}, "allowed_roles": ("assembly_source", "reference"),
                 "check": lambda m: [] if m.get("assembly") is True else ["assembly profile: metrics must declare assembly: true"]},
    # read-only renders of scratch meshes: mission check only; no task, no sources, and the request must declare it writes no .blend / output
    "views": {"task_id": None, "roles": {}, "check": lambda m: [] if m.get("read_only") is True and not m.get("output_path") else ["views profile is read-only: no output_path allowed"]},
}


REGION_PROFILES = ("upper-arms-elbows", "forearms-wrists", "thighs-knees", "lower-legs-ankles-feet", "tail", "head-face-ears")


class LaunchRefused(RuntimeError):
    pass


def git_tracked(repo_root) -> set:
    out = subprocess.run(["git", "-C", str(repo_root), "ls-files"], capture_output=True, text=True, check=True).stdout
    return set(out.splitlines())


def _file_sha(path):
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _has_evidence(ev, tracked) -> bool:
    if not ev:
        return False
    ev = str(ev).rstrip("/")
    return ev in tracked or any(x.startswith(ev + "/") for x in tracked)


def evidence_unfrozen(root, ev) -> str | None:
    """A committed candidate-evidence record that declares itself PENDING_* / not a frozen pin / without a Gary visual decision is a record of a CANDIDATE, not a satisfied dependency: a dependent writer may not start from it."""
    if root is None or not ev or not str(ev).endswith(".json"):
        return None
    f = Path(root) / str(ev)
    if not f.is_file():
        return None
    try:
        d = json.loads(f.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict):
        return None
    if d.get("is_frozen_pin") is False or str(d.get("status", "")).startswith("PENDING") or ("visual_decision_event_id" in d and not d["visual_decision_event_id"]):
        return f"{ev} is candidate evidence ({d.get('status')!r}, is_frozen_pin={d.get('is_frozen_pin')!r}, visual_decision_event_id={d.get('visual_decision_event_id')!r}), not a frozen, Gary-approved package"
    return None


def dependency_problems(pipeline: dict, task_id: str, tracked: set, root=None) -> list:
    tasks = {t["task_id"]: t for t in pipeline.get("tasks", [])}
    if not task_id or task_id not in tasks:
        return [f"task_id {task_id!r} is empty or not a node of {PIPELINE_REL}"]
    p, seen, stack = [], set(), list(tasks[task_id].get("depends_on", []))
    while stack:
        d = stack.pop()
        if d in seen:
            continue
        seen.add(d)
        t = tasks.get(d)
        if t is None:
            p.append(f"dependency {d!r} is not a node of the pipeline")
            continue
        if not _has_evidence(t.get("evidence"), tracked):
            p.append(f"dependency {d!r} has no committed evidence ({t.get('evidence')})")
        else:
            why = evidence_unfrozen(root, t.get("evidence"))
            if why:
                p.append(f"dependency {d!r} is not satisfied: {why}")
        stack.extend(t.get("depends_on", []))
    return p


def source_problems(profile: str, sources, file_sha=_file_sha,
                    resolved_source_sha=None) -> list:
    spec = PROFILES[profile]
    p, got = [], {}
    for s in sources or []:
        sha, role = s.get("sha256"), s.get("role")
        if sha in REFERENCE_ONLY and role != "reference":
            p.append(f"{REFERENCE_ONLY[sha]} is reference-only and may not be the production source {role!r}")
        actual = file_sha(s.get("path", ""))
        if actual != sha:
            p.append(f"source {role!r}: declared {sha!r} but {s.get('path')!r} hashes to {actual!r}")
        got[role] = sha
    for role in got:
        if "allowed_roles" in spec and role not in spec["allowed_roles"]:
            p.append(f"source role {role!r} is not an allowed production role for this profile {spec['allowed_roles']}")
    for role, want in spec["roles"].items():
        if want == SOURCE_AUTHORITY:
            want = resolved_source_sha
        if got.get(role) != want:
            p.append(f"source role {role!r} must be exactly {want}, got {got.get(role)!r}")
    return p


DERIVATIONS = ("EXACT_SOURCE_EXTRACTION", "SOURCE_SURFACE_TRANSFER", "SOURCE_SURFACE_RETOPOLOGY")


def _read_json(path):
    return json.loads(Path(path).read_text("utf-8"))


def derivation_problems(launch, file_sha=_file_sha, read_json=_read_json,
                        expected_source_sha=None) -> list:
    """Chronicle lord-z seq 47 (66e24fb1-381d-59db-8ac7-ce5d58d856e4): a visible-region writer declares EXACT_SOURCE_EXTRACTION, SOURCE_SURFACE_TRANSFER or SOURCE_SURFACE_RETOPOLOGY, and its receipt must PROVE consumption - source sha,
    kept source face ids, correspondence of every derived vertex within the declared tolerance; generic procedural replacement is not a derivation.  Checked here, before any window or Blender, against the receipt FILE on disk."""
    d = launch.get("derivation")
    if not isinstance(d, dict):
        return ["no derivation declared: a visible-region writer must declare one of %s with a receipt (Chronicle lord-z seq 47)" % (list(DERIVATIONS),)]
    p = []
    if d.get("declaration") not in DERIVATIONS:
        p.append(f"derivation declaration {d.get('declaration')!r} is not one of {list(DERIVATIONS)}")
    try:
        sha = file_sha(d.get("receipt_path", ""))
        if sha != d.get("receipt_sha256"):
            return p + [f"derivation receipt {d.get('receipt_path')!r} hashes to {sha!r}, not the declared {d.get('receipt_sha256')!r}"]
        r = read_json(d["receipt_path"])
    except Exception as exc:                                                    # noqa: BLE001
        return p + [f"derivation receipt unreadable: {exc}"]
    if r.get("declaration") != d.get("declaration"):
        p.append("receipt declaration differs from the launch declaration")
    if (r.get("source") or {}).get("sha256") != expected_source_sha:
        p.append("receipt source sha256 is not the bound Meshy master")
    sp = r.get("source_parameters") or {}
    if (sp.get("source_sha256") != expected_source_sha or
            not sp.get("path") or file_sha(sp.get("path", "")) != sp.get("sha256")):
        p.append("receipt does not bind an intact torso parameter set derived from the bound Meshy source")
    else:
        try:
            from factory.avatar import torso_source_parameters as source_params
            doc = read_json(sp["path"])
            bound = source_params.binding_problems(doc, expected_source_sha)
            if bound:
                p.append("torso source parameters are stale: " + "; ".join(bound))
            source_params.require_stretch_reference(doc, expected_source_sha)
        except Exception as exc:  # noqa: BLE001
            p.append(f"torso source parameters refused: {exc}")
    k = r.get("kept_face_ids") or {}
    if not k.get("count") or not k.get("ids_file") or file_sha(k["ids_file"]) != k.get("ids_file_sha256"):
        p.append("receipt does not prove kept source face ids (count, file, hash)")
    c = r.get("correspondence") or {}
    tol = r.get("tolerance_mm")
    if not c.get("derived_vertices") or tol is None or c.get("max_mm") is None or c["max_mm"] > tol:
        p.append(f"per-vertex correspondence not proven within the declared tolerance (max {c.get('max_mm')!r} mm, tolerance {tol!r} mm, vertices {c.get('derived_vertices')!r})")
    if c.get("all_nearest_faces_in_kept") is not True:
        p.append("a derived vertex corresponds to a source face that is not among the kept faces")
    from factory.avatar import region_derive
    p.extend(region_derive.step_signature_problems(
        launch.get("region") or "torso-back-pelvis", r))
    return p


def derivation_problems_for(prof, launch, file_sha, read_json, expected_source_sha) -> list:
    if prof == "neck-shoulders":
        from factory.avatar import neck_launch
        return neck_launch.derivation_problems(launch, file_sha, read_json, expected_source_sha)
    return derivation_problems(launch, file_sha, read_json, expected_source_sha=expected_source_sha)


# Profiles that write nothing a reference package governs, each with its reason.  EVERY other profile is asked (review of 437d6833: the older `head` and `shoulder`
# compatibility profiles were outside a list of profiles that were asked, and started a writer with no recipe).
NO_REFERENCE_CHECK = {
    "views": "read-only renders of scratch meshes: no output, nothing authored",
    "assembly": "joins region candidates that are pinned by sha256 (`parts`) and authors no region's surface; each part's own launch was asked",
}
# The parts each profile's TASK changes, by the profile's own bound task (PROFILES[profile]['task_id']), never by a word of the launch.  Each entry is a set of reference
# package regions that must ALL hold a ready package and the selected recipe.  The first set is the task's own region; a later set is the same surface under the names the
# avatar declares it by (a bilateral segment task changes both sides, so both sides are asked).
TASK_PARTS = {
    "r15-torso-back-pelvis": (("torso-back-pelvis",),),
    "r15-neck-shoulders": (("neck-shoulders",),),
    "r15-head-face-ears": (("head-face-ears",),),
    "r15-upper-arms-elbows": (("upper-arms-elbows",), ("upper-arm-left", "upper-arm-right")),
    "r15-forearms-wrists": (("forearms-wrists",), ("forearm-left", "forearm-right")),
    "r15-thighs-knees": (("thighs-knees",), ("thigh-left", "thigh-right")),
    "r15-lower-legs-feet": (("lower-legs-ankles-feet",), ("lower-leg-left", "lower-leg-right")),
    "r15-tail": (("tail",),),
}


def reference_parts(launch) -> tuple:
    """(parts, problem): the reference-package regions this launch must satisfy, bound to the task its PROFILE changes.  `reference_region` may only choose among the names of
    that task's own surface; it cannot point the check at another part's package."""
    prof = launch.get("profile")
    task = (PROFILES.get(prof) or {}).get("task_id")
    sets = TASK_PARTS.get(task)
    if not sets:
        return None, ("REFERENCE_PACKAGE: profile %r (task %r) has no declared part for its recipe check: a profile whose changed part is not mapped cannot start a writer "
                      "(factory/avatar/writer_gate.py TASK_PARTS)" % (prof, task))
    named = launch.get("reference_region")
    if named is None:
        return sets[0], None
    for parts in sets:
        if named in parts:
            return parts, None
    return None, ("REFERENCE_PACKAGE: the launch names reference_region %r, which is not a part task %s (profile %s) changes (%s): a job is checked against the package and "
                  "recipe of the part it will change, never another part's" % (named, task, prof, "; ".join(" + ".join(s) for s in sets)))


def reference_problems(repo_root, launch, gate=None) -> list:
    """The reference package and the recipe THIS launch will run, for every part its task changes (factory.avatar.reference_package.writer_gate_problems, stage
    applied_authoring): the same admission the registered writer path and the diagnostic session have.  The launch names its method in `recipe_id`.  Every profile is asked
    except those NO_REFERENCE_CHECK names with a reason (read-only views; the assembly)."""
    if launch.get("profile") in NO_REFERENCE_CHECK:
        return []
    parts, problem = reference_parts(launch)
    if problem:
        return [problem]
    if gate is None:
        from factory.avatar import reference_package
        gate = reference_package.writer_gate_problems
    out = []
    for region in parts:
        out += gate(repo_root, "lord-z", launch.get("candidate_sha256"), {"region": region, "purpose": "shape_target", "recipe_id": launch.get("recipe_id")}, writer_class="visible_geometry")
    return out


def launch_problems(repo_root, launch, *, dag=None, pipeline=None, tracked=None,
                    file_sha=_file_sha, read_json=_read_json,
                    authority_resolver=None, reference_gate=None) -> list:
    from factory import source_authority
    authority_resolver = authority_resolver or source_authority.resolve
    try:
        authority = authority_resolver("lord-z", repo_root=repo_root)
    except Exception as exc:  # source authority is a precondition, never a fallback
        return [f"source authority refused before launch: {exc}"]
    if not isinstance(launch, dict) or not launch:
        return ["no launch request: a Lord Z writer must declare task_id, profile, sources and metrics"]
    prof = launch.get("profile")
    if prof not in PROFILES:
        return [f"unknown compatibility profile {prof!r}"]
    root = Path(repo_root)
    dag = dag or mission_check.load_dag(root)
    pipeline = pipeline if pipeline is not None else json.loads((root / PIPELINE_REL).read_text("utf-8"))
    tracked = tracked if tracked is not None else git_tracked(root)
    tid = launch.get("task_id")
    if prof == "views":
        return mission_check.mission_problems(dag, {"milestone": MILESTONE, "lineage": LINEAGE, "task_ids": [], "chronicle_seq_order": None}) + PROFILES[prof]["check"](launch.get("metrics") or {})
    p = mission_check.mission_problems(dag, {"milestone": MILESTONE, "lineage": LINEAGE, "task_ids": [tid] if tid else [], "chronicle_seq_order": None})
    if not tid:
        p.append("task_id is empty: a direct-plan task must be bound")
    elif tid != PROFILES[prof]["task_id"]:
        p.append(f"profile {prof!r} must bind {PROFILES[prof]['task_id']!r}, not {tid!r}")
    dep = dependency_problems(pipeline, tid, tracked, root)
    if (prof in REGION_PROFILES or prof == "assembly") and launch.get("diagnostic") is True:
        # a Part B region (or the diagnostic assembly) pinned to its neighbours' diagnostic candidates: the dependencies those pins stand in for (named in `pin_tasks`) are waived, the pins themselves are checked below
        waived = tuple(launch.get("pin_tasks") or ())
        dep = [x for x in dep if not any(f"dependency {t!r}" in x for t in waived)]
    if prof == "neck-shoulders" and launch.get("diagnostic") is True:
        # G-E (whole-body directive): a dependent region may not start from a neighbour that is not a frozen pin.  A labelled DIAGNOSTIC neck-shoulders build may rest on the torso's PENDING candidate,
        # and only when the input ring is pinned to that exact candidate sha256 and its export (A1, checked below); a production launch keeps the full rule.
        dep = [x for x in dep if "dependency 'r15-torso-back-pelvis' is not satisfied" not in x]
    p += dep
    if launch.get("source_sha256") != authority["glb_sha256"]:
        p.append("launch source_sha256 does not match resolved Lord Z source authority: "
                 f"given {launch.get('source_sha256')!r}, resolved {authority['glb_sha256']!r}")
    p += source_problems(prof, launch.get("sources"), file_sha,
                         resolved_source_sha=authority["glb_sha256"])
    if prof == "neck-shoulders":
        from factory.avatar import neck_launch
        p += derivation_problems_for(prof, launch, file_sha, read_json, authority["glb_sha256"])
        p += neck_launch.pin_problems(launch, root)
        p += neck_launch.hold_problems(root, launch)
    if prof == "assembly":
        p += assembly_part_problems(launch, file_sha)
    if prof in REGION_PROFILES:
        from factory.avatar import region_launch
        p += region_launch.derivation_problems(launch, file_sha, read_json, expected_source_sha=authority["glb_sha256"])
        p += region_launch.pin_problems(launch)
    if prof == "torso":
        torso = next((s for s in (launch.get("sources") or [])
                      if s.get("role") == "torso_master"), None)
        if not torso or torso.get("sha256") != authority["glb_sha256"]:
            p.append("torso_master does not match resolved source authority: "
                     f"given {(torso or {}).get('sha256')}, resolved {authority['glb_sha256']}")
        p += derivation_problems(launch, file_sha, read_json,
                                 expected_source_sha=authority["glb_sha256"])
    metric_problems = PROFILES[prof]["check"](launch.get("metrics") or {})
    if prof == "torso":
        # The bake metrics (invalid-normal fraction, wrap-bound reach) are produced by the writer's own bake, so they cannot exist before the
        # launch; torso_job.step_gates enforces them on the delivered candidate with the full, unfiltered c5_compat.torso_problems.
        metric_problems = [x for x in metric_problems if not x.startswith("bake:")]
    if launch.get("diagnostic") is True:
        # c007 build order W2 / Chronicle contract 2026-10-18: a labelled DIAGNOSTIC build is permitted on a red plan; frozen gates govern promotion only.
        # The mission, dependency, source and derivation checks above still apply.  The metric reds are recorded by the caller, never dropped silently.
        if (prof not in ("torso", "neck-shoulders", "assembly") and prof not in REGION_PROFILES) or launch.get("label") != "DIAGNOSTIC":
            p.append("a diagnostic launch must use the torso, neck-shoulders, assembly or a Part B region profile and carry label DIAGNOSTIC")
        elif not isinstance(launch.get("diagnostic_problems"), list):
            p.append("a diagnostic launch must record the metric problems it did not refuse (diagnostic_problems)")
    else:
        p += metric_problems
    p += reference_problems(root, launch, reference_gate)              # a diagnostic label does not waive it: the region's references and the selected recipe are asked of every build
    return p


ASSEMBLY_PARTS = ("torso", "neck-shoulders", "head", "upper-arms", "forearms", "thighs", "lower-legs", "tail")


def assembly_part_problems(launch, file_sha=_file_sha) -> list:
    """Every part of the assembly is named and its exported mesh hashes to what the launch declares (the assembly rests on those exact bytes, not on a dependency edge)."""
    parts = launch.get("parts")
    if not isinstance(parts, list) or not parts:
        return ["assembly: no parts declared"]
    p, names = [], []
    for x in parts:
        names.append(x.get("name"))
        actual = file_sha(x.get("export_path", ""))
        if actual != x.get("export_sha256"):
            p.append(f"assembly part {x.get('name')!r}: declared {x.get('export_sha256')!r} but {x.get('export_path')!r} hashes to {actual!r}")
        if not x.get("candidate_sha256"):
            p.append(f"assembly part {x.get('name')!r}: no candidate sha256 recorded")
    missing = [n for n in ASSEMBLY_PARTS if n not in names]
    if missing:
        p.append(f"assembly parts missing: {missing}")
    if len(set(names)) != len(names):
        p.append("assembly names a part twice")
    return p


def require_launch(repo_root, launch, **kw) -> None:
    p = launch_problems(repo_root, launch, **kw)
    if p:
        raise LaunchRefused("LAUNCH REFUSED before any Blender or output staging: " + "; ".join(p))
