"""The three verbs that certify, and the one that attests.

    certify-motion   issue a Motion Certificate for one artifact
    certify-release  every advertised platform, at one generation
    attest           record that a person WORE it

NONE OF THEM TRANSMIT ANYTHING. `certify-release` in particular
uploads nothing and builds nothing: it reads evidence already on disk
and says whether it adds up. A verb that could change the thing it is
judging would be a verb nobody should trust.

ALL THREE FAIL CLOSED. Absence of evidence is failure, not silence,
and every refusal is reported at once rather than one per run --
a certificate that reveals its faults one at a time costs an operator
four round trips to fix.

WHY `attest` REFUSES ON A STALE CHAIN. An attestation is a person
saying they wore THIS build. Recording one against a chain that is not
current would back-date it onto a build nobody wore, and the whole
physical layer is worth exactly as much as that never happening.
"""
from __future__ import annotations

import json
from pathlib import Path

from factory.avatar import bridge as bridge_mod
from factory.avatar import ledger as ledger_mod
from factory.avatar import manifest as manifest_mod
from factory.avatar import parity as parity_mod
from factory.avatar import release as release_mod
from factory.motion import applicability as applicability_mod
from factory.motion import certificate as cert_mod
from factory.motion import contracts as contracts_mod
from factory.motion import envelope as envelope_mod
from factory.motion import fingerprint as fingerprint_mod
from factory.motion import ik_matrix as ik_mod
from factory.motion import runs as runs_mod
from factory.motion import store as store_mod
from factory.motion import sweep as sweep_mod
from factory.supervisor.lease import builds_root


class CertifyError(Exception):
    """Something the operator has to fix before anything can be said."""


# --------------------------------------------------------------------
# Reading evidence off disk
# --------------------------------------------------------------------

def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def motion_evidence_dir(repo_root, avatar_id: str,
                        artifact="master") -> Path:
    safe = str(artifact).replace("/", "-")
    return (builds_root(repo_root) / "_avatar" / avatar_id
            / "motion" / "evidence" / safe)


def candidate_evidence_dir(repo_root, avatar_id: str, candidate_sha256: str,
                           artifact="master") -> Path:
    """Where evidence measured on a CANDIDATE (not the promoted master)
    lives: named for its own content hash, beside the artifact
    directory, so it can neither collide with nor be mistaken for the
    master's. `tools/lb_motion.py measure --blend` writes here."""
    base = motion_evidence_dir(repo_root, avatar_id, artifact)
    return base.parent / "_adhoc" / f"{artifact}-{candidate_sha256[:12]}"


def candidate_artifact(candidate_sha256: str) -> str:
    """The artifact name a candidate certificate is stored under."""
    return f"candidate-{candidate_sha256[:12]}"


def _directories(repo_root, avatar_id, artifact) -> list:
    """`artifact` is an artifact name, one evidence directory, or an ordered
    list of directories (`evidence_sources`); later directories win."""
    if isinstance(artifact, (list, tuple)):
        return [Path(d) for d in artifact]
    if isinstance(artifact, Path):
        return [artifact]
    return [motion_evidence_dir(repo_root, avatar_id, artifact)]


def load_sweeps(repo_root, avatar_id: str, artifact="master") -> list:
    """Every sweep report the harnesses have written for this artifact.

    A report that names no sweep is skipped and counted, never
    guessed at: a file the harness half-wrote is not a sweep that ran.
    Over several directories a sweep name appears once, from the LAST
    directory that carries it.
    """
    by_name = {}
    for directory in _directories(repo_root, avatar_id, artifact):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            data = _read_json(path)
            if not isinstance(data, dict) or not data.get("sweep"):
                continue
            by_name[data["sweep"]] = data
    return list(by_name.values())


#: THE FULL-RUN ARM SUMMARY, and the facts only it can state. `arm_sweep.run` writes one report per pose AND `arm.sweep_summary`, whose facts are computed
#: from EVERY sample of the run. Every per-pose report also carries an `arms` block computed from ITS OWN samples, with the same key names. Merged in file
#: order the last per-pose report (`wrist_rotate.json`, alphabetically after `arm_sweep_summary.json`) overwrote the whole-run extrema: sweep_mirror_worst_mm
#: 14.96346 (FAIL) became 1.8684 (PASS) and worst_backward_elbow_deg 125.56547 became 15.71951. These are exactly the facts
#: `factory.motion.sweep.analyse_arm_sweep` derives from the SET of samples; a per-pose report is never authority for them.
SUMMARY_SWEEP = "arm.sweep_summary"
ARM_SWEEP_AGGREGATE_KEYS = (
    "poses_measured", "sample_count", "worst_backward_elbow_deg", "backward_elbow_poses", "rest_twist_consumed_fraction",
    "worst_twist_consumed_fraction", "sweep_mirror_worst_mm", "worst_edge_stretch", "worst_posed_displacement_mm", "chain_breaks", "reach")
ARM_REPORT_PREFIXES = ("arm.", "wrist.")


def _is_arm_pose_report(report: dict) -> bool:
    name = str(report.get("sweep") or "")
    return name != SUMMARY_SWEEP and name.startswith(ARM_REPORT_PREFIXES)


def _run_sweep_layers(repo_root, avatar_id, artifact) -> list:
    """[(directory, [sweep reports])] IN THE SOURCE DIRECTORIES' PRECEDENCE ORDER, honouring `load_sweeps`' rule that a sweep NAME comes from the LAST
    directory carrying it.

    Layers follow the original directory order (never the insertion order of the name map), so a newer run is always applied after an older one and a
    stale summary can never be re-applied over fresh evidence. Within a layer, reports are in file order. An evidence directory resolves to one run, so a
    report stays with the run that wrote it."""
    directories = [d for d in _directories(repo_root, avatar_id, artifact) if d.is_dir()]
    winner = {}
    for index, directory in enumerate(directories):
        for path in sorted(directory.glob("*.json")):
            data = _read_json(path)
            if isinstance(data, dict) and data.get("sweep"):
                winner[data["sweep"]] = (index, path.name, data)
    layers = []
    for index, directory in enumerate(directories):
        reports = [data for (i, _name, data) in sorted(winner.values(), key=lambda row: (row[0], row[1])) if i == index]
        layers.append((directory, reports))
    return layers


def _canonical(sample) -> str:
    return json.dumps(sample, sort_keys=True, separators=(",", ":"), default=str)


def _arm_aggregate_problem(summary: dict, per_pose: list, foreign: list):
    """Why the summary cannot be taken as THIS run's whole-sweep authority, or None.

    The summary is accepted only when (1) no arm per-pose report of ANOTHER run supersedes one of its poses, (2) every per-pose arm report of its run
    carries its samples, (3) the summary's samples are EXACTLY the union of those samples, and (4) every aggregate it states equals a recomputation from
    that union by `sweep.analyse_arm_sweep` (sets and counts included, not only the maxima). Anything else is withheld, never trusted and never
    reduced to the last pose's reading."""
    if foreign:
        return "per-pose arm reports from another run (%s) supersede poses this summary counted" % ", ".join(sorted(foreign))
    arms = (summary.get("facts") or {}).get("arms")
    samples = summary.get("samples")
    if not isinstance(arms, dict) or not isinstance(samples, list):
        return "the summary carries no arms facts or no samples"
    for report in per_pose:
        if not isinstance(report.get("samples"), list):
            return "per-pose report %s carries no samples, so the run's coverage cannot be shown" % report.get("sweep")
    gens = {r.get("generation") for r in per_pose + [summary]}
    if len(gens) > 1:
        return "the run's reports carry more than one generation: %s" % sorted(str(g) for g in gens)
    union = sorted(_canonical(s) for r in per_pose for s in r["samples"])
    if union != sorted(_canonical(s) for s in samples):
        return "the summary's %d samples are not exactly the union of its run's per-pose samples (%d)" % (len(samples), len(union))
    axis = (arms.get("mirroring") or {}).get("mirror_axis_index")
    if not isinstance(axis, int):
        return "the summary records no mirror axis, so its aggregates cannot be recomputed"
    expected = sweep_mod.analyse_arm_sweep(samples, axis, arms.get("eye_height_m"), arms.get("crown_m"))
    stated = dict(arms)
    if isinstance(stated.get("reach"), dict) and isinstance((stated["reach"].get("to_chest") or {}).get("deepest_posed_approach"), dict):
        # `arm_sweep.run` replaces the posed `to_chest` with the geometric floor |upper - lower| and keeps the posed value beside it: compare the posed one
        stated["reach"] = dict(stated["reach"], to_chest=stated["reach"]["to_chest"]["deepest_posed_approach"])
    wrong = {k: {"summary": stated.get(k), "recomputed": expected.get(k)} for k in ARM_SWEEP_AGGREGATE_KEYS if stated.get(k) != expected.get(k)}
    if wrong:
        return "the summary's aggregates disagree with a recomputation from its own samples: %s" % json.dumps(wrong, sort_keys=True, default=str)
    return None


def _unity_subject_facts(found: dict) -> dict:
    """The `arms` facts a Unity rest-state filing established for the GATED
    reference subject, from its own provenance block, else {}."""
    from factory.motion import rigpose_facts as rp

    prov = ((found.get("provenance") or {}).get("rigpose") or {})
    arms = found.get("arms") if isinstance(found.get("arms"), dict) else {}
    named = prov.get("facts") if isinstance(prov.get("facts"), dict) else {}
    return {k: arms[k] for k in rp.GATED_FACTS if k in named and k in arms}


def load_facts(repo_root, avatar_id: str, artifact="master") -> dict:
    """The measured facts the gates read.

    Assembled from whatever the harnesses wrote, deep-merged in a
    stated order so a later wave's numbers replace an earlier wave's
    for the same key rather than being silently ignored.

    A REFERENCE-SUBJECT FACT IS NOT OVERRIDDEN BY A BIND READING. Unity's
    rest filing (`rigpose_facts`) establishes the gated rest facts for the
    supplied humanoid reference. The Blender arm sweep summary reports
    `arms.rest_worst_from_horizontal_deg` for the FBX bind (57.97 degrees
    on arm-v4, arms down). Sweep facts used to overwrite the file's, so the
    certificate scored the bind as though it were the reference. The
    Unity-established value now wins and the displaced sweep reading is
    kept under `provenance.rest_subject_conflicts`.
    """
    facts, unity_subject, conflicts = {}, {}, {}
    for directory in _directories(repo_root, avatar_id, artifact):
        found = _read_json(directory / "facts.json")
        if isinstance(found, dict):
            for section, values in found.items():
                if isinstance(values, dict) and isinstance(facts.get(section), dict):
                    facts[section].update(values)
                else:
                    facts[section] = values
            unity_subject.update(_unity_subject_facts(found))
    # A fact the LAST Unity filing withdrew (`provenance.rigpose.withdrawn`)
    # stays withdrawn even when an older flat legacy facts.json, read
    # earlier, still carries it.
    rig_prov = ((facts.get("provenance") or {}).get("rigpose") or {})
    withdrawn = rig_prov.get("withdrawn") if isinstance(rig_prov, dict) else None
    if isinstance(withdrawn, dict) and isinstance(facts.get("arms"), dict):
        for name in withdrawn:
            facts["arms"].pop(name, None)
    aggregate_withheld = {}
    layers = _run_sweep_layers(repo_root, avatar_id, artifact)
    arm_reports_by_layer = [[r for r in reports if _is_arm_pose_report(r)] for _directory, reports in layers]
    for position, (directory, reports) in enumerate(layers):
        summary = next((r for r in reports if r.get("sweep") == SUMMARY_SWEEP), None)
        per_pose = [r for r in reports if r is not summary]
        # per-pose reports merge everything EXCEPT the whole-sweep aggregates: they are not authority for those
        for report in per_pose:
            for section, values in (report.get("facts") or {}).items():
                if not isinstance(values, dict):
                    continue
                if section == "arms":
                    values = {k: v for k, v in values.items() if k not in ARM_SWEEP_AGGREGATE_KEYS}
                facts.setdefault(section, {}).update(values)
        mine = arm_reports_by_layer[position]
        foreign = [r.get("sweep") for other, group in enumerate(arm_reports_by_layer) if other != position for r in group]
        problem = None
        if summary is not None:
            problem = _arm_aggregate_problem(summary, mine, foreign)
            if problem is None:
                # the full-run summary is the authority for every fact it carries, applied AFTER the per-pose reports of its own run
                for section, values in (summary.get("facts") or {}).items():
                    if isinstance(values, dict):
                        facts.setdefault(section, {}).update(values)
                aggregate_withheld = {}                 # a later run's authoritative summary supersedes an earlier run's withheld one
        elif mine:
            problem = "this run has per-pose arm reports but no %s, and one pose's extrema are not the run's" % SUMMARY_SWEEP
        if problem is not None:
            # NOT FABRICATED: nothing from an older run, a partial run or a single pose stands in for the whole sweep. The gates read UNMEASURED.
            for key in ARM_SWEEP_AGGREGATE_KEYS:
                if isinstance(facts.get("arms"), dict):
                    facts["arms"].pop(key, None)
            aggregate_withheld = {"directory": str(directory), "why": problem, "withheld": list(ARM_SWEEP_AGGREGATE_KEYS)}
    if aggregate_withheld:
        facts.setdefault("provenance", {})["arm_sweep_aggregate"] = aggregate_withheld
    arms = facts.get("arms") if isinstance(facts.get("arms"), dict) else {}
    for name, value in unity_subject.items():
        if arms.get(name) != value:
            conflicts[name] = {"sweep_reading": arms.get(name),
                               "unity_reference": value}
            arms[name] = value
    if conflicts:
        facts.setdefault("provenance", {})["rest_subject_conflicts"] = conflicts
    return facts


def _record_problems(directory: Path, candidate_sha256: str, generation: str,
                     lineage: str) -> list:
    """Every way the RECORDS in one evidence directory contradict the
    candidate they are about to be read as. A directory name or an
    attestation says where a file was put; only the record says what it
    measured, so each one is checked for its own subject:

    * a Unity rest filing (`provenance.rigpose`) must name this candidate
      sha256 and this lineage as its subject -- both, present and equal;
    * a `facts.json` must carry this generation or a rigpose subject;
    * every sweep report must carry this generation, and a Unity sweep that
      says which blend it was filed under must name this sha256.
    """
    problems = []
    facts = _read_json(directory / "facts.json")
    if facts is not None and not isinstance(facts, dict):
        problems.append("facts.json is not an object")
    elif isinstance(facts, dict):
        rig = (facts.get("provenance") or {}).get("rigpose")
        if rig is not None:
            if not isinstance(rig, dict):
                problems.append("provenance.rigpose is not an object")
            else:
                if rig.get("candidate_sha256") != candidate_sha256:
                    problems.append("provenance.rigpose.candidate_sha256 is "
                                    f"{str(rig.get('candidate_sha256'))[:12]!r}, not the candidate")
                if rig.get("avatar_id") != lineage:
                    problems.append(f"provenance.rigpose.avatar_id is {rig.get('avatar_id')!r}, "
                                    f"not {lineage!r}")
        elif facts.get("generation") != generation:
            problems.append(f"facts.json carries generation {facts.get('generation')!r} and no "
                            "rigpose subject; nothing binds it to the candidate")
    for path in sorted(directory.glob("*.json")):
        if path.name == "facts.json":
            continue
        data = _read_json(path)
        if not isinstance(data, dict) or not data.get("sweep"):
            continue
        if data.get("generation") != generation:
            problems.append(f"{path.name} generation {data.get('generation')!r} != {generation}")
        bound = ((data.get("facts") or {}).get("unity") or {}).get("filed_under_sha256")
        if bound is not None and bound != candidate_sha256:
            problems.append(f"{path.name} was filed under {str(bound)[:12]}, not the candidate")
    return problems


def _directory_problems(directory: Path, candidate_sha256: str,
                        generation: str, lineage: str):
    """Why one directory of records may not be read as evidence for this
    candidate, or None. The transaction attestation (if any) must name the
    candidate's sha256 and EVERY record inside must name it as its subject."""
    attestation = _read_json(directory / "_attest" / "run_sweeps.child-attestation.json")
    if isinstance(attestation, dict) and attestation.get("source_sha256") \
            and attestation["source_sha256"] != candidate_sha256:
        return ("attestation names another blend "
                f"({str(attestation['source_sha256'])[:12]})")
    problems = _record_problems(directory, candidate_sha256, generation, lineage)
    return "; ".join(problems) if problems else None


def runs_report(rows) -> dict:
    """The shape a certificate records: which runs (id + manifest sha256)
    supplied its evidence, and which directories were read without
    belonging to a closed run (`legacy_unversioned`)."""
    rows = list(rows)
    return {"runs": rows,
            "legacy_unversioned": [r["dir"] for r in rows
                                   if r.get("kind") == runs_mod.LEGACY],
            "all_versioned": bool(rows) and all(
                r.get("kind") == runs_mod.VERSIONED for r in rows)}


def evidence_sources(repo_root, manifest: dict, candidate_sha256: str,
                     artifact="master") -> dict:
    """Every directory that may hold evidence measured on THIS candidate.

    Blender sweeps are filed by `lb_motion` under the artifact directory
    when the manifest's master pointer names the candidate, while the Unity
    sweep and rest facts are filed under the directory named for the
    candidate's hash; the certificate used to read only one of them. A
    directory is ADMITTED only when (1) its transaction attestation, if it
    has one, names the candidate's sha256, and (2) EVERY record inside it
    names the candidate as its subject (`_record_problems`). A directory
    NAME is not evidence: foreign facts placed in the hash-named directory
    are rejected like any other. One contradicting record rejects the whole
    directory, which is reported and never read. Order: artifact directory
    first, candidate directory last (the candidate's own filing wins).

    RUNS. `lb_motion measure` writes each measurement into its own
    immutable `runs/<run_id>/` directory beside a `CURRENT-RUN.json`
    pointer (`factory.motion.runs`). For such a base directory the CURRENT
    run is what is read, after its files are re-hashed against its
    manifest and the pointer's manifest hash; a run that no longer matches
    rejects the base like any other contradicting directory. Loose files
    beside the pointer (the Unity filing, or evidence measured before runs
    existed) are still admitted, ordered BEFORE the run so the run wins,
    and are reported `legacy_unversioned`. `runs` in the result says which
    run (id + manifest sha256) supplied what.
    """
    avatar_id = manifest["avatar"]["id"]
    generation = ledger_mod.generation_id(candidate_sha256)
    named = candidate_evidence_dir(repo_root, avatar_id, candidate_sha256, artifact)
    shared = motion_evidence_dir(repo_root, avatar_id, artifact)
    admitted, rejected, runs = [], [], []

    def consider(directory, provenance):
        why = _directory_problems(directory, candidate_sha256, generation,
                                  avatar_id)
        if why:
            rejected.append({"dir": directory.as_posix(), "why": why})
            return
        admitted.append(directory)
        runs.append(dict(provenance, dir=directory.as_posix()))

    def consider_unity(base):
        # UNITY FILINGS are their own runs beside the Blender run
        # (`runs.file_unity_run`): the sweep and the rest facts. Read
        # after the flat legacy files and before the Blender run, the
        # position the flat Unity files always had.
        ub = runs_mod.unity_base(base)
        found = runs_mod.resolve(ub)
        if found["kind"] != runs_mod.VERSIONED:
            return
        if found["problems"] or found["run_dir"] is None:
            rejected.append({
                "dir": ub.as_posix(),
                "why": "current Unity filing run failed verification: "
                       + "; ".join(found["problems"])})
            return
        bad = runs_mod.unity_binding_problems(found["run_dir"], candidate_sha256)
        if bad:
            rejected.append({
                "dir": found["run_dir"].as_posix(),
                "why": "Unity filing does not bind the candidate: "
                       + "; ".join(bad)})
            return
        binding = runs_mod.unity_binding(
            _read_json(found["run_dir"] / runs_mod.MANIFEST_NAME))
        consider(found["run_dir"], {
            "kind": runs_mod.VERSIONED, "filing": "unity",
            "run_id": found["run_id"],
            "manifest_sha256": found["manifest_sha256"],
            "blend_sha256": found.get("blend_sha256"),
            "imported_fbx_sha256": binding.get("imported_fbx_sha256"),
            "assemble_report_sha256": binding.get("assemble_report_sha256"),
            "probe_report_sha256": binding.get("probe_report_sha256")})

    for base in (shared, named):
        found = runs_mod.resolve(base)
        if found["kind"] == "absent":
            continue
        if found["kind"] == runs_mod.VERSIONED:
            if found["problems"] or found["run_dir"] is None:
                rejected.append({
                    "dir": base.as_posix(),
                    "why": "current evidence run failed verification: "
                           + "; ".join(found["problems"])})
                continue
            if runs_mod.has_flat_records(base):
                consider(base, {"kind": runs_mod.LEGACY})
            consider_unity(base)
            consider(found["run_dir"], {
                "kind": runs_mod.VERSIONED, "run_id": found["run_id"],
                "manifest_sha256": found["manifest_sha256"],
                "blend_sha256": found.get("blend_sha256")})
            continue
        # no Blender run pointer: the flat files are the (legacy) evidence,
        # unless the directory holds nothing but a Unity filing
        if runs_mod.has_flat_records(base) or runs_mod.resolve(
                runs_mod.unity_base(base))["kind"] != runs_mod.VERSIONED:
            consider(base, {"kind": runs_mod.LEGACY})
        consider_unity(base)
    return {"dirs": admitted, "rejected": rejected,
            "runs": runs_report(runs)}


def declared_anatomy(repo_root, manifest: dict):
    """The manifest's `rig.anatomy_contract`, as a path, or None.

    The manifest schema says what the field is for: "A lineage that is
    not its own product (a replay candidate) names its product's
    contract here." `handprobe.anatomy_for` has read it since the
    five-digit probe; `certify_motion` did not, and resolved the
    manifest's `avatar.id` literally instead -- so the same manifest
    drove the Unity hand probe against lord-z's anatomy and was then
    BLOCKED at certification for having no anatomy. One declaration,
    read by both.
    """
    declared = (manifest.get("rig") or {}).get("anatomy_contract")
    if not isinstance(declared, str) or not declared:
        return None
    return Path(repo_root) / declared


def source_generation(repo_root, manifest: dict):
    """Which generation the SOURCE is at, from link 1."""
    provenance = parity_mod.provenance_block(manifest)
    link = parity_mod.check_source(repo_root, provenance)
    return {"generation": link.get("generation"),
            "source_sha256": link.get("source_sha256"),
            "link": link}


# --------------------------------------------------------------------
# certify-motion
# --------------------------------------------------------------------

def certify_motion(repo_root, manifest: dict, artifact="master",
                   write=True, candidate=None) -> dict:
    """Issue a Motion Certificate for one artifact, or refuse.

    A CANDIDATE IS CERTIFIED AS ITSELF, NEVER AS THE MASTER. With
    `candidate=<blend>` the generation is the candidate's own sha256
    (never the pointer's), the evidence is read from the directory
    named for that hash, and the certificate is stored under the
    artifact `candidate-<sha12>` with a `candidate` block that says
    promotion is withheld. `CURRENT-PC-MASTER.json` is not read and not
    moved: Gary (2026-09-15) asked for the certificate to be built from
    the exact final descendant BEFORE the promotion decision, and this
    is the only way to do that without the record claiming a promotion
    that has not happened.
    """
    from factory.qa import packet_guard as _PG
    _PG.assert_mapping_inputs({"manifest": manifest, "candidate": candidate}, repo_root=repo_root, what="certify_motion", product=(manifest.get("avatar") or {}).get("id"))
    repo_root = Path(repo_root)
    avatar_id = manifest["avatar"]["id"]
    anatomy, motion = contracts_mod.load_pair(
        repo_root, avatar_id, declared_path=declared_anatomy(repo_root, manifest))

    candidate_block = None
    if candidate is not None:
        candidate_path = Path(candidate)
        if not candidate_path.is_file():
            raise CertifyError(f"no candidate blend at {candidate_path}")
        candidate_sha = parity_mod.sha256_file(candidate_path)
        generation = ledger_mod.generation_id(candidate_sha)
        source = {"generation": generation, "source_sha256": candidate_sha,
                  "link": {"status": "CANDIDATE",
                           "why": "certified as a candidate by its own content "
                                  "hash; the master pointer was not consulted"}}
        evidence_dir = candidate_evidence_dir(repo_root, avatar_id, candidate_sha,
                                             artifact)
        candidate_block = {
            "blend": candidate_path.as_posix(),
            "sha256": candidate_sha,
            "evidence_dir": evidence_dir.as_posix(),
            "promotion": "WITHHELD -- this certificate describes the candidate "
                         "named by sha256 above and says nothing about the "
                         "promoted master; CURRENT-PC-MASTER.json is unmoved "
                         "and a master certificate is issued separately after "
                         "promotion, from evidence measured on the promoted bytes",
        }
        artifact = candidate_artifact(candidate_sha)
        found = evidence_sources(repo_root, manifest, candidate_sha)
        sources, sources_rejected = found["dirs"], found["rejected"]
        runs_info = found["runs"]
        facts = load_facts(repo_root, avatar_id, sources)
        sweeps = load_sweeps(repo_root, avatar_id, sources)
    else:
        source = source_generation(repo_root, manifest)
        generation = source["generation"]
        if not generation:
            raise CertifyError(
                "the SOURCE link does not resolve a generation, so there "
                "is nothing to certify AGAINST: "
                + (source["link"].get("why") or "no reason recorded"))
        evidence_dir = motion_evidence_dir(repo_root, avatar_id, artifact)
        sources, sources_rejected = [evidence_dir], []
        pointer = runs_mod.resolve(evidence_dir)
        if pointer["kind"] == runs_mod.VERSIONED and pointer["run_dir"] \
                and not pointer["problems"]:
            sources = [pointer["run_dir"]]
            runs_info = runs_report([{
                "kind": runs_mod.VERSIONED, "run_id": pointer["run_id"],
                "manifest_sha256": pointer["manifest_sha256"],
                "blend_sha256": pointer.get("blend_sha256"),
                "dir": pointer["run_dir"].as_posix()}])
        else:
            if pointer["problems"]:
                sources_rejected = [{
                    "dir": evidence_dir.as_posix(),
                    "why": "current evidence run failed verification: "
                           + "; ".join(pointer["problems"])}]
                sources = []
            runs_info = runs_report(
                [{"kind": runs_mod.LEGACY, "dir": evidence_dir.as_posix()}]
                if sources else [])
        if source.get("source_sha256"):
            # a pointer-named candidate keeps its Unity filing beside the hash
            found = evidence_sources(repo_root, manifest,
                                     source["source_sha256"], artifact)
            sources, sources_rejected = found["dirs"], found["rejected"]
            runs_info = found["runs"]
        facts = load_facts(repo_root, avatar_id, sources)
        sweeps = load_sweeps(repo_root, avatar_id, sources)

    # THE VIEWPOINT IS A MOTION INPUT. It is not measured by any sweep
    # -- it lives in the descriptor -- so it is resolved from the
    # contract's citation and folded into the facts here.
    viewpoint = anatomy.viewpoint(repo_root)
    if viewpoint.get("declared"):
        facts.setdefault("viewpoint", {}).update(
            sweep_mod.analyse_viewpoint(
                viewpoint.get("value"), viewpoint.get("space"),
                (facts.get("arms") or {}).get("skull_top_m")))

    # STATURE, from the contract. Not a sweep measurement either: it
    # is a DECLARATION about which part of the mesh is the head, and
    # the contract is the only thing that can make it. Inferred from a
    # bounding box, this avatar is measured to its ear tips.
    stature = anatomy.stature()
    facts.setdefault("stature", {}).update(
        {"declared": stature["declared"],
         "datum": stature["datum"],
         "excludes": list(stature["excludes"])})
    declared_m = anatomy.stature_m()
    arms = facts.setdefault("arms", {})
    if declared_m and not arms.get("crown_m"):
        # The contract carries the measured crown, so evidence taken
        # before the crown existed can still be scored against it --
        # and the source of the number is recorded, not implied.
        arms["crown_m"] = declared_m
        arms["crown_m_source"] = "anatomy contract stature block"
        if arms.get("biacromial_mm") and not arms.get(
                "biacromial_over_crown"):
            arms["biacromial_over_crown"] = round(
                arms["biacromial_mm"] / (declared_m * 1000.0), 5)

    # THE IK MATRIX. Built here rather than by a harness, because it
    # is arithmetic over ratios and body profiles and needs no mesh.
    ratios = envelope_mod.avatar_ratios(facts.get("arms") or {})
    reach = (facts.get("arms") or {}).get("reach") or {}
    chosen = envelope_mod.release_profiles(
        repo_root, motion.compatibility_profiles, manifest)
    matrix = ik_mod.build(chosen["profiles"], ratios, reach,
                          motion.marginal_fraction,
                          motion.directions,
                          missing_profiles=chosen["missing"])
    ik_facts = {
        "compensating_cell_count": len(matrix["compensating_cells"]),
        "missing_profile_count": len(matrix["missing_profiles"]),
        "unmeasured_cell_count": len(matrix["unmeasured_cells"]),
    }
    # THE KEY IS OMITTED WHEN THE MATRIX IS NOT MEASURABLE, so
    # `directional_reach` reports UNMEASURED rather than PASS. A
    # matrix built from no sweeps has zero FAILING cells, and "no
    # direction we measured failed" is a true sentence about an avatar
    # nobody measured. Omission is how a fact says it does not exist.
    if matrix["measurable"]:
        ik_facts["failed_cell_count"] = len(matrix["failed_cells"])
    facts.setdefault("ik", {}).update(ik_facts)

    def _last(name):
        for directory in reversed(sources):
            found_json = _read_json(directory / name)
            if found_json is not None:
                return found_json
        return None

    articulation = _last("articulation.json")
    motion_fingerprint = None
    if isinstance(articulation, dict):
        motion_fingerprint = fingerprint_mod.motion_fingerprint(
            fingerprint_mod.articulation(**articulation))

    controls = _last("negative-controls.json") or {}

    evidence = {report["sweep"]: {"generation": report.get("generation")}
                for report in sweeps}

    # EYE APPLICABILITY, derived from the candidate's manifest AND the
    # sweep's own recorded eye_look config; see factory.motion.applicability.
    eye_platform = parity_mod.ADVERTISED_TO_BUILD.get(artifact) or "pc"
    eye_decision = applicability_mod.derive_eye_look(
        repo_root, manifest, sweeps, platform=eye_platform)

    certificate = cert_mod.issue(
        anatomy, motion, facts, generation,
        source_sha256=source["source_sha256"],
        sweeps=sweeps, controls=controls,
        motion_fingerprint=motion_fingerprint,
        ik_matrix=matrix, evidence=evidence, artifact=artifact,
        repo_root=repo_root,
        applicability=eye_decision["evidence"],
        applicability_refusals=eye_decision["refusals"],
        evidence_runs=runs_info)
    certificate["gate_applicability_notes"] = eye_decision["notes"]
    certificate["ratios"] = ratios
    certificate["viewpoint"] = viewpoint
    certificate["profiles_refused"] = chosen["refused_owner_reference"]
    # HOW THE MANIFEST'S avatar.id REACHED THIS ANATOMY. A manifest id
    # is not a contract name (`lord-z-replay-r1` is a verification
    # build of product `lord-z`), so the certificate says which join
    # was used -- the literal file, the identity contract, or the
    # manifest's own `rig.anatomy_contract` declaration.
    certificate["anatomy_resolution"] = {
        "manifest_avatar_id": avatar_id,
        "declared_in_manifest": (manifest.get("rig") or {}).get(
            "anatomy_contract"),
        "resolved": dict(anatomy.resolution or {},
                         path=str((anatomy.resolution or {}).get("path") or "")),
        "loaded": anatomy.path,
        "contract_avatar_id": anatomy.avatar_id,
    }
    if candidate_block is not None:
        certificate["candidate"] = candidate_block
    certificate["evidence_sources"] = {
        "admitted": [Path(d).as_posix() for d in sources],
        "rejected": sources_rejected,
        "bound_to_sha256": source["source_sha256"],
    }
    if avatar_id != certificate.get("avatar_id"):
        # STORED WHERE THE READERS LOOK. `avatar_id` is the anatomy contract's
        # id (`lord-z`); human-test, certify-release and attest all read by
        # the manifest's lineage id, so a test lineage's certificate was
        # written where none of them could find it.
        certificate["lineage_id"] = avatar_id

    # THE FULL CONTENT, hashed once everything is in place and BEFORE it is stored. `certificate_sha256` (from `issue`) covers the issue body only, because the fields above are added
    # after it; a reader that wants to know the STORED bytes are what was issued needs this. Older certificates lack it and are kept exactly as they were (they validate by the issue digest only).
    certificate["certificate_content_sha256"] = cert_mod.digest(
        {k: v for k, v in certificate.items() if k not in ("certificate_content_sha256", "stored")})
    if write:
        certificate["stored"] = store_mod.write(repo_root, certificate)
    return certificate


# --------------------------------------------------------------------
# attest
# --------------------------------------------------------------------

def attest(repo_root, manifest: dict, advertised: str, worn: bool,
           notes=None, recorded_by=None) -> dict:
    """Record that a person WORE this build, at this generation.

    REFUSES ON A STALE CHAIN. Recording an attestation against a chain
    that is not current would back-date it onto a build nobody wore,
    and the physical layer is worth exactly as much as that never
    happening.
    """
    from factory.qa import packet_guard as _PG
    _PG.assert_mapping_inputs(manifest, repo_root=repo_root, what="attest", product=(manifest.get("avatar") or {}).get("id"))
    repo_root = Path(repo_root)
    avatar_id = manifest["avatar"]["id"]
    led = ledger_mod.Ledger.load(repo_root, avatar_id)
    intended = led.intended_generation()
    chain = parity_mod.chain(repo_root, manifest, advertised, led,
                            intended)

    refusals = []
    if not worn:
        refusals.append(
            "an attestation records that a person WORE the build. "
            "Pass --worn; nothing here is inferred.")
    generation = chain.get("generation")
    if not generation:
        refusals.append(
            "no generation is established for this platform, so there "
            "is nothing an attestation could be current FOR")
    for name in ("source", "fbx", "unity_import", "build", "server"):
        link = chain["links"][name]
        if link["status"] not in parity_mod.SATISFIED:
            refusals.append(
                f"link {name} is {link['status']}: {link['why']}")

    certificate = store_mod.current(repo_root, avatar_id, advertised,
                                    generation)
    if certificate is None:
        certificate = store_mod.current(repo_root, avatar_id,
                                        "master", generation)
    if certificate is None:
        refusals.append(
            f"no Motion Certificate is current for generation "
            f"{generation}; an attestation of an uncertified build "
            f"records an opinion about nothing measurable")

    record = {
        "schema": "af-physical-attestation/1",
        "avatar_id": avatar_id,
        "platform": advertised,
        "generation": generation,
        "intended_generation": intended,
        "worn": bool(worn),
        "notes": notes,
        "recorded_by": recorded_by,
        "at_utc": ledger_mod.utc_now(),
        "chain": {name: chain["links"][name]["status"]
                  for name in parity_mod.LINKS},
        "motion_certificate_id": (certificate or {}).get(
            "certificate_id"),
        "motion_fingerprint": (certificate or {}).get(
            "motion_fingerprint"),
        "refusals": refusals,
        "recorded": not refusals,
    }
    if refusals:
        return record

    row = led.append(
        "platform_attested", repo_root=repo_root,
        platform=advertised, generation=generation,
        intended_generation=intended,
        # LIVE_SERVER, and only ever that. This verb already refuses
        # unless link 5 is current, so the thing it attests is by
        # construction the package VRChat serves. Stamping it makes
        # that structural fact readable rather than inferable, and
        # keeps a LOCAL_BUILD_TEST result from ever being counted here.
        environment="LIVE_SERVER",
        motion_certificate_id=record["motion_certificate_id"],
        motion_certificate_sha256=(certificate or {}).get(
            "certificate_sha256"),
        attestation_ref=f"{advertised}:{generation}",
        recorded_by=recorded_by,
        why=notes or "worn and reported working by a person")
    record["ledger_row"] = row
    led.write(repo_root)
    return record


def invalidate_attestations(repo_root, manifest: dict,
                            before_fingerprint, after_fingerprint,
                            viewpoint_before=None,
                            viewpoint_after=None,
                            platforms=None, why=None) -> dict:
    """Apply the §13 invalidation rules to the ledger.

    THE DISCRIMINATOR IS MECHANICAL, not editorial. An attestation
    carries forward only when the motion fingerprint is byte-identical
    across the change AND the viewpoint is unchanged. Nobody argues
    about whether a change "really" affected motion.
    """
    repo_root = Path(repo_root)
    avatar_id = manifest["avatar"]["id"]
    decision = fingerprint_mod.may_carry_forward(
        {"motion_fingerprint": before_fingerprint},
        {"motion_fingerprint": after_fingerprint},
        viewpoint_before, viewpoint_after)
    if decision["may_carry_forward"]:
        return {"invalidated": [], "decision": decision}

    led = ledger_mod.Ledger.load(repo_root, avatar_id)
    wanted = set(platforms
                 or parity_mod.advertised_platforms(manifest))

    # WALK THE ATTESTATIONS THEMSELVES, not the platform's current
    # server generation. An attestation records a generation of its
    # own, and the two are not the same thing: this first asked the
    # ledger which generation the SERVER holds, so an attestation
    # given for a build that had not been server-confirmed -- or one
    # whose platform has since moved on -- was silently left standing
    # by the very function whose job is to withdraw it.
    live = []
    seen = set()
    for row in led.rows:
        if row.get("event") != "platform_attested":
            continue
        advertised = row.get("platform")
        generation = row.get("generation")
        if advertised not in wanted or not generation:
            continue
        key = (advertised, generation)
        if key in seen:
            continue
        seen.add(key)
        if led.attestation(advertised, generation) is not None:
            live.append(key)

    invalidated = []
    for advertised, generation in live:
        led.append("attestation_invalidated", repo_root=repo_root,
                   platform=advertised, generation=generation,
                   why=why or "; ".join(decision["reasons"]))
        invalidated.append({"platform": advertised,
                            "generation": generation})
    if invalidated:
        led.write(repo_root)
    return {"invalidated": invalidated, "decision": decision}


# --------------------------------------------------------------------
# certify-release
# --------------------------------------------------------------------

def certify_release(repo_root, manifest: dict) -> dict:
    """Every advertised platform, at the intended generation.

    Uploads nothing, builds nothing, and fails closed. The verdict is
    RELEASE_CERTIFIED only when every advertised platform is
    physically verified at the intended generation with all six links
    current, the master holds a current Motion Certificate, every
    derivative holds its own AND passes behavioural parity, and no
    platform is stale.
    """
    from factory.qa import packet_guard as _PG
    _PG.assert_mapping_inputs(manifest, repo_root=repo_root, what="certify_release", product=(manifest.get("avatar") or {}).get("id"))
    repo_root = Path(repo_root)
    from factory.limbs import armdiagnostic
    armdiagnostic.refuse_diagnostic(repo_root, manifest, verb="certify-release")
    avatar_id = manifest["avatar"]["id"]
    led = ledger_mod.Ledger.load(repo_root, avatar_id)
    intended = led.intended_generation()

    master = store_mod.current(repo_root, avatar_id, "master",
                              intended)
    master_summary = (cert_mod.summarise(master) if master else None)

    # LOOKED UP AT THE INTENDED GENERATION, NOT THE PLATFORM'S OWN.
    #
    # This first asked for the certificate current at whatever
    # generation the SERVER holds for each platform, which reads as
    # the careful choice and is the deadlock: a stale Windows platform
    # then has no certificate for its old generation, so `may_publish`
    # refuses it -- and being stale is precisely the reason to
    # publish. The safety system would have prevented the repair.
    #
    # The certificate that matters is the one for the artefact ABOUT
    # TO BE TRANSMITTED, which is the intended generation. For release
    # certification the two coincide anyway, because a platform not at
    # the intended generation is already refused by name.
    by_platform, parity_by_platform = {}, {}
    for advertised in parity_mod.advertised_platforms(manifest):
        derivative = store_mod.current(repo_root, avatar_id,
                                       advertised, intended)
        by_platform[advertised] = (
            cert_mod.summarise(derivative) if derivative else None)
        parity_by_platform[advertised] = _behavioural_parity(
            repo_root, avatar_id, advertised, master, derivative)

    verdict = release_mod.evaluate(
        repo_root, manifest, ledger=led,
        motion_by_platform=by_platform,
        master_motion=master_summary,
        parity_by_platform=parity_by_platform)
    verdict["master_certificate"] = master_summary
    verdict["derivative_certificates"] = by_platform
    return verdict


def _behavioural_parity(repo_root, avatar_id, advertised, master,
                        derivative):
    """Master against derivative, by measured outcome.

    Returns None when either side has no evidence, and None is NOT a
    pass: `release.evaluate` treats an absent parity verdict as a
    refusal, because "we never compared them" and "they agree" are
    different statements.
    """
    if master is None or derivative is None:
        return None
    outcomes = _read_json(
        runs_mod.effective_dir(motion_evidence_dir(
            repo_root, avatar_id, "master")) / "outcomes.json")
    derivative_outcomes = _read_json(
        runs_mod.effective_dir(motion_evidence_dir(
            repo_root, avatar_id, advertised)) / "outcomes.json")
    if not outcomes or not derivative_outcomes:
        return None
    return fingerprint_mod.compare_behaviour(
        {"motion_fingerprint": master.get("motion_fingerprint"),
         "outcomes": outcomes},
        {"motion_fingerprint": derivative.get("motion_fingerprint"),
         "outcomes": derivative_outcomes})


# --------------------------------------------------------------------
# Opening a generation
# --------------------------------------------------------------------

def open_generation(repo_root, manifest: dict, why=None) -> dict:
    """Promoting a master OPENS a release round.

    Idempotent: opening a generation that is already the intended one
    appends nothing. The ledger is append-only, and appending a
    duplicate row every time somebody runs a verb would make its own
    history unreadable.
    """
    from factory.qa import packet_guard as _PG
    _PG.assert_mapping_inputs(manifest, repo_root=repo_root, what="open_generation", product=(manifest.get("avatar") or {}).get("id"))
    repo_root = Path(repo_root)
    avatar_id = manifest["avatar"]["id"]
    source = source_generation(repo_root, manifest)
    generation = source["generation"]
    if not generation:
        raise CertifyError(
            "the SOURCE link does not resolve a generation: "
            + (source["link"].get("why") or "no reason recorded"))
    led = ledger_mod.Ledger.load(repo_root, avatar_id)
    if led.intended_generation() == generation:
        return {"opened": False, "generation": generation,
                "why": "this generation is already the intended one"}
    row = led.append("generation_opened", repo_root=repo_root,
                     generation=generation,
                     intended_generation=generation,
                     source_sha256=source["source_sha256"],
                     why=why or "a new master was promoted")
    led.write(repo_root)
    return {"opened": True, "generation": generation, "row": row}


def record_upload(repo_root, manifest: dict, advertised: str,
                  outcome: dict) -> dict:
    """One `platform_uploaded` row, written when something was sent.

    OBSERVED, not promised: the caller passes the publish outcome and
    this refuses to write a row when nothing was transmitted. A ledger
    that records uploads which did not happen is worse than no ledger,
    because link 5 binds a server package to these rows by time.
    """
    from factory.qa import packet_guard as _PG
    _PG.assert_mapping_inputs({"manifest": manifest, "outcome": outcome}, repo_root=repo_root, what="record_upload", product=(manifest.get("avatar") or {}).get("id"))
    repo_root = Path(repo_root)
    avatar_id = manifest["avatar"]["id"]
    if not outcome.get("uploaded"):
        return {"recorded": False,
                "why": "nothing was transmitted, so there is no "
                       "upload to record"}
    led = ledger_mod.Ledger.load(repo_root, avatar_id)
    source = source_generation(repo_root, manifest)
    evidence = outcome.get("evidence") or {}
    parity = evidence.get("source_parity") or {}
    links = parity.get("links") or {}
    staged = ((links.get("build") or {}).get("staged_digests"))
    row = led.append(
        "platform_uploaded", repo_root=repo_root,
        platform=advertised,
        generation=source["generation"],
        intended_generation=led.intended_generation(),
        source_sha256=source["source_sha256"],
        staged_digests=staged,
        bundle_sha256=evidence.get("bundle_sha256"),
        bundle_bytes=evidence.get("bundle_bytes"),
        upload_started_utc=(outcome.get("upload_run") or {})
        .get("report", {}).get("upload_started_utc"),
        server_binding=ledger_mod.TIMESTAMP_CORRELATION,
        motion_certificate_id=(outcome.get("motion_certificate")
                               or {}).get("certificate_id"),
        why="a private upload was observed to complete")
    led.write(repo_root)
    return {"recorded": True, "row": row}


def load_manifest(repo_root, avatar_id: str) -> dict:
    path = manifest_mod.manifest_path(repo_root, avatar_id)
    data = manifest_mod.load(path, repo_root)
    data["_path"] = str(path)
    return data


def advertised_for(platform: str):
    """The advertised name for a build-platform key, or None."""
    for name, key in parity_mod.ADVERTISED_TO_BUILD.items():
        if key == platform:
            return name
    return None


#: Re-exported so the CLI does not have to know which module owns what.
DEFAULT_PLATFORM = bridge_mod.DEFAULT_PLATFORM
