"""Region form checks: step 4 of the ratified region authoring standard (fidelity vs authority), run by software from a subject's own measured data.

WHY (Gary, 2026-11-15, after a forearm target that was visibly worse than the current arm reached a displayed review).  The torso had a comparison that catches a flattened
abdomen and the shipped head had a lip separator written after both lips followed the jaw.  Both were built for one part and enforced for one part.  This module is the shared
half: which declared regions OWE a check, where its evidence lives, how it is re-read at approval readiness, and how its result is reported.  The part-specific half is each
check function below (`CHECKS`): a recipe-specific measurement, as the head had for eyes and lips.

Contract: contracts/workflow/region-form-checks.json.  Evidence: avatar-projects/<product>/form-evidence/<scope>/<subject sha256>.json (af-region-form-evidence/1).
Nothing here is a visual verdict; a passing check leaves the two visual reviews exactly as required as before.  A result is recomputed from the hash-bound inputs; the cache
under the runtime builds root holds the computation only, keyed by inputs, code and contract."""
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

SCHEMA = "af-region-form-evidence/1"
CONTRACT = "contracts/workflow/region-form-checks.json"
PRESENT, ABSENT, UNMEASURED, UNRESOLVED = "PRESENT", "ABSENT", "UNMEASURED", "UNRESOLVED"


class FormRefused(ValueError):
    pass


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _jload(p):
    try:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d


def load_contract(repo) -> dict:
    d = _jload(Path(repo) / CONTRACT)
    if not isinstance(d, dict) or d.get("schema") != "af-region-form-checks/1" or not isinstance(d.get("region_types"), dict) or not isinstance(d.get("checks"), dict):
        raise FormRefused("the region form-check contract (%s) is not available or cannot be read: which checks a declared region owes cannot be established" % CONTRACT)
    return d


def evidence_path(repo, product, scope, sha) -> Path:
    return Path(repo) / "avatar-projects" / str(product) / "form-evidence" / str(scope) / ("%s.json" % sha)


OWED, NOT_APPLICABLE, MISSING, UNKNOWN = "OWED", "NOT_APPLICABLE", "COVERAGE_MISSING", "COVERAGE_UNKNOWN"


def _text(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def required(repo, product, scope, purpose) -> dict:
    """{coverage, checks [..], region_type, declared_by, why}: what a request of `purpose` for `scope` owes, derived from the avatar's OWN anatomy contract (the regions
    factory.avatar.region_mechanics.required_regions derives from contracts/anatomy/<product>.json) and its own surface declarations (PROJECT.json surface_scopes; a garment or
    accessory may be declared by its own reference package).  Four answers, never merged (review 2026-11-15 finding 2):
      OWED               an actual part whose type has a software check for this purpose: `checks` names them
      NOT_APPLICABLE     the contract says why no form check applies (not a body part; or this purpose is judged elsewhere): nothing is owed, and it is reported
      COVERAGE_MISSING   an actual body part for which NO check exists for this purpose: its own applicable evidence does not exist, so the request stays with the Lead
      COVERAGE_UNKNOWN   nothing this avatar declares names the scope: which part it shows is not established, so the request stays with the Lead
    A declaration or contract that cannot be read raises: unknown is never none."""
    from factory.avatar import reference_package as RP
    try:
        rpc = RP.load_contract(repo)
        pkg, unreadable = RP.load(repo, product, scope)
        if unreadable:
            raise FormRefused(str(unreadable))
        anatomy = Path(repo) / "contracts" / "anatomy" / ("%s.json" % product)
        decl = RP._declaration(repo, product, scope, pkg, rpc)
        if anatomy.exists() and decl["anatomy_contract"] != "PRESENT":
            raise FormRefused("the anatomy contract of %s is present and cannot be read: the parts this avatar has are unknown, not none" % product)
    except FormRefused:
        raise
    except Exception as exc:  # noqa: BLE001 - a declaration that cannot be evaluated is unknown coverage, never an absence
        raise FormRefused("the declarations of %s cannot be read (%s: %s): which parts it has is unknown" % (product, type(exc).__name__, " ".join(str(exc).split())[:160])) from exc
    if decl["declaration_problems"]:
        raise FormRefused("; ".join(decl["declaration_problems"]))
    rt, by = decl["region_type"], decl["declared_by"]
    if not decl["region_declared"] or not rt:
        return {"coverage": UNKNOWN, "checks": [], "region_type": None, "declared_by": None,
                "why": "%s is not a region of the anatomy contract of %s (%s), not a surface scope its PROJECT.json declares, and no reference package declares it: which part of the "
                       "avatar this scope shows is not established (declare it with its region type, or request a declared region)"
                       % (scope, product, "contracts/anatomy/%s.json" % product if decl["anatomy_contract"] == "PRESENT" else "it has none")}
    contract = load_contract(repo)
    spec = contract["region_types"].get(rt)
    base = {"region_type": rt, "declared_by": by}
    whole = isinstance(spec, dict) and "not_applicable" in spec
    entry = spec if whole else (spec.get(purpose) if isinstance(spec, dict) else None)
    if isinstance(entry, dict) and _text(entry.get("not_applicable")):
        if whole and decl["body_region"] is not False:
            raise FormRefused("the form-check contract calls region type %s not applicable as a whole while the reference contract calls it a body region: nothing is assumed" % rt)
        return {**base, "coverage": NOT_APPLICABLE, "checks": [], "why": "%s is declared a %s by %s; no form check applies to a %s request: %s" % (scope, rt, by, purpose, entry["not_applicable"])}
    if not isinstance(entry, list) or not entry:
        return {**base, "coverage": MISSING, "checks": [],
                "why": "%s is a %s of this avatar (declared by %s); no software form check exists for a %s request of a %s, and a check made for another kind of part is not "
                       "borrowed: its own applicable evidence is missing" % (scope, rt, by, purpose, rt)}
    unknown = [c for c in entry if c not in CHECKS or c not in contract["checks"]]
    if unknown:
        raise FormRefused("the contract names form check(s) %s for %s, which the code does not implement: nothing is assumed passed" % (", ".join(unknown), rt))
    return {**base, "coverage": OWED, "checks": list(entry), "why": "%s is a %s of this avatar (declared by %s); a %s request owes: %s" % (scope, rt, by, purpose, ", ".join(entry))}


# --------------------------------------------------------------------------------------------------------------------------------------------- the checks
def _finding(name, state, reading, **more):
    return {"finding": name, "state": state, "reading": reading, "detected_by": "software, from the bound files", **more}


def limb_taper(fine_profile, cfg) -> dict:
    """Does the segment narrow from its fullest section toward the distal joint?  `fine_profile` is the part scanner's [{fraction, width, depth}] (metres)."""
    lo, hi, tol = float(cfg["from_fraction"]), float(cfg["to_fraction"]), float(cfg["max_rewidening_fraction"])
    worst, rows = None, {}
    for key in ("width", "depth"):
        st = [(float(x["fraction"]), float(x[key]) * 1000.0) for x in fine_profile if x.get(key) and lo - 1e-9 <= float(x["fraction"]) <= hi + 1e-9]
        if len(st) < 6:
            return _finding("taper_rewidening", UNMEASURED, "fewer than six closed sections between %.2f and %.2f of the span: the taper of the %s cannot be read" % (lo, hi, key))
        fr, val = np.array([a for a, _ in st]), np.array([b for _, b in st])
        if not np.all(np.isfinite(val)) or not np.all(np.isfinite(fr)) or float(val.max()) <= 0:
            return _finding("taper_rewidening", UNMEASURED, "the %s of the sections is not a finite positive length at every station: the taper cannot be read" % key)
        i = int(np.argmax(val))
        best = (0.0, None, None)
        low_j = i
        for j in range(i + 1, len(val)):
            if val[j] < val[low_j]:
                low_j = j
            rise = (val[j] - val[low_j]) / val[i]
            if rise > best[0]:
                best = (float(rise), low_j, j)
        rows[key] = {"fullest_mm": round(float(val[i]), 1), "fullest_at": float(fr[i]), "rewidening_fraction": round(best[0], 4),
                     "narrowest_before_mm": round(float(val[best[1]]), 1) if best[1] is not None else None, "narrowest_before_at": float(fr[best[1]]) if best[1] is not None else None,
                     "rewidened_mm": round(float(val[best[2]]), 1) if best[2] is not None else None, "rewidened_at": float(fr[best[2]]) if best[2] is not None else None}
        if worst is None or best[0] > rows[worst]["rewidening_fraction"]:
            worst = key
    r = rows[worst]
    if r["rewidening_fraction"] > tol:
        return _finding("taper_rewidening", PRESENT, "the %s narrows to %.1f mm at %.2f of the span and widens again to %.1f mm at %.2f (%.1f%% of its fullest %.1f mm; limit %g%%): a swelling above a waist, "
                        "not a gradual taper" % (worst, r["narrowest_before_mm"], r["narrowest_before_at"], r["rewidened_mm"], r["rewidened_at"], 100 * r["rewidening_fraction"], r["fullest_mm"], 100 * tol),
                        measured=rows)
    return _finding("taper_rewidening", ABSENT, "width and depth do not widen again after their fullest station by more than %g%% (largest %.1f%%, in the %s)" % (100 * tol, 100 * r["rewidening_fraction"], worst),
                    measured=rows)


def check_limb_form(repo, product, scope, inputs, cfg, workdir) -> list:
    from factory.generation import part_scan as PS
    lm = _jload(inputs["landmarks"])
    if not isinstance(lm, dict) or any(not isinstance(lm.get(k), list) or len(lm[k]) != 3 for k in ("elbow", "wrist")):
        return [_finding("limb_form", UNMEASURED, "the landmark file does not give the two joints (elbow / wrist as [x, y, z]) in the geometry's space")]
    marks = {"elbow": lm["elbow"], "wrist": lm["wrist"], **({"flexion": lm["flexion"], "flexion_source": lm.get("flexion_source", "the form evidence's landmark file")} if lm.get("flexion") else {})}
    try:
        rec = PS.scan_file(inputs["geometry"], repo=repo, product=product, region=scope, region_type="limb_segment", landmarks=marks, out_dir=workdir,
                           subject={"kind": "subject", "sha256": _sha(inputs["geometry"])})
    except Exception as exc:  # noqa: BLE001 - a geometry the scanner cannot read is unmeasured, never clean
        return [_finding("limb_form", UNMEASURED, "the part scanner could not read the geometry (%s: %s)" % (type(exc).__name__, " ".join(str(exc).split())[:200]))]
    return limb_findings(rec, cfg)


def limb_findings(scan_record, cfg) -> list:
    """The limb form findings of ONE part-scanner record: the taper and the oblique ridges.  The single reading of a scanner record, used for a scan made now from bound files
    (check_limb_form) and for a scan saved earlier of the same bytes (_from_part_scan), so the two cannot decide differently about one geometry (review of 437d6833).  A ridge
    the scanner measures is PRESENT here whatever the avatar's review history says: the standing rejections are the scanner gate's own, separate, question."""
    from factory.generation import part_scan as PS
    meas = (scan_record or {}).get("measurements") or {}
    if not meas.get("fine_profile"):
        return [_finding("limb_form", UNMEASURED, "the segment was not located in the geometry: %s" % "; ".join(((scan_record or {}).get("identification") or {}).get("reasons") or ["no reason recorded"])[:300])]
    out = [limb_taper(meas["fine_profile"], cfg["taper"])]
    rid = meas.get("ridges") or {}
    state = {PS.PRESENT: PRESENT, PS.ABSENT: ABSENT, PS.UNCERTAIN: UNRESOLVED}.get(rid.get("status"), UNMEASURED)
    out.append(_finding("oblique_ridges", state, rid.get("reading") or rid.get("why") or "the ridge measurement did not run",
                        measured={k: rid.get(k) for k in ("relief_rms_mm", "relief_p95_mm", "energy_above_10_deg", "coherence", "ridge_angle_from_axis_deg") if k in rid}))
    return out


def check_torso_relief(repo, product, scope, inputs, cfg, workdir) -> list:
    from factory.avatar import c5_compat as C
    from factory.avatar import c5_torso as T
    try:
        pn = np.load(inputs["plan"])
        rings = _jload(inputs["rings"])
        par = (_jload(inputs["parameters"]) or {}).get("parameters") or {}
        F, o = [], 0
        for n in pn["F_len"]:
            F.append([int(x) for x in pn["F"][o:o + n]])
            o += int(n)
        P = np.load(inputs["delivered"])["V"] if inputs.get("delivered") else pn["V"]
        sv, sf = pn["source_surface_V"].astype(float), pn["source_surface_F"].astype(np.int64)
        x_sh, z_top, z_hip = float(par["shoulder_planes"]["left_x_m"]["value"]), float(par["cut_planes"]["upper_girdle_z_m"]["value"]), float(par["cut_planes"]["lower_shorts_z_m"]["value"])
        idx = np.arange(len(sv))
        idx = idx[(np.abs(sv[idx, 0]) < x_sh - 0.015) & (sv[idx, 2] > z_hip + 0.015) & (sv[idx, 2] < z_top - 0.015)]
        open_e = {(L[i], L[(i + 1) % len(L)]) for r in rings.values() for L in [r["loop"]] for i in range(len(L))}
        bands = {n: tuple(r["value"]) for n, r in par["relief_bands_3d"].items()}
        rel = T.relief_metrics(P, F, sv, T.master_vertex_normals(sv, sf), idx, authored_face=pn["authored_face"].astype(bool), declared_open_edges=open_e, bands=bands, source_faces=sf)
    except Exception as exc:  # noqa: BLE001 - relief that cannot be measured is a failure of the check, never a pass
        return [_finding("torso_relief", UNMEASURED, "preserved relief could not be measured (%s: %s)" % (type(exc).__name__, " ".join(str(exc).split())[:200]))]
    scored = {n: {k: (rel.get(n) or {}).get("scored", {}).get(k) for k in ("rms_ratio", "corr", "fold_fraction")} for n in ("abdomen_front", "midline_abdomen", "chest_front", "obliques_front", "back")}
    problems = C.relief_problems(rel)
    if problems:
        return [_finding("flattened_or_displaced_relief", PRESENT, "; ".join(problems), measured=scored)]
    return [_finding("flattened_or_displaced_relief", ABSENT, "every band keeps the source's relief amplitude and pattern within the limits", measured=scored)]


def check_lip_separation(repo, product, scope, inputs, cfg, workdir) -> list:
    try:
        d = np.load(inputs["mouth"])
        pts, delta, up = d["points"].astype(float), d["jaw_open_delta"].astype(float), d["up"].astype(float)
        upper, lower = d["upper_lip"].astype(int), d["lower_lip"].astype(int)
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape != delta.shape or not len(upper) or not len(lower):
            raise ValueError("points and jaw_open_delta must be (N, 3) arrays of the same shape and both lip rows must be named")
        if up.shape != (3,) or not np.all(np.isfinite(up)) or not np.all(np.isfinite(pts)) or not np.all(np.isfinite(delta)):
            raise ValueError("points, jaw_open_delta and up must be finite numbers")
        length = float(np.linalg.norm(up))
        if not np.isfinite(length) or length < 1e-9:
            raise ValueError("the up axis has no direction (length %r): the opening cannot be measured along it" % length)
        if min(int(upper.min()), int(lower.min())) < 0 or max(int(upper.max()), int(lower.max())) >= len(pts):
            raise ValueError("a lip row names a vertex the points do not have")
        up = up / length
    except Exception as exc:  # noqa: BLE001
        return [_finding("lips_follow_jaw", UNMEASURED, "the mouth data is not a valid measurement (%s: %s): unmeasured, not clean" % (type(exc).__name__, str(exc)[:160]))]
    gap = lambda P: float(P[upper].mean(0) @ up - P[lower].mean(0) @ up)
    rest, opened = gap(pts) * 1000.0, gap(pts + delta) * 1000.0
    lower_move, upper_move = float(np.linalg.norm(delta[lower], axis=1).mean()) * 1000.0, float(np.linalg.norm(delta[upper], axis=1).mean()) * 1000.0
    follow = upper_move / lower_move if lower_move > 1e-9 else None
    m = {"rest_gap_mm": round(rest, 2), "open_gap_mm": round(opened, 2), "opening_mm": round(opened - rest, 2), "lower_lip_motion_mm": round(lower_move, 2), "upper_lip_motion_mm": round(upper_move, 2),
         "upper_lip_follow_fraction": round(follow, 3) if follow is not None else None}
    need, lim = float(cfg["min_opening_mm"]), float(cfg["max_upper_lip_follow_fraction"])
    if not all(np.isfinite(v) for v in (rest, opened, lower_move, upper_move)) or (follow is not None and not np.isfinite(follow)):
        return [_finding("lips_follow_jaw", UNMEASURED, "the lip gap or the lip motion did not come out as a finite number (rest %r mm, open %r mm): unmeasured, not clean" % (rest, opened))]
    if lower_move <= 1e-9:
        return [_finding("lips_follow_jaw", UNMEASURED, "the jaw-open shape does not move the lower lip at all: nothing opens", measured=m)]
    if opened - rest < need or opened < 0 or (follow is not None and follow > lim):
        return [_finding("lips_follow_jaw", PRESENT, "the lip gap goes from %.2f mm at rest to %.2f mm with the jaw-open shape (opening %.2f mm; at least %.1f mm is needed) and the upper lip moves %.0f%% as far as the "
                         "lower lip (limit %.0f%%): both lips follow the jaw" % (rest, opened, opened - rest, need, 100 * (follow or 0), 100 * lim), measured=m)]
    return [_finding("lips_follow_jaw", ABSENT, "the lip gap opens from %.2f mm to %.2f mm and the upper lip moves %.0f%% as far as the lower lip" % (rest, opened, 100 * (follow or 0)), measured=m)]


CHECKS = {"limb_form": (check_limb_form, ("geometry", "landmarks")), "torso_relief": (check_torso_relief, ("plan", "rings", "parameters")), "lip_separation": (check_lip_separation, ("mouth",))}
# per check: the input that IS the surface a reviewer was shown, and the inputs that must come from that same surface when they were exported from another file
SHOWN = {"limb_form": lambda refs: "geometry", "torso_relief": lambda refs: "delivered" if "delivered" in refs else "plan", "lip_separation": lambda refs: "mouth"}
EXPORTED = {"limb_form": ("geometry", "landmarks"), "torso_relief": ("plan", "rings", "delivered"), "lip_separation": ("mouth",)}
STEP_RECEIPT_SCHEMA = "af-diagnostic-step-receipt/1"


def shown_geometry(repo, product, sha, scope, purpose, subject_kind) -> tuple:
    """(sha256 of the geometry a reviewer is shown for this subject, how it was established, problem).  A candidate is shown as its own bytes.  A proposed target is a manifest:
    the geometry shown is the `rendered_subject` its manifest names, read from the review record on file for this exact manifest (the same file the native render must have used)."""
    if subject_kind != "target":
        return sha, "the subject's own bytes", None
    from factory.qa import approval_readiness as AR
    try:
        entry = AR._json(AR.record_path(repo, product, sha, scope, purpose=purpose, subject_kind="target"))
        packet = AR._json(AR._file(repo, entry.get("packet"), "packet"))
        if (packet.get("subject") or {}).get("sha256") != sha:
            raise ValueError("the review record's packet is for another manifest")
        target = AR._json(AR._file(repo, packet.get("subject"), "target manifest"))
        AR._file(repo, target.get("rendered_subject"), "target geometry")
        return target["rendered_subject"]["sha256"], "the geometry the target's manifest renders (rendered_subject)", None
    except Exception as exc:  # noqa: BLE001 - a manifest that cannot be read identifies no geometry
        return None, None, "the geometry this target's manifest renders cannot be established (%s: %s)" % (type(exc).__name__, " ".join(str(exc).split())[:160])


def _extraction_problems(repo, product, scope, check, ref, shown, shas) -> list:
    """why an export does NOT tie these measured files to the shown geometry and this body part (empty = it does).  The tie is the diagnostic session queue's own step receipt
    (factory.avatar.diagnostic_envelope.write_step_receipt): product, region, the asset the session had open or the step saved, the step's bytes and every output's sha256.
    The step must be an extraction tool this repository registers (contract `extraction.tools`), with the bytes it has now: a step that builds or changes something can export
    geometry that is not the opened asset's, so an arbitrary step proves nothing."""
    if not isinstance(ref, dict) or not _text(ref.get("path")):
        return ["an extraction names no step receipt {path, sha256}"]
    rp = Path(str(ref["path"]))
    rp = rp if rp.is_absolute() else Path(repo) / rp
    if not rp.is_file() or _sha(rp) != ref.get("sha256"):
        return ["the step receipt of the extraction is missing or no longer has the recorded bytes"]
    d = _jload(rp)
    if not isinstance(d, dict) or d.get("schema") != STEP_RECEIPT_SCHEMA:
        return ["the receipt of the extraction is not a step receipt of the diagnostic session queue (%s)" % STEP_RECEIPT_SCHEMA]
    out = []
    if d.get("product_id") != product:
        out.append("the export was made in a session of %s, not of %s" % (d.get("product_id"), product))
    if d.get("region") != scope:
        out.append("the export was made for body part %s, not %s" % (d.get("region"), scope))
    outs = {o.get("sha256") for o in d.get("outputs") or [] if isinstance(o, dict)} - {None}
    opened = d.get("opened") if isinstance(d.get("opened"), dict) else {}
    if shown not in outs | ({opened.get("sha256")} - {None}):
        out.append("the step exported from asset %s (and saved %d file(s)); the geometry shown is %s: another asset was measured" % (str(opened.get("sha256"))[:12], len(outs), str(shown)[:12]))
    not_out = [n for n in EXPORTED[check] if n in shas and shas[n] not in outs]
    if not_out:
        out.append("bound input(s) %s are not outputs of that step" % ", ".join(not_out))
    tools = (load_contract(repo).get("extraction") or {}).get("tools") or []
    step_sha = (d.get("step") or {}).get("sha256") if isinstance(d.get("step"), dict) else None
    registered = [t for t in tools if isinstance(t, dict) and _text(t.get("path")) and (Path(repo) / t["path"]).is_file() and _sha(Path(repo) / t["path"]) == step_sha]
    if not registered:
        out.append("the step that exported it (sha256 %s) is not an extraction tool this repository registers with those bytes (%s `extraction.tools`: %s)"
                   % (str(step_sha)[:12], CONTRACT, ", ".join(t.get("path", "?") for t in tools if isinstance(t, dict)) or "none registered"))
    return out


def measured_from_problems(repo, product, scope, check, row, shown, shas) -> list:
    """why the bound inputs of one check are NOT established as measurements of the geometry shown (empty = they are).  Two ways exist (review 2026-11-15 finding 1):
      {"kind": "subject"}                                the shown input IS the shown geometry: same sha256, checked here
      {"kind": "extraction", "receipt": {path, sha256}}  a registered extraction step's queue receipt ties the files to the asset and the body part
    A sentence saying where the data came from (`join`) establishes nothing."""
    mf = row.get("measured_from") if isinstance(row, dict) else None
    kind = mf.get("kind") if isinstance(mf, dict) else None
    name = SHOWN[check](shas)
    if kind == "subject":
        return [] if shas.get(name) == shown else ["its %s input (sha256 %s) is not the geometry shown (%s): these are measurements of another mesh" % (name, str(shas.get(name))[:12], str(shown)[:12])]
    if kind == "extraction":
        return _extraction_problems(repo, product, scope, check, mf.get("receipt"), shown, shas)
    return ["the evidence does not establish how its inputs relate to the geometry shown (measured_from kind subject, or extraction with a step receipt); a statement is not a tie"]



# --------------------------------------------------------------------------------------------------------------------------------------------- the reading
def _tool_sha(repo) -> str:
    h = hashlib.sha256()
    for rel in ("factory/qa/region_form.py", "factory/generation/part_scan.py", "contracts/workflow/source-part-scan.json", CONTRACT):
        p = Path(repo) / rel
        if not p.is_file():
            p = Path(__file__).resolve().parents[2] / rel
        h.update(rel.encode() + b"\0" + (hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).digest() if p.is_file() else b"missing"))
    return h.hexdigest()


def _cache_dir(repo):
    try:
        from factory.generation import part_scan as PS
        d = PS.builds_root(repo) / "_form-checks"
        d.mkdir(parents=True, exist_ok=True)
        return d
    except Exception:  # noqa: BLE001 - no cache is not a failure: the check is computed
        return None


def run_check(repo, product, scope, check, inputs: dict) -> dict:
    """one check, computed from the given files (or returned from the computation cache when inputs, code and contract are the same).  `inputs` maps input name -> path."""
    contract = load_contract(repo)
    fn, needed = CHECKS[check]
    shas = {k: _sha(v) for k, v in sorted(inputs.items())}
    key = hashlib.sha256(json.dumps({"check": check, "product": product, "scope": scope, "inputs": shas, "tool": _tool_sha(repo)}, sort_keys=True).encode()).hexdigest()
    cache = _cache_dir(repo)
    hit = _jload(cache / ("%s.json" % key)) if cache else None
    if isinstance(hit, dict) and hit.get("key") == key and isinstance(hit.get("findings"), list):
        return {**hit, "computed": "reused from the computation cache (same inputs, code and contract)"}
    with tempfile.TemporaryDirectory() as tmp:
        findings = fn(repo, product, scope, inputs, contract["checks"][check], Path(tmp))
    doc = {"key": key, "check": check, "inputs_sha256": shas, "findings": findings}
    if cache:
        try:
            (cache / ("%s.json" % key)).write_text(json.dumps(doc, indent=1), encoding="utf-8")
        except OSError:
            pass
    return {**doc, "computed": "computed now"}


def _from_part_scan(repo, product, scope, sha):
    """the limb form check read from the part scanner's bound scan of these exact bytes (the source at intake, or a subject scan), when one exists and its record is intact.
    The record is read by the same function as a scan made now (limb_findings): taper AND ridges.  The scanner's own gate (part_scan.evaluate) separately judges the standing
    rejections, the identification and whether the scan is current; it does not decide the form (it reports a measured ridge of an avatar with no prior rejection as having
    no standing rejection, which is a statement about the review history, not about the surface)."""
    from factory.generation import part_scan as PS
    doc = _jload(PS.binding_path(repo, product, scope))
    for row in (doc or {}).get("scans") or [] if isinstance(doc, dict) else []:
        if not isinstance(row, dict) or (row.get("subject") or {}).get("sha256") != sha:
            continue
        if (row.get("subject") or {}).get("kind") == "source" and (row.get("source") or {}).get("sha256") != sha:
            return {"check": "limb_form", "source": "part scan", "findings": [_finding("limb_form", UNMEASURED, "the part scan bound for these bytes read another file")]}
        ref = row.get("scan") or {}
        sp = Path(repo) / str(ref.get("path"))
        if not sp.is_file() or _sha(sp) != ref.get("sha256"):
            return {"check": "limb_form", "source": "part scan", "findings": [_finding("limb_form", UNMEASURED, "the bound part scan of these bytes is missing or altered")]}
        rec = _jload(sp)
        if not isinstance(rec, dict) or (rec.get("subject") or {}).get("sha256") != sha:
            return {"check": "limb_form", "source": "part scan", "findings": [_finding("limb_form", UNMEASURED, "the bound part scan record does not say it read these bytes")]}
        cfg = load_contract(repo)["checks"]["limb_form"]
        findings = [{**f, "detected_by": "software, from the saved part scan of the geometry shown"} for f in limb_findings(rec, cfg)]
        return {"check": "limb_form", "source": "part scan", "inputs_sha256": {"scan": ref.get("sha256")}, "findings": findings,
                "relationship_to_shown_geometry": "ESTABLISHED (the part scanner read these exact bytes: %s)" % str(sha)[:12], "computed": "computed now from the bound scan record"}
    return None


def _saved_scan_standing(repo, product, scope, sha, shown, subject_kind) -> dict:
    """Whether the saved part scan of the geometry SHOWN may supply form evidence now, by the scanner's own validation (part_scan.evaluate) asked about the exact mesh shown:
    its row must be current (scan contract and code, anatomy contract, the tracked landmark record, the applicable review, the scan record's bytes, the source authority) and
    IDENTIFIED, and its landmarks must not be a caller's.  The approval subject stays what it is (for a target, its manifest): readiness asks the scanner about THAT identity,
    whose rows for the displayed mesh the scanner skips, so the two read different records (review of 7081c3f3).  {usable, why [..], problems [..], rework [..]}: `problems` and
    `rework` are what the scanner says about the displayed mesh that it does not say about the approval subject."""
    from factory.generation import part_scan as PS
    try:
        ev = PS.evaluate(repo, product, scope, shown, subject_kind)
        base = ev if shown == sha else PS.evaluate(repo, product, scope, sha, subject_kind)
    except Exception as exc:  # noqa: BLE001 - a validation that cannot run establishes nothing
        return {"usable": False, "why": ["the scanner's validation of the saved scan could not run (%s: %s)" % (type(exc).__name__, " ".join(str(exc).split())[:160])], "problems": [], "rework": []}
    rows = [r for r in ev.get("rows") or [] if (r.get("subject") or {}).get("sha256") == shown]
    why = []
    if not rows:
        named = [p for p in ev.get("problems") or [] if "answers for nothing" in p or "unreadable" in p or "cannot be" in p]
        why.append("the scanner does not accept its row for these bytes as evidence (%s)" % ("; ".join(named) or "no validated row for this mesh"))
    for r in rows:
        if r.get("stale"):
            why.append("it is stale and must be repeated: %s" % "; ".join(r["stale"]))
        elif r.get("identification") != PS.IDENTIFIED:
            why.append("its part is not identified (%s)" % r.get("identification"))
    extra = lambda k: [x for x in ev.get(k) or [] if shown != sha and x not in (base.get(k) or [])]  # noqa: E731
    return {"usable": not why, "why": why, "problems": extra("problems"), "rework": extra("rework")}


def evaluate(repo, product, sha, scope, *, purpose="appearance", subject_kind="candidate") -> dict:
    """What the owed form checks say about this exact subject.  {coverage, required [..], checks [..], problems [..], rework [..], note}.  `problems` keep the request with
    the Lead (unknown or missing coverage, an owed check with no evidence, evidence not established as measurements of the geometry shown, inputs missing or changed, an
    unmeasured or unresolved result); `rework` is a defect the software measured ON THE GEOMETRY SHOWN.  Only NOT_APPLICABLE returns nothing owed and no problem."""
    repo = Path(repo)
    out = {"required": [], "checks": [], "problems": [], "rework": []}
    try:
        req = required(repo, product, scope, purpose)
    except (FormRefused, OSError) as exc:
        out["coverage"], out["required"] = UNKNOWN, ["unknown"]
        out["problems"].append("FORM COVERAGE UNKNOWN (%s): %s" % (scope, exc))
        return out
    out.update(coverage=req["coverage"], required=req["checks"], region_type=req["region_type"], declared_by=req["declared_by"], why=req["why"])
    if req["coverage"] == NOT_APPLICABLE:
        out["note"] = req["why"]
        return out
    if req["coverage"] in (UNKNOWN, MISSING):
        out["required"] = ["unknown"] if req["coverage"] == UNKNOWN else ["none exists"]
        out["problems"].append("FORM %s: %s; the request stays with the Lead" % (req["coverage"].replace("_", " "), req["why"]))
        return out
    shown, how, bad = shown_geometry(repo, product, sha, scope, purpose, subject_kind)
    if bad:
        out["problems"].append("FORM CHECK NOT RUN (%s): %s" % (", ".join(req["checks"]), bad))
        return out
    out["shown_geometry"] = {"sha256": shown, "established_by": how}
    ep = evidence_path(repo, product, scope, sha)
    doc = _jload(ep) if ep.is_file() else None
    # the intake (or a subject scan) read the exact bytes shown: its saved record is measured data of the geometry shown, and it is read the same way as a scan made now
    scanned = _from_part_scan(repo, product, scope, shown) if "limb_form" in req["checks"] else None
    if scanned is not None:
        standing = _saved_scan_standing(repo, product, scope, sha, shown, subject_kind)
        out["rework"] += ["part scan of the geometry shown (%s): %s" % (str(shown)[:12], x) for x in standing["rework"]]
        out["problems"] += ["part scan of the geometry shown (%s): %s" % (str(shown)[:12], x) for x in standing["problems"]]
        if not standing["usable"]:
            # a saved scan the scanner itself would not accept now is not a measurement of the geometry shown: what it read is reported with that label and clears nothing
            out["checks"].append({**scanned, "relationship_to_shown_geometry": "NOT USABLE: " + "; ".join(standing["why"]),
                                  "findings": [{**f, "detected_by": "software, from a saved part scan that is NOT current"} for f in scanned["findings"]]})
            out["problems"].append("FORM CHECK NOT VERIFIED (limb_form): the saved part scan of the geometry shown (%s) cannot supply form evidence: %s. Repeat the scan; nothing it read "
                                   "can clear the subject" % (str(shown)[:12], "; ".join(standing["why"])))
            out["problems"] += ["form check limb_form on a saved part scan that is NOT current reads: %s" % f["reading"] for f in scanned["findings"] if f["state"] == PRESENT]
            if not ep.is_file() and req["checks"] == ["limb_form"]:
                return out
            scanned = None
    if scanned is not None:
        out["checks"].append(scanned)
        out["join"] = "the part scanner's own bound scan of these exact bytes (avatar-projects/%s/source-scan/%s.json)" % (product, scope)
        for f in scanned["findings"]:
            if f["state"] == PRESENT:
                out["rework"].append("form check limb_form (software, from the saved part scan of the geometry shown): %s" % f["reading"])
            elif f["state"] in (UNMEASURED, UNRESOLVED):
                out["problems"].append("form check limb_form (saved part scan) is %s: %s" % (f["state"], f["reading"]))
        if not ep.is_file() and req["checks"] == ["limb_form"]:
            return out
    if not ep.is_file():
        out["problems"].append("FORM CHECK NOT RUN (%s): %s owes it for a %s request, and no measured data of this subject is bound (%s): the software has not examined its form"
                               % (", ".join(req["checks"]), scope, purpose, ep.relative_to(repo).as_posix()))
        return out
    if (not isinstance(doc, dict) or doc.get("schema") != SCHEMA or doc.get("product_id") != product or doc.get("scope") != scope or doc.get("subject_sha256") != sha
            or not isinstance(doc.get("checks"), dict)):
        out["problems"].append("FORM CHECK NOT RUN: the form evidence of %s cannot be read as %s for this product, scope and subject: its form is unknown, not clean" % (scope, SCHEMA))
        return out
    if isinstance(doc.get("join"), str):
        out["join_statement"] = doc["join"]                              # reported; it establishes nothing
    for check in req["checks"]:
        row = doc["checks"].get(check)
        needed = CHECKS[check][1]
        refs = (row or {}).get("inputs") if isinstance(row, dict) else None
        if not isinstance(refs, dict) or any(not isinstance(refs.get(n), dict) for n in needed):
            out["problems"].append("FORM CHECK NOT RUN (%s): the form evidence binds no inputs for it (needs %s)" % (check, ", ".join(needed)))
            continue
        paths, bad = {}, []
        for name, ref in refs.items():
            pth = Path(str(ref.get("path")))
            pth = pth if pth.is_absolute() else repo / pth
            if not pth.is_file() or _sha(pth) != ref.get("sha256"):
                bad.append(name)
            paths[name] = pth
        if bad:
            out["problems"].append("FORM CHECK NOT RUN (%s): its bound input(s) %s are missing or no longer have the recorded bytes" % (check, ", ".join(sorted(bad))))
            continue
        try:
            untied = measured_from_problems(repo, product, scope, check, row, shown, {n: r.get("sha256") for n, r in refs.items()})
        except (FormRefused, OSError) as exc:
            untied = [str(exc)]
        res = run_check(repo, product, scope, check, paths)
        if untied:
            # the data is NOT established as this subject: it can neither clear the subject nor be counted as a measurement of it; what it reads is reported with that label
            res = {**res, "relationship_to_shown_geometry": "NOT ESTABLISHED: " + "; ".join(untied),
                   "findings": [{**f, "detected_by": "software, from files NOT established as the geometry shown"} for f in res["findings"]]}
            out["checks"].append(res)
            out["problems"].append("FORM CHECK NOT VERIFIED (%s): %s. The geometry shown (%s) has not been measured; nothing these files read can clear it"
                                   % (check, "; ".join(untied), str(shown)[:12]))
            out["problems"] += ["form check %s on files NOT established as the geometry shown reads: %s" % (check, f["reading"]) for f in res["findings"] if f["state"] == PRESENT]
            continue
        res = {**res, "relationship_to_shown_geometry": "ESTABLISHED (%s)" % row["measured_from"]["kind"]}
        out["checks"].append(res)
        for f in res["findings"]:
            if f["state"] == PRESENT:
                out["rework"].append("form check %s (software, from the geometry shown): %s" % (check, f["reading"]))
            elif f["state"] in (UNMEASURED, UNRESOLVED):
                out["problems"].append("form check %s is %s: %s" % (check, f["state"], f["reading"]))
        if check == "limb_form" and scanned is not None:
            # two established readings of one geometry (the saved scan and the bound files; their landmarks can differ): each counts above, and a difference is reported
            a = {f["finding"]: f["state"] for f in scanned["findings"]}
            b = {f["finding"]: f["state"] for f in res["findings"]}
            diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            if diff:
                out["problems"].append("FORM READINGS DISAGREE (limb_form): the saved part scan and the bound files read the geometry shown differently (%s); the reading "
                                       "that finds a defect is not overruled by the one that does not"
                                       % "; ".join("%s: saved scan %s, bound files %s" % (k, a.get(k, "not read"), b.get(k, "not read")) for k in diff))
    return out
