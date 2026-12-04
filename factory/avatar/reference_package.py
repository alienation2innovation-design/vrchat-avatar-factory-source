"""Reference packages: every avatar, every region (clothing and accessories included) is constructed and reviewed against ITS OWN hash-bound references.

    avatar-projects/<product>/reference-package/<region>.json     schema af-region-reference-package/1 (one candidate of one avatar)
    contracts/workflow/reference-package.json                     the rules: sections, permitted uses, region types and what each needs

This is a layer over existing systems, not a controller: declared regions come from `region_mechanics.required_regions`, retained components stay in the region-mechanics record (the
package only points at it), recipes come from `factory.recipes`, and rejections are read from the existing rulings.  What it adds:

    problems(repo, package)                       integrity problems: things that make a package dishonest or unusable
    resolve(repo, product, region, sha)           ONE dict a fresh session can act on, with SPECIFIC unresolved tasks
    authoring_preflight(repo, product, region, sha, target_sha256=, diagnostic_target=, stage=)   reasons work at one STAGE may not start (contract `stages`; requirements differ by stage)
    writer_gate_problems(repo, product, sha, region_change, writer_class=, mutable_scope=, texture_output=, defect_bound=)
                                                  the same for a writer job (preservation gate, finish.run_repair); whether it applies is DERIVED from what the job can alter
    approval_block(repo, product, scope)          reasons a proposed target may not be offered (stage target_approval; no package is an objection)
    index(repo, product)                          every required region plus every packaged region: sections present and genuine gaps
    declared_surface_scopes(repo, product)        the surface scopes (a forearm, a calf) the avatar ITSELF declares in PROJECT.json `surface_scopes`; required like anatomy regions
    qualification_problems(repo, pkg, recipe)     what is wrong with the qualification PLAN a recipe binds (af-method-qualification-plan/1): a plan states, before anything is
                                                  produced, the exact input, the protected interfaces, the permitted scope, the visible result each bound reference supports,
                                                  the matched views, the review criteria and the preservation checks.  A plan is never a result.

Missing evidence is an unresolved task or a refusal.  Nothing here invents a landmark or a value, and nothing here asks for a rebuild.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.avatar import region_mechanics as RM

SCHEMA = "af-region-reference-package/1"
CONTRACT = "contracts/workflow/reference-package.json"
RESOLUTION_SCHEMA = "af-reference-package-resolution/1"
RULINGS_SCHEMA = "af-target-proposal-rulings/1"
LIST_SECTIONS = ("visual_references", "references_3d", "landmarks", "recipes", "mechanics_evidence", "examples", "proportion_checks", "rejected_methods")
SECTIONS = LIST_SECTIONS + ("dimensions", "retained")
DEMONSTRATION_SCHEMA = "af-method-demonstration/1"
QUALIFICATION_SCHEMA = "af-method-qualification-plan/1"
EVIDENCE_KINDS = ("surface_geometry", "normal_map_detail", "joint_placement", "deformation")       # four separate facts: none of them shows another
PLAN_STATUS = "PLAN_ONLY"
PLAN_RESULT_WORDS = ("verdict", "result", "accepted", "approved", "demonstrated", "ready_for_gary")   # keys a plan may not carry: a plan records no outcome
DEMONSTRATION_IMAGE_ROLES = ("result", "before", "reference")
RENDER_IDENTITY_SCHEMA = "af-render-identity/2"
GATED_STAGES = ("target_development", "scoped_repair", "applied_authoring", "target_approval")       # the contract's `stages` says what each requires; the later stages are reported only
AUTHORING_PURPOSES = ("shape_target", "appearance")
APPEARANCE_DATA_TYPES = ("positions", "topology", "uv", "material_index", "normals", "shape_keys", "object", "materials")    # of tools.phase.component_digest.DATA_TYPES; weights and rig are not
NON_APPEARANCE_DATA_TYPES = ("weights", "rig")
NON_APPEARANCE_CLASSES = ("read_only", "non_visible", "retired_proxy", "paid_generation")              # writer-gate classes that, with no scope naming appearance data, are not appearance work
USABLE = ("teaching_reference", "design_authority")                      # visual references that may guide authoring; comparison_only never covers a view
MISSING = "MISSING"
NOT_PACKAGES = ("INDEX", "existing-references")                          # derived / inventory documents kept beside the packages; never read as a region


def load_contract(repo) -> dict:
    return json.loads((Path(repo) / CONTRACT).read_text(encoding="utf-8"))


def record_path(repo, product, region) -> Path:
    return Path(repo) / "avatar-projects" / str(product) / "reference-package" / (str(region) + ".json")


def _rows(pkg, key) -> list:
    v = pkg.get(key)
    return [r for r in v if isinstance(r, dict)] if isinstance(v, list) else []


def _dims(pkg) -> dict:
    d = pkg.get("dimensions")
    return d if isinstance(d, dict) else {}


def _interfaces(pkg) -> dict:
    return {i.get("name"): i for i in _dims(pkg).get("interfaces") or [] if isinstance(i, dict)}


INTERFACE_TOLERANCE_MM = 0.2
MEASURED_IFACE, UNVERIFIED_IFACE, NOT_MEASURED_IFACE, CONTRADICTED_IFACE = "MEASURED", "UNVERIFIED", "NOT_MEASURED", "CONTRADICTED"


INTERFACE_SECTIONS_SCHEMA = "af-interface-sections/1"
INTERFACE_METRICS = ("width_mm", "depth_mm", "girth_mm")
INTERFACE_RATIO_TOLERANCE = 0.01


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def _side_of(region):
    return next((x for x in ("left", "right") if isinstance(region, str) and region.endswith("-" + x)), None)


INTERFACE_MEASUREMENT_SCHEMA = "af-interface-measurement/1"


def _tokens(v) -> set:
    import re
    return set(re.findall(r"[a-z0-9]+", str(v).lower()))


ARM_PROXIMAL_TO_DISTAL = ("shoulder", "upper-arm", "elbow", "forearm", "wrist", "hand")


def _station_table(rows, where) -> tuple:
    """({offset: {metric: value}}, problems) from [(offset, {metric: value})].  Rows at one signed location are MERGED: different metrics complement each other and equal values
    are the same statement; two different values of one metric at one location are a conflict whichever row comes first (review of 6146a47e: a dictionary kept the last row, so a
    conflicting row placed first went unseen)."""
    out, bad = {}, []
    for off, metrics in rows:
        cell = out.setdefault(round(float(off), 3), {})
        for k, v in metrics.items():
            if k in cell and not (_num(cell[k]) and _num(v) and abs(float(cell[k]) - float(v)) <= 1e-9):
                bad.append("%s gives two different values of %s at %g mm (%r and %r): the location is ambiguous" % (where, k, round(float(off), 3), cell[k], v))
            cell.setdefault(k, v)
    return out, bad


def _arm_order(part):
    body = part[: -len("-left")] if isinstance(part, str) and part.endswith("-left") else (part[: -len("-right")] if isinstance(part, str) and part.endswith("-right") else part)
    return ARM_PROXIMAL_TO_DISTAL.index(body) if body in ARM_PROXIMAL_TO_DISTAL else None


def _primary_stations(doc, *, product, region, side, name, neighbour, cand, okey) -> tuple:
    """({offset: {metric: value}}, problems, positive_side) read from a PRIMARY measurement: the output of the measuring script, before anyone copied numbers out of it.  Three
    forms are understood, each with fixed places for its identity AND a fixed convention for what its signed offsets mean, so a summary can choose neither:
      af-interface-measurement/1   product_id, region, side, interface, neighbour_region, candidate_sha256, frame {offset_key, negative_side, positive_side}, stations
      sections of one joint        subject (names the side and the joint), candidate_sha256, stations [{offset_mm_towards_wrist, closed_contour {...}}]: positive is TOWARDS THE
                                   WRIST, so the positive side is whichever of the region and its neighbour lies farther down the arm
      widths by side               candidate_sha256, sides {Left | Right: {interface, neighbour, widths [{fraction_elbow_to_wrist, offset_from_wrist_mm, width_mm}]}}: positive
                                   is BEYOND THE WRIST (every row's sign must equal the sign of fraction - 1), so the positive side is the block's own `neighbour`
    `positive_side` is None when the direction cannot be established; credit is then withheld.  Units are millimetres in all three (the key names say so)."""
    bad, rows, positive = [], [], None
    if not isinstance(doc, dict):
        return {}, ["its primary measurement cannot be read as JSON"], None
    if doc.get("candidate_sha256") != cand:
        bad.append("its primary measurement is of candidate %s, not %s" % (str(doc.get("candidate_sha256"))[:12], str(cand)[:12]))
    if doc.get("schema") == INTERFACE_MEASUREMENT_SCHEMA:
        for key, want in (("product_id", product), ("region", region), ("interface", name), ("neighbour_region", neighbour)) + ((("side", side),) if side else ()):
            if doc.get(key) != want:
                bad.append("its primary measurement is of %s %r, and this is %r" % (key, str(doc.get(key))[:24], str(want)[:24]))
        frame = doc.get("frame") if isinstance(doc.get("frame"), dict) else {}
        if frame.get("offset_key") != okey:
            bad.append("its primary measurement is in another frame than the section record (%s)" % okey)
        if {frame.get("negative_side"), frame.get("positive_side")} == {region, neighbour} and region != neighbour:
            positive = frame.get("positive_side")
        rows = [(st[okey], {k: st[k] for k in INTERFACE_METRICS if k in st}) for st in doc.get("stations") or [] if isinstance(st, dict) and _num(st.get(okey))]
    elif isinstance(doc.get("stations"), list) and "subject" in doc:
        tok = _tokens(doc.get("subject"))
        if name not in tok or (side and side not in tok):
            bad.append("its primary measurement says it measured %r, which does not name the %s %s" % (str(doc.get("subject"))[:60], side or "", name))
        for st in doc["stations"]:
            cc = st.get("closed_contour") if isinstance(st, dict) else None
            if isinstance(cc, dict) and _num(st.get("offset_mm_towards_wrist")):
                rows.append((st["offset_mm_towards_wrist"], {k: cc[src] for k, src in (("width_mm", "width_mm"), ("depth_mm", "depth_mm"), ("girth_mm", "perimeter_mm")) if src in cc}))
        ra, na = _arm_order(region), _arm_order(neighbour)
        if ra is not None and na is not None and ra != na:
            positive = region if ra > na else neighbour                  # towards the wrist = farther down the arm
    elif isinstance(doc.get("sides"), dict):
        block = next((v for k, v in doc["sides"].items() if side and str(k).lower() == side and isinstance(v, dict)), None)
        if block is None:
            bad.append("its primary measurement has no %s side" % side)
        else:
            if block.get("interface") != name or block.get("neighbour") != neighbour:
                bad.append("its primary measurement's %s side is of interface %r with neighbour %r, and this is %r with %r" % (side, block.get("interface"), block.get("neighbour"), name, neighbour))
            signed = True
            for st in block.get("widths") or []:
                if isinstance(st, dict) and _num(st.get("offset_from_wrist_mm")):
                    rows.append((st["offset_from_wrist_mm"], {"width_mm": st.get("width_mm")}))
                    f, o = st.get("fraction_elbow_to_wrist"), float(st["offset_from_wrist_mm"])
                    signed = signed and _num(f) and ((float(f) - 1.0) * o > 0 or (abs(float(f) - 1.0) < 1e-9 and abs(o) < 1e-6))
            if rows and signed and block.get("neighbour") == neighbour:
                positive = neighbour                                     # beyond the wrist, counted from the elbow: the part this block names as the neighbour
    else:
        bad.append("its primary measurement is in no form the checker can read (%s, sections of one joint, or widths by side)" % INTERFACE_MEASUREMENT_SCHEMA)
    table, conflicts = _station_table(rows, "its primary measurement")
    return table, bad + conflicts, positive


def interface_standing(repo, pkg, iface) -> dict:
    """{state, why [..]}: whether an interface's claim `measured_together_with_neighbour` is CREDITED.  The flag alone credits nothing (reviews of c220cbd6 and 5b4dc119: another
    candidate's hash, an empty evidence list, a width 25 mm off, the ELBOW's genuine sections copied onto the wrist, a centre-only section, and a reported station that named no
    location each left the claim credited).  MEASURED only when ALL of this holds:
      identity   the record names the package's candidate (`measured_on_sha256`); its evidence files exist with their recorded bytes; one of them is an interface section record
                 (af-interface-sections/1) for THIS product, region, side, interface name and neighbour, of the same candidate, whose own source files also have their bytes
      frame      that record declares its frame: the offset key, and which named part lies on the negative and on the positive side of the joint; those two are exactly this
                 region and its neighbour
      coverage   its stations lie on BOTH sides of the joint (an offset below zero and one above), and so do the stations the package reports
      source     the section record is a SUMMARY: it names the primary measurement it was copied from (`primary` {path, sha256}, one of its `sources`), that file has its
                 bytes and is of the same candidate, side and interface, and EVERY station and metric of the summary agrees with the primary within
                 INTERFACE_TOLERANCE_MM (review of d84ff28b: a summary and a package that both said 106.5 mm where the measurement said 81.5 mm were credited, and so was a
                 summary with no sources)
      direction  which named part each SIGN of the offset measures is taken from the primary's own convention and must be what the summary's frame says; hand and forearm
                 swapped lose the credit, and a direction that cannot be established withholds it (review of 6146a47e)
      one value  two different values of one metric at one signed location, in the primary, the summary or the package, are a conflict whichever row comes first; and the
                 FINAL reported value is compared with the PRIMARY directly, so the tolerance is not spent once per copy (review of 6146a47e)
      location   EVERY reported value is a station {<offset key>: number, metric: number}; every reported station and metric resolves to a station of the record and agrees
                 within INTERFACE_TOLERANCE_MM; every derived ratio names the metric and the two offsets it divides and agrees within INTERFACE_RATIO_TOLERANCE
    UNVERIFIED: a claim with no bound interface section record (an older record): reported, not credited, not a contradiction.  CONTRADICTED: the record disagrees with its
    candidate, its identity or its evidence."""
    if not isinstance(iface, dict) or iface.get("measured_together_with_neighbour") is not True:
        return {"state": NOT_MEASURED_IFACE, "why": []}
    meas = iface.get("measured") if isinstance(iface.get("measured"), dict) else None
    on = iface.get("measured_on_sha256")
    if meas is None and on is None:
        return {"state": UNVERIFIED_IFACE, "why": ["the record says so and binds no section evidence and no candidate (an older record): reported, not verified"]}
    cand, bad, soft = RM.candidate_sha(pkg), [], []
    if on != cand:
        bad.append("it was measured on candidate %s, and this package is for %s" % (str(on)[:12], str(cand)[:12]))
    ev = [e for e in (meas or {}).get("evidence") or [] if isinstance(e, dict)]
    if not ev:
        return {"state": CONTRADICTED_IFACE if bad else UNVERIFIED_IFACE, "why": bad + ["it binds no evidence file"]}
    records = []
    for e in ev:
        if RM._bound_file(repo, e.get("path"), e.get("sha256")):
            bad.append("evidence file %s is missing or no longer has the recorded bytes" % e.get("path"))
            continue
        fp = Path(str(e.get("path")))
        fp = fp if fp.is_absolute() else Path(repo) / fp
        try:
            d = json.loads(fp.read_text(encoding="utf-8")) if fp.suffix.lower() == ".json" else None
        except (OSError, ValueError):
            d = None
        if isinstance(d, dict) and d.get("schema") == INTERFACE_SECTIONS_SCHEMA:
            records.append((e.get("path"), d))
    if not records:
        return {"state": CONTRADICTED_IFACE if bad else UNVERIFIED_IFACE,
                "why": bad + ["none of its evidence files is an interface section record (%s) that identifies the body part, side, interface and neighbour it measured" % INTERFACE_SECTIONS_SCHEMA]}
    if len(records) > 1:
        bad.append("it binds %d interface section records; exactly one states what was measured" % len(records))
    path, d = records[0]
    name, neighbour, region, product = iface.get("name"), iface.get("neighbour_region"), pkg.get("region"), pkg.get("product_id")
    for key, want in (("product_id", product), ("region", region), ("interface", name), ("neighbour_region", neighbour), ("candidate_sha256", cand)):
        if d.get(key) != want:
            bad.append("its section record %s is of %s %r, and this is %s %r" % (path, key, str(d.get(key))[:24], key, str(want)[:24]))
    if _side_of(region) is not None and d.get("side") != _side_of(region):
        bad.append("its section record is of side %r, and %s is the %s side" % (d.get("side"), region, _side_of(region)))
    for src in d.get("sources") or []:
        if not isinstance(src, dict) or RM._bound_file(repo, src.get("path"), src.get("sha256")):
            bad.append("a source file of its section record (%s) is missing or no longer has the recorded bytes" % (src.get("path") if isinstance(src, dict) else src))
    frame = d.get("frame") if isinstance(d.get("frame"), dict) else {}
    okey = frame.get("offset_key")
    if not isinstance(okey, str) or not okey.strip():
        bad.append("its section record declares no measurement frame (frame.offset_key)")
        return {"state": CONTRADICTED_IFACE, "why": bad}
    prim, primary = d.get("primary") if isinstance(d.get("primary"), dict) else None, None
    listed = {(x.get("path"), x.get("sha256")) for x in d.get("sources") or [] if isinstance(x, dict)}
    if prim is None or not prim.get("path"):
        soft.append("its section record names no primary measurement (primary {path, sha256}): its numbers are copies with nothing to check them against")
    elif (prim.get("path"), prim.get("sha256")) not in listed:
        soft.append("the primary measurement its section record names is not among that record's sources")
    elif RM._bound_file(repo, prim.get("path"), prim.get("sha256")):
        bad.append("the primary measurement %s is missing or no longer has the recorded bytes" % prim.get("path"))
    else:
        pp = Path(str(prim["path"]))
        pp = pp if pp.is_absolute() else Path(repo) / pp
        try:
            pdoc = json.loads(pp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pdoc = None
        primary, pbad, positive = _primary_stations(pdoc, product=product, region=region, side=_side_of(region), name=name, neighbour=neighbour, cand=cand, okey=okey)
        bad += pbad
        if positive is None:
            soft.append("its primary measurement does not establish which side of the joint a positive offset measures")
        elif frame.get("positive_side") != positive or frame.get("negative_side") == positive:
            bad.append("its section record puts %r on the positive side of the joint and its primary measurement measures %r there: the two sides are swapped" % (frame.get("positive_side"), positive))
    if {frame.get("negative_side"), frame.get("positive_side")} != {region, neighbour} or region == neighbour:
        bad.append("its frame puts %r and %r on the two sides of the joint; the two sides of this interface are %r and %r" % (frame.get("negative_side"), frame.get("positive_side"), region, neighbour))
    located = []
    for st in d.get("stations") or []:
        if isinstance(st, dict) and _num(st.get(okey)):
            located.append((st[okey], {k: st[k] for k in INTERFACE_METRICS if k in st}))
        else:
            bad.append("a station of its section record names no location (%s)" % okey)
    stations, conflicts = _station_table(located, "its section record")
    bad += conflicts
    if primary is not None:
        for off, st in sorted(stations.items()):
            src = primary.get(off)
            for key in [k for k in INTERFACE_METRICS if k in st]:
                if src is None or not _num(src.get(key)):
                    bad.append("the section record's %s at %g mm has no counterpart in its primary measurement" % (key, off))
                elif not _num(st[key]) or abs(float(st[key]) - float(src[key])) > INTERFACE_TOLERANCE_MM:
                    bad.append("the section record says %s %r at %g mm and its primary measurement says %.3f (tolerance %g mm)" % (key, st[key], off, float(src[key]), INTERFACE_TOLERANCE_MM))
    if not any(o < 0 for o in stations) or not any(o > 0 for o in stations):
        soft.append("its section record does not cover both sides of the joint (stations at %s mm): a measurement together with the neighbour needs a section on each side"
                    % ", ".join("%g" % o for o in sorted(stations)) if stations else "its section record has no located station")
    vals = iface.get("values") if isinstance(iface.get("values"), dict) else {}
    reported, compared, said = [], 0, []
    if not vals:
        soft.append("it reports no value")
    for label, row in vals.items():
        if not isinstance(row, dict) or not _num(row.get(okey)):
            soft.append("reported value %r does not identify its location (%s): it cannot be compared with any section" % (label, okey))
            continue
        off = round(float(row[okey]), 3)
        reported.append(off)
        st = stations.get(off)
        metrics = [k for k in row if k != okey]
        if not metrics or any(k not in INTERFACE_METRICS for k in metrics):
            soft.append("reported value %r names no metric the checker knows (%s)" % (label, ", ".join(INTERFACE_METRICS)))
        for key in [k for k in metrics if k in INTERFACE_METRICS]:
            said.append((off, {key: row[key]}))
            if st is None or not _num(st.get(key)):
                bad.append("%s reports %s at %g mm and the section record has no such station or metric" % (label, key, off))
                continue
            compared += 1
            if not _num(row[key]) or abs(float(row[key]) - float(st[key])) > INTERFACE_TOLERANCE_MM:
                bad.append("%s reports %s %r and its section data measures %.2f (tolerance %g mm)" % (label, key, row[key], float(st[key]), INTERFACE_TOLERANCE_MM))
            src = (primary or {}).get(off) if primary is not None else None
            if primary is not None and (src is None or not _num(src.get(key))):
                bad.append("%s reports %s at %g mm and the primary measurement has no such station or metric" % (label, key, off))
            elif primary is not None and _num(row[key]) and abs(float(row[key]) - float(src[key])) > INTERFACE_TOLERANCE_MM:
                bad.append("%s reports %s %r and the primary measurement says %.3f: %.2f mm apart (tolerance %g mm, measured from the original, not from a copy)"
                           % (label, key, row[key], float(src[key]), abs(float(row[key]) - float(src[key])), INTERFACE_TOLERANCE_MM))
    bad += _station_table(said, "the package")[1]
    if reported and (not any(o < 0 for o in reported) or not any(o > 0 for o in reported)):
        soft.append("the values it reports lie on one side of the joint only (at %s mm)" % ", ".join("%g" % o for o in sorted(set(reported))))
    for label, row in (iface.get("derived") or {}).items() if isinstance(iface.get("derived"), dict) else []:
        ok = isinstance(row, dict) and _num(row.get("ratio")) and row.get("metric") in INTERFACE_METRICS and _num(row.get("numerator_" + okey)) and _num(row.get("denominator_" + okey))
        if not ok:
            soft.append("derived value %r does not name its metric and the two locations it divides" % label)
            continue
        n, m = stations.get(round(float(row["numerator_" + okey]), 3)), stations.get(round(float(row["denominator_" + okey]), 3))
        if n is None or m is None or not _num(n.get(row["metric"])) or not _num(m.get(row["metric"])) or float(m[row["metric"]]) == 0:
            bad.append("derived value %r names a station or metric the section record does not have" % label)
        elif abs(float(n[row["metric"]]) / float(m[row["metric"]]) - float(row["ratio"])) > INTERFACE_RATIO_TOLERANCE:
            bad.append("derived value %r reports %r and its sections give %.3f" % (label, row["ratio"], float(n[row["metric"]]) / float(m[row["metric"]])))
    if bad:
        return {"state": CONTRADICTED_IFACE, "why": bad + soft}
    if soft or not compared:
        return {"state": UNVERIFIED_IFACE, "why": soft or ["no reported value could be compared with its section record"]}
    return {"state": MEASURED_IFACE, "why": []}


def _interface_lines(repo, pkg) -> list:
    """one line per interface that is not credited as measured together with its neighbour (the task and stage wording)"""
    out = []
    for n, i in _interfaces(pkg).items():
        st = interface_standing(repo, pkg, i)
        if st["state"] == NOT_MEASURED_IFACE:
            out.append("interface %s was not measured together with its neighbour %s" % (n, i.get("neighbour_region")))
        elif st["state"] != MEASURED_IFACE:
            out.append("interface %s is NOT CREDITED as measured together with its neighbour %s (%s): %s" % (n, i.get("neighbour_region"), st["state"], "; ".join(st["why"])))
    return out


def _interface_problems(repo, pkg) -> list:
    """a record that contradicts its own candidate or evidence is an integrity problem, not only a missing measurement"""
    out = []
    for n, i in _interfaces(pkg).items():
        st = interface_standing(repo, pkg, i)
        if st["state"] == CONTRADICTED_IFACE:
            out.append("INTERFACE RECORD CONTRADICTS ITS EVIDENCE: interface %s claims a measurement together with its neighbour, and %s" % (n, "; ".join(st["why"])))
    return out


def _bound_files(pkg):
    """(label, path, sha256) of every file the package binds"""
    for r in _rows(pkg, "visual_references"):
        if r.get("path"):
            yield "visual reference %r" % r.get("id"), r.get("path"), r.get("sha256")
    for r in _rows(pkg, "references_3d"):
        yield "3D reference %r" % r.get("id"), r.get("path"), r.get("sha256")
        prep = r.get("preparation")
        if isinstance(prep, dict) and prep.get("path"):
            yield "3D reference %r preparation report" % r.get("id"), prep.get("path"), prep.get("sha256")
    for r in _rows(pkg, "landmarks"):
        ev = r.get("evidence")
        if isinstance(ev, dict) and ev.get("path"):
            yield "landmark %r evidence" % r.get("name"), ev.get("path"), ev.get("sha256")
    for r in _rows(pkg, "recipes"):
        ev = r.get("evidence")
        if isinstance(ev, dict) and ev.get("path"):
            yield "recipe %r evidence" % (r.get("recipe_id") or r.get("description")), ev.get("path"), ev.get("sha256")
        q = r.get("qualification")
        if isinstance(q, dict) and q.get("path"):
            yield "recipe %r qualification plan" % (r.get("recipe_id") or r.get("description")), q.get("path"), q.get("sha256")
    for r in _rows(pkg, "mechanics_evidence"):
        yield "mechanics evidence (%s)" % r.get("layer"), r.get("path"), r.get("sha256")


def _type_spec(contract, region_type):
    """the contract's entry for a region type, or None.  A type is a NAME: a value that is not text (a JSON array, object, number, null) names no type and is answered None
    here instead of being used as a dictionary key (an array or object as a key raises; review C2 at b54f3e1b)."""
    if not isinstance(region_type, str):
        return None
    spec = (contract.get("region_types") or {}).get(region_type)
    return spec if isinstance(spec, dict) else None


def qualified(contract, region_type) -> bool:
    """a region type is qualified only when the contract states what it needs"""
    spec = _type_spec(contract, region_type)
    return bool(spec and spec.get("status") == "qualified" and isinstance(spec.get("needs"), dict) and spec["needs"])


# ------------------------------------------------------------------------------------------------------------------------------------------------ integrity
def _identity_problems(pkg, contract, product, region) -> list:
    out = []
    for k in ("product_id", "region"):
        if not pkg.get(k):
            out.append("package names no %s" % k)
    if product is not None and pkg.get("product_id") != product:
        out.append("WRONG AVATAR: the package is of %r but it is read as %r's (a package copied from another avatar is not this avatar's reference)" % (pkg.get("product_id"), product))
    if region is not None and pkg.get("region") != region:
        out.append("WRONG REGION: the package is of region %r but it is read as %r" % (pkg.get("region"), region))
    if RM.candidate_sha(pkg) is None:
        out.append("package names no candidate {id, sha256}: it must say which exact bytes its landmarks and measurements describe")
    if _type_spec(contract, pkg.get("region_type")) is None:
        out.append("region_type %r is not declared in %s" % (pkg.get("region_type"), CONTRACT))
    for k in LIST_SECTIONS:
        if k in pkg and not (isinstance(pkg[k], list) and all(isinstance(r, dict) for r in pkg[k])):
            out.append("section %s is not a list of records" % k)
    if "dimensions" in pkg and not isinstance(pkg["dimensions"], dict):
        out.append("section dimensions is not an object")
    return out


def _file_problems(repo, pkg) -> list:
    out = []
    for label, path, sha in _bound_files(pkg):
        bad = RM._bound_file(repo, path, sha)
        if bad:
            out.append("%s: %s" % (label, bad))
    return out


def _reference_problems(pkg, contract, repo=None) -> list:
    out, uses = [], contract.get("permitted_use") or {}
    for r in _rows(pkg, "visual_references"):
        if not r.get("id") or not (r.get("path") or r.get("url")):
            out.append("visual reference %r needs an id and a path or url" % r.get("id"))
        if r.get("permitted_use") not in (uses.get("visual_references") or []):
            out.append("visual reference %r has no declared permitted_use (%s)" % (r.get("id"), r.get("permitted_use")))
    for r in _rows(pkg, "references_3d"):
        if repo is not None and r.get("preparation") is not None:
            _, bad = _surface_preparation(repo, r)
            if bad:
                out.append(bad)
        use = r.get("permitted_use")
        if use not in (uses.get("references_3d") or []):
            out.append("3D reference %r has no declared permitted_use (%s)" % (r.get("id"), use))
        if not isinstance(r.get("may_be_imported_into_candidate"), bool):
            out.append("3D reference %r must say whether it may be imported into the candidate" % r.get("id"))
        elif r["may_be_imported_into_candidate"] and use == "teaching_reference" and not str(r.get("license") or "").strip():
            out.append("3D reference %r is an importable teaching reference with no license: an unlicensed model may not enter the candidate" % r.get("id"))
        elif r["may_be_imported_into_candidate"] and use == "comparison_only":
            out.append("3D reference %r is comparison_only and may not be imported into the candidate" % r.get("id"))
    return out


def _landmark_problems(repo, pkg, contract) -> list:
    rm = RM.load_contract(repo)
    statuses, evidenced, weak = set(rm["location_statuses"]), set(rm["evidenced_statuses"]), set(rm["insufficient_bases"])
    cand, out = RM.candidate_sha(pkg), []
    for lm in _rows(pkg, "landmarks"):
        n, src = lm.get("name"), lm.get("source") if isinstance(lm.get("source"), dict) else {}
        if lm.get("kind") not in (contract.get("landmark_kinds") or []):
            out.append("landmark %r has no declared kind (observed_surface | inferred_internal)" % n)
        if lm.get("status") not in statuses:
            out.append("landmark %r has no declared location status" % n)
        if src.get("product_id") != pkg.get("product_id") or src.get("asset_sha256") != cand:
            out.append("landmark %r is BORROWED (source %s / %s): a landmark of another avatar, another build or a comparison asset is not this candidate's"
                       % (n, src.get("product_id"), str(src.get("asset_sha256"))[:12]))
        basis = lm.get("basis") or []
        rig_only = bool(lm.get("uses_existing_rig")) or (bool(basis) and all(b in weak for b in basis))
        if lm.get("kind") == "observed_surface" and rig_only:
            out.append("landmark %r rests only on the existing rig (%s): that is not an observed surface" % (n, ", ".join(basis) or "uses_existing_rig"))
        if lm.get("status") in evidenced:
            ev = lm.get("evidence") if isinstance(lm.get("evidence"), dict) else {}
            if not ev.get("path"):
                out.append("landmark %r claims %s without hash-bound evidence" % (n, lm.get("status")))
            if not isinstance(lm.get("uncertainty_mm"), (int, float)) or isinstance(lm.get("uncertainty_mm"), bool):
                out.append("landmark %r claims %s without an uncertainty_mm" % (n, lm.get("status")))
    return out


def _dimension_problems(pkg) -> list:
    d, cand, out = _dims(pkg), RM.candidate_sha(pkg), []
    for m in d.get("measurements") or []:
        if not isinstance(m, dict) or not m.get("name") or isinstance(m.get("value_mm"), bool) or not isinstance(m.get("value_mm"), (int, float)):
            out.append("measurement %r needs a name and a measured value_mm" % (m.get("name") if isinstance(m, dict) else m))
        elif m.get("measured_on_sha256") != cand:
            out.append("measurement %r was measured on %s, not on the candidate: a value of another asset is not this candidate's dimension" % (m["name"], str(m.get("measured_on_sha256"))[:12]))
    for i in d.get("interfaces") or []:
        if not isinstance(i, dict) or not i.get("name") or not i.get("neighbour_region"):
            out.append("interface %r needs a name and its neighbour_region" % (i.get("name") if isinstance(i, dict) else i))
        elif not isinstance(i.get("protected"), bool) or not isinstance(i.get("measured_together_with_neighbour"), bool):
            out.append("interface %r must say whether it is protected and whether it was measured together with %s" % (i["name"], i["neighbour_region"]))
    both = sorted(set(d.get("may_change") or []) & set(d.get("protected") or []))
    if both:
        out.append("dimensions are listed as both protected and changeable: %s" % ", ".join(both))
    return out


def _text(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _texts(v) -> bool:
    """a non-empty list in which every item is non-blank text: a list holding a blank string, a null or an object states nothing"""
    return isinstance(v, list) and bool(v) and all(_text(x) for x in v)


def _strs(v) -> list:
    return [x for x in v if isinstance(x, str)] if isinstance(v, list) else []


def _judged_by(repo, pkg, contract) -> tuple:
    """(needs of the region type this package's methods are judged by, reasons that type cannot be relied on).  The type is the AVATAR'S declared type for the region
    (anatomy contract, then project surface scope), never the type the package states for itself (review C2-R8); only a region nothing else declares is judged by its own
    package type.  An unresolved declaration (a type conflict, a project entry that cannot be read) is returned so each method carries it."""
    if not _text(pkg.get("product_id")) or not _text(pkg.get("region")):
        rtype, unresolved = pkg.get("region_type"), []
    else:
        d = _declaration(repo, pkg["product_id"], pkg["region"], pkg, contract)
        rtype, unresolved = d["region_type"], list(d["declaration_problems"])
    needs = (_type_spec(contract, rtype) or {}).get("needs") if qualified(contract, rtype) else {}
    return needs or {}, unresolved


def _guiding_3d_uses(contract) -> set:
    """the declared 3D permitted uses that may guide a method: every use the contract declares except comparison_only.  A missing or unrecognised use is not one of them."""
    return set(((contract.get("permitted_use") or {}).get("references_3d")) or []) - {"comparison_only"}


def _same_binding(a, b) -> bool:
    return isinstance(a, dict) and isinstance(b, dict) and _text(a.get("path")) and a.get("path") == b.get("path") and a.get("sha256") == b.get("sha256")


def _surface_preparation(repo, row):
    """Return the primary scan's facts from the exact report bytes that were bound."""
    prep = row.get("preparation")
    label = "3D reference %r" % row.get("id")
    if not (isinstance(prep, dict) and _text(prep.get("path")) and RM._is_hex64(prep.get("sha256"))):
        return {}, label + " carries a preparation entry that is not a complete binding {path, sha256}"
    label += " binds preparation report " + prep["path"]
    try:
        path = RM._resolve(repo, prep["path"].split("#")[0])
        if path is None:
            return {}, label + ", which does not exist"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != prep["sha256"]:
            return {}, label + ", which no longer matches its sha256"
        report = json.loads(raw)
    except (OSError, ValueError, RecursionError):
        return {}, label + ", which could not be read as JSON"
    if not isinstance(report, dict):
        return {}, label + ", which must contain a preparation object"

    # The two museum formats put the primary scan and its axis reading in different
    # named slots. Never search the rest of either report for a matching digest.
    schema = report.get("schema")
    if schema == "lead-c2-reference-prep/1":
        scan = report.get("scan_reference")
        widening, angle = "single_radial_factor_used_for_view_E", "scan_reference"
    elif schema == "lead-c2-reference-prep/2":
        scan = report.get("scan")
        widening, angle = "single_radial_factor_used_for_girth_view", "kas224"
    else:
        if "scan" in report or "scan_reference" in report:
            return {}, label + ", whose nested primary scan has an unsupported report format"
        scan = report
        widening, angle = None, None
    crop = scan.get("arm_crop") if isinstance(scan, dict) else None
    if not (isinstance(crop, dict) and RM._is_hex64(row.get("sha256")) and crop.get("sha256") == row["sha256"]):
        return {}, label + ", which does not name this reference's bytes as its primary measured crop"
    measurements = dict(scan)
    if widening is not None:
        # Historical report layouts use these two aliases in the qualification plan.
        measurements.pop("single_widening_factor_used_for_comparison_views", None)
        measurements.pop("cross_section_axis_reading_deg", None)
        if widening in scan:
            measurements["single_widening_factor_used_for_comparison_views"] = scan[widening]
        angles = report.get("rest_rotation_wide_axis_elbow_to_wrist_deg")
        if isinstance(angles, dict) and angle in angles and "lord_z_from_arrays" in angles:
            measurements["cross_section_axis_reading_deg"] = {"scan": angles[angle], "lord_z": angles["lord_z_from_arrays"]}
    return measurements, None


def _same_measurement(claim, source):
    """Compare numeric scalars and complete station maps. JSON booleans aren't numbers."""
    if isinstance(claim, dict) and isinstance(source, dict):
        return bool(claim) and claim.keys() == source.keys() and all(_same_measurement(v, source[k]) for k, v in claim.items())
    return type(claim) in (int, float) and type(source) in (int, float) and claim == source


def _measurement_problems(facts, measurements, surface_id):
    # These are independently authored review observations or identity fields.
    observations = {"id", "of", "preparation", "role", "what", "pose", "usable_sides", "usable_sides_basis",
                    "landmark_uncertainty", "defects", "use"}
    out = []
    for name, claim in facts.items():
        if name in observations:
            continue
        if name == "cross_section_axis_reading_deg" and isinstance(claim, dict):
            claim = {key: value for key, value in claim.items() if key != "note"}
        if not _same_measurement(claim, measurements.get(name)):
            out.append("measurement %r for surface %r is missing from or disagrees with its primary scan report" % (name, surface_id))
    return out


def _rejected_class(pkg, recipe):
    """the rejected-method row of the package whose class this recipe carries, or None"""
    cls = recipe.get("method_class")
    return next((rm for rm in _rows(pkg, "rejected_methods") if _text(cls) and rm.get("method_class") == cls), None)


def _rejected_subjects(repo, pkg, hashes) -> set:
    """which of `hashes` are the subject of a rejected example of this package or of a rejection ruling for its scope"""
    hashes = {h for h in hashes if RM._is_hex64(h)}
    bad = {e.get("subject_sha256") for e in _rows(pkg, "examples") if e.get("kind") == "rejected"} & hashes
    if hashes and pkg.get("product_id") and pkg.get("region"):
        bad |= {q.get("subject_sha256") for q in rejections(repo, pkg["product_id"], pkg["region"], hashes)[0]} & hashes
    return bad


def demonstration_problems(repo, pkg, recipe, contract=None) -> list:
    """what is missing from the demonstration RECORD a `demonstrated` recipe binds (schema af-method-demonstration/1; contract `method_demonstration`).  A hash proves which file
    was cited, not what it says: the record must name this method, this avatar, this region and this candidate, a result, the inspected images and two different reviewers who
    accepted it.  Empty = the record says all of that.  A file that is missing or does not match its sha256 is reported by the file check, not here."""
    contract = contract or load_contract(repo)
    name, ev = recipe.get("recipe_id") or recipe.get("description"), recipe.get("evidence") if isinstance(recipe.get("evidence"), dict) else {}
    if not ev.get("path") or RM._bound_file(repo, ev.get("path"), ev.get("sha256")):
        return []
    pre = "recipe %r is called demonstrated but its evidence %s " % (name, ev["path"])
    try:
        doc = json.loads(RM._resolve(repo, str(ev["path"]).split("#")[0]).read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return [pre + "is not a readable JSON demonstration record (%s): a hashed file that records no demonstration does not make a method demonstrated" % DEMONSTRATION_SCHEMA]
    if not isinstance(doc, dict) or doc.get("schema") != DEMONSTRATION_SCHEMA:
        return [pre + "does not declare schema %s: a hashed file that records no demonstration does not make a method demonstrated" % DEMONSTRATION_SCHEMA]
    out, cand = [], RM.candidate_sha(pkg)
    method = doc.get("method") if isinstance(doc.get("method"), dict) else {}
    key = "recipe_id" if recipe.get("recipe_id") else "description"
    if not method.get(key) or method.get(key) != recipe.get(key):
        out.append("demonstrates method %r, not this recipe (%s %r)" % (method.get("recipe_id") or method.get("description"), key, recipe.get(key)))
    if doc.get("product_id") != pkg.get("product_id"):
        out.append("is of product %r, not %r: a demonstration on another avatar is not this avatar's" % (doc.get("product_id"), pkg.get("product_id")))
    if doc.get("region") != pkg.get("region"):
        out.append("is of region %r, not %r" % (doc.get("region"), pkg.get("region")))
    if cand is None or doc.get("input_sha256") != cand:
        out.append("was run on input %s, not on the package's candidate %s" % (str(doc.get("input_sha256"))[:12], str(cand)[:12]))
    hit = _rejected_class(pkg, recipe)
    if hit:
        out.append("demonstrates a method of class %r, REJECTED for this scope (%s by %s): a rejected method demonstrates nothing" % (recipe.get("method_class"), hit.get("id"), hit.get("by")))
    plan = recipe.get("qualification") if isinstance(recipe.get("qualification"), dict) else {}
    cites = doc.get("qualification")
    if cites is not None and not plan.get("path"):
        # the record says it was judged against a plan; the recipe must still bind that plan completely (path and sha256).  Dropping the binding, or keeping only its digest,
        # does not turn a judged result into an unconditional one (review C2-R6).  A record that cites no plan, on a recipe that binds none, is the legacy case and is untouched.
        cited = cites.get("sha256") if isinstance(cites, dict) else None
        out.append("cites qualification plan %s but the recipe binds %s: a demonstration that names a plan needs the recipe's complete, matching binding {path, sha256}"
                   % (str(cited)[:12], "only a digest, no path" if plan.get("sha256") else "no plan"))
    elif recipe.get("qualification") is not None and not plan.get("path"):
        out.append("the recipe carries a qualification entry without a path: a plan binding is {path, sha256}")
    if plan.get("path"):
        gone = RM._bound_file(repo, plan.get("path"), plan.get("sha256"))
        if gone:
            out.append("was judged against a qualification plan whose bound file can no longer be read as bound (%s): the criteria it was judged against are not the ones on record" % gone)
        cited = doc.get("qualification") if isinstance(doc.get("qualification"), dict) else {}
        if cited.get("sha256") != plan.get("sha256"):
            out.append("does not name the qualification plan the recipe binds (qualification.sha256 %s, plan %s): a result is judged against the criteria stated before it was produced"
                       % (str(cited.get("sha256"))[:12], str(plan.get("sha256"))[:12]))
        if qualification_problems(repo, pkg, recipe, contract):
            out.append("was judged against a qualification plan that is itself incomplete or invalid (see method_qualification): an incomplete plan qualifies nothing")
    result = doc.get("result") if isinstance(doc.get("result"), dict) else {}
    if not RM._is_hex64(result.get("sha256")):
        out.append("names no result {sha256}: a demonstration has an exact result")
    elif result["sha256"] == doc.get("input_sha256"):
        out.append("names a result identical to its input: nothing was produced")
    elif _rejected_subjects(repo, pkg, {result["sha256"]}):
        out.append("names result %s, which is the subject of a rejection for this scope: a rejected result demonstrates nothing" % result["sha256"][:12])
    if RM._is_hex64(result.get("sha256")):
        # the result is an EXISTING artifact with exactly these bytes: a hash nobody can open demonstrates nothing
        if not result.get("path"):
            out.append("names result %s without result.path: the produced geometry must exist as a file" % result["sha256"][:12])
        else:
            bad = RM._bound_file(repo, result.get("path"), result.get("sha256"))
            if bad:
                out.append("result file: %s" % bad)
    if not isinstance(result.get("applied"), bool):
        out.append("does not say whether the result was applied to the candidate (result.applied true | false)")
    inspected = doc.get("inspected") if isinstance(doc.get("inspected"), dict) else {}
    images = [i for i in inspected.get("images") or [] if isinstance(i, dict)] if isinstance(inspected.get("images"), list) else []
    if not images:
        out.append("lists no inspected images [{path, sha256, view, role}]")
    for i in images:
        bad = RM._bound_file(repo, i.get("path"), i.get("sha256"))
        if bad:
            out.append("inspected image (%s): %s" % (i.get("view"), bad))
        if i.get("role") not in DEMONSTRATION_IMAGE_ROLES:
            out.append("inspected image (%s) has no role (%s): a reference, a before view and a capture of the result are different evidence" % (i.get("view"), " | ".join(DEMONSTRATION_IMAGE_ROLES)))
    shown = [i for i in images if i.get("role") == "result"]
    ref_hashes = {r.get("sha256") for k in ("visual_references", "references_3d") for r in _rows(pkg, k)} - {None}
    for i in shown:
        if i.get("sha256") in ref_hashes:
            out.append("offers a reference image of the package (%s) as a capture of the result: a reference shows the goal, not what the method produced" % i.get("view"))
    needs, unresolved = _judged_by(repo, pkg, contract)
    out += ["cannot be judged while this region's declaration is unresolved: %s" % w for w in unresolved]
    have = {i.get("view") for i in shown}
    out += ["has no capture of the result for view %s" % v for v in (needs or {}).get("views") or [] if v not in have]
    out += _result_render_problems(repo, inspected, result, shown)
    reviews = [x for x in inspected.get("reviews") or [] if isinstance(x, dict)] if isinstance(inspected.get("reviews"), list) else []
    by_kind = {"author": set(), "independent": set()}
    for rv in reviews:
        who = rv.get("reviewer") if isinstance(rv.get("reviewer"), dict) else {}
        if who.get("kind") not in by_kind or not _text(who.get("id")):
            out.append("has a review without reviewer {id, kind: author | independent}")
            continue
        if rv.get("verdict") != "ACCEPTED":
            out.append("review by %s (%s) has verdict %r, not ACCEPTED" % (who["id"], who["kind"], rv.get("verdict")))
        if not _text(rv.get("notes")):
            out.append("review by %s (%s) has no notes" % (who["id"], who["kind"]))
        by_kind[who["kind"]].add(who["id"])
    if not by_kind["author"]:
        out.append("has no author review")
    if not by_kind["independent"]:
        out.append("has no independent review")
    elif by_kind["author"] and not by_kind["independent"] - by_kind["author"]:
        out.append("has author and independent reviews by the same reviewer id: one reviewer is not two reviews")
    return [pre + m for m in out]


def _result_render_problems(repo, inspected, result, shown) -> list:
    """the captures of the result come from a native render OF the result: inspected.render_identity is an existing af-render-identity/2 record whose rendered geometry carries
    result.sha256 and whose views carry the result images' bytes.  Image labels are not trusted."""
    ri = inspected.get("render_identity") if isinstance(inspected.get("render_identity"), dict) else {}
    if not ri.get("path"):
        return ["binds no inspected.render_identity {path, sha256}: nothing shows the result images are a render of the result"]
    bad = RM._bound_file(repo, ri.get("path"), ri.get("sha256"))
    if bad:
        return ["render identity of the result: %s" % bad]
    try:
        native = json.loads(RM._resolve(repo, str(ri["path"]).split("#")[0]).read_text(encoding="utf-8"))
    except (OSError, ValueError, AttributeError):
        return ["render identity of the result is not readable JSON"]
    if not isinstance(native, dict) or native.get("schema") != RENDER_IDENTITY_SCHEMA:
        return ["render identity of the result does not declare schema %s" % RENDER_IDENTITY_SCHEMA]
    body = native.get("body") if isinstance(native.get("body"), dict) else {}
    geometry = {body.get("blend_sha256"), body.get("npz_sha256")} | {c.get("npz_sha256") for c in native.get("components") or [] if isinstance(c, dict)}
    out = []
    if not RM._is_hex64(result.get("sha256")) or result.get("sha256") not in geometry:
        out.append("the bound render did not render the result %s (it rendered other geometry)" % str(result.get("sha256"))[:12])
    rendered = {v.get("sha256") for v in native.get("views") or [] if isinstance(v, dict)}
    out += ["result image (%s) is not a view of the bound render of the result" % i.get("view") for i in shown if i.get("sha256") not in rendered]
    return out


def _demonstrated(repo, pkg, contract) -> list:
    """the recipes that count as demonstrated: status demonstrated AND a bound demonstration record with nothing missing"""
    return [r for r in _rows(pkg, "recipes") if r.get("status") == "demonstrated" and isinstance(r.get("evidence"), dict) and r["evidence"].get("path")
            and not RM._bound_file(repo, r["evidence"].get("path"), r["evidence"].get("sha256")) and not demonstration_problems(repo, pkg, r, contract)]


def _recipe_name(r):
    return r.get("recipe_id") or r.get("description")


def _ids(pkg, *sections) -> set:
    return {r.get("id") for k in sections for r in _rows(pkg, k)} - {None}


def qualification_problems(repo, pkg, recipe, contract=None) -> list:
    """qualification_problems that never raises: a plan whose shape defeats a rule is reported as malformed (review C2-R5), it does not crash the resolver"""
    try:
        return _qualification_problems(repo, pkg, recipe, contract)
    except (TypeError, ValueError, AttributeError, KeyError) as exc:
        return ["recipe %r qualification plan could not be evaluated (%s: %s): a malformed plan qualifies nothing" % (_recipe_name(recipe), type(exc).__name__, str(exc)[:120])]


def _plan_doc(repo, recipe):
    """the bound plan as a dict, or None when it is absent, changed, unreadable or not a plan"""
    q = recipe.get("qualification") if isinstance(recipe.get("qualification"), dict) else {}
    if not q.get("path") or RM._bound_file(repo, q.get("path"), q.get("sha256")):
        return None
    try:
        doc = json.loads(RM._resolve(repo, str(q["path"]).split("#")[0]).read_text(encoding="utf-8"))
    except (ValueError, OSError, AttributeError):
        return None
    return doc if isinstance(doc, dict) and doc.get("schema") == QUALIFICATION_SCHEMA else None


def _qualification_problems(repo, pkg, recipe, contract=None) -> list:
    """what is wrong with the qualification PLAN a recipe binds (schema af-method-qualification-plan/1; contract `method_qualification`).  Empty = the plan states everything a
    future qualification is judged against, for THIS avatar, region and candidate, from the package's own references, dimensions and interfaces.  A recipe that binds no plan
    returns nothing here: it is reported as unqualified by method_qualification().  A missing or changed file is reported by the file check.  An incomplete plan is an OPEN TASK
    (PLAN_INVALID), not an integrity problem of the package: the package still says only what its files support.  It can demonstrate nothing until it is complete."""
    contract = contract or load_contract(repo)
    q = recipe.get("qualification") if isinstance(recipe.get("qualification"), dict) else {}
    if not q.get("path") or RM._bound_file(repo, q.get("path"), q.get("sha256")):
        return []
    pre = "recipe %r qualification plan %s " % (_recipe_name(recipe), q["path"])
    try:
        doc = json.loads(RM._resolve(repo, str(q["path"]).split("#")[0]).read_text(encoding="utf-8"))
    except (ValueError, OSError, AttributeError):
        return [pre + "is not readable JSON (%s)" % QUALIFICATION_SCHEMA]
    if not isinstance(doc, dict) or doc.get("schema") != QUALIFICATION_SCHEMA:
        return [pre + "does not declare schema %s" % QUALIFICATION_SCHEMA]
    out, cand, dims = [], RM.candidate_sha(pkg), _dims(pkg)
    method = doc.get("method") if isinstance(doc.get("method"), dict) else {}
    key = "recipe_id" if recipe.get("recipe_id") else "description"
    if not method.get(key) or method.get(key) != recipe.get(key):
        out.append("plans method %r, not this recipe (%s %r)" % (_recipe_name(method), key, recipe.get(key)))
    if doc.get("product_id") != pkg.get("product_id"):
        out.append("is of product %r, not %r: a plan written for another avatar is not this avatar's" % (doc.get("product_id"), pkg.get("product_id")))
    if doc.get("region") != pkg.get("region"):
        out.append("is of region %r, not %r" % (doc.get("region"), pkg.get("region")))
    if doc.get("status") != PLAN_STATUS:
        out.append("has status %r, not %s: a plan is not a run and not a result" % (doc.get("status"), PLAN_STATUS))
    out += ["carries %r: a plan records no outcome (the outcome is a demonstration record)" % k for k in sorted(doc) if k.lower() in PLAN_RESULT_WORDS]
    # ---- exact input
    inp = doc.get("input") if isinstance(doc.get("input"), dict) else {}
    if cand is None or inp.get("candidate_sha256") != cand:
        out.append("names input %s, not the package's candidate %s" % (str(inp.get("candidate_sha256"))[:12], str(cand)[:12]))
    # ---- the target fits the measured span: the plan repeats a measurement of the package, exactly
    measured = {m.get("name"): m.get("value_mm") for m in dims.get("measurements") or [] if isinstance(m, dict)}
    fit = doc.get("fits") if isinstance(doc.get("fits"), dict) else {}
    if not fit.get("measurement") or fit.get("measurement") not in measured:
        out.append("names no span it must fit (fits.measurement must be a measurement of the package; has %r)" % fit.get("measurement"))
    elif fit.get("value_mm") != measured[fit["measurement"]]:
        out.append("must fit %s = %r mm but the package measured %r mm on the candidate" % (fit["measurement"], fit.get("value_mm"), measured[fit["measurement"]]))
    # ---- protected interfaces and scope come from the package and may not be narrowed
    protected = {n for n, i in _interfaces(pkg).items() if i.get("protected") is True}
    pi = doc.get("protected_interfaces")
    if not isinstance(pi, list) or any(not _text(x) for x in pi):
        out.append("protected_interfaces must be a list of interface names as text (has %s)" % json.dumps(pi, default=str)[:120])
    listed = set(_strs(pi))
    out += ["does not list protected interface %r" % n for n in sorted(protected - listed)]
    scope = doc.get("permitted_scope") if isinstance(doc.get("permitted_scope"), dict) else {}
    may, must_not = scope.get("may_change"), scope.get("must_not_change")
    if not _texts(may):
        out.append("states no permitted_scope.may_change (a non-empty list of text)")
    else:
        out += ["permits a change to %r, which the package does not list under dimensions.may_change" % x for x in may if x not in (dims.get("may_change") or [])]
    out += ["does not keep %r unchanged (permitted_scope.must_not_change must include every protected dimension of the package)" % x
            for x in dims.get("protected") or [] if x not in _strs(must_not)]
    # ---- four kinds of evidence, kept apart
    kinds = doc.get("evidence_kinds") if isinstance(doc.get("evidence_kinds"), dict) else {}
    for k in EVIDENCE_KINDS:
        e = kinds.get(k)
        if not isinstance(e, dict) or not isinstance(e.get("in_scope"), bool):
            out.append("does not say whether %s is in scope (evidence_kinds.%s.in_scope true | false)" % (k, k))
        elif e["in_scope"] and not _texts(e.get("evidence_required")):
            out.append("puts %s in scope without evidence_required (a non-empty list of text; a blank or null entry names no evidence)" % k)
        elif not e["in_scope"] and not _text(e.get("why_out_of_scope")):
            out.append("puts %s out of scope without why_out_of_scope" % k)
    out += ["names evidence kind %r, which is not one of %s" % (k, ", ".join(EVIDENCE_KINDS)) for k in sorted(kinds) if k not in EVIDENCE_KINDS]
    # ---- the visible result, each form supported by a bound usable reference of this package
    usable = {r.get("id") for r in _rows(pkg, "visual_references") if r.get("permitted_use") in USABLE} | {r.get("id") for r in _rows(pkg, "references_3d") if r.get("permitted_use") in _guiding_3d_uses(contract)}
    forms = [f for f in doc.get("expected_visible_result") or [] if isinstance(f, dict)] if isinstance(doc.get("expected_visible_result"), list) else []
    if not forms:
        out.append("states no expected_visible_result [{form, where, supported_by: [reference ids]}]")
    for f in forms:
        if not _text(f.get("form")) or not _texts(f.get("supported_by")):
            out.append("has an expected form without a description or without supported_by reference ids as text (%r)" % (f.get("form"),))
        out += ["expects form %r supported by %r, which is not a usable reference of the package (a comparison_only or unbound image supports nothing)" % (f.get("form"), x)
                for x in _strs(f.get("supported_by")) if x not in usable - {None}]
    # ---- matched views: every view the region type needs, each with a usable reference of that view
    needs, unresolved = _judged_by(repo, pkg, contract)
    out += ["cannot be judged while this region's declaration is unresolved: %s" % w for w in unresolved]
    by_view = {}
    for r in _rows(pkg, "visual_references"):
        if r.get("permitted_use") in USABLE:
            by_view.setdefault(r.get("view"), set()).add(r.get("id"))
    views = doc.get("matched_views") if isinstance(doc.get("matched_views"), dict) else {}
    for v in (needs or {}).get("views") or []:
        ids = views.get(v)
        if not _texts(ids):
            out.append("has no matched reference for view %s" % v)
        out += ["matches view %s with %r, which is not a usable reference of that view in the package" % (v, x) for x in _strs(ids) if x not in by_view.get(v, set())]
    # ---- review and preservation
    crit = doc.get("review_criteria") if isinstance(doc.get("review_criteria"), dict) else {}
    if not _texts(crit.get("accept_only_if")) or not _texts(crit.get("reject_if")):
        out.append("states no review_criteria {accept_only_if: [...], reject_if: [...]} (non-empty lists of text; a blank criterion is no criterion)")
    if crit.get("author_review") is not True or crit.get("independent_review") is not True:
        out.append("does not require both an author review and an independent review")
    if not _texts(doc.get("preservation_checks")):
        out.append("states no preservation_checks (a non-empty list of text; a blank check checks nothing)")
    # ---- rejected methods of this scope: the plan is of another class and says how it differs from each
    rejected = _rows(pkg, "rejected_methods")
    cls = doc.get("method_class")
    if not _text(cls):
        out.append("names no method_class")
    elif recipe.get("method_class") != cls:
        out.append("is of method_class %r but the recipe entry says %r" % (cls, recipe.get("method_class")))
    # ---- the method's own input: a method that works from a 3D reference surface names one the package binds, usable from every side the region type needs
    rules = contract.get("method_qualification") if isinstance(contract.get("method_qualification"), dict) else {}
    surf = inp.get("reference_surface")
    if cls in (rules.get("method_classes_requiring_reference_surface") or []) and not isinstance(surf, dict):
        out.append("is of method_class %r, which works from a 3D reference surface, and names none (input.reference_surface {id, path, sha256})" % cls)
    if surf is not None and not isinstance(surf, dict):
        out.append("input.reference_surface is not an object {id, path, sha256}")
    elif isinstance(surf, dict):
        row = next((r for r in _rows(pkg, "references_3d") if _text(surf.get("id")) and r.get("id") == surf.get("id")), None)
        if row is None:
            out.append("names reference surface %r, which is not a 3D reference of the package: a surface nobody bound cannot be conformed to" % (surf.get("id"),))
        else:
            if row.get("permitted_use") == "comparison_only":
                out.append("names reference surface %r, which is comparison_only and may guide nothing" % row.get("id"))
            elif row.get("permitted_use") not in _guiding_3d_uses(contract):
                out.append("names reference surface %r, whose permitted_use is %r: a method may work only from a reference with a declared use that may guide it (%s)"
                           % (row.get("id"), row.get("permitted_use"), ", ".join(sorted(_guiding_3d_uses(contract)))))
            if surf.get("path") != row.get("path") or surf.get("sha256") != row.get("sha256"):
                out.append("names reference surface %r with other bytes than the package binds (%s / %s)" % (row.get("id"), surf.get("path"), str(surf.get("sha256"))[:12]))
            gone = RM._bound_file(repo, row.get("path"), row.get("sha256"))
            if gone:
                out.append("reference surface %r: %s" % (row.get("id"), gone))
            # the surface's own preparation report: where its measurements, pose and usable views come from.  The plan names the SAME report the package binds to this surface,
            # and that report is of this surface; another scan's report is refused however plausible its numbers look.
            prep_pkg, prep_plan = row.get("preparation"), surf.get("preparation")
            measurements = {}
            if not (isinstance(prep_pkg, dict) and prep_pkg.get("path")):
                out.append("works from reference surface %r, to which the package binds no preparation report (references_3d[].preparation {path, sha256}): its measurements, pose and "
                           "usable views have no source on record" % row.get("id"))
            else:
                measurements, bad = _surface_preparation(repo, row)
                if bad:
                    out.append(bad)
                if not _same_binding(prep_plan, prep_pkg):
                    out.append("pairs reference surface %r with preparation report %s, but the package binds %s to that surface: a selected scan takes its measurements, pose and usable "
                               "views from its own report" % (row.get("id"), (prep_plan or {}).get("path") if isinstance(prep_plan, dict) else prep_plan, prep_pkg.get("path")))
            legacy = doc.get("bound_preparation")
            if legacy is not None and not (isinstance(legacy, dict) and _same_binding(legacy.get("prep_report"), prep_pkg)):
                out.append("carries bound_preparation naming another report than the selected surface's own: state the surface's report under input.reference_surface.preparation")
            facts = doc.get("reference_surface_facts")
            if facts is not None:
                if not isinstance(facts, dict) or facts.get("of") != row.get("id"):
                    out.append("states reference_surface_facts of %r while the selected surface is %r: facts of one scan do not describe another"
                               % (facts.get("of") if isinstance(facts, dict) else facts, row.get("id")))
                elif not _same_binding(facts.get("preparation"), prep_pkg):
                    out.append("states reference_surface_facts of %r without the surface's own preparation report as their source" % row.get("id"))
                elif measurements:
                    out.extend(_measurement_problems(facts, measurements, row["id"]))
            comps = doc.get("comparison_surfaces")
            if comps is not None and not isinstance(comps, list):
                out.append("comparison_surfaces must be a list of {id, role, preparation}")
            for c in comps if isinstance(comps, list) else []:
                other = next((r for r in _rows(pkg, "references_3d") if isinstance(c, dict) and _text(c.get("id")) and r.get("id") == c.get("id")), None)
                if other is None:
                    out.append("names comparison surface %r, which is not a 3D reference of the package" % (c.get("id") if isinstance(c, dict) else c,))
                elif other.get("id") == row.get("id"):
                    out.append("lists the selected surface %r as a comparison of itself" % row.get("id"))
                elif not _text(c.get("role")) or not _same_binding(c.get("preparation"), other.get("preparation")):
                    out.append("names comparison surface %r without a role and that surface's own preparation report" % other.get("id"))
                else:
                    other_measurements, bad = _surface_preparation(repo, other)
                    if bad:
                        out.append(bad)
                    else:
                        out.extend(_measurement_problems(c, other_measurements, other["id"]))
            sides = _strs(row.get("usable_sides"))
            lacking = [v for v in (needs or {}).get("views") or [] if v not in sides]
            if lacking:
                out.append("works from reference surface %r, which the package records as usable from %s: MISSING EVIDENCE, no usable 3D surface for %s"
                           % (row.get("id"), ", ".join(sides) or "no side (references_3d[].usable_sides is not recorded)", ", ".join(lacking)))
    # ---- missing evidence keeps a plan incomplete; execution prerequisites (holds, launch and storage admission) are reported and are not evidence
    if doc.get("prerequisites_not_met"):
        out.append("records prerequisites_not_met without saying which kind: list missing evidence under missing_evidence (it keeps the plan incomplete) and holds or admission under execution_prerequisites")
    for k in ("missing_evidence", "execution_prerequisites"):
        if doc.get(k) is not None and (not isinstance(doc[k], list) or any(not _text(x) for x in doc[k])):
            out.append("%s must be a list of text" % k)
    out += ["records MISSING EVIDENCE: %s" % x for x in _strs(doc.get("missing_evidence")) if _text(x)]
    differs = doc.get("not_a_repeat_of") if isinstance(doc.get("not_a_repeat_of"), dict) else {}
    for rm in rejected:
        if _text(cls) and rm.get("method_class") == cls:
            out.append("is of method_class %r, which was REJECTED for this scope (%s by %s): a rejected method is not qualified again under another name" % (cls, rm.get("id"), rm.get("by")))
        if not _text(differs.get(rm.get("id"))):
            out.append("does not say how it differs from rejected method %r (not_a_repeat_of)" % rm.get("id"))
    return [pre + m for m in out]


def method_qualification(repo, pkg, contract=None) -> list:
    """one row per recipe, each judged on its own evidence:
      REJECTED_METHOD        its method_class was rejected for this scope (whatever else it binds)
      DEMONSTRATED           a valid demonstration record, judged against a plan (when one is bound) whose file still matches and is complete
      DEMONSTRATION_INVALID  it is called demonstrated but its record, or the plan it was judged against, does not hold; the reasons are listed
      UNQUALIFIED            no plan
      PLAN_INVALID           the bound plan is missing, changed, incomplete or malformed
      PLAN_READY             a valid plan; nothing produced or reviewed yet (preparation, never a demonstration)
    `missing_evidence` and `execution_prerequisites` repeat what the plan lists: the first keeps a plan incomplete, the second (holds, launch and storage admission) is not evidence."""
    contract = contract or load_contract(repo)
    shown = {id(r) for r in _demonstrated(repo, pkg, contract)}
    out = []
    for r in _rows(pkg, "recipes"):
        q = r.get("qualification") if isinstance(r.get("qualification"), dict) else {}
        hit = _rejected_class(pkg, r)
        plan_file = RM._bound_file(repo, q.get("path"), q.get("sha256")) if q.get("path") else None
        plan_why = ([plan_file] if plan_file else []) + (qualification_problems(repo, pkg, r, contract) if q.get("path") else [])
        if hit:
            state, why = "REJECTED_METHOD", ["method_class %r was rejected for this scope (%s by %s)" % (r.get("method_class"), hit.get("id"), hit.get("by"))]
        elif id(r) in shown:
            state, why = "DEMONSTRATED", []
        elif r.get("status") == "demonstrated":
            ev = r.get("evidence") if isinstance(r.get("evidence"), dict) else {}
            bad = RM._bound_file(repo, ev.get("path"), ev.get("sha256")) if ev.get("path") else "no demonstration record is bound"
            state, why = "DEMONSTRATION_INVALID", ([bad] if bad else []) + demonstration_problems(repo, pkg, r, contract) + plan_why
        elif not q.get("path") and r.get("qualification") is not None:
            state, why = "PLAN_INVALID", ["the recipe carries a qualification entry without a path: a plan binding is {path, sha256}"]
        elif not q.get("path"):
            state, why = "UNQUALIFIED", ["no qualification plan is bound"]
        else:
            state, why = ("PLAN_INVALID" if plan_why else "PLAN_READY"), plan_why
        doc = _plan_doc(repo, r) or {}
        out.append({"recipe": _recipe_name(r), "status": r.get("status"), "method_class": r.get("method_class"), "qualification": state, "plan": q.get("path"), "problems": why,
                    "missing_evidence": _strs(doc.get("missing_evidence")), "execution_prerequisites": _strs(doc.get("execution_prerequisites"))})
    return out


def _rejected_method_problems(pkg) -> list:
    out, classes = [], {}
    for rm in _rows(pkg, "rejected_methods"):
        if not _text(rm.get("id")) or not _text(rm.get("method_class")) or not _text(rm.get("by")) or not _text(rm.get("what")):
            out.append("rejected method %r needs id, method_class, what and by" % rm.get("id"))
        else:
            classes[rm["method_class"]] = rm
    for r in _rows(pkg, "recipes"):
        q = r.get("qualification")
        if q is not None and not (isinstance(q, dict) and _text(q.get("path")) and RM._is_hex64(q.get("sha256"))):
            out.append("recipe %r carries a qualification entry that is not a complete binding {path, sha256}" % _recipe_name(r))
        hit = classes.get(r.get("method_class"))
        if hit and (r.get("status") == "demonstrated" or isinstance(r.get("qualification"), dict)):
            out.append("recipe %r is of method_class %r, REJECTED for this scope (%s by %s): it may be kept as a research_suggestion for the record, never demonstrated or planned again"
                       % (_recipe_name(r), r.get("method_class"), hit.get("id"), hit.get("by")))
    return out


def _recipe_and_mechanics_problems(repo, pkg, contract) -> list:
    out = _rejected_method_problems(pkg)
    for r in _rows(pkg, "recipes"):
        name = r.get("recipe_id") or r.get("description")
        if not name:
            out.append("a recipe entry names neither a recipe_id nor a description")
        if r.get("status") not in (contract.get("recipe_statuses") or []):
            out.append("recipe %r has no declared status (demonstrated | research_suggestion)" % name)
        elif r["status"] == "demonstrated" and not (isinstance(r.get("evidence"), dict) and r["evidence"].get("path")):
            out.append("recipe %r is called demonstrated without evidence {path, sha256}: without a record of it working it is a research suggestion" % name)
        elif r["status"] == "demonstrated":
            out += demonstration_problems(repo, pkg, r, contract)
    for r in _rows(pkg, "mechanics_evidence"):
        if r.get("layer") not in (contract.get("mechanics_layers") or []):
            out.append("mechanics evidence names no declared layer (%s)" % r.get("layer"))
    return out


def _example_problems(pkg, contract) -> list:
    out, rejected = [], set()
    for e in _rows(pkg, "examples"):
        if e.get("kind") not in (contract.get("example_kinds") or []):
            out.append("example %r is neither accepted nor rejected" % e.get("id"))
        if not RM._is_hex64(e.get("subject_sha256")):
            out.append("example %r names no subject_sha256: an example is of exact bytes" % e.get("id"))
        elif e.get("kind") == "rejected":
            rejected.add(e["subject_sha256"])
    for key in ("visual_references", "references_3d"):
        for r in _rows(pkg, key):
            if r.get("sha256") in rejected and r.get("permitted_use") != "comparison_only":
                out.append("%s %r is the subject of a REJECTED example and is offered as %s: a rejected subject may be kept only as comparison_only" % (key, r.get("id"), r.get("permitted_use")))
    return out


def _proportion_problems(pkg, contract, repo=None) -> list:
    out, ifaces = [], _interfaces(pkg)
    for c in _rows(pkg, "proportion_checks"):
        n = c.get("name")
        if c.get("verdict") not in (contract.get("proportion_verdicts") or []):
            out.append("proportion check %r has no declared verdict (PASS | FAIL | UNRESOLVED)" % n)
        if c.get("verdict") != "PASS":
            continue
        covers = c.get("covers_interfaces") or []
        if not covers:
            out.append("proportion check %r is PASS but names no interface it covers" % n)
        for name in covers:
            if name not in ifaces:
                out.append("proportion check %r is PASS over interface %r, which dimensions.interfaces does not record" % (n, name))
            elif (interface_standing(repo, pkg, ifaces[name])["state"] != MEASURED_IFACE if repo is not None else ifaces[name].get("measured_together_with_neighbour") is not True):
                out.append("MISLEADING PASS: proportion check %r passes over interface %r, which was not measured together with its neighbour %s (or whose measurement is not supported by "
                           "bound section evidence of this candidate); a measurement of this region alone does not establish the proportion across the interface"
                           % (n, name, ifaces[name].get("neighbour_region")))
    return out


def problems(repo, package, contract=None, *, product=None, region=None) -> list:
    """integrity problems of a package (empty = it says only what its files and measurements support).  `product` / `region`: the folder and file name it was read from."""
    if not isinstance(package, dict) or package.get("schema") != SCHEMA:
        return ["package does not declare schema %s" % SCHEMA]
    contract = contract or load_contract(repo)
    out = _identity_problems(package, contract, product, region)
    if any(p.startswith("section ") for p in out):
        return out
    ret = package.get("retained")
    if isinstance(ret, dict) and "components" in ret:
        out.append("retained copies components: the package points at the region-mechanics record (retained.region_mechanics) and never duplicates fingerprints")
    return (out + _file_problems(repo, package) + _reference_problems(package, contract, repo) + _landmark_problems(repo, package, contract) + _dimension_problems(package)
            + _recipe_and_mechanics_problems(repo, package, contract) + _example_problems(package, contract) + _proportion_problems(package, contract, repo)
            + _interface_problems(repo, package))


def stale_reasons(repo, package, candidate_sha256=None) -> list:
    """why the package no longer describes the bytes asked about: another candidate, or a bound file whose bytes changed"""
    out, cand = [], RM.candidate_sha(package)
    if candidate_sha256 and candidate_sha256 != cand:
        out.append("the package describes candidate %s, not %s" % (str(cand)[:12], str(candidate_sha256)[:12]))
    for label, path, sha in _bound_files(package):
        p = RM._resolve(repo, str(path or "").split("#")[0])
        if p is not None and RM._is_hex64(sha) and RM._sha_file(p) != sha:
            out.append("%s changed after it was bound (%s)" % (label, path))
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------------ joins
def load(repo, product, region):
    """(package | None, problem | None): unreadable is a problem, not an absence"""
    p = record_path(repo, product, region)
    if not p.is_file():
        return None, None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        return None, "reference package %s cannot be read (%s)" % (p.name, type(exc).__name__)
    return (doc, None) if isinstance(doc, dict) else (None, "reference package %s is not a JSON object" % p.name)


def rejections(repo, product, region, hashes=()) -> tuple[list, list]:
    """(prior rejections for this scope, problems reading them).  Proposed-target rulings with ruling REJECTED whose scopes include the region (or name none), and standing candidate
    rulings REJECTED of any hash in `hashes`."""
    base, found, bad = Path(repo) / "avatar-projects" / str(product), [], []
    for rf in sorted((base / "diagnostics").glob("*/rulings.json")) if (base / "diagnostics").is_dir() else []:
        rel = rf.relative_to(Path(repo)).as_posix()
        try:
            doc = json.loads(rf.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            bad.append("rulings %s cannot be read: unreadable rulings are not an absence of rejections" % rel)
            continue
        if not isinstance(doc, dict) or doc.get("schema") != RULINGS_SCHEMA:
            continue
        props = doc.get("proposals")
        if not isinstance(props, list) or any(not isinstance(q, dict) for q in props):
            bad.append("rulings %s cannot be read: unreadable rulings are not an absence of rejections" % rel)
            continue
        for q in props:
            scopes = q.get("scopes") or []
            if q.get("ruling") == "REJECTED" and (not scopes or region in scopes):
                found.append({"id": q.get("id"), "by": q.get("by"), "date": q.get("date"), "subject_sha256": q.get("subject_sha256"), "what": q.get("what"), "scopes": scopes, "rulings_path": rel})
    ruled = base / "candidate-rulings.json"
    if ruled.is_file():
        try:
            rows = json.loads(ruled.read_text(encoding="utf-8")).get("rulings")
        except (ValueError, OSError, AttributeError):
            rows = None
        if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
            bad.append("candidate-rulings.json cannot be read: unreadable rulings are not an absence of rejections")
            rows = []
        last = {r.get("sha256"): r for r in rows}                                       # the LAST ruling of a hash stands
        for sha in sorted(h for h in set(hashes) if h in last and last[h].get("ruling") == "REJECTED"):
            found.append({"id": last[sha].get("label"), "by": last[sha].get("by") or "candidate-rulings", "subject_sha256": sha, "what": last[sha].get("basis"), "scopes": [],
                          "rulings_path": ruled.relative_to(Path(repo)).as_posix()})
    return found, bad


def _recipes(repo, region) -> tuple[list, list]:
    try:
        from factory import recipes as R
        got = R.recipe_set(repo, regions=[region], text=str(region).replace("-", " "))["recipes"]
        return [{k: x.get(k) for k in ("recipe_id", "version", "sha256", "path", "applies_because")} for x in got], []
    except Exception as exc:  # noqa: BLE001 - an unreadable recipe registry is a task to repair, never "no recipe applies" and never a failure of the read
        return [], ["the recipe registry could not be read (%s): repair it before relying on recipes" % str(exc)[:160]]


def _retained(repo, product, region, pkg) -> dict:
    """the retained components of the region-mechanics record(s) the package points at (default: the region's own record); read, never copied into the package"""
    ret = pkg.get("retained") if isinstance(pkg, dict) and isinstance(pkg.get("retained"), dict) else {}
    out = {}
    for name in ret.get("region_mechanics") or [region]:
        p = RM.record_path(repo, product, name)
        rel = p.relative_to(Path(repo)).as_posix()
        if not p.is_file():
            out[name] = {"record": MISSING, "path": rel}
            continue
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            comps = [{"name": c.get("name"), "kind": c.get("kind")} for c in (rec.get("retained") or {}).get("components") or []]
            out[name] = {"record": "PRESENT", "path": rel, "candidate_sha256": RM.candidate_sha(rec), "components": comps}
        except (ValueError, OSError, AttributeError):
            out[name] = {"record": "UNREADABLE", "path": rel}
    return out


def declared_surface_scopes(repo, product, contract=None) -> tuple[dict, list]:
    """(region -> {region_type, declared_by, why}, problems): the surface scopes THIS avatar declares in avatar-projects/<product>/PROJECT.json `surface_scopes`.  A segment
    between joints (a forearm) is in no anatomy contract; an avatar that needs one authored or reviewed says so itself, and it is then required like an anatomy region.  Nothing
    is copied from another avatar: no project entry, or no `surface_scopes`, declares none.  A declaration that cannot be read is a problem, never an absence."""
    path = Path(repo) / "avatar-projects" / str(product) / "PROJECT.json"
    try:
        path.lstat()                                                     # present in any form (file, directory, link, device)?
    except FileNotFoundError:
        return {}, []                                                    # the supported legacy case: this avatar has no project entry and declares no surface scope
    except OSError as exc:
        return {}, ["PROJECT.json of %s cannot be examined (%s): its declared surface scopes are unknown, not empty" % (product, type(exc).__name__)]
    if not path.is_file():
        return {}, ["PROJECT.json of %s is present and is not a readable file (a directory or other entry): its declared surface scopes are unknown, not empty" % product]
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}, ["PROJECT.json of %s cannot be read: its declared surface scopes are unknown, not empty" % product]
    if not isinstance(doc, dict):
        return {}, ["PROJECT.json of %s is not a JSON object (%s): its declared surface scopes are unknown, not empty" % (product, type(doc).__name__)]
    if "surface_scopes" not in doc:                                    # the supported legacy case: a project entry that never declared surface scopes declares none
        return {}, []
    rows = doc["surface_scopes"]
    if not isinstance(rows, list):
        return {}, ["PROJECT.json surface_scopes of %s is present and is not a list (%s): its declared surface scopes are unknown, not empty" % (product, "null" if rows is None else type(rows).__name__)]
    contract = contract or load_contract(repo)
    out, bad = {}, []
    for row in rows:
        if not isinstance(row, dict) or not _text(row.get("region")) or not _text(row.get("declared_by")):
            bad.append("PROJECT.json surface_scopes of %s has an entry without region and declared_by (%r)" % (product, row.get("region") if isinstance(row, dict) else row))
        elif not isinstance(row.get("region_type"), str):
            bad.append("PROJECT.json surface_scopes of %s declares %s with a region_type that is not text (%s %s): a region type is the name of one type declared in %s; this entry declares nothing "
                       "and the region's requirements are unknown, not empty" % (product, row["region"], "null" if row.get("region_type") is None else type(row["region_type"]).__name__,
                                                                              json.dumps(row.get("region_type"), default=str)[:80], CONTRACT))
        elif _type_spec(contract, row.get("region_type")) is None:
            bad.append("PROJECT.json surface_scopes of %s declares %s with region_type %r, which %s does not declare" % (product, row["region"], row.get("region_type"), CONTRACT))
        elif row["region"] in out:
            bad.append("PROJECT.json surface_scopes of %s declares %s twice" % (product, row["region"]))
        else:
            out[row["region"]] = {"region_type": row["region_type"], "declared_by": row["declared_by"], "why": row.get("why")}
    return out, bad


def _declaration(repo, product, region, pkg, contract) -> dict:
    """whether the region is declared, by what, and its type: the anatomy contract's required regions, a surface scope the avatar declares in its project entry, or (garments,
    accessories, segments between joints) the package itself"""
    need = RM.required_regions(repo, product)
    want = (need or {}).get(region)
    scopes, scope_problems = declared_surface_scopes(repo, product, contract)
    scope = scopes.get(region)
    rules = contract.get("region_type_from_anatomy") or {}
    # the avatar's own declaration decides the type and therefore what must be shown (review C2-R1): the anatomy contract first, then the project's surface scope; only a region
    # nothing else declares (a garment, an accessory, an undeclared segment) takes its type from its package.  A package that states another type is a conflict, never an override.
    declared = None
    if want:
        declared = next((t for prefix, t in (rules.get("by_region_prefix") or {}).items() if region == prefix or str(region).startswith(prefix + "-")),
                        (rules.get("by_structure_kind") or {}).get(want["structure_kind"]))
    if scope:
        if declared and declared != scope["region_type"]:
            scope_problems = scope_problems + ["TYPE CONFLICT: %s is %s by the anatomy contract and %s by the project's surface scope" % (region, declared, scope["region_type"])]
        declared = declared or scope["region_type"]
    stated = pkg.get("region_type") if isinstance(pkg, dict) else None
    if declared and stated and stated != declared:
        scope_problems = scope_problems + ["TYPE CONFLICT: the package states region_type %s but this avatar declares %s as %s: the declared type's requirements apply and the package must be "
                                           "re-established for it (a package cannot lower what a declared region needs)" % (stated, region, declared)]
    rtype = declared or stated
    by = ("anatomy contract (%s)" % want["declared_by"] if want else "project surface scope (%s)" % scope["declared_by"] if scope
          else ("its own package" if isinstance(pkg, dict) and pkg.get("region") == region else None))
    spec = _type_spec(contract, rtype) or {}
    return {"anatomy_contract": "PRESENT" if need is not None else MISSING, "region_required": bool(want or scope), "required_by_surface_scope": bool(scope),
            "declaration_problems": scope_problems, "region_declared": by is not None, "declared_by": by,
            "region_type": rtype, "region_type_qualified": qualified(contract, rtype), "body_region": spec.get("body_region"), "needs": spec.get("needs") if qualified(contract, rtype) else None}


def _package_tasks(pkg, needs, repo=None) -> list:
    """SPECIFIC gaps of a present package against what its region type needs; each names the thing that is missing, none proposes a value"""
    out, needs = [], needs or {}
    usable = [r for r in _rows(pkg, "visual_references") if r.get("permitted_use") in USABLE]
    if not usable:
        out.append("no visual reference that may guide authoring (teaching_reference or design_authority)")
    have = {r.get("view") for r in usable}
    out += ["no visual reference for view %s" % v for v in needs.get("views") or [] if v not in have]
    empty = {"landmarks": "no landmark is recorded (locate them on the candidate; none is assumed)", "proportion_checks": "no proportion check is recorded",
             "dimensions": "no dimension is measured on the candidate"}
    for s in needs.get("sections") or []:
        present = bool(_dims(pkg).get("measurements")) if s == "dimensions" else bool(pkg.get(s))
        if not present and s in empty:
            out.append(empty[s])
    out += ["landmark %s is %s" % (lm.get("name"), lm.get("status")) for lm in _rows(pkg, "landmarks") if lm.get("status") in ("INFERRED", "ASSUMED", "UNRESOLVED")]
    ifaces = _interfaces(pkg)
    if len(ifaces) < int(needs.get("min_interfaces") or 0):
        out.append("%d interface(s) recorded; this region type needs at least %d (each neighbour it meets)" % (len(ifaces), needs["min_interfaces"]))
    out += (_interface_lines(repo, pkg) if repo is not None else
            ["interface %s was not measured together with its neighbour %s" % (n, i.get("neighbour_region")) for n, i in ifaces.items() if i.get("measured_together_with_neighbour") is not True])
    out += ["proportion check %s is %s" % (c.get("name"), c.get("verdict")) for c in _rows(pkg, "proportion_checks") if c.get("verdict") in ("FAIL", "UNRESOLVED")]
    recs = _rows(pkg, "recipes")
    if not any(r.get("status") == "demonstrated" for r in recs):
        out.append("no demonstrated recipe (%d research suggestion(s) recorded)" % sum(1 for r in recs if r.get("status") == "research_suggestion"))
        if not any(isinstance(r.get("qualification"), dict) and r["qualification"].get("path") for r in recs):
            out.append("no method has a qualification plan: every recorded method is unqualified")
    layers = {r.get("layer") for r in _rows(pkg, "mechanics_evidence")}
    out += ["no mechanics evidence for layer %s" % layer for layer in needs.get("mechanics_layers") or [] if layer not in layers]
    return out


def resolve(repo, product, region, candidate_sha256=None) -> dict:
    """everything a fresh session needs to act on one region of one avatar; computed on every call, nothing stored"""
    contract = load_contract(repo)
    pkg, unreadable = load(repo, product, region)
    decl = _declaration(repo, product, region, pkg, contract)
    out = {"schema": RESOLUTION_SCHEMA, "product_id": product, "region": region, "candidate_sha256": candidate_sha256, **{k: decl[k] for k in decl if k != "needs"},
           "region_type_needs": decl["needs"], "package": pkg if pkg is not None else MISSING, "package_path": record_path(repo, product, region).relative_to(Path(repo)).as_posix(),
           "problems": [unreadable] if unreadable else [], "stale": False, "stale_reasons": [], "sections": {}, "unresolved_tasks": []}
    tasks = out["unresolved_tasks"]
    out["problems"] += decl["declaration_problems"]
    out["method_qualification"] = []
    tasks += decl["declaration_problems"]
    if decl["anatomy_contract"] == MISSING and decl["body_region"] is not False:
        tasks.append("no anatomy contract (contracts/anatomy/%s.json): the regions this avatar requires cannot be derived" % product)
    if not decl["region_declared"]:
        tasks.append("region %s is not declared: the anatomy contract does not require it and no package declares it" % region)
    if decl["region_type"] and not decl["region_type_qualified"]:
        tasks.append("region type %s is unqualified: %s" % (decl["region_type"], (_type_spec(contract, decl["region_type"]) or {}).get("why_unqualified", "the contract states no requirements for it")))
    hashes = {candidate_sha256}
    if pkg is None:
        if not unreadable:
            tasks.append("no reference package for %s (%s): establish it from this avatar's own references and measurements" % (region, out["package_path"]))
    else:
        out["problems"] += problems(repo, pkg, contract, product=product, region=region)
        out["stale_reasons"] = stale_reasons(repo, pkg, candidate_sha256)
        out["stale"] = bool(out["stale_reasons"])
        out["sections"] = section_counts(pkg)
        out["method_qualification"] = method_qualification(repo, pkg, contract)
        tasks += _package_tasks(pkg, decl["needs"], repo)
        tasks += ["method %r has a qualification plan and no demonstration: PLAN_READY is preparation, not a demonstrated method" % m["recipe"]
                  for m in out["method_qualification"] if m["qualification"] == "PLAN_READY"]
        tasks += ["qualification plan incomplete: " + w for m in out["method_qualification"] if m["qualification"] == "PLAN_INVALID" for w in m["problems"]]
        tasks += ["the package is stale: " + r for r in out["stale_reasons"]]
        hashes |= {RM.candidate_sha(pkg)} | {r.get("sha256") for k in ("visual_references", "references_3d") for r in _rows(pkg, k)}
    out["recipes"], recipe_tasks = _recipes(repo, region)
    out["prior_rejections"], unreadable_rulings = rejections(repo, product, region, hashes - {None})
    out["rulings_unreadable"] = unreadable_rulings
    out["retained"] = _retained(repo, product, region, pkg)
    tasks += recipe_tasks + unreadable_rulings
    out["blocking"] = out["problems"] + ["STALE: " + r for r in out["stale_reasons"]]
    out["stages"] = {s: _stage_unmet(repo, contract, out, s) for s in GATED_STAGES}                       # per gated stage: the unmet requirements (empty = that stage is open)
    out["later_stages"] = _later_stages(contract, out)                                                   # reported only: nothing in this module is gated on them
    out["source_scan"] = _source_scan(repo, product, region, candidate_sha256)                           # reported here; enforced where a request is made (factory.qa.approval_readiness)
    return out


def _source_scan(repo, product, region, candidate_sha256):
    """What the region's bound source part scan says now (factory.generation.part_scan.evaluate), or {scanned: False}.  A scan that cannot be read is reported, never read as none."""
    try:
        from factory.generation import part_scan
        return part_scan.evaluate(repo, product, region, candidate_sha256)
    except Exception as exc:  # noqa: BLE001
        return {"scanned": True, "problems": ["source scan of %s cannot be read: %s" % (region, str(exc)[:200])], "rework": [], "rows": []}


# ------------------------------------------------------------------------------------------------------------------------------------------------ stages
def stage_requirements(contract, stage) -> tuple[list, list]:
    """(requirement ids, mechanics layers) of one GATED stage, read from the contract's `stages` (an `includes` chain is followed, earliest first)"""
    stages = contract.get("stages") if isinstance(contract.get("stages"), dict) else {}
    spec = stages.get(stage)
    if not isinstance(spec, dict):
        raise ValueError("stage %r is not declared in %s" % (stage, CONTRACT))
    if spec.get("gated") is not True:
        raise ValueError("stage %r is reported only: this module gates nothing on it" % stage)
    chain, seen = [], set()
    while isinstance(spec, dict) and id(spec) not in seen:
        seen.add(id(spec))
        chain.insert(0, spec)
        spec = stages.get(spec.get("includes")) if spec.get("includes") else None
    req, layers = [], []
    for node in chain:
        req += [x for x in node.get("requires") or [] if x not in req]
        layers += [x for x in node.get("mechanics_layers") or [] if x not in layers]
    return req, layers


STAGE_WORDS = {"target_development": "developing a target", "scoped_repair": "a repair that alters visible data", "applied_authoring": "authoring a shape or appearance",
               "target_approval": "offering a proposed target"}


ANY_RECIPE = object()                                                   # a reader that runs no method (approval readiness, the resolver's report): any ready recipe of the region answers


def _stage_unmet(repo, contract, r, stage, target_sha256=None, recipe=ANY_RECIPE) -> list:
    """the requirements of `stage` that the resolved region `r` does not meet (empty = work at that stage may start).  Every requirement id comes from the contract; an id this
    code does not know is itself a refusal, so a contract edit cannot silently drop a check.  `recipe` is the method the caller is about to RUN (a writer entry point passes the
    job's own `recipe_id`, None when the job names none): the recipe requirements are then judged for that recipe alone.  ANY_RECIPE is for readers that run nothing."""
    req, layers = stage_requirements(contract, stage)
    pkg = r["package"] if isinstance(r["package"], dict) else None
    if pkg is None:
        return list(r["problems"]) or ["no reference package for %s / %s (%s): %s needs this avatar's own references first" % (r["product_id"], r["region"], r["package_path"], STAGE_WORDS.get(stage, stage))]
    needs = r["region_type_needs"] or {}                                                               # None when the type is unqualified: that is its own refusal
    sections = needs.get("sections") or []
    usable = [v for v in _rows(pkg, "visual_references") if v.get("permitted_use") in USABLE]
    ifaces = _interfaces(pkg)

    def rejected_target():
        if not target_sha256:
            return []
        hit = [q for q in rejections(repo, r["product_id"], r["region"], {target_sha256})[0] if q.get("subject_sha256") == target_sha256]
        hit += [{"id": e.get("id"), "by": e.get("by")} for e in _rows(pkg, "examples") if e.get("kind") == "rejected" and e.get("subject_sha256") == target_sha256]
        return ["REJECTED TARGET: %s is the subject of a rejection for this scope (%s by %s); a rejected target is not authored again" % (target_sha256[:12], hit[0].get("id"), hit[0].get("by"))] if hit else []

    def section(name, words):
        present = bool(_dims(pkg).get("measurements")) if name == "dimensions" else bool(_rows(pkg, name))
        return [] if name not in sections or present else [words]

    checks = {
        "package_present": lambda: [],
        "no_integrity_problems": lambda: list(r["problems"]),
        "not_stale": lambda: ["STALE: " + x for x in r["stale_reasons"]],
        "region_type_qualified": lambda: [] if r["region_type_qualified"] else ["region type %s is unqualified: no requirements exist to author it against" % r["region_type"]],
        "rulings_readable": lambda: list(r["rulings_unreadable"]),
        "target_not_rejected": rejected_target,
        "usable_visual_reference": lambda: [] if usable else ["no visual reference that may guide authoring (teaching_reference or design_authority)"],
        "needed_views_covered": lambda: ["no visual reference for view %s" % v for v in needs.get("views") or [] if v not in {x.get("view") for x in usable}],
        "landmarks_recorded": lambda: section("landmarks", "no landmark is recorded (locate them on the candidate; none is assumed)"),
        "dimensions_measured": lambda: section("dimensions", "no dimension is measured on the candidate"),
        "min_interfaces_recorded": lambda: ["%d interface(s) recorded; this region type needs at least %d (each neighbour it meets)" % (len(ifaces), needs["min_interfaces"])]
        if len(ifaces) < int(needs.get("min_interfaces") or 0) else [],
        "proportion_checks_recorded": lambda: section("proportion_checks", "no proportion check is recorded"),
        "method_plan_ready": lambda: _method_plan_unmet(repo, pkg, contract, recipe),
        "demonstrated_recipe": lambda: _demonstrated_unmet(repo, pkg, contract, recipe),
        "interfaces_measured_with_neighbour": lambda: _interface_lines(repo, pkg),
        "no_open_proportion_check": lambda: ["proportion check %s is %s" % (c.get("name"), c.get("verdict")) for c in _rows(pkg, "proportion_checks") if c.get("verdict") in ("FAIL", "UNRESOLVED")],
    }
    out = []
    for name in req:
        out += checks[name]() if name in checks else ["%s stage %s names requirement %r, which the code does not implement: nothing is assumed met" % (CONTRACT, stage, name)]
    have = {x.get("layer") for x in _rows(pkg, "mechanics_evidence")}
    out += ["no mechanics evidence for layer %s" % layer for layer in layers if layer in (needs.get("mechanics_layers") or []) and layer not in have]
    return out


def _selected(rows, recipe):
    """(the qualification rows the selected recipe name matches, refusal).  A writer that names no recipe, or a name this region does not record, is refused: which method the
    job will run is then unknown, and a part is never worked from an unnamed method."""
    if recipe is None or not _text(recipe):
        return [], ["NO RECIPE SELECTED: the job does not name the recipe it will run (region_change.recipe_id, or recipe_id of a diagnostic envelope); another recipe of this "
                    "region being qualified does not qualify an unnamed one (recorded: %s)" % (", ".join(repr(str(m["recipe"])[:50]) for m in rows) or "none")]
    hit = [m for m in rows if m["recipe"] == recipe]
    if len(hit) != 1:
        return [], ["SELECTED RECIPE %s: %r is %s in this region's package (recorded: %s)" % ("UNKNOWN" if not hit else "AMBIGUOUS", str(recipe)[:70],
                    "not a recipe" if not hit else "the name of %d recipes" % len(hit), ", ".join(repr(str(m["recipe"])[:50]) for m in rows) or "none")]
    return hit, []


def _demonstrated_unmet(repo, pkg, contract, recipe=ANY_RECIPE) -> list:
    if recipe is ANY_RECIPE:
        return [] if _demonstrated(repo, pkg, contract) else ["no demonstrated recipe: applying a shape or appearance needs a method shown to work; develop it as a diagnostic target (not applied) first"]
    if not _demonstrated(repo, pkg, contract):
        return ["no demonstrated recipe: applying a shape or appearance needs a method shown to work; develop it as a diagnostic target (not applied) first"]
    hit, why = _selected(method_qualification(repo, pkg, contract), recipe)
    if why:
        return []                                                      # which recipe the job runs is not established: method_plan_ready (an earlier requirement of the same stage) says so
    return [] if hit[0]["qualification"] == "DEMONSTRATED" else [
        "SELECTED RECIPE NOT DEMONSTRATED: %r is %s; applying a shape or appearance needs THIS method shown to work (another demonstrated recipe of the region does not answer "
        "for it); develop it as a diagnostic target (not applied) first" % (str(recipe)[:70], hit[0]["qualification"])]


def _method_plan_unmet(repo, pkg, contract, recipe=ANY_RECIPE) -> list:
    """why NO recipe of this region may be worked from yet (empty = one may).  The region authoring standard's order is: authority, then the part's own recipe, then work.
    A recipe may be worked from when its qualification plan is complete (PLAN_READY: the visible forms it must produce, each supported by a usable reference; its protected
    interfaces and permitted scope; its review criteria; and NO missing evidence) or when it is already DEMONSTRATED.  A region with no recipe, only rejected methods, or only
    plans that still list missing evidence returns exactly what is missing, per recipe."""
    rows = method_qualification(repo, pkg, contract)
    if not rows:
        return ["NO RECIPE: this region has no construction recipe of its own; a part is not worked from another part's method or from none (record the recipe and its qualification plan first)"]
    head = "NO RECIPE READY: no method of this region has a complete qualification plan or a demonstration; work on it does not start while that is so"
    if recipe is not ANY_RECIPE:                                       # a writer: the method it will RUN, and only that one (review 2026-11-15 finding 3)
        rows, why = _selected(rows, recipe)
        if why:
            return why
        head = ("SELECTED RECIPE NOT READY: the job will run %r, which is %s; a complete qualification plan or a demonstration of ANOTHER recipe of this region does not qualify it"
                % (str(recipe)[:70], rows[0]["qualification"]))
    if rows and all(m["qualification"] in ("PLAN_READY", "DEMONSTRATED") for m in rows) if recipe is not ANY_RECIPE else any(m["qualification"] in ("PLAN_READY", "DEMONSTRATED") for m in rows):
        return []
    out = []
    for m in rows:
        if m["qualification"] == "REJECTED_METHOD":
            out.append("recipe %r: REJECTED METHOD (%s)" % (m["recipe"][:70], "; ".join(m["problems"])[:200]))
        elif m["qualification"] == "UNQUALIFIED":
            out.append("recipe %r: no qualification plan (the visible forms it must produce, its protected interfaces, its review criteria and the references that support them are not stated)" % m["recipe"][:70])
        else:
            missing = m["missing_evidence"] or [w for w in m["problems"]]
            out += ["recipe %r: %s: %s" % (m["recipe"][:70], "MISSING REFERENCE OR EVIDENCE" if m["missing_evidence"] else m["qualification"], w) for w in missing[:8]]
            if len(missing) > 8:
                out.append("recipe %r: and %d more missing item(s) (reference-package operation lists them all)" % (m["recipe"][:70], len(missing) - 8))
    return [head] + out


def _later_stages(contract, r) -> dict:
    """the stages after authoring (Unity integration, runtime test): which mechanics layers each needs and which the package does not have yet.  Reported, never gated here."""
    pkg = r["package"] if isinstance(r["package"], dict) else None
    needs, out = r["region_type_needs"] or {}, {}
    have = {x.get("layer") for x in _rows(pkg or {}, "mechanics_evidence")}
    for name, spec in (contract.get("stages") or {}).items():
        if isinstance(spec, dict) and spec.get("gated") is False:
            want = [x for x in spec.get("mechanics_layers") or [] if x in (needs.get("mechanics_layers") or [])]
            out[name] = {"gated": False, "mechanics_layers": want, "missing_mechanics_layers": [x for x in want if x not in have]}
    return out


def section_counts(pkg) -> dict:
    d = _dims(pkg)
    out = {k: len(_rows(pkg, k)) for k in LIST_SECTIONS}
    out["dimensions"] = {"measurements": len(d.get("measurements") or []), "interfaces": len(d.get("interfaces") or [])}
    out["retained"] = "POINTER" if isinstance(pkg.get("retained"), dict) else "ABSENT"
    return out


def summary(repo, product, region, candidate_sha256=None, *, resolved=None) -> dict:
    """the short state other readers carry (context operation, approval readiness)"""
    r = resolved or resolve(repo, product, region, candidate_sha256)
    pkg = r["package"] if isinstance(r["package"], dict) else None
    return {"package": "PRESENT" if pkg else MISSING, "package_path": r["package_path"], "region_type": r["region_type"], "region_type_qualified": r["region_type_qualified"],
            "region_declared": r["region_declared"], "stale": r["stale"], "problems": r["problems"], "stale_reasons": r["stale_reasons"],
            "proportion_checks": {c.get("name"): c.get("verdict") for c in _rows(pkg or {}, "proportion_checks")}, "prior_rejections": [q.get("id") for q in r["prior_rejections"]],
            "unresolved_tasks": r["unresolved_tasks"], "stages": r["stages"]}


# ------------------------------------------------------------------------------------------------------------------------------------------------ gates
def authoring_preflight(repo, product, region, candidate_sha256, *, target_sha256=None, diagnostic_target=False, stage=None, recipe=ANY_RECIPE) -> list:
    """reasons work on this region may NOT start at `stage` (empty = it may).  The requirements of each stage are the contract's `stages`.  `stage` defaults to
    target_development when `diagnostic_target` (a separate target that is not applied) and to applied_authoring otherwise.  No stage here asks for Blender-motion, Unity or VRChat
    evidence: those belong to the later, reported-only stages."""
    stage = stage or ("target_development" if diagnostic_target else "applied_authoring")
    return _stage_unmet(repo, load_contract(repo), resolve(repo, product, region, candidate_sha256), stage, target_sha256, recipe)


def alters_appearance(writer_class=None, mutable_scope=None, texture_output=False) -> tuple[bool, str]:
    """(whether a writer job can alter what the avatar looks like, why) -- derived from what the job is able to change, never from a label it chooses to carry:
      a texture output (out_atlas / out_normal)                                              -> yes
      a mutable_scope [{component, data_types, rows}] that names any appearance data type   -> yes
      a mutable_scope whose every entry names only weights / rig                             -> no
      otherwise the registered writer class: read_only, non_visible, retired_proxy, paid_generation -> no; visible_geometry, or a class that is not known -> yes"""
    if texture_output:
        return True, "it writes a texture output"
    entries = list(mutable_scope) if isinstance(mutable_scope, (list, tuple)) else []
    types = [e.get("data_types") if isinstance(e, dict) else None for e in entries]
    named = sorted({t for ts in types if isinstance(ts, (list, tuple)) for t in ts if t in APPEARANCE_DATA_TYPES})
    if named:
        return True, "its mutable_scope names %s" % ", ".join(named)
    if entries and all(isinstance(ts, (list, tuple)) and ts and all(t in NON_APPEARANCE_DATA_TYPES for t in ts) for ts in types):
        return False, "its mutable_scope names only %s" % ", ".join(NON_APPEARANCE_DATA_TYPES)
    if writer_class in NON_APPEARANCE_CLASSES:
        return False, "its registered class is %s and no scope names appearance data" % writer_class
    return True, ("its registered class is visible_geometry" if writer_class == "visible_geometry" else "its registered class is not known (%s)" % writer_class) + " and no scope restricts it to weights / rig"


def writer_stage(region_change, defect_bound=False) -> str:
    """the stage of an appearance-altering writer job: scoped_repair ONLY when the job is bound to a recorded technical defect and declares neither an authoring purpose nor a
    target; everything else is applied_authoring.  A purpose label can raise the stage, never lower it; `diagnostic_target` is not read (a job that writes a successor of the
    candidate applies its result)."""
    ch = region_change if isinstance(region_change, dict) else {}
    return "applied_authoring" if ch.get("purpose") in AUTHORING_PURPOSES or ch.get("target_sha256") or not defect_bound else "scoped_repair"


def writer_gate_problems(repo, product, candidate_sha256, region_change, *, writer_class=None, mutable_scope=None, texture_output=False, defect_bound=False) -> list:
    """the writer path (tools.phase.preservation_gate.preflight, factory.avatar.finish.run_repair).  A job that can alter appearance (alters_appearance), or that declares an
    authoring purpose or a target, must name its region and meet the reference-package requirements of its stage (writer_stage).  A job that cannot (read-only, weights / rig
    only) is unaffected and nothing is read for it.  Called with no capability information at all, the job is treated as appearance work: unknown is not harmless."""
    ch = region_change if isinstance(region_change, dict) else {}
    declared = ch.get("purpose") in AUTHORING_PURPOSES or bool(ch.get("target_sha256"))
    appearance, because = alters_appearance(writer_class, mutable_scope, texture_output)
    if not appearance and not declared:
        return []
    if not appearance:
        because = "it declares purpose %s" % ch.get("purpose") if ch.get("purpose") in AUTHORING_PURPOSES else "it names a target_sha256"
    stage = writer_stage(ch, defect_bound)
    if not ch.get("region"):
        return ["REFERENCE_PACKAGE (%s): the job can alter appearance (%s) but its region_change names no region: it must declare region_change.region so the region's "
                "reference package can be read" % (stage, because)]
    try:
        why = authoring_preflight(repo, product, ch["region"], candidate_sha256, target_sha256=ch.get("target_sha256"), stage=stage, recipe=ch.get("recipe_id"))
    except (OSError, ValueError) as exc:                              # an unreadable contract is not "no requirements"
        why = ["the reference-package rules cannot be read (%s: %s)" % (type(exc).__name__, str(exc)[:160])]
    return ["REFERENCE_PACKAGE (%s, %s): %s" % (ch["region"], stage, w) for w in why]


def approval_block(repo, product, scope, candidate_sha256=None) -> tuple[dict | None, list]:
    """(summary, reasons a proposed TARGET for this scope may not be offered): the unmet requirements of stage target_approval.  No package for the scope is an objection: there
    is no reference to review the target against.  Whether these exact target bytes were rejected is read by approval_readiness itself (it holds the subject hash)."""
    contract = load_contract(repo)
    r = resolve(repo, product, scope, candidate_sha256)                # candidate_sha256: the RECIPIENT the target would be applied to; a package of other bytes is STALE for it
    why = ["reference package: " + w for w in _stage_unmet(repo, contract, r, "target_approval")]
    if not isinstance(r["package"], dict) and not r["problems"]:
        return {"package": MISSING, "package_path": r["package_path"], "stages": r["stages"]}, why
    return summary(repo, product, scope, resolved=r), why


# ------------------------------------------------------------------------------------------------------------------------------------------------ index and CLI
def index(repo, product) -> dict:
    """every region this avatar's anatomy requires plus every region that has a package: which sections are present and the genuine gaps"""
    need = RM.required_regions(repo, product)
    scopes, scope_problems = declared_surface_scopes(repo, product)
    base = record_path(repo, product, "x").parent
    names = sorted(set(need or {}) | set(scopes) | ({p.stem for p in base.glob("*.json") if p.stem not in NOT_PACKAGES} if base.is_dir() else set()))
    out = {"schema": "af-reference-package-index/1", "product_id": product, "anatomy_contract": "PRESENT" if need is not None else MISSING,
           "required_regions": sorted(need) if need is not None else None, "required_surface_scopes": sorted(scopes), "declaration_problems": scope_problems, "regions": {}}
    for region in names:
        r = resolve(repo, product, region)
        out["regions"][region] = {"package": "PRESENT" if isinstance(r["package"], dict) else MISSING, "required_by_anatomy": region in (need or {}),
                                  "required_by_surface_scope": r["required_by_surface_scope"], "declared_by": r["declared_by"],
                                  "method_qualification": [{k: m[k] for k in ("recipe", "status", "qualification")} for m in r["method_qualification"]],
                                  "region_type": r["region_type"], "region_type_qualified": r["region_type_qualified"], "sections": r["sections"], "problems": r["problems"],
                                  "stale": r["stale"], "recipes": [x["recipe_id"] for x in r["recipes"]], "prior_rejections": [q.get("id") for q in r["prior_rejections"]],
                                  "retained": {k: v["record"] for k, v in r["retained"].items()}, "gaps": r["unresolved_tasks"]}
    return out


def _main(argv) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m factory.avatar.reference_package", description="reference package of an avatar's region: what exists, what is stale and what is still unresolved")
    ap.add_argument("command", choices=["resolve", "index"])
    ap.add_argument("product")
    ap.add_argument("--region")
    ap.add_argument("--candidate", default=None, help="candidate sha256: the package must describe these exact bytes")
    ap.add_argument("--repo", default=".")
    a = ap.parse_args(argv)
    if a.command == "resolve" and not a.region:
        ap.error("resolve needs --region")
    doc = resolve(a.repo, a.product, a.region, a.candidate) if a.command == "resolve" else index(a.repo, a.product)
    print(json.dumps(doc, indent=1, ensure_ascii=False))
    return 0 if a.command == "index" or not (doc["blocking"] or doc["package"] == MISSING) else 1


if __name__ == "__main__":
    import sys
    raise SystemExit(_main(sys.argv[1:]))
