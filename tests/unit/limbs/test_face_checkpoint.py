"""Face REVIEW checkpoint producer, its face-view startup script and the helper protocol. Blender is not run here."""
import ast
import hashlib
import json
from pathlib import Path

import pytest

from blender_scripts.qa import face_checkpoint as fc
from tools.af import facial_finish_dev as dev

REPO = Path(__file__).resolve().parents[3]
SRC = (REPO / "blender_scripts" / "qa" / "face_checkpoint.py").read_text(encoding="utf-8")
VIEW = (REPO / "blender_scripts" / "qa" / "face_interactive_view.py").read_text(encoding="utf-8")


def test_timeline_has_every_requested_state_in_order_with_constant_labels():
    labels = [t[1] for t in fc.TIMELINE]
    assert [t[0] for t in fc.TIMELINE] == sorted(t[0] for t in fc.TIMELINE) and fc.TIMELINE[0][0] == 1
    joined = " | ".join(labels).lower()
    for want in ("neutral", "aa", "pp", "ou", "blink half", "blink full", "gaze up", "gaze down", "gaze left", "gaze right"):
        assert want in joined, want
    assert {k for t in fc.TIMELINE for k in t[2]} == {"vrc.v_aa", "vrc.v_pp", "vrc.v_ou", "Blink"}
    assert dict(((t[1].split()[0], t[2].get("Blink")) for t in fc.TIMELINE if "BLINK" in t[1])) == {"BLINK": 1.0}
    assert fc.GAZE_EULER["up"][0] > 0 and fc.GAZE_EULER["down"][0] < 0 and fc.GAZE_EULER["left"][1] > 0 and fc.GAZE_EULER["right"][1] < 0, "documented local-axis convention"


def test_sidecar_is_open_interactive_compatible_and_honest_about_not_being_a_candidate(tmp_path):
    blend = tmp_path / "face-review.blend"
    blend.write_bytes(b"review")
    rec = fc.sidecar(tmp_path / "src.blend", "a" * 64, blend, hashlib.sha256(b"review").hexdigest(), "b" * 64, {"focus_world": [0, 0, 1], "distance_m": 0.4}, 120)
    assert rec["kind"] == "FACE_REVIEW_CHECKPOINT_NOT_A_CANDIDATE" and rec["refusals"] == []
    assert rec["output"]["sha256"] == hashlib.sha256(b"review").hexdigest() and rec["candidate"]["sha256"] == "a" * 64 and "not that candidate" in rec["candidate"]["note"]
    for field in ("output_frames", "scrub_worst_mm", "forward_world"):
        assert field in rec, "fields open_interactive prints"
    (tmp_path / "face-review.checkpoint.json").write_text(json.dumps(rec), encoding="utf-8")
    from tools.af import open_interactive as oi
    assert oi.check_checkpoint(blend)["kind"] == fc.KIND
    blend.write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="does not match"):
        oi.check_checkpoint(blend)


def test_the_producer_only_opens_the_source_saves_once_to_a_fresh_dir_and_rechecks_the_source():
    tree = ast.parse(SRC)
    saves = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "save_as_mainfile"]
    opens = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "open_mainfile"]
    assert len(saves) == 1 and len(opens) == 1
    body = SRC.split("def main():")[1]
    assert body.index("out_dir.mkdir(parents=True, exist_ok=False)") < body.index("save_as_mainfile")
    assert "raise FileExistsError(out_dir)" in body and "str(source)" in body.split("save_as_mainfile")[0] and "filepath=str(review)" in body
    assert "the source changed during the run" in body and "required shape keys missing" in body and "need exactly one" in body
    assert 'scene["af_review_only"] = KIND' in body
    assert "CONSTANT" in body, "states are held"


def test_the_face_view_never_recentres_on_the_arm_or_xrays_and_never_saves():
    code = VIEW.split('"""', 2)[2]
    assert "LeftLowerArm" not in code and "show_xray = False" in code and "show_bones = False" in code and 'view_perspective = "PERSP"' in code
    assert "save" not in code.lower() and "frame_set(1)" in code and "focus_world" in code


def _spec(sha):
    return {"source_sha256": sha, "writer_iteration": "it1", "body_object": "Beeruz_Body", "eye_objects": {"Left": "LeftEye", "Right": "RightEye"}, "eye_bones": {"Left": "LeftEye", "Right": "RightEye"}}


def _setup(tmp_path, write=True, mutate_source=False, kind_ok=True):
    src = tmp_path / "c.blend"
    src.write_bytes(b"blend-bytes")
    sha = hashlib.sha256(b"blend-bytes").hexdigest()
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(_spec(sha)), encoding="utf-8")
    calls = []

    def run(script, args, **kw):
        calls.append((Path(script).name, kw["stage"]))
        res = Path(args[args.index("--out") + 1])
        if write:
            res.mkdir(parents=True)
            (res / "face-review.blend").write_bytes(b"review")
            (res / "face-review.checkpoint.json").write_text(json.dumps({"kind": fc.KIND if kind_ok else "X", "output": {"sha256": hashlib.sha256(b"review").hexdigest()},
                                                                         "candidate": {"sha256": sha}}), encoding="utf-8")
        if mutate_source:
            Path(args[args.index("--source") + 1]).write_bytes(b"MUTATED")
        return {"stage": kw["stage"], "returncode": 0}

    return src, sp, dict(run=run, require_open=lambda repo, product, expect: {"iteration_id": "it1"}, headroom=lambda: {"free_gib": 40.0}, admit=lambda f: (True, "ok")), calls


def test_checkpoint_helper_verifies_binding_and_never_passes_an_unverified_result(tmp_path):
    src, sp, fakes, calls = _setup(tmp_path)
    assert dev.checkpoint(src, sp, tmp_path / "o1", **fakes) == 0 and calls == [("face_checkpoint.py", "face_checkpoint")]
    launch = json.loads((tmp_path / "o1" / "launch.json").read_text(encoding="utf-8"))
    assert all(launch["verdict"].values()) and launch["review_blend_sha256"] == hashlib.sha256(b"review").hexdigest()
    for i, kw in enumerate((dict(write=False), dict(mutate_source=True), dict(kind_ok=False))):
        d = tmp_path / ("c%d" % i)
        d.mkdir()
        src, sp, fakes, _ = _setup(d, **kw)
        assert dev.checkpoint(src, sp, d / "out", **fakes) == 3, kw


def test_open_face_refuses_a_non_face_checkpoint_and_never_uses_the_elbow_view(tmp_path):
    from tools.af import open_interactive as oi
    blend = tmp_path / "x.blend"
    blend.write_bytes(b"x")
    (tmp_path / "x.checkpoint.json").write_text(json.dumps({"kind": "ARM", "output": {"sha256": hashlib.sha256(b"x").hexdigest()}, "candidate": {"sha256": "a" * 64}, "refusals": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="not a face review checkpoint"):
        dev.open_face(blend, dry_run=True)
    helper = (REPO / "tools" / "af" / "facial_finish_dev.py").read_text(encoding="utf-8")
    body = helper.split("def open_face")[1].split("def main")[0]
    assert "face_interactive_view.py" in helper and "interactive_view.py" not in body.replace("face_interactive_view.py", "") and "WriterLease" in body
    assert oi.REPO == REPO


# ---------------------------------------------------------------- parent provenance (a face_finish candidate may be reviewed; authority is never weakened)

def _chain(tmp_path, **bad):
    """A face_finish run directory: original source, its candidate, authorization.json and candidate.json (write_stage_report shape)."""
    orig = tmp_path / "orig.blend"
    orig.write_bytes(b"original")
    osha = hashlib.sha256(b"original").hexdigest()
    run = tmp_path / "ff"
    (run / "result").mkdir(parents=True)
    cand = run / "result" / "candidate.blend"
    cand.write_bytes(b"corrected")
    csha = hashlib.sha256(b"corrected").hexdigest()
    auth = {"iteration_id": "it1", "source_sha256": bad.get("auth_source", osha), "spec_sha256": bad.get("auth_spec", "s" * 64)}
    if not bad.get("no_auth"):
        (run / "authorization.json").write_text(json.dumps(auth), encoding="utf-8")
    rep = {"stage": bad.get("stage", "face_finish"), "status": bad.get("status", "STAGE_OK"), "output": {"sha256": bad.get("out_sha", csha)}, "source": {"sha256": osha},
           "spec_sha256": "s" * 64, "probe_sha256": "p" * 64, "mode": "material_only", "approval": "NOT_APPROVED: experimental"}
    (run / "result" / "candidate.json").write_text(json.dumps(rep), encoding="utf-8")
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(_spec(csha)), encoding="utf-8")
    return orig, osha, cand, csha, run / "result" / "candidate.json", sp


def _fakes_bound(bound, calls):
    def require_open(repo, product, expect):
        calls.append(expect["source_sha256"])
        if expect["source_sha256"] != bound:
            raise RuntimeError("writer is bound to a different source")
        return {"iteration_id": "it1"}

    def run(script, args, **kw):
        res = Path(args[args.index("--out") + 1])
        res.mkdir(parents=True)
        blend = res / "face-review.blend"
        blend.write_bytes(b"review")
        auth = json.loads(Path(args[args.index("--authorization") + 1]).read_text(encoding="utf-8"))
        (res / "face-review.checkpoint.json").write_text(json.dumps({"kind": fc.KIND, "output": {"sha256": hashlib.sha256(b"review").hexdigest()},
                                                                     "candidate": {"sha256": auth["source_sha256"]}, "parent_provenance": auth.get("parent")}), encoding="utf-8")
        return {"stage": kw["stage"], "returncode": 0}

    return dict(run=run, require_open=require_open, headroom=lambda: {"free_gib": 40.0}, admit=lambda f: (True, "ok"))


def test_a_corrected_candidate_is_reviewable_only_through_its_verified_chain(tmp_path):
    orig, osha, cand, csha, rep, sp = _chain(tmp_path)
    calls = []
    fakes = _fakes_bound(osha, calls)
    with pytest.raises(RuntimeError, match="different source"):
        dev.checkpoint(cand, sp, tmp_path / "o0", **fakes)            # no parent report: the writer is bound to the ORIGINAL, so the child is not allowed directly
    assert not (tmp_path / "o0" / "result").exists()
    assert dev.checkpoint(cand, sp, tmp_path / "o1", parent_report=rep, **fakes) == 0
    assert calls[-1] == osha and calls[-2] == osha, "authority is checked against the ORIGINAL before and after"
    auth = json.loads((tmp_path / "o1" / "authorization.json").read_text(encoding="utf-8"))
    assert auth["source_sha256"] == csha and auth["parent"]["parent_source_sha256"] == osha and auth["parent"]["kind"] == "face_finish_candidate"
    side = json.loads((tmp_path / "o1" / "result" / "face-review.checkpoint.json").read_text(encoding="utf-8"))
    assert side["parent_provenance"]["report_sha256"] == hashlib.sha256(rep.read_bytes()).hexdigest()
    launch = json.loads((tmp_path / "o1" / "launch.json").read_text(encoding="utf-8"))
    assert launch["verdict"]["parent_provenance_recorded"] is True


@pytest.mark.parametrize("bad,match", [({"stage": "arm_chain"}, "not a face_finish"), ({"status": "REFUSED"}, "not a face_finish"), ({"out_sha": "0" * 64}, "output hash"),
                                       ({"no_auth": True}, "producer chain broken"), ({"auth_source": "f" * 64}, "does not bind"), ({"auth_spec": "z" * 64}, "does not bind")])
def test_a_broken_chain_is_refused_before_the_writer_or_blender_is_touched(tmp_path, bad, match):
    orig, osha, cand, csha, rep, sp = _chain(tmp_path, **bad)
    calls = []
    with pytest.raises(ValueError, match=match):
        dev.checkpoint(cand, sp, tmp_path / "o", parent_report=rep, **_fakes_bound(osha, calls))
    assert not calls and not (tmp_path / "o").exists()


def test_the_original_remains_directly_allowed_and_blender_gets_the_repository_on_its_path(tmp_path):
    orig, osha, cand, csha, rep, sp = _chain(tmp_path)
    sp.write_text(json.dumps(_spec(osha)), encoding="utf-8")
    assert dev.checkpoint(orig, sp, tmp_path / "o", **_fakes_bound(osha, [])) == 0
    assert (tmp_path / "o" / "result" / "face-review.checkpoint.json").is_file()
    assert "sys.path.insert(0, str(REPO))" in SRC and SRC.index("sys.path.insert(0, str(REPO))") < SRC.index("from factory.supervisor.lease")


# ---------------------------------------------------------------- review-only socket attribution (diagnostic tints on the review COPY)

def test_attribution_sets_are_distinct_flat_review_colours_for_sockets_and_the_exterior_ring():
    sets = fc.ATTRIBUTION_SETS
    names = [s[0] for s in sets]
    assert len(set(names)) == 4 and all(n.startswith("AF_REVIEW_") for n in names), "review-only names that can never be mistaken for production materials"
    assert len({tuple(s[3]) for s in sets}) == 4
    roles = {(s[1], s[2]) for s in sets}
    assert roles == {("eye_left_positive_x", False), ("eye_right_negative_x", False), ("eye_left_positive_x", True), ("eye_right_negative_x", True)}
    legend = fc.attribution_legend([(sets[0], 240), (sets[1], 270)])
    assert legend[0]["faces"] == 240 and legend[1]["colour_rgb"] == list(sets[1][3]) and "flagged" in legend[0]["what"]


def test_the_producer_recomputes_the_sockets_binds_them_to_the_probe_and_touches_only_the_copy():
    body = SRC.split("def apply_attribution")[1].split("def main")[0]
    for needle in ("probe.components(", "probe.classify(", "roles != probe_doc[\"roles\"]", "face_indices_sha256", "the exact set the probe measured", "probe.boundary_loop(",
                   "foreach_set(\"material_index\"", "bpy.data.materials.new(mat_name)"):
        assert needle in body, needle
    main = SRC.split("def main():")[1]
    assert main.index("attribution probe hash mismatch") < main.index("apply_attribution(bpy") < main.index("save_as_mainfile")
    assert "hide_set(True)" in main and "REVIEW-ONLY DIAGNOSTIC TINTS" in main and '"color_type": "MATERIAL" if legend else "TEXTURE"' in main
    tree = ast.parse(SRC)
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "save_as_mainfile"]) == 1


def test_the_face_view_uses_the_sidecar_colour_type():
    assert 'view.get("color_type", "TEXTURE")' in VIEW


def _attr_spec(tmp_path, sha, probe_sha, probe_source):
    probe = tmp_path / "probe.json"
    probe.write_text(json.dumps({"status": "PROBE_OK", "source": {"sha256": probe_source}}), encoding="utf-8")
    spec = _spec(sha)
    spec["attribution"] = {"probe": str(probe), "probe_sha256": hashlib.sha256(probe.read_bytes()).hexdigest() if probe_sha is None else probe_sha, "rim_ring": True, "hide_eyeballs": False}
    return spec


def test_attribution_needs_the_exact_probe_of_the_writer_bound_original(tmp_path):
    src, sp, fakes, calls = _setup(tmp_path)
    sha = hashlib.sha256(b"blend-bytes").hexdigest()
    sp.write_text(json.dumps(_attr_spec(tmp_path, sha, None, sha)), encoding="utf-8")
    assert dev.checkpoint(src, sp, tmp_path / "ok", **fakes) == 0
    for i, (probe_sha, probe_source, pat) in enumerate([("0" * 64, sha, "probe hash mismatch"), (None, "f" * 64, "PROBE_OK of the writer-bound original")]):
        d = tmp_path / ("bad%d" % i)
        d.mkdir()
        src2, sp2, fakes2, calls2 = _setup(d)
        sp2.write_text(json.dumps(_attr_spec(d, sha, probe_sha, probe_source)), encoding="utf-8")
        with pytest.raises(ValueError, match=pat):
            dev.checkpoint(src2, sp2, d / "o", **fakes2)
        assert not calls2 and not (d / "o").exists()
