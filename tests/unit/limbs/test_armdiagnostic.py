"""The diagnostic-review route is viewer-only, and these tests fail if it ever leaks.

Positive: a receipt says `diagnostic_only`, grants nothing, is immutable.
Negative (the point): every kind of diagnostic artifact x every delivery entry
point is REFUSED, and the refusal is the diagnostic wall's own (the message is
asserted) -- not an accident of some later schema check.
"""
import copy
import hashlib
import json
import re
from pathlib import Path

import pytest

from factory import build as factory_build
from factory.avatar import bridge, certify, humantest
from factory.avatar import cli as avatar_cli
from factory.avatar import manifest as manifest_mod
from factory.limbs import armdiagnostic, armprocess

from test_armprocess import evidence  # noqa: F401  (fixture reused to prove other verbs are untouched)

REPO = Path(__file__).resolve().parents[3]
DELIVERY = ["assemble", "build", "test", "publish-preflight", "publish-upload"]
WALL = "diagnostic review"


@pytest.fixture
def repo(tmp_path):
    """A tiny repo: one review project with one diagnostic variant + its receipt."""
    variant = tmp_path / "builds/_unity/review/Assets/AFReview/Variants/vtest"
    variant.mkdir(parents=True)
    blend = tmp_path / "work/candidate.blend"
    fbx = tmp_path / "work/vtest.fbx"
    blend.parent.mkdir()
    blend.write_bytes(b"blend-bytes")
    fbx.write_bytes(b"fbx-bytes-of-the-diagnostic-export")
    template = tmp_path / "manifests/base.json"
    template.parent.mkdir()
    template.write_text("{}", encoding="utf-8")
    receipt = armdiagnostic.make_receipt(
        name="vtest", blend=blend, fbx=fbx, source="lane", purpose="unit test",
        review_project="builds/_unity/review",
        manifest_template={"path": "manifests/base.json", "sha256": armdiagnostic.sha256_file(template)})
    info = armdiagnostic.write_receipt(variant / "receipt.json", receipt)
    return {"root": tmp_path, "blend": blend, "fbx": fbx, "receipt": variant / "receipt.json",
            "receipt_doc": receipt, "receipt_info": info}


def manifest_for(repo, **patch):
    """An ordinary humanoid manifest (valid apart from the leak under test)."""
    m = {"manifest_version": "0.1.0", "avatar": {"id": "leak-test", "blend_source": "work/candidate.blend"},
         "unity": {"project": "builds/_unity/review", "import_root": "Assets/AvatarFactory/leak-test",
                   "prefab": "Assets/AvatarFactory/leak-test/leak-test.prefab"},
         "source_assets": {"fbx": "work/clean.fbx", "textures": []},
         "rig": {"animation_type": "Humanoid"}, "platforms": ["Windows"]}
    (repo["root"] / "work").mkdir(exist_ok=True)
    (repo["root"] / "work/clean.fbx").write_bytes(b"an ordinary export")
    for key, value in patch.items():
        cur = m
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = value
    return m


# name -> function(repo) -> document that is a diagnostic artifact
LEAKS = {
    "flag-diagnostic_only": lambda r: manifest_for(r, diagnostic_only=True),
    "flag-diagnostic_receipt-nested": lambda r: manifest_for(r, **{"unity.diagnostic_receipt": "x"}),
    "prefab-in-AFReview-tree": lambda r: manifest_for(
        r, **{"unity.prefab": "Assets/AFReview/Variants/vtest/vtest.prefab"}),
    "prefab-in-AFReview-tree-backslashes": lambda r: manifest_for(
        r, **{"unity.import_root": "Assets\\AFReview\\Variants\\vtest"}),
    "fbx-is-the-diagnostic-export": lambda r: manifest_for(r, **{"source_assets.fbx": str(r["fbx"])}),
    "receipt-offered-as-manifest": lambda r: copy.deepcopy(r["receipt_doc"]),
}


def _no_unity(*a, **k):
    raise AssertionError("Unity/runner was reached: the diagnostic wall did not hold")


# ------------------------------------------------------------------ positive

def test_receipt_is_diagnostic_only_and_grants_nothing(repo):
    doc = json.loads(repo["receipt"].read_text(encoding="utf-8"))
    assert doc["schema"] == armdiagnostic.RECEIPT_SCHEMA and doc["diagnostic_only"] is True
    assert "not buildable" in doc["banner"] and "not testable" in doc["banner"] and "not publishable" in doc["banner"]
    assert doc["blend"]["sha256"] == hashlib.sha256(b"blend-bytes").hexdigest()
    assert doc["fbx"]["sha256"] == armdiagnostic.sha256_file(repo["fbx"])
    assert {"assembled", "built", "tested", "approved", "certified", "publishable"} <= set(doc["not"])
    assert doc["grants"].startswith("NOTHING")
    assert not any(k in doc for k in ("verdict", "approval", "visual_approval", "certificate"))
    assert b"\r\n" not in repo["receipt"].read_bytes()


def test_receipt_carries_the_label_it_was_given(repo):
    """Regression: a loop variable named `label` once overwrote the parameter, so every label read 'fbx'."""
    def make(**kw):
        return armdiagnostic.make_receipt(name="okname", blend=repo["blend"], fbx=repo["fbx"], source="s", purpose="p",
                                          review_project="p", manifest_template={"path": "m", "sha256": "0" * 64}, **kw)
    assert make(label="candA")["label"] == "candA"
    assert make()["label"] == "okname"


def test_receipt_is_immutable_and_names_are_validated(repo):
    with pytest.raises(armdiagnostic.DiagnosticError, match="immutable"):
        armdiagnostic.write_receipt(repo["receipt"], repo["receipt_doc"])
    for bad in ("Current", "current", "baseline", "a", "x y", "../up", ""):
        with pytest.raises(armdiagnostic.DiagnosticError):
            armdiagnostic.make_receipt(name=bad, blend=repo["blend"], fbx=repo["fbx"], source="s", purpose="p",
                                       review_project="p", manifest_template={"path": "m", "sha256": "0" * 64})
    with pytest.raises(armdiagnostic.DiagnosticError, match="purpose"):
        armdiagnostic.make_receipt(name="okname", blend=repo["blend"], fbx=repo["fbx"], source="s", purpose=" ",
                                   review_project="p", manifest_template={"path": "m", "sha256": "0" * 64})
    with pytest.raises(armdiagnostic.DiagnosticError, match="diagnostic_only"):
        armdiagnostic.write_receipt(repo["root"] / "x.json", {"schema": armdiagnostic.RECEIPT_SCHEMA})


def test_diagnostic_review_verb_verifies_a_receipt_and_grants_nothing(repo):
    out = armprocess.require_arm_process(repo["root"], manifest_for(repo), verb="diagnostic-review",
                                         diagnostic_receipt=repo["receipt"])
    assert out["status"] == "DIAGNOSTIC_REVIEW_ONLY" and out["diagnostic_only"] is True
    assert "ARM_PROCESS_VERIFIED" not in json.dumps(out)
    assert "approv" in out["scope"].lower()
    with pytest.raises(armdiagnostic.DiagnosticError):
        armprocess.require_arm_process(repo["root"], manifest_for(repo), verb="diagnostic-review",
                                       diagnostic_receipt=repo["root"] / "nope.json")


def test_diagnostic_review_result_is_not_arm_process_evidence(repo):
    """The receipt cannot stand in for `arm_mechanics` on a humanoid manifest."""
    manifest = manifest_for(repo)
    manifest["arm_mechanics"] = {"path": str(repo["receipt"]), "sha256": repo["receipt_info"]["sha256"]}
    with pytest.raises(armprocess.ArmProcessError):
        armprocess.require_arm_process(repo["root"], manifest, verb="assemble")


def test_ordinary_manifest_is_not_flagged(repo):
    assert armdiagnostic.diagnostic_refusal(repo["root"], manifest_for(repo)) is None
    # a real manifest of this repo is not diagnostic either
    real = json.loads((REPO / "manifests/lord-z-arm-v4.json").read_text(encoding="utf-8"))
    assert armdiagnostic.diagnostic_refusal(REPO, real) is None


def test_delivery_verbs_and_bridge_entry_points_are_unchanged():
    assert armprocess.DELIVERY_VERBS == frozenset({"assemble", "build", "test", "publish-preflight", "publish-upload"})
    assert "diagnostic-review" not in armprocess.DELIVERY_VERBS
    assert not any("AFReview" in v or "iagnostic" in v for v in bridge.ENTRY_POINTS.values())
    assert "diagnostic-review" not in bridge.ENTRY_POINTS


# ------------------------------------------------------- other verbs untouched

@pytest.mark.parametrize("verb", DELIVERY + ["inspect", "describe", "motion-probe", "play-probe", "verify", "unknown-verb"])
def test_other_verbs_behave_identically_with_the_wall_disabled(evidence, monkeypatch, verb):  # noqa: F811
    """Byte-for-byte: outcome (value or exception type+message) equals the wall-off outcome."""
    root, manifest, _process = evidence

    def outcome():
        try:
            return ("ok", json.dumps(armprocess.require_arm_process(root, manifest, verb=verb), sort_keys=True, default=str))
        except Exception as exc:  # noqa: BLE001
            return ("err", type(exc).__name__, str(exc))

    with_wall = outcome()
    monkeypatch.setattr(armdiagnostic, "diagnostic_refusal", lambda *a, **k: None)
    assert with_wall == outcome()


def test_broken_and_missing_evidence_still_refuse_the_same_way(tmp_path):
    manifest = {"avatar": {"id": "new-avatar"}, "rig": {"animation_type": "Humanoid"}, "unity": {"project": "unity"}}
    for verb in DELIVERY:
        with pytest.raises(bridge.BridgeError, match="arm mechanics.*missing"):
            bridge.run(tmp_path, manifest, verb=verb)


# ------------------------------------------------------------------ negative

@pytest.mark.parametrize("verb", DELIVERY)
@pytest.mark.parametrize("leak", sorted(LEAKS))
def test_bridge_run_refuses_diagnostic_artifacts(repo, leak, verb):
    doc = LEAKS[leak](repo)
    with pytest.raises(bridge.BridgeError, match=WALL):
        bridge.run(repo["root"], doc, verb=verb, runner=_no_unity)
    assert not (repo["root"] / "builds/_avatar").exists()


@pytest.mark.parametrize("verb", DELIVERY)
@pytest.mark.parametrize("leak", sorted(LEAKS))
def test_require_arm_process_refuses_diagnostic_artifacts_even_when_not_humanoid(repo, leak, verb):
    doc = LEAKS[leak](repo)
    doc.pop("rig", None)
    with pytest.raises(armprocess.ArmProcessError, match=WALL):
        armprocess.require_arm_process(repo["root"], doc, verb=verb)


@pytest.mark.parametrize("leak", sorted(LEAKS))
def test_manifest_load_refuses_diagnostic_artifacts(repo, leak):
    """Every af-avatar command (build, test, human-test, certify-release, publish) loads here."""
    path = repo["root"] / "manifests/leak-test.json"
    path.write_text(json.dumps(LEAKS[leak](repo)), encoding="utf-8")
    with pytest.raises(manifest_mod.ManifestError, match=WALL) as info:
        manifest_mod.load(path, repo["root"])
    assert any("diagnostic review artifact" in p for p in info.value.problems)


def test_manifest_file_inside_the_review_tree_is_refused(repo):
    path = repo["receipt"].parent / "diagnostic-manifest.json"
    path.write_text(json.dumps(manifest_for(repo)), encoding="utf-8")
    with pytest.raises(manifest_mod.ManifestError, match=WALL):
        manifest_mod.load(path, repo["root"])


CLI_ARGS = {
    "assemble": [], "build": [], "test": [], "inspect": [],
    "human-test": ["--platform", "Windows", "--environment", "LOCAL_BUILD_TEST"],
    "certify-release": [], "publish": ["--private"], "certify-motion": [], "check-manifest": [],
}


@pytest.mark.parametrize("command", sorted(CLI_ARGS))
@pytest.mark.parametrize("leak", ["flag-diagnostic_only", "prefab-in-AFReview-tree", "fbx-is-the-diagnostic-export"])
def test_af_avatar_cli_refuses_diagnostic_manifests(repo, capsys, monkeypatch, leak, command):
    monkeypatch.setattr(bridge, "run", _no_unity)
    (repo["root"] / "manifests/leak-test.json").write_text(json.dumps(LEAKS[leak](repo)), encoding="utf-8")
    rc = avatar_cli.main(["--repo-root", str(repo["root"]), command, "leak-test", *CLI_ARGS[command]])
    out = capsys.readouterr().out
    assert rc == 1
    assert "INVALID_MANIFEST" in out and "diagnostic review artifact" in out


@pytest.mark.parametrize("leak", sorted(LEAKS))
def test_human_test_gate_refuses_diagnostic_artifacts(repo, leak):
    with pytest.raises(humantest.HumanTestError, match=WALL):
        humantest.certify(repo["root"], LEAKS[leak](repo), "Windows", "LOCAL_BUILD_TEST", "motion")


@pytest.mark.parametrize("leak", sorted(LEAKS))
def test_certify_release_refuses_diagnostic_artifacts(repo, leak):
    with pytest.raises(armdiagnostic.DiagnosticLeak, match=WALL):
        certify.certify_release(repo["root"], LEAKS[leak](repo))


@pytest.mark.parametrize("leak", ["flag-diagnostic_only", "prefab-in-AFReview-tree", "receipt-offered-as-manifest"])
def test_factory_build_refuses_diagnostic_specs(repo, leak, tmp_path):
    spec = tmp_path / "spec.json"
    doc = LEAKS[leak](repo)
    spec.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(factory_build.BuildRefused) as info:
        factory_build.run_build(spec, runner=_no_unity, locate=_no_unity, builds_root=tmp_path / "b")
    assert "diagnostic review artifact" in json.dumps(info.value.args, default=str)
    assert not (tmp_path / "b").exists()


def test_identical_fbx_bytes_are_refused_but_the_blend_is_not(repo):
    """The FBX is the leak key; the candidate BLEND is governed by its own approval, not by this wall."""
    assert armdiagnostic.diagnostic_refusal(repo["root"], manifest_for(repo, **{"source_assets.fbx": str(repo["fbx"])}))
    assert armdiagnostic.diagnostic_refusal(repo["root"], manifest_for(repo, **{"avatar.blend_source": str(repo["blend"])})) is None


# --------------------------------------------- the Unity side cannot reach a build

def test_no_bridge_source_knows_the_review_tree():
    for cs in (REPO / "unity/bridge").glob("*.cs"):
        text = cs.read_text(encoding="utf-8", errors="replace")
        assert "AFReview" not in text and "diagnostic-review" not in text, cs.name


def test_bridge_sync_never_carries_the_review_tree():
    names = {p.name for p in (REPO / "unity/bridge").iterdir()}
    assert not any("review" in n.lower() for n in names)
    assert bridge.BRIDGE_TARGET == Path("Assets/AvatarFactory/Editor")


def test_the_diagnostic_importer_writes_only_inside_the_variants_folder():
    """Static wall on the importer: every path it writes is derived from VariantRoot(name) and nothing else."""
    src = (REPO / "unity/review/AFReview/Editor/AFReviewDiagnostic.cs").read_text(encoding="utf-8")
    assert 'public const string VariantsRoot = "Assets/AFReview/Variants"' in src
    # the ONLY write-shaped calls, and what each path variable is derived from
    calls = re.findall(r"(?:CreateAsset|SaveAsPrefabAsset|WriteAllText|CreateDirectory|File\.Delete|File\.Move|File\.Copy|Directory\.Delete|DeleteAsset)\s*\(([^;]*)\)", src)
    assert calls, "expected write calls"
    for call in calls:
        # the material-override asset is the only other write: named from a validated plain stem inside <variant>/Materials
        assert re.match(r'\s*(root,\s*prefabPath|resultPath|mat,\s*path|Path\.Combine\(Full\(vroot\), "material-overrides-result\.json"\),)(,|\s|$)', call), "unexpected write target: " + call
    assert 'var vroot = VariantRoot(name); var folder = vroot + "/Materials";' in src
    assert 'var path = folder + "/" + spec.name + ".mat";' in src
    assert '"^[A-Za-z0-9_-]+$"' in src and "material override name is not a plain file stem" in src
    assert re.search(r'var prefabPath = VariantRoot\(name\) \+ "/" \+ name \+ "\.prefab";', src)
    assert re.search(r'var dirPath = Full\(VariantRoot\(name\)\);\s*var resultPath = Path\.Combine\(dirPath, "import-result\.json"\);', src)
    # the manifest copy is refused unless every write inside BuildHumanoid (the avatar asset) lands in the variant folder
    assert '(string)Field(unityBlock, "import_root") != VariantRoot(name)' in src and "REFUSED" in src
    assert '(string)Field(avatarBlock, "id") != name' in src
    # and it never reaches the pipeline's verbs or global settings
    code = " ".join(line.split("//")[0] for line in src.splitlines())   # comments may NAME the verbs it never calls
    for forbidden in ("Assemble", "\"Build\"", "PublishUpload", "PublishPreflight", "BuildPipeline", "PlayerSettings", "EditorBuildSettings",
                      "Assets/AvatarFactory", "VRCAvatarDescriptor", "PipelineManager", "EditorSceneManager"):
        assert forbidden not in code, forbidden
    # only the humanoid pieces of Bridge are reflected
    assert set(re.findall(r'GetMethod\("(\w+)"', src)) == {"PrepareImport", "ApplyRenames", "BuildHumanoid"}


def test_add_variant_refuses_immutable_and_reserved_targets():
    tool = REPO / "tools/af/unity_review/add_variant.py"
    text = tool.read_text(encoding="utf-8")
    assert "armdiagnostic" in text and "diagnostic-review" in text
    assert "manifests/lord-z-arm-v4.json" in text          # read-only template
    for forbidden in ("shutil.move", "os.remove(", "unlink(", ".rename("):
        assert forbidden not in text, forbidden


# ------------------------------------------------ variants that share FBX bytes / carry a Gesture layer

def _shared_receipt(repo, **kw):
    """A second variant whose FBX bytes ARE a factory manifest's source FBX (only its gesture layer differs)."""
    variant = repo["root"] / "builds/_unity/review/Assets/AFReview/Variants/vgest"
    variant.mkdir(parents=True)
    (repo["root"] / "work").mkdir(exist_ok=True)
    clean = repo["root"] / "work/clean.fbx"
    clean.write_bytes(b"an ordinary export")
    # the factory manifest the variant claims to share its FBX with must REALLY exist and hash to the same bytes:
    # the wall re-verifies the claim, it does not believe the receipt
    (repo["root"] / "manifests").mkdir(exist_ok=True)
    (repo["root"] / "manifests/real.json").write_text(
        json.dumps({"avatar": {"id": "real"}, "source_assets": {"fbx": "work/clean.fbx"}}), encoding="utf-8")
    receipt = armdiagnostic.make_receipt(
        name="vgest", blend=repo["blend"], fbx=clean, source="lane", purpose="unit test", review_project="builds/_unity/review",
        manifest_template={"path": "manifests/base.json", "sha256": "0" * 64}, shared_fbx_with=["real.json"],
        gesture_layer={"controller_asset": "Assets/AFReview/Variants/vgest/Gesture/x.controller", "controller": {"path": "x", "sha256": "1" * 64}}, **kw)
    armdiagnostic.write_receipt(variant / "receipt.json", receipt)
    return receipt


def test_a_variant_sharing_fbx_bytes_does_not_block_the_real_manifest_but_is_itself_still_refused(repo):
    receipt = _shared_receipt(repo)
    assert receipt["shared_fbx_with"] == ["real.json"] and receipt["gesture_layer"]["controller_asset"].endswith("x.controller")
    real = manifest_for(repo)                                   # source FBX = work/clean.fbx = the shared bytes
    assert armdiagnostic.diagnostic_refusal(repo["root"], real) is None
    # ... while the variant's own artifacts are refused by the path/flag rules at every gate
    for doc in (manifest_for(repo, **{"unity.prefab": "Assets/AFReview/Variants/vgest/vgest.prefab"}),
                manifest_for(repo, diagnostic_only=True),
                manifest_for(repo, **{"unity.import_root": "Assets/AFReview/Variants/vgest/Gesture"})):
        with pytest.raises(bridge.BridgeError, match=WALL):
            bridge.run(repo["root"], doc, verb="assemble", runner=_no_unity)
        with pytest.raises(humantest.HumanTestError, match=WALL):
            humantest.certify(repo["root"], doc, "Windows", "LOCAL_BUILD_TEST", "motion")
        with pytest.raises(armdiagnostic.DiagnosticLeak, match=WALL):
            certify.certify_release(repo["root"], doc)


def test_the_unshared_variant_receipt_still_blocks_its_fbx_bytes(repo):
    assert armdiagnostic.load_receipts(repo["root"])[0].get("shared_fbx_with") == []
    assert armdiagnostic.diagnostic_refusal(repo["root"], manifest_for(repo, **{"source_assets.fbx": str(repo["fbx"])}))


def test_add_variant_records_gesture_layer_and_refuses_a_pointless_shared_fbx():
    text = (REPO / "tools/af/unity_review/add_variant.py").read_text(encoding="utf-8")
    for needle in ("--gesture-controller", "--gesture-clips", "shared_fbx_with=shared", "gesture_layer=gesture", '"gesture_layer"):', "changes nothing else"):
        assert needle in text, needle


# ---- the wall re-verifies a shared-FBX claim (a hand-edited receipt must not stand the FBX rule down) ----------

def _forge(repo, **edit):
    """Write the shared receipt, then edit the receipt file the way a hand edit would."""
    _shared_receipt(repo)
    path = repo["root"] / "builds/_unity/review/Assets/AFReview/Variants/vgest/receipt.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc.update(edit)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return doc


def test_the_shared_claim_stands_down_the_rule_only_when_it_verifies(repo):
    _shared_receipt(repo)
    assert armdiagnostic.diagnostic_refusal(repo["root"], manifest_for(repo)) is None


@pytest.mark.parametrize("edit", [
    {"shared_fbx_with": ["no-such-manifest.json"]},                       # names a manifest that does not exist
    {"shared_fbx_with": ["../outside.json"]},                             # outside manifests/
    {"shared_fbx_with": []},                                              # nothing claimed
    {"shared_fbx_with": [""]},                                            # empty entry
    {"shared_fbx_with": ["real.json"], "gesture_layer": None, "human_limits_override": None},   # mesh-only variants never qualify
])
def test_a_forged_or_hollow_shared_claim_does_not_stand_the_fbx_rule_down(repo, edit):
    _forge(repo, **edit)
    assert armdiagnostic.diagnostic_refusal(repo["root"], manifest_for(repo)), edit


def test_a_shared_claim_whose_manifest_hashes_differently_is_not_verified(repo):
    _shared_receipt(repo)
    (repo["root"] / "work/other.fbx").write_bytes(b"different bytes")
    (repo["root"] / "manifests/real.json").write_text(
        json.dumps({"avatar": {"id": "real"}, "source_assets": {"fbx": "work/other.fbx"}}), encoding="utf-8")
    assert armdiagnostic.diagnostic_refusal(repo["root"], manifest_for(repo))


def test_normal_map_fix_touches_only_the_variants_own_texture_copies():
    src = (REPO / "unity/review/AFReview/Editor/AFReviewDiagnostic.cs").read_text(encoding="utf-8")
    assert 'var texPath = VariantRoot(name) + "/" + Path.GetFileName(tn);' in src
    # two importer writes exist: the normal-map fix and the material-override texture settings; the second is confined
    # to textures inside a variant folder (a texture of the assembled candidate is never touched)
    assert src.count("SaveAndReimport()") == 2 and src.count("ti.SaveAndReimport()") == 2
    assert 'if (!apath.StartsWith(VariantsRoot + "/", StringComparison.Ordinal)) return;' in src
    assert 'var path = vroot + "/" + Path.GetFileName(file);' in src
    assert "normal_map_textures" in (REPO / "factory/limbs/armdiagnostic.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("textures,refused", [(["Assets/x/normal.png"], False), ([], True)])
def test_a_normal_map_only_variant_qualifies_for_the_shared_claim_and_an_empty_list_does_not(repo, textures, refused):
    """A variant whose diagnostic content is only normal-map import changes shares the approved FBX bytes and must
    not make the real manifest unassemblable; an empty normal-map list is not diagnostic content."""
    _forge(repo, gesture_layer=None, human_limits_override=None, normal_map_textures=textures)
    assert bool(armdiagnostic.diagnostic_refusal(repo["root"], manifest_for(repo))) is refused


def test_no_real_lineage_manifest_is_refused_by_the_wall_because_of_a_review_variant():
    """Live-tree guard: every committed lineage manifest of the arm-v4 family must pass the wall while the review
    project holds its variants (a wall that refuses the real candidate would silently break assemble/human-test)."""
    import glob
    root = REPO
    for path in sorted(glob.glob(str(root / "manifests" / "lord-z-arm-v4*.json"))):
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        assert armdiagnostic.diagnostic_refusal(root, doc) is None, Path(path).name
