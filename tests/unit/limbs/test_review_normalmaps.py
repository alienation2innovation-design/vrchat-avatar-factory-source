"""Normal-map correction propagation: EVERY diagnostic variant gets _BumpMap -> NormalMap / sRGB off by default (commit b0867b0b:
a bump texture imported as Default/sRGB shatters the lit surface), so Lit views of different variants are comparable."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
DIAG = REPO / "unity/review/AFReview/Editor/AFReviewDiagnostic.cs"
LIVE = REPO / "builds/_unity/lord-z-replay-r1/Assets/AFReview/Variants"


def meta_fields(meta):
    text = meta.read_text(encoding="utf-8")
    t = re.search(r"^\s*textureType:\s*(\d+)", text, re.M)
    s = re.search(r"^\s*sRGBTexture:\s*(\d+)", text, re.M)
    return (int(t.group(1)) if t else None, int(s.group(1)) if s else None)


# ---------------------------------------------------------------- (a) propagation over the live variants (skipped only when the project is absent)

def variants():
    return sorted(d for d in LIVE.iterdir() if d.is_dir() and (d / "import-result.json").is_file()) if LIVE.is_dir() else []


@pytest.mark.skipif(not LIVE.is_dir(), reason="no live review project (untracked, machine-local)")
def test_every_variant_bump_texture_is_a_normal_map_with_srgb_off():
    bad, seen = [], 0
    for d in variants():
        res = json.loads((d / "import-result.json").read_text(encoding="utf-8"))
        rec = json.loads((d / "receipt.json").read_text(encoding="utf-8"))
        if not res.get("ok") or rec.get("normal_map_policy") == "as-imported":
            continue
        listed = res.get("normal_map_textures") or []
        if not listed:
            bad.append("%s: import-result.json records no corrected bump texture (correction never ran for this variant)" % d.name)
        for asset in listed:
            t, s = meta_fields(REPO / "builds/_unity/lord-z-replay-r1" / (asset + ".meta"))
            seen += 1
            if (t, s) != (1, 0):
                bad.append("%s: %s textureType=%s sRGB=%s" % (d.name, asset, t, s))
    assert not bad, "\n".join(bad)
    assert seen >= len(variants())


@pytest.mark.skipif(not LIVE.is_dir(), reason="no live review project (untracked, machine-local)")
def test_a_texture_bound_as_bump_anywhere_is_corrected_in_every_variant_that_holds_a_copy():
    """Not just the variants that say they ran the importer: a file name that is a bump map in ANY variant must be a NormalMap wherever it appears."""
    bump_names = set()
    for d in variants():
        res = json.loads((d / "import-result.json").read_text(encoding="utf-8"))
        bump_names |= {Path(a).name for a in (res.get("normal_map_textures") or [])}
    assert bump_names, "no variant recorded a corrected bump texture"
    bad = []
    for d in variants():
        rec = json.loads((d / "receipt.json").read_text(encoding="utf-8"))
        if rec.get("normal_map_policy") == "as-imported":
            continue
        for name in bump_names:
            if (d / name).is_file():
                t, s = meta_fields(d / (name + ".meta"))
                if (t, s) != (1, 0):
                    bad.append("%s/%s textureType=%s sRGB=%s" % (d.name, name, t, s))
    assert not bad, "\n".join(bad)


@pytest.mark.skipif(not LIVE.is_dir(), reason="no live review project (untracked, machine-local)")
def test_the_assembled_candidates_own_textures_were_not_touched_by_the_correction():
    """`current` stays the historical as-imported reference: its bump textures are NOT normal maps."""
    base = REPO / "builds/_unity/lord-z-replay-r1/Assets/AvatarFactory/lord-z-arm-v4/beeruz_normal.png.meta"
    if not base.is_file():
        pytest.skip("assembled candidate not present")
    assert meta_fields(base) == (0, 1)


# ---------------------------------------------------------------- (b) static: the importer applies it to every variant path, opt-out explicit + recorded

def test_importer_runs_the_correction_on_every_variant_path():
    src = DIAG.read_text(encoding="utf-8")
    assert "CorrectNormalMaps(name, fbxAsset, receipt, res);" in src                      # ImportOne: every new variant
    assert "CorrectNormalMaps(name, res.fbx_asset, receipt, res);" in src                 # FixNormalMapsAll: every existing variant
    body = src[src.index("static void CorrectNormalMaps"):src.index("// Re-applies the correction to every EXISTING variant")]
    assert 'string.IsNullOrEmpty(receipt.normal_map_policy) ? "default" : receipt.normal_map_policy' in body       # default when nothing is said
    assert 'pn == "_BumpMap"' in body and "NormalMap" in src and "sRGBTexture = false" in src
    assert "p.StartsWith(vroot, StringComparison.Ordinal)" in body                          # confinement to THIS variant's folder
    assert "also bound to a non-normal slot" in body and "Debug.LogWarning" in body         # skipped WITH a warning
    assert "res.normal_map_textures = done.ToArray(); res.normal_map_skipped = skipped.ToArray();" in body        # recorded


def test_opt_out_is_explicit_and_recorded():
    src = DIAG.read_text(encoding="utf-8")
    body = src[src.index("static void CorrectNormalMaps"):src.index("// Re-applies the correction")]
    assert 'if (policy == "as-imported")' in body and "res.normal_map_policy = policy;" in body
    assert "unknown normal_map_policy" in body                                              # anything else is refused, not guessed
    assert body.index("res.normal_map_policy = policy;") < body.index('policy == "as-imported"')                   # recorded before it can return
    rig = (REPO / "unity/review/AFReview/Runtime/AFReviewRig.cs").read_text(encoding="utf-8")
    assert "normal_map_policy" in rig and "normal_map_skipped" in rig


def test_importer_changes_importers_only_inside_the_variant_folder():
    src = DIAG.read_text(encoding="utf-8")
    assert src.count("ti.SaveAndReimport()") == 2
    assert "static bool SetNormal(string texPath)" in src and "SetNormal(p); done.Add(p);" in src
    # SetNormal is only reached after the StartsWith(vroot) confinement check
    body = src[src.index("static void CorrectNormalMaps"):src.index("// Re-applies the correction")]
    assert body.index("p.StartsWith(vroot") < body.index("SetNormal(p)")


# ---------------------------------------------------------------- (c) add_variant: a variant created WITHOUT flags still gets the correction

def load_add_variant():
    sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location("add_variant_under_test", REPO / "tools/af/unity_review/add_variant.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def av(tmp_path, monkeypatch):
    m = load_add_variant()
    proj = tmp_path / "proj"
    (proj / "Assets").mkdir(parents=True)
    monkeypatch.setattr(m, "PROJECT", proj)
    from factory.avatar import editor_lock

    class Busy:
        may_launch = False

    monkeypatch.setattr(editor_lock, "observe", lambda *a, **k: Busy())     # an editor holds the project: add_variant only writes files and waits
    blend = tmp_path / "c.blend"
    blend.write_bytes(b"blend")
    fbx = tmp_path / "v.fbx"
    fbx.write_bytes(b"fbx-bytes-unique-to-this-test")
    fbm = tmp_path / "v.fbm"
    fbm.mkdir()
    (fbm / "beeruz_normal.png").write_bytes(b"png")
    (fbm / "beeruz_basecolor.png").write_bytes(b"png2")
    return m, proj, blend, fbx


def receipt_of(proj, name):
    return json.loads((proj / "Assets/AFReview/Variants" / name / "receipt.json").read_text(encoding="utf-8"))


def test_a_variant_created_without_flags_gets_the_default_correction(av):
    m, proj, blend, fbx = av
    rc = m.main(["--name", "plain", "--blend", str(blend), "--fbx", str(fbx), "--timeout", "1"])
    assert rc == 2                                                        # PENDING: no editor to import it here, the files are written
    r = receipt_of(proj, "plain")
    assert r["normal_map_policy"] == "default" and r["normal_map_reason"] is None
    assert r["normal_map_textures"] == ["beeruz_normal.png"]              # the texture named "normal" is listed before Unity even runs
    assert (proj / "Assets/AFReview/Variants/plain/request.json").is_file()


def test_opt_out_needs_a_reason_and_is_recorded(av):
    m, proj, blend, fbx = av
    m.main(["--name", "asis", "--blend", str(blend), "--fbx", str(fbx), "--as-imported", "reference as imported", "--timeout", "1"])
    r = receipt_of(proj, "asis")
    assert r["normal_map_policy"] == "as-imported" and r["normal_map_reason"] == "reference as imported" and r["normal_map_textures"] == []


def test_receipt_refuses_an_unknown_policy_and_an_unexplained_opt_out(tmp_path):
    from factory.limbs import armdiagnostic
    blend = tmp_path / "b"
    fbx = tmp_path / "f"
    blend.write_bytes(b"1")
    fbx.write_bytes(b"2")
    kw = dict(name="okname", blend=blend, fbx=fbx, source="s", purpose="p", review_project="p", manifest_template={"path": "m", "sha256": "0" * 64})
    with pytest.raises(armdiagnostic.DiagnosticError, match="normal_map_policy"):
        armdiagnostic.make_receipt(normal_map_policy="whatever", **kw)
    with pytest.raises(armdiagnostic.DiagnosticError, match="must record why"):
        armdiagnostic.make_receipt(normal_map_policy="as-imported", **kw)
    assert armdiagnostic.make_receipt(**kw)["normal_map_policy"] == "default"
