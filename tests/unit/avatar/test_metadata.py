"""Production metadata, styles, identity and thumbnail content.

Each of these pins something a live run actually got wrong.
"""
import json
from pathlib import Path

import cshelpers

REPO = Path(__file__).resolve().parents[3]
BRIDGE = REPO / "unity" / "bridge"
MANIFEST = REPO / "manifests" / "lord-zyvrax.json"


def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


# --- product identity ------------------------------------------------

def test_the_shipped_manifest_carries_no_drug_references():
    """Explicitly out of scope for this product identity."""
    text = MANIFEST.read_text(encoding="utf-8").lower()
    for forbidden in ("cannabis", "weed", "420", "marijuana",
                      "stoner", "blunt", "kush"):
        assert forbidden not in text, forbidden


def test_the_production_metadata_is_present():
    m = manifest()
    publish = m["publish"]
    assert m["avatar"]["name"] == "Lord Zyvrax"
    assert publish["release_status"] == "private"
    # 10 descriptive tags plus the content warning, which the SDK
    # transmits AS a tag rather than as a separate field.
    assert len(publish["tags"]) == 11
    assert publish["content_warnings"] == ["content_adult"]
    assert "content_adult" in publish["tags"], (
        "a declared warning that is not in tags never reaches VRChat")
    assert publish["styles"]["primary"] == "Sci-Fi"
    assert publish["styles"]["secondary"] == "Fantasy"
    assert "Barrios A2I Avatar Factory" in publish["acknowledgement"]


def test_the_description_is_the_approved_text():
    publish = manifest()["publish"]
    assert publish["description"].startswith(
        "Lord Zyvrax - an original cosmic feline deity")
    assert publish["description"].endswith(
        "Created by Barrios A2I Avatar Factory.")


# --- styles ----------------------------------------------------------

def test_styles_resolve_to_ids_and_are_never_guessed():
    """Measured: the API expects a style ID or no style keys."""
    publish = cshelpers.code_only(BRIDGE / "Publish.cs")
    assert "VRCApi.GetAvatarStyles()" in publish
    assert "will not invent one" in publish

    upload = cshelpers.code_only(BRIDGE / "Upload.cs")
    assert "_resolvedPrimaryStyle" in upload
    assert "avatar.Styles = new VRCAvatar.AvatarStyles" in upload


def test_the_style_list_is_never_blocked_on():
    """`task.Wait()` on an editor-loop Task deadlocked Unity once."""
    publish = cshelpers.code_only(BRIDGE / "Publish.cs")
    assert "ContinueWith" in publish
    assert "task.Wait(" not in publish


# --- identity --------------------------------------------------------

def test_a_blueprint_id_is_verified_against_vrchat():
    """`BuildAndTest` self-assigns one, so its presence proves
    nothing about whether the avatar exists."""
    code = cshelpers.code_only(BRIDGE / "Publish.cs")
    assert "exists_on_vrchat" in code
    assert "AMBIGUOUS IDENTITY" in code
    assert "owned_by_current_user" in code


def test_an_avatar_owned_by_someone_else_is_refused():
    code = cshelpers.code_only(BRIDGE / "Publish.cs")
    assert "OwnershipException" in code


def test_a_real_avatar_id_is_never_cleared():
    """Clearing a live id would orphan a published avatar."""
    code = cshelpers.code_only(BRIDGE / "Identity.cs")
    assert "if (_identityExists)" in code
    assert "would orphan a" in code


def test_identity_reset_refuses_when_unauthenticated():
    code = cshelpers.code_only(BRIDGE / "Identity.cs")
    assert "An unverified id is never" in code


# --- content warnings ------------------------------------------------

def test_content_warnings_are_the_sdk_s_own_tags():
    code = cshelpers.code_only(BRIDGE / "Publish.cs")
    for tag in ("content_sex", "content_adult", "content_violence",
                "content_gore", "content_horror"):
        assert tag in code, tag


def test_an_undeclared_content_warning_tag_is_refused():
    code = cshelpers.code_only(BRIDGE / "Publish.cs")
    assert "CONTENT WARNING" in code
    assert "content_warnings_declared" in code


# --- the thumbnail ---------------------------------------------------

def test_a_blank_thumbnail_is_refused():
    """A perfectly valid sha256 once described a flat grey
    rectangle: `-nographics` renders nothing at all."""
    code = cshelpers.code_only(BRIDGE / "Thumbnail.cs")
    assert "distinct_colours" in code
    assert "produced a blank image" in code
    assert "luma" in code.lower()


def test_rendering_verbs_get_a_graphics_device():
    from factory.avatar import bridge as bridge_mod

    assert "publish-preflight" in bridge_mod.NEEDS_GRAPHICS
    argv = bridge_mod.argv(
        "u.exe", REPO, "E", report_path=REPO / "r.json",
        log_path=REPO / "u.log", needs_graphics=True)
    assert "-batchmode" in argv
    assert "-nographics" not in argv


def test_non_rendering_verbs_stay_fully_headless():
    from factory.avatar import bridge as bridge_mod

    argv = bridge_mod.argv(
        "u.exe", REPO, "E", report_path=REPO / "r.json",
        log_path=REPO / "u.log", needs_graphics=False)
    assert "-nographics" in argv


def test_the_thumbnail_frames_the_head_from_the_rig():
    code = cshelpers.code_only(BRIDGE / "Thumbnail.cs")
    assert "HumanBodyBones.Head" in code
    assert "root.transform.forward" in code


def test_the_adult_warning_is_declared_and_transmitted():
    """The avatar visibly contains cannabis imagery, so VRChat's
    Adult Language and Themes warning applies.

    It must be in BOTH places: `content_warnings` is the declaration
    the bridge validates against, and `tags` is what actually reaches
    VRChat.
    """
    publish = manifest()["publish"]
    assert "content_adult" in publish["content_warnings"]
    assert "content_adult" in publish["tags"]


def test_the_warning_label_is_vrchats_own_wording():
    """Taken from ContentWarningsField.cs, not paraphrased."""
    code = cshelpers.code_only(BRIDGE / "Publish.cs")
    assert "Adult Language and Themes" in code
    assert "Sexually Suggestive" in code


def test_the_descriptive_tags_are_unchanged():
    """Only the warning was added; nothing else moved."""
    tags = manifest()["publish"]["tags"]
    assert tags[:10] == ["alien", "feline", "cosmic", "sci-fi",
                         "fantasy", "purple", "neon", "original",
                         "expressive", "humanoid"]


# --- VRChat's ownership agreement ------------------------------------

def test_the_agreement_text_is_vrchats_own_and_not_ours():
    """`VRCCopyrightAgreement.AgreementText` is public. The factory
    quotes it and writes no legal wording of its own."""
    code = cshelpers.code_only(BRIDGE / "Publish.cs")
    assert "VRCCopyrightAgreement.AgreementText" in code
    # No hand-written certification language anywhere in the bridge.
    for name in ("Publish.cs", "Upload.cs", "Identity.cs"):
        text = cshelpers.code_only(BRIDGE / name)
        assert "I certify that" not in text, name


def test_the_factory_never_records_the_agreement_itself():
    """`HasAgreement` and `Agree` are internal to the SDK, and a
    certification of ownership is a person's to give."""
    for name in ("Publish.cs", "Upload.cs"):
        code = cshelpers.code_only(BRIDGE / name)
        # The CALL, not the prefix: AgreementText starts with the
        # same letters and is exactly what we DO want to read.
        assert "VRCCopyrightAgreement.Agree(" not in code, name
        assert "HasAgreement" not in code, name
        assert "CopyrightAgreement.ContentList" not in code, name


def test_the_upload_is_visible_by_default():
    """Measured: a headless upload is refused by VRChat with
    OwnershipException, because the agreement is a dialog."""
    source = (Path(__file__).resolve().parents[3] / "factory"
              / "avatar" / "cli.py").read_text(encoding="utf-8")
    assert "batch=args.headless_upload" in source
    assert "--headless-upload" in source
    assert "OwnershipException" in source


def test_the_factory_rights_gate_is_not_vrchats_agreement():
    """Two different things, and conflating them would let the
    operator think they had certified something they had not."""
    from factory.avatar import publish as publish_mod

    gate = publish_mod.Gate(
        publish_mod.GATE_RIGHTS, "", "")
    assert gate.name == "RIGHTS_CONFIRMATION"
    source = (Path(__file__).resolve().parents[3] / "factory"
              / "avatar" / "publish.py").read_text(encoding="utf-8")
    assert "VRChat presents its own agreement" in source


# --- the rename -------------------------------------------------------

def test_nothing_transmitted_still_says_beeruz():
    """The old name must not reach VRChat by any transmitted field."""
    m = manifest()
    publish = m["publish"]
    transmitted = [
        m["avatar"]["name"],
        publish["description"],
        publish.get("release_status", ""),
    ] + list(publish["tags"])
    for value in transmitted:
        assert "beeruz" not in str(value).lower(), value


def test_the_lore_title_is_recorded_but_not_transmitted():
    """SDK 3.10.4 has no title field, so inventing a place to put it
    would be inventing an SDK field."""
    m = manifest()
    assert m["avatar"]["title"] == "Lord of the Violet Void"

    publish = m["publish"]
    # It is deliberately absent from everything that goes to VRChat.
    assert "Violet Void" not in publish["description"]
    assert all("violet void" not in t.lower()
               for t in publish["tags"])


def test_the_slug_carries_the_new_identity():
    """The migration renamed the slug, not just the display name, so
    nothing an operator types or reads still says the old one."""
    m = manifest()
    assert m["avatar"]["id"] == "lord-zyvrax"
    assert MANIFEST.name == "lord-zyvrax.json"
    assert "lord-zyvrax" in m["unity"]["scene"]
    assert "lord-zyvrax" in m["unity"]["prefab"]


def test_the_rename_is_recorded_in_the_lineage():
    """The brief keeps its historical filename on purpose: frozen
    provenance records name `briefs/lord-beeruz.md` as the
    GATE-LB-TOPO approval record and the originality-boundary
    document. Renaming the file would make those records cite a path
    that does not exist. The rename is recorded INSIDE it instead."""
    brief = (REPO / "briefs" / "lord-beeruz.md").read_text(
        encoding="utf-8")
    assert "RENAMED: Lord Beeruz -> Lord Zyvrax" in brief
    assert "Lord of the Violet Void" in brief
