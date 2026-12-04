"""The vault layout, and the fact that a vendor's name is untrusted input."""

from __future__ import annotations

import pytest

from factory.generation import vault as V
from factory.generation.remote_contract import DownloadItem, RedactedUrl


def _item(name: str, kind: str = "mesh") -> DownloadItem:
    return DownloadItem(name=name, kind=kind,
                        url=RedactedUrl("http://127.0.0.1/x"))


def test_the_layout_is_the_one_in_the_brief(layout):
    assert layout.vault_dir.parts[-3:] == ("generation", "loopback-fixture",
                                           "task-abc")
    assert layout.relative_destination(_item("model.glb")) == "model.glb"
    assert layout.relative_destination(_item("base_color.png", "pbr")) == \
        "textures/base_color.png"
    assert layout.relative_destination(_item("normal.png", "texture")) == \
        "textures/normal.png"
    assert layout.relative_destination(_item("front.png", "thumbnail")) == \
        "thumbnails/front.png"
    assert layout.relative_destination(_item("task.json", "metadata")) == \
        "task.json"


def test_a_mesh_is_renamed_to_the_canonical_stem_keeping_its_format(layout):
    """``model.glb`` is the layout's name for the primary artifact, but
    the SUFFIX comes from the item: a second format lands beside it
    rather than silently overwriting it."""
    assert layout.relative_destination(_item("xyz-123.glb")) == "model.glb"
    assert layout.relative_destination(_item("xyz-123.fbx")) == "model.fbx"


@pytest.mark.parametrize("hostile", [
    "../../escape.glb",
    "..\\..\\escape.glb",
    "sub/dir.glb",
    "sub\\dir.glb",
    "C:evil.glb",
    ".hidden",
    "",
    "x" * 200,
])
def test_a_hostile_artifact_name_is_refused_not_joined(layout, hostile):
    """The name comes from the vendor. Joining it onto a path unchecked
    is how a download writes outside the vault, and it would do so
    through a perfectly ordinary-looking os.replace."""
    with pytest.raises(V.UnsafeArtifactName):
        layout.relative_destination(_item(hostile))


@pytest.mark.parametrize("hostile", ["../etc", "a/b", "", "..",
                                     "with space"])
def test_a_hostile_task_id_is_refused_at_construction(vault_root, hostile):
    with pytest.raises(V.UnsafeArtifactName):
        V.VaultLayout(root=vault_root, provider="p", task_id=hostile)


def test_an_unknown_kind_gets_no_invented_location(layout):
    with pytest.raises(V.VaultRefused) as excinfo:
        layout.relative_destination(_item("thing.bin", "rigged_fbx"))
    assert "refuses to invent a location" in str(excinfo.value)


def test_two_items_landing_on_one_path_are_refused(layout, fetcher):
    items = [_item("a.glb"), _item("b.glb")]      # both become model.glb
    with pytest.raises(V.VaultRefused) as excinfo:
        V.download_all(items, layout, fetcher=fetcher)
    assert "would silently overwrite" in str(excinfo.value)


def test_the_incoming_tree_is_a_sibling_of_the_vault_not_a_child(layout):
    assert V.INCOMING_DIR in layout.incoming_dir.parts
    assert layout.vault_dir not in layout.incoming_dir.parents
    assert layout.incoming_dir not in layout.vault_dir.parents
    # Same root, therefore the same filesystem, therefore a rename.
    assert layout.incoming_dir.parts[:len(layout.root.parts)] == \
        layout.root.parts


def test_completeness_is_the_presence_of_provenance(layout):
    assert layout.is_complete() is False
    layout.vault_dir.mkdir(parents=True)
    (layout.vault_dir / "model.glb").write_bytes(b"x")
    assert layout.is_complete() is False, \
        "artifacts without a record are not a complete vault"
    layout.provenance_path.write_bytes(b"{}")
    assert layout.is_complete() is True


def test_a_bare_string_url_is_refused_by_the_real_fetcher(layout):
    """A signed URL that is a plain str is a credential nothing stops
    from being logged. The transport refuses it at the door."""
    fetch = V.http_fetcher()
    with pytest.raises(V.VaultRefused) as excinfo:
        with fetch("http://127.0.0.1:1/x?sig=abc"):
            pass
    assert "RedactedUrl" in str(excinfo.value)
