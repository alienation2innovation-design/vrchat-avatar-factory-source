"""A missing PBR map is RECORDED, never substituted.

The whole reason this lane exists is that a hosted provider is being
paid partly for material quality. A board that quietly fills an absent
map with something generated would be showing Gary material quality
nobody delivered — a worse failure than the grey silhouette it
replaced.
"""

from __future__ import annotations

import afgen_textured_support as support

TR = support.TR


def test_the_synthetic_fixture_reports_exactly_what_it_carries(tmp_path):
    TR.build_synthetic_textured_glb(tmp_path / "s.glb")
    inventory = TR.pbr_inventory(tmp_path / "s.glb")
    assert inventory["maps_present"] == ["base_color", "normal"]
    assert set(inventory["maps_absent"]) == {"metallic_roughness",
                                            "occlusion", "emissive"}
    assert inventory["has_any_material"] is True


def test_a_present_map_carries_its_own_bytes_digest(tmp_path):
    TR.build_synthetic_textured_glb(tmp_path / "s.glb")
    material = TR.pbr_inventory(tmp_path / "s.glb")["materials"][0]
    for slot in ("base_color", "normal"):
        entry = material["maps"][slot]
        assert entry["state"] == "PRESENT"
        assert entry["mime_type"] == "image/png"
        assert entry["bytes"] > 0
        assert len(entry["sha256"]) == 64
    assert (material["maps"]["base_color"]["sha256"]
            != material["maps"]["normal"]["sha256"])


def test_nothing_is_ever_marked_substituted(tmp_path):
    TR.build_synthetic_textured_glb(tmp_path / "s.glb")
    inventory = TR.pbr_inventory(tmp_path / "s.glb")
    assert inventory["nothing_substituted"] is True
    for material in inventory["materials"]:
        for entry in material["maps"].values():
            assert entry["substituted"] is False


def test_an_absent_map_says_so_and_offers_nothing_in_its_place(tmp_path):
    TR.build_synthetic_textured_glb(tmp_path / "s.glb")
    material = TR.pbr_inventory(tmp_path / "s.glb")["materials"][0]
    for slot in ("metallic_roughness", "occlusion", "emissive"):
        entry = material["maps"][slot]
        assert entry["state"] == "ABSENT"
        assert "sha256" not in entry
        assert "image_index" not in entry


def test_the_committed_untextured_glb_carries_no_material_at_all():
    """The stand-in head has no material. That is a fact, not a gap to
    fill."""
    inventory = TR.pbr_inventory(support.FIXTURE_GLB)
    assert inventory["has_any_material"] is False
    assert inventory["material_count"] == 0
    assert set(inventory["maps_absent"]) == set(TR.PBR_MAP_SLOTS)
    assert inventory["maps_present"] == []


def test_the_fallback_is_a_stated_value_and_not_a_generated_map():
    fallback = TR.NEUTRAL_PBR_FALLBACK
    assert fallback["is_a_substituted_map"] is False
    assert "base_color" in fallback and "roughness" in fallback
    # A flat colour, not a texture: there is nowhere to put an image.
    assert not any(key.endswith("_texture") for key in fallback)


def test_a_column_with_no_material_records_the_fallback_in_its_panel(
        namespace):
    """The panel SAYS it, not just the JSON.

    The N2 defect was a number that sat in a manifest while the picture
    told a different story, so the words have to be in the pixels' own
    caption lines.
    """
    column = support.untextured_column(namespace)
    lines = support.drawn_lines(
        TR.panel_lines(column, column["shots"][0], flavour="TEXTURED"))
    joined = " ".join(lines)
    assert "NO MATERIAL IN SOURCE" in joined
    assert "RECORDED, NOT SUBSTITUTED" in joined
    assert "NO MAP WAS INVENTED" in joined


def test_a_textured_column_lists_present_and_absent_maps_in_its_panel(
        namespace, synthetic_column):
    lines = support.drawn_lines(
        TR.panel_lines(synthetic_column, synthetic_column["shots"][0],
                       flavour="TEXTURED"))
    joined = " ".join(lines)
    assert "MAPS PRESENT" in joined
    assert "BASE_COLOR" in joined and "NORMAL" in joined
    assert "MAPS ABSENT" in joined
    assert "RECORDED, NOT SUBSTITUTED" in joined
