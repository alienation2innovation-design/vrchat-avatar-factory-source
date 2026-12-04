from tools.migrate_region_authority import migrate


def test_migration_preserves_old_authority_as_superseded_history():
    old = {"schema": "af-regional-authority/1", "geometry_base": {"sha256": "b" * 64},
           "appearance_scopes": {"candidate04": {"scope": "history"}}}
    project = {"product_id": "lord-z", "regional_authority": old}
    result = migrate(project, region="torso-back-pelvis",
                     candidate_sha256="a" * 64,
                     package_record="contracts/components/lord-z/packages/torso.json")
    assert project["regional_authority"] == old
    assert result["regional_authority"]["approved_regions"]["torso-back-pelvis"]["candidate_sha256"] == "a" * 64
    history = result["superseded_regional_authority"][-1]
    assert history["status"] == "SUPERSEDED_SOURCE_NOT_FOR_ASSEMBLY"
    assert history["record"] == old
    assert history["record"]["appearance_scopes"] == old["appearance_scopes"]


def test_migration_refuses_without_exact_candidate_hash_or_old_authority():
    import pytest
    with pytest.raises(ValueError, match="sha256"):
        migrate({"regional_authority": {}}, region="head", candidate_sha256="short", package_record="x")
    with pytest.raises(ValueError, match="no regional_authority"):
        migrate({}, region="head", candidate_sha256="a" * 64, package_record="x")
