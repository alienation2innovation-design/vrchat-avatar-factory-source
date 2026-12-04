"""Finding one avatar must not silently choose another or start an editor."""
import json

import pytest

from factory.avatar import cli, project


def make_project(root, pid, aliases):
    p = root / "avatar-projects" / pid / "PROJECT.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"schema": project.SCHEMA, "product_id": pid,
        "display_name": pid.title(), "aliases": aliases, "sources": [],
        "writers": {}}), encoding="utf-8")
    return p


def test_list_keeps_projects_separate_without_build_manifests(tmp_path, capsys):
    make_project(tmp_path, "relay", ["Relay"])
    make_project(tmp_path, "lord-z", ["Lord Z"])
    assert cli.main(["--repo-root", str(tmp_path), "list", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert [p["product_id"] for p in got["avatars"]] == ["lord-z", "relay"]
    assert len({p["project_file"] for p in got["avatars"]}) == 2


def test_locate_alias_resolves_only_its_project(tmp_path, capsys):
    own = make_project(tmp_path, "relay", ["Relay"])
    make_project(tmp_path, "lord-z", ["Lord Z"])
    assert cli.main(["--repo-root", str(tmp_path), "locate", "Relay", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["avatar"]["project_file"] == str(own)
    assert got["avatar"]["sources"] == []
    assert got["avatar"]["runtime_readiness"] == "NOT_EVALUATED"


@pytest.mark.parametrize("token", ["unknown", "common"])
def test_missing_or_ambiguous_name_never_falls_back(tmp_path, capsys, token):
    make_project(tmp_path, "relay", ["common"])
    make_project(tmp_path, "other", ["common"])
    assert cli.main(["--repo-root", str(tmp_path), "locate", token, "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["result"] == "PROJECT_LOOKUP_REFUSED"
