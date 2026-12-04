"""A directory name is not a version.

Unity Hub installs 2022.3.22f1 to a folder called `2022.3.22f1`. Unity
CLI installs the same editor to `2022.3.22f1-x86_64`. The probe matched
the pin against the FOLDER NAME, so:

  * the CLI-installed editor never matched the pin, and
  * the older, empty Hub folder of the same version did.

A completed 1.7 GB Android install was therefore reported as
`Android module NO`, `modules.json is missing`, and the repair step was
re-planned forever against a directory nothing had installed into.

`fixtures/unity-editors-list.json` is the real `unity editors list
--format json` from that machine, after the install.
"""
import json
import pathlib

from factory.vrchat import probe, unitycli

FIXTURES = pathlib.Path(__file__).parent / "fixtures"
REAL = json.loads(
    (FIXTURES / "unity-editors-list.json").read_text(encoding="utf-8"))


# --- what Unity actually reported --------------------------------------

def test_the_cli_inventory_is_parsed():
    editors = unitycli.parse_editors(REAL)
    pinned = [e for e in editors if e["version"] == "2022.3.22f1"]
    assert len(pinned) == 1
    entry = pinned[0]

    assert entry["architecture"] == "x86_64"
    assert entry["path"].endswith(
        r"2022.3.22f1-x86_64\Editor\Unity.exe")
    assert entry["root"].endswith("2022.3.22f1-x86_64")
    assert entry["android"] is True
    assert "Android" in entry["modules"]


def test_releases_that_are_not_installed_are_not_editors():
    """Entries without a `location` are catalogue rows, not installs."""
    editors = unitycli.parse_editors(REAL)
    assert all(e["path"] for e in editors)
    # The fixture contains several such rows.
    assert len(editors) < len(REAL["data"])


def test_modules_is_a_display_string_not_a_list():
    editors = unitycli.parse_editors(REAL)
    web = [e for e in editors if e["version"] == "6000.5.10f1"][0]
    assert web["modules"] == ["Web"]
    assert web["android"] is False


def test_a_payload_with_no_editors_is_not_a_crash():
    assert unitycli.parse_editors({"success": True, "data": []}) == []
    assert unitycli.parse_editors({}) == []
    assert unitycli.parse_editors(None) == []


# --- choosing between two folders claiming one version -----------------

def _editor(dir_name, *, android, modules_json):
    version, _, arch = dir_name.partition("-")
    root = rf"C:\Program Files\Unity\Hub\Editor\{dir_name}"
    return {"version": version, "architecture": arch or None,
            "dir_name": dir_name, "root": root,
            "path": rf"{root}\Editor\Unity.exe",
            "android": android, "modules_json": modules_json,
            "writable": False}


def test_the_managed_editor_wins_over_the_leftover_folder():
    """Both exist on the real machine; the bare one is a decoy."""
    decoy = _editor("2022.3.22f1", android=False, modules_json=False)
    real = _editor("2022.3.22f1-x86_64", android=True,
                   modules_json=True)

    assert max([decoy, real], key=probe._editor_rank) is real
    # Order must not decide it.
    assert max([real, decoy], key=probe._editor_rank) is real


def test_an_arch_suffixed_folder_reports_the_plain_version():
    real = _editor("2022.3.22f1-x86_64", android=True,
                   modules_json=True)
    assert real["version"] == "2022.3.22f1"
    assert real["architecture"] == "x86_64"


def test_a_hub_folder_without_a_suffix_still_works():
    """Nothing here may break the ordinary Hub layout."""
    hub = _editor("6000.5.10f1", android=False, modules_json=True)
    assert hub["version"] == "6000.5.10f1"
    assert hub["architecture"] is None
