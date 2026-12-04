"""AT-8 (mocked matrix): exact Blender pin enforcement, no PATH fallback.

Every failure path is covered without launching Blender: the version
probe is injectable. The live-executable half of AT-8 lives in the
blender-marked integration suite.
"""

from __future__ import annotations

import pytest

from factory.blender_locator import BlenderLocatorError, locate_blender

GOOD_VERSION_OUTPUT = (
    "Blender 4.5.12 LTS\n"
    "\tbuild date: 2026-07-21\n"
    "\tbuild hash: 84afd5f785f7\n"
)


def write_config(tmp_path, exe_path, required="4.5.12"):
    config = tmp_path / "factory.toml"
    config.write_text(
        f'[blender]\nexe = {str(exe_path)!r}\nrequired_version = "{required}"\n',
        encoding="utf-8",
    )
    return config


@pytest.fixture
def fake_exe(tmp_path):
    exe = tmp_path / "blender.exe"
    exe.write_bytes(b"not a real binary; the probe is mocked")
    return exe


def test_missing_config_file_is_a_hard_error(tmp_path):
    with pytest.raises(BlenderLocatorError, match="cannot read factory config"):
        locate_blender(tmp_path / "nope.toml")


def test_config_missing_blender_keys_is_a_hard_error(tmp_path):
    config = tmp_path / "factory.toml"
    config.write_text("[blender]\nexe = 'x'\n", encoding="utf-8")
    with pytest.raises(BlenderLocatorError, match="required_version"):
        locate_blender(config)


def test_missing_executable_names_the_pinned_path(tmp_path):
    missing = tmp_path / "gone" / "blender.exe"
    config = write_config(tmp_path, missing)
    with pytest.raises(BlenderLocatorError) as excinfo:
        locate_blender(config)
    assert str(missing) in str(excinfo.value)
    assert "never falls back to PATH" in str(excinfo.value)


def test_version_mismatch_names_expected_and_found(tmp_path, fake_exe):
    config = write_config(tmp_path, fake_exe, required="4.5.12")
    with pytest.raises(BlenderLocatorError) as excinfo:
        locate_blender(config, version_probe=lambda exe: "Blender 4.4.0\n")
    message = str(excinfo.value)
    assert "4.5.12" in message and "4.4.0" in message


def test_unparseable_version_output_is_a_hard_error(tmp_path, fake_exe):
    config = write_config(tmp_path, fake_exe)
    with pytest.raises(BlenderLocatorError, match="could not parse"):
        locate_blender(config, version_probe=lambda exe: "warming up shaders...\n")


def test_exact_match_returns_verified_info(tmp_path, fake_exe):
    config = write_config(tmp_path, fake_exe)
    info = locate_blender(config, version_probe=lambda exe: GOOD_VERSION_OUTPUT)
    assert info.exe == fake_exe
    assert info.version == "4.5.12"
    assert info.build_hash == "84afd5f785f7"


def test_no_path_fallback_exists_in_the_module():
    import inspect

    import factory.blender_locator as module

    source = inspect.getsource(module)
    assert "shutil.which" not in source and "which(" not in source
