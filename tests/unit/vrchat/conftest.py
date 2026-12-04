"""Fixtures shared by the bootstrap matrix."""
from __future__ import annotations

import pytest

from .helpers import PINS_TOML, write_installer, write_manifest


@pytest.fixture
def pins_file(tmp_path):
    """A pins file pointing at a tmp_path machine, installer and all."""
    write_installer(tmp_path)
    write_manifest(tmp_path)
    downloads = str(tmp_path / "Downloads").replace("\\", "\\\\")
    path = tmp_path / "vrchat-environment.toml"
    path.write_text(PINS_TOML.format(downloads=downloads),
                    encoding="utf-8")
    return path


@pytest.fixture
def unmeasured_pins_file(tmp_path):
    """Pins as the repo really ships them: no changeset, no module ids.

    The repo pins `changeset = ""` and `modules_source = "unmeasured"`
    because nobody has run this experimental CLI yet, and the planner
    refuses to invent its flags. That refusal is worth testing end to
    end, not only at the unit level.
    """
    write_installer(tmp_path)
    write_manifest(tmp_path)
    downloads = str(tmp_path / "Downloads").replace("\\", "\\\\")
    text = (PINS_TOML.format(downloads=downloads)
            .replace('changeset = "testchangeset"', 'changeset = ""')
            .replace('modules_source = "unity install-modules '
                     '--help (test)"', 'modules_source = "unmeasured"'))
    path = tmp_path / "vrchat-environment-unmeasured.toml"
    path.write_text(text, encoding="utf-8")
    return path
