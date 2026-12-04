"""No production command may invoke a floating blender-mcp.

The wrapper, launcher, config, and .mcp.json must never call
`uvx blender-mcp`, `@latest`, `@main`, or `@master`; the runtime is the
vendored pinned source only.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent

FLOATING = ["uvx blender-mcp", "uvx  blender-mcp", "blender-mcp@latest",
            "blender-mcp@main", "blender-mcp@master", "pip install blender-mcp\n",
            "@main", "@master"]

# policy.json is excluded: it is the DENYLIST that names these floating
# patterns as forbidden, not an invocation of them.
FILES = [
    REPO_ROOT / "tools" / "mcp" / "launcher.py",
    REPO_ROOT / "tools" / "mcp" / "session_blender.py",
    REPO_ROOT / "factory" / "mcp.py",
    REPO_ROOT / ".mcp.json",
    REPO_ROOT / "config" / "factory.toml",
]


def test_no_floating_invocation_anywhere():
    for path in FILES:
        text = path.read_text(encoding="utf-8")
        for needle in FLOATING:
            assert needle not in text, f"{needle!r} appears in {path.name}"


def test_launcher_asserts_pinned_mcp_version():
    src = (REPO_ROOT / "tools" / "mcp" / "launcher.py").read_text(encoding="utf-8")
    assert '_assert_pinned_mcp' in src
    assert '"1.9"' in src


def test_requirements_lock_pins_exact_versions():
    lock = (REPO_ROOT / "tools" / "mcp" / "requirements.lock").read_text(encoding="utf-8")
    assert "mcp==1.9.4" in lock
    assert "httpx==0.28.1" in lock
    # no floating specifiers
    for line in lock.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        assert "==" in line, f"unpinned dependency line: {line!r}"
