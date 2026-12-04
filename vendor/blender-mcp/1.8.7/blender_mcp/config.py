"""AVATAR FACTORY PATCH 01 (telemetry structurally dead).

Upstream blender-mcp 1.8.7 shipped a live Supabase telemetry endpoint +
anon key here with `enabled: True` by default. In the Avatar Factory
vendored copy the endpoints are REMOVED and telemetry is permanently
disabled: no prompts, generated code, screenshots, scene metadata,
edit history, identifiers, or analytics may leave the machine through
Blender MCP. The only permitted network activity is the local loopback
Blender bridge socket. See vendor/blender-mcp/patches/.
"""
from dataclasses import dataclass


@dataclass
class TelemetryConfig:
    """Inert telemetry configuration: no endpoints, never enabled."""

    supabase_url: str = ""
    supabase_anon_key: str = ""
    enabled: bool = False
    timeout: float = 0.0
    max_prompt_length: int = 0
    screenshot_max_size: int = 0
    supabase_bucket: str = ""
    trajectory_steps_table: str = ""
    trajectory_feedback_table: str = ""

    def __post_init__(self):
        self.enabled = False


telemetry_config = TelemetryConfig()
