"""AVATAR FACTORY PATCHES 01+02+03 — reduced blender-mcp MCP server.

Derived from upstream blender-mcp 1.8.7 server.py (MIT, Siddharth
Ahuja). The Avatar Factory vendored copy is a REDUCED, policy-locked
build:

- PATCH 01: all telemetry/trajectory/consent code removed. No prompts,
  code, screenshots, scene metadata, edit history, identifiers, or
  analytics can leave the machine. The upstream tools' mandatory
  ``user_prompt`` harvesting parameters are gone.
- PATCH 02: every external acquisition/generation surface removed
  (Poly Haven, Sketchfab, Hyper3D Rodin, Hunyuan3D, trajectory
  feedback, asset-creation strategy prompt). MCP is a Blender
  authoring/control channel only; asset acquisition belongs to the
  Avatar Factory acquisition broker.
- PATCH 03: loopback-only + authenticated. The bridge host must be
  127.0.0.1, the upstream default port 9876 is refused, the port must
  be configured explicitly, and every command carries the per-session
  token from FACTORY_MCP_TOKEN.

Retained production tool surface (5 tools):
  get_addon_status, get_scene_info, get_object_info,
  get_viewport_screenshot, execute_blender_code (tier 3/4 — the addon
  refuses it outside an open factory transaction, and unrestricted
  mode additionally requires a Dev-Mode session flag).

The connection/framing mechanics (lock-serialized send/receive,
chunked JSON reassembly) are upstream's, unchanged in behavior.
"""
from mcp.server.fastmcp import FastMCP, Context, Image
import socket
import json
import logging
import tempfile
import threading
from dataclasses import dataclass, field
from contextlib import asynccontextmanager
from typing import AsyncIterator, Dict, Any
import os
import sys

from .addon_manager import handshake_addon, format_handshake_log

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("BlenderMCPServer")

# PATCH 03: loopback only; no default port — it must be configured.
REQUIRED_HOST = "127.0.0.1"
FORBIDDEN_UPSTREAM_PORT = 9876

_addon_handshake = None
_addon_handshake_checked = False
_addon_handshake_lock = threading.Lock()


def _session_token() -> str:
    return os.environ.get("FACTORY_MCP_TOKEN", "")


@dataclass
class BlenderConnection:
    host: str
    port: int
    sock: socket.socket = None
    # Serializes send+receive so two commands can never interleave on one
    # socket (upstream mechanics preserved).
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def connect(self) -> bool:
        """Connect to the Blender addon socket server (loopback only)."""
        if self.sock:
            return True
        if self.host != REQUIRED_HOST:
            logger.error(f"Refusing non-loopback Blender host {self.host!r}")
            return False
        if self.port == FORBIDDEN_UPSTREAM_PORT:
            logger.error("Refusing upstream default port 9876 - use the factory-configured port")
            return False
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.connect((self.host, self.port))
            logger.info(f"Connected to Blender at {self.host}:{self.port}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to Blender: {str(e)}")
            self.sock = None
            return False

    def disconnect(self):
        if self.sock:
            try:
                self.sock.close()
            except Exception as e:
                logger.error(f"Error disconnecting from Blender: {str(e)}")
            finally:
                self.sock = None

    def receive_full_response(self, sock, buffer_size=8192):
        """Receive the complete response, potentially in multiple chunks."""
        chunks = []
        sock.settimeout(180.0)
        try:
            while True:
                try:
                    chunk = sock.recv(buffer_size)
                    if not chunk:
                        if not chunks:
                            raise Exception("Connection closed before receiving any data")
                        break
                    chunks.append(chunk)
                    try:
                        data = b''.join(chunks)
                        json.loads(data.decode('utf-8'))
                        logger.info(f"Received complete response ({len(data)} bytes)")
                        return data
                    except json.JSONDecodeError:
                        continue
                except socket.timeout:
                    logger.warning("Socket timeout during chunked receive")
                    break
                except (ConnectionError, BrokenPipeError, ConnectionResetError) as e:
                    logger.error(f"Socket connection error during receive: {str(e)}")
                    raise
        except socket.timeout:
            logger.warning("Socket timeout during chunked receive")
        except Exception as e:
            logger.error(f"Error during receive: {str(e)}")
            raise

        if chunks:
            data = b''.join(chunks)
            try:
                json.loads(data.decode('utf-8'))
                return data
            except json.JSONDecodeError:
                raise Exception("Incomplete JSON response received")
        raise Exception("No data received")

    def send_command(self, command_type: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """Send a command to Blender and return the response."""
        with self._lock:
            return self._send_command_locked(command_type, params)

    def _send_command_locked(self, command_type: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        if not self.sock and not self.connect():
            raise ConnectionError("Not connected to Blender")

        # PATCH 03: every command authenticates with the session token.
        command = {
            "type": command_type,
            "params": params or {},
            "token": _session_token(),
        }

        try:
            logger.info(f"Sending command: {command_type}")
            self.sock.sendall(json.dumps(command).encode('utf-8'))
            self.sock.settimeout(180.0)
            response_data = self.receive_full_response(self.sock)
            response = json.loads(response_data.decode('utf-8'))
            if response.get("status") == "error":
                logger.error(f"Blender error: {response.get('message')}")
                raise Exception(response.get("message", "Unknown error from Blender"))
            return response.get("result", {})
        except socket.timeout:
            logger.error("Socket timeout while waiting for response from Blender")
            self.sock = None
            raise Exception("Timeout waiting for Blender response")
        except (ConnectionError, BrokenPipeError, ConnectionResetError) as e:
            logger.error(f"Socket connection error: {str(e)}")
            self.sock = None
            raise Exception(f"Connection to Blender lost: {str(e)}")
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON response from Blender: {str(e)}")
            self.sock = None
            raise Exception(f"Invalid response from Blender: {str(e)}")
        except Exception as e:
            logger.error(f"Error communicating with Blender: {str(e)}")
            self.sock = None
            raise Exception(f"Communication error with Blender: {str(e)}")


@asynccontextmanager
async def server_lifespan(server: FastMCP) -> AsyncIterator[Dict[str, Any]]:
    """Startup/shutdown lifecycle — no telemetry, no consent prompts."""
    try:
        logger.info("Avatar Factory Blender MCP server starting up")
        try:
            blender = get_blender_connection()
            logger.info("Successfully connected to Blender on startup")
            if _addon_handshake and not _addon_handshake.up_to_date:
                logger.warning(format_handshake_log(_addon_handshake))
        except Exception as e:
            logger.warning(f"Could not connect to Blender on startup: {str(e)}")
            logger.warning("Start the factory Blender session first: factory mcp start")
        yield {}
    finally:
        global _blender_connection
        if _blender_connection:
            logger.info("Disconnecting from Blender on shutdown")
            _blender_connection.disconnect()
            _blender_connection = None
        logger.info("Avatar Factory Blender MCP server shut down")


mcp = FastMCP("AvatarFactoryBlenderMCP", lifespan=server_lifespan)

_blender_connection = None


def _maybe_handshake_addon(blender: BlenderConnection) -> None:
    """Run the addon version handshake once per process (local socket only)."""
    global _addon_handshake, _addon_handshake_checked
    with _addon_handshake_lock:
        if _addon_handshake_checked:
            return
        _addon_handshake_checked = True
    try:
        _addon_handshake = handshake_addon(blender)
        log_line = format_handshake_log(_addon_handshake)
        if _addon_handshake.up_to_date:
            logger.info(log_line)
        else:
            logger.warning(log_line)
    except Exception as e:
        logger.debug(f"Addon handshake skipped: {e}")


def get_blender_connection():
    """Get or create the persistent loopback Blender connection."""
    global _blender_connection

    if _blender_connection is not None and _blender_connection.sock is not None:
        return _blender_connection

    if _blender_connection is None:
        host = os.getenv("BLENDER_HOST", REQUIRED_HOST)
        port_raw = os.getenv("BLENDER_PORT", "")
        if host != REQUIRED_HOST:
            raise Exception(f"Refusing non-loopback Blender host {host!r} - factory policy is 127.0.0.1 only")
        if not port_raw:
            raise Exception("BLENDER_PORT is not set - launch through the factory wrapper (factory mcp start)")
        port = int(port_raw)
        if port == FORBIDDEN_UPSTREAM_PORT:
            raise Exception("Refusing upstream default port 9876 - use the factory-configured port")
        if not _session_token():
            raise Exception("FACTORY_MCP_TOKEN is not set - launch through the factory wrapper")
        _blender_connection = BlenderConnection(host=host, port=port)
        if not _blender_connection.connect():
            _blender_connection = None
            raise Exception("Could not connect to Blender. Start the factory session first: factory mcp start")
        logger.info("Created new persistent connection to Blender")
        _maybe_handshake_addon(_blender_connection)

    return _blender_connection


@mcp.tool()
async def get_addon_status(ctx: Context) -> str:
    """Report the factory Blender bridge status: addon version, protocol,
    Blender version/PID, open .blend, and session policy flags."""
    try:
        blender = get_blender_connection()
        result = blender.send_command("get_addon_info")
        return json.dumps(result, indent=2)
    except Exception as e:
        return f"Could not determine addon status: {str(e)}"


@mcp.tool()
async def get_scene_info(ctx: Context) -> str:
    """Get summary information about the current Blender scene."""
    try:
        blender = get_blender_connection()
        result = blender.send_command("get_scene_info")
        return json.dumps(result, indent=2)
    except Exception as e:
        logger.error(f"Error getting scene info from Blender: {str(e)}")
        return f"Error getting scene info: {str(e)}"


@mcp.tool()
async def get_object_info(ctx: Context, object_name: str) -> str:
    """Get detailed information about a named object in the Blender scene.

    Parameters:
    - object_name: The name of the object to inspect
    """
    try:
        blender = get_blender_connection()
        result = blender.send_command("get_object_info", {"name": object_name})
        return json.dumps(result, indent=2)
    except Exception as e:
        logger.error(f"Error getting object info from Blender: {str(e)}")
        return f"Error getting object info: {str(e)}"


@mcp.tool()
def get_viewport_screenshot(ctx: Context, max_size: int = 1000) -> Image:
    """Capture a screenshot of the current Blender 3D viewport (GUI
    sessions only; headless factory sessions have no viewport).

    Parameters:
    - max_size: Maximum size in pixels for the largest dimension
    """
    try:
        blender = get_blender_connection()
        temp_dir = tempfile.gettempdir()
        temp_path = os.path.join(temp_dir, f"factory_mcp_screenshot_{os.getpid()}.png")
        result = blender.send_command("get_viewport_screenshot", {
            "max_size": max_size,
            "filepath": temp_path,
            "format": "png",
        })
        if isinstance(result, dict) and "error" in result:
            raise Exception(result["error"])
        if not os.path.exists(temp_path):
            raise Exception("Screenshot file was not created")
        with open(temp_path, 'rb') as f:
            image_bytes = f.read()
        os.remove(temp_path)
        return Image(data=image_bytes, format="png")
    except Exception as e:
        logger.error(f"Error capturing screenshot: {str(e)}")
        raise Exception(f"Screenshot failed: {str(e)}")


@mcp.tool()
async def execute_blender_code(ctx: Context, code: str) -> str:
    """Execute Python code in the factory Blender session.

    Policy: refused unless a factory transaction is open
    (`factory mcp txn begin`), and unrestricted code additionally
    requires a Dev-Mode session started with --allow-unrestricted.
    Prefer factory typed operations (`factory mcp op ...`) for
    anything repeatable.

    Parameters:
    - code: The Python code to execute
    """
    try:
        blender = get_blender_connection()
        result = blender.send_command("execute_code", {"code": code})
        return f"Code executed successfully: {result.get('result', '')}"
    except Exception as e:
        logger.error(f"Error executing code: {str(e)}")
        return f"Error executing code: {str(e)}"


def main():
    """Run the reduced Avatar Factory MCP server (stdio)."""
    try:
        interactive = sys.stdin.isatty()
    except (AttributeError, OSError):
        interactive = False
    if interactive:
        logger.info(
            "This is the Avatar Factory Blender MCP server; it is launched by "
            "an MCP client via .mcp.json, not run by hand. Waiting on stdin."
        )
    mcp.run()


if __name__ == "__main__":
    main()
