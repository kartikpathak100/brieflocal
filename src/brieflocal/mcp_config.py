"""Zero-config local MCP client configuration generator & installer for BriefLocal.

Supports Claude Desktop, Cursor, Claude Code, and Windsurf without any paywall or manual JSON editing.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

SUPPORTED_CLIENTS = ("claude", "cursor", "claude-code", "windsurf")


def client_config_path(client: str, *, home: Path | None = None) -> Path:
    """Return the default MCP configuration JSON path for a supported desktop/CLI client."""
    c = client.strip().lower()
    if c not in SUPPORTED_CLIENTS:
        raise ValueError(f"Unsupported client {client!r}. Choose from: {', '.join(SUPPORTED_CLIENTS)}")
    base_home = Path(home) if home is not None else Path.home()

    if c == "claude":
        if sys.platform == "darwin":
            return base_home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
        if sys.platform == "win32":
            appdata = os.environ.get("APPDATA")
            root = Path(appdata) if appdata else (base_home / "AppData" / "Roaming")
            return root / "Claude" / "claude_desktop_config.json"
        return base_home / ".config" / "Claude" / "claude_desktop_config.json"
    if c == "cursor":
        return base_home / ".cursor" / "mcp.json"
    if c == "claude-code":
        return base_home / ".claude.json"
    return base_home / ".codeium" / "windsurf" / "mcp_config.json"


def build_server_entry(
    python_executable: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build the `mcpServers.brieflocal` stdio server entry."""
    py = str(python_executable or sys.executable)
    # Keep symlinked virtualenv bin dir intact (do not dereference Python.framework).
    bin_dir = Path(py).expanduser().absolute().parent
    sibling = bin_dir / ("brieflocal-mcp.exe" if sys.platform == "win32" else "brieflocal-mcp")
    extra_args = ["--db", str(Path(db_path).expanduser().resolve())] if db_path else []
    if sibling.exists() and os.access(sibling, os.X_OK):
        return {"command": str(sibling), "args": extra_args}
    return {"command": py, "args": ["-m", "brieflocal.mcp_server", *extra_args]}


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Existing config at {path} is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Existing config at {path} must be a JSON object.")
    return parsed


def install_mcp_config(
    client: str,
    *,
    config_path: Path | None = None,
    python_executable: str | None = None,
    db_path: Path | str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Register BriefLocal in a client's `mcpServers` map while preserving existing servers."""
    target = Path(config_path) if config_path is not None else client_config_path(client)
    data = _load_json_dict(target)
    servers = data.get("mcpServers")
    if servers is None:
        servers = {}
        data["mcpServers"] = servers
    elif not isinstance(servers, dict):
        raise ValueError(f"`mcpServers` in {target} must be a JSON object.")

    entry = build_server_entry(python_executable=python_executable, db_path=db_path)
    servers["brieflocal"] = entry

    if not dry_run:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    return {
        "client": client,
        "config_path": str(target),
        "entry": entry,
        "written": not dry_run,
        "servers_count": len(servers),
    }


def uninstall_mcp_config(
    client: str,
    *,
    config_path: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Remove BriefLocal from a client's `mcpServers` map without touching other entries."""
    target = Path(config_path) if config_path is not None else client_config_path(client)
    if not target.exists():
        return {"client": client, "config_path": str(target), "removed": False, "written": False}
    data = _load_json_dict(target)
    servers = data.get("mcpServers")
    removed = isinstance(servers, dict) and ("brieflocal" in servers)
    if removed:
        del servers["brieflocal"]
        if not dry_run:
            target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return {
        "client": client,
        "config_path": str(target),
        "removed": removed,
        "written": removed and not dry_run,
    }


def detect_installed_clients(*, home: Path | None = None) -> list[str]:
    """Return client names whose config file or parent app directory exists locally."""
    found: list[str] = []
    for client in SUPPORTED_CLIENTS:
        p = client_config_path(client, home=home)
        if p.exists() or p.parent.exists():
            found.append(client)
    return found
