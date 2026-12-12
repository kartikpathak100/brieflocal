# Security & Privacy Policy

## Threat Model & Local Guarantees
- **Zero Cloud Egress at Runtime:** Inference initializes with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, and `local_files_only=True`.
- **Loopback-Only UI:** Flet launches strictly on `127.0.0.1` with `no_cdn=True` (no external CDN asset requests).
- **Restrictive Local Permissions:** `~/.brieflocal/` uses `0700` and SQLite databases + temporary WAV recordings use `0600` user-only permissions. Audio recordings default to automatic deletion after local transcription.
- **Read-Only MCP Server:** `src/brieflocal/mcp_server.py` exposes strictly read-only JSON-RPC methods (`search_meetings`, `list_action_items`, `get_meeting`, `list_meetings`) with parameterized SQL queries.

## Reporting a Vulnerability
If you discover a security or privacy leak (such as accidental outbound network traffic, SQL injection, or path traversal), please open a private security advisory on GitHub rather than a public issue containing exploit details.
