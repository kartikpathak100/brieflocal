"""Minimal local MCP server (JSON-RPC 2.0 over stdio) exposing meeting memory to Claude Desktop/Cursor.

Run:  python -m brieflocal.mcp_server   (or src/brieflocal/mcp_server.py)
Claude Desktop config:  {"mcpServers": {"brieflocal": {"command": "/path/.venv/bin/python",
                          "args": ["/path/src/brieflocal/mcp_server.py"]}}}
Read-only: no tool can modify or delete meetings.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brieflocal.memory import MeetingMemory  # noqa: E402

PROTOCOL = "2024-11-05"
TOOLS: list[dict[str, Any]] = [
    {"name": "search_meetings", "description": "Full-text search across all saved meetings.",
     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                     "required": ["query"]}},
    {"name": "list_action_items", "description": "List open action items across all meetings.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "get_meeting", "description": "Get a meeting's brief, structured data and transcript by id.",
     "inputSchema": {"type": "object", "properties": {"meeting_id": {"type": "integer"}},
                     "required": ["meeting_id"]}},
    {"name": "list_meetings", "description": "List saved meetings (id, title, date).",
     "inputSchema": {"type": "object", "properties": {}}},
]


def call_tool(mem: MeetingMemory, name: str, args: dict[str, Any]) -> str:
    if name == "search_meetings":
        hits = mem.search(str(args.get("query", "")), int(args.get("limit", 5)))
        return json.dumps([{"meeting_id": h.meeting_id, "title": h.title, "date": h.created_at,
                            "text": h.text, "score": h.score} for h in hits], indent=2)
    if name == "list_action_items":
        return json.dumps(mem.open_action_items(), indent=2)
    if name == "list_meetings":
        return json.dumps([{"id": m.id, "title": m.title, "date": m.created_at} for m in mem.list_meetings()], indent=2)
    if name == "get_meeting":
        m = mem.get_meeting(int(args.get("meeting_id", -1)))
        if not m:
            raise ValueError("meeting not found")
        return json.dumps({"id": m.id, "title": m.title, "date": m.created_at, "brief": m.brief,
                           "structured": m.structured, "transcript": m.transcript}, indent=2)
    raise ValueError(f"unknown tool: {name}")


def handle(mem: MeetingMemory, msg: dict[str, Any]) -> dict[str, Any] | None:
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:  # notification
        return None

    def ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    if method == "initialize":
        return ok({"protocolVersion": PROTOCOL, "capabilities": {"tools": {}},
                   "serverInfo": {"name": "brieflocal", "version": "0.2.0"}})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": TOOLS})
    if method == "tools/call":
        p = msg.get("params", {})
        try:
            text = call_tool(mem, p.get("name", ""), p.get("arguments") or {})
            return ok({"content": [{"type": "text", "text": text}]})
        except Exception as exc:
            return ok({"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True})
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def main() -> None:
    mem = MeetingMemory()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            resp = handle(mem, json.loads(line))
        except Exception as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
