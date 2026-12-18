"""Free, zero-config local MCP server (JSON-RPC 2.0 over stdio) for Claude, Cursor, Claude Code & Windsurf.

Install into Claude / Cursor automatically:
  brieflocal mcp install --client claude
  brieflocal mcp install --client cursor

Or run directly:
  brieflocal mcp serve   (or python -m brieflocal.mcp_server)

Strictly read-only: no tool or resource can mutate or delete meeting memory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brieflocal.memory import MeetingMemory  # noqa: E402
from brieflocal.structured import normalize_structured  # noqa: E402

PROTOCOL = "2024-11-05"
TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_meetings",
        "description": "Full-text BM25 search across all saved meeting transcripts and briefs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keywords or question"},
                "limit": {"type": "integer", "description": "Max chunks to return (default 5)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_action_items",
        "description": "List action items across saved meetings, optionally filtered by owner or completion state.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string", "description": "Optional owner filter (case-insensitive)"},
                "include_done": {"type": "boolean", "description": "Include completed action items"},
            },
        },
    },
    {
        "name": "list_decisions",
        "description": "List finalized decisions extracted across saved meetings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optional keyword filter"},
                "limit": {"type": "integer", "description": "Max decisions to return (default 25)"},
            },
        },
    },
    {
        "name": "list_blockers",
        "description": "List extracted root blockers and risks across saved meetings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optional keyword filter"},
                "limit": {"type": "integer", "description": "Max blockers to return (default 25)"},
            },
        },
    },
    {
        "name": "get_structured_brief",
        "description": "Get normalized schema-clean JSON (summary, blockers, decisions, action_items, risks, grounding) for a meeting.",
        "inputSchema": {
            "type": "object",
            "properties": {"meeting_id": {"type": "integer"}},
            "required": ["meeting_id"],
        },
    },
    {
        "name": "get_meeting",
        "description": "Get a meeting's rendered brief, normalized structured data, and raw transcript by id.",
        "inputSchema": {
            "type": "object",
            "properties": {"meeting_id": {"type": "integer"}},
            "required": ["meeting_id"],
        },
    },
    {
        "name": "list_meetings",
        "description": "List saved meetings (id, title, date, audio_seconds).",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "description": "Max meetings to return (default 25)"}},
        },
    },
]

RESOURCES: list[dict[str, str]] = [
    {
        "uri": "brieflocal://meetings",
        "name": "Saved Meetings",
        "description": "Recent meetings stored in local BriefLocal SQLite memory.",
        "mimeType": "application/json",
    },
    {
        "uri": "brieflocal://action-items",
        "name": "Open Action Items",
        "description": "Uncompleted action items across all meetings.",
        "mimeType": "application/json",
    },
    {
        "uri": "brieflocal://decisions",
        "name": "Decisions Log",
        "description": "Finalized decisions extracted across saved meetings.",
        "mimeType": "application/json",
    },
    {
        "uri": "brieflocal://blockers",
        "name": "Blockers & Risks",
        "description": "Root blockers and open risks across saved meetings.",
        "mimeType": "application/json",
    },
]


def call_tool(mem: MeetingMemory, name: str, args: dict[str, Any]) -> str:
    if name == "search_meetings":
        hits = mem.search(str(args.get("query", "")), int(args.get("limit", 5)))
        return json.dumps(
            [
                {
                    "meeting_id": h.meeting_id,
                    "title": h.title,
                    "date": h.created_at,
                    "text": h.text,
                    "score": h.score,
                }
                for h in hits
            ],
            indent=2,
        )
    if name == "list_action_items":
        owner = args.get("owner")
        include_done = bool(args.get("include_done", False))
        return json.dumps(
            mem.open_action_items(owner=str(owner) if owner else None, include_done=include_done),
            indent=2,
        )
    if name == "list_decisions":
        query = args.get("query")
        limit = int(args.get("limit", 25))
        return json.dumps(
            mem.list_decisions(query=str(query) if query else None, limit=limit),
            indent=2,
        )
    if name == "list_blockers":
        query = args.get("query")
        limit = int(args.get("limit", 25))
        return json.dumps(
            mem.list_blockers(query=str(query) if query else None, limit=limit),
            indent=2,
        )
    if name == "list_meetings":
        limit = int(args.get("limit", 25))
        return json.dumps(
            [
                {
                    "id": m.id,
                    "title": m.title,
                    "date": m.created_at,
                    "audio_seconds": m.audio_seconds,
                }
                for m in mem.list_meetings()[:limit]
            ],
            indent=2,
        )
    if name in ("get_meeting", "get_structured_brief"):
        m = mem.get_meeting(int(args.get("meeting_id", -1)))
        if not m:
            raise ValueError("meeting not found")
        norm = normalize_structured(m.structured)
        if name == "get_structured_brief":
            return json.dumps(
                {
                    "meeting_id": m.id,
                    "title": m.title,
                    "date": m.created_at,
                    **norm,
                },
                indent=2,
            )
        return json.dumps(
            {
                "id": m.id,
                "title": m.title,
                "date": m.created_at,
                "brief": m.brief,
                "structured": norm,
                "transcript": m.transcript,
            },
            indent=2,
        )
    raise ValueError(f"unknown tool: {name}")


def read_resource(mem: MeetingMemory, uri: str) -> str:
    if uri == "brieflocal://meetings":
        return call_tool(mem, "list_meetings", {})
    if uri == "brieflocal://action-items":
        return call_tool(mem, "list_action_items", {})
    if uri == "brieflocal://decisions":
        return call_tool(mem, "list_decisions", {})
    if uri == "brieflocal://blockers":
        return call_tool(mem, "list_blockers", {})
    raise ValueError(f"unknown resource: {uri}")


def handle(mem: MeetingMemory, msg: dict[str, Any]) -> dict[str, Any] | None:
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:  # notification
        return None

    def ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    if method == "initialize":
        return ok(
            {
                "protocolVersion": PROTOCOL,
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "brieflocal", "version": "0.3.0"},
            }
        )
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
    if method == "resources/list":
        return ok({"resources": RESOURCES})
    if method == "resources/read":
        p = msg.get("params", {})
        uri = str(p.get("uri", ""))
        try:
            text = read_resource(mem, uri)
            return ok({"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]})
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": str(exc)}}
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="BriefLocal read-only stdio MCP server")
    parser.add_argument("--db", help="Optional path to SQLite memory database (defaults to ~/.brieflocal/memory.db)")
    ns = parser.parse_args(argv)
    mem = MeetingMemory(ns.db) if ns.db else MeetingMemory()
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
