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

from brieflocal.glossary import build_glossary, link_entities  # noqa: E402
from brieflocal.memory import MeetingMemory  # noqa: E402
from brieflocal.structured import normalize_structured  # noqa: E402

PROTOCOL = "2024-11-05"
TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_meetings",
        "description": "Hybrid semantic + FTS5 keyword search across all saved meetings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keywords or natural-language question"},
                "limit": {"type": "integer", "description": "Max chunks to return (default 5)"},
                "mode": {
                    "type": "string",
                    "enum": ["hybrid", "keyword", "semantic"],
                    "description": "Retrieval mode (default: hybrid)",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_open_actions",
        "description": "Action-item tracker with owner filtering, ISO due dates, and overdue detection.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string", "description": "Optional owner filter (case-insensitive)"},
                "overdue_only": {"type": "boolean", "description": "Return only overdue items"},
                "include_done": {"type": "boolean", "description": "Include completed action items"},
                "reference_date": {"type": "string", "description": "Optional YYYY-MM-DD date for overdue check"},
            },
        },
    },
    {
        "name": "list_action_items",
        "description": "List action items across saved meetings (alias of list_open_actions).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string", "description": "Optional owner filter (case-insensitive)"},
                "overdue_only": {"type": "boolean", "description": "Return only overdue items"},
                "include_done": {"type": "boolean", "description": "Include completed action items"},
            },
        },
    },
    {
        "name": "get_decision_history",
        "description": "Chronological decision log for a topic, highlighting reversals and verbatim quote citations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Decision topic or keyword to trace over time"},
                "limit": {"type": "integer", "description": "Max historical decisions to inspect (default 25)"},
            },
            "required": ["topic"],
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
        "name": "link_meeting_to_repo",
        "description": "Match a saved meeting's action items and decisions against local repository files, branches, and glossary terms.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "meeting_id": {"type": "integer"},
                "repo_path": {"type": "string", "description": "Path to local git repository or project"},
                "vocab_path": {"type": "string", "description": "Optional custom glossary JSON or txt file"},
            },
            "required": ["meeting_id", "repo_path"],
        },
    },
    {
        "name": "get_structured_brief",
        "description": "Get normalized schema-clean JSON (summary, blockers, decisions, action_items, evidence, grounding) for a meeting.",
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
        "uri": "meeting://latest",
        "name": "Latest Meeting",
        "description": "Most recent meeting brief, normalized structured extraction, and transcript.",
        "mimeType": "application/json",
    },
    {
        "uri": "brieflocal://meetings",
        "name": "Saved Meetings",
        "description": "Recent meetings stored in local BriefLocal SQLite memory.",
        "mimeType": "application/json",
    },
    {
        "uri": "brieflocal://action-items",
        "name": "Open Action Items",
        "description": "Uncompleted action items across all meetings with overdue status.",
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

RESOURCE_TEMPLATES: list[dict[str, str]] = [
    {
        "uriTemplate": "meeting://{id}",
        "name": "Meeting by ID",
        "description": "Structured brief, evidence citations, and transcript for meeting {id}.",
        "mimeType": "application/json",
    },
    {
        "uriTemplate": "meeting://{id}/transcript",
        "name": "Meeting Raw Transcript",
        "description": "Plain-text transcript for meeting {id}.",
        "mimeType": "text/plain",
    },
]


def call_tool(mem: MeetingMemory, name: str, args: dict[str, Any]) -> str:
    if name == "search_meetings":
        hits = mem.search(
            str(args.get("query", "")),
            int(args.get("limit", 5)),
            mode=str(args.get("mode", "hybrid")),
        )
        return json.dumps(
            [
                {
                    "meeting_id": h.meeting_id,
                    "title": h.title,
                    "date": h.created_at,
                    "text": h.text,
                    "score": h.score,
                    "match_type": h.match_type,
                }
                for h in hits
            ],
            indent=2,
        )
    if name in ("list_action_items", "list_open_actions"):
        owner = args.get("owner")
        include_done = bool(args.get("include_done", False))
        overdue_only = bool(args.get("overdue_only", False))
        ref_date = args.get("reference_date")
        return json.dumps(
            mem.open_action_items(
                owner=str(owner) if owner else None,
                include_done=include_done,
                overdue_only=overdue_only,
                reference_date=str(ref_date) if ref_date else None,
            ),
            indent=2,
        )
    if name == "get_decision_history":
        topic = str(args.get("topic", ""))
        limit = int(args.get("limit", 25))
        return json.dumps(mem.get_decision_history(topic, limit=limit), indent=2)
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
    if name == "link_meeting_to_repo":
        m = mem.get_meeting(int(args.get("meeting_id", -1)))
        if not m:
            raise ValueError("meeting not found")
        glossary = build_glossary(args.get("repo_path"), args.get("vocab_path"))
        linked = link_entities(normalize_structured(m.structured), glossary)
        return json.dumps(
            {
                "meeting_id": m.id,
                "title": m.title,
                "linked_entities": linked.get("linked_entities", {}),
                "action_items": linked.get("action_items", []),
            },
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


def _read_resource_payload(mem: MeetingMemory, uri: str) -> tuple[str, str]:
    if uri == "brieflocal://meetings":
        return call_tool(mem, "list_meetings", {}), "application/json"
    if uri == "brieflocal://action-items":
        return call_tool(mem, "list_open_actions", {}), "application/json"
    if uri == "brieflocal://decisions":
        return call_tool(mem, "list_decisions", {}), "application/json"
    if uri == "brieflocal://blockers":
        return call_tool(mem, "list_blockers", {}), "application/json"
    if uri == "meeting://latest":
        meetings = mem.list_meetings()
        if not meetings:
            raise ValueError("no meetings saved")
        return call_tool(mem, "get_meeting", {"meeting_id": meetings[0].id}), "application/json"
    if uri.startswith("meeting://"):
        tail = uri[len("meeting://") :]
        if tail.endswith("/transcript"):
            mid_str = tail[: -len("/transcript")]
            m = mem.get_meeting(int(mid_str))
            if not m:
                raise ValueError("meeting not found")
            return m.transcript, "text/plain"
        return call_tool(mem, "get_meeting", {"meeting_id": int(tail)}), "application/json"
    raise ValueError(f"unknown resource: {uri}")


def read_resource(mem: MeetingMemory, uri: str) -> str:
    text, _mime = _read_resource_payload(mem, uri)
    return text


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
                "serverInfo": {"name": "brieflocal", "version": "0.4.0"},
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
    if method == "resources/templates/list":
        return ok({"resourceTemplates": RESOURCE_TEMPLATES})
    if method == "resources/read":
        p = msg.get("params", {})
        uri = str(p.get("uri", ""))
        try:
            text, mime = _read_resource_payload(mem, uri)
            return ok({"contents": [{"uri": uri, "mimeType": mime, "text": text}]})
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
