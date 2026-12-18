"""Lightweight, zero-GUI-import CLI for BriefLocal's structured meeting context & MCP engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from brieflocal.mcp_config import (
    SUPPORTED_CLIENTS,
    build_server_entry,
    detect_installed_clients,
    install_mcp_config,
    uninstall_mcp_config,
)
from brieflocal.memory import MeetingMemory
from brieflocal.structured import extract_grounded_structured, normalize_structured

_AUDIO_EXTS = {".wav", ".m4a", ".mp3", ".aac", ".caf", ".flac", ".aiff", ".ogg"}


def _mem(db: str | None) -> MeetingMemory:
    return MeetingMemory(db) if db else MeetingMemory()


def _llm_completer(model_variant: str | None, fast: bool) -> tuple[Callable[..., str] | None, str]:
    if fast:
        return None, "fast"
    try:
        from brieflocal import hardware
        from brieflocal.llm_engine import LocalLLMEngine

        engine = LocalLLMEngine()
        variants = engine.available_variants()
        if not variants:
            return None, "no-local-weights"
        variant = model_variant
        if not variant:
            hw = hardware.detect_hardware()
            variant = hardware.tune(hw, variants, []).llm_variant

        def complete(prompt: str, **kw: Any) -> str:
            return engine.complete(prompt, variant=variant, **kw)

        return complete, variant
    except Exception:
        return None, "fallback"


def _read_text_input(source: str | None) -> str:
    if source and source != "-":
        return Path(source).expanduser().read_text(encoding="utf-8")
    if sys.stdin.isatty() and source != "-":
        raise SystemExit("Provide a file path or pipe transcript text via stdin (or '-').")
    return sys.stdin.read()


def _render_markdown_brief(data: dict[str, Any], title: str | None = None) -> str:
    norm = normalize_structured(data)
    lines: list[str] = []
    if title:
        lines.extend([f"# {title}", ""])
    if norm["summary"]:
        lines.extend(["### Summary", norm["summary"], ""])
    lines.append("### Blockers")
    if norm["blockers"]:
        lines.extend(f"- {b}" for b in norm["blockers"])
    else:
        lines.append("- None")
    if norm["partial_workarounds"]:
        lines.extend(["", "### Partial Workarounds"])
        lines.extend(f"- {w}" for w in norm["partial_workarounds"])
    lines.extend(["", "### Decisions"])
    if norm["decisions"]:
        lines.extend(f"- {d}" for d in norm["decisions"])
    else:
        lines.append("- None")
    lines.extend(["", "### Action Items"])
    if norm["action_items"]:
        for act in norm["action_items"]:
            owner = f"**{act['owner']}:** " if act.get("owner") else ""
            due = f" (due {act['due']})" if act.get("due") else ""
            lines.append(f"- [ ] {owner}{act['task']}{due}")
    else:
        lines.append("- None")
    if norm["risks"]:
        lines.extend(["", "### Risks"])
        lines.extend(f"- {r}" for r in norm["risks"])
    return "\n".join(lines)


def _apply_glossary_to_text(text: str, repo: str | None, vocab: str | None) -> tuple[str, Any, list[dict[str, str]]]:
    if not repo and not vocab:
        return text, None, []
    from brieflocal.glossary import build_glossary, fix_transcript_typos

    glossary = build_glossary(repo, vocab)
    fixed, corrections = fix_transcript_typos(text, glossary)
    return fixed, glossary, corrections


def _cmd_distill(ns: argparse.Namespace) -> int:
    text = _read_text_input(ns.source)
    text, glossary, typo_fixes = _apply_glossary_to_text(text, ns.repo, ns.vocab)
    complete, backend_label = _llm_completer(ns.model, ns.fast)
    structured, method = extract_grounded_structured(text, complete=complete)
    if glossary is not None:
        from brieflocal.glossary import link_entities

        structured = link_entities(structured, glossary)
    title = ns.title or (
        Path(ns.source).stem.replace("-", " ").replace("_", " ").strip()
        if ns.source and ns.source != "-"
        else "CLI Distill"
    )
    rendered = _render_markdown_brief(structured, title=title)

    saved_id: int | None = None
    if ns.save:
        mem = _mem(ns.db)
        saved_id = mem.add_meeting(title=title, transcript=text, brief=rendered, structured=structured)

    if ns.json:
        payload: dict[str, Any] = {
            "title": title,
            "method": method,
            "model": backend_label,
            "typo_fixes": typo_fixes,
            **structured,
        }
        if saved_id is not None:
            payload["meeting_id"] = saved_id
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(rendered)
        if saved_id is not None:
            print(f"\nSaved to memory (meeting_id={saved_id}).")
    return 0


def _cmd_ingest(ns: argparse.Namespace) -> int:
    src = Path(ns.path).expanduser().resolve()
    if not src.exists():
        raise SystemExit(f"File not found: {src}")

    audio_seconds = 0.0
    ext = src.suffix.lower()
    if ext in _AUDIO_EXTS:
        from brieflocal.stt_engine import LocalSTTEngine
        from brieflocal.voice_recorder import normalize_audio_file

        norm_wav = normalize_audio_file(src)
        stt = LocalSTTEngine()
        res = stt.transcribe_file(norm_wav, model_id=ns.stt_model)
        transcript = res.formatted_transcript
        audio_seconds = res.audio_duration_sec
        if norm_wav != src and norm_wav.parent.name.startswith("brieflocal_"):
            norm_wav.unlink(missing_ok=True)
    elif ext in (".vtt", ".srt"):
        from brieflocal.watcher import parse_caption_file

        transcript = parse_caption_file(src)
    else:
        transcript = src.read_text(encoding="utf-8")

    transcript, glossary, typo_fixes = _apply_glossary_to_text(transcript, ns.repo, ns.vocab)
    title = ns.title or src.stem.replace("-", " ").replace("_", " ").strip() or "Ingested Meeting"
    complete, backend_label = _llm_completer(ns.model, ns.fast)
    structured, method = extract_grounded_structured(transcript, complete=complete)
    if glossary is not None:
        from brieflocal.glossary import link_entities

        structured = link_entities(structured, glossary)
    rendered = _render_markdown_brief(structured, title=title)

    mem = _mem(ns.db)
    mid = mem.add_meeting(
        title=title,
        transcript=transcript,
        brief=rendered,
        structured=structured,
        audio_seconds=audio_seconds,
    )

    exported_path: str | None = None
    if ns.export_md:
        from brieflocal.vault import export_meeting

        meeting = mem.get_meeting(mid)
        if meeting:
            out_md = export_meeting(meeting, vault_dir=Path(ns.vault) if ns.vault else None)
            exported_path = str(out_md)

    if ns.json:
        payload: dict[str, Any] = {
            "meeting_id": mid,
            "title": title,
            "method": method,
            "model": backend_label,
            "audio_seconds": audio_seconds,
            "typo_fixes": typo_fixes,
            "exported_markdown": exported_path,
            **structured,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(rendered)
        print(f"\nIngested meeting_id={mid} ({len(structured['action_items'])} actions, {len(structured['decisions'])} decisions).")
        if exported_path:
            print(f"Exported Markdown: {exported_path}")
    return 0


def _cmd_ask(ns: argparse.Namespace) -> int:
    mem = _mem(ns.db)
    complete, _ = _llm_completer(None, ns.fast)
    gen = (lambda prompt: complete(prompt, max_tokens=1024)) if complete is not None else None
    ans = mem.ask(ns.question, generate=gen, k=ns.limit)
    if ns.json:
        print(
            json.dumps(
                {
                    "question": ans.question,
                    "answer": ans.text,
                    "backend": ans.backend,
                    "sources": [
                        {
                            "meeting_id": h.meeting_id,
                            "title": h.title,
                            "date": h.created_at,
                            "score": h.score,
                            "text": h.text,
                        }
                        for h in ans.sources
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        print(ans.text)
        if ans.sources:
            print("\nSources:")
            for i, h in enumerate(ans.sources, 1):
                print(f"  [{i}] {h.title} ({h.created_at}, id={h.meeting_id})")
    return 0


def _cmd_search(ns: argparse.Namespace) -> int:
    mem = _mem(ns.db)
    hits = mem.search(ns.query, k=ns.limit, mode=ns.mode)
    rows = [
        {
            "meeting_id": h.meeting_id,
            "title": h.title,
            "date": h.created_at,
            "score": h.score,
            "match_type": h.match_type,
            "text": h.text,
        }
        for h in hits
    ]
    if ns.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    elif not rows:
        print("No matching meetings found.")
    else:
        for h in rows:
            print(f"[{h['meeting_id']}] {h['title']} ({h['date']}, {h['match_type']}={h['score']}): {h['text'][:180]}")
    return 0


def _cmd_actions(ns: argparse.Namespace) -> int:
    mem = _mem(ns.db)
    if ns.done is not None:
        mem.set_action_done(ns.done, True)
        if ns.json:
            print(json.dumps({"completed_id": ns.done, "done": True}, indent=2))
        else:
            print(f"Marked action item {ns.done} complete.")
        return 0
    rows = mem.open_action_items(
        owner=ns.owner,
        include_done=ns.all,
        overdue_only=ns.overdue,
        reference_date=ns.ref_date,
    )
    if ns.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    elif not rows:
        print("No matching action items.")
    else:
        for r in rows:
            mark = "x" if r["done"] else " "
            who = f"{r['owner']}: " if r["owner"] else ""
            due = f" (due {r['due']})" if r["due"] else ""
            ov = " [OVERDUE]" if r.get("is_overdue") else ""
            print(f"- [{mark}] (#{r['id']}) {who}{r['task']}{due}{ov} [{r['title']}]")
    return 0


def _cmd_decisions(ns: argparse.Namespace) -> int:
    mem = _mem(ns.db)
    rows = mem.list_decisions(query=ns.query, limit=ns.limit)
    if ns.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    elif not rows:
        print("No extracted decisions found.")
    else:
        for r in rows:
            print(f"- [{r['date']}] {r['title']} (#{r['meeting_id']}): {r['decision']}")
    return 0


def _cmd_blockers(ns: argparse.Namespace) -> int:
    mem = _mem(ns.db)
    rows = mem.list_blockers(query=ns.query, limit=ns.limit)
    if ns.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    elif not rows:
        print("No extracted blockers or risks found.")
    else:
        for r in rows:
            print(f"- [{r['kind'].upper()}] {r['title']} (#{r['meeting_id']}): {r['blocker']}")
    return 0


def _cmd_history(ns: argparse.Namespace) -> int:
    mem = _mem(ns.db)
    res = mem.get_decision_history(ns.topic, limit=ns.limit)
    if ns.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif not res["timeline"]:
        print(f"No historical decisions found matching '{ns.topic}'.")
    else:
        rev_tag = " [REVERSAL DETECTED]" if res["has_reversal"] else ""
        print(f"Decision History for '{res['topic']}' ({res['count']} entries){rev_tag}:")
        for row in res["timeline"]:
            ts = f"[{row['timestamp']}] " if row["timestamp"] else ""
            rev = f"  <-- changed from: {row['changed_from']}" if row.get("changed_from") else ""
            print(f"- {row['date']} · {row['title']} (#{row['meeting_id']}): {row['decision']}{rev}")
            if row.get("quote"):
                print(f"    Evidence ({row['confidence']}): {ts}{row['quote']}")
    return 0


def _cmd_glossary(ns: argparse.Namespace) -> int:
    from dataclasses import asdict
    from brieflocal.glossary import build_glossary

    gl = build_glossary(ns.repo, ns.vocab)
    if ns.json:
        print(json.dumps(asdict(gl), indent=2, ensure_ascii=False))
    else:
        print(f"Files: {len(gl.files)} · Branches: {len(gl.branches)} · Terms: {len(gl.terms)} · Aliases: {len(gl.aliases)}")
        if gl.branches:
            print("Branches:", ", ".join(gl.branches[:12]))
        if gl.terms:
            print("Sample terms:", ", ".join(gl.terms[:20]))
    return 0


def _cmd_sync_vault(ns: argparse.Namespace) -> int:
    from brieflocal.vault import sync_vault

    mem = _mem(ns.db)
    res = sync_vault(mem, vault_dir=Path(ns.vault) if ns.vault else None)
    if ns.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(f"Synced {res['exported_count']} meeting(s) -> {res['vault_dir']} (INDEX: {res['index_path']})")
    return 0


def _cmd_export(ns: argparse.Namespace) -> int:
    from brieflocal.exporter import create_github_issues, export_linear_payload, export_todo_md

    mem = _mem(ns.db)
    items = mem.open_action_items(owner=ns.owner, overdue_only=ns.overdue)
    if ns.meeting_id is not None:
        items = [it for it in items if int(it.get("meeting_id", -1)) == int(ns.meeting_id)]

    if ns.format == "todo":
        res = export_todo_md(items, ns.out)
        if ns.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(f"Exported {res['added']} action item(s) to {res['path']} ({res['skipped']} skipped).")
        return 0

    if ns.format == "github":
        res_gh = create_github_issues(items, repo=ns.repo, labels=ns.label, apply=ns.apply)
        if ns.json:
            print(json.dumps(res_gh, indent=2, ensure_ascii=False))
        else:
            for r in res_gh:
                status = r.get("url") or ("created" if r.get("executed") else "dry-run")
                print(f"- {r['title']} [{status}]")
        return 0

    res_lin = export_linear_payload(items, team_key=ns.team_key, labels=ns.label)
    if ns.json:
        print(json.dumps(res_lin, indent=2, ensure_ascii=False))
    else:
        for r in res_lin:
            print(f"- [{r['teamKey']}] {r['title']} (assignee={r['assigneeName']})")
    return 0


def _cmd_watch(ns: argparse.Namespace) -> int:
    from brieflocal.glossary import build_glossary
    from brieflocal.watcher import scan_once, watch_folder

    mem = _mem(ns.db)
    glossary = build_glossary(ns.repo, ns.vocab) if (ns.repo or ns.vocab) else None
    complete, _ = _llm_completer(ns.model, ns.fast)
    vault_dir = Path(ns.vault) if ns.vault else None

    if ns.once:
        ingested = scan_once(
            ns.dir,
            mem=mem,
            complete=complete,
            glossary=glossary,
            stt_model=ns.stt_model,
            export_md=ns.export_md,
            vault_dir=vault_dir,
        )
    else:
        ingested = watch_folder(
            ns.dir,
            mem=mem,
            interval_sec=ns.interval,
            max_cycles=ns.max_cycles,
            complete=complete,
            glossary=glossary,
            stt_model=ns.stt_model,
            export_md=ns.export_md,
            vault_dir=vault_dir,
        )

    if ns.json:
        print(json.dumps(ingested, indent=2, ensure_ascii=False))
    else:
        print(f"Processed {len(ingested)} new/updated file(s) from {ns.dir}.")
    return 0


def _cmd_mcp_serve(ns: argparse.Namespace) -> int:
    from brieflocal import mcp_server

    argv = ["--db", ns.db] if ns.db else []
    mcp_server.main(argv)
    return 0


def _cmd_mcp_install(ns: argparse.Namespace) -> int:
    if ns.client == "print":
        entry = build_server_entry(db_path=ns.db)
        print(json.dumps({"mcpServers": {"brieflocal": entry}}, indent=2))
        return 0
    cfg_path = Path(ns.config_path).expanduser() if ns.config_path else None
    if ns.uninstall:
        res = uninstall_mcp_config(ns.client, config_path=cfg_path, dry_run=ns.dry_run)
        print(json.dumps(res, indent=2))
        return 0
    res = install_mcp_config(ns.client, config_path=cfg_path, db_path=ns.db, dry_run=ns.dry_run)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_mcp_status(_ns: argparse.Namespace) -> int:
    print(
        json.dumps(
            {
                "detected_clients": detect_installed_clients(),
                "server_entry": build_server_entry(),
            },
            indent=2,
        )
    )
    return 0


def _cmd_ui(ns: argparse.Namespace) -> int:
    import flet as ft
    from brieflocal.ui import create_app

    def _app_main(page: ft.Page) -> None:
        create_app(page, db_path=ns.db)

    if ns.web:
        ft.run(_app_main, view=ft.AppView.WEB_BROWSER, host="127.0.0.1", port=ns.port)
    else:
        ft.run(_app_main)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brieflocal",
        description="Lightweight offline structured meeting context engine & zero-config local MCP server.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_distill = sub.add_parser("distill", help="Extract schema-clean JSON or Markdown from transcript/stdin.")
    p_distill.add_argument("source", nargs="?", default=None, help="Transcript file path or '-' for stdin")
    p_distill.add_argument("--title", default=None, help="Meeting title")
    p_distill.add_argument("--json", action="store_true", help="Output strict normalized JSON")
    p_distill.add_argument("--save", action="store_true", help="Save meeting and structured items to memory")
    p_distill.add_argument("--fast", "--no-llm", action="store_true", dest="fast", help="Deterministic zero-LLM mode")
    p_distill.add_argument("--model", default=None, help="Local MLX model variant id")
    p_distill.add_argument("--repo", default=None, help="Workspace repo path for glossary & entity linking")
    p_distill.add_argument("--vocab", default=None, help="Custom vocabulary JSON/txt for typo normalization")
    p_distill.add_argument("--db", default=None, help="Custom SQLite memory.db path")
    p_distill.set_defaults(func=_cmd_distill)

    p_ingest = sub.add_parser("ingest", help="Ingest transcript (.txt/.md/.vtt/.srt) or audio file into memory & vault.")
    p_ingest.add_argument("path", help="Path to transcript, caption, or audio recording")
    p_ingest.add_argument("--title", default=None, help="Meeting title")
    p_ingest.add_argument("--json", action="store_true", help="Output strict normalized JSON")
    p_ingest.add_argument("--fast", "--no-llm", action="store_true", dest="fast", help="Deterministic zero-LLM mode")
    p_ingest.add_argument("--model", default=None, help="Local MLX model variant id")
    p_ingest.add_argument("--stt-model", default="tiny.en", help="Whisper INT8 model id (default: tiny.en)")
    p_ingest.add_argument("--repo", default=None, help="Workspace repo path for glossary & entity linking")
    p_ingest.add_argument("--vocab", default=None, help="Custom vocabulary JSON/txt for typo normalization")
    p_ingest.add_argument("--export-md", action="store_true", help="Also write YAML-frontmatter Markdown note")
    p_ingest.add_argument("--vault", default=None, help="Override Markdown export folder")
    p_ingest.add_argument("--db", default=None, help="Custom SQLite memory.db path")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_ask = sub.add_parser("ask", help="Query past meetings offline with SQLite FTS5 RAG.")
    p_ask.add_argument("question", help="Question to answer from saved meetings")
    p_ask.add_argument("--json", action="store_true", help="Output JSON")
    p_ask.add_argument("--fast", "--no-llm", action="store_true", dest="fast", help="Extractive search only (no LLM)")
    p_ask.add_argument("--limit", type=int, default=5, help="Max source chunks")
    p_ask.add_argument("--db", default=None, help="Custom SQLite memory.db path")
    p_ask.set_defaults(func=_cmd_ask)

    p_search = sub.add_parser("search", help="Hybrid semantic + BM25 search across saved meetings.")
    p_search.add_argument("query", help="Search keywords or natural-language question")
    p_search.add_argument("--mode", choices=("hybrid", "keyword", "semantic"), default="hybrid", help="Retrieval mode")
    p_search.add_argument("--json", action="store_true", help="Output JSON")
    p_search.add_argument("--limit", type=int, default=5, help="Max results")
    p_search.add_argument("--db", default=None, help="Custom SQLite memory.db path")
    p_search.set_defaults(func=_cmd_search)

    p_actions = sub.add_parser("actions", help="List or complete extracted action items.")
    p_actions.add_argument("--owner", default=None, help="Filter by owner")
    p_actions.add_argument("--overdue", action="store_true", help="Only show overdue action items")
    p_actions.add_argument("--ref-date", default=None, help="Reference YYYY-MM-DD date for overdue evaluation")
    p_actions.add_argument("--all", action="store_true", help="Include completed action items")
    p_actions.add_argument("--done", type=int, default=None, help="Mark action item ID complete")
    p_actions.add_argument("--json", action="store_true", help="Output JSON")
    p_actions.add_argument("--db", default=None, help="Custom SQLite memory.db path")
    p_actions.set_defaults(func=_cmd_actions)

    p_decisions = sub.add_parser("decisions", help="List finalized decisions across saved meetings.")
    p_decisions.add_argument("--query", default=None, help="Optional substring filter")
    p_decisions.add_argument("--limit", type=int, default=25, help="Max results")
    p_decisions.add_argument("--json", action="store_true", help="Output JSON")
    p_decisions.add_argument("--db", default=None, help="Custom SQLite memory.db path")
    p_decisions.set_defaults(func=_cmd_decisions)

    p_blockers = sub.add_parser("blockers", help="List root blockers and risks across saved meetings.")
    p_blockers.add_argument("--query", default=None, help="Optional substring filter")
    p_blockers.add_argument("--limit", type=int, default=25, help="Max results")
    p_blockers.add_argument("--json", action="store_true", help="Output JSON")
    p_blockers.add_argument("--db", default=None, help="Custom SQLite memory.db path")
    p_blockers.set_defaults(func=_cmd_blockers)

    p_history = sub.add_parser("history", help="Track decision timeline & reversals on a topic with evidence quotes.")
    p_history.add_argument("topic", help="Decision topic or keyword")
    p_history.add_argument("--limit", type=int, default=25, help="Max historical decisions")
    p_history.add_argument("--json", action="store_true", help="Output JSON")
    p_history.add_argument("--db", default=None, help="Custom SQLite memory.db path")
    p_history.set_defaults(func=_cmd_history)

    p_glossary = sub.add_parser("glossary", help="Inspect codebase-aware glossary & custom vocabulary terms.")
    p_glossary.add_argument("--repo", default=".", help="Workspace repo path")
    p_glossary.add_argument("--vocab", default=None, help="Optional custom vocabulary JSON/txt path")
    p_glossary.add_argument("--json", action="store_true", help="Output JSON")
    p_glossary.set_defaults(func=_cmd_glossary)

    p_sync = sub.add_parser("sync-vault", help="Export all meetings & INDEX.md into a Git/Obsidian Markdown vault.")
    p_sync.add_argument("--vault", default=None, help="Target vault folder (default: ~/BriefLocal Vault)")
    p_sync.add_argument("--json", action="store_true", help="Output JSON")
    p_sync.add_argument("--db", default=None, help="Custom SQLite memory.db path")
    p_sync.set_defaults(func=_cmd_sync_vault)

    p_export = sub.add_parser("export", help="Export action items to TODO.md, GitHub Issues (`gh`), or Linear payloads.")
    p_export.add_argument("--format", choices=("todo", "github", "linear"), required=True, help="Export target format")
    p_export.add_argument("--meeting-id", type=int, default=None, help="Scope to a single meeting ID")
    p_export.add_argument("--owner", default=None, help="Filter action items by owner")
    p_export.add_argument("--overdue", action="store_true", help="Export overdue action items only")
    p_export.add_argument("--out", default="TODO.md", help="Output path for --format todo (default: TODO.md)")
    p_export.add_argument("--repo", default=None, help="Optional owner/repo for --format github")
    p_export.add_argument("--team-key", default="ENG", help="Team key for --format linear (default: ENG)")
    p_export.add_argument("--label", action="append", default=None, help="Issue label (repeatable)")
    p_export.add_argument("--apply", action="store_true", help="Execute `gh issue create` (dry-run preview if omitted)")
    p_export.add_argument("--json", action="store_true", help="Output JSON")
    p_export.add_argument("--db", default=None, help="Custom SQLite memory.db path")
    p_export.set_defaults(func=_cmd_export)

    p_watch = sub.add_parser("watch", help="Watch a local folder for audio, .vtt/.srt captions, or transcripts.")
    p_watch.add_argument("dir", help="Folder path to scan/watch")
    p_watch.add_argument("--once", action="store_true", help="Run a single scan pass and exit")
    p_watch.add_argument("--interval", type=float, default=3.0, help="Polling interval in seconds")
    p_watch.add_argument("--max-cycles", type=int, default=None, help="Stop after N polling cycles")
    p_watch.add_argument("--repo", default=None, help="Workspace repo path for glossary & entity linking")
    p_watch.add_argument("--vocab", default=None, help="Custom vocabulary JSON/txt")
    p_watch.add_argument("--stt-model", default="tiny.en", help="Whisper INT8 model id (default: tiny.en)")
    p_watch.add_argument("--model", default=None, help="Local MLX model variant id")
    p_watch.add_argument("--fast", "--no-llm", action="store_true", dest="fast", help="Deterministic zero-LLM mode")
    p_watch.add_argument("--export-md", action="store_true", help="Export Markdown files to vault")
    p_watch.add_argument("--vault", default=None, help="Override Markdown export folder")
    p_watch.add_argument("--json", action="store_true", help="Output JSON")
    p_watch.add_argument("--db", default=None, help="Custom SQLite memory.db path")
    p_watch.set_defaults(func=_cmd_watch)

    p_mcp = sub.add_parser("mcp", help="Zero-config local stdio MCP server & installer.")
    mcp_sub = p_mcp.add_subparsers(dest="mcp_cmd", required=True)

    p_mcp_serve = mcp_sub.add_parser("serve", help="Run stdio JSON-RPC MCP server.")
    p_mcp_serve.add_argument("--db", default=None, help="Custom SQLite memory.db path")
    p_mcp_serve.set_defaults(func=_cmd_mcp_serve)

    p_mcp_install = mcp_sub.add_parser("install", help="Configure BriefLocal MCP in Claude/Cursor/Windsurf.")
    p_mcp_install.add_argument(
        "--client",
        choices=(*SUPPORTED_CLIENTS, "print"),
        default="print",
        help="Target client config (or 'print' for ready-to-paste JSON)",
    )
    p_mcp_install.add_argument("--config-path", default=None, help="Override target config JSON path")
    p_mcp_install.add_argument("--db", default=None, help="Custom SQLite memory.db path")
    p_mcp_install.add_argument("--dry-run", action="store_true", help="Preview config changes without writing")
    p_mcp_install.add_argument("--uninstall", action="store_true", help="Remove BriefLocal from client config")
    p_mcp_install.set_defaults(func=_cmd_mcp_install)

    p_mcp_status = mcp_sub.add_parser("status", help="Inspect detected MCP clients & command.")
    p_mcp_status.set_defaults(func=_cmd_mcp_status)

    p_ui = sub.add_parser("ui", help="Launch optional Flet Studio UI.")
    p_ui.add_argument("--web", action="store_true", help="Serve loopback web UI on 127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8550, help="Port when running --web")
    p_ui.add_argument("--db", default=None, help="Custom SQLite store path")
    p_ui.set_defaults(func=_cmd_ui)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(main())
