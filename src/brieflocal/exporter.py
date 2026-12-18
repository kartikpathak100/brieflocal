"""One-click export of extracted meeting action items to TODO.md, GitHub Issues (`gh`), and Linear payloads."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


def _format_todo_line(item: dict[str, Any]) -> str:
    owner = str(item.get("owner", "")).strip()
    task = str(item.get("task", "")).strip()
    due = str(item.get("due_iso") or item.get("due") or "").strip()
    title = str(item.get("title", "")).strip()
    who = f"**{owner}:** " if owner else ""
    due_part = f" (due {due})" if due else ""
    src_part = f" — *{title}*" if title else ""
    return f"- [ ] {who}{task}{due_part}{src_part}"


def export_todo_md(items: list[dict[str, Any]], todo_path: Path | str) -> dict[str, Any]:
    """Idempotently append open action items to a Markdown TODO checklist."""
    target = Path(todo_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = target.read_text(encoding="utf-8") if target.exists() else ""
    existing_norm = {ln.strip().lower() for ln in existing.splitlines() if ln.strip()}

    to_add: list[str] = []
    skipped = 0
    for item in items:
        task = str(item.get("task", "")).strip()
        if not task:
            continue
        line = _format_todo_line(item)
        if line.strip().lower() in existing_norm or task.lower() in existing.lower():
            skipped += 1
            continue
        existing_norm.add(line.strip().lower())
        to_add.append(line)

    if to_add:
        prefix = ""
        if not existing.strip():
            prefix = "# Meeting Action Items\n\n"
        elif not existing.endswith("\n"):
            prefix = "\n"
        target.write_text(existing + prefix + "\n".join(to_add) + "\n", encoding="utf-8")

    return {
        "path": str(target),
        "added": len(to_add),
        "skipped": skipped,
        "lines": to_add,
    }


def _issue_title(item: dict[str, Any]) -> str:
    task = str(item.get("task", "")).strip()
    owner = str(item.get("owner", "")).strip()
    title = f"[{owner}] {task}" if owner and not task.lower().startswith(owner.lower()) else task
    return title[:120]


def _issue_body(item: dict[str, Any]) -> str:
    parts = [
        f"**Task:** {item.get('task', '')}",
        f"**Owner:** {item.get('owner') or 'Unassigned'}",
    ]
    due = item.get("due_iso") or item.get("due")
    if due:
        parts.append(f"**Due:** {due}")
    if item.get("title"):
        parts.append(f"**Source Meeting:** {item['title']} (id={item.get('meeting_id', '')}, {item.get('created_at', '')})")
    if item.get("linked_files"):
        parts.append("**Linked Files:** " + ", ".join(f"`{f}`" for f in item["linked_files"]))
    return "\n".join(parts)


def build_github_issue_commands(
    items: list[dict[str, Any]],
    *,
    repo: str | None = None,
    labels: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build exact `gh issue create` commands for user review or automated creation."""
    commands: list[dict[str, Any]] = []
    for item in items:
        task = str(item.get("task", "")).strip()
        if not task:
            continue
        title = _issue_title(item)
        body = _issue_body(item)
        cmd = ["gh", "issue", "create", "--title", title, "--body", body]
        if repo:
            cmd.extend(["--repo", repo])
        for lb in labels or []:
            if str(lb).strip():
                cmd.extend(["--label", str(lb).strip()])
        commands.append(
            {
                "action_id": item.get("id"),
                "owner": item.get("owner", ""),
                "title": title,
                "body": body,
                "command": cmd,
            }
        )
    return commands


def create_github_issues(
    items: list[dict[str, Any]],
    *,
    repo: str | None = None,
    labels: list[str] | None = None,
    apply: bool = False,
) -> list[dict[str, Any]]:
    """Preview (default) or execute `gh issue create` commands."""
    specs = build_github_issue_commands(items, repo=repo, labels=labels)
    results: list[dict[str, Any]] = []
    for spec in specs:
        entry = dict(spec)
        if not apply:
            entry["executed"] = False
            results.append(entry)
            continue
        proc = subprocess.run(spec["command"], capture_output=True, text=True, check=False)
        entry["executed"] = True
        entry["returncode"] = proc.returncode
        entry["url"] = proc.stdout.strip()
        if proc.returncode != 0:
            entry["error"] = proc.stderr.strip()
        results.append(entry)
    return results


def export_linear_payload(
    items: list[dict[str, Any]],
    *,
    team_key: str = "ENG",
    labels: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Format action items as structured Linear issue payloads."""
    tickets: list[dict[str, Any]] = []
    for item in items:
        task = str(item.get("task", "")).strip()
        if not task:
            continue
        tickets.append(
            {
                "teamKey": team_key,
                "title": _issue_title(item),
                "description": _issue_body(item),
                "assigneeName": str(item.get("owner", "")).strip() or None,
                "dueDate": str(item.get("due_iso") or "").strip() or None,
                "labels": list(labels or ["meeting-action"]),
            }
        )
    return tickets
