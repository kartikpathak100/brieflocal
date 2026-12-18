"""Export meetings as YAML-frontmatter Markdown (Obsidian/Logseq/Git repo compatible)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from brieflocal.memory import Meeting

if TYPE_CHECKING:
    from brieflocal.memory import MeetingMemory

DEFAULT_VAULT = Path.home() / "BriefLocal Vault"


def slugify(title: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-").lower()
    return s[:60] or "meeting"


def _yaml_str(v: str) -> str:
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _collect_wikilinks(st: dict[str, Any]) -> list[str]:
    links: list[str] = []
    grounding = st.get("grounding") or {}
    for sp in grounding.get("speakers", []) or []:
        name = str(sp).strip()
        if name:
            links.append(f"[[@{name}]]")
    for act in st.get("action_items", []) or []:
        if isinstance(act, dict):
            owner = str(act.get("owner", "")).strip()
            if owner and owner not in ("Unassigned", "Team"):
                links.append(f"[[@{owner}]]")
    entities = st.get("linked_entities") or {}
    for fp in entities.get("files", []) or []:
        links.append(f"[[{fp}]]")
    for br in entities.get("branches", []) or []:
        links.append(f"[[{br}]]")
    for term in entities.get("terms", []) or []:
        links.append(f"[[{term}]]")
    return list(dict.fromkeys(links))


def meeting_to_markdown(m: Meeting) -> str:
    st = m.structured or {}
    fm = [
        "---",
        f"title: {_yaml_str(m.title)}",
        f"date: {_yaml_str(m.created_at)}",
        f"meeting_id: {m.id}",
        f"audio_seconds: {m.audio_seconds:g}",
        "tags: [meeting, brieflocal]",
        "---",
        "",
    ]
    body = [f"# {m.title}", ""]
    if st.get("summary"):
        body += ["## Summary", st["summary"], ""]
    if st.get("blockers"):
        body += ["## Blockers"] + [f"- {b}" for b in st["blockers"]] + [""]
    if st.get("decisions"):
        body += ["## Decisions"] + [f"- {d}" for d in st["decisions"]] + [""]
    if st.get("action_items"):
        body += ["## Action Items"]
        for a in st["action_items"]:
            who = f"**{a['owner']}**: " if a.get("owner") else ""
            due = f" (due {a['due']})" if a.get("due") else ""
            files = f" ({', '.join(f'`{f}`' for f in a['linked_files'])})" if a.get("linked_files") else ""
            body.append(f"- [ ] {who}{a['task']}{due}{files}")
        body.append("")
    if st.get("risks"):
        body += ["## Risks"] + [f"- {r}" for r in st["risks"]] + [""]
    if st.get("evidence"):
        body += ["## Evidence"]
        for ev in st["evidence"]:
            if not isinstance(ev, dict):
                continue
            ts = f"`[{ev['timestamp']}]` " if ev.get("timestamp") else ""
            conf = ev.get("confidence", "medium")
            quote = ev.get("quote", "")
            if quote:
                body.append(f"- **[{conf}]** {ts}> {quote}")
        body.append("")
    if st.get("quotes"):
        body += ["## Quotes"] + [f"> {q}" for q in st["quotes"]] + [""]
    wikilinks = _collect_wikilinks(st)
    if wikilinks:
        body += ["## Links", " · ".join(wikilinks), ""]
    if m.brief:
        body += ["## Brief", m.brief, ""]
    body += ["## Transcript", m.transcript, ""]
    return "\n".join(fm + body)


def export_meeting(m: Meeting, vault_dir: Path | None = None) -> Path:
    d = Path(vault_dir or DEFAULT_VAULT)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{m.created_at[:10]}-{slugify(m.title)}-{m.id}.md"
    path.write_text(meeting_to_markdown(m), encoding="utf-8")
    return path


def sync_vault(mem: MeetingMemory, vault_dir: Path | None = None) -> dict[str, Any]:
    """Export all saved meetings and maintain a git/Obsidian-friendly `INDEX.md`."""
    d = Path(vault_dir or DEFAULT_VAULT)
    d.mkdir(parents=True, exist_ok=True)
    meetings = mem.list_meetings()
    files: list[str] = []
    index_lines = [
        "# BriefLocal Meetings Index",
        "",
        f"Total meetings synced: **{len(meetings)}**",
        "",
    ]
    for m in meetings:
        out_path = export_meeting(m, vault_dir=d)
        files.append(str(out_path))
        st = m.structured or {}
        n_act = len(st.get("action_items", []) or [])
        n_dec = len(st.get("decisions", []) or [])
        index_lines.append(f"- [[{out_path.stem}]] — {m.created_at} ({n_dec} decisions, {n_act} actions)")

    index_path = d / "INDEX.md"
    index_path.write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    return {
        "vault_dir": str(d),
        "exported_count": len(files),
        "index_path": str(index_path),
        "files": files,
    }
