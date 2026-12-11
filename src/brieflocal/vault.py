"""Export meetings as YAML-frontmatter Markdown (Obsidian/Logseq compatible)."""

from __future__ import annotations

import re
from pathlib import Path

from brieflocal.memory import Meeting

DEFAULT_VAULT = Path.home() / "BriefLocal Vault"


def slugify(title: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-").lower()
    return s[:60] or "meeting"


def _yaml_str(v: str) -> str:
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def meeting_to_markdown(m: Meeting) -> str:
    st = m.structured or {}
    fm = ["---", f"title: {_yaml_str(m.title)}", f"date: {_yaml_str(m.created_at)}", f"meeting_id: {m.id}",
          f"audio_seconds: {m.audio_seconds:g}", "tags: [meeting, brieflocal]", "---", ""]
    body = [f"# {m.title}", ""]
    if st.get("summary"):
        body += ["## Summary", st["summary"], ""]
    if st.get("decisions"):
        body += ["## Decisions"] + [f"- {d}" for d in st["decisions"]] + [""]
    if st.get("action_items"):
        body += ["## Action Items"]
        for a in st["action_items"]:
            who = f"**{a['owner']}**: " if a.get("owner") else ""
            due = f" (due {a['due']})" if a.get("due") else ""
            body.append(f"- [ ] {who}{a['task']}{due}")
        body.append("")
    if st.get("risks"):
        body += ["## Risks"] + [f"- {r}" for r in st["risks"]] + [""]
    if st.get("quotes"):
        body += ["## Quotes"] + [f"> {q}" for q in st["quotes"]] + [""]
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
