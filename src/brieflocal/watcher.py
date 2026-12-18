"""Caption parsing (.vtt/.srt) and incremental folder watcher for frictionless meeting ingestion."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable

from brieflocal.glossary import Glossary, fix_transcript_typos, link_entities
from brieflocal.memory import MeetingMemory
from brieflocal.structured import extract_grounded_structured
from brieflocal.vault import export_meeting

AUDIO_EXTS = {".wav", ".m4a", ".mp3", ".aac", ".caf", ".flac", ".aiff", ".ogg"}
TEXT_EXTS = {".txt", ".md"}
CAPTION_EXTS = {".vtt", ".srt"}
SUPPORTED_INGEST_EXTS = TEXT_EXTS | CAPTION_EXTS | AUDIO_EXTS

_CUE_TIME_RE = re.compile(
    r"^\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,]\d{3}\s+-->\s+(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,]\d{3}"
)
_VOICE_TAG_RE = re.compile(r"<v\s+([^>]+)>(.*?)</v>", re.I)
_VOICE_OPEN_RE = re.compile(r"<v\s+([^>]+)>", re.I)
_HTML_TAG_RE = re.compile(r"</?[^>]+>")


def parse_caption_file(path: Path | str) -> str:
    """Parse WebVTT (.vtt) or SubRip (.srt) captions into `[MM:SS] Speaker: text` transcript lines."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8", errors="ignore").lstrip("\ufeff")
    lines = raw.splitlines()
    out_lines: list[str] = []
    cur_ts = ""
    skip_note = False

    for raw_ln in lines:
        ln = raw_ln.strip()
        if not ln:
            skip_note = False
            continue
        if skip_note:
            continue
        if ln.upper().startswith("WEBVTT") or ln.upper().startswith(("STYLE", "REGION")):
            continue
        if ln.upper().startswith("NOTE"):
            skip_note = True
            continue
        if ln.isdigit():  # SRT sequence number
            continue
        m_ts = _CUE_TIME_RE.match(ln)
        if m_ts:
            hrs = int(m_ts.group(1) or 0)
            mins = int(m_ts.group(2))
            secs = int(m_ts.group(3))
            total_mins = hrs * 60 + mins
            cur_ts = f"[{total_mins:02d}:{secs:02d}]"
            continue

        # Clean <v Speaker> tags and leftover cue HTML
        v_match = _VOICE_TAG_RE.search(ln)
        if v_match:
            speaker = v_match.group(1).strip()
            body = _HTML_TAG_RE.sub("", v_match.group(2)).strip()
            text_part = f"{speaker}: {body}" if body else speaker
        else:
            v_open = _VOICE_OPEN_RE.search(ln)
            if v_open:
                speaker = v_open.group(1).strip()
                body = _HTML_TAG_RE.sub("", _VOICE_OPEN_RE.sub("", ln)).strip()
                text_part = f"{speaker}: {body}" if body else speaker
            else:
                text_part = _HTML_TAG_RE.sub("", ln).strip()

        if not text_part:
            continue
        prefix = f"{cur_ts} " if cur_ts else ""
        entry = f"{prefix}{text_part}"
        if not out_lines or out_lines[-1] != entry:
            out_lines.append(entry)

    return "\n".join(out_lines)


def _load_state(state_path: Path) -> dict[str, dict[str, int]]:
    if not state_path.exists():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_state(state_path: Path, state: dict[str, dict[str, int]]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def ingest_path(
    src: Path,
    *,
    mem: MeetingMemory,
    complete: Callable[..., str] | None = None,
    glossary: Glossary | None = None,
    stt_model: str = "tiny.en",
    title: str | None = None,
    export_md: bool = False,
    vault_dir: Path | None = None,
) -> dict[str, Any]:
    """Ingest a transcript, .vtt/.srt caption, or audio file into memory and optional Markdown vault."""
    src = Path(src).expanduser().resolve()
    ext = src.suffix.lower()
    audio_seconds = 0.0

    if ext in AUDIO_EXTS:
        from brieflocal.stt_engine import LocalSTTEngine
        from brieflocal.voice_recorder import normalize_audio_file

        norm_wav = normalize_audio_file(src)
        stt = LocalSTTEngine()
        res = stt.transcribe_file(norm_wav, model_id=stt_model)
        transcript = res.formatted_transcript
        audio_seconds = res.audio_duration_sec
        if norm_wav != src and norm_wav.parent.name.startswith("brieflocal_"):
            norm_wav.unlink(missing_ok=True)
    elif ext in CAPTION_EXTS:
        transcript = parse_caption_file(src)
    elif ext in TEXT_EXTS:
        transcript = src.read_text(encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file extension: {src.suffix}")

    typo_fixes: list[dict[str, str]] = []
    if glossary is not None:
        transcript, typo_fixes = fix_transcript_typos(transcript, glossary)

    structured, method = extract_grounded_structured(transcript, complete=complete)
    if glossary is not None:
        structured = link_entities(structured, glossary)

    meeting_title = title or src.stem.replace("-", " ").replace("_", " ").strip() or "Ingested Meeting"
    mid = mem.add_meeting(
        title=meeting_title,
        transcript=transcript,
        brief="",
        structured=structured,
        audio_seconds=audio_seconds,
    )

    exported_md: str | None = None
    if export_md:
        meeting = mem.get_meeting(mid)
        if meeting:
            exported_md = str(export_meeting(meeting, vault_dir=vault_dir))

    return {
        "file": str(src),
        "meeting_id": mid,
        "title": meeting_title,
        "method": method,
        "audio_seconds": audio_seconds,
        "typo_fixes": typo_fixes,
        "exported_markdown": exported_md,
        "structured": structured,
    }


def scan_once(
    watch_dir: Path | str,
    *,
    mem: MeetingMemory,
    state_path: Path | None = None,
    complete: Callable[..., str] | None = None,
    glossary: Glossary | None = None,
    stt_model: str = "tiny.en",
    export_md: bool = False,
    vault_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Scan a directory once, ingesting new or modified recordings/transcripts/captions."""
    root = Path(watch_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Watch folder does not exist: {root}")

    state_file = Path(state_path) if state_path else (root / ".brieflocal_watch_state.json")
    state = _load_state(state_file)
    processed: list[dict[str, Any]] = []

    for fp in sorted(root.iterdir()):
        if not fp.is_file() or fp.name.startswith("."):
            continue
        if fp.suffix.lower() not in SUPPORTED_INGEST_EXTS:
            continue
        st = fp.stat()
        rel = fp.name
        prev = state.get(rel)
        if prev and prev.get("size") == st.st_size and prev.get("mtime_ns") == st.st_mtime_ns:
            continue

        result = ingest_path(
            fp,
            mem=mem,
            complete=complete,
            glossary=glossary,
            stt_model=stt_model,
            export_md=export_md,
            vault_dir=vault_dir,
        )
        state[rel] = {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns), "meeting_id": int(result["meeting_id"])}
        processed.append(result)

    if processed or not state_file.exists():
        _save_state(state_file, state)
    return processed


def watch_folder(
    watch_dir: Path | str,
    *,
    mem: MeetingMemory,
    interval_sec: float = 3.0,
    max_cycles: int | None = None,
    **scan_kwargs: Any,
) -> list[dict[str, Any]]:
    """Poll a directory continuously (or up to `max_cycles`) and ingest incoming meeting files."""
    all_ingested: list[dict[str, Any]] = []
    cycles = 0
    while max_cycles is None or cycles < max_cycles:
        all_ingested.extend(scan_once(watch_dir, mem=mem, **scan_kwargs))
        cycles += 1
        if max_cycles is not None and cycles >= max_cycles:
            break
        time.sleep(max(0.2, float(interval_sec)))
    return all_ingested
