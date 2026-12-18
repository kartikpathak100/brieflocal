"""Cross-meeting memory: SQLite + FTS5 retrieval over every meeting, fully offline."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

CHUNK_WORDS = 90
CHUNK_OVERLAP = 20
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were", "what", "did",
    "do", "does", "we", "i", "you", "they", "it", "that", "this", "with", "about", "from", "at", "by", "be",
    "has", "have", "had", "say", "said", "ago", "weeks", "today", "vs",
}


@dataclass
class Meeting:
    id: int
    title: str
    created_at: str
    transcript: str
    brief: str
    structured: dict[str, Any] = field(default_factory=dict)
    audio_seconds: float = 0.0


@dataclass
class Hit:
    meeting_id: int
    title: str
    created_at: str
    text: str
    score: float


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Hit]
    backend: str


def chunk_text(text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step) if words[i:i + size]]


def fts_query(question: str) -> str:
    """Build a safe FTS5 OR-query from free text (strips operators and punctuation)."""
    toks = [t for t in re.findall(r"[A-Za-z0-9]+", question.lower()) if t not in _STOP and len(t) > 1]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(toks))


class MeetingMemory:
    def __init__(self, db_path: Path | str | None = None) -> None:
        if db_path is None:
            d = Path.home() / ".brieflocal"
            d.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(d, 0o700)
            except OSError:
                pass
            db_path = d / "memory.db"
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init()
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=10.0)
        c.row_factory = sqlite3.Row
        return c

    def _init(self) -> None:
        with self._conn() as c:
            c.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS meetings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, created_at TEXT NOT NULL,
                    transcript TEXT NOT NULL, brief TEXT NOT NULL DEFAULT '', structured TEXT NOT NULL DEFAULT '{}',
                    audio_seconds REAL NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, meeting_id INTEGER NOT NULL
                        REFERENCES meetings(id) ON DELETE CASCADE, idx INTEGER NOT NULL, text TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, content='chunks', content_rowid='id');
                CREATE TABLE IF NOT EXISTS action_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, meeting_id INTEGER NOT NULL
                        REFERENCES meetings(id) ON DELETE CASCADE,
                    owner TEXT NOT NULL DEFAULT '', task TEXT NOT NULL, due TEXT NOT NULL DEFAULT '',
                    done INTEGER NOT NULL DEFAULT 0
                );
                """
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")

    def add_meeting(self, title: str, transcript: str, brief: str = "",
                    structured: dict[str, Any] | None = None, audio_seconds: float = 0.0,
                    created_at: str | None = None) -> int:
        structured = structured or {}
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO meetings (title, created_at, transcript, brief, structured, audio_seconds) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (title.strip() or "Untitled meeting", created_at or self._now(), transcript, brief,
                 json.dumps(structured), float(audio_seconds)),
            )
            mid = int(cur.lastrowid)
            for i, ch in enumerate(chunk_text(f"{transcript}\n{brief}")):
                cc = c.execute("INSERT INTO chunks (meeting_id, idx, text) VALUES (?, ?, ?)", (mid, i, ch))
                c.execute("INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)", (cc.lastrowid, ch))
            for it in structured.get("action_items", []) or []:
                if isinstance(it, dict) and it.get("task"):
                    c.execute(
                        "INSERT INTO action_items (meeting_id, owner, task, due) VALUES (?, ?, ?, ?)",
                        (mid, str(it.get("owner", "")), str(it["task"]), str(it.get("due", ""))),
                    )
        return mid

    def delete_meeting(self, meeting_id: int) -> bool:
        with self._conn() as c:
            ids = [r["id"] for r in c.execute("SELECT id FROM chunks WHERE meeting_id = ?", (meeting_id,))]
            for cid in ids:
                row = c.execute("SELECT text FROM chunks WHERE id = ?", (cid,)).fetchone()
                if row:
                    c.execute("INSERT INTO chunks_fts (chunks_fts, rowid, text) VALUES ('delete', ?, ?)",
                              (cid, row["text"]))
            c.execute("DELETE FROM chunks WHERE meeting_id = ?", (meeting_id,))
            c.execute("DELETE FROM action_items WHERE meeting_id = ?", (meeting_id,))
            return c.execute("DELETE FROM meetings WHERE id = ?", (meeting_id,)).rowcount > 0

    def _row_to_meeting(self, r: sqlite3.Row) -> Meeting:
        try:
            st = json.loads(r["structured"])
        except Exception:
            st = {}
        return Meeting(int(r["id"]), r["title"], r["created_at"], r["transcript"], r["brief"],
                       st if isinstance(st, dict) else {}, float(r["audio_seconds"]))

    def list_meetings(self) -> list[Meeting]:
        with self._conn() as c:
            return [self._row_to_meeting(r) for r in c.execute("SELECT * FROM meetings ORDER BY id DESC")]

    def get_meeting(self, meeting_id: int) -> Meeting | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM meetings WHERE id = ?", (meeting_id,)).fetchone()
        return self._row_to_meeting(r) if r else None

    def search(self, question: str, k: int = 5) -> list[Hit]:
        q = fts_query(question)
        if not q:
            return []
        with self._conn() as c:
            rows = c.execute(
                """SELECT m.id AS mid, m.title, m.created_at, ch.text, bm25(chunks_fts) AS s
                   FROM chunks_fts JOIN chunks ch ON ch.id = chunks_fts.rowid
                   JOIN meetings m ON m.id = ch.meeting_id
                   WHERE chunks_fts MATCH ? ORDER BY s LIMIT ?""",
                (q, int(k)),
            ).fetchall()
        return [Hit(int(r["mid"]), r["title"], r["created_at"], r["text"], round(-float(r["s"]), 3)) for r in rows]

    def open_action_items(
        self,
        owner: str | None = None,
        include_done: bool = False,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if not include_done:
            clauses.append("a.done = 0")
        if owner and owner.strip():
            o = owner.strip()
            clauses.append("(LOWER(a.owner) = LOWER(?) OR LOWER(a.owner) LIKE LOWER(?))")
            params.extend([o, f"{o} %"])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._conn() as c:
            rows = c.execute(
                f"SELECT a.id, a.meeting_id, a.owner, a.task, a.due, a.done, m.title, m.created_at "
                f"FROM action_items a JOIN meetings m ON m.id = a.meeting_id "
                f"{where} ORDER BY a.id DESC",
                params,
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["done"] = bool(item["done"])
            out.append(item)
        return out

    def set_action_done(self, item_id: int, done: bool = True) -> None:
        with self._conn() as c:
            c.execute("UPDATE action_items SET done = ? WHERE id = ?", (1 if done else 0, item_id))

    def list_decisions(self, query: str | None = None, limit: int = 25) -> list[dict[str, Any]]:
        """List extracted decisions across saved meetings, optionally filtered by substring."""
        q = (query or "").strip().lower()
        results: list[dict[str, Any]] = []
        for m in self.list_meetings():
            st = m.structured or {}
            raw = list(st.get("decisions", []) or []) + list(st.get("final_decisions", []) or [])
            seen: set[str] = set()
            for dec in raw:
                text = str(dec).strip()
                if not text:
                    continue
                low = text.lower()
                if low in seen:
                    continue
                seen.add(low)
                if q and q not in low and q not in m.title.lower():
                    continue
                results.append(
                    {
                        "meeting_id": m.id,
                        "title": m.title,
                        "date": m.created_at,
                        "decision": text,
                    }
                )
                if len(results) >= int(limit):
                    return results
        return results

    def list_blockers(self, query: str | None = None, limit: int = 25) -> list[dict[str, Any]]:
        """List extracted root blockers and risks across saved meetings."""
        q = (query or "").strip().lower()
        results: list[dict[str, Any]] = []
        for m in self.list_meetings():
            st = m.structured or {}
            seen: set[str] = set()
            candidates: list[tuple[str, str]] = []
            for item in list(st.get("blockers", []) or []) + list(st.get("root_causes", []) or []):
                candidates.append(("blocker", str(item).strip()))
            for item in list(st.get("risks", []) or []):
                candidates.append(("risk", str(item).strip()))
            for kind, text in candidates:
                if not text:
                    continue
                low = text.lower()
                if low in seen:
                    continue
                seen.add(low)
                if q and q not in low and q not in m.title.lower():
                    continue
                results.append(
                    {
                        "meeting_id": m.id,
                        "title": m.title,
                        "date": m.created_at,
                        "blocker": text,
                        "kind": kind,
                    }
                )
                if len(results) >= int(limit):
                    return results
        return results

    def wipe_all(self) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO chunks_fts (chunks_fts) VALUES ('delete-all')")
            for t in ("chunks", "action_items", "meetings"):
                c.execute(f"DELETE FROM {t}")

    def ask(self, question: str, generate: Callable[[str], str] | None = None, k: int = 5) -> Answer:
        """Answer from retrieved chunks. `generate(prompt)` is the local LLM; falls back to extractive."""
        hits = self.search(question, k)
        if not hits:
            return Answer(question, "No matching content found in your saved meetings.", [], "none")
        if generate is None:
            top = "\n".join(f"- ({h.created_at}, {h.title}) {h.text[:220]}…" for h in hits[:3])
            return Answer(question, f"Most relevant passages:\n{top}", hits, "extractive")
        ctx = "\n\n".join(f"[{i + 1}] {h.title} ({h.created_at}):\n{h.text}" for i, h in enumerate(hits))
        prompt = (
            f"<context>\n{ctx}\n</context>\n\nQuestion: {question}\n"
            "Answer using ONLY the context. Cite sources like [1]. Compare dates when asked. "
            "If the context does not contain the answer, say so."
        )
        return Answer(question, generate(prompt).strip(), hits, "llm")
