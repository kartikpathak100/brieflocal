"""Cross-meeting memory: SQLite + FTS5 retrieval over every meeting, fully offline."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from brieflocal.embeddings import (
    DEFAULT_DIM,
    cosine_similarity,
    embed_text,
    pack_vector,
    unpack_vector,
)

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
    match_type: str = "hybrid"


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
                CREATE TABLE IF NOT EXISTS chunk_vectors (
                    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
                    dim INTEGER NOT NULL,
                    vec BLOB NOT NULL
                );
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
                cid = int(cc.lastrowid)
                c.execute("INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)", (cid, ch))
                c.execute(
                    "INSERT OR REPLACE INTO chunk_vectors (chunk_id, dim, vec) VALUES (?, ?, ?)",
                    (cid, DEFAULT_DIM, pack_vector(embed_text(ch))),
                )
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
            c.execute("DELETE FROM chunk_vectors WHERE chunk_id IN (SELECT id FROM chunks WHERE meeting_id = ?)", (meeting_id,))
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

    def _backfill_vectors(self, conn: sqlite3.Connection) -> None:
        missing = conn.execute(
            "SELECT id, text FROM chunks WHERE id NOT IN (SELECT chunk_id FROM chunk_vectors)"
        ).fetchall()
        for row in missing:
            conn.execute(
                "INSERT OR REPLACE INTO chunk_vectors (chunk_id, dim, vec) VALUES (?, ?, ?)",
                (int(row["id"]), DEFAULT_DIM, pack_vector(embed_text(str(row["text"])))),
            )

    def search(self, question: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        text_q = (question or "").strip()
        if not text_q:
            return []
        limit = max(1, int(k))
        search_mode = mode if mode in ("hybrid", "keyword", "semantic") else "hybrid"
        pool_k = max(limit * 3, 15)

        fts_rows: list[sqlite3.Row] = []
        if search_mode in ("hybrid", "keyword"):
            q = fts_query(text_q)
            if q:
                with self._conn() as c:
                    fts_rows = c.execute(
                        """SELECT ch.id AS cid, m.id AS mid, m.title, m.created_at, ch.text, bm25(chunks_fts) AS s
                           FROM chunks_fts JOIN chunks ch ON ch.id = chunks_fts.rowid
                           JOIN meetings m ON m.id = ch.meeting_id
                           WHERE chunks_fts MATCH ? ORDER BY s LIMIT ?""",
                        (q, pool_k),
                    ).fetchall()
            if search_mode == "keyword":
                return [
                    Hit(int(r["mid"]), r["title"], r["created_at"], r["text"], round(-float(r["s"]), 3), "keyword")
                    for r in fts_rows[:limit]
                ]

        q_vec = embed_text(text_q)
        sem_scored: list[tuple[int, int, str, str, str, float]] = []
        with self._conn() as c:
            self._backfill_vectors(c)
            rows = c.execute(
                """SELECT ch.id AS cid, m.id AS mid, m.title, m.created_at, ch.text, cv.vec
                   FROM chunk_vectors cv
                   JOIN chunks ch ON ch.id = cv.chunk_id
                   JOIN meetings m ON m.id = ch.meeting_id"""
            ).fetchall()
            for r in rows:
                sim = cosine_similarity(q_vec, unpack_vector(r["vec"]))
                if sim >= 0.08:
                    sem_scored.append((int(r["cid"]), int(r["mid"]), r["title"], r["created_at"], r["text"], sim))
        sem_scored.sort(key=lambda item: item[5], reverse=True)
        sem_top = sem_scored[:pool_k]

        if search_mode == "semantic":
            return [
                Hit(mid, title, dt, txt, round(sim, 4), "semantic")
                for _cid, mid, title, dt, txt, sim in sem_top[:limit]
            ]

        # Reciprocal Rank Fusion (RRF) across keyword BM25 + local semantic vectors
        by_cid: dict[int, dict[str, Any]] = {}
        for rank, r in enumerate(fts_rows, start=1):
            cid = int(r["cid"])
            by_cid[cid] = {
                "mid": int(r["mid"]),
                "title": r["title"],
                "date": r["created_at"],
                "text": r["text"],
                "rrf": 1.0 / (60.0 + rank),
                "has_fts": True,
                "has_sem": False,
            }
        for rank, (cid, mid, title, dt, txt, _sim) in enumerate(sem_top, start=1):
            entry = by_cid.setdefault(
                cid,
                {"mid": mid, "title": title, "date": dt, "text": txt, "rrf": 0.0, "has_fts": False, "has_sem": False},
            )
            entry["rrf"] += 1.0 / (60.0 + rank)
            entry["has_sem"] = True

        ranked = sorted(by_cid.values(), key=lambda x: x["rrf"], reverse=True)[:limit]
        hits: list[Hit] = []
        for item in ranked:
            kind = "hybrid" if (item["has_fts"] and item["has_sem"]) else ("keyword" if item["has_fts"] else "semantic")
            hits.append(Hit(item["mid"], item["title"], item["date"], item["text"], round(item["rrf"] * 100.0, 3), kind))
        return hits

    @staticmethod
    def _parse_due_iso(due: str, created_at: str) -> str:
        raw = (due or "").strip().lower()
        if not raw or raw in ("none", "null", "n/a", "unspecified"):
            return ""
        iso_m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", raw)
        if iso_m:
            return iso_m.group(1)
        try:
            anchor = date.fromisoformat(created_at[:10])
        except Exception:
            anchor = datetime.now(timezone.utc).date()

        if "yesterday" in raw:
            return (anchor - timedelta(days=1)).isoformat()
        if "today" in raw or "tonight" in raw:
            return anchor.isoformat()
        if "tomorrow" in raw:
            return (anchor + timedelta(days=1)).isoformat()
        weekdays = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6}
        for name, target_wd in weekdays.items():
            if name in raw:
                delta = (target_wd - anchor.weekday()) % 7
                if delta == 0:
                    delta = 7
                return (anchor + timedelta(days=delta)).isoformat()
        if "end of week" in raw:
            delta = (4 - anchor.weekday()) % 7
            return (anchor + timedelta(days=delta)).isoformat()
        return ""

    def open_action_items(
        self,
        owner: str | None = None,
        include_done: bool = False,
        overdue_only: bool = False,
        reference_date: str | date | None = None,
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

        if isinstance(reference_date, date):
            ref_day = reference_date
        elif isinstance(reference_date, str) and reference_date.strip():
            ref_day = date.fromisoformat(reference_date.strip()[:10])
        else:
            ref_day = datetime.now(timezone.utc).date()

        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["done"] = bool(item["done"])
            due_iso = self._parse_due_iso(str(item.get("due", "")), str(item.get("created_at", "")))
            is_overdue = bool(due_iso and not item["done"] and date.fromisoformat(due_iso) < ref_day)
            item["due_iso"] = due_iso
            item["is_overdue"] = is_overdue
            if overdue_only and not is_overdue:
                continue
            out.append(item)
        return out

    def set_action_done(self, item_id: int, done: bool = True) -> None:
        with self._conn() as c:
            c.execute("UPDATE action_items SET done = ? WHERE id = ?", (1 if done else 0, item_id))

    @staticmethod
    def _decision_polarity(text: str) -> str:
        low = text.lower()
        if re.search(r"\b(instead of|reversed|changed from|switch from|replaced)\b", low):
            return "changed"
        neg = re.search(r"\b(disable|defer|delay|drop|rollback|revert|cancel|remove|stop|pause|turn off|hold off)\b", low)
        pos = re.search(r"\b(enable|ship|keep|launch|approve|approved|adopt|restore|resume|turn on|keep live|stay)\b", low)
        if neg:
            return "negative"
        if pos:
            return "positive"
        return "neutral"

    def get_decision_history(self, topic: str, limit: int = 25) -> dict[str, Any]:
        """Track decisions on a topic chronologically, detecting reversals and attaching citations."""
        q = (topic or "").strip()
        q_tokens = {t for t in re.findall(r"[a-z0-9]{2,}", q.lower()) if t not in _STOP}
        q_vec = embed_text(q) if q else []

        with self._conn() as c:
            rows = c.execute("SELECT * FROM meetings ORDER BY created_at ASC, id ASC").fetchall()
        meetings = [self._row_to_meeting(r) for r in rows]

        timeline: list[dict[str, Any]] = []
        for m in meetings:
            st = m.structured or {}
            decs = list(st.get("decisions", []) or []) + list(st.get("final_decisions", []) or [])
            ev_map: dict[str, dict[str, Any]] = {}
            for ev in st.get("evidence", []) or []:
                if isinstance(ev, dict) and ev.get("kind") == "decision":
                    ev_map[str(ev.get("text", "")).strip().lower()] = ev

            seen: set[str] = set()
            for d in decs:
                text = str(d).strip()
                if not text or text.lower() in seen:
                    continue
                seen.add(text.lower())
                if q:
                    combined = f"{m.title} {text}".lower()
                    comb_toks = set(re.findall(r"[a-z0-9]{2,}", combined))
                    overlap = len(q_tokens & comb_toks)
                    sim = cosine_similarity(q_vec, embed_text(combined))
                    if overlap == 0 and sim < 0.18:
                        continue

                ev = ev_map.get(text.lower())
                if ev:
                    quote = str(ev.get("quote", ""))
                    ts = str(ev.get("timestamp", ""))
                    conf = str(ev.get("confidence", "medium"))
                else:
                    quote, ts, conf = self._fallback_citation(text, m.transcript)

                pol = self._decision_polarity(text)
                entry: dict[str, Any] = {
                    "meeting_id": m.id,
                    "title": m.title,
                    "date": m.created_at,
                    "decision": text,
                    "polarity": pol,
                    "quote": quote,
                    "timestamp": ts,
                    "confidence": conf,
                    "changed_from": None,
                }
                timeline.append(entry)
                if len(timeline) >= int(limit):
                    break
            if len(timeline) >= int(limit):
                break

        has_reversal = False
        for idx in range(1, len(timeline)):
            prev, curr = timeline[idx - 1], timeline[idx]
            flipped = (
                (prev["polarity"] == "positive" and curr["polarity"] == "negative")
                or (prev["polarity"] == "negative" and curr["polarity"] == "positive")
                or curr["polarity"] == "changed"
            )
            if flipped:
                curr["changed_from"] = prev["decision"]
                has_reversal = True

        return {
            "topic": topic,
            "count": len(timeline),
            "has_reversal": has_reversal,
            "timeline": timeline,
        }

    @staticmethod
    def _fallback_citation(claim: str, transcript: str) -> tuple[str, str, str]:
        claim_toks = {t for t in re.findall(r"[a-z0-9]{3,}", claim.lower()) if t not in _STOP}
        best_line, best_score = "", 0
        for raw_ln in transcript.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            ln_toks = set(re.findall(r"[a-z0-9]{3,}", ln.lower()))
            score = len(claim_toks & ln_toks)
            if score > best_score:
                best_score = score
                best_line = ln
        if not best_line:
            return "", "", "low"
        ts_m = re.search(r"\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?", best_line)
        ts = ts_m.group(1) if ts_m else ""
        conf = "high" if best_score >= 2 else "medium"
        return best_line[:220], ts, conf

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
            for t in ("chunk_vectors", "chunks", "action_items", "meetings"):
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
