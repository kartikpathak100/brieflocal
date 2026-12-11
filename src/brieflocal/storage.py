"""Local SQLite persistence for BriefLocal saved briefs, quotas, and model settings."""

from __future__ import annotations

import json
import math
import os
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

from brieflocal.llm_engine import InferenceResult
from brieflocal.model_registry import ModelRegistry


AI_VERIFICATION_DISCLAIMER = (
    "AI-generated draft (local 0.5B quantized model) — may omit facts, dates, or action items. "
    "Always verify against original notes before making decisions or sending external communications."
)


@dataclass
class BriefRecord:
    """Saved distilled output paired with source notes and quantization telemetry."""

    id: int
    title: str
    mode_id: str
    source_text: str
    output_text: str
    quant_bits: int
    tokens_per_sec: float
    created_at: str


@dataclass
class ModelPrefs:
    """User preferences for local quantized model execution."""

    variant: str = "4bit"
    max_tokens: int = 1536
    temperature: float = 0.0


class BriefLocalStore:
    """SQLite-backed local storage and freemium ledger for BriefLocal."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        if db_path is None:
            data_dir = Path.home() / ".brieflocal"
            data_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(data_dir, 0o700)
            except OSError:
                pass
            self.db_path = data_dir / "brieflocal.db"
        else:
            self.db_path = Path(db_path)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        try:
            if self.db_path.exists():
                os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;

                CREATE TABLE IF NOT EXISTS briefs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    mode_id TEXT NOT NULL,
                    source_text TEXT NOT NULL,
                    output_text TEXT NOT NULL,
                    quant_bits INTEGER NOT NULL DEFAULT 4,
                    tokens_per_sec REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS daily_usage (
                    usage_date TEXT PRIMARY KEY,
                    run_count INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _today_key() -> str:
        return date.today().isoformat()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def _get_setting(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def _set_setting(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    def get_flag(self, key: str, default: bool = False) -> bool:
        return self._get_setting(key, "1" if default else "0") == "1"

    def set_flag(self, key: str, value: bool) -> None:
        self._set_setting(key, "1" if value else "0")

    def get_text(self, key: str, default: str = "") -> str:
        return self._get_setting(key, default)

    def set_text(self, key: str, value: str) -> None:
        self._set_setting(key, value)

    def get_model_prefs(self, registry: ModelRegistry | None = None) -> ModelPrefs:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT key, value FROM settings WHERE key IN ('model_variant', 'max_tokens', 'temperature')"
            ).fetchall()
        kv = {str(r["key"]): str(r["value"]) for r in rows}

        reg = registry or ModelRegistry()
        raw_variant = kv.get("model_variant", "4bit")
        variant = raw_variant if reg.is_known_id(raw_variant) else "4bit"

        try:
            max_tokens = max(64, min(4096, int(kv.get("max_tokens", "1536"))))
        except ValueError:
            max_tokens = 1536

        try:
            parsed_temp = float(kv.get("temperature", "0.0"))
            temp = 0.0 if math.isnan(parsed_temp) else max(0.0, min(1.0, parsed_temp))
        except ValueError:
            temp = 0.0

        return ModelPrefs(variant=variant, max_tokens=max_tokens, temperature=temp)

    def set_model_prefs(
        self, variant: str, max_tokens: int, temperature: float, registry: ModelRegistry | None = None
    ) -> None:
        reg = registry or ModelRegistry()
        clean_variant = variant if reg.is_known_id(variant) else "4bit"
        clean_tokens = max(64, min(4096, int(max_tokens)))
        raw_temp = float(temperature)
        clean_temp = 0.25 if math.isnan(raw_temp) else max(0.0, min(1.0, raw_temp))

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                [
                    ("model_variant", clean_variant),
                    ("max_tokens", str(clean_tokens)),
                    ("temperature", f"{clean_temp:.2f}"),
                ],
            )

    # --- Quota Helpers ---

    def get_today_run_count(self, usage_date: str | None = None) -> int:
        day = usage_date or self._today_key()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT run_count FROM daily_usage WHERE usage_date = ?",
                (day,),
            ).fetchone()
            return int(row["run_count"]) if row else 0

    def increment_run_count(self, usage_date: str | None = None) -> int:
        day = usage_date or self._today_key()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO daily_usage (usage_date, run_count) VALUES (?, 1)
                ON CONFLICT(usage_date) DO UPDATE SET run_count = run_count + 1
                """,
                (day,),
            )
        return self.get_today_run_count(day)

    def brief_count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM briefs").fetchone()
            return int(row["cnt"]) if row else 0

    # --- Brief CRUD ---

    def save_brief(
        self,
        title: str,
        mode_id: str,
        source_text: str,
        output_text: str,
        quant_bits: int = 4,
        tokens_per_sec: float = 0.0,
    ) -> int:
        now = self._now_iso()
        clean_title = title.strip() or "Untitled Brief"
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO briefs (
                    title, mode_id, source_text, output_text, quant_bits, tokens_per_sec, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_title,
                    mode_id,
                    source_text,
                    output_text,
                    int(quant_bits),
                    float(tokens_per_sec),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_briefs(self, search: str = "", mode_id: str = "all") -> list[BriefRecord]:
        clauses: list[str] = []
        params: list[str] = []
        if search.strip():
            escaped = (
                search.strip()
                .replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            like = f"%{escaped}%"
            clauses.append(
                "(title LIKE ? ESCAPE '\\' OR source_text LIKE ? ESCAPE '\\' OR output_text LIKE ? ESCAPE '\\')"
            )
            params.extend([like, like, like])
        if mode_id and mode_id != "all":
            clauses.append("mode_id = ?")
            params.append(mode_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM briefs {where_sql} ORDER BY id DESC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            BriefRecord(
                id=int(r["id"]),
                title=str(r["title"]),
                mode_id=str(r["mode_id"]),
                source_text=str(r["source_text"]),
                output_text=str(r["output_text"]),
                quant_bits=int(r["quant_bits"]),
                tokens_per_sec=float(r["tokens_per_sec"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def get_brief(self, brief_id: int) -> BriefRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM briefs WHERE id = ?", (brief_id,)).fetchone()
        if not row:
            return None
        return BriefRecord(
            id=int(row["id"]),
            title=str(row["title"]),
            mode_id=str(row["mode_id"]),
            source_text=str(row["source_text"]),
            output_text=str(row["output_text"]),
            quant_bits=int(row["quant_bits"]),
            tokens_per_sec=float(row["tokens_per_sec"]),
            created_at=str(row["created_at"]),
        )

    def delete_brief(self, brief_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM briefs WHERE id = ?", (brief_id,))
            return cur.rowcount > 0


def export_brief_markdown(result: InferenceResult, title: str = "") -> str:
    """Format an InferenceResult as clean Markdown with verification disclaimer."""
    heading = title.strip() or "BriefLocal Distilled Brief"
    return "\n".join(
        [
            f"# {heading}",
            "",
            f"- **Model:** {result.model_label} (`{result.backend}`)",
            f"- **Speed:** {result.tokens_per_sec:.1f} tok/s ({result.output_tokens} tokens in {result.latency_sec:.2f}s)",
            f"- **Peak Metal RAM:** {result.peak_memory_mb:.1f} MB",
            "",
            result.output_text,
            "",
            f"> *{AI_VERIFICATION_DISCLAIMER}*",
        ]
    )


def export_vault_json(briefs: list[BriefRecord]) -> str:
    """Serialize saved briefs to JSON."""
    return json.dumps(
        [
            {
                "id": b.id,
                "title": b.title,
                "mode_id": b.mode_id,
                "source_text": b.source_text,
                "output_text": b.output_text,
                "quant_bits": b.quant_bits,
                "tokens_per_sec": b.tokens_per_sec,
                "created_at": b.created_at,
            }
            for b in briefs
        ],
        indent=2,
    )
