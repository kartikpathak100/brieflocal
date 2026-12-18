-- BriefLocal SQL Schema (SQLite 3 with WAL, FTS5, Foreign Keys, Triggers & Views)
-- Compatible with ~/.brieflocal/memory.db and ~/.brieflocal/brieflocal.db

PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

-- 1. Core Meeting Store
CREATE TABLE IF NOT EXISTS meetings (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT    NOT NULL CHECK (length(trim(title)) > 0),
    created_at    TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M', 'now')),
    transcript    TEXT    NOT NULL,
    brief         TEXT    NOT NULL DEFAULT '',
    structured    TEXT    NOT NULL DEFAULT '{}' CHECK (json_valid(structured)),
    audio_seconds REAL    NOT NULL DEFAULT 0.0 CHECK (audio_seconds >= 0.0)
);

-- 2. Overlapping Transcript Chunks (for hybrid RAG search)
CREATE TABLE IF NOT EXISTS chunks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    idx        INTEGER NOT NULL CHECK (idx >= 0),
    text       TEXT    NOT NULL CHECK (length(trim(text)) > 0),
    UNIQUE (meeting_id, idx)
);

-- 3. FTS5 Virtual Table (BM25 full-text search)
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    content='chunks',
    content_rowid='id'
);

-- 4. Offline 256-dim Dense Embeddings
CREATE TABLE IF NOT EXISTS chunk_vectors (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    dim      INTEGER NOT NULL CHECK (dim > 0),
    vec      BLOB    NOT NULL
);

-- 5. Extracted Action Items
CREATE TABLE IF NOT EXISTS action_items (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    owner      TEXT    NOT NULL DEFAULT '',
    task       TEXT    NOT NULL CHECK (length(trim(task)) > 0),
    due        TEXT    NOT NULL DEFAULT '',
    done       INTEGER NOT NULL DEFAULT 0 CHECK (done IN (0, 1))
);

-- 6. Studio Brief History (brieflocal.db companion table)
CREATE TABLE IF NOT EXISTS briefs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    title          TEXT    NOT NULL,
    mode_id        TEXT    NOT NULL,
    source_text    TEXT    NOT NULL,
    output_text    TEXT    NOT NULL,
    quant_bits     INTEGER NOT NULL DEFAULT 4 CHECK (quant_bits IN (4, 8, 16)),
    tokens_per_sec REAL    NOT NULL DEFAULT 0.0 CHECK (tokens_per_sec >= 0.0),
    created_at     TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M UTC', 'now'))
);

-- 7. Key/Value Local Preferences
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Covering Indexes
CREATE INDEX IF NOT EXISTS idx_chunks_meeting       ON chunks (meeting_id, idx);
CREATE INDEX IF NOT EXISTS idx_actions_meeting_done ON action_items (meeting_id, done);
CREATE INDEX IF NOT EXISTS idx_actions_owner        ON action_items (owner, done);
CREATE INDEX IF NOT EXISTS idx_meetings_created_at  ON meetings (created_at DESC);

-- Triggers keeping FTS5 index synchronized with `chunks`
CREATE TRIGGER IF NOT EXISTS trg_chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts (rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS trg_chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts (chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;

-- Analytical Views
CREATE VIEW IF NOT EXISTS v_open_actions AS
SELECT
    a.id,
    a.meeting_id,
    m.title      AS meeting_title,
    m.created_at AS meeting_date,
    COALESCE(NULLIF(trim(a.owner), ''), 'Unassigned') AS owner,
    a.task,
    a.due,
    a.done
FROM action_items a
JOIN meetings m ON m.id = a.meeting_id
WHERE a.done = 0
ORDER BY
    CASE WHEN a.due = '' THEN 1 ELSE 0 END,
    a.due ASC,
    a.id ASC;

CREATE VIEW IF NOT EXISTS v_owner_workload AS
SELECT
    COALESCE(NULLIF(trim(owner), ''), 'Unassigned') AS owner,
    COUNT(*)                                        AS total_actions,
    SUM(CASE WHEN done = 0 THEN 1 ELSE 0 END)       AS open_actions,
    SUM(CASE WHEN done = 1 THEN 1 ELSE 0 END)       AS completed_actions,
    ROUND(
        100.0 * SUM(CASE WHEN done = 1 THEN 1 ELSE 0 END) / MAX(1, COUNT(*)),
        1
    )                                               AS completion_pct
FROM action_items
GROUP BY COALESCE(NULLIF(trim(owner), ''), 'Unassigned')
ORDER BY open_actions DESC, total_actions DESC;

CREATE VIEW IF NOT EXISTS v_meeting_overview AS
SELECT
    m.id,
    m.title,
    m.created_at,
    m.audio_seconds,
    COUNT(a.id)                                     AS total_actions,
    SUM(CASE WHEN a.done = 0 THEN 1 ELSE 0 END)     AS open_actions,
    SUM(CASE WHEN a.done = 1 THEN 1 ELSE 0 END)     AS completed_actions
FROM meetings m
LEFT JOIN action_items a ON a.meeting_id = m.id
GROUP BY m.id
ORDER BY m.created_at DESC, m.id DESC;
