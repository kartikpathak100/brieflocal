-- BriefLocal Analytical & Operational SQL Queries
-- Demonstrates JOINs, CTEs, GROUP BY / HAVING, FTS5 BM25 search, and view queries.

-- 1. Dashboard KPI Summary (CTE + aggregate percentages)
WITH totals AS (
    SELECT
        (SELECT COUNT(*) FROM meetings)     AS meeting_count,
        COUNT(*)                            AS total_actions,
        COALESCE(SUM(CASE WHEN done = 0 THEN 1 ELSE 0 END), 0) AS open_actions,
        COALESCE(SUM(CASE WHEN done = 1 THEN 1 ELSE 0 END), 0) AS completed_actions
    FROM action_items
)
SELECT
    meeting_count,
    total_actions,
    open_actions,
    completed_actions,
    ROUND(100.0 * completed_actions / MAX(1, total_actions), 1) AS completion_pct
FROM totals;

-- 2. Meeting Overview (from view)
SELECT id, title, created_at, audio_seconds, total_actions, open_actions, completed_actions
FROM v_meeting_overview
LIMIT 25;

-- 3. Open Action Items Queue (from view)
SELECT id, meeting_title, owner, task, due
FROM v_open_actions;

-- 4. Owner Workload Leaderboard (from view)
SELECT owner, total_actions, open_actions, completed_actions, completion_pct
FROM v_owner_workload;

-- 5. Overloaded Owners Check (HAVING filter: >= 2 open items)
SELECT
    COALESCE(NULLIF(trim(owner), ''), 'Unassigned') AS owner,
    COUNT(*) AS open_count
FROM action_items
WHERE done = 0
GROUP BY COALESCE(NULLIF(trim(owner), ''), 'Unassigned')
HAVING COUNT(*) >= 2
ORDER BY open_count DESC;

-- 6. Overdue Action Items (ISO date comparison)
SELECT
    a.id,
    m.title AS meeting_title,
    a.owner,
    a.task,
    a.due
FROM action_items a
JOIN meetings m ON m.id = a.meeting_id
WHERE a.done = 0
  AND a.due GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'
  AND a.due < date('now')
ORDER BY a.due ASC;

-- 7. Full-Text BM25 Search across meeting chunks (FTS5)
SELECT
    m.id            AS meeting_id,
    m.title         AS meeting_title,
    c.idx           AS chunk_index,
    ROUND(bm25(chunks_fts), 3) AS bm25_score,
    c.text          AS excerpt
FROM chunks_fts
JOIN chunks c   ON c.id = chunks_fts.rowid
JOIN meetings m ON m.id = c.meeting_id
WHERE chunks_fts MATCH '"pgbouncer" OR "saml"'
ORDER BY bm25(chunks_fts) ASC
LIMIT 10;

-- 8. Decisions JSON Extraction via SQLite json_each
SELECT
    m.id,
    m.title,
    je.value AS decision
FROM meetings m, json_each(m.structured, '$.decisions') AS je
WHERE json_valid(m.structured)
ORDER BY m.created_at DESC;
