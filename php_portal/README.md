# BriefLocal PHP & SQL Companion Portal

Lightweight PHP 8 + PDO SQLite dashboard and analytical SQL pack for inspecting BriefLocal's local `memory.db` store without running Python or Flet.

## Files
- `db.php` — PDO SQLite connection helper (`PRAGMA foreign_keys = ON`, `WAL`), schema auto-init, 100% prepared statements.
- `api.php` — JSON REST endpoint (`GET stats|meetings|actions`, `POST toggle_action|add_meeting`).
- `index.php` — Dark Gemini-styled server-rendered portal with live SQL search, owner workload table (`v_owner_workload`), action-item toggle, and transactional meeting insert form.
- `../sql/schema.sql` — Relational DDL, FTS5 virtual table, triggers, covering indexes, and views.
- `../sql/queries.sql` — Ready-to-run analytical SQL queries (`CTE`, `JOIN`, `GROUP BY`/`HAVING`, `bm25()`, `json_each`).

## Run Locally (macOS / Linux)
```bash
# 1. Install PHP 8+ (if not installed)
brew install php

# 2. Launch built-in PHP dev server (defaults to ~/.brieflocal/memory.db)
php -S 127.0.0.1:8080 -t php_portal

# Or point at a custom SQLite database file:
BRIEFLOCAL_DB=/path/to/memory.db php -S 127.0.0.1:8080 -t php_portal
```

## Verify SQL Directly via `sqlite3`
```bash
sqlite3 /tmp/brieflocal_demo.db < sql/schema.sql
sqlite3 -header -column /tmp/brieflocal_demo.db < sql/queries.sql
rm -f /tmp/brieflocal_demo.db
```
