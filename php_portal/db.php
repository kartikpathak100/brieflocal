<?php
declare(strict_types=1);

/**
 * BriefLocal PHP 8 + PDO SQLite helper.
 * Reads BRIEFLOCAL_DB env var, falling back to ~/.brieflocal/memory.db.
 * Strictly uses prepared statements for all queries.
 */

function brieflocal_db_path(): string
{
    $env = getenv('BRIEFLOCAL_DB');
    if (is_string($env) && trim($env) !== '') {
        return $env;
    }
    $home = getenv('HOME') ?: '';
    return rtrim($home, '/') . '/.brieflocal/memory.db';
}

function brieflocal_pdo(): PDO
{
    static $pdo = null;
    if ($pdo instanceof PDO) {
        return $pdo;
    }

    $path = brieflocal_db_path();
    $dir = dirname($path);
    if (!is_dir($dir)) {
        @mkdir($dir, 0700, true);
    }

    $pdo = new PDO('sqlite:' . $path, null, null, [
        PDO::ATTR_ERRMODE            => PDO::ERRMODE_EXCEPTION,
        PDO::ATTR_DEFAULT_FETCH_MODE => PDO::FETCH_ASSOC,
        PDO::ATTR_EMULATE_PREPARES   => false,
    ]);

    $pdo->exec('PRAGMA foreign_keys = ON;');
    $pdo->exec('PRAGMA journal_mode = WAL;');

    // Ensure schema & analytical views exist when pointed at a fresh DB.
    $schemaPath = dirname(__DIR__) . '/sql/schema.sql';
    if (is_file($schemaPath)) {
        $sql = file_get_contents($schemaPath);
        if (is_string($sql) && $sql !== '') {
            $pdo->exec($sql);
        }
    }

    return $pdo;
}

function brieflocal_stats(PDO $pdo): array
{
    $kpi = $pdo->query("
        WITH totals AS (
            SELECT
                (SELECT COUNT(*) FROM meetings) AS meeting_count,
                COUNT(*) AS total_actions,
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
        FROM totals
    ")->fetch() ?: [
        'meeting_count'     => 0,
        'total_actions'     => 0,
        'open_actions'      => 0,
        'completed_actions' => 0,
        'completion_pct'    => 0.0,
    ];

    $workload = $pdo->query('SELECT * FROM v_owner_workload')->fetchAll();

    return [
        'kpi'      => $kpi,
        'workload' => $workload,
    ];
}

function brieflocal_meetings(PDO $pdo, string $query = ''): array
{
    $q = trim($query);
    if ($q === '') {
        $stmt = $pdo->prepare('
            SELECT m.id, m.title, m.created_at, m.brief, m.transcript, m.audio_seconds,
                   COUNT(a.id) AS total_actions,
                   SUM(CASE WHEN a.done = 0 THEN 1 ELSE 0 END) AS open_actions
            FROM meetings m
            LEFT JOIN action_items a ON a.meeting_id = m.id
            GROUP BY m.id
            ORDER BY m.created_at DESC, m.id DESC
            LIMIT 50
        ');
        $stmt->execute();
        return $stmt->fetchAll();
    }

    $like = '%' . $q . '%';
    $stmt = $pdo->prepare('
        SELECT m.id, m.title, m.created_at, m.brief, m.transcript, m.audio_seconds,
               COUNT(a.id) AS total_actions,
               SUM(CASE WHEN a.done = 0 THEN 1 ELSE 0 END) AS open_actions
        FROM meetings m
        LEFT JOIN action_items a ON a.meeting_id = m.id
        WHERE m.title LIKE :q OR m.brief LIKE :q OR m.transcript LIKE :q
        GROUP BY m.id
        ORDER BY m.created_at DESC, m.id DESC
        LIMIT 50
    ');
    $stmt->execute([':q' => $like]);
    return $stmt->fetchAll();
}

function brieflocal_actions(PDO $pdo, string $owner = '', bool $includeDone = false): array
{
    $clauses = [];
    $params = [];

    if (!$includeDone) {
        $clauses[] = 'a.done = 0';
    }
    if (trim($owner) !== '') {
        $clauses[] = 'LOWER(a.owner) = LOWER(:owner)';
        $params[':owner'] = trim($owner);
    }

    $where = $clauses ? ('WHERE ' . implode(' AND ', $clauses)) : '';
    $sql = "
        SELECT a.id, a.meeting_id, m.title AS meeting_title, a.owner, a.task, a.due, a.done
        FROM action_items a
        JOIN meetings m ON m.id = a.meeting_id
        {$where}
        ORDER BY a.done ASC, CASE WHEN a.due = '' THEN 1 ELSE 0 END, a.due ASC, a.id DESC
        LIMIT 100
    ";
    $stmt = $pdo->prepare($sql);
    $stmt->execute($params);
    return $stmt->fetchAll();
}

function brieflocal_toggle_action(PDO $pdo, int $id, int $done): bool
{
    $cleanDone = $done ? 1 : 0;
    $stmt = $pdo->prepare('UPDATE action_items SET done = :done WHERE id = :id');
    return $stmt->execute([':done' => $cleanDone, ':id' => $id]);
}

function brieflocal_add_meeting(
    PDO $pdo,
    string $title,
    string $transcript,
    string $brief = '',
    string $owner = '',
    string $task = '',
    string $due = ''
): int {
    $pdo->beginTransaction();
    try {
        $stmt = $pdo->prepare('
            INSERT INTO meetings (title, created_at, transcript, brief, structured, audio_seconds)
            VALUES (:title, :created_at, :transcript, :brief, :structured, 0.0)
        ');
        $stmt->execute([
            ':title'      => trim($title) !== '' ? trim($title) : 'Untitled meeting',
            ':created_at' => gmdate('Y-m-d H:i'),
            ':transcript' => trim($transcript),
            ':brief'      => trim($brief),
            ':structured' => '{}',
        ]);
        $meetingId = (int) $pdo->lastInsertId();

        $chunkStmt = $pdo->prepare('INSERT INTO chunks (meeting_id, idx, text) VALUES (:mid, 0, :text)');
        $chunkStmt->execute([
            ':mid'  => $meetingId,
            ':text' => trim($transcript . "\n" . $brief),
        ]);

        if (trim($task) !== '') {
            $actStmt = $pdo->prepare('
                INSERT INTO action_items (meeting_id, owner, task, due, done)
                VALUES (:mid, :owner, :task, :due, 0)
            ');
            $actStmt->execute([
                ':mid'   => $meetingId,
                ':owner' => trim($owner),
                ':task'  => trim($task),
                ':due'   => trim($due),
            ]);
        }

        $pdo->commit();
        return $meetingId;
    } catch (Throwable $e) {
        $pdo->rollBack();
        throw $e;
    }
}

function e(mixed $value): string
{
    return htmlspecialchars((string) $value, ENT_QUOTES, 'UTF-8');
}
