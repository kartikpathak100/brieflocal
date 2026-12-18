<?php
declare(strict_types=1);

require_once __DIR__ . '/db.php';

header('Content-Type: application/json; charset=utf-8');
header('X-Content-Type-Options: nosniff');

try {
    $pdo = brieflocal_pdo();
    $method = $_SERVER['REQUEST_METHOD'] ?? 'GET';

    if ($method === 'GET') {
        $action = (string) ($_GET['action'] ?? 'stats');
        switch ($action) {
            case 'stats':
                echo json_encode(brieflocal_stats($pdo));
                break;

            case 'meetings':
                $q = (string) ($_GET['q'] ?? '');
                echo json_encode(['meetings' => brieflocal_meetings($pdo, $q)]);
                break;

            case 'actions':
                $owner = (string) ($_GET['owner'] ?? '');
                $includeDone = ((string) ($_GET['include_done'] ?? '0')) === '1';
                echo json_encode(['actions' => brieflocal_actions($pdo, $owner, $includeDone)]);
                break;

            default:
                http_response_code(400);
                echo json_encode(['error' => 'Unknown GET action']);
        }
        exit;
    }

    if ($method === 'POST') {
        $raw = file_get_contents('php://input');
        $payload = json_decode($raw ?: '', true);
        if (!is_array($payload)) {
            $payload = $_POST;
        }
        $action = (string) ($payload['action'] ?? '');

        if ($action === 'toggle_action') {
            $id = (int) ($payload['id'] ?? 0);
            $done = (int) ($payload['done'] ?? 0);
            if ($id <= 0) {
                http_response_code(400);
                echo json_encode(['error' => 'Invalid action_item id']);
                exit;
            }
            brieflocal_toggle_action($pdo, $id, $done);
            echo json_encode(['ok' => true, 'stats' => brieflocal_stats($pdo)]);
            exit;
        }

        if ($action === 'add_meeting') {
            $title = (string) ($payload['title'] ?? '');
            $transcript = (string) ($payload['transcript'] ?? '');
            if (trim($title) === '' || trim($transcript) === '') {
                http_response_code(400);
                echo json_encode(['error' => 'Title and transcript are required']);
                exit;
            }
            $id = brieflocal_add_meeting(
                $pdo,
                $title,
                $transcript,
                (string) ($payload['brief'] ?? ''),
                (string) ($payload['owner'] ?? ''),
                (string) ($payload['task'] ?? ''),
                (string) ($payload['due'] ?? '')
            );
            echo json_encode(['ok' => true, 'meeting_id' => $id, 'stats' => brieflocal_stats($pdo)]);
            exit;
        }

        http_response_code(400);
        echo json_encode(['error' => 'Unknown POST action']);
        exit;
    }

    http_response_code(405);
    echo json_encode(['error' => 'Method not allowed']);
} catch (Throwable $err) {
    http_response_code(500);
    echo json_encode(['error' => 'Database error', 'detail' => $err->getMessage()]);
}
