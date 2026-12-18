<?php
declare(strict_types=1);

require_once __DIR__ . '/db.php';

$pdo = brieflocal_pdo();
$search = (string) ($_GET['q'] ?? '');
$ownerFilter = (string) ($_GET['owner'] ?? '');
$stats = brieflocal_stats($pdo);
$kpi = $stats['kpi'];
$workload = $stats['workload'];
$meetings = brieflocal_meetings($pdo, $search);
$actions = brieflocal_actions($pdo, $ownerFilter, true);
?>
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>BriefLocal — PHP &amp; SQL Companion Portal</title>
  <style>
    :root {
      --bg: #131314;
      --surface: #1e1f20;
      --surface-alt: #282a2c;
      --text: #e3e3e3;
      --muted: #c4c7c5;
      --subtle: #8e918f;
      --primary: #a8c7fa;
      --primary-ink: #062e6f;
      --emerald: #6dd58c;
      --active-bg: #004a77;
      --active-ink: #c2e7ff;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .wrap { max-width: 1080px; margin: 0 auto; padding: 32px 20px 64px; }
    .hero h1 {
      margin: 0 0 6px;
      font-size: 2rem;
      font-weight: 500;
      background: linear-gradient(90deg, #4e8ff7, #9b72cb, #d96570);
      -webkit-background-clip: text;
      color: transparent;
    }
    .hero p { margin: 0; color: var(--muted); font-size: 0.95rem; }
    .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin: 24px 0; }
    .grid-2 { display: grid; grid-template-columns: 1.35fr 1fr; gap: 16px; }
    @media (max-width: 820px) { .grid-2 { grid-template-columns: 1fr; } }
    .card { background: var(--surface); border-radius: 20px; padding: 20px; }
    .kpi-label { font-size: 0.78rem; color: var(--subtle); text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-value { font-size: 2rem; font-weight: 500; margin-top: 6px; }
    .section-title { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--subtle); margin: 0 0 12px; }
    .search-bar { display: flex; gap: 10px; margin-bottom: 16px; }
    input, textarea {
      width: 100%;
      background: var(--surface-alt);
      color: var(--text);
      border: 1px solid transparent;
      border-radius: 14px;
      padding: 10px 14px;
      font: inherit;
      outline: none;
    }
    input:focus, textarea:focus { border-color: #7cacf8; }
    button {
      background: var(--primary);
      color: var(--primary-ink);
      border: none;
      border-radius: 999px;
      padding: 10px 18px;
      font-weight: 600;
      cursor: pointer;
    }
    button.ghost { background: var(--surface-alt); color: var(--text); font-weight: 500; }
    .meeting { padding: 14px 16px; background: var(--surface-alt); border-radius: 16px; margin-bottom: 10px; }
    .meeting-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .pill { font-size: 0.75rem; padding: 3px 10px; border-radius: 999px; background: var(--active-bg); color: var(--active-ink); white-space: nowrap; }
    .meta { font-size: 0.8rem; color: var(--subtle); margin-top: 2px; }
    details { margin-top: 8px; font-size: 0.88rem; color: var(--muted); }
    summary { cursor: pointer; color: var(--primary); }
    .action-row { display: flex; align-items: flex-start; gap: 10px; padding: 10px 0; border-bottom: 1px solid #2b2d30; }
    .action-row:last-child { border-bottom: none; }
    .action-row input[type="checkbox"] { width: auto; margin-top: 4px; accent-color: var(--primary); }
    .done { text-decoration: line-through; color: var(--subtle); }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid #2b2d30; }
    th { color: var(--subtle); font-weight: 500; }
    .form-grid { display: grid; gap: 10px; margin-top: 10px; }
    .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .msg { font-size: 0.85rem; color: var(--emerald); min-height: 1.2em; margin-top: 6px; }
  </style>
</head>
<body>
  <div class="wrap">
    <header class="hero">
      <h1>BriefLocal SQL Portal</h1>
      <p>Local PHP 8 + PDO SQLite viewer &amp; tracker reading <code><?= e(brieflocal_db_path()) ?></code></p>
    </header>

    <section class="grid-4" id="kpis">
      <div class="card"><div class="kpi-label">Meetings</div><div class="kpi-value" id="kpi-meetings"><?= e($kpi['meeting_count']) ?></div></div>
      <div class="card"><div class="kpi-label">Open Actions</div><div class="kpi-value" id="kpi-open"><?= e($kpi['open_actions']) ?></div></div>
      <div class="card"><div class="kpi-label">Completed</div><div class="kpi-value" id="kpi-done"><?= e($kpi['completed_actions']) ?></div></div>
      <div class="card"><div class="kpi-label">Completion Rate</div><div class="kpi-value" id="kpi-pct"><?= e($kpi['completion_pct']) ?>%</div></div>
    </section>

    <div class="grid-2">
      <section class="card">
        <h2 class="section-title">Meetings &amp; SQL Search</h2>
        <form method="get" class="search-bar">
          <input type="text" name="q" value="<?= e($search) ?>" placeholder="Search title, brief, or transcript..." />
          <button type="submit">Search</button>
          <?php if ($search !== ''): ?>
            <a href="index.php"><button type="button" class="ghost">Reset</button></a>
          <?php endif; ?>
        </form>

        <?php if (!$meetings): ?>
          <p class="meta">No meetings saved yet. Add one on the right or ingest via BriefLocal CLI/Studio.</p>
        <?php else: ?>
          <?php foreach ($meetings as $m): ?>
            <article class="meeting">
              <div class="meeting-head">
                <strong><?= e($m['title']) ?></strong>
                <span class="pill"><?= e((int) $m['open_actions']) ?> open</span>
              </div>
              <div class="meta"><?= e($m['created_at']) ?> · <?= e(round((float) $m['audio_seconds'], 1)) ?>s audio</div>
              <details>
                <summary>View brief &amp; transcript</summary>
                <p><?= nl2br(e($m['brief'] !== '' ? $m['brief'] : $m['transcript'])) ?></p>
              </details>
            </article>
          <?php endforeach; ?>
        <?php endif; ?>
      </section>

      <div style="display:flex;flex-direction:column;gap:16px;">
        <section class="card">
          <h2 class="section-title">Action Items</h2>
          <?php if (!$actions): ?>
            <p class="meta">No action items yet.</p>
          <?php else: ?>
            <?php foreach ($actions as $a): ?>
              <label class="action-row">
                <input type="checkbox" data-id="<?= e($a['id']) ?>" <?= ((int) $a['done'] === 1) ? 'checked' : '' ?> onchange="toggleAction(this)" />
                <span class="<?= ((int) $a['done'] === 1) ? 'done' : '' ?>">
                  <strong><?= e($a['owner'] !== '' ? $a['owner'] : 'Unassigned') ?>:</strong>
                  <?= e($a['task']) ?>
                  <?php if ($a['due'] !== ''): ?>
                    <span class="meta"> (<?= e($a['due']) ?>)</span>
                  <?php endif; ?>
                  <div class="meta"><?= e($a['meeting_title']) ?></div>
                </span>
              </label>
            <?php endforeach; ?>
          <?php endif; ?>
        </section>

        <section class="card">
          <h2 class="section-title">Owner Workload (v_owner_workload)</h2>
          <table>
            <thead><tr><th>Owner</th><th>Open</th><th>Done</th><th>%</th></tr></thead>
            <tbody>
              <?php if (!$workload): ?>
                <tr><td colspan="4" class="meta">No data yet</td></tr>
              <?php else: ?>
                <?php foreach ($workload as $w): ?>
                  <tr>
                    <td><?= e($w['owner']) ?></td>
                    <td><?= e($w['open_actions']) ?></td>
                    <td><?= e($w['completed_actions']) ?></td>
                    <td><?= e($w['completion_pct']) ?>%</td>
                  </tr>
                <?php endforeach; ?>
              <?php endif; ?>
            </tbody>
          </table>
        </section>

        <section class="card">
          <h2 class="section-title">Quick Add Meeting (Transactional SQL)</h2>
          <form class="form-grid" onsubmit="return addMeeting(event)">
            <input name="title" required placeholder="Meeting title" />
            <textarea name="transcript" rows="3" required placeholder="Transcript excerpt..."></textarea>
            <div class="row-2">
              <input name="owner" placeholder="Action owner (optional)" />
              <input name="due" placeholder="Due YYYY-MM-DD (optional)" />
            </div>
            <input name="task" placeholder="Action item task (optional)" />
            <button type="submit">Save to SQLite</button>
            <div id="form-msg" class="msg"></div>
          </form>
        </section>
      </div>
    </div>
  </div>

  <script>
    function applyStats(stats) {
      if (!stats || !stats.kpi) return;
      document.getElementById('kpi-meetings').textContent = stats.kpi.meeting_count;
      document.getElementById('kpi-open').textContent = stats.kpi.open_actions;
      document.getElementById('kpi-done').textContent = stats.kpi.completed_actions;
      document.getElementById('kpi-pct').textContent = stats.kpi.completion_pct + '%';
    }

    async function toggleAction(el) {
      const res = await fetch('api.php', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({action: 'toggle_action', id: Number(el.dataset.id), done: el.checked ? 1 : 0})
      });
      const data = await res.json();
      if (data.ok) {
        el.nextElementSibling.classList.toggle('done', el.checked);
        applyStats(data.stats);
      }
    }

    async function addMeeting(ev) {
      ev.preventDefault();
      const fd = new FormData(ev.target);
      const body = Object.fromEntries(fd.entries());
      body.action = 'add_meeting';
      const res = await fetch('api.php', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body)
      });
      const data = await res.json();
      const msg = document.getElementById('form-msg');
      if (data.ok) {
        msg.textContent = 'Saved meeting #' + data.meeting_id + '. Reloading...';
        setTimeout(() => location.reload(), 450);
      } else {
        msg.textContent = data.error || 'Failed to save';
      }
      return false;
    }
  </script>
</body>
</html>
