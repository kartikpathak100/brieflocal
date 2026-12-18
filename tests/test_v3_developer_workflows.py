"""Tests for hybrid semantic+FTS5 search, decision diffs, evidence guardrails, glossary, vault sync, exporter, watcher, and MCP v0.4."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from brieflocal import cli, exporter, glossary, mcp_server, structured, vault, watcher
from brieflocal.memory import MeetingMemory


def test_hybrid_semantic_search_and_overdue_actions(tmp_path: Path) -> None:
    mem = MeetingMemory(tmp_path / "memory.db")
    m1 = mem.add_meeting(
        title="Platform Retention & Storage",
        transcript="Priya: All failed delivery callbacks are stored for 30 days TTL before purge under our archive guideline.",
        structured={
            "summary": "30-day TTL on failed delivery callbacks.",
            "decisions": ["Keep callbacks archived for 30 days before purge"],
            "action_items": [
                {"owner": "Priya", "task": "Configure 30-day TTL purge job", "due": "2026-12-10"},
                {"owner": "Dev", "task": "Audit future quarterly SLA", "due": "2026-12-28"},
            ],
        },
        created_at="2026-12-08 10:00",
    )
    mem.add_meeting(
        title="Office Snacks Sync",
        transcript="Kabir: Let's order sparkling water and espresso beans for Friday.",
        structured={"summary": "Snacks ordered.", "decisions": ["Order sparkling water"]},
        created_at="2026-12-09 11:00",
    )

    # Semantic paraphrase ("webhook retention policy" -> "callbacks stored 30 days TTL archive guideline")
    sem_hits = mem.search("webhook retention policy", k=2, mode="semantic")
    assert len(sem_hits) >= 1
    assert sem_hits[0].meeting_id == m1
    assert sem_hits[0].match_type == "semantic"

    hyb_hits = mem.search("webhook retention policy", k=2, mode="hybrid")
    assert hyb_hits[0].meeting_id == m1

    overdue = mem.open_action_items(overdue_only=True, reference_date="2026-12-19")
    assert len(overdue) == 1
    assert overdue[0]["owner"] == "Priya"
    assert overdue[0]["due_iso"] == "2026-12-10"
    assert overdue[0]["is_overdue"] is True


def test_decision_history_reversal_and_evidence_guardrails(tmp_path: Path) -> None:
    mem = MeetingMemory(tmp_path / "memory.db")
    t1 = "[01:12] Rohan: We approved enabling live telemetry charts for Friday launch."
    t2 = "[04:45] Rohan: Actually, disable the live telemetry charts for Friday launch to protect latency."

    s1 = structured.anchor_evidence(
        {
            "decisions": ["Enable live telemetry charts for Friday launch"],
            "action_items": [{"owner": "Priya (Frontend)", "task": "Enable telemetry charts (by Friday)", "due": "Friday"}],
        },
        t1,
    )
    s2 = structured.anchor_evidence(
        {
            "decisions": ["Disable live telemetry charts for Friday launch to protect latency"],
            "action_items": [{"owner": "Priya", "task": "Disable telemetry charts", "due": "Friday"}],
        },
        t2,
    )

    mem.add_meeting("Launch Planning W1", t1, structured=s1, created_at="2026-12-05 09:00")
    mem.add_meeting("Launch Triage W2", t2, structured=s2, created_at="2026-12-12 09:00")

    hist = mem.get_decision_history("telemetry charts")
    assert hist["count"] == 2
    assert hist["has_reversal"] is True
    assert hist["timeline"][1]["changed_from"] == "Enable live telemetry charts for Friday launch"
    assert hist["timeline"][1]["timestamp"] == "04:45"
    assert hist["timeline"][1]["verified"] if "verified" in hist["timeline"][1] else hist["timeline"][1]["quote"] != ""

    # Deduplication, owner normalization & fabricated quote flagging
    deduped = structured._postprocess_structured(
        {
            "decisions": ["Ship core first"],
            "action_items": [
                {"owner": "Priya (Frontend)", "task": "Disable telemetry flag on staging (by Friday)", "due": ""},
                {"owner": "priya", "task": "Disable telemetry flag on staging", "due": "Friday"},
            ],
        },
        "Priya: I will disable telemetry flag on staging before Friday.",
    )
    assert len(deduped["action_items"]) == 1
    assert deduped["action_items"][0]["owner"] == "Priya"
    assert deduped["action_items"][0]["due"] == "Friday"

    flagged = structured.anchor_evidence(
        {
            "decisions": ["Ship core first"],
            "evidence": [{"kind": "decision", "text": "Ship core first", "quote": "Hallucinated sentence never spoken"}],
        },
        "Priya: Keep core service live.",
    )
    assert flagged["evidence"][0]["verified"] is False
    assert flagged["evidence"][0]["confidence"] == "low"
    assert flagged["grounding"]["verified"] is False


def test_glossary_vault_sync_exporter_and_watcher(tmp_path: Path) -> None:
    # Build mock repo with src files and git branch
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "webhook_router.py").write_text("# handler\n", encoding="utf-8")
    (repo / ".git" / "refs" / "heads").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/feat/webhook-ttl\n", encoding="utf-8")
    (repo / ".git" / "refs" / "heads" / "feat").mkdir(parents=True)
    (repo / ".git" / "refs" / "heads" / "feat" / "webhook-ttl").write_text("0" * 40 + "\n", encoding="utf-8")

    vocab = tmp_path / "vocab.json"
    vocab.write_text(
        json.dumps({"terms": ["ULPIN", "zstd"], "aliases": {"ul pin": "ULPIN", "z standard": "zstd"}}),
        encoding="utf-8",
    )

    gl = glossary.build_glossary(repo, vocab)
    assert "src/webhook_router.py" in gl.files
    assert "feat/webhook-ttl" in gl.branches

    fixed, fixes = glossary.fix_transcript_typos("Priya: Check ul pin payload compression with z standard in webhook_router.py.", gl)
    assert "ULPIN" in fixed and "zstd" in fixed
    assert len(fixes) >= 2

    linked = glossary.link_entities(
        {
            "summary": "Review webhook_router.py on feat/webhook-ttl for ULPIN payloads",
            "blockers": [],
            "decisions": ["Compress payloads with zstd"],
            "action_items": [{"owner": "Priya", "task": "Patch webhook_router.py before Friday", "due": "Friday"}],
            "risks": [],
        },
        gl,
    )
    assert linked["action_items"][0]["linked_files"] == ["src/webhook_router.py"]
    assert "feat/webhook-ttl" in linked["linked_entities"]["branches"]
    assert "ULPIN" in linked["linked_entities"]["terms"]

    # Watcher + VTT & SRT parsing
    drop_dir = tmp_path / "recordings"
    drop_dir.mkdir()
    vtt_file = drop_dir / "sync-call.vtt"
    vtt_file.write_text(
        "WEBVTT\n\n"
        "00:00:05.000 --> 00:00:10.000\n"
        "<v Priya>Database timeout caused 504 on webhook_router.py using z standard.</v>\n\n"
        "00:00:11.000 --> 00:00:15.000\n"
        "<v Rohan>Agreed — Priya will patch webhook_router.py by Friday.</v>\n",
        encoding="utf-8",
    )
    srt_file = drop_dir / "quick-followup.srt"
    srt_file.write_text(
        "1\n00:01:02,000 --> 00:01:05,000\nDev: Dev will update ul pin docs by tomorrow.\n",
        encoding="utf-8",
    )

    mem = MeetingMemory(tmp_path / "watch.db")
    vault_dir = tmp_path / "vault"
    first_scan = watcher.scan_once(drop_dir, mem=mem, glossary=gl, export_md=True, vault_dir=vault_dir)
    assert len(first_scan) == 2
    assert any("zstd" in row["structured"]["summary"] or "zstd" in str(row["typo_fixes"]) for row in first_scan)

    # Re-scanning unchanged folder skips everything
    second_scan = watcher.scan_once(drop_dir, mem=mem, glossary=gl, export_md=True, vault_dir=vault_dir)
    assert second_scan == []

    # Vault sync writes INDEX.md & wiki-links
    sync_res = vault.sync_vault(mem, vault_dir=vault_dir)
    assert sync_res["exported_count"] == 2
    idx_text = Path(sync_res["index_path"]).read_text(encoding="utf-8")
    assert "[[" in idx_text
    md_text = Path(sync_res["files"][0]).read_text(encoding="utf-8")
    assert "## Links" in md_text and "[[@" in md_text

    # Exporters (TODO.md idempotent + gh preview + Linear payload)
    items = mem.open_action_items()
    todo_file = tmp_path / "TODO.md"
    todo_res1 = exporter.export_todo_md(items, todo_file)
    assert todo_res1["added"] >= 2
    todo_res2 = exporter.export_todo_md(items, todo_file)
    assert todo_res2["added"] == 0 and todo_res2["skipped"] == todo_res1["added"]

    gh_cmds = exporter.create_github_issues(items, repo="kartikpathak100/brieflocal", labels=["meeting"], apply=False)
    assert gh_cmds and gh_cmds[0]["executed"] is False
    assert gh_cmds[0]["command"][:3] == ["gh", "issue", "create"]

    lin = exporter.export_linear_payload(items, team_key="CORE")
    assert lin and lin[0]["teamKey"] == "CORE"


def test_mcp_resources_meeting_uris_and_cli_v3(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "cli_v3.db"
    mem = MeetingMemory(db_path)
    mid = mem.add_meeting(
        title="Cache Review",
        transcript="[02:10] Priya: Keep webhook retention at 30 days TTL.\nPriya: Priya will enforce TTL by 2026-12-01.",
        structured={
            "summary": "Keep 30-day webhook retention TTL.",
            "decisions": ["Keep webhook retention at 30 days TTL"],
            "action_items": [{"owner": "Priya", "task": "Enforce TTL", "due": "2026-12-01"}],
            "evidence": [
                {
                    "kind": "decision",
                    "text": "Keep webhook retention at 30 days TTL",
                    "quote": "[02:10] Priya: Keep webhook retention at 30 days TTL.",
                    "timestamp": "02:10",
                    "confidence": "high",
                    "verified": True,
                }
            ],
        },
        created_at="2026-11-28 10:00",
    )

    # MCP resources/templates/list, meeting://latest, meeting://{id}/transcript, list_open_actions, get_decision_history
    tmpl = mcp_server.handle(mem, {"jsonrpc": "2.0", "id": 1, "method": "resources/templates/list"})
    assert tmpl is not None
    assert {t["uriTemplate"] for t in tmpl["result"]["resourceTemplates"]} == {
        "meeting://{id}",
        "meeting://{id}/transcript",
    }

    latest = mcp_server.handle(mem, {"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": "meeting://latest"}})
    assert latest is not None and json.loads(latest["result"]["contents"][0]["text"])["id"] == mid

    raw_tr = mcp_server.handle(
        mem,
        {"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": f"meeting://{mid}/transcript"}},
    )
    assert raw_tr is not None and raw_tr["result"]["contents"][0]["mimeType"] == "text/plain"
    assert "Keep webhook retention" in raw_tr["result"]["contents"][0]["text"]

    ov_call = mcp_server.handle(
        mem,
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "list_open_actions", "arguments": {"overdue_only": True, "reference_date": "2026-12-19"}},
        },
    )
    assert len(json.loads(ov_call["result"]["content"][0]["text"])) == 1  # type: ignore[index]

    hist_call = mcp_server.handle(
        mem,
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "get_decision_history", "arguments": {"topic": "retention"}}},
    )
    hist_json = json.loads(hist_call["result"]["content"][0]["text"])  # type: ignore[index]
    assert hist_json["count"] == 1 and hist_json["timeline"][0]["timestamp"] == "02:10"

    # CLI v3 commands: history, actions --overdue, sync-vault, export --format linear
    assert cli.main(["history", "retention", "--json", "--db", str(db_path)]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 1

    assert cli.main(["actions", "--overdue", "--ref-date", "2026-12-19", "--json", "--db", str(db_path)]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1

    vault_dir = tmp_path / "cli_vault"
    assert cli.main(["sync-vault", "--vault", str(vault_dir), "--json", "--db", str(db_path)]) == 0
    assert json.loads(capsys.readouterr().out)["exported_count"] == 1

    assert cli.main(["export", "--format", "linear", "--team-key", "OPS", "--json", "--db", str(db_path)]) == 0
    assert json.loads(capsys.readouterr().out)[0]["teamKey"] == "OPS"

    # Confirm lightweight CLI remains Flet/MLX free
    project_root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from brieflocal import cli; cli.main(['history', 'retention', '--json', '--db', "
            + repr(str(db_path))
            + "]); assert 'flet' not in sys.modules and 'mlx' not in sys.modules",
        ],
        cwd=str(project_root),
        env={"PYTHONPATH": str(project_root / "src")},
        check=True,
    )
