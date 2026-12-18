"""Tests for grounded structured extraction, extended memory queries, zero-config MCP, and lightweight CLI."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from brieflocal import cli, mcp_config, mcp_server, structured
from brieflocal.memory import MeetingMemory


def test_extract_grounded_structured_2pass_and_heuristic() -> None:
    transcript = (
        "Priya: Database latency hit 4.2s due to unindexed joins on the activity table.\n"
        "Dev: Redis cache only reduced latency to 1.8s.\n"
        "Rohan: Agreed — disable telemetry widget via feature flag for tomorrow launch and run index migration Friday night.\n"
        "Priya: I will disable the telemetry flag on staging before 3 PM.\n"
    )

    def mock_llm(_prompt: str, **_kw: object) -> str:
        return json.dumps(
            {
                "root_causes": [
                    "Unindexed joins on the activity table spiked latency to 4.2s.",
                    "Fabricated spike at 11:45 PM broke billing.",
                ],
                "partial_workarounds": ["Redis cache only reduced latency to 1.8s."],
                "final_decisions": [
                    "Disable the telemetry widget via feature flag for tomorrow launch and run index migration Friday night."
                ],
                "action_items": [
                    {"owner": "Priya (Frontend)", "task": "Disable telemetry flag on staging", "deadline": "before 3 PM"},
                    {"owner": "GhostOwner", "task": "Email board about Q4", "deadline": "Sunday at 9 AM"},
                ],
            }
        )

    grounded, method = structured.extract_grounded_structured(transcript, complete=mock_llm)
    assert method == "grounded-2pass"
    assert grounded["schema_version"] == structured.SCHEMA_VERSION
    assert any("Unindexed joins" in b for b in grounded["blockers"])
    assert not any("11:45 PM" in b for b in grounded["blockers"])
    assert grounded["partial_workarounds"] == ["Redis cache only reduced latency to 1.8s."]
    assert len(grounded["decisions"]) == 1
    assert grounded["action_items"][0]["owner"] == "Priya"
    assert grounded["action_items"][0]["due"] == "before 3 PM"
    # Ungrounded owner & Sunday 9 AM deadline get stripped cleanly
    assert grounded["action_items"][1]["owner"] == "Unassigned"
    assert grounded["action_items"][1]["due"] == ""
    assert grounded["grounding"]["verified"] is False
    assert grounded["grounding"]["ungrounded_owners_dropped"] == 1
    assert grounded["grounding"]["ungrounded_deadlines_cleared"] == 1
    assert grounded["grounding"]["ungrounded_claims_dropped"] == 1

    # Heuristic fallback also yields normalized schema v1.0
    heur, heur_method = structured.extract_grounded_structured(transcript, complete=None)
    assert heur_method == "heuristic"
    assert heur["schema_version"] == structured.SCHEMA_VERSION
    assert len(heur["blockers"]) >= 1
    assert len(heur["decisions"]) >= 1
    assert len(heur["action_items"]) >= 1


def test_memory_decisions_blockers_and_owner_actions(tmp_path: Path) -> None:
    mem = MeetingMemory(tmp_path / "memory.db")
    mid1 = mem.add_meeting(
        title="Checkout Hotfix",
        transcript="Dev: Webhook timeout caused 504 errors. Priya will patch gateway retries by tomorrow.",
        structured={
            "summary": "Patched webhook timeout.",
            "blockers": ["Load balancer stripped raw webhook body over 16 KB"],
            "decisions": ["Enable raw-body passthrough on webhook route"],
            "risks": ["Replay queue has 412 dead-letter events"],
            "action_items": [
                {"owner": "Priya", "task": "Patch gateway retries", "due": "tomorrow"},
                {"owner": "Dev", "task": "Verify dead-letter replay", "due": "Friday"},
            ],
        },
        created_at="2026-12-10 10:00",
    )

    priya_items = mem.open_action_items(owner="priya")
    assert len(priya_items) == 1
    assert priya_items[0]["owner"] == "Priya"
    assert priya_items[0]["meeting_id"] == mid1
    assert priya_items[0]["done"] is False

    mem.set_action_done(priya_items[0]["id"], True)
    assert mem.open_action_items(owner="priya") == []
    all_priya = mem.open_action_items(owner="priya", include_done=True)
    assert len(all_priya) == 1 and all_priya[0]["done"] is True

    decisions = mem.list_decisions(query="passthrough")
    assert len(decisions) == 1
    assert decisions[0]["meeting_id"] == mid1

    blockers = mem.list_blockers()
    assert len(blockers) == 2
    assert {b["kind"] for b in blockers} == {"blocker", "risk"}


def test_mcp_server_tools_and_resources(tmp_path: Path) -> None:
    mem = MeetingMemory(tmp_path / "memory.db")
    mid = mem.add_meeting(
        title="Infra Triage",
        transcript="Acme reported 504 timeout on export endpoint.",
        brief="### TL;DR\nFixed timeout.",
        structured={
            "summary": "Fixed export endpoint timeout.",
            "blockers": ["Unindexed activity table join"],
            "decisions": ["Paginate export endpoint"],
            "action_items": [{"owner": "Devon", "task": "Add composite index", "due": "Friday"}],
            "risks": ["Prod lock risk during migration"],
        },
    )

    init_resp = mcp_server.handle(mem, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None
    assert "resources" in init_resp["result"]["capabilities"]

    list_resp = mcp_server.handle(mem, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {
        "search_meetings",
        "list_action_items",
        "list_decisions",
        "list_blockers",
        "get_structured_brief",
        "get_meeting",
        "list_meetings",
    } <= tool_names

    sb_resp = mcp_server.handle(
        mem,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "get_structured_brief", "arguments": {"meeting_id": mid}},
        },
    )
    assert sb_resp is not None
    sb_data = json.loads(sb_resp["result"]["content"][0]["text"])
    assert sb_data["schema_version"] == "1.0"
    assert sb_data["blockers"] == ["Unindexed activity table join"]
    assert sb_data["decisions"] == ["Paginate export endpoint"]

    dec_resp = mcp_server.handle(
        mem,
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_decisions", "arguments": {}}},
    )
    assert len(json.loads(dec_resp["result"]["content"][0]["text"])) == 1  # type: ignore[index]

    blk_resp = mcp_server.handle(
        mem,
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "list_blockers", "arguments": {"query": "Unindexed"}}},
    )
    assert len(json.loads(blk_resp["result"]["content"][0]["text"])) == 1  # type: ignore[index]

    res_list = mcp_server.handle(mem, {"jsonrpc": "2.0", "id": 6, "method": "resources/list"})
    assert res_list is not None
    uris = {r["uri"] for r in res_list["result"]["resources"]}
    assert {"brieflocal://meetings", "brieflocal://action-items", "brieflocal://decisions", "brieflocal://blockers"} <= uris

    res_read = mcp_server.handle(
        mem,
        {"jsonrpc": "2.0", "id": 7, "method": "resources/read", "params": {"uri": "brieflocal://decisions"}},
    )
    assert res_read is not None
    read_data = json.loads(res_read["result"]["contents"][0]["text"])
    assert read_data[0]["decision"] == "Paginate export endpoint"


def test_mcp_config_install_preserve_and_uninstall(tmp_path: Path) -> None:
    cfg = tmp_path / "cursor" / "mcp.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        json.dumps({"mcpServers": {"existing_tool": {"command": "npx", "args": ["foo"]}}}),
        encoding="utf-8",
    )

    dry = mcp_config.install_mcp_config("cursor", config_path=cfg, dry_run=True)
    assert dry["written"] is False
    assert "brieflocal" not in json.loads(cfg.read_text(encoding="utf-8"))["mcpServers"]

    res = mcp_config.install_mcp_config("cursor", config_path=cfg, db_path=tmp_path / "mem.db")
    assert res["written"] is True
    saved = json.loads(cfg.read_text(encoding="utf-8"))
    assert "existing_tool" in saved["mcpServers"]
    assert "brieflocal" in saved["mcpServers"]
    assert "--db" in saved["mcpServers"]["brieflocal"]["args"]

    un = mcp_config.uninstall_mcp_config("cursor", config_path=cfg)
    assert un["removed"] is True
    after_un = json.loads(cfg.read_text(encoding="utf-8"))
    assert "existing_tool" in after_un["mcpServers"]
    assert "brieflocal" not in after_un["mcpServers"]

    bad_cfg = tmp_path / "broken.json"
    bad_cfg.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        mcp_config.install_mcp_config("claude", config_path=bad_cfg)


def test_cli_end_to_end_and_zero_gui_imports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "cli_mem.db"
    vault_dir = tmp_path / "vault"
    transcript_file = tmp_path / "standup.txt"
    transcript_file.write_text(
        "Priya: Database latency spiked due to unindexed joins.\n"
        "Rohan: Agreed — ship the core platform tomorrow and defer charts.\n"
        "Priya: Priya will disable the chart flag by tomorrow.\n",
        encoding="utf-8",
    )

    # 1. distill via stdin (--fast --json)
    monkeypatch.setattr(sys, "stdin", io.StringIO("Dev: Redis cache only masked timeout.\nDev will fix migration by Friday."))
    assert cli.main(["distill", "-", "--fast", "--json", "--db", str(db_path)]) == 0
    distill_out = json.loads(capsys.readouterr().out)
    assert distill_out["schema_version"] == "1.0"
    assert len(distill_out["action_items"]) >= 1

    # 2. ingest transcript + Markdown export
    assert (
        cli.main(
            [
                "ingest",
                str(transcript_file),
                "--fast",
                "--json",
                "--export-md",
                "--vault",
                str(vault_dir),
                "--db",
                str(db_path),
            ]
        )
        == 0
    )
    ingest_out = json.loads(capsys.readouterr().out)
    assert ingest_out["meeting_id"] >= 1
    assert Path(ingest_out["exported_markdown"]).exists()

    # 3. search, decisions, blockers, actions (--owner & --done), ask
    assert cli.main(["search", "unindexed", "--json", "--db", str(db_path)]) == 0
    assert len(json.loads(capsys.readouterr().out)) >= 1

    assert cli.main(["decisions", "--json", "--db", str(db_path)]) == 0
    assert len(json.loads(capsys.readouterr().out)) >= 1

    assert cli.main(["blockers", "--json", "--db", str(db_path)]) == 0
    assert len(json.loads(capsys.readouterr().out)) >= 1

    assert cli.main(["actions", "--owner", "Priya", "--json", "--db", str(db_path)]) == 0
    act_rows = json.loads(capsys.readouterr().out)
    assert len(act_rows) == 1
    assert cli.main(["actions", "--done", str(act_rows[0]["id"]), "--json", "--db", str(db_path)]) == 0
    assert json.loads(capsys.readouterr().out)["done"] is True

    assert cli.main(["ask", "What spiked latency?", "--fast", "--json", "--db", str(db_path)]) == 0
    ask_out = json.loads(capsys.readouterr().out)
    assert ask_out["backend"] == "extractive"
    assert len(ask_out["sources"]) >= 1

    # 4. mcp install --client print & --client cursor
    assert cli.main(["mcp", "install", "--client", "print"]) == 0
    print_cfg = json.loads(capsys.readouterr().out)
    assert "brieflocal" in print_cfg["mcpServers"]

    cursor_cfg = tmp_path / "mcp_cursor.json"
    assert cli.main(["mcp", "install", "--client", "cursor", "--config-path", str(cursor_cfg)]) == 0
    assert "brieflocal" in json.loads(cursor_cfg.read_text(encoding="utf-8"))["mcpServers"]
    capsys.readouterr()

    # 5. Subprocess guarantee: CLI imports zero heavy GUI/ML modules during lightweight usage
    project_root = Path(__file__).resolve().parents[1]
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from brieflocal import cli; cli.main(['mcp', 'install', '--client', 'print']); "
            "assert 'flet' not in sys.modules and 'mlx' not in sys.modules and 'faster_whisper' not in sys.modules",
        ],
        cwd=str(project_root),
        env={"PYTHONPATH": str(project_root / "src")},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "brieflocal" in probe.stdout
