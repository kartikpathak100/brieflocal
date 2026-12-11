"""Tests for BriefLocal v2: hardware auto-tuner, FTS5 meeting memory, structured extraction, vault export, MCP server, and local voice STT."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brieflocal import hardware, mcp_server, structured, vault
from brieflocal.memory import MeetingMemory, chunk_text, fts_query
from brieflocal.stt_engine import LocalSTTEngine
from brieflocal.voice_recorder import synthesize_sample_meeting_wav, validate_wav_info


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_hardware_autotuner_profiles() -> None:
    hw16 = hardware.HardwareProfile("Apple M2", 16.0, True, 100, True)
    plan16 = hardware.tune(hw16, ["4bit", "8bit"], ["tiny.en", "base.en"])
    assert plan16.llm_variant == "8bit"
    assert plan16.stt_model == "base.en"
    assert plan16.defer_heavy_jobs is False

    hw8 = hardware.HardwareProfile("Apple M1", 8.0, True, 90, True)
    plan8 = hardware.tune(hw8, ["4bit", "8bit"], ["tiny.en", "base.en"])
    assert plan8.llm_variant == "4bit"
    assert plan8.stt_model == "tiny.en"

    hw_low_batt = hardware.HardwareProfile("Apple M2", 16.0, False, 18, True)
    plan_batt = hardware.tune(hw_low_batt, ["4bit", "8bit"], ["tiny.en", "base.en"])
    assert plan_batt.llm_variant == "4bit"
    assert plan_batt.stt_model == "tiny.en"
    assert plan_batt.defer_heavy_jobs is True


def test_cross_meeting_memory_rag_and_action_items(tmp_path: Path) -> None:
    mem = MeetingMemory(tmp_path / "memory.db")
    assert chunk_text("") == []
    assert "acme" in fts_query("What did Acme promise?")

    m1 = mem.add_meeting(
        title="Acme Kickoff",
        transcript="Acme promised to sign the SOC2 addendum by Friday.",
        brief="### TL;DR\n- Acme SOC2 due Friday.",
        structured={"action_items": [{"owner": "Devon", "task": "Follow up on SOC2", "due": "Friday"}]},
        created_at="2026-11-20 10:00",
    )
    m2 = mem.add_meeting(
        title="Q3 Launch Sync",
        transcript="Priya confirmed auth gateway passed 12k RPS load tests.",
        brief="### TL;DR\n- Auth ready Tuesday.",
        structured={"action_items": [{"owner": "Priya", "task": "Deploy auth gateway", "due": "Tuesday"}]},
        created_at="2026-12-10 14:00",
    )
    assert len(mem.list_meetings()) == 2
    assert mem.get_meeting(m1) is not None

    hits = mem.search("SOC2 addendum")
    assert len(hits) >= 1
    assert hits[0].meeting_id == m1

    ans_ext = mem.ask("What happened with SOC2?", generate=None)
    assert ans_ext.backend == "extractive"
    assert "Acme Kickoff" in ans_ext.text

    ans_llm = mem.ask("What happened with SOC2?", generate=lambda prompt: "Acme must sign SOC2 [1].")
    assert ans_llm.backend == "llm"
    assert "[1]" in ans_llm.text

    open_items = mem.open_action_items()
    assert len(open_items) == 2
    mem.set_action_done(open_items[0]["id"], True)
    assert len(mem.open_action_items()) == 1

    assert mem.delete_meeting(m2) is True
    assert len(mem.list_meetings()) == 1
    mem.wipe_all()
    assert len(mem.list_meetings()) == 0


def test_structured_extraction_json_and_heuristic() -> None:
    raw = 'Here is JSON: {"summary": "Auth ready.", "decisions": ["Ship Tuesday"], "action_items": [{"owner": "Sarah", "task": "Send pricing copy", "due": "Thursday"}], "risks": ["SOC2 blocker"], "quotes": []}'
    parsed = structured.parse_json_output(raw)
    assert parsed is not None
    assert parsed["summary"] == "Auth ready."
    assert parsed["action_items"][0]["owner"] == "Sarah"

    res, method = structured.extract_structured(
        "Sarah will send updated pricing copy by Thursday. Legal still needs SOC2 addendum.",
        complete=None,
    )
    assert method == "heuristic"
    assert len(res["action_items"]) >= 1
    assert len(res["risks"]) >= 1


def test_obsidian_markdown_vault_export(tmp_path: Path) -> None:
    mem = MeetingMemory(tmp_path / "memory.db")
    mid = mem.add_meeting(
        title="Q3 Launch Sync",
        transcript="Priya confirmed auth gateway is ready.",
        brief="Ready for Tuesday.",
        structured={
            "summary": "Auth is ready for Tuesday deploy.",
            "decisions": ["Deploy Tuesday"],
            "action_items": [{"owner": "Sarah", "task": "Ship pricing FAQ", "due": "Thursday"}],
            "risks": ["SOC2 pending"],
            "quotes": ["Zero errors at 12k RPS"],
        },
        audio_seconds=27.6,
        created_at="2026-12-11 02:00",
    )
    m = mem.get_meeting(mid)
    assert m is not None
    out_path = vault.export_meeting(m, vault_dir=tmp_path / "vault")
    assert out_path.exists()
    content = out_path.read_text(encoding="utf-8")
    assert content.startswith("---")
    assert "tags: [meeting, brieflocal]" in content
    assert "- [ ] **Sarah**: Ship pricing FAQ (due Thursday)" in content


def test_mcp_server_jsonrpc_protocol(tmp_path: Path) -> None:
    mem = MeetingMemory(tmp_path / "memory.db")
    mid = mem.add_meeting(
        title="Client Sync",
        transcript="Acme requested SOC2 report.",
        structured={"action_items": [{"owner": "Devon", "task": "Send SOC2", "due": "Friday"}]},
    )

    init_resp = mcp_server.handle(mem, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None and "protocolVersion" in init_resp["result"]

    list_resp = mcp_server.handle(mem, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"search_meetings", "list_action_items", "get_meeting", "list_meetings"} <= names

    call_resp = mcp_server.handle(
        mem,
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "search_meetings", "arguments": {"query": "SOC2"}}},
    )
    assert call_resp is not None
    hits = json.loads(call_resp["result"]["content"][0]["text"])
    assert len(hits) == 1 and hits[0]["meeting_id"] == mid

    get_resp = mcp_server.handle(
        mem,
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_meeting", "arguments": {"meeting_id": mid}}},
    )
    assert get_resp is not None
    data = json.loads(get_resp["result"]["content"][0]["text"])
    assert data["title"] == "Client Sync"


@pytest.mark.skipif(
    not (PROJECT_ROOT / "models" / "whisper-tiny.en" / "model.bin").exists() or not Path("/usr/bin/say").exists(),
    reason="Local Whisper weights or macOS /usr/bin/say unavailable",
)
def test_local_spoken_wav_to_int8_whisper_stt(tmp_path: Path) -> None:
    wav_path = synthesize_sample_meeting_wav(
        tmp_path / "sample.wav",
        text="Priya confirmed the auth service is ready to deploy on Tuesday.",
    )
    info = validate_wav_info(wav_path)
    assert info["channels"] == 1
    assert info["sample_rate"] == 16000
    assert info["duration_sec"] > 1.0

    stt = LocalSTTEngine(models_dir=PROJECT_ROOT / "models")
    res = stt.transcribe_file(wav_path, model_id="tiny.en")
    assert res.word_count >= 5
    assert res.rtfx > 1.0
    assert "tuesday" in res.text.lower() or "deploy" in res.text.lower()
