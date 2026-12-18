"""Unit tests for the 2-pass turn-chunked summarization pipeline and grounding check."""

from __future__ import annotations

import json

from brieflocal.llm_engine import WORKFLOW_MODES
from brieflocal.pipeline import (
    _PASS1_PROMPT,
    GroundingReport,
    _coerce_pass1_record,
    _fallback_extract_chunk,
    count_speaker_turns,
    extract_speakers,
    count_speaker_turns,
    extract_speakers,
    format_risk_radar_output,
    ground_check,
    merge_and_deduplicate,
    pass1_extract_chunk,
    render_grounded_brief,
    run_two_pass_pipeline,
    segment_by_speaker_turns,
)


def test_segment_by_speaker_turns_preserves_labels_and_overlap() -> None:
    lines = [f"Speaker{i % 4}: Point number {i} about the API launch." for i in range(34)]
    transcript = "\n".join(lines)

    assert count_speaker_turns(transcript) == 34
    assert extract_speakers(transcript) == ["Speaker0", "Speaker1", "Speaker2", "Speaker3"]

    chunks = segment_by_speaker_turns(transcript, max_turns=16, overlap_turns=3)
    assert len(chunks) >= 3
    for chunk in chunks:
        chunk_lines = chunk.splitlines()
        assert 1 <= len(chunk_lines) <= 16
        assert all(ln.startswith("Speaker") and ":" in ln for ln in chunk_lines)
    # Overlap preserved between chunk 0 tail and chunk 1 head
    assert chunks[0].splitlines()[-1] in chunks[1]


def test_merge_and_deduplicate_drops_near_duplicates() -> None:
    rec1 = {
        "root_causes": ["Two unindexed joins on the activity table spike query times to 4.2s."],
        "partial_workarounds": ["Redis cache only dropped latency to 1.8s."],
        "final_decisions": ["Roll out in two phases: core tomorrow at 9 AM, analytics Monday morning."],
        "action_items": [
            {"owner": "Priya", "task": "Toggle off telemetry feature flag on staging", "deadline": "3 minutes"},
        ],
    }
    rec2 = {
        "root_causes": ["Two unindexed joins on the activity table spike query times to 4.2s"],
        "partial_workarounds": [],
        "final_decisions": ["Roll out in two phases: core tomorrow at 9 AM, analytics Monday morning"],
        "action_items": [
            {"owner": "Priya", "task": "Toggle off telemetry feature flag on staging", "deadline": "none"},
            {"owner": "Dev", "task": "Prepare index migration script", "deadline": "Friday night"},
        ],
    }

    merged, dups = merge_and_deduplicate([rec1, rec2])
    assert dups == 3
    assert len(merged["root_causes"]) == 1
    assert len(merged["final_decisions"]) == 1
    assert len(merged["action_items"]) == 2


def test_ground_check_strips_fake_roles_and_clears_hallucinated_deadlines() -> None:
    raw_transcript = (
        "Priya: Marketing queued the email blast for 9 AM tomorrow.\n"
        "Dev: I'll start prepping the index migration script so it's ready to run Friday night.\n"
        "Priya: Give me three minutes to kill the flag on staging.\n"
        "Rohan: See you in the client room in five."
    )
    merged = {
        "root_causes": ["Unindexed joins on activity table"],
        "partial_workarounds": ["Redis cache only reached 1.8s"],
        "final_decisions": ["Phased rollout: core tomorrow, analytics Monday"],
        "action_items": [
            {"owner": "Priya (Marketing)", "task": "Kill telemetry feature flag on staging", "deadline": "3 minutes"},
            {"owner": "Dev", "task": "Prep index migration script", "deadline": "Thursday evening"},
            {"owner": "GhostPerson", "task": "Phantom task", "deadline": "5 PM"},
        ],
    }

    grounded, report = ground_check(merged, raw_transcript, chunks_processed=1, duplicates_removed=0)
    assert report.speakers_detected == ["Priya", "Dev", "Rohan"]
    assert report.ungrounded_owners_dropped == 1
    assert report.ungrounded_deadlines_cleared == 2

    items = grounded["action_items"]
    assert items[0]["owner"] == "Priya"
    assert items[0]["deadline"] == "3 minutes"
    assert items[1]["owner"] == "Dev"
    assert items[1]["deadline"] == "none"  # "Thursday evening" cleared
    assert items[2]["owner"] == "Unassigned"
    assert items[2]["deadline"] == "none"  # "5 PM" cleared


def test_run_two_pass_pipeline_end_to_end_with_mock_llm() -> None:
    transcript = (
        "Rohan: What is breaking right now?\n"
        "Dev: Unindexed joins on the activity table spike latency to 4.2s; Redis only got it to 1.8s.\n"
        "Priya: I can toggle the telemetry feature flag off in three minutes.\n"
        "Kabir: We spin it as a two-phase rollout: core tomorrow 9 AM, analytics Monday morning.\n"
        "Dev: I will prep the index migration script for Friday night.\n"
        "Rohan: Verify before the client room in five."
    )

    def mock_complete(prompt: str, system: str = "", prefill: str = "", max_tokens: int = 400, temperature: float = 0.0) -> str:
        if prefill.startswith('{"root_causes"'):
            return json.dumps(
                {
                    "root_causes": ["Two unindexed joins on the activity table triggered by 30-day telemetry query (4.2s)."],
                    "partial_workarounds": ["Redis cache reduced latency only to 1.8s."],
                    "final_decisions": ["Disable telemetry widget via feature flag (~280ms); phased rollout tomorrow 9 AM & Monday morning."],
                    "action_items": [
                        {"owner": "Priya", "task": "Toggle telemetry feature flag off on staging", "deadline": "3 minutes"},
                        {"owner": "Dev", "task": "Prepare index migration script", "deadline": "Friday night"},
                    ],
                }
            )
        return "To stop 4.2s latency spikes, the team disabled the telemetry graph via feature flag for tomorrow's 9 AM launch and will release analytics Monday morning."

    brief, grounded, report = run_two_pass_pipeline(transcript, mock_complete)
    assert "### TL;DR" in brief
    assert "### Root Blocker" in brief
    assert "### Key Decisions" in brief
    assert "### Action Items" in brief
    assert "**Priya:**" in brief
    assert "**Dev:**" in brief
    assert report.chunks_processed == 1
    assert report.ungrounded_deadlines_cleared == 0
    assert "100% grounded" in report.badge_text()

    # Also exercise pass1_extract_chunk fallback if JSON is garbage
    fallback_rec = pass1_extract_chunk(transcript, lambda *a, **kw: "not valid json at all")
    assert len(fallback_rec["action_items"]) >= 1
    rendered = render_grounded_brief(grounded, complete_fn=None)
    assert "### TL;DR" in rendered


def test_multiword_speakers_and_continuation_lines() -> None:
    transcript = (
        "Priya Sharma: We need to lock the release branch.\n"
        "Also verify the migration script runs cleanly.\n"
        "Dr. Patel: Latency spiked after the 30 day telemetry export.\n"
        "Priya Sharma: I will run smoke checks before 9 AM."
    )
    assert count_speaker_turns(transcript) == 3
    assert extract_speakers(transcript) == ["Priya Sharma", "Dr. Patel"]

    chunks = segment_by_speaker_turns(transcript, max_turns=2, overlap_turns=1)
    assert len(chunks) == 2
    assert "Priya Sharma: We need to lock the release branch. Also verify the migration script runs cleanly." in chunks[0]
    assert chunks[1].startswith("Dr. Patel:")


def test_merge_and_deduplicate_upgrades_missing_deadline() -> None:
    rec1 = {
        "root_causes": [],
        "partial_workarounds": [],
        "final_decisions": [],
        "action_items": [
            {"owner": "Dev", "task": "Prepare index migration script for activity table", "deadline": "none"},
        ],
    }
    rec2 = {
        "root_causes": [],
        "partial_workarounds": [],
        "final_decisions": [],
        "action_items": [
            {"owner": "Dev", "task": "Prepare index migration script for activity table", "deadline": "Friday night"},
        ],
    }
    merged, dups = merge_and_deduplicate([rec1, rec2])
    assert dups == 1
    assert len(merged["action_items"]) == 1
    assert merged["action_items"][0]["deadline"] == "Friday night"


def test_ground_check_drops_claims_with_hallucinated_times_and_logs_issues() -> None:
    raw_transcript = (
        "Priya Sharma: We can ship phase 1 tomorrow at 9 AM.\n"
        "Dev: Redis only cut latency in half; unindexed joins are the real issue."
    )
    merged = {
        "root_causes": [
            "Unindexed joins are the real issue.",
            "Database failed Wednesday at 6 PM during stress test.",
        ],
        "partial_workarounds": ["Redis only cut latency in half."],
        "final_decisions": [
            "Ship phase 1 tomorrow at 9 AM.",
            "Hold security sign-off until Tuesday at 4:30 PM.",
        ],
        "action_items": [
            {"owner": "Priya Sharma (Release)", "task": "Ship phase 1", "deadline": "tomorrow at 9 AM"},
            {"owner": "Dev", "task": "Index activity joins", "deadline": "Monday"},
            {"owner": "Phantom User", "task": "Send deck", "deadline": "none"},
        ],
    }
    grounded, report = ground_check(merged, raw_transcript, chunks_processed=1, duplicates_removed=0)
    assert report.ungrounded_claims_dropped == 2
    assert report.ungrounded_deadlines_cleared == 1
    assert report.ungrounded_owners_dropped == 1
    assert len(grounded["root_causes"]) == 1
    assert "Wednesday" not in " ".join(grounded["root_causes"])
    assert len(grounded["final_decisions"]) == 1
    assert "Tuesday" not in " ".join(grounded["final_decisions"])
    assert grounded["action_items"][0]["owner"] == "Priya Sharma"
    assert grounded["action_items"][0]["deadline"] == "tomorrow at 9 AM"
    assert grounded["action_items"][1]["deadline"] == "none"
    assert grounded["action_items"][2]["owner"] == "Unassigned"
    assert len(report.grounding_issues) == 4
    assert "bad times" in report.badge_text()
    assert "bad owners" in report.badge_text()
    assert "bad claims" in report.badge_text()


def test_render_grounded_brief_replaces_hallucinated_tldr_deterministically() -> None:
    raw_transcript = (
        "Dev: Unindexed joins caused 4.2s query spikes.\n"
        "Priya: Disabling the telemetry widget tonight locks the release for 9 AM tomorrow."
    )
    grounded = {
        "root_causes": ["Unindexed joins caused 4.2s query spikes."],
        "partial_workarounds": [],
        "final_decisions": ["Disable telemetry widget tonight for the 9 AM tomorrow launch."],
        "action_items": [{"owner": "Priya", "task": "Disable telemetry widget", "deadline": "tonight"}],
    }
    report = GroundingReport(chunks_processed=1, speakers_detected=["Dev", "Priya"])

    def bad_tldr_llm(*args, **kwargs) -> str:
        return "The server crashed on Thursday at 7 PM and will resume Friday."

    rendered = render_grounded_brief(
        grounded,
        complete_fn=bad_tldr_llm,
        raw_text=raw_transcript,
        report=report,
    )
    assert report.tldr_fallback_used is True
    assert "Thursday" not in rendered
    assert "7 PM" not in rendered
    assert "Unindexed joins caused 4.2s query spikes." in rendered
    assert "TL;DR fallback" in report.badge_text()


def test_spoken_number_word_grounding() -> None:
    raw_transcript = (
        "Dev: The telemetry endpoint pulls 30 days of events.\n"
        "Priya: Give me 3 minutes to toggle the flag."
    )
    merged = {
        "root_causes": [],
        "partial_workarounds": [],
        "final_decisions": [],
        "action_items": [
            {"owner": "Dev", "task": "Paginate telemetry events", "deadline": "thirty days"},
            {"owner": "Priya", "task": "Toggle feature flag", "deadline": "three minutes"},
        ],
    }
    grounded, report = ground_check(merged, raw_transcript)
    assert report.ungrounded_deadlines_cleared == 0
    assert grounded["action_items"][0]["deadline"] == "thirty days"
    assert grounded["action_items"][1]["deadline"] == "three minutes"
    assert "100% grounded" in report.badge_text()


def test_pass1_json_trailing_comma_repair_and_empty_transcript() -> None:
    raw_json_with_trailing_comma = (
        '{"root_causes": ["Missing index on events.",], '
        '"partial_workarounds": [], '
        '"final_decisions": ["Ship tomorrow",], '
        '"action_items": [{"owner": "Dev", "task": "Add index", "deadline": "tomorrow",},],}'
    )
    rec = pass1_extract_chunk(
        "Dev: Missing index on events; I will add it tomorrow.",
        lambda *a, **kw: raw_json_with_trailing_comma,
    )
    assert rec["root_causes"] == ["Missing index on events."]
    assert rec["action_items"][0]["owner"] == "Dev"

    assert segment_by_speaker_turns("   \n\n  ") == []
    brief, grounded, report = run_two_pass_pipeline(
        "Plain unlabelled paragraph about fixing the API before launch.",
        lambda *a, **kw: "not json",
    )
    assert "### TL;DR" in brief
    assert report.chunks_processed == 1
    assert grounded["action_items"] == []


def test_render_grounded_brief_strips_duplicate_sections_from_tldr() -> None:
    grounded = {
        "root_causes": ["CSV import timed out after ~12 minutes at ~42,000 rows due to malformed created_at dates."],
        "partial_workarounds": [],
        "final_decisions": ["Switch parser to log/coerce bad rows before 2:00 PM."],
        "action_items": [{"owner": "Aarav", "task": "Push parser fix to staging", "deadline": "before 2:00 PM"}],
    }

    def noisy_tldr_llm(*args, **kwargs) -> str:
        return (
            "Malformed created_at dates timed out the CSV import at 42,000 rows. "
            "Aarav will push the parser fix to staging before 2:00 PM.\n\n"
            "### Root Blocker\n"
            "- CSV import timed out.\n\n"
            "### Key Decisions\n"
            "- Coerce bad rows.\n\n"
            "### Action Items\n"
            "- [ ] **Aarav:** Duplicate bullet"
        )

    rendered = render_grounded_brief(grounded, complete_fn=noisy_tldr_llm)
    assert rendered.count("### TL;DR") == 1
    assert rendered.count("### Root Blocker") == 1
    assert rendered.count("### Key Decisions") == 1
    assert rendered.count("### Action Items") == 1
    assert "Duplicate bullet" not in rendered


def test_coerce_pass1_promotes_action_dicts_and_blocks_raw_dict_leaks() -> None:
    malformed_json = json.dumps(
        {
            "root_causes": [{"cause": "Strict created_at date validation stalled CSV import at 42,000 rows."}],
            "partial_workarounds": [],
            "final_decisions": [
                {"owner": "Aarav", "task": "Test parser fix on staging copy and push", "deadline": "before 2:00 PM"},
                {"owner": "Neha", "task": ""},
                "{'owner': 'Ghost', 'task': 'Should never appear'}",
                "Use 1:30 PM cutoff to fall back to mock seed if staging fix slips.",
            ],
            "action_items": [
                {"owner": "Rohan", "task": "", "deadline": "before 3:00 PM"},
                {"owner": "Rohan", "task": "Double-check demo environment credentials", "deadline": "before 3:00 PM"},
            ],
        }
    )
    rec = pass1_extract_chunk(
        "Aarav: I'll test on staging and push before 2 PM.",
        lambda *a, **kw: malformed_json,
    )
    assert rec["root_causes"] == ["Strict created_at date validation stalled CSV import at 42,000 rows."]
    assert rec["final_decisions"] == ["Use 1:30 PM cutoff to fall back to mock seed if staging fix slips."]
    assert len(rec["action_items"]) == 2
    assert rec["action_items"][0]["owner"] == "Rohan"
    assert rec["action_items"][1]["owner"] == "Aarav"

    rendered = render_grounded_brief(rec, complete_fn=None)
    assert "{" not in rendered
    assert "}" not in rendered
    assert "{'owner'" not in rendered


def test_ground_check_filters_housekeeping_pace_notes_and_normalizes_zero_minutes() -> None:
    raw_transcript = (
        "Neha: Keep this quick since the demo is at 4 PM.\n"
        "Aarav: I'll push the parser fix to staging before 2 PM, with a 1 PM check.\n"
        "Rohan: I'll verify demo credentials before 3 PM."
    )
    merged = {
        "root_causes": [],
        "partial_workarounds": [],
        "final_decisions": [],
        "action_items": [
            {"owner": "Aarav", "task": "Keep this quick since the demo is at 4 PM", "deadline": "4:00 PM"},
            {"owner": "Aarav", "task": "Push parser fix to staging", "deadline": "before 2:00 PM"},
            {"owner": "Aarav", "task": "Mock seed cutoff check", "deadline": "1:30 PM"},
            {"owner": "Rohan", "task": "Verify demo credentials", "deadline": "before 3:00 PM"},
        ],
    }
    grounded, report = ground_check(merged, raw_transcript)
    owners_tasks = [(a["owner"], a["task"], a["deadline"]) for a in grounded["action_items"]]
    assert ("Aarav", "Keep this quick since the demo is at 4 PM", "4:00 PM") not in owners_tasks
    assert ("Aarav", "Push parser fix to staging", "before 2:00 PM") in owners_tasks
    assert ("Rohan", "Verify demo credentials", "before 3:00 PM") in owners_tasks
    # 1:30 PM must NOT falsely match "1 PM" in raw_transcript
    assert ("Aarav", "Mock seed cutoff check", "none") in owners_tasks
    assert report.ungrounded_claims_dropped == 1
    assert report.ungrounded_deadlines_cleared == 1


def test_csv_timeout_transcript_end_to_end_and_fallback_root_blocker() -> None:
    transcript = (
        "Neha: Keep this quick since the demo is at 4 PM.\n"
        "Aarav: The CSV import timed out after 12 minutes at 42,000 rows due to malformed created_at dates under strict validation.\n"
        "Aarav: I will switch the parser to log and coerce bad rows, test on a staging copy, and push to staging before 2 PM, with a 1:30 PM fallback check to a mock seed.\n"
        "Meera: I'll test the admin dashboard after Aarav pings me and prep demo talking points on quarantined bad rows.\n"
        "Rohan: I'll double-check demo environment credentials after lunch and before 3 PM."
    )

    fallback = _fallback_extract_chunk(transcript)
    assert any("timed out" in rc.lower() and "42,000" in rc for rc in fallback["root_causes"])
    assert not any("keep this quick" in a["task"].lower() for a in fallback["action_items"])

    def mock_complete(prompt: str, system: str = "", prefill: str = "", max_tokens: int = 400, temperature: float = 0.0) -> str:
        if prefill.startswith('{"root_causes"'):
            return json.dumps(
                {
                    "root_causes": [
                        "CSV import timed out after 12 minutes at 42,000 rows due to malformed created_at dates under strict validation."
                    ],
                    "partial_workarounds": ["Fallback check to a mock seed at 1:30 PM if staging push slips."],
                    "final_decisions": [
                        "Switch parser to log and coerce bad rows; push to staging before 2:00 PM.",
                    ],
                    "action_items": [
                        {
                            "owner": "Aarav",
                            "task": "Switch parser to log/coerce bad rows, test on staging copy, and push to staging",
                            "deadline": "before 2:00 PM",
                        },
                        {
                            "owner": "Meera",
                            "task": "Test admin dashboard after Aarav pings her and prep demo talking points on quarantined bad rows",
                            "deadline": "none",
                        },
                        {
                            "owner": "Rohan",
                            "task": "Double-check demo environment credentials after lunch",
                            "deadline": "before 3:00 PM",
                        },
                    ],
                }
            )
        return (
            "Strict created_at validation timed out the CSV import after 12 minutes at 42,000 rows. "
            "Aarav will coerce bad rows and push to staging before 2:00 PM ahead of the 4:00 PM demo."
        )

    brief, grounded, report = run_two_pass_pipeline(transcript, mock_complete)
    assert brief.count("### Root Blocker") == 1
    assert brief.count("### Key Decisions") == 1
    assert brief.count("### Action Items") == 1
    assert "42,000 rows" in brief
    assert "**Aarav:**" in brief
    assert "**Meera:**" in brief
    assert "**Rohan:**" in brief
    assert "**Neha:**" not in brief
    assert "{" not in brief and "}" not in brief
    assert report.ungrounded_deadlines_cleared == 0
    assert report.ungrounded_owners_dropped == 0
    assert "100% grounded" in report.badge_text()


def test_coerce_pass1_rewrites_first_person_and_speaker_echoes() -> None:
    coerced = _coerce_pass1_record(
        {
            "root_causes": ["Nisha: Okay, look, strict CSV headers crashed on temp files."],
            "partial_workarounds": [],
            "final_decisions": ["Aarav: Okay, I'll switch the parser to coerce bad rows"],
            "action_items": [
                {"owner": "Nisha", "task": "I will update the header parser and temp cleanup", "deadline": "before 2 PM"}
            ],
        }
    )
    assert coerced is not None
    assert coerced["root_causes"][0].startswith("Strict CSV headers")
    assert not coerced["final_decisions"][0].startswith("Aarav:")
    assert not coerced["final_decisions"][0].lower().startswith("i'll")
    assert coerced["final_decisions"][0] == "Switch the parser to coerce bad rows"
    assert coerced["action_items"][0]["task"] == "Update the header parser and temp cleanup"


def test_pass1_backfills_missing_action_items_from_late_turns() -> None:
    transcript = (
        "Neha: Keep this quick since the demo is at 4 PM.\n"
        "Aarav: Strict header parsing failed on malformed CSV uploads.\n"
        "Nisha: I will patch the header normalization and remove temp files before 3 PM."
    )
    partial_json = json.dumps(
        {
            "root_causes": ["Strict header parsing failed on malformed CSV uploads."],
            "partial_workarounds": [],
            "final_decisions": ["Patch header normalization and clean up temp files."],
            "action_items": [],
        }
    )
    rec = pass1_extract_chunk(transcript, lambda *a, **kw: partial_json)
    assert len(rec["action_items"]) == 1
    assert rec["action_items"][0]["owner"] == "Nisha"
    assert not rec["action_items"][0]["task"].lower().startswith("i will")


def test_prompts_enforce_no_verbatim_copying_and_full_turn_scan() -> None:
    assert "Do NOT copy raw transcript lines verbatim" in _PASS1_PROMPT
    assert "VERY LAST speaker turn" in _PASS1_PROMPT
    for mode_id in ("executive_recap", "meeting_minutes", "action_items"):
        sys_p = WORKFLOW_MODES[mode_id].system_prompt
        assert "Do NOT copy raw transcript lines verbatim" in sys_p
        assert "very last speaker turn" in sys_p.lower()


def test_risk_radar_prompt_rules_and_guardrail_formatter() -> None:
    risk_mode = WORKFLOW_MODES["risk_radar"]
    sys_p = risk_mode.system_prompt
    out_p = risk_mode.output_instruction
    assert "Strict separation from Action Items" in sys_p
    assert "Zero hallucinated risks" in sys_p
    assert "reduced from 90 days to 30 days" in sys_p
    assert "Dependency direction:" in sys_p
    assert "Rejected vs. accepted:" in sys_p
    assert "Before/after metrics:" in sys_p
    assert "Example of CORRECT classification" in sys_p
    assert "Boxing the dessert table trays (Elena) is waiting on Marco's frosted wedding cake." in sys_p
    assert "dashboard" not in sys_p.lower()
    assert "demo chart" not in sys_p.lower()
    assert "None noted." in out_p
    assert "<Blocked task or pending ask> is waiting on <blocker/owner>" in out_p

    raw_transcript = (
        "[00:24] Priya (Backend): Anything over 50 MB hits 30-second gateway timeout.\n"
        "[00:52] Dev (Infra/Backend): Load balancer kills worker pod at 1.8 GB RAM.\n"
        "[01:28] Dev (Infra/Backend): I can implement chunked streaming by Friday, December 25.\n"
        "[02:15] Priya (Backend): Disable old synchronous endpoint flag after rollout.\n"
        "[06:44] Meera (Platform): Arjun still owes the Q4 post-mortem doc link.\n"
    )
    noisy_md = (
        "### Root Blockers\n"
        "- Worker pod reads full 60 MB CSV into memory, hitting 1.8 GB RAM and load balancer kills worker pod.\n"
        "- Dev will implement chunked streaming by Friday, December 25 (by Friday, December 25)\n"
        "- {'raw': 'dict leak should be dropped'}\n\n"
        "### Root Blockers\n"
        "- Worker pod reads full 60 MB CSV into memory, hitting 1.8 GB RAM and load balancer kills worker pod.\n\n"
        "### Accepted Trade-Offs & Launch Risks\n"
        "- Disabling old synchronous endpoint flag after rollout risks mobile web fallback traffic (none)\n\n"
        "### Open Dependencies\n"
        "- Dev will implement chunked streaming by Friday, December 25\n"
        "- None\n"
    )
    cleaned = format_risk_radar_output(
        noisy_md,
        raw_text=raw_transcript,
        action_items=[{"owner": "Dev", "task": "Implement chunked streaming by Friday, December 25"}],
    )
    assert cleaned.count("### Root Blockers") == 1
    assert cleaned.count("### Accepted Trade-Offs & Launch Risks") == 1
    assert cleaned.count("### Open Dependencies") == 1
    assert "{'raw'" not in cleaned
    assert "(none)" not in cleaned.lower()
    assert "(by Friday, December 25)" not in cleaned
    # Dev's action item was stripped from BOTH Root Blockers and Open Dependencies
    assert "chunked streaming" not in cleaned
    assert "### Open Dependencies\n- None noted." in cleaned
    assert "Disabling old synchronous endpoint flag after rollout risks mobile web fallback traffic" in cleaned

    # Self-dependency and >2 consecutive identical 'waiting on' blocker-clause guardrails
    dep_md = (
        "### Root Blockers\n- None noted.\n\n"
        "### Accepted Trade-Offs & Launch Risks\n- None noted.\n\n"
        "### Open Dependencies\n"
        "- Pushing Android hotfix (Meera) is waiting on Meera's hotfix.\n"
        "- Updating QA sheet (Priya) is waiting on Dev's PR.\n"
        "- Wiring progress endpoint (Priya) is waiting on Dev's PR.\n"
        "- Running encoding smoke check (Rohan) is waiting on Dev's PR.\n"
    )
    dep_cleaned = format_risk_radar_output(dep_md, raw_text=raw_transcript)
    assert "waiting on Meera" not in dep_cleaned
    assert "Updating QA sheet (Priya) is waiting on Dev's PR." in dep_cleaned
    assert "Wiring progress endpoint (Priya) is waiting on Dev's PR." in dep_cleaned
    assert "Running encoding smoke check (Rohan) is waiting on Dev's PR." not in dep_cleaned


def test_risk_radar_postpass_regex_and_topic_grounding() -> None:
    transcript = (
        "[00:24] Priya (Backend): Anything over 50 MB hits 30-second gateway timeout.\n"
        "[00:52] Dev (Infra/Backend): Load balancer kills worker pod at 1.8 GB RAM on 60 MB CSV.\n"
        "[01:28] Dev (Infra/Backend): We'll switch to chunked streaming by Friday.\n"
        "[06:16] Priya (Backend): Is the billing export timezone bug fixed or left on UTC until Q1?\n"
        "[06:44] Meera (Platform): Arjun still owes Meera the Q4 post-mortem doc link.\n"
    )
    noisy = (
        "### Root Blockers\n"
        "- Worker pod hits 1.8 GB RAM on 60 MB CSV; load balancer kills pod.\n"
        "- Migrating legacy Oracle payroll cluster to Kubernetes before Q3 audit.\n\n"
        "### Accepted Trade-Offs & Launch Risks\n"
        "- Outdoor tasting: using paper plates to avoid hauling porcelain before Monday.\n"
        "- Chunked streaming may introduce delays during rollout.\n"
        "- Billing export timezone bug left on UTC until Q1.\n\n"
        "### Open Dependencies\n"
        "- Boxing the dessert table trays (Elena) is waiting on Marco's frosted wedding cake.\n"
        "- Arjun still owes Meera the Q4 post-mortem doc link.\n"
    )
    out = format_risk_radar_output(noisy, raw_text=transcript)
    # Few-shot bakery leaks dropped
    assert "paper plates" not in out.lower()
    assert "porcelain" not in out.lower()
    assert "elena" not in out.lower()
    assert "wedding cake" not in out.lower()
    # Unmentioned speculative caveat dropped
    assert "may introduce delays" not in out.lower()
    # Off-topic hallucination dropped
    assert "oracle payroll" not in out.lower()
    assert "kubernetes" not in out.lower()
    # Legitimate transcript-grounded items preserved
    assert "Worker pod hits 1.8 GB RAM on 60 MB CSV; load balancer kills pod." in out
    assert "Billing export timezone bug left on UTC until Q1." in out
    assert "Arjun still owes Meera the Q4 post-mortem doc link." in out


def test_timestamped_role_turns_chunking_cross_dedup_and_24h_times() -> None:
    turns = [
        "[00:00] Arjun (PM): Eight agenda items today.",
        "[02:15] Dev (Infra/Backend): Primary RDS hit max_connections 500 four times causing API 500s.",
        "[08:20] Dev (Infra/Backend): Deploying PgBouncer on staging by Wednesday, December 23.",
        "[13:15] Siddharth (Mobile): Field ops reported 14 offline sync overwrite cases.",
        "[21:30] Arjun (PM): Third item is Enterprise SSO SAML cert expiry on Jan 17 at 00:00 UTC.",
        "[26:15] Sneha (CS/Ops): Sneha is on PTO Dec 24 through Dec 29; Kabir handles swaps.",
        "[29:45] Meera (Platform): Cloudflare image bill jumped to $1,180; keep /blog/* excluded.",
        "[36:25] Priya (Backend): Switch billing invoice PDF to decimal.js after Dec 31.",
        "[45:05] Meera (Platform): Run HNSW index rebuild on comments tonight at 02:00 UTC.",
        "[51:30] Siddharth (Mobile): Fix Step 3 onboarding modal above the fold by Dec 24.",
        "[53:20] Meera (Platform): Sunday Dec 27 08:00 to 20:00 UTC primary on-call is uncovered.",
        "[56:30] Priya (Backend): Arjun still owes the signed NDA for the logistics beta customer.",
        "[58:40] Arjun (PM): Announcing soft freeze on new analytics cron jobs until Dev approves.",
    ]
    # Pad with realistic long context lines so char-based chunking produces >= 3 chunks
    transcript = "\n".join(turns + [f"[{30 + i}:00] Dev (Infra/Backend): " + ("detail " * 80) for i in range(18)])
    assert count_speaker_turns(transcript) == len(turns) + 18
    speakers = extract_speakers(transcript)
    for name in ("Arjun", "Dev", "Siddharth", "Sneha", "Meera", "Priya"):
        assert name in speakers

    chunks = segment_by_speaker_turns(transcript)
    assert len(chunks) >= 3
    assert "[00:00]" in chunks[0]
    assert "[58:40]" in chunks[0] or any("[58:40]" in c for c in chunks)

    # Cross-section dedup drops final_decisions duplicates of action_items
    merged, dups = merge_and_deduplicate(
        [
            {
                "root_causes": ["Comments HNSW index rebuild silently failed out of disk space."],
                "partial_workarounds": [],
                "final_decisions": [
                    "Run HNSW index rebuild on comments tonight at 02:00 UTC",
                    "Keep /blog/* excluded from strict resize width allowlist.",
                ],
                "action_items": [
                    {
                        "owner": "Meera",
                        "task": "Run HNSW index rebuild on comments tonight at 02:00 UTC",
                        "deadline": "tonight at 02:00 UTC",
                    }
                ],
            }
        ]
    )
    assert dups >= 1
    assert len(merged["final_decisions"]) == 1
    assert "/blog/*" in merged["final_decisions"][0]

    # 24-hour UTC clock grounding allows both 02:00 UTC and 2:00 AM UTC
    grounded, report = ground_check(
        {
            "root_causes": [],
            "partial_workarounds": [],
            "final_decisions": ["HNSW rebuild runs at 2:00 AM UTC tonight."],
            "action_items": [],
        },
        raw_text=transcript,
        chunks_processed=len(chunks),
    )
    assert len(grounded["final_decisions"]) == 1
    assert report.ungrounded_claims_dropped == 0
