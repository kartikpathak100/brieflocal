"""Unit tests for the 2-pass turn-chunked summarization pipeline and grounding check."""

from __future__ import annotations

import json

from brieflocal.pipeline import (
    GroundingReport,
    count_speaker_turns,
    extract_speakers,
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
