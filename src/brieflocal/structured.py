"""Schema-enforced, grounded meeting extraction (summary, blockers, decisions, action items, risks, quotes).

Combines schema normalization with 2-pass turn-chunked grounding from `brieflocal.pipeline`
plus deterministic heuristic fallbacks so CLI scripts and MCP coding agents receive clean,
predictable JSON without hallucinated owners or deadlines.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from brieflocal.pipeline import (
    _looks_like_raw_dict,
    count_speaker_turns,
    extract_speakers,
    ground_check,
    merge_and_deduplicate,
    pass1_extract_chunk,
    segment_by_speaker_turns,
)

SCHEMA_VERSION = "1.0"
SCHEMA_KEYS = (
    "summary",
    "blockers",
    "partial_workarounds",
    "decisions",
    "action_items",
    "risks",
    "quotes",
)

PROMPT = (
    "<notes>\n{notes}\n</notes>\n\n"
    "Extract from <notes> as JSON with exactly these keys: "
    '"summary" (string, 1-2 sentences), '
    '"blockers" (list of root-cause blockers as strings), '
    '"partial_workarounds" (list of temporary/incomplete fixes as strings), '
    '"decisions" (list of finalized decision strings), '
    '"action_items" (list of {{"owner": string, "task": string, "due": string}}), '
    '"risks" (list of strings), "quotes" (list of short verbatim quotes). '
    "Use empty lists when nothing applies. Output JSON only."
)

_EMPTY_DUE = {"none", "null", "n/a", "na", "unspecified", ""}


def _clean_due(raw: Any) -> str:
    val = str(raw or "").strip()
    return "" if val.lower() in _EMPTY_DUE else val


def _dedupe_strs(items: Any) -> list[str]:
    if not isinstance(items, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for x in items:
        s = str(x).strip()
        if not s or _looks_like_raw_dict(s):
            continue
        key = s.lower()
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def _clean_actions(raw: Any) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for it in raw if isinstance(raw, list) else []:
        if isinstance(it, dict):
            task = str(it.get("task", "")).strip()
            if not task or _looks_like_raw_dict(task):
                continue
            owner = str(it.get("owner", "")).strip()
            due = _clean_due(it.get("due") if "due" in it else it.get("deadline", ""))
        elif isinstance(it, str) and it.strip() and not _looks_like_raw_dict(it):
            owner, task, due = "", it.strip(), ""
        else:
            continue
        sig = (owner.lower(), task.lower())
        if sig not in seen:
            seen.add(sig)
            items.append({"owner": owner, "task": task, "due": due})
    return items


def _first_json_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def validate(obj: Any) -> dict[str, Any] | None:
    """Coerce an extraction payload into the canonical schema; return None if unusable."""
    if not isinstance(obj, dict):
        return None
    out: dict[str, Any] = {
        "summary": str(obj.get("summary", "")).strip(),
        "blockers": _dedupe_strs(
            (obj.get("blockers") if isinstance(obj.get("blockers"), list) else [])
            + (obj.get("root_causes") if isinstance(obj.get("root_causes"), list) else [])
        ),
        "partial_workarounds": _dedupe_strs(obj.get("partial_workarounds", [])),
        "decisions": _dedupe_strs(
            (obj.get("decisions") if isinstance(obj.get("decisions"), list) else [])
            + (obj.get("final_decisions") if isinstance(obj.get("final_decisions"), list) else [])
        ),
        "risks": _dedupe_strs(obj.get("risks", [])),
        "quotes": _dedupe_strs(obj.get("quotes", [])),
        "action_items": _clean_actions(obj.get("action_items", [])),
    }
    if not out["summary"] and not any(
        out[k] for k in ("blockers", "partial_workarounds", "decisions", "action_items", "risks", "quotes")
    ):
        return None
    return out


def normalize_structured(obj: Any) -> dict[str, Any]:
    """Always return a complete, versioned, agent-ready structured record."""
    validated = validate(obj) or {
        "summary": "",
        "blockers": [],
        "partial_workarounds": [],
        "decisions": [],
        "action_items": [],
        "risks": [],
        "quotes": [],
    }
    raw_grounding = obj.get("grounding") if isinstance(obj, dict) else None
    grounding = (
        dict(raw_grounding)
        if isinstance(raw_grounding, dict)
        else {
            "verified": False,
            "speakers": [],
            "ungrounded_owners_dropped": 0,
            "ungrounded_deadlines_cleared": 0,
            "ungrounded_claims_dropped": 0,
            "issues": [],
        }
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "summary": validated["summary"],
        "blockers": validated["blockers"],
        "partial_workarounds": validated["partial_workarounds"],
        "decisions": validated["decisions"],
        "action_items": validated["action_items"],
        "risks": validated["risks"],
        "quotes": validated["quotes"],
        "grounding": grounding,
    }


def parse_json_output(text: str) -> dict[str, Any] | None:
    blob = _first_json_object(text)
    if not blob:
        return None
    for cand in (blob, re.sub(r",\s*([}\]])", r"\1", blob)):
        try:
            return validate(json.loads(cand))
        except Exception:
            continue
    return None


_DUE = re.compile(
    r"\b(by|before|on)\s+((?:tomorrow|today|tonight|monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday|end of \w+|\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.))"
    r"(?:\s+at\s+[\d:]+\s*(?:am|pm|a\.m\.|p\.m\.)?)?)",
    re.I,
)
_OWNER = re.compile(r"\b([A-Z][a-z]+)\s+(?:will|to|needs to|should|is going to)\b")
_SPEAKER_PREFIX = re.compile(r"^([A-Z][A-Za-z0-9_.-]{1,24}(?:\s+[A-Z][A-Za-z0-9_.-]{1,24})?):\s*(.+)$")
_FIRST_PERSON_COMMIT = re.compile(r"\b(?:i\s+will|i'll|i\s+can|we\s+will|we'll|need\s+to)\b", re.I)


def heuristic_extract(text: str) -> dict[str, Any]:
    """Deterministic fallback: sentence heuristics for actions, decisions, blockers, and risks."""
    cleaned_lines = re.sub(r"\[\d\d:\d\d\]\s*", "", text)
    lines = [ln.strip() for ln in cleaned_lines.splitlines() if ln.strip()]
    sents: list[tuple[str, str]] = []
    for ln in lines:
        sp_match = _SPEAKER_PREFIX.match(ln)
        speaker = sp_match.group(1).strip() if sp_match else ""
        body = sp_match.group(2).strip() if sp_match else ln
        for part in re.split(r"(?<=[.!?])\s+", body):
            if part.strip():
                sents.append((speaker, part.strip()))

    actions: list[dict[str, str]] = []
    decisions: list[str] = []
    risks: list[str] = []
    blockers: list[str] = []
    workarounds: list[str] = []

    for speaker, s in sents:
        low = s.lower()
        clean_s = s.rstrip(".")
        d = _DUE.search(s)
        due_str = d.group(2).strip() if d else ""
        if re.search(r"\b(will|needs? to|should|must|going to)\b", low) and _OWNER.search(s):
            m = _OWNER.search(s)
            actions.append({"owner": m.group(1) if m else speaker, "task": clean_s, "due": due_str})
        elif speaker and _FIRST_PERSON_COMMIT.search(s):
            actions.append({"owner": speaker, "task": clean_s, "due": due_str})
        if re.search(r"\b(decid|agreed|approved|drop|cut|ship|deploy|confirmed)\w*", low):
            decisions.append(clean_s)
        if re.search(r"\b(root cause|blocker|blocked|timed out|timeout|failing|unindexed|broken)\b", low):
            blockers.append(clean_s)
        if re.search(r"\b(workaround|temporary|only reduced|only masked|only hid|partial)\b", low):
            workarounds.append(clean_s)
        if re.search(r"\b(block|risk|delay|late|concern|depend|still needs?|issue|timeout)\w*", low):
            risks.append(clean_s)

    return validate(
        {
            "summary": " ".join(s for _, s in sents[:2]),
            "blockers": blockers[:5],
            "partial_workarounds": workarounds[:4],
            "decisions": decisions[:5],
            "action_items": actions[:8],
            "risks": risks[:5],
            "quotes": [],
        }
    ) or {
        "summary": "",
        "blockers": [],
        "partial_workarounds": [],
        "decisions": [],
        "action_items": [],
        "risks": [],
        "quotes": [],
    }


def extract_structured(text: str, complete: Callable[..., str] | None) -> tuple[dict[str, Any], str]:
    """Return (structured, method) where method is 'llm', 'llm-retry' or 'heuristic'."""
    notes = text.strip()[:6000]
    if complete is not None and notes:
        prompt = PROMPT.format(notes=notes)
        for attempt, label in enumerate(("llm", "llm-retry")):
            try:
                raw = complete(
                    prompt,
                    prefill='{"summary": "',
                    max_tokens=1024,
                    temperature=0.0 if attempt == 0 else 0.3,
                )
                parsed = parse_json_output(raw)
                if parsed:
                    # Backfill empty lists from heuristics so small models' omissions don't lose actions.
                    h = heuristic_extract(notes)
                    if not parsed["action_items"]:
                        parsed["action_items"] = h["action_items"]
                    if not parsed["blockers"]:
                        parsed["blockers"] = h["blockers"]
                    return parsed, label
            except Exception:
                break
    return heuristic_extract(notes), "heuristic"


def extract_grounded_structured(
    text: str,
    complete: Callable[..., str] | None = None,
) -> tuple[dict[str, Any], str]:
    """Extract schema-clean, deterministically grounded meeting records for CLI and MCP agents."""
    clean_text = text.strip()
    if not clean_text:
        return normalize_structured(None), "empty"

    has_dialogue = count_speaker_turns(clean_text) >= 2
    if complete is not None and has_dialogue:
        chunks = segment_by_speaker_turns(clean_text) or [clean_text]
        chunk_records = [pass1_extract_chunk(chunk, complete) for chunk in chunks]
        merged, dups = merge_and_deduplicate(chunk_records)
        grounded, report = ground_check(
            merged,
            raw_text=clean_text,
            chunks_processed=len(chunks),
            duplicates_removed=dups,
        )
        heur = heuristic_extract(clean_text)
        summary_parts = grounded.get("root_causes", [])[:1] + grounded.get("final_decisions", [])[:1]
        summary = " ".join(summary_parts).strip() or heur.get("summary", "")
        payload = {
            "summary": summary,
            "blockers": grounded.get("root_causes", []),
            "partial_workarounds": grounded.get("partial_workarounds", []),
            "decisions": grounded.get("final_decisions", []),
            "action_items": [
                {
                    "owner": act.get("owner", ""),
                    "task": act.get("task", ""),
                    "due": _clean_due(act.get("deadline", "")),
                }
                for act in grounded.get("action_items", [])
            ],
            "risks": heur.get("risks", []),
            "quotes": [],
            "grounding": {
                "verified": (
                    report.ungrounded_owners_dropped == 0
                    and report.ungrounded_deadlines_cleared == 0
                    and report.ungrounded_claims_dropped == 0
                ),
                "speakers": report.speakers_detected,
                "ungrounded_owners_dropped": report.ungrounded_owners_dropped,
                "ungrounded_deadlines_cleared": report.ungrounded_deadlines_cleared,
                "ungrounded_claims_dropped": report.ungrounded_claims_dropped,
                "issues": report.grounding_issues,
            },
        }
        return normalize_structured(payload), "grounded-2pass"

    base, method = extract_structured(clean_text, complete)
    if has_dialogue:
        merged_proxy = {
            "root_causes": base.get("blockers", []),
            "partial_workarounds": base.get("partial_workarounds", []),
            "final_decisions": base.get("decisions", []),
            "action_items": [
                {
                    "owner": act.get("owner", ""),
                    "task": act.get("task", ""),
                    "deadline": act.get("due") or "none",
                }
                for act in base.get("action_items", [])
            ],
        }
        grounded, report = ground_check(merged_proxy, raw_text=clean_text, chunks_processed=1)
        base["blockers"] = grounded["root_causes"]
        base["partial_workarounds"] = grounded["partial_workarounds"]
        base["decisions"] = grounded["final_decisions"]
        base["action_items"] = [
            {
                "owner": act.get("owner", ""),
                "task": act.get("task", ""),
                "due": _clean_due(act.get("deadline", "")),
            }
            for act in grounded["action_items"]
        ]
        base["grounding"] = {
            "verified": (
                report.ungrounded_owners_dropped == 0
                and report.ungrounded_deadlines_cleared == 0
                and report.ungrounded_claims_dropped == 0
            ),
            "speakers": report.speakers_detected,
            "ungrounded_owners_dropped": report.ungrounded_owners_dropped,
            "ungrounded_deadlines_cleared": report.ungrounded_deadlines_cleared,
            "ungrounded_claims_dropped": report.ungrounded_claims_dropped,
            "issues": report.grounding_issues,
        }
    else:
        base["grounding"] = {
            "verified": method != "empty",
            "speakers": extract_speakers(clean_text),
            "ungrounded_owners_dropped": 0,
            "ungrounded_deadlines_cleared": 0,
            "ungrounded_claims_dropped": 0,
            "issues": [],
        }
    return normalize_structured(base), method
