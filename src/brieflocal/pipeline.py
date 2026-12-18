"""Two-pass turn-chunked summarization and post-generation grounding check for local 3B LLMs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

_SPEAKER_LINE_RE = re.compile(
    r"^(?:\[\d{1,2}:\d{2}(?::\d{2})?\]\s*)?"
    r"([A-Z][A-Za-z0-9_.-]{1,24}(?:\s+[A-Z][A-Za-z0-9_.-]{1,24})?)"
    r"(?:\s*\([^)\n]{1,40}\))?:\s*(.*)$"
)
_TIME_OR_DAY_TOKEN_RE = re.compile(
    r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)?|monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday|today|tomorrow|tonight|yesterday|morning|afternoon|evening|night|"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|forty|sixty|"
    r"minutes?|mins?|hours?|hrs?|days?|weeks?|phase\s*\d)\b",
    re.I,
)
_EXPLICIT_CLOCK_OR_WEEKDAY_RE = re.compile(
    r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.I,
)

_NUM_WORD_MAP = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "twelve": "12",
    "fifteen": "15",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "sixty": "60",
}
_WORD_NUM_MAP = {v: k for k, v in _NUM_WORD_MAP.items()}


@dataclass
class GroundingReport:
    """Audit telemetry from Pass 1 extraction, deduplication, and grounding validation."""

    chunks_processed: int
    speakers_detected: list[str] = field(default_factory=list)
    verified_owners: list[str] = field(default_factory=list)
    ungrounded_owners_dropped: int = 0
    ungrounded_deadlines_cleared: int = 0
    ungrounded_claims_dropped: int = 0
    tldr_fallback_used: bool = False
    duplicates_removed: int = 0
    grounding_issues: list[str] = field(default_factory=list)

    def badge_text(self) -> str:
        parts = [f"2-Pass · {self.chunks_processed} chunk{'s' if self.chunks_processed != 1 else ''}"]
        if self.speakers_detected:
            parts.append(f"{len(self.speakers_detected)} speakers")
        filters: list[str] = []
        if self.ungrounded_deadlines_cleared:
            filters.append(f"{self.ungrounded_deadlines_cleared} bad times")
        if self.ungrounded_owners_dropped:
            filters.append(f"{self.ungrounded_owners_dropped} bad owners")
        if self.ungrounded_claims_dropped:
            filters.append(f"{self.ungrounded_claims_dropped} bad claims")
        if self.tldr_fallback_used:
            filters.append("TL;DR fallback")
        if filters:
            parts.append(f"grounded ({', '.join(filters)} filtered)")
        else:
            parts.append("100% grounded")
        return " · ".join(parts)


def count_speaker_turns(text: str) -> int:
    """Count explicit `Name:` speaker turns in a transcript."""
    return sum(1 for ln in text.splitlines() if _SPEAKER_LINE_RE.match(ln.strip()))


def extract_speakers(text: str) -> list[str]:
    """Return ordered unique speaker names parsed from `Name:` prefixes."""
    seen: list[str] = []
    for ln in text.splitlines():
        m = _SPEAKER_LINE_RE.match(ln.strip())
        if m:
            name = m.group(1).strip()
            if name not in seen:
                seen.append(name)
    return seen


def _parse_turns(text: str) -> list[str]:
    """Group continuation lines onto their `Name:` speaker turn so labels never detach."""
    turns: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _SPEAKER_LINE_RE.match(line) or not turns:
            turns.append(line)
        else:
            turns[-1] = f"{turns[-1]} {line}"
    return turns


def segment_by_speaker_turns(
    text: str,
    max_turns: int = 16,
    overlap_turns: int = 3,
    max_chars_per_chunk: int = 3600,
) -> list[str]:
    """Split a meeting transcript into overlapping blocks of speaker turns keeping `Name:` intact."""
    turns = _parse_turns(text)
    if not turns:
        return []
    if len(turns) <= max_turns and sum(len(t) for t in turns) <= max_chars_per_chunk:
        return ["\n".join(turns)]

    chunks: list[str] = []
    start = 0
    step_back = max(0, min(overlap_turns, max_turns - 1))
    while start < len(turns):
        end = start
        char_count = 0
        while end < len(turns) and (end - start) < max_turns:
            turn_len = len(turns[end]) + 1
            if end > start and (char_count + turn_len) > max_chars_per_chunk:
                break
            char_count += turn_len
            end += 1
        if end == start:
            end = start + 1
        chunks.append("\n".join(turns[start:end]))
        if end >= len(turns):
            break
        start = max(start + 1, end - step_back)
    return chunks


_PASS1_SYSTEM = (
    "You extract factual meeting records from a transcript chunk. "
    "Use ONLY facts explicitly stated. Keep speaker names exact. "
    "Do NOT copy raw transcript lines verbatim and NEVER write first-person quotes ('I will...', 'I'll...', 'We can...'). "
    "Rewrite every item concisely in third person or imperative form and scan through the very last speaker turn before finishing. "
    "Output valid JSON only with zero markdown fences."
)

_PASS1_PROMPT = """<chunk>
{chunk}
</chunk>

Extract verified JSON with these exact 4 keys (use [] if a category does not appear in <chunk>):
- "root_causes": list of plain strings describing underlying technical bugs, timeouts, errors, malformed data, or blockers (include exact durations, row counts, or failing fields; NOT temporary workarounds).
- "partial_workarounds": list of plain strings for fixes that only partially helped, were rejected, or are fallbacks.
- "final_decisions": list of plain strings ONLY (never JSON objects/dicts) for agreed rollout plans, flags, cutoffs, fallback paths, and demo/client framing.
- "action_items": list of objects {{"owner": "ExactSpeakerName", "task": "concrete engineering/operational deliverable", "deadline": "exact spoken timeframe or 'none'"}}.

Rules:
- Do NOT copy raw transcript lines verbatim and NEVER write first-person quotes ('I will...', 'I'll...', 'We can...'). Rewrite every item as a concise third-person summary, decision, or imperative action item (<= 20 words each).
- Scan through the VERY LAST speaker turn before finishing so late-breaking trade-offs, final owners, and deadlines are never missed.
- Extract EVERY distinct agenda topic present in <chunk> (keep bullets concise, <= 20 words each, so all 4 JSON keys—especially action_items—complete cleanly without cutoff).
- Preserve exact future tense and environment scope (staging vs. production): NEVER say an issue "was mitigated" or "was fixed" when deployment is planned later or staging-only.
- Keep strategic decisions in "final_decisions" and individual owner+deadline deliverables in "action_items" without duplicating the same bullet across both.
- Read negations carefully (if someone says "No, it will NOT collapse", do not flip it).
- Do NOT invent job titles, clock times, or days not spoken in <chunk>. Use "none" if no deadline was spoken.
- Assign each action item ONLY to the speaker who actually committed to doing it or explicitly agreed to own it—never another speaker who questioned or summarized it.
- NEVER turn meeting pace or housekeeping notes (e.g., "keep this quick", "mute notifications", "see you at 4 PM") into action items.
Output JSON only:"""


def _looks_like_raw_dict(text: str) -> bool:
    stripped = text.strip()
    return stripped.startswith("{") and ("':" in stripped or '":' in stripped)


_CLEAN_SPEAKER_PREFIX_RE = re.compile(
    r"^(?:\[\d{1,2}:\d{2}(?::\d{2})?\]\s*)?"
    r"[A-Z][A-Za-z0-9_.-]{1,24}(?:\s+[A-Z][A-Za-z0-9_.-]{1,24})?"
    r"(?:\s*\([^)\n]{1,40}\))?:\s*"
)
_CLEAN_FILLER_PREFIX_RE = re.compile(r"^(?:okay|alright|yeah|cool|look|well|so)[,:\s]+", re.I)
_CLEAN_FIRST_PERSON_RE = re.compile(r"^(?:i\s+will|i['’]ll|i\s+can|we\s+will|we['’]ll)\s+", re.I)


def _clean_extracted_text(text: str, strip_first_person: bool = False) -> str:
    """Strip echoed `Name:` prefixes, filler words, and optional first-person framing."""
    s = _CLEAN_SPEAKER_PREFIX_RE.sub("", str(text).strip()).strip()
    for _ in range(2):
        nxt = _CLEAN_FILLER_PREFIX_RE.sub("", s).strip()
        if nxt == s:
            break
        s = nxt
    if strip_first_person:
        s = _CLEAN_FIRST_PERSON_RE.sub("", s).strip()
    if s:
        s = s[0].upper() + s[1:]
    return s


_HOUSEKEEPING_ACTION_RE = re.compile(
    r"\b(?:keep (?:this|it) (?:quick|brief|short)|mute (?:your|the)?\s*notifications?|"
    r"grab water|fix your mics?|see you (?:in|at)|let['’]?s get started|wrap (?:this )?up)\b",
    re.I,
)


def _extract_balanced_json(raw: str) -> str | None:
    start = raw.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for idx in range(start, len(raw)):
        ch = raw[idx]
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
                return raw[start : idx + 1]
    return None


def _coerce_pass1_record(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None

    actions: list[dict[str, str]] = []
    raw_actions = obj.get("action_items", [])
    if isinstance(raw_actions, list):
        for item in raw_actions:
            if isinstance(item, dict):
                raw_task = str(item.get("task", "")).strip()
                if not raw_task or _looks_like_raw_dict(raw_task):
                    continue
                task = _clean_extracted_text(raw_task, strip_first_person=True)
                if not task:
                    continue
                owner = str(item.get("owner", "")).strip() or "Unassigned"
                deadline = str(item.get("deadline", "none")).strip() or "none"
                actions.append({"owner": owner, "task": task, "deadline": deadline})

    def str_list(key: str, *, strip_first_person: bool = False) -> list[str]:
        val = obj.get(key, [])
        if not isinstance(val, list):
            return []
        cleaned: list[str] = []
        for entry in val:
            if isinstance(entry, dict):
                raw_task = str(entry.get("task", "")).strip()
                if raw_task and not _looks_like_raw_dict(raw_task):
                    task = _clean_extracted_text(raw_task, strip_first_person=True)
                    if task:
                        owner = str(entry.get("owner", "")).strip() or "Unassigned"
                        deadline = str(entry.get("deadline", "none")).strip() or "none"
                        actions.append({"owner": owner, "task": task, "deadline": deadline})
                    continue
                extracted = ""
                for text_key in (
                    "decision",
                    "summary",
                    "description",
                    "text",
                    "cause",
                    "issue",
                    "detail",
                    "point",
                    "workaround",
                ):
                    cand = str(entry.get(text_key, "")).strip()
                    if cand and not _looks_like_raw_dict(cand):
                        extracted = _clean_extracted_text(cand, strip_first_person=strip_first_person)
                        break
                if extracted:
                    cleaned.append(extracted)
                continue
            s = str(entry).strip()
            if s and not _looks_like_raw_dict(s):
                norm = _clean_extracted_text(s, strip_first_person=strip_first_person)
                if norm:
                    cleaned.append(norm)
        return cleaned

    root_causes = str_list("root_causes")
    partial_workarounds = str_list("partial_workarounds")
    final_decisions = str_list("final_decisions", strip_first_person=True)

    record = {
        "root_causes": root_causes,
        "partial_workarounds": partial_workarounds,
        "final_decisions": final_decisions,
        "action_items": actions,
    }
    if not any(record.values()):
        return None
    return record


def _fallback_extract_chunk(chunk_text: str) -> dict[str, Any]:
    """Lightweight deterministic backup if Pass-1 JSON generation fails."""
    actions: list[dict[str, str]] = []
    decisions: list[str] = []
    roots: list[str] = []
    for turn in _parse_turns(chunk_text):
        m = _SPEAKER_LINE_RE.match(turn)
        speaker = m.group(1) if m else "Team"
        body = m.group(2) if m else turn
        low = body.lower()
        if any(
            k in low
            for k in (
                "real problem",
                "root",
                "unindexed",
                "unpaginated",
                "blocker",
                "timed out",
                "timeout",
                "malformed",
                "strict validation",
                "failing",
                "failed",
                "crash",
                "error",
                "broken",
                "bug",
                "choking",
                "spike",
            )
        ):
            roots.append(f"{speaker}: {body[:180]}")
        if any(k in low for k in ("phase", "rollout", "flag", "monday", "tomorrow", "agreed", "staging", "coerce", "fallback")):
            decisions.append(f"{speaker}: {body[:180]}")
        if not _HOUSEKEEPING_ACTION_RE.search(body) and re.search(
            r"\b(i['’]?ll|i will|i['’]?m on|i can|on it|start prepping|kill that|verify|double-check|"
            r"switch the parser|push|will handle|will update|will send|will fix|will test|will run|will check)\b",
            low,
        ):
            actions.append({"owner": speaker, "task": _clean_extracted_text(body[:160], strip_first_person=True), "deadline": "none"})
    return {
        "root_causes": roots[:3],
        "partial_workarounds": [],
        "final_decisions": decisions[:4],
        "action_items": actions[:8],
    }


def pass1_extract_chunk(
    chunk_text: str,
    complete_fn: Callable[..., str],
) -> dict[str, Any]:
    """Pass 1: Low-temperature per-chunk fact & action extraction."""
    prompt = _PASS1_PROMPT.format(chunk=chunk_text)
    raw = complete_fn(
        prompt,
        system=_PASS1_SYSTEM,
        prefill='{"root_causes": ',
        max_tokens=1536,
        temperature=0.0,
    )
    blob = _extract_balanced_json(raw)
    if blob:
        for candidate in (blob, re.sub(r",\s*([}\]])", r"\1", blob)):
            try:
                parsed = _coerce_pass1_record(json.loads(candidate))
                if parsed:
                    if not parsed["action_items"]:
                        fb_actions = _fallback_extract_chunk(chunk_text)["action_items"]
                        if fb_actions:
                            parsed["action_items"] = fb_actions
                    return parsed
            except Exception:
                continue
    return _fallback_extract_chunk(chunk_text)


def _token_set(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2}


def _is_near_duplicate(candidate: str, existing: list[str], threshold: float = 0.72) -> bool:
    cand_norm = re.sub(r"\W+", " ", candidate.lower()).strip()
    cand_toks = _token_set(candidate)
    for ex in existing:
        ex_norm = re.sub(r"\W+", " ", ex.lower()).strip()
        if cand_norm == ex_norm or cand_norm in ex_norm or ex_norm in cand_norm:
            return True
        ex_toks = _token_set(ex)
        if cand_toks and ex_toks:
            jaccard = len(cand_toks & ex_toks) / len(cand_toks | ex_toks)
            if jaccard >= threshold:
                return True
    return False


def merge_and_deduplicate(records: list[dict[str, Any]]) -> tuple[dict[str, Any], int]:
    """Merge chunk extractions and remove duplicate statements and action items."""
    merged: dict[str, Any] = {
        "root_causes": [],
        "partial_workarounds": [],
        "final_decisions": [],
        "action_items": [],
    }
    dups = 0
    for rec in records:
        for key in ("root_causes", "partial_workarounds", "final_decisions"):
            for item in rec.get(key, []):
                clean = str(item).strip()
                if not clean:
                    continue
                if _is_near_duplicate(clean, merged[key]):
                    dups += 1
                else:
                    merged[key].append(clean)

        for act in rec.get("action_items", []):
            owner = str(act.get("owner", "Unassigned")).strip()
            task = str(act.get("task", "")).strip()
            deadline = str(act.get("deadline", "none")).strip() or "none"
            if not task:
                continue
            existing_tasks = [
                a["task"] for a in merged["action_items"] if a["owner"].lower() == owner.lower()
            ]
            if _is_near_duplicate(task, existing_tasks, threshold=0.65):
                dups += 1
                # Upgrade deadline if existing had 'none' and new has one
                for ex in merged["action_items"]:
                    if ex["owner"].lower() == owner.lower() and ex["deadline"].lower() == "none" and deadline.lower() != "none":
                        ex["deadline"] = deadline
                        break
            else:
                merged["action_items"].append({"owner": owner, "task": task, "deadline": deadline})

    action_texts = [a["task"] for a in merged["action_items"]]
    if action_texts and merged["final_decisions"]:
        deduped_decisions: list[str] = []
        for dec in merged["final_decisions"]:
            if _is_near_duplicate(dec, action_texts, threshold=0.72):
                dups += 1
            else:
                deduped_decisions.append(dec)
        merged["final_decisions"] = deduped_decisions

    return merged, dups


def _canonical_time_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in _TIME_OR_DAY_TOKEN_RE.findall(text.lower()):
        tok = re.sub(r"[\s.]+", "", match.strip())
        tok = re.sub(r"^(\d{1,2}):00(am|pm)$", r"\1\2", tok)
        tokens.add(tok)
        if tok in _NUM_WORD_MAP:
            tokens.add(_NUM_WORD_MAP[tok])
        elif tok in _WORD_NUM_MAP:
            tokens.add(_WORD_NUM_MAP[tok])
        # Also split "9am" -> {"9am", "9", "am"}
        m = re.match(r"^(\d{1,2})(?::\d{2})?(am|pm)$", tok)
        if m:
            tokens.add(m.group(1))
            tokens.add(m.group(2))
    for hh_s, mm_s in re.findall(r"\b([01]?\d|2[0-3]):([0-5]\d)(?!\s*(?:am|pm|a\.m\.|p\.m\.))\b", text, re.I):
        hh = int(hh_s)
        tokens.add(f"{hh:02d}:{mm_s}")
        tokens.add(f"{hh}:{mm_s}")
        ampm = "am" if hh < 12 else "pm"
        h12 = hh % 12 or 12
        tokens.update({f"{h12}{ampm}", f"{h12}:{mm_s}{ampm}", str(h12), ampm})
    return tokens


def _ungrounded_explicit_time_tokens(
    text: str,
    raw_time_tokens: set[str],
    raw_lower: str,
) -> list[str]:
    """Return normalized explicit weekdays or clock times in text absent from raw transcript."""
    ungrounded: list[str] = []
    for match in _EXPLICIT_CLOCK_OR_WEEKDAY_RE.findall(text.lower()):
        tok = re.sub(r"[\s.]+", "", match.strip())
        tok = re.sub(r"^(\d{1,2}):00(am|pm)$", r"\1\2", tok)
        if tok not in raw_time_tokens and tok not in raw_lower and tok not in ungrounded:
            ungrounded.append(tok)
    return ungrounded


def ground_check(
    merged: dict[str, Any],
    raw_text: str,
    chunks_processed: int = 1,
    duplicates_removed: int = 0,
) -> tuple[dict[str, Any], GroundingReport]:
    """Validate owners, deadlines, and explicit time/weekday claims against raw_text."""
    speakers = extract_speakers(raw_text)
    raw_lower = raw_text.lower()
    raw_time_tokens = _canonical_time_tokens(raw_text)

    verified_owners: list[str] = []
    bad_owners = 0
    bad_deadlines = 0
    bad_claims = 0
    issues: list[str] = []
    clean_actions: list[dict[str, str]] = []

    for act in merged.get("action_items", []):
        task_text = str(act.get("task", "")).strip()
        if not task_text or _looks_like_raw_dict(task_text):
            bad_claims += 1
            issues.append("Dropped empty or malformed raw-dict action item.")
            continue
        if _HOUSEKEEPING_ACTION_RE.search(task_text):
            bad_claims += 1
            issues.append(f"Dropped non-action housekeeping/pace note: {task_text[:80]}")
            continue

        raw_owner = str(act.get("owner", "")).strip()
        # Strip hallucinated parenthetical/bracketed roles like "Priya (Marketing)" -> "Priya"
        cleaned_owner = re.split(r"\s*[\(\[/,]+", raw_owner)[0].strip() if raw_owner else ""
        owner_base = cleaned_owner.split()[0].strip() if cleaned_owner else ""

        matched_owner = ""
        for sp in speakers:
            if sp.lower() == cleaned_owner.lower():
                matched_owner = sp
                break
        if not matched_owner and owner_base:
            for sp in speakers:
                if sp.split()[0].lower() == owner_base.lower():
                    matched_owner = sp
                    break
        if not matched_owner and cleaned_owner and re.search(rf"\b{re.escape(cleaned_owner)}\b", raw_text, re.I):
            matched_owner = cleaned_owner
        if not matched_owner and owner_base and re.search(rf"\b{re.escape(owner_base)}\b", raw_text, re.I):
            matched_owner = owner_base

        if not matched_owner:
            bad_owners += 1
            if not re.search(r"\b(?:team|all)\b", raw_owner, re.I):
                matched_owner = "Unassigned"
            else:
                matched_owner = "Team"
            issues.append(f"Replaced ungrounded owner '{raw_owner or 'empty'}' with '{matched_owner}'.")

        if matched_owner not in ("Unassigned", "Team") and matched_owner not in verified_owners:
            verified_owners.append(matched_owner)

        deadline = str(act.get("deadline", "none")).strip() or "none"
        if deadline.lower() not in ("none", "null", "n/a", "unspecified", ""):
            dl_tokens = _canonical_time_tokens(deadline)
            has_ungrounded = False
            for tok in dl_tokens:
                if tok in ("minutes", "minute", "mins", "min", "hours", "hour", "hrs", "hr", "days", "day", "weeks", "week"):
                    continue
                if tok not in raw_time_tokens and tok not in raw_lower:
                    has_ungrounded = True
                    break
            if has_ungrounded:
                issues.append(f"Cleared ungrounded deadline '{deadline}' for '{matched_owner}'.")
                deadline = "none"
                bad_deadlines += 1
        else:
            deadline = "none"

        clean_actions.append({"owner": matched_owner, "task": task_text, "deadline": deadline})

    clean_sections: dict[str, list[str]] = {}
    for key in ("root_causes", "partial_workarounds", "final_decisions"):
        kept: list[str] = []
        for statement in merged.get(key, []):
            bad_tokens = _ungrounded_explicit_time_tokens(str(statement), raw_time_tokens, raw_lower)
            if bad_tokens:
                bad_claims += 1
                issues.append(
                    f"Dropped ungrounded {key} claim citing {', '.join(bad_tokens)}: {str(statement)[:80]}"
                )
            else:
                kept.append(statement)
        clean_sections[key] = kept

    grounded = {
        "root_causes": clean_sections["root_causes"],
        "partial_workarounds": clean_sections["partial_workarounds"],
        "final_decisions": clean_sections["final_decisions"],
        "action_items": clean_actions,
    }
    report = GroundingReport(
        chunks_processed=chunks_processed,
        speakers_detected=speakers,
        verified_owners=verified_owners,
        ungrounded_owners_dropped=bad_owners,
        ungrounded_deadlines_cleared=bad_deadlines,
        ungrounded_claims_dropped=bad_claims,
        duplicates_removed=duplicates_removed,
        grounding_issues=issues,
    )
    return grounded, report


def _sanitize_tldr(raw_tldr: str, max_sentences: int = 3) -> str:
    """Strip headers, bulleted lists, and raw dicts so Pass 2 never duplicates brief sections."""
    text = raw_tldr.strip()
    if not text:
        return ""
    text = re.sub(
        r"^(?:\s*#{1,6}\s*TL;?DR\b[:\s]*|\s*\*{0,2}TL;?DR\*{0,2}\s*:\s*)+",
        "",
        text,
        flags=re.I,
    ).strip()
    text = re.split(
        r"(?:\r?\n\s*(?:#{1,6}\s|[-*]\s|\d+\.\s|(?:Root Blocker|Key Decisions|Action Items)\b)|#{2,6}\s)",
        text,
        maxsplit=1,
        flags=re.I,
    )[0].strip()
    if not text or _looks_like_raw_dict(text) or "{" in text or "}" in text:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    return " ".join(sentences[:max_sentences]) if sentences else text


def render_grounded_brief(
    grounded: dict[str, Any],
    complete_fn: Callable[..., str] | None = None,
    raw_text: str | None = None,
    report: GroundingReport | None = None,
) -> str:
    """Pass 2: Render deduplicated, grounded sections cleanly with an optional 2-3 sentence TL;DR."""
    tldr = ""
    if complete_fn is not None:
        compact_facts = json.dumps(grounded, ensure_ascii=False)
        multi_topic = len(grounded.get("root_causes", [])) > 2 or len(grounded.get("final_decisions", [])) > 3
        sent_goal = "3 concise sentences" if multi_topic else "2 concise sentences"
        tldr_prompt = (
            f"Grounded meeting facts:\n{compact_facts}\n\n"
            f"Write {sent_goal} for a TL;DR covering ALL major agenda topics, agreed fixes, and timelines in the grounded facts. "
            "Preserve exact future tense and environment scope (staging vs. production): NEVER say an issue 'was mitigated' or 'was fixed' if the fix is only scheduled or deploying to staging first. "
            "Write ONLY plain prose sentences with NO headings, NO markdown sections, and NO bullet lists. "
            "Do NOT invent any details outside these facts."
        )
        try:
            raw_tldr = complete_fn(
                tldr_prompt,
                system="Write only plain prose sentences for a TL;DR. Preserve future tense and staging vs. production status. Never include headings or bullet lists.",
                max_tokens=320,
                temperature=0.0,
            ).strip()
            tldr = _sanitize_tldr(raw_tldr, max_sentences=3 if multi_topic else 2)
        except Exception:
            tldr = ""

    if tldr and raw_text is not None:
        raw_time_tokens = _canonical_time_tokens(raw_text)
        bad_tldr_tokens = _ungrounded_explicit_time_tokens(tldr, raw_time_tokens, raw_text.lower())
        if bad_tldr_tokens:
            tldr = ""
            if report is not None:
                report.tldr_fallback_used = True
                report.grounding_issues.append(
                    f"Replaced TL;DR with deterministic summary due to ungrounded time/weekday: {', '.join(bad_tldr_tokens)}."
                )

    if not tldr:
        parts = grounded.get("root_causes", [])[:1] + grounded.get("final_decisions", [])[:1]
        tldr = " ".join(parts) or "Meeting summary generated from grounded facts."

    lines = ["### TL;DR", tldr, "", "### Root Blocker"]
    roots = grounded.get("root_causes", [])
    workarounds = grounded.get("partial_workarounds", [])
    if roots:
        for rc in roots:
            lines.append(f"- {rc}")
    else:
        lines.append("- No explicit root blocker recorded.")
    for pw in workarounds:
        lines.append(f"- *Partial / rejected workaround:* {pw}")

    lines.extend(["", "### Key Decisions"])
    decisions = grounded.get("final_decisions", [])
    if decisions:
        for dec in decisions:
            lines.append(f"- {dec}")
    else:
        lines.append("- No explicit final decisions recorded.")

    lines.extend(["", "### Action Items"])
    actions = grounded.get("action_items", [])
    if actions:
        for act in actions:
            dl = f" ({act['deadline']})" if act["deadline"].lower() != "none" else ""
            lines.append(f"- [ ] **{act['owner']}:** {act['task']}{dl}")
    else:
        lines.append("- No explicit action items committed.")

    return "\n".join(lines)


_RISK_SECTION_ORDER = (
    "Root Blockers",
    "Accepted Trade-Offs & Launch Risks",
    "Open Dependencies",
)
_RISK_TS_SPEAKER_RE = re.compile(
    r"^(?:\[\d{1,2}:\d{2}(?::\d{2})?\]\s*)?([A-Z][A-Za-z0-9_.-]{1,24})(?:\s*\([^)]*\))?:",
    re.M,
)
_RISK_EMPTY_RE = re.compile(
    r"^(?:none|none noted|n/?a|nothing|no\s+(?:explicit\s+)?(?:root\s+blockers?|risks?|trade-?offs?|open\s+dependencies?)\s*(?:noted|recorded|identified)?)[.\s]*$",
    re.I,
)
_RISK_REDUNDANT_DUE_RE = re.compile(
    r"\s*\((?:(?:by|before|on|due)\s+)?(?:none|null|n/?a|unspecified)\)\s*$",
    re.I,
)
_RISK_DUP_PAREN_DUE_RE = re.compile(
    r"(\b(?:by|before|on)\s+([A-Za-z0-9,\s:-]{3,28}))\s*\(\s*(?:(?:by|before|on|due)\s+)?\2\s*\)",
    re.I,
)
_RISK_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "by", "is", "are",
    "be", "will", "should", "must", "needs", "need", "that", "this", "it", "from", "as", "at",
}


def _extract_risk_speakers(raw_text: str) -> list[str]:
    names = list(extract_speakers(raw_text))
    for match in _RISK_TS_SPEAKER_RE.finditer(raw_text):
        name = match.group(1).strip()
        if name and name not in names:
            names.append(name)
    return names


def _risk_norm_tokens(text: str, speakers: list[str] | None = None) -> set[str]:
    """Normalize bullet for >0.75 overlap checks: lowercase, strip punctuation, speaker names & stopwords."""
    s = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*(?:\[[ xX]\]\s*)?", "", str(text)).strip()
    s = re.sub(r"\*\*([^*]+)\*\*:?", r"\1", s)
    s = re.sub(r"^[A-Z][A-Za-z0-9_.-]{1,24}(?:\s*\([^)]*\))?:\s*", "", s)
    toks = set(re.findall(r"[a-z0-9]{2,}", s.lower()))
    toks -= _RISK_STOPWORDS
    if speakers:
        sp_toks = {part.lower() for sp in speakers for part in re.findall(r"[A-Za-z0-9]{2,}", sp)}
        toks -= sp_toks
    return toks


def _risk_token_overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def _match_risk_heading(line: str) -> str | None:
    clean = re.sub(r"^#{1,6}\s*|\*{1,2}|:$", "", line.strip()).strip().lower()
    if "root blocker" in clean or clean == "blockers":
        return "Root Blockers"
    if "trade-off" in clean or "tradeoff" in clean or "launch risk" in clean or clean == "risks":
        return "Accepted Trade-Offs & Launch Risks"
    if "open dependenc" in clean or "dependencies" in clean or "open question" in clean:
        return "Open Dependencies"
    if "action item" in clean:
        return "__ACTION_ITEMS__"
    return None


_SELF_WAIT_RE = re.compile(
    r"\(([A-Za-z][A-Za-z0-9_-]{1,30})(?:[,/][^)]*)?\)[^.\n]*?\bwaiting on\s+([A-Za-z][A-Za-z0-9_-]{1,30})\b",
    re.IGNORECASE,
)
_WAIT_CLAUSE_RE = re.compile(r"\b(?:is\s+)?waiting on\s+(.+?)[.\s]*$", re.IGNORECASE)
_FEW_SHOT_LEAK_RE = re.compile(
    r"\b(?:elena|marco|cupcakes?|wedding\s+cake|frosted|dessert\s+table|paper\s+plates?|porcelain|outdoor\s+tasting)\b",
    re.IGNORECASE,
)
_SPECULATIVE_CAVEAT_RE = re.compile(
    r"\b(?:may|might|could)\s+(?:introduce|cause|lead\s+to|trigger|impact)\s+"
    r"(?:delays?|performance(?:\s+issues?)?|regressions?|instability|stability\s+issues?)\b",
    re.IGNORECASE,
)
_CAVEAT_NOUNS = ("delay", "performance", "regression", "stabilit", "instabilit")
_RISK_TOPIC_BOILERPLATE = _RISK_STOPWORDS | {
    "waiting", "risk", "risks", "blocker", "blockers", "trade", "tradeoff", "launch", "pending",
    "open", "dependency", "dependencies", "item", "items", "task", "tasks", "note", "noted",
    "none", "before", "after", "until", "while", "using", "avoid", "touching", "updating",
    "update", "missing", "explicit", "issue", "issues", "problem", "rollout",
}


def _topic_stem(tok: str) -> str:
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith("es"):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith("s"):
        return tok[:-1]
    return tok


def _extract_topic_stems(text: str, strip_boilerplate: bool = False) -> set[str]:
    drop = _RISK_TOPIC_BOILERPLATE if strip_boilerplate else _RISK_STOPWORDS
    return {
        _topic_stem(tok)
        for tok in re.findall(r"[a-z0-9]{3,}", text.lower())
        if tok not in drop
    }


def _is_topic_grounded(bullet: str, raw_text: str, raw_lower: str, raw_stems: set[str]) -> bool:
    for m in _FEW_SHOT_LEAK_RE.finditer(bullet):
        if m.group(0).lower() not in raw_lower:
            return False
    if not raw_text.strip():
        return True
    if _SPECULATIVE_CAVEAT_RE.search(bullet):
        if not any(noun in raw_lower for noun in _CAVEAT_NOUNS):
            return False
    bullet_stems = _extract_topic_stems(bullet, strip_boilerplate=True)
    if not bullet_stems:
        return True
    matched = sum(
        1
        for s in bullet_stems
        if s in raw_stems or (len(s) >= 5 and any(r.startswith(s[:5]) for r in raw_stems))
    )
    if matched == 0:
        return False
    if len(bullet_stems) >= 5 and (matched / len(bullet_stems)) < 0.20:
        return False
    return True


def _clean_risk_bullet(raw: str) -> str:
    s = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*(?:\[[ xX]\]\s*)?", "", raw).strip()
    if not s or _looks_like_raw_dict(s) or _RISK_EMPTY_RE.match(s):
        return ""
    s = _RISK_REDUNDANT_DUE_RE.sub("", s).strip()
    s = _RISK_DUP_PAREN_DUE_RE.sub(r"\1", s).strip()
    return s


def format_risk_radar_output(
    markdown: str,
    raw_text: str = "",
    action_items: list[dict[str, Any]] | list[str] | None = None,
) -> str:
    """Deterministic post-processor for Risks & Open Questions Markdown output.

    - Parses into canonical 3-section layout (eliminating duplicate headings).
    - Strips raw dicts, placeholder lines, and redundant deadline suffixes.
    - Deduplicates bullets (>0.75 normalized token overlap) against Action Items and earlier subsections.
    - Renders '- None noted.' for any empty subsection.
    """
    speakers = _extract_risk_speakers(raw_text) if raw_text else []
    raw_lower = (raw_text or "").lower()
    raw_stems = _extract_topic_stems(raw_text, strip_boilerplate=False) if raw_text else set()
    buckets: dict[str, list[str]] = {k: [] for k in _RISK_SECTION_ORDER}
    leaked_actions: list[str] = []
    current: str | None = None

    for raw_ln in (markdown or "").splitlines():
        stripped = raw_ln.strip()
        if not stripped:
            continue
        heading = _match_risk_heading(stripped)
        if heading is not None:
            current = heading
            continue
        if current is None:
            continue
        cleaned = _clean_risk_bullet(stripped)
        if not cleaned:
            continue
        if current == "__ACTION_ITEMS__":
            leaked_actions.append(cleaned)
        else:
            buckets[current].append(cleaned)

    action_token_sets: list[set[str]] = []
    for item in action_items or []:
        text = f"{item.get('owner', '')} {item.get('task', '')}" if isinstance(item, dict) else str(item)
        toks = _risk_norm_tokens(text, speakers)
        if toks:
            action_token_sets.append(toks)
    for leaked in leaked_actions:
        toks = _risk_norm_tokens(leaked, speakers)
        if toks:
            action_token_sets.append(toks)

    seen_token_sets: list[set[str]] = []
    final_buckets: dict[str, list[str]] = {k: [] for k in _RISK_SECTION_ORDER}
    for section in _RISK_SECTION_ORDER:
        last_wait_clause: str | None = None
        wait_streak = 0
        for bullet in buckets[section]:
            if not _is_topic_grounded(bullet, raw_text, raw_lower, raw_stems):
                continue
            toks = _risk_norm_tokens(bullet, speakers)
            if not toks:
                continue
            if section in ("Root Blockers", "Open Dependencies") and any(
                _risk_token_overlap(toks, act_toks) > 0.75 for act_toks in action_token_sets
            ):
                continue
            if section == "Open Dependencies":
                self_m = _SELF_WAIT_RE.search(bullet)
                if self_m and self_m.group(1).lower() == self_m.group(2).lower():
                    continue
                wait_m = _WAIT_CLAUSE_RE.search(bullet)
                if wait_m:
                    clause = re.sub(r"[^a-z0-9]+", " ", wait_m.group(1).lower()).strip()
                    wait_streak = wait_streak + 1 if clause == last_wait_clause else 1
                    last_wait_clause = clause
                    if wait_streak > 2:
                        continue
                else:
                    last_wait_clause = None
                    wait_streak = 0
            if any(_risk_token_overlap(toks, prev_toks) > 0.75 for prev_toks in seen_token_sets):
                continue
            seen_token_sets.append(toks)
            final_buckets[section].append(bullet)

    out_lines: list[str] = []
    for idx, section in enumerate(_RISK_SECTION_ORDER):
        if idx > 0:
            out_lines.append("")
        out_lines.append(f"### {section}")
        items = final_buckets[section]
        if items:
            out_lines.extend(f"- {b}" for b in items)
        else:
            out_lines.append("- None noted.")
    return "\n".join(out_lines)


def run_two_pass_pipeline(
    text: str,
    complete_fn: Callable[..., str],
) -> tuple[str, dict[str, Any], GroundingReport]:
    """Execute Segment -> Pass 1 Extract -> Merge/Dedup -> Ground Check -> Pass 2 Render."""
    chunks = segment_by_speaker_turns(text)
    if not chunks:
        chunks = [text.strip()]
    chunk_records = [pass1_extract_chunk(chunk, complete_fn) for chunk in chunks]
    merged, dups = merge_and_deduplicate(chunk_records)
    grounded, report = ground_check(
        merged,
        raw_text=text,
        chunks_processed=len(chunks),
        duplicates_removed=dups,
    )
    rendered = render_grounded_brief(grounded, complete_fn=complete_fn, raw_text=text, report=report)
    return rendered, grounded, report
