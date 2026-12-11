"""Schema-enforced meeting extraction (summary, decisions, action items, quotes, risks).

Reliability strategy for a 0.5B model: prefill the JSON opening so the model must continue JSON,
extract the first balanced object, validate against the schema, retry once, then fall back to a
deterministic heuristic extractor so the app never returns malformed data.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

SCHEMA_KEYS = ("summary", "decisions", "action_items", "risks", "quotes")

PROMPT = (
    "<notes>\n{notes}\n</notes>\n\n"
    "Extract from <notes> as JSON with exactly these keys: "
    '"summary" (string, 1-2 sentences), "decisions" (list of strings), '
    '"action_items" (list of {{"owner": string, "task": string, "due": string}}), '
    '"risks" (list of strings), "quotes" (list of short verbatim quotes). '
    "Use empty lists when nothing applies. Output JSON only."
)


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
    """Coerce to the schema; return None if unusable."""
    if not isinstance(obj, dict):
        return None
    out: dict[str, Any] = {"summary": str(obj.get("summary", "")).strip()}
    for key in ("decisions", "risks", "quotes"):
        v = obj.get(key, [])
        out[key] = [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []
    items = []
    raw = obj.get("action_items", [])
    for it in raw if isinstance(raw, list) else []:
        if isinstance(it, dict) and str(it.get("task", "")).strip():
            items.append({k: str(it.get(k, "")).strip() for k in ("owner", "task", "due")})
        elif isinstance(it, str) and it.strip():
            items.append({"owner": "", "task": it.strip(), "due": ""})
    out["action_items"] = items
    if not out["summary"] and not any(out[k] for k in ("decisions", "action_items", "risks", "quotes")):
        return None
    return out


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


_DUE = re.compile(r"\b(by|before|on)\s+((?:tomorrow|today|tonight|monday|tuesday|wednesday|thursday|friday|"
                  r"saturday|sunday|end of \w+)(?:\s+at\s+[\d:]+\s*(?:am|pm|a\.m\.|p\.m\.)?)?)", re.I)
_OWNER = re.compile(r"\b([A-Z][a-z]+)\s+(?:will|to|needs to|should|is going to)\b")


def heuristic_extract(text: str) -> dict[str, Any]:
    """Deterministic fallback: sentence heuristics for actions, decisions, risks."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", re.sub(r"\[\d\d:\d\d\]\s*", "", text)) if s.strip()]
    actions, decisions, risks = [], [], []
    for s in sents:
        low = s.lower()
        if re.search(r"\b(will|needs? to|should|must|going to)\b", low) and _OWNER.search(s):
            m, d = _OWNER.search(s), _DUE.search(s)
            actions.append({"owner": m.group(1) if m else "", "task": s.rstrip("."), "due": d.group(2) if d else ""})
        if re.search(r"\b(decid|agreed|approved|drop|cut|ship|deploy|confirmed)\w*", low):
            decisions.append(s.rstrip("."))
        if re.search(r"\b(block|risk|delay|late|concern|depend|still needs?|issue)\w*", low):
            risks.append(s.rstrip("."))
    return validate({"summary": " ".join(sents[:2]), "decisions": decisions[:5], "action_items": actions[:8],
                     "risks": risks[:5], "quotes": []}) or {
        "summary": "", "decisions": [], "action_items": [], "risks": [], "quotes": []}


def extract_structured(text: str, complete: Callable[..., str] | None) -> tuple[dict[str, Any], str]:
    """Return (structured, method) where method is 'llm', 'llm-retry' or 'heuristic'."""
    notes = text.strip()[:6000]
    if complete is not None and notes:
        prompt = PROMPT.format(notes=notes)
        for attempt, label in enumerate(("llm", "llm-retry")):
            try:
                raw = complete(prompt, prefill='{"summary": "', max_tokens=1024, temperature=0.0 if attempt == 0 else 0.3)
                parsed = parse_json_output(raw)
                if parsed:
                    # Backfill empty lists from heuristics so the small model's omissions don't lose actions.
                    h = heuristic_extract(notes)
                    if not parsed["action_items"]:
                        parsed["action_items"] = h["action_items"]
                    return parsed, label
            except Exception:
                break
    return heuristic_extract(notes), "heuristic"
