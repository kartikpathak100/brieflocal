"""Codebase-aware glossary, STT typo normalization, and repo entity linking."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    "models",
    "adapters",
    "dist",
    "build",
}
_COMMON_WORDS = {
    "about", "after", "again", "before", "build", "check", "clean", "clear", "close",
    "could", "create", "error", "every", "files", "first", "fixed", "issue", "later",
    "local", "merge", "other", "patch", "point", "quick", "ready", "right", "route",
    "should", "start", "still", "table", "tests", "their", "there", "these", "thing",
    "think", "those", "today", "using", "where", "which", "while", "world", "would",
}


@dataclass
class Glossary:
    """Repository symbols, branches, files, and domain vocabulary for STT cleanup and entity linking."""

    files: list[str] = field(default_factory=list)
    branches: list[str] = field(default_factory=list)
    terms: list[str] = field(default_factory=list)
    aliases: dict[str, str] = field(default_factory=dict)


def _read_git_branches(repo: Path) -> list[str]:
    git_dir = repo / ".git"
    if not git_dir.exists():
        return []
    branches: list[str] = []
    head_file = git_dir / "HEAD"
    if head_file.is_file():
        head_text = head_file.read_text(encoding="utf-8", errors="ignore").strip()
        if head_text.startswith("ref: refs/heads/"):
            branches.append(head_text[len("ref: refs/heads/") :].strip())
    heads_dir = git_dir / "refs" / "heads"
    if heads_dir.is_dir():
        for fp in heads_dir.rglob("*"):
            if fp.is_file():
                rel = fp.relative_to(heads_dir).as_posix()
                if rel not in branches:
                    branches.append(rel)
    return sorted(dict.fromkeys(branches))


def _load_vocab(vocab_path: Path) -> tuple[list[str], dict[str, str]]:
    raw = vocab_path.read_text(encoding="utf-8")
    terms: list[str] = []
    aliases: dict[str, str] = {}
    if vocab_path.suffix.lower() == ".json":
        obj = json.loads(raw)
        if isinstance(obj, dict):
            terms = [str(t).strip() for t in obj.get("terms", []) if str(t).strip()]
            raw_aliases = obj.get("aliases", {})
            if isinstance(raw_aliases, dict):
                aliases = {str(k).strip().lower(): str(v).strip() for k, v in raw_aliases.items() if str(k).strip() and str(v).strip()}
        elif isinstance(obj, list):
            terms = [str(t).strip() for t in obj if str(t).strip()]
        return terms, aliases

    for raw_ln in raw.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if "->" in ln:
            left, right = ln.split("->", 1)
            aliases[left.strip().lower()] = right.strip()
            terms.append(right.strip())
        elif ":" in ln:
            left, right = ln.split(":", 1)
            aliases[left.strip().lower()] = right.strip()
            terms.append(right.strip())
        else:
            terms.append(ln)
    return list(dict.fromkeys(terms)), aliases


def build_glossary(
    repo_path: Path | str | None = None,
    vocab_path: Path | str | None = None,
    *,
    max_files: int = 2000,
) -> Glossary:
    """Scan a workspace repo and/or custom vocabulary file to build a Glossary."""
    files: list[str] = []
    branches: list[str] = []
    terms: list[str] = []
    aliases: dict[str, str] = {}

    if repo_path is not None:
        root = Path(repo_path).expanduser().resolve()
        if root.is_dir():
            branches = _read_git_branches(root)
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [
                    d for d in sorted(dirnames)
                    if d not in _SKIP_DIRS and not d.endswith(".egg-info")
                ]
                for fn in sorted(filenames):
                    rel = (Path(dirpath) / fn).relative_to(root).as_posix()
                    files.append(rel)
                    if len(files) >= max_files:
                        break
                if len(files) >= max_files:
                    break
            for fp in files:
                name = Path(fp).name
                stem = Path(fp).stem
                if len(stem) >= 3 and stem not in ("init", "__init__", "main", "test"):
                    terms.append(stem)
                if "." in name:
                    terms.append(name)

    if vocab_path is not None:
        vp = Path(vocab_path).expanduser().resolve()
        if vp.is_file():
            v_terms, v_aliases = _load_vocab(vp)
            terms.extend(v_terms)
            aliases.update(v_aliases)

    terms.extend(branches)
    return Glossary(
        files=list(dict.fromkeys(files)),
        branches=branches,
        terms=list(dict.fromkeys(terms)),
        aliases=aliases,
    )


def fix_transcript_typos(text: str, glossary: Glossary) -> tuple[str, list[dict[str, str]]]:
    """Normalize ASR transcription typos using glossary aliases and domain terms."""
    out = text
    corrections: list[dict[str, str]] = []

    # 1. Exact phrase/alias substitutions (longest alias first)
    for src_alias in sorted(glossary.aliases, key=len, reverse=True):
        target = glossary.aliases[src_alias]
        pat = re.compile(rf"(?<!\w){re.escape(src_alias)}(?!\w)", re.I)

        def _repl(match: re.Match[str], dst: str = target) -> str:
            orig = match.group(0)
            if orig != dst:
                corrections.append({"from": orig, "to": dst})
            return dst

        out = pat.sub(_repl, out)

    # 2. Exact case normalization for domain terms / acronyms (skip simple lowercase common words)
    term_candidates = [
        t for t in glossary.terms
        if len(t) >= 3 and not t.islower()
    ]
    for term in sorted(term_candidates, key=len, reverse=True):
        pat = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.I)

        def _case_repl(match: re.Match[str], dst: str = term) -> str:
            orig = match.group(0)
            if orig != dst and orig.lower() == dst.lower():
                corrections.append({"from": orig, "to": dst})
            return dst

        out = pat.sub(_case_repl, out)

    # 3. Conservative fuzzy single-token fix against non-path glossary vocabulary
    vocab_tokens = [t for t in glossary.terms if "/" not in t and " " not in t and len(t) >= 4]
    if vocab_tokens:
        token_re = re.compile(r"\b([A-Za-z][A-Za-z0-9_-]{3,})\b")

        def _fuzzy_repl(match: re.Match[str]) -> str:
            tok = match.group(1)
            low = tok.lower()
            if low in _COMMON_WORDS or any(t.lower() == low for t in vocab_tokens):
                return tok
            scored: list[tuple[float, str]] = []
            for cand in vocab_tokens:
                if abs(len(cand) - len(tok)) > 2:
                    continue
                ratio = SequenceMatcher(None, low, cand.lower()).ratio()
                if ratio >= 0.88:
                    scored.append((ratio, cand))
            if len(scored) == 1:
                best = scored[0][1]
                if best != tok:
                    corrections.append({"from": tok, "to": best})
                return best
            return tok

        out = token_re.sub(_fuzzy_repl, out)

    # Deduplicate correction log entries
    deduped: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for c in corrections:
        key = (c["from"], c["to"])
        if key not in seen:
            seen.add(key)
            deduped.append(c)
    return out, deduped


def _match_files(text: str, files: list[str]) -> list[str]:
    low = text.lower()
    matched: list[str] = []
    for rel in files:
        base = Path(rel).name
        if rel.lower() in low or re.search(rf"(?<![\w/]){re.escape(base.lower())}(?!\w)", low):
            matched.append(rel)
    return list(dict.fromkeys(matched))


def link_entities(structured: dict[str, Any], glossary: Glossary) -> dict[str, Any]:
    """Attach linked workspace files, branches, and domain terms to a structured brief."""
    out = dict(structured)
    found_files: list[str] = []
    found_branches: list[str] = []
    found_terms: list[str] = []

    blob_parts = [
        str(out.get("summary", "")),
        *(str(x) for x in out.get("blockers", []) or []),
        *(str(x) for x in out.get("decisions", []) or []),
        *(str(x) for x in out.get("risks", []) or []),
    ]

    updated_actions: list[dict[str, Any]] = []
    for raw_act in out.get("action_items", []) or []:
        if not isinstance(raw_act, dict):
            continue
        act = dict(raw_act)
        task_text = str(act.get("task", ""))
        blob_parts.append(task_text)
        act_files = _match_files(task_text, glossary.files)
        if act_files:
            act["linked_files"] = act_files
            found_files.extend(act_files)
        updated_actions.append(act)
    out["action_items"] = updated_actions

    full_blob = "\n".join(blob_parts)
    found_files.extend(_match_files(full_blob, glossary.files))
    for br in glossary.branches:
        if len(br) >= 3 and re.search(rf"(?<!\w){re.escape(br)}(?!\w)", full_blob, re.I):
            found_branches.append(br)
    for term in glossary.terms:
        if "/" not in term and "." not in term and len(term) >= 3:
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", full_blob, re.I):
                found_terms.append(term)

    out["linked_entities"] = {
        "files": list(dict.fromkeys(found_files)),
        "branches": list(dict.fromkeys(found_branches)),
        "terms": list(dict.fromkeys(found_terms)),
    }
    return out
