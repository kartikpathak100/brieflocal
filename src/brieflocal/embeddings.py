"""Lightweight offline dense embeddings for hybrid semantic + FTS5 meeting retrieval.

Zero network downloads, zero external runtime deps: projects stemmed tokens, character n-grams,
and software/meeting concept synonyms into an L2-normalized dense vector stored in SQLite BLOBs.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct

DEFAULT_DIM = 256

_CONCEPT_CLUSTERS: dict[str, tuple[str, ...]] = {
    "retention": ("retention", "retain", "keep", "kept", "ttl", "expire", "expiration", "expiry", "archive", "purge", "cleanup", "store", "storage", "days"),
    "webhook": ("webhook", "webhooks", "callback", "callbacks", "event", "events", "payload", "dead-letter", "dlq", "delivery", "endpoint"),
    "latency": ("latency", "slow", "timeout", "timeouts", "504", "429", "bottleneck", "spike", "performance", "ms", "seconds", "choking"),
    "deploy": ("deploy", "deployment", "ship", "release", "rollout", "launch", "production", "prod", "staging", "stage", "live"),
    "rollback": ("rollback", "revert", "undo", "disable", "defer", "postpone", "pause", "stop", "drop", "cancel", "remove", "off"),
    "enable": ("enable", "activate", "turn", "restore", "unlock", "resume", "approve", "approved", "keep", "adopt"),
    "auth": ("auth", "authentication", "authorization", "login", "oauth", "sso", "jwt", "token", "session", "credential", "credentials", "rbac"),
    "database": ("database", "db", "sql", "sqlite", "postgres", "index", "indexed", "unindexed", "join", "joins", "migration", "schema", "query", "cache", "redis"),
    "security": ("security", "soc2", "compliance", "audit", "privacy", "encrypt", "encrypted", "nda", "pii", "gdpr", "permission", "permissions"),
    "pricing": ("price", "pricing", "cost", "budget", "tier", "plan", "billing", "invoice", "discount", "revenue", "contract"),
    "telemetry": ("telemetry", "analytics", "metrics", "graph", "chart", "dashboard", "monitoring", "alert", "alerts", "logging", "logs"),
    "policy": ("policy", "policies", "rule", "rules", "standard", "guideline", "sla", "limit", "threshold"),
}

_SYNONYM_TO_CONCEPTS: dict[str, list[str]] = {}
for _concept, _words in _CONCEPT_CLUSTERS.items():
    for _w in _words:
        _SYNONYM_TO_CONCEPTS.setdefault(_w, []).append(_concept)


def _stem(tok: str) -> str:
    for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ities", "ity", "ness", "able", "ed", "es", "er", "ly", "s"):
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            return tok[: -len(suf)]
    return tok


def _hash_bucket(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest[:4], "little")
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return val % dim, sign


def embed_text(text: str, dim: int = DEFAULT_DIM) -> list[float]:
    """Compute a normalized dense semantic vector for a chunk or query."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9][a-z0-9_-]*", text.lower())
    if not tokens:
        return vec

    for raw_tok in tokens:
        # Stemmed word feature
        st = _stem(raw_tok)
        idx, sign = _hash_bucket(f"w:{st}", dim)
        vec[idx] += sign * 1.0

        # Concept cluster expansion for paraphrase recall
        for part in re.split(r"[-_]", raw_tok):
            for concept in _SYNONYM_TO_CONCEPTS.get(part, ()) or _SYNONYM_TO_CONCEPTS.get(_stem(part), ()):
                c_idx, c_sign = _hash_bucket(f"c:{concept}", dim)
                vec[c_idx] += c_sign * 2.2

        # Character n-grams for typos / technical acronyms / compound terms
        if len(raw_tok) >= 4:
            padded = f"<{raw_tok}>"
            for n in (3, 4):
                for i in range(0, len(padded) - n + 1):
                    g_idx, g_sign = _hash_bucket(f"g:{padded[i:i + n]}", dim)
                    vec[g_idx] += g_sign * 0.25

    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def pack_vector(vec: list[float]) -> bytes:
    """Serialize float vector into compact little-endian float32 bytes for SQLite BLOB storage."""
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes) -> list[float]:
    """Deserialize float32 BLOB back into a list of floats."""
    if not blob:
        return []
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob[: count * 4]))


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity for pre-normalized or arbitrary vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    return round(float(dot), 6)
