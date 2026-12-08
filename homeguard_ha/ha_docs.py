"""Offline BM25 search over the Firecrawl-scraped Home Assistant 2026 documentation KB."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from .ha_purpose import HA_CONDITION_NAMES, HA_TRIGGER_NAMES
from .ha_services import HA_SERVICES

DEFAULT_KB_PATH = Path(__file__).resolve().parent / "ha_docs_kb.json"

_NAME_RE = re.compile(r"\b([a-z_]+)\.([a-z0-9_]+)\b")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_SPLIT_RE = re.compile(r"[._-]+")
_STOP_WORDS = frozenset(
    {
        "the",
        "this",
        "that",
        "with",
        "into",
        "your",
        "home",
        "assistant",
        "does",
        "how",
        "what",
        "when",
        "where",
        "which",
        "can",
        "use",
        "using",
        "are",
        "was",
        "were",
        "been",
        "have",
        "has",
        "you",
        "they",
        "them",
        "their",
        "will",
        "would",
        "should",
        "could",
    }
)


def tokenize_ha(text: str) -> list[str]:
    """Tokenize HA docs/queries while preserving compound identifiers and YAML keywords."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall((text or "").lower()):
        if raw in _STOP_WORDS:
            continue
        tokens.append(raw)
        if "_" in raw or "." in raw or "-" in raw:
            for sub in _SPLIT_RE.split(raw):
                if sub and sub != raw and sub not in _STOP_WORDS:
                    tokens.append(sub)
    return tokens


def _extract_compound_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall((text or "").lower()) if ("_" in t or "." in t) and t not in _STOP_WORDS}


def _truncate_snippet(text: str, max_chars: int) -> str:
    clean = (text or "").strip()
    if len(clean) <= max_chars:
        return clean
    cutoff = max_chars - 3
    lines = clean[:cutoff].splitlines()
    if len(lines) > 1:
        joined = "\n".join(lines[:-1]).rstrip()
        if len(joined) >= max_chars // 2:
            return joined + "\n..."
    return clean[:cutoff].rstrip() + "..."


class HADocsIndex:
    """In-memory Okapi BM25 index over Firecrawl-scraped HA documentation chunks."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = list(chunks)
        self._n_docs = len(self._chunks)
        self._text_tfs: list[Counter[str]] = []
        self._header_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._compounds: list[set[str]] = []
        df: Counter[str] = Counter()

        for chunk in self._chunks:
            title = str(chunk.get("title") or "")
            section = str(chunk.get("section") or "")
            category = str(chunk.get("category") or "")
            body = str(chunk.get("text") or "")

            header_toks = tokenize_ha(f"{title} {section} {category}")
            text_toks = tokenize_ha(body)

            header_tf = Counter(header_toks)
            text_tf = Counter(text_toks)
            self._header_tfs.append(header_tf)
            self._text_tfs.append(text_tf)
            self._doc_lens.append(max(1, len(text_toks)))
            self._compounds.append(_extract_compound_tokens(f"{title} {section} {body}"))

            for term in set(text_toks) | set(header_toks):
                df[term] += 1

        self._avg_dl = (sum(self._doc_lens) / self._n_docs) if self._n_docs else 1.0
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self._n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    @property
    def chunk_count(self) -> int:
        return self._n_docs

    @classmethod
    def from_kb_payload(cls, payload: dict[str, Any]) -> HADocsIndex:
        return cls(list(payload.get("chunks") or []))

    @classmethod
    def from_file(cls, path: Path) -> HADocsIndex:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_kb_payload(payload)

    def search(
        self,
        query: str,
        *,
        max_results: int = 3,
        max_snippet_chars: int = 900,
    ) -> list[dict[str, Any]]:
        """Rank chunks with Okapi BM25 plus header and compound-identifier boosts."""
        if not self._n_docs:
            return []
        q_tokens = tokenize_ha(query)
        if not q_tokens:
            return []
        q_unique = list(dict.fromkeys(q_tokens))
        q_compounds = _extract_compound_tokens(query)

        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, int]] = []

        for idx in range(self._n_docs):
            text_tf = self._text_tfs[idx]
            header_tf = self._header_tfs[idx]
            dl = self._doc_lens[idx]
            norm_len = k1 * (1.0 - b + b * dl / self._avg_dl)
            score = 0.0

            for term in q_unique:
                idf = self._idf.get(term)
                if idf is None:
                    continue
                tf = float(text_tf.get(term, 0)) + 2.5 * float(header_tf.get(term, 0))
                if tf <= 0.0:
                    continue
                score += idf * (tf * (k1 + 1.0)) / (tf + norm_len)

            if q_compounds:
                matches = q_compounds & self._compounds[idx]
                if matches:
                    score += sum(1.5 * self._idf.get(c, 1.0) for c in matches)

            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda item: (-item[0], item[1]))
        results: list[dict[str, Any]] = []
        for score, idx in scored[:max_results]:
            chunk = self._chunks[idx]
            results.append(
                {
                    "title": str(chunk.get("title") or ""),
                    "section": str(chunk.get("section") or ""),
                    "category": str(chunk.get("category") or ""),
                    "url": str(chunk.get("url") or ""),
                    "score": round(score, 3),
                    "snippet": _truncate_snippet(str(chunk.get("text") or ""), max_snippet_chars),
                }
            )
        return results


@lru_cache(maxsize=1)
def get_default_docs_index() -> HADocsIndex:
    """Load and cache the bundled docs index; raises FileNotFoundError when `ha_docs_kb.json` is missing."""
    return HADocsIndex.from_file(DEFAULT_KB_PATH)


def _coerce_max_results(max_results: Any, default: int = 3) -> int:
    if max_results is None or isinstance(max_results, bool):
        return default
    try:
        val = int(float(max_results))
    except (TypeError, ValueError):
        return default
    return max(1, min(5, val))


def lookup_ha_names(query: str, *, skip: frozenset[str] = frozenset()) -> list[str]:
    """Say, for each `domain.name` in the query, whether Home Assistant 2026.12 has that action, trigger or condition.

    A miss lists what the domain does offer; names in `skip` (the home's entity ids) and unmodelled domains are left out.
    """
    verdicts: list[str] = []
    for domain, name in dict.fromkeys(_NAME_RE.findall((query or "").lower())):
        full = f"{domain}.{name}"
        actions = HA_SERVICES.get(domain, frozenset())
        triggers = sorted(n for n in HA_TRIGGER_NAMES if n.partition(".")[0] == domain)
        conditions = sorted(n for n in HA_CONDITION_NAMES if n.partition(".")[0] == domain)
        if full in skip or not (actions or triggers or conditions):
            continue
        kinds = [
            kind
            for kind, hit in (
                ("action", name in actions),
                ("trigger", full in HA_TRIGGER_NAMES),
                ("condition", full in HA_CONDITION_NAMES),
            )
            if hit
        ]
        if kinds:
            verdicts.append(f"`{full}` is a Home Assistant 2026.12 {' and '.join(kinds)}.")
            continue
        offered = "; ".join(
            f"{label} {', '.join(items)}"
            for label, items in (
                ("actions", [f"{domain}.{a}" for a in sorted(actions)]),
                ("triggers", triggers),
                ("conditions", conditions),
            )
            if items
        )
        verdicts.append(f"Home Assistant 2026.12 has no `{full}`. The {domain} domain offers {offered}.")
    return verdicts


def search_ha_docs(
    query: str,
    *,
    max_results: Any = 3,
    index: HADocsIndex | None = None,
    max_snippet_chars: int = 900,
) -> dict[str, Any]:
    """Search the offline Home Assistant 2026 docs KB and return JSON-serializable results."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "Query must not be empty."}

    limit = _coerce_max_results(max_results, default=3)
    idx = index if index is not None else get_default_docs_index()
    results = idx.search(q, max_results=limit, max_snippet_chars=max_snippet_chars)
    return {
        "ok": True,
        "query": q,
        "count": len(results),
        "results": results,
    }
