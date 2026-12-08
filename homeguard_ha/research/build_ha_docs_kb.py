"""Build an offline Home Assistant 2026 documentation knowledge base via Firecrawl.

Scrapes general official home-assistant.io documentation pages once via Firecrawl
(or converts the already-scraped `ha_2026_schema_reference.json` offline) into
clean section chunks for the zero-network BM25 `ha_search_docs` tool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any

from .collect_real_requests import CrawlPolicy, Firecrawl, _now, find_api_key

HA_DOC_URLS: list[tuple[str, str]] = [
    # Core automation concepts & YAML syntax
    ("automation", "https://www.home-assistant.io/docs/automation/"),
    ("automation", "https://www.home-assistant.io/docs/automation/yaml/"),
    ("automation", "https://www.home-assistant.io/docs/automation/trigger/"),
    ("automation", "https://www.home-assistant.io/docs/automation/condition/"),
    ("automation", "https://www.home-assistant.io/docs/automation/action/"),
    ("automation", "https://www.home-assistant.io/docs/automation/modes/"),
    ("automation", "https://www.home-assistant.io/docs/automation/troubleshooting/"),
    # Script building blocks
    ("scripts", "https://www.home-assistant.io/docs/scripts/"),
    ("scripts", "https://www.home-assistant.io/docs/scripts/conditions/"),
    ("scripts", "https://www.home-assistant.io/docs/scripts/perform-actions/"),
    ("scripts", "https://www.home-assistant.io/building-blocks/wait_for_trigger/"),
    ("scripts", "https://www.home-assistant.io/building-blocks/choose/"),
    ("scripts", "https://www.home-assistant.io/building-blocks/parallel/"),
    ("scripts", "https://www.home-assistant.io/building-blocks/repeat_count/"),
    ("scripts", "https://www.home-assistant.io/building-blocks/repeat_while/"),
    ("scripts", "https://www.home-assistant.io/building-blocks/repeat_until/"),
    ("scripts", "https://www.home-assistant.io/building-blocks/repeat_for_each/"),
    ("scripts", "https://www.home-assistant.io/building-blocks/if/"),
    ("scripts", "https://www.home-assistant.io/building-blocks/stop/"),
    ("scripts", "https://www.home-assistant.io/building-blocks/variables/"),
    ("scripts", "https://www.home-assistant.io/building-blocks/wait_template/"),
    ("scripts", "https://www.home-assistant.io/building-blocks/sequence/"),
    ("scripts", "https://www.home-assistant.io/building-blocks/condition/"),
    ("scripts", "https://www.home-assistant.io/building-blocks/delay/"),
    # Triggers
    ("triggers", "https://www.home-assistant.io/triggers/state/"),
    ("triggers", "https://www.home-assistant.io/triggers/numeric_state/"),
    ("triggers", "https://www.home-assistant.io/triggers/time/"),
    ("triggers", "https://www.home-assistant.io/triggers/template/"),
    ("triggers", "https://www.home-assistant.io/triggers/sun.sunset/"),
    ("triggers", "https://www.home-assistant.io/triggers/door.opened/"),
    ("triggers", "https://www.home-assistant.io/triggers/motion.detected/"),
    # Conditions
    ("conditions", "https://www.home-assistant.io/conditions/time/"),
    ("conditions", "https://www.home-assistant.io/conditions/sun/"),
    ("conditions", "https://www.home-assistant.io/conditions/numeric_state/"),
    # Templating & template sensors
    ("templating", "https://www.home-assistant.io/docs/configuration/templating/"),
    ("templating", "https://www.home-assistant.io/docs/templating/errors/"),
    ("templating", "https://www.home-assistant.io/integrations/template/"),
    # Helpers
    ("helpers", "https://www.home-assistant.io/integrations/input_number/"),
    ("helpers", "https://www.home-assistant.io/integrations/input_boolean/"),
    ("helpers", "https://www.home-assistant.io/integrations/input_select/"),
    # Common home control domains
    ("domains", "https://www.home-assistant.io/integrations/climate/"),
    ("domains", "https://www.home-assistant.io/integrations/vacuum/"),
    ("domains", "https://www.home-assistant.io/integrations/lock/"),
    ("domains", "https://www.home-assistant.io/integrations/cover/"),
    ("domains", "https://www.home-assistant.io/integrations/light/"),
    ("domains", "https://www.home-assistant.io/integrations/notify/"),
    # 2026 release notes (breaking changes & renames)
    ("releases", "https://www.home-assistant.io/blog/2026/07/01/release-20267/"),
]

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|/)[^)]+\)")
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*```")
_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:"
    r"edit this page|"
    r"provide feedback|"
    r"on this page|"
    r"table of contents|"
    r"related topics|"
    r"skip to (?:main )?content|"
    r"was this page helpful\??|"
    r"copy|"
    r"yaml|"
    r"search`*\s*`*k`*|"
    r"looking for your configuration file\??"
    r")\s*$",
    re.IGNORECASE,
)


_MISSING_PAGE_MARKER = "this page does not exist"
_MIN_CHUNK_CHARS = 60
# A release post's patch-release sections (`2026.7.2 - July 10`) are bug-fix lists that crowd out real answers.
_PATCH_RELEASE_SECTION_RE = re.compile(r"^\d{4}\.\d+\.\d+ - ")


def clean_chunk_text(text: str) -> str:
    """Drop boilerplate lines (copy buttons, search box, nav prompts) from a chunk, keeping code fences whole."""
    out: list[str] = []
    in_fence = False
    for line in text.split("\n"):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence and _BOILERPLATE_LINE_RE.match(line.strip()):
            continue
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def keep_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Clean each chunk and drop patch-release changelogs and the chunks too short to answer anything."""
    kept = []
    for chunk in chunks:
        if _PATCH_RELEASE_SECTION_RE.match(str(chunk.get("section") or "")):
            continue
        text = clean_chunk_text(str(chunk.get("text") or ""))
        if len(text) >= _MIN_CHUNK_CHARS:
            kept.append({**chunk, "text": text})
    return kept


def _chunk_id(url: str, section: str, idx: int) -> str:
    digest = hashlib.sha1(f"{url}::{section}::{idx}".encode()).hexdigest()[:10]
    slug = re.sub(r"[^a-z0-9]+", "_", urllib.parse.urlsplit(url).path.strip("/").lower()).strip("_") or "ha_doc"
    return f"{slug}_{idx}_{digest}"


def _clean_prose_line(line: str) -> str | None:
    stripped = _MD_IMAGE_RE.sub("", line).strip()
    if not stripped:
        return ""
    if _BOILERPLATE_LINE_RE.match(stripped):
        return None
    cleaned = _MD_LINK_RE.sub(r"\1", stripped)
    return re.sub(r"[ \t]+", " ", cleaned).strip()


def _split_blocks(markdown: str) -> list[tuple[str, list[str]]]:
    """Split markdown into ``(section_heading, blocks)`` while keeping fenced code blocks intact."""
    raw = _HTML_COMMENT_RE.sub("", markdown or "").replace("\r\n", "\n")
    sections: list[tuple[str, list[str]]] = []
    cur_section = "Overview"
    cur_blocks: list[str] = []
    prose_buf: list[str] = []
    fence_buf: list[str] = []
    in_fence = False

    def flush_prose() -> None:
        if not prose_buf:
            return
        text = "\n".join(prose_buf).strip()
        prose_buf.clear()
        if text:
            cur_blocks.append(text)

    for line in raw.split("\n"):
        if _FENCE_RE.match(line):
            if not in_fence:
                flush_prose()
                in_fence = True
                fence_buf = [line.rstrip()]
            else:
                fence_buf.append(line.rstrip())
                cur_blocks.append("\n".join(fence_buf))
                fence_buf = []
                in_fence = False
            continue

        if in_fence:
            fence_buf.append(line.rstrip())
            continue

        heading_match = _HEADING_RE.match(line)
        if heading_match:
            flush_prose()
            if cur_blocks:
                sections.append((cur_section, cur_blocks))
                cur_blocks = []
            cur_section = _MD_LINK_RE.sub(r"\1", heading_match.group(2)).strip()
            continue

        cleaned = _clean_prose_line(line)
        if cleaned is None:
            continue
        if cleaned == "":
            flush_prose()
        else:
            prose_buf.append(cleaned)

    if fence_buf:
        cur_blocks.append("\n".join(fence_buf))
    flush_prose()
    if cur_blocks:
        sections.append((cur_section, cur_blocks))
    return sections


def _split_oversized_block(block: str, max_chunk_chars: int) -> list[str]:
    if len(block) <= max_chunk_chars:
        return [block]
    parts: list[str] = []
    lines = block.split("\n")
    buf: list[str] = []
    buf_len = 0
    for line in lines:
        add_len = len(line) + (1 if buf else 0)
        if buf and buf_len + add_len > max_chunk_chars:
            parts.append("\n".join(buf))
            buf = [line]
            buf_len = len(line)
        else:
            buf.append(line)
            buf_len += add_len
    if buf:
        parts.append("\n".join(buf))
    return parts


def chunk_markdown_page(
    markdown: str,
    *,
    url: str,
    title: str,
    category: str,
    max_chunk_chars: int = 1200,
) -> list[dict[str, Any]]:
    """Split a scraped markdown page into heading-aware chunks under ``max_chunk_chars``."""
    sections = _split_blocks(markdown)
    chunks: list[dict[str, Any]] = []
    idx = 0

    for section, raw_blocks in sections:
        blocks: list[str] = []
        for blk in raw_blocks:
            blocks.extend(_split_oversized_block(blk, max_chunk_chars))

        current: list[str] = []
        current_len = 0
        for blk in blocks:
            sep_len = 2 if current else 0
            if current and current_len + sep_len + len(blk) > max_chunk_chars:
                chunks.append(
                    {
                        "id": _chunk_id(url, section, idx),
                        "url": url,
                        "title": title,
                        "section": section,
                        "category": category,
                        "text": "\n\n".join(current),
                    }
                )
                idx += 1
                current = [blk]
                current_len = len(blk)
            else:
                current.append(blk)
                current_len += sep_len + len(blk)

        if current:
            chunks.append(
                {
                    "id": _chunk_id(url, section, idx),
                    "url": url,
                    "title": title,
                    "section": section,
                    "category": category,
                    "text": "\n\n".join(current),
                }
            )
            idx += 1

    return chunks


def _infer_category(url: str) -> str:
    path = urllib.parse.urlsplit(url).path.lower()
    if "/blog/" in path:
        return "releases"
    if "/triggers/" in path:
        return "triggers"
    if "/conditions/" in path:
        return "conditions"
    if "/building-blocks/" in path or "/docs/scripts/" in path:
        return "scripts"
    if "/templating/" in path or "/integrations/template/" in path:
        return "templating"
    if "/integrations/input_" in path:
        return "helpers"
    if "/integrations/" in path:
        return "domains"
    return "automation"


def _pack_lines_to_chunks(
    lines: list[str],
    *,
    url: str,
    title: str,
    section: str,
    category: str,
    max_chunk_chars: int,
    start_idx: int,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    cur: list[str] = []
    cur_len = 0
    idx = start_idx

    for item in lines:
        sep = 2 if cur else 0
        if cur and cur_len + sep + len(item) > max_chunk_chars:
            chunks.append(
                {
                    "id": _chunk_id(url, section, idx),
                    "url": url,
                    "title": title,
                    "section": section,
                    "category": category,
                    "text": "\n\n".join(cur),
                }
            )
            idx += 1
            cur = [item]
            cur_len = len(item)
        else:
            cur.append(item)
            cur_len += sep + len(item)

    if cur:
        chunks.append(
            {
                "id": _chunk_id(url, section, idx),
                "url": url,
                "title": title,
                "section": section,
                "category": category,
                "text": "\n\n".join(cur),
            }
        )
    return chunks


def build_kb_from_schema_reference(
    schema_ref_path: Path,
    *,
    max_chunk_chars: int = 1200,
) -> dict[str, Any]:
    """Convert `ha_2026_schema_reference.json` into section chunks with zero network calls."""
    raw = json.loads(schema_ref_path.read_text(encoding="utf-8"))
    pages = raw.get("pages", [])
    chunks: list[dict[str, Any]] = []
    urls: list[str] = []

    for page in pages:
        url = str(page.get("url", ""))
        title = str(page.get("title", url))
        category = _infer_category(url)
        urls.append(url)

        facts = [
            f"- {_MD_LINK_RE.sub(r'\1', str(fact)).strip()}" for fact in page.get("facts", []) if str(fact).strip()
        ]
        examples = [f"```yaml\n{str(ex).strip()}\n```" for ex in page.get("yaml_examples", []) if str(ex).strip()]

        idx = 0
        if facts:
            fact_chunks = _pack_lines_to_chunks(
                facts,
                url=url,
                title=title,
                section="Reference Rules",
                category=category,
                max_chunk_chars=max_chunk_chars,
                start_idx=idx,
            )
            chunks.extend(fact_chunks)
            idx += len(fact_chunks)
        if examples:
            ex_chunks = _pack_lines_to_chunks(
                examples,
                url=url,
                title=title,
                section="YAML Examples",
                category=category,
                max_chunk_chars=max_chunk_chars,
                start_idx=idx,
            )
            chunks.extend(ex_chunks)

    return {
        "about": "Home Assistant 2026 documentation knowledge base for offline BM25 search (built from Firecrawl schema reference).",
        "source": "firecrawl_schema_reference",
        "license": raw.get("license", "Excerpts of home-assistant.io documentation (CC BY-NC-SA 4.0)."),
        "fetched_at": raw.get("fetched_at", _now()),
        "pages_scraped": len(pages),
        "chunk_count": len(chunks),
        "credits_used": 0,
        "urls": urls,
        "chunks": chunks,
    }


def build_kb_via_firecrawl(
    client: Firecrawl,
    urls: list[tuple[str, str]] | None = None,
    *,
    max_chunk_chars: int = 1200,
) -> dict[str, Any]:
    """Scrape official Home Assistant documentation URLs via Firecrawl and chunk them cleanly."""
    targets = HA_DOC_URLS if urls is None else urls
    chunks: list[dict[str, Any]] = []
    scraped_urls: list[str] = []

    for category, url in targets:
        page = client.scrape(url)
        if not page:
            continue
        markdown = str(page.get("markdown") or "")
        meta = page.get("metadata") or {}
        title = str(meta.get("title") or url).strip()
        if not markdown.strip() or _MISSING_PAGE_MARKER in f"{title}\n{markdown[:400]}".lower():
            sys.stderr.write(f"skipped (empty or missing page): {url}\n")
            continue
        page_chunks = keep_chunks(
            chunk_markdown_page(markdown, url=url, title=title, category=category, max_chunk_chars=max_chunk_chars)
        )
        if page_chunks:
            scraped_urls.append(url)
            chunks.extend(page_chunks)

    return {
        "about": "Home Assistant 2026 documentation knowledge base for offline BM25 search (scraped via Firecrawl).",
        "source": "firecrawl",
        "license": "Excerpts of home-assistant.io documentation (CC BY-NC-SA 4.0); each chunk retains its source URL.",
        "fetched_at": _now(),
        "pages_scraped": len(scraped_urls),
        "chunk_count": len(chunks),
        "credits_used": int(client.usage.get("scrapes", 0)),
        "urls": scraped_urls,
        "chunks": chunks,
    }


def main(argv: list[str] | None = None) -> int:
    research_dir = Path(__file__).resolve().parent
    default_out = research_dir.parent / "ha_docs_kb.json"
    default_schema_ref = research_dir / "ha_2026_schema_reference.json"
    default_env = Path(__file__).resolve().parents[2] / ".env"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=default_out, help="Output KB JSON path.")
    parser.add_argument(
        "--from-schema-ref",
        action="store_true",
        help="Build offline from ha_2026_schema_reference.json without Firecrawl API calls.",
    )
    parser.add_argument(
        "--schema-ref",
        type=Path,
        default=default_schema_ref,
        help="Path to ha_2026_schema_reference.json for --from-schema-ref.",
    )
    parser.add_argument("--max-credits", type=int, default=60, help="Maximum Firecrawl credits for live scrape.")
    parser.add_argument("--min-interval", type=float, default=1.0, help="Minimum seconds between HTTP calls.")
    parser.add_argument("--max-chunk-chars", type=int, default=1200, help="Maximum characters per KB chunk.")
    parser.add_argument(
        "--env-file", type=Path, default=default_env, help="Optional .env file with FIRECRAWL_API_KEY."
    )
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="Scrape only the pages --out does not hold yet and merge them in; re-cleans the existing chunks.",
    )
    args = parser.parse_args(argv)

    if args.from_schema_ref:
        if not args.schema_ref.is_file():
            sys.stderr.write(f"Schema reference not found: {args.schema_ref}\n")
            return 2
        kb = build_kb_from_schema_reference(args.schema_ref, max_chunk_chars=args.max_chunk_chars)
    else:
        key = find_api_key(args.env_file)
        if not key:
            sys.stderr.write("FIRECRAWL_API_KEY is not set (environment or --env-file).\n")
            return 2
        existing = json.loads(args.out.read_text(encoding="utf-8")) if args.only_missing else None
        have = set(existing["urls"]) if existing else set()
        targets = [(cat, url) for cat, url in HA_DOC_URLS if url not in have]
        client = Firecrawl(key, CrawlPolicy(args.min_interval))
        credits_before = client.start_budget(args.max_credits)
        kb = build_kb_via_firecrawl(client, targets, max_chunk_chars=args.max_chunk_chars)
        credits_after = client.credits_remaining()
        if credits_before is not None and credits_after is not None:
            kb["credits_used"] = credits_before - credits_after
        if existing:
            listed = {url for _, url in HA_DOC_URLS}
            old_chunks = keep_chunks([c for c in existing["chunks"] if c["url"] in listed])
            kb["chunks"] = old_chunks + kb["chunks"]
            kb["urls"] = [u for u in existing["urls"] if u in listed] + kb["urls"]
            kb["pages_scraped"] = len(kb["urls"])
            kb["chunk_count"] = len(kb["chunks"])
            kb["credits_used"] += int(existing.get("credits_used", 0))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(kb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        "out": str(args.out),
        "source": kb["source"],
        "pages_scraped": kb["pages_scraped"],
        "chunk_count": kb["chunk_count"],
        "credits_used": kb["credits_used"],
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
