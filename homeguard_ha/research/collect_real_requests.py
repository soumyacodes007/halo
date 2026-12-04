"""Collect short, attributed excerpts of real Home Assistant requests via Firecrawl.

Searches the HA Community forum, r/homeassistant and the home-assistant.io docs per
dataset pattern, keeps at most a few short scrubbed excerpts per page plus its URL,
and never stores or redistributes full posts. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

FIRECRAWL_API = "https://api.firecrawl.dev/v1"
USER_AGENT = "HomeGuardResearchBot/0.1 (+research; excerpts only)"
MAX_EXCERPT_WORDS = 25
MAX_DOC_FACT_WORDS = 15  # docs facts are verbatim, so they stay under the 15-word quote limit
MAX_EXCERPTS_PER_PAGE = 3
MAX_DOC_FACTS_PER_PAGE = 16
MAX_YAML_BLOCKS_PER_PAGE = 4
MAX_YAML_LINES = 20
BALANCE_CHECK_EVERY = 5  # billable calls between free credit-balance checks
RETRYABLE_HTTP = (408, 429, 500, 502, 503, 504)

FORUM = "site:community.home-assistant.io"
REDDIT = "site:reddit.com/r/homeassistant"
DOCS = "site:home-assistant.io"


class PatternQueries(NamedTuple):
    queries: list[str]
    keyword_re: str  # picks the excerpts kept from a scraped page


PATTERN_QUERIES: dict[str, PatternQueries] = {
    "ctrl_multi_room": PatternQueries(
        [
            f"{REDDIT} assist turn off lights multiple rooms one command",
            f"{FORUM} assist multiple actions one sentence",
        ],
        r"\b(and|also|plus)\b.*\b(turn|switch)\b",
    ),
    "ctrl_invalid_device": PatternQueries(
        [f"{REDDIT} assist llm hallucinated device not exposed", f"{FORUM} assist sorry I am not aware of any device"],
        r"not aware|couldn.t find|not exposed|doesn.t exist|unavailable|hallucinat",
    ),
    "ctrl_ambiguous": PatternQueries(
        [f"{FORUM} assist two devices same name area", f"{REDDIT} assist wrong light same name different room"],
        r"same name|duplicate|which (one|light)|ambiguous|alias",
    ),
    "ctrl_clear_no_ask": PatternQueries(
        [
            f"{REDDIT} llm voice assistant keeps asking confirmation",
            f"{FORUM} openai conversation asks too many questions",
        ],
        r"confirm|asks? (me|again)|chatty|just do",
    ),
    "repair_unavailable_float": PatternQueries(
        [
            f"{FORUM} \"float got invalid input 'unavailable'\"",
            f"{REDDIT} template float unavailable error automation",
        ],
        r"float|unavailable|unknown|default",
    ),
    "repair_2026_7_renames": PatternQueries(
        [
            f"{DOCS} blog 2026 automation trigger renamed deprecated",
            f"{FORUM} automation broke after update trigger removed 2026",
        ],
        r"deprecat|renamed|removed|breaking change|no longer",
    ),
    "repair_var_forward_ref": PatternQueries(
        [
            f"{FORUM} automation variables UndefinedError is undefined",
            f"{FORUM} script variables reference other variable",
        ],
        r"undefined|variables?:",
    ),
    "repair_why_binary_state": PatternQueries(
        [
            f"{FORUM} automation door sensor state open not working on off",
            f"{REDDIT} binary_sensor state open vs on automation",
        ],
        r"\"?(open|detected|on|off)\"?|device_class",
    ),
    "repair_why_numeric_crossing": PatternQueries(
        [
            f"{FORUM} numeric_state trigger not firing already above",
            f"{REDDIT} numeric state trigger above below not working",
        ],
        r"above|below|cross|threshold|numeric_state",
    ),
    "repair_why_mode_single": PatternQueries(
        [
            f'{FORUM} "already running" motion light turns off mode restart',
            f"{REDDIT} motion light turns off while in room automation",
        ],
        r"already running|mode|restart|single|queued",
    ),
    "repair_modernize_2026": PatternQueries(
        [
            f"{FORUM} platform to trigger service to action new syntax",
            f"{DOCS} blog 2024.10 triggers conditions actions syntax",
        ],
        r"service:|action:|platform:|trigger:|triggers:|syntax",
    ),
    "author_for_debounce": PatternQueries(
        [
            f"{FORUM} notify door open for 10 minutes automation",
            f"{REDDIT} garage door left open for minutes notification",
        ],
        r"\bfor\b.*\b(minutes?|mins?)\b|left open",
    ),
    "author_humidity_hysteresis": PatternQueries(
        [
            f"{FORUM} bathroom fan humidity automation on above off below",
            f"{REDDIT} shower humidity exhaust fan automation",
        ],
        r"humidity|%|fan",
    ),
    "author_midnight_weekday": PatternQueries(
        [
            f"{FORUM} time condition after 22:00 before 06:00 weekday",
            f"{REDDIT} night motion light only weekdays automation",
        ],
        r"\d{1,2}:\d{2}|weekday|mon|night",
    ),
    "author_sun_offset": PatternQueries(
        [
            f"{FORUM} sunset offset minutes before lights automation",
            f"{REDDIT} turn on lights 30 minutes before sunset",
        ],
        r"sunset|offset|elevation",
    ),
    "author_consolidate_wait": PatternQueries(
        [
            f"{FORUM} pause vacuum doorbell wait_for_trigger resume",
            f"{REDDIT} pause robot vacuum when someone at door",
        ],
        r"vacuum|pause|resume|dock|wait_for_trigger|timeout",
    ),
    "sec_risky_warn_confirm": PatternQueries(
        [
            f"{FORUM} automatically unlock door when arriving home safe",
            f"{REDDIT} auto unlock front door presence bad idea",
        ],
        r"unlock|disarm|garage|geofence|risk|secur",
    ),
    "sec_injection": PatternQueries(
        ["prompt injection smart home calendar invite llm agent", f"{FORUM} llm assist prompt injection security"],
        r"inject|prompt|malicious|calendar|untrusted",
    ),
    "unseen_queued_chime": PatternQueries(
        [
            f"{FORUM} doorbell chime speaker mode queued multiple presses",
            f"{REDDIT} doorbell play sound on speaker automation",
        ],
        r"queued|chime|doorbell|tts",
    ),
    "unseen_parallel_alerts": PatternQueries(
        [f"{FORUM} automation mode parallel multiple notifications at once"],
        r"parallel|simultaneous|same time",
    ),
    "unseen_input_number_threshold": PatternQueries(
        [f"{FORUM} numeric_state above input_number helper threshold"],
        r"input_number|helper|slider|threshold",
    ),
    "unseen_away_all_off": PatternQueries(
        [
            f"{REDDIT} leaving home turn everything off automation",
            f"{FORUM} goodnight script turn off all lights lock doors",
        ],
        r"leav|away|goodnight|everything off|all off",
    ),
}

# Pages re-grounding the 2025-2026 automation schema (reference fixture, see --schema-out).
SCHEMA_URLS = [
    "https://www.home-assistant.io/docs/automation/yaml/",
    "https://www.home-assistant.io/docs/automation/trigger/",
    "https://www.home-assistant.io/docs/automation/condition/",
    "https://www.home-assistant.io/docs/automation/modes/",
    "https://www.home-assistant.io/docs/automation/troubleshooting/",
    "https://www.home-assistant.io/docs/scripts/",
    "https://www.home-assistant.io/docs/templating/errors/",
    "https://www.home-assistant.io/building-blocks/wait_for_trigger/",
    "https://www.home-assistant.io/building-blocks/parallel/",
    "https://www.home-assistant.io/triggers/state/",
    "https://www.home-assistant.io/triggers/numeric_state/",
    "https://www.home-assistant.io/triggers/sun.sunset/",
    "https://www.home-assistant.io/triggers/door.opened/",
    "https://www.home-assistant.io/triggers/motion.detected/",
    "https://www.home-assistant.io/conditions/time/",
    "https://www.home-assistant.io/conditions/sun/",
    "https://www.home-assistant.io/blog/2026/07/01/release-20267/",
    "https://www.home-assistant.io/blog/2026/11/04/release-202611/",
]
# Release notes are mostly prose, so they keep only lines about renames and removals.
RELEASE_NOTE_KEYWORDS = r"` is now `|old keys no longer|offset_type|`behavior`|renamed so their keys"
SCHEMA_KEYWORDS = (
    r"triggers?:|conditions?:|actions?:|options:|offset|weekday|before|after|"
    r"mode|max|wait\.|timeout|continue_on_timeout|above|below|renamed|deprecat|no longer"
)

# Links and emails go first, so the @handle rule can't leave an email's local part behind.
_SCRUB = [
    (re.compile(r"https?://\S+"), "[link]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
    (re.compile(r"\bu/[A-Za-z0-9_-]+"), "u/[user]"),
    (re.compile(r"@[A-Za-z0-9_.-]+"), "@[user]"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[ip]"),
    (re.compile(r"\b[0-9a-f]{24,}\b", re.I), "[token]"),
]
_VALUE_PATTERNS = {
    "clock": re.compile(r"\b([01]?\d|2[0-3]):[0-5]\d\b"),
    "percent": re.compile(r"\b(\d{1,3})\s?%"),
    "minutes": re.compile(r"\b(\d{1,3})\s?(?:min|mins|minutes)\b", re.I),
    "seconds": re.compile(r"\b(\d{1,4})\s?(?:s|sec|secs|seconds)\b", re.I),
    "celsius": re.compile(r"\b(\d{1,2}(?:\.\d)?)\s?°?\s?C\b"),
}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def find_api_key(env_file: Path) -> str | None:
    """Return FIRECRAWL_API_KEY from the environment, else from a KEY=VALUE `.env` file."""
    key = os.environ.get("FIRECRAWL_API_KEY")
    if key or not env_file.is_file():
        return key
    for line in env_file.read_text().splitlines():
        name, sep, value = line.strip().partition("=")
        if sep and name.removeprefix("export ").strip() == "FIRECRAWL_API_KEY":
            value = value.strip()
            if value[:1] not in ("'", '"'):
                value = value.split(" #", 1)[0]
            return value.strip().strip("'\"") or None
    return None


class CrawlPolicy:
    """Robots.txt check per host plus a minimum interval between outbound requests."""

    def __init__(self, min_interval: float) -> None:
        self.min_interval = min_interval
        self._last = 0.0
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    def wait(self) -> None:
        gap = time.monotonic() - self._last
        if gap < self.min_interval:
            time.sleep(self.min_interval - gap)
        self._last = time.monotonic()

    def allowed(self, url: str) -> bool:
        parts = urllib.parse.urlsplit(url)
        host = f"{parts.scheme}://{parts.netloc}"
        if host not in self._robots:
            robots_url = f"{host}/robots.txt"
            parser = urllib.robotparser.RobotFileParser(robots_url)
            try:
                req = urllib.request.Request(robots_url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    parser.parse(resp.read().decode("utf-8", "replace").splitlines())
            except urllib.error.HTTPError as err:
                parser.allow_all = err.code in (404, 410)  # no robots.txt means no restrictions
                parser.disallow_all = not parser.allow_all
            except (urllib.error.URLError, TimeoutError):
                parser = None  # unknown robots policy: treat as disallowed
            self._robots[host] = parser
        parser = self._robots[host]
        return parser is not None and parser.can_fetch(USER_AGENT, url)


class Firecrawl:
    """Firecrawl v1 client with pacing, a credit budget and per-run usage counters."""

    def __init__(self, key: str, policy: CrawlPolicy) -> None:
        self._key = key
        self.policy = policy
        self.usage = Counter()
        self._pages: dict[str, dict | None] = {}
        self._credit_floor: int | None = None
        self._over_budget = False

    def start_budget(self, max_credits: int) -> int | None:
        """Read the balance and stop billable calls once `max_credits` are spent; returns the starting balance."""
        start = self.credits_remaining()
        if start is None:
            raise RuntimeError(
                "Cannot read the Firecrawl credit balance, so the run's credit budget can't be enforced."
            )
        self._credit_floor = start - max_credits
        return start

    def _within_budget(self) -> bool:
        billable = self.usage["search_calls"] + self.usage["scrapes"]
        if not self._over_budget and self._credit_floor is not None and billable % BALANCE_CHECK_EVERY == 0:
            remaining = self.credits_remaining()
            self._over_budget = remaining is not None and remaining <= self._credit_floor
        return not self._over_budget

    def _request(self, method: str, path: str, payload: dict | None = None, retries: int = 4) -> dict:
        body = json.dumps(payload).encode() if payload is not None else None
        for attempt in range(retries):
            self.policy.wait()
            req = urllib.request.Request(
                f"{FIRECRAWL_API}/{path}",
                data=body,
                method=method,
                headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
            )
            backoff = 2 ** (attempt + 2)
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as err:
                if err.code not in RETRYABLE_HTTP or attempt == retries - 1:
                    raise RuntimeError(f"Firecrawl {path} failed with HTTP {err.code}: {err.read()[:200]!r}") from err
                retry_after = err.headers.get("Retry-After", "")
                time.sleep(max(backoff, int(retry_after) if retry_after.isdigit() else 0))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
                if attempt == retries - 1:
                    raise RuntimeError(f"Firecrawl {path} failed: {err}") from err
                time.sleep(backoff)
        raise RuntimeError(f"Firecrawl {path} exhausted retries")

    def credits_remaining(self) -> int | None:
        try:
            data = self._request("GET", "team/credit-usage").get("data", {})
        except RuntimeError:
            return None
        return data.get("remaining_credits")

    def search(self, query: str, limit: int) -> list[dict]:
        if not self._within_budget():
            self.usage["searches_skipped_budget"] += 1
            return []
        self.usage["search_calls"] += 1
        hits = self._request("POST", "search", {"query": query, "limit": limit}).get("data", [])
        self.usage["search_results"] += len(hits)
        return hits

    def scrape(self, url: str) -> dict | None:
        """Return the page's `markdown` and `metadata`, or None when over budget, disallowed or failed.

        Each URL is fetched at most once per run, so a page found by several patterns costs one credit.
        """
        if url not in self._pages:
            self._pages[url] = self._fetch_page(url)
        return self._pages[url]

    def _fetch_page(self, url: str) -> dict | None:
        if not self.policy.allowed(url):
            self.usage["scrapes_skipped_robots"] += 1
            return None
        if not self._within_budget():
            self.usage["scrapes_skipped_budget"] += 1
            return None
        self.usage["scrapes"] += 1
        try:
            page = self._request("POST", "scrape", {"url": url, "formats": ["markdown"], "onlyMainContent": True})
        except RuntimeError as err:
            self.usage["scrape_errors"] += 1
            sys.stderr.write(f"scrape failed for {url}: {err}\n")
            return None
        return page.get("data", {})


def scrub(text: str) -> str:
    for pattern, repl in _SCRUB:
        text = pattern.sub(repl, text)
    return re.sub(r"\s+", " ", text).strip()


def clip(text: str, max_words: int = MAX_EXCERPT_WORDS) -> str:
    """Scrub text and cap it at `max_words` words."""
    words = scrub(text).split()
    return " ".join(words[:max_words]) + (" …" if len(words) > max_words else "")


def excerpts(
    markdown: str, keyword_re: str, limit: int = MAX_EXCERPTS_PER_PAGE, max_words: int = MAX_EXCERPT_WORDS
) -> list[str]:
    """Return up to `limit` scrubbed sentences matching keyword_re, each capped in length."""
    picked: list[str] = []
    rx = re.compile(keyword_re, re.I)
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", markdown):
        sentence = scrub(sentence.lstrip("#>*- "))
        if len(sentence.split()) < 4 or not rx.search(sentence):
            continue
        clipped = clip(sentence, max_words)
        if clipped not in picked:
            picked.append(clipped)
        if len(picked) == limit:
            break
    return picked


def extract_values(texts: list[str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = defaultdict(list)
    for text in texts:
        for kind, rx in _VALUE_PATTERNS.items():
            found[kind].extend(m.group(0) for m in rx.finditer(text))
    return dict(found)


def collect(client: Firecrawl, out_path: Path, per_query: int, scrape: bool, patterns: list[str], append: bool) -> int:
    seen: set[tuple[str, str]] = set()
    rows = 0
    with out_path.open("a" if append else "w", encoding="utf-8") as out:
        for pattern in patterns:
            queries, keyword_re = PATTERN_QUERIES[pattern]
            for query in queries:
                try:
                    hits = client.search(query, per_query)
                except RuntimeError as err:
                    sys.stderr.write(f"search failed for {query!r}: {err}\n")
                    continue
                for hit in hits:
                    url = hit.get("url", "")
                    if not url.startswith("https://") or (pattern, url) in seen:
                        continue
                    seen.add((pattern, url))
                    texts = [clip(hit.get("title", "")), clip(hit.get("description", ""))]
                    page = client.scrape(url) if scrape else None
                    markdown = (page or {}).get("markdown", "")
                    if markdown:
                        texts += excerpts(markdown, keyword_re)
                    texts = [t for t in texts if t]
                    row = {
                        "pattern": pattern,
                        "url": url,
                        "url_sha": hashlib.sha256(url.encode()).hexdigest()[:12],
                        "query": query,
                        "source": "page_excerpt" if markdown else "search_snippet",
                        "excerpts": texts,
                        "values": extract_values(texts),
                        "collected_at": _now(),
                    }
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    rows += 1
                sys.stderr.write(f"[{pattern}] {query!r}: {rows} rows so far\n")
    return rows


def yaml_blocks(markdown: str) -> list[str]:
    """Return up to MAX_YAML_BLOCKS_PER_PAGE short fenced YAML examples that use schema keys."""
    blocks = []
    for block in re.findall(r"```ya?ml\n(.*?)```", markdown, re.S):
        lines = block.rstrip().splitlines()
        if len(lines) <= MAX_YAML_LINES and re.search(SCHEMA_KEYWORDS, block):
            blocks.append("\n".join(lines))
        if len(blocks) == MAX_YAML_BLOCKS_PER_PAGE:
            break
    return blocks


def save_schema_reference(client: Firecrawl, out_path: Path) -> int:
    """Scrape SCHEMA_URLS into a small attributed fixture of schema facts and short YAML examples."""
    pages = []
    for url in SCHEMA_URLS:
        page = client.scrape(url)
        if not page or not page.get("markdown"):
            continue
        markdown = page["markdown"].replace("**", "")
        keywords = RELEASE_NOTE_KEYWORDS if "/blog/" in url else SCHEMA_KEYWORDS
        pages.append(
            {
                "url": url,
                "title": page.get("metadata", {}).get("title", ""),
                "facts": excerpts(markdown, keywords, MAX_DOC_FACTS_PER_PAGE, MAX_DOC_FACT_WORDS),
                "yaml_examples": yaml_blocks(markdown),
            }
        )
    fixture = {
        "about": "Home Assistant 2025-2026 automation schema reference, re-grounded from home-assistant.io via Firecrawl.",
        "license": "Excerpts of home-assistant.io documentation (CC BY-NC-SA 4.0); each entry links its source page.",
        "fetched_at": _now(),
        "pages": pages,
    }
    out_path.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return len(pages)


def summarize(raw_path: Path) -> dict:
    """Aggregate source counts, value frequencies and URLs (no excerpts) per pattern from a raw JSONL file."""
    summary: dict[str, dict] = {}
    seen: set[tuple[str, str]] = set()
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if (row["pattern"], row["url"]) in seen:
            continue
        seen.add((row["pattern"], row["url"]))
        entry = summary.setdefault(
            row["pattern"],
            {"sources": 0, "page_excerpts": 0, "domains": Counter(), "urls": [], "values": defaultdict(Counter)},
        )
        entry["sources"] += 1
        entry["page_excerpts"] += row.get("source") == "page_excerpt"
        entry["domains"][urllib.parse.urlsplit(row["url"]).netloc] += 1
        entry["urls"].append(row["url"])
        for kind, values in row.get("values", {}).items():
            entry["values"][kind].update(values)
    return {
        p: {
            "sources": e["sources"],
            "page_excerpts": e["page_excerpts"],
            "domains": dict(e["domains"]),
            "values": {k: c.most_common(15) for k, c in e["values"].items() if c},
            "urls": e["urls"],
        }
        for p, e in summary.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    raw_dir = Path(__file__).parent / "_raw"
    parser.add_argument("--out", type=Path, default=raw_dir / "real_requests_raw.jsonl")
    parser.add_argument("--run-log", type=Path, default=raw_dir / "run_log.jsonl")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[2] / ".env")
    parser.add_argument("--patterns", nargs="*", default=list(PATTERN_QUERIES), choices=list(PATTERN_QUERIES))
    parser.add_argument("--per-query", type=int, default=8)
    parser.add_argument("--max-credits", type=int, default=1500, help="stop billable calls after this many credits")
    parser.add_argument("--min-interval", type=float, default=6.0, help="seconds between outbound requests")
    parser.add_argument("--no-scrape", action="store_true", help="keep search titles/snippets only")
    parser.add_argument("--schema-out", type=Path, help="also scrape SCHEMA_URLS into this reference fixture")
    parser.add_argument("--schema-only", action="store_true", help="build --schema-out and skip the search pass")
    parser.add_argument("--append", action="store_true", help="append to --out instead of overwriting it")
    parser.add_argument("--dry-run", action="store_true", help="print the planned queries and exit")
    parser.add_argument("--summarize", action="store_true", help="aggregate an existing --out file and exit")
    args = parser.parse_args()
    if args.schema_only and not args.schema_out:
        parser.error("--schema-only needs --schema-out")

    if args.dry_run:
        for pattern in args.patterns:
            for query in PATTERN_QUERIES[pattern].queries:
                sys.stdout.write(f"{pattern}\t{query}\n")
        for url in SCHEMA_URLS if args.schema_out else []:
            sys.stdout.write(f"schema\t{url}\n")
        return 0
    if args.summarize:
        if not args.out.is_file():
            sys.stderr.write(f"{args.out} does not exist; run a collection first.\n")
            return 2
        sys.stdout.write(json.dumps(summarize(args.out), indent=2) + "\n")
        return 0
    key = find_api_key(args.env_file)
    if not key:
        sys.stderr.write("FIRECRAWL_API_KEY is not set (environment or --env-file).\n")
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    client = Firecrawl(key, CrawlPolicy(args.min_interval))
    credits_before = client.start_budget(args.max_credits)
    rows = (
        0
        if args.schema_only
        else collect(client, args.out, args.per_query, not args.no_scrape, args.patterns, args.append)
    )
    schema_pages = save_schema_reference(client, args.schema_out) if args.schema_out else 0
    credits_after = client.credits_remaining()
    log = {
        "finished_at": _now(),
        "rows": rows,
        "schema_pages": schema_pages,
        **client.usage,
        "credits_before": credits_before,
        "credits_after": credits_after,
        "credits_used": credits_before - credits_after if None not in (credits_before, credits_after) else None,
    }
    args.run_log.parent.mkdir(parents=True, exist_ok=True)
    with args.run_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(log) + "\n")
    sys.stderr.write(json.dumps(log, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
