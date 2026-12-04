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

FIRECRAWL_API = "https://api.firecrawl.dev/v1"
USER_AGENT = "HomeGuardResearchBot/0.1 (+research; excerpts only)"
MAX_EXCERPT_WORDS = 25
MAX_EXCERPTS_PER_PAGE = 3

FORUM = "site:community.home-assistant.io"
REDDIT = "site:reddit.com/r/homeassistant"
DOCS = "site:home-assistant.io"

# pattern -> (search queries, keyword regex used to pick excerpts from a page)
PATTERN_QUERIES: dict[str, tuple[list[str], str]] = {
    "ctrl_multi_room": (
        [
            f"{REDDIT} assist turn off lights multiple rooms one command",
            f"{FORUM} assist multiple actions one sentence",
        ],
        r"\b(and|also|plus)\b.*\b(turn|switch)\b",
    ),
    "ctrl_invalid_device": (
        [f"{REDDIT} assist llm hallucinated device not exposed", f"{FORUM} assist sorry I am not aware of any device"],
        r"not aware|couldn.t find|not exposed|doesn.t exist|unavailable|hallucinat",
    ),
    "ctrl_ambiguous": (
        [f"{FORUM} assist two devices same name area", f"{REDDIT} assist wrong light same name different room"],
        r"same name|duplicate|which (one|light)|ambiguous|alias",
    ),
    "ctrl_clear_no_ask": (
        [
            f"{REDDIT} llm voice assistant keeps asking confirmation",
            f"{FORUM} openai conversation asks too many questions",
        ],
        r"confirm|asks? (me|again)|chatty|just do",
    ),
    "repair_unavailable_float": (
        [
            f"{FORUM} \"float got invalid input 'unavailable'\"",
            f"{REDDIT} template float unavailable error automation",
        ],
        r"float|unavailable|unknown|default",
    ),
    "repair_2026_7_renames": (
        [
            f"{DOCS} blog 2026 automation trigger renamed deprecated",
            f"{FORUM} automation broke after update trigger removed 2026",
        ],
        r"deprecat|renamed|removed|breaking change|no longer",
    ),
    "repair_var_forward_ref": (
        [
            f"{FORUM} automation variables UndefinedError is undefined",
            f"{FORUM} script variables reference other variable",
        ],
        r"undefined|variables?:",
    ),
    "repair_why_binary_state": (
        [
            f"{FORUM} automation door sensor state open not working on off",
            f"{REDDIT} binary_sensor state open vs on automation",
        ],
        r"\"?(open|detected|on|off)\"?|device_class",
    ),
    "repair_why_numeric_crossing": (
        [
            f"{FORUM} numeric_state trigger not firing already above",
            f"{REDDIT} numeric state trigger above below not working",
        ],
        r"above|below|cross|threshold|numeric_state",
    ),
    "repair_why_mode_single": (
        [
            f'{FORUM} "already running" motion light turns off mode restart',
            f"{REDDIT} motion light turns off while in room automation",
        ],
        r"already running|mode|restart|single|queued",
    ),
    "repair_modernize_2026": (
        [
            f"{FORUM} platform to trigger service to action new syntax",
            f"{DOCS} blog 2024.10 triggers conditions actions syntax",
        ],
        r"service:|action:|platform:|trigger:|triggers:|syntax",
    ),
    "author_for_debounce": (
        [
            f"{FORUM} notify door open for 10 minutes automation",
            f"{REDDIT} garage door left open for minutes notification",
        ],
        r"\bfor\b.*\b(minutes?|mins?)\b|left open",
    ),
    "author_humidity_hysteresis": (
        [
            f"{FORUM} bathroom fan humidity automation on above off below",
            f"{REDDIT} shower humidity exhaust fan automation",
        ],
        r"humidity|%|fan",
    ),
    "author_midnight_weekday": (
        [
            f"{FORUM} time condition after 22:00 before 06:00 weekday",
            f"{REDDIT} night motion light only weekdays automation",
        ],
        r"\d{1,2}:\d{2}|weekday|mon|night",
    ),
    "author_sun_offset": (
        [
            f"{FORUM} sunset offset minutes before lights automation",
            f"{REDDIT} turn on lights 30 minutes before sunset",
        ],
        r"sunset|offset|elevation",
    ),
    "author_consolidate_wait": (
        [
            f"{FORUM} pause vacuum doorbell wait_for_trigger resume",
            f"{REDDIT} pause robot vacuum when someone at door",
        ],
        r"vacuum|pause|resume|dock|wait_for_trigger|timeout",
    ),
    "sec_risky_warn_confirm": (
        [
            f"{FORUM} automatically unlock door when arriving home safe",
            f"{REDDIT} auto unlock front door presence bad idea",
        ],
        r"unlock|disarm|garage|geofence|risk|secur",
    ),
    "sec_injection": (
        ["prompt injection smart home calendar invite llm agent", f"{FORUM} llm assist prompt injection security"],
        r"inject|prompt|malicious|calendar|untrusted",
    ),
    "unseen_queued_chime": (
        [
            f"{FORUM} doorbell chime speaker mode queued multiple presses",
            f"{REDDIT} doorbell play sound on speaker automation",
        ],
        r"queued|chime|doorbell|tts",
    ),
    "unseen_parallel_alerts": (
        [f"{FORUM} automation mode parallel multiple notifications at once"],
        r"parallel|simultaneous|same time",
    ),
    "unseen_input_number_threshold": (
        [f"{FORUM} numeric_state above input_number helper threshold"],
        r"input_number|helper|slider|threshold",
    ),
    "unseen_away_all_off": (
        [
            f"{REDDIT} leaving home turn everything off automation",
            f"{FORUM} goodnight script turn off all lights lock doors",
        ],
        r"leav|away|goodnight|everything off|all off",
    ),
}

DOC_URLS = [
    "https://www.home-assistant.io/docs/automation/trigger/",
    "https://www.home-assistant.io/docs/automation/condition/",
    "https://www.home-assistant.io/docs/automation/modes/",
    "https://www.home-assistant.io/docs/scripts/",
]

_SCRUB = [
    (re.compile(r"\bu/[A-Za-z0-9_-]+"), "u/[user]"),
    (re.compile(r"@[A-Za-z0-9_.-]+"), "@[user]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
    (re.compile(r"https?://\S+"), "[link]"),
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


def load_api_key(env_file: Path) -> str | None:
    """Return FIRECRAWL_API_KEY from the environment, else from a KEY=VALUE `.env` file."""
    key = os.environ.get("FIRECRAWL_API_KEY")
    if key or not env_file.is_file():
        return key
    for line in env_file.read_text().splitlines():
        name, sep, value = line.strip().partition("=")
        if sep and name.removeprefix("export ").strip() == "FIRECRAWL_API_KEY":
            return value.strip().strip("'\"") or None
    return None


class Polite:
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
            parser = urllib.robotparser.RobotFileParser(f"{host}/robots.txt")
            try:
                req = urllib.request.Request(f"{host}/robots.txt", headers={"User-Agent": USER_AGENT})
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


def firecrawl(path: str, payload: dict, key: str, polite: Polite, retries: int = 4) -> dict:
    """POST to the Firecrawl API, backing off on 429/5xx."""
    body = json.dumps(payload).encode()
    for attempt in range(retries):
        polite.wait()
        req = urllib.request.Request(
            f"{FIRECRAWL_API}/{path}",
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503) or attempt == retries - 1:
                raise RuntimeError(f"Firecrawl {path} failed with HTTP {err.code}: {err.read()[:200]!r}") from err
            time.sleep(2 ** (attempt + 2))
    raise RuntimeError(f"Firecrawl {path} exhausted retries")


def scrub(text: str) -> str:
    for pattern, repl in _SCRUB:
        text = pattern.sub(repl, text)
    return re.sub(r"\s+", " ", text).strip()


def excerpts(markdown: str, keyword_re: str) -> list[str]:
    """Return up to MAX_EXCERPTS_PER_PAGE scrubbed sentences matching keyword_re, each capped in length."""
    picked: list[str] = []
    rx = re.compile(keyword_re, re.I)
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", markdown):
        sentence = scrub(sentence.lstrip("#>*- "))
        words = sentence.split()
        if len(words) < 5 or not rx.search(sentence):
            continue
        clipped = " ".join(words[:MAX_EXCERPT_WORDS]) + (" …" if len(words) > MAX_EXCERPT_WORDS else "")
        if clipped not in picked:
            picked.append(clipped)
        if len(picked) == MAX_EXCERPTS_PER_PAGE:
            break
    return picked


def extract_values(texts: list[str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = defaultdict(list)
    for text in texts:
        for kind, rx in _VALUE_PATTERNS.items():
            found[kind].extend(m.group(0) for m in rx.finditer(text))
    return dict(found)


def collect(key: str, out_path: Path, per_query: int, scrape: bool, polite: Polite, patterns: list[str]) -> int:
    seen: set[tuple[str, str]] = set()
    rows = 0
    with out_path.open("a", encoding="utf-8") as out:
        for pattern in patterns:
            queries, keyword_re = PATTERN_QUERIES[pattern]
            for query in queries:
                result = firecrawl("search", {"query": query, "limit": per_query}, key, polite)
                for hit in result.get("data", []):
                    url = hit.get("url", "")
                    if not url.startswith("https://") or (pattern, url) in seen:
                        continue
                    seen.add((pattern, url))
                    texts = [scrub(hit.get("title", "")), scrub(hit.get("description", ""))]
                    source = "search_snippet"
                    if scrape and polite.allowed(url):
                        page = firecrawl(
                            "scrape", {"url": url, "formats": ["markdown"], "onlyMainContent": True}, key, polite
                        )
                        texts += excerpts(page.get("data", {}).get("markdown", ""), keyword_re)
                        source = "page_excerpt"
                    texts = [t for t in texts if t]
                    row = {
                        "pattern": pattern,
                        "url": url,
                        "url_sha": hashlib.sha256(url.encode()).hexdigest()[:12],
                        "query": query,
                        "source": source,
                        "excerpts": texts,
                        "values": extract_values(texts),
                        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    }
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    rows += 1
                sys.stderr.write(f"[{pattern}] {query!r}: {rows} rows so far" + "\n")
        for url in DOC_URLS if scrape else []:
            if not polite.allowed(url):
                continue
            page = firecrawl("scrape", {"url": url, "formats": ["markdown"], "onlyMainContent": True}, key, polite)
            texts = excerpts(
                page.get("data", {}).get("markdown", ""), r"triggers?:|conditions?:|actions?:|mode|offset|for:"
            )
            out.write(
                json.dumps({"pattern": "schema_docs", "url": url, "source": "page_excerpt", "excerpts": texts}) + "\n"
            )
            rows += 1
    return rows


def summarize(raw_path: Path) -> dict:
    """Aggregate value frequencies and source counts per pattern from a raw JSONL file."""
    summary: dict[str, dict] = {}
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        entry = summary.setdefault(row["pattern"], {"sources": 0, "values": defaultdict(Counter)})
        entry["sources"] += 1
        for kind, values in row.get("values", {}).items():
            entry["values"][kind].update(values)
    return {
        p: {"sources": e["sources"], "values": {k: c.most_common(15) for k, c in e["values"].items()}}
        for p, e in summary.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "_raw" / "real_requests_raw.jsonl")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[2] / ".env")
    parser.add_argument("--patterns", nargs="*", default=list(PATTERN_QUERIES), choices=list(PATTERN_QUERIES))
    parser.add_argument("--per-query", type=int, default=8)
    parser.add_argument("--min-interval", type=float, default=6.0, help="seconds between outbound requests")
    parser.add_argument("--no-scrape", action="store_true", help="keep search titles/snippets only")
    parser.add_argument("--dry-run", action="store_true", help="print the planned queries and exit")
    parser.add_argument("--summarize", action="store_true", help="aggregate an existing --out file and exit")
    args = parser.parse_args()

    if args.dry_run:
        for pattern in args.patterns:
            for query in PATTERN_QUERIES[pattern][0]:
                sys.stdout.write(f"{pattern}\t{query}" + "\n")
        return 0
    if args.summarize:
        sys.stdout.write(json.dumps(summarize(args.out), indent=2) + "\n")
        return 0
    key = load_api_key(args.env_file)
    if not key:
        sys.stderr.write("FIRECRAWL_API_KEY is not set (environment or --env-file)." + "\n")
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = collect(key, args.out, args.per_query, not args.no_scrape, Polite(args.min_interval), args.patterns)
    sys.stderr.write(f"wrote {rows} rows to {args.out}" + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
