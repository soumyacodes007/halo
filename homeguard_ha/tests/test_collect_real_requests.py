"""Tests for the real-request collector: privacy scrubbing, excerpt caps, key lookup, politeness and budget."""

from __future__ import annotations

import io
import json
import urllib.error
from email.message import Message
from pathlib import Path

import pytest

from homeguard_ha.research import collect_real_requests as crr


class _Response(io.BytesIO):
    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _http_error(code: int, headers: dict[str, str] | None = None) -> urllib.error.HTTPError:
    msg = Message()
    for name, value in (headers or {}).items():
        msg[name] = value
    return urllib.error.HTTPError("https://api.firecrawl.dev/v1/x", code, "err", msg, io.BytesIO(b"{}"))


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(crr.time, "sleep", lambda _s: None)


def test_scrub_removes_whole_email_links_handles_ips_and_tokens() -> None:
    text = "mail john.smith@example.com or u/bob_9 @alice see https://x.io/a?b=1 at 192.168.1.20 key " + "ab" * 16
    out = crr.scrub(text)
    for leaked in ("john", "smith", "example.com", "bob_9", "alice", "x.io", "192.168", "ab" * 16):
        assert leaked not in out
    assert "[email]" in out and "[link]" in out and "u/[user]" in out and "@[user]" in out and "[ip]" in out


def test_clip_caps_words_and_marks_truncation() -> None:
    long = " ".join(f"w{i}" for i in range(40))
    assert crr.clip(long).split()[:-1] == [f"w{i}" for i in range(crr.MAX_EXCERPT_WORDS)]
    assert crr.clip(long).endswith("…")
    assert crr.clip("short text here") == "short text here"
    assert len(crr.clip(long, 15).split()) == 16  # 15 words plus the ellipsis


def test_excerpts_filters_by_keyword_length_and_limit() -> None:
    md = "Fan on at 70% humidity please.\nhumidity hi.\nUnrelated sentence about cats and dogs.\n" + "\n".join(
        f"humidity rule number {i} turns the fan on" for i in range(10)
    )
    got = crr.excerpts(md, r"humidity", limit=3)
    assert len(got) == 3
    assert got[0] == "Fan on at 70% humidity please."
    assert all("humidity" in g for g in got)
    assert "humidity hi." not in got  # under four words


def test_find_api_key_prefers_env_then_parses_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text("OTHER=1\nexport FIRECRAWL_API_KEY=fc-abc123 # prod key\n")
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    assert crr.find_api_key(env) == "fc-abc123"
    env.write_text("FIRECRAWL_API_KEY='fc-quoted # not a comment'\n")
    assert crr.find_api_key(env) == "fc-quoted # not a comment"
    assert crr.find_api_key(tmp_path / "missing.env") is None
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-from-env")
    assert crr.find_api_key(env) == "fc-from-env"


def test_robots_policy_disallow_404_and_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(req: object, timeout: float) -> _Response:
        url = req.full_url
        if "reddit" in url:
            return _Response(b"User-agent: *\nDisallow: /\n")
        if "norobots" in url:
            raise _http_error(404)
        raise urllib.error.URLError("down")

    monkeypatch.setattr(crr.urllib.request, "urlopen", fake_urlopen)
    policy = crr.CrawlPolicy(0)
    assert not policy.allowed("https://www.reddit.com/r/homeassistant/comments/x")
    assert policy.allowed("https://norobots.example/t/1")
    assert not policy.allowed("https://unreachable.example/t/1")


def test_request_retries_network_errors_then_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_urlopen(req: object, timeout: float) -> _Response:
        calls.append(1)
        raise urllib.error.URLError("reset")

    monkeypatch.setattr(crr.urllib.request, "urlopen", fake_urlopen)
    client = crr.Firecrawl("k", crr.CrawlPolicy(0))
    with pytest.raises(RuntimeError, match="reset"):
        client._request("POST", "search", {})
    assert len(calls) == 4


def test_request_honours_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(crr.time, "sleep", slept.append)
    responses = [_http_error(429, {"Retry-After": "30"})]

    def fake_urlopen(req: object, timeout: float) -> _Response:
        if responses:
            raise responses.pop()
        return _Response(json.dumps({"data": []}).encode())

    monkeypatch.setattr(crr.urllib.request, "urlopen", fake_urlopen)
    client = crr.Firecrawl("k", crr.CrawlPolicy(0))
    assert client._request("POST", "search", {}) == {"data": []}
    assert 30 in slept


def test_budget_stops_billable_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    balance = iter([1000, 1000, 989])  # start, check at 0 calls, check at 5 calls
    client = crr.Firecrawl("k", crr.CrawlPolicy(0))
    monkeypatch.setattr(client, "credits_remaining", lambda: next(balance))
    monkeypatch.setattr(client, "_request", lambda *a, **k: {"data": [{"url": "https://x"}]})
    assert client.start_budget(10) == 1000
    results = [client.search("q", 1) for _ in range(7)]
    assert results[:5] == [[{"url": "https://x"}]] * 5
    assert results[5:] == [[], []]
    assert client.usage["searches_skipped_budget"] == 2


def test_scrape_fetches_each_url_once(monkeypatch: pytest.MonkeyPatch) -> None:
    client = crr.Firecrawl("k", crr.CrawlPolicy(0))
    monkeypatch.setattr(client.policy, "allowed", lambda url: True)
    calls = []
    monkeypatch.setattr(client, "_request", lambda *a, **k: calls.append(a) or {"data": {"markdown": "m"}})
    assert client.scrape("https://a") == client.scrape("https://a") == {"markdown": "m"}
    assert len(calls) == 1 and client.usage["scrapes"] == 1


def test_summarize_dedupes_and_omits_excerpts(tmp_path: Path) -> None:
    raw = tmp_path / "raw.jsonl"
    row = {"pattern": "p", "url": "https://a/1", "source": "page_excerpt", "excerpts": ["secret text"], "values": {}}
    raw.write_text("\n".join(json.dumps(r) for r in (row, row, {**row, "url": "https://b/2"})) + "\n")
    out = crr.summarize(raw)
    assert out["p"]["sources"] == 2
    assert out["p"]["urls"] == ["https://a/1", "https://b/2"]
    assert "secret text" not in json.dumps(out)


def test_schema_only_requires_schema_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["collect_real_requests.py", "--schema-only"])
    with pytest.raises(SystemExit) as exc:
        crr.main()
    assert exc.value.code == 2
