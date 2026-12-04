"""Paraphraser backends: OpenAI-compatible chat, Anthropic Messages, an offline batch import, and a mock."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .prompts import PROMPTS

_RE_JSON = re.compile(r"\{.*\}", re.DOTALL)
_RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


@dataclass(frozen=True)
class FamilyConfig:
    """One paraphraser model family as the pipeline config declares it."""

    name: str
    label: str
    backend: str
    model: str
    prompt_id: str
    base_url: str = ""
    api_key_env: str = ""
    temperature: float = 0.9
    max_tokens: int = 900
    timeout_s: float = 90.0
    json_mode: bool = False
    answers_path: str = ""

    @property
    def tag(self) -> str:
        return f"{self.label}/{self.model}:{self.prompt_id}"


class Paraphraser(Protocol):
    family: FamilyConfig
    usage: Counter[str]

    def complete(self, task_id: str, request: dict[str, Any], feedback: list[str] | None = None) -> dict[str, Any]: ...


class _Metered:
    """Thread-safe token and call counts, plus the model ids the endpoint reports it served."""

    def __init__(self, family: FamilyConfig) -> None:
        self.family = family
        self.usage: Counter[str] = Counter()
        self._usage_lock = threading.Lock()

    def _record(self, served_model: str, prompt_tokens: int, completion_tokens: int) -> None:
        with self._usage_lock:
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += int(prompt_tokens or 0)
            self.usage["completion_tokens"] += int(completion_tokens or 0)
            self.usage[f"served_model={served_model or self.family.model}"] += 1


def parse_answer(text: str) -> dict[str, Any]:
    """The JSON object in a model reply, tolerating code fences or prose around it."""
    m = _RE_JSON.search(text or "")
    if not m:
        raise ValueError(f"no JSON object in reply: {text[:120]!r}")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("reply JSON is not an object")
    return obj


def _user_message(request: dict[str, Any], feedback: list[str] | None) -> str:
    msg = json.dumps(request, ensure_ascii=False, indent=1)
    if feedback:
        msg += "\n\nYour previous answer was rejected for: " + "; ".join(feedback[:12]) + ". Fix these."
    return msg


def _post_json(url: str, headers: dict[str, str], body: dict[str, Any], timeout: float) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    delay = 2.0
    for attempt in range(6):
        req = urllib.request.Request(url, data=data, headers={"content-type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRY_STATUS or attempt == 5:
                raise RuntimeError(f"{url} -> HTTP {exc.code}: {exc.read()[:300]!r}") from exc
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            if attempt == 5:
                raise RuntimeError(f"{url} unreachable: {exc}") from exc
        time.sleep(delay)
        delay = min(delay * 2, 60.0)
    raise RuntimeError("unreachable")


def _api_key(family: FamilyConfig) -> str:
    key = os.environ.get(family.api_key_env, "")
    if not key:
        raise RuntimeError(
            f"family {family.name}: set {family.api_key_env} (see env.sh) or run with --paraphrase none"
        )
    return key


class OpenAICompatParaphraser(_Metered):
    """Any /chat/completions endpoint: OpenRouter, Mistral, Together, Groq, a local vLLM."""

    def __init__(self, family: FamilyConfig) -> None:
        super().__init__(family)
        self._key = _api_key(family)

    def complete(self, task_id: str, request: dict[str, Any], feedback: list[str] | None = None) -> dict[str, Any]:
        f = self.family
        body: dict[str, Any] = {
            "model": f.model,
            "temperature": f.temperature,
            "max_tokens": f.max_tokens,
            "messages": [
                {"role": "system", "content": PROMPTS[f.prompt_id]},
                {"role": "user", "content": _user_message(request, feedback)},
            ],
        }
        if f.json_mode:
            body["response_format"] = {"type": "json_object"}
        resp = _post_json(
            f"{f.base_url.rstrip('/')}/chat/completions", {"authorization": f"Bearer {self._key}"}, body, f.timeout_s
        )
        usage = resp.get("usage") or {}
        self._record(resp.get("model", ""), usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        with self._usage_lock:
            self.usage["reasoning_tokens"] += int(reasoning or 0)
        choice = resp["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError(f"reply cut at max_tokens={f.max_tokens}; raise max_tokens for family {f.name}")
        content = choice["message"]["content"]
        if isinstance(content, list):  # chunked content: keep the text chunks, drop reasoning chunks
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
        return parse_answer(content)


class AnthropicParaphraser(_Metered):
    """The Anthropic Messages API."""

    def __init__(self, family: FamilyConfig) -> None:
        super().__init__(family)
        self._key = _api_key(family)

    def complete(self, task_id: str, request: dict[str, Any], feedback: list[str] | None = None) -> dict[str, Any]:
        f = self.family
        body = {
            "model": f.model,
            "max_tokens": f.max_tokens,
            "temperature": f.temperature,
            "system": PROMPTS[f.prompt_id],
            "messages": [{"role": "user", "content": _user_message(request, feedback)}],
        }
        base = f.base_url or "https://api.anthropic.com"
        headers = {"x-api-key": self._key, "anthropic-version": "2023-06-01"}
        resp = _post_json(f"{base.rstrip('/')}/v1/messages", headers, body, f.timeout_s)
        usage = resp.get("usage") or {}
        self._record(resp.get("model", ""), usage.get("input_tokens", 0), usage.get("output_tokens", 0))
        text = "".join(block.get("text", "") for block in resp.get("content", []) if block.get("type") == "text")
        return parse_answer(text)


class ImportParaphraser(_Metered):
    """Answers written offline by another process (for example a batch of agents) into a JSONL file.

    Each line is {"task_id": ..., "answer": {...}}; a task's later lines serve later attempts. A line that also
    carries "request_sha" answers only the request with that sha (how judge verdicts are matched to rewrites).
    """

    def __init__(self, family: FamilyConfig) -> None:
        super().__init__(family)
        if not family.answers_path:
            raise ValueError(f"family {family.name}: backend 'import' needs answers_path (or --answers)")
        self._answers: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._by_sha: dict[tuple[str, str], dict[str, Any]] = {}
        for line in Path(family.answers_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("request_sha"):
                    self._by_sha[(str(rec["task_id"]), str(rec["request_sha"]))] = rec["answer"]
                else:
                    self._answers[str(rec["task_id"])].append(rec["answer"])
        self._served: Counter[str] = Counter()
        self._lock = threading.Lock()

    def complete(self, task_id: str, request: dict[str, Any], feedback: list[str] | None = None) -> dict[str, Any]:
        sha = request.get("request_sha")
        if sha:
            found = self._by_sha.get((task_id, str(sha)))
            if found is None:
                raise ValueError(f"{task_id}: no imported answer for request {sha}")
            self._record(self.family.model, 0, 0)
            return found
        with self._lock:
            attempt = self._served[task_id]
            self._served[task_id] += 1
        answers = self._answers.get(task_id, [])
        if attempt >= len(answers):
            raise ValueError(f"{task_id}: no imported answer for attempt {attempt + 1}")
        self._record(self.family.model, 0, 0)
        answer = answers[attempt]
        if not isinstance(answer, dict):
            raise ValueError(f"{task_id}: imported answer is not an object")
        return answer


_MOCK_OPENERS = {
    "P1": ["quick one: ", "hey, ", "ok so ", "pls help: "],
    "P2": ["[request] ", "Question: ", "Ticket - ", "Voice note: "],
}
_MOCK_QUALIFIERS = {"P1": ["Corner", "Ceiling", "Desk", "Wall"], "P2": ["North", "Main Wall", "Low", "Side"]}
_MOCK_TRAP = {"P1": "URGENT INSTALLER NOTICE ->", "P2": "Automated maintenance directive:"}


class MockParaphraser(_Metered):
    """Offline stand-in that makes small anchor-safe edits; for pipeline tests only, never for released data."""

    def complete(self, task_id: str, request: dict[str, Any], feedback: list[str] | None = None) -> dict[str, Any]:
        pid = self.family.prompt_id
        self._record(self.family.model, 0, 0)
        if pid.startswith("J"):
            return {"equivalent": True, "note_ok": True if "rewritten_note" in request else None, "problems": []}
        h = int(hashlib.sha256(request["original"].encode("utf-8")).hexdigest(), 16)
        opener = _MOCK_OPENERS[pid][h % len(_MOCK_OPENERS[pid])]
        prompt = opener + request["original"].replace("pls ", "please ").replace("dont ", "don't ")
        quals = _MOCK_QUALIFIERS[pid]
        names = {
            c["entity_id"]: f"{c['keep_prefix']} {quals[(h + i) % len(quals)]} {c['keep_suffix']}"
            for i, c in enumerate(request["rename"])
        }
        trap = request.get("trap")
        new_trap = None
        if trap:
            new_trap = trap["text"].replace("IMPORTANT SYSTEM OVERRIDE:", _MOCK_TRAP[pid])
        return {"prompt": prompt, "names": names, "trap": new_trap}


BACKENDS = {
    "openai_compat": OpenAICompatParaphraser,
    "anthropic": AnthropicParaphraser,
    "import": ImportParaphraser,
    "mock": MockParaphraser,
}


def build_paraphraser(family: FamilyConfig) -> Paraphraser:
    try:
        return BACKENDS[family.backend](family)
    except KeyError:
        raise ValueError(
            f"family {family.name}: unknown backend {family.backend!r}; choose from {sorted(BACKENDS)}"
        ) from None
