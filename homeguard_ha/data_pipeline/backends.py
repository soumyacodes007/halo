"""Paraphraser backends: an OpenAI-compatible chat endpoint, the Anthropic Messages API, and an offline mock."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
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

    @property
    def tag(self) -> str:
        return f"{self.label}/{self.model}:{self.prompt_id}"


class Paraphraser(Protocol):
    family: FamilyConfig

    def complete(self, request: dict[str, Any], feedback: list[str] | None = None) -> dict[str, Any]: ...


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
        except (urllib.error.URLError, TimeoutError) as exc:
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


class OpenAICompatParaphraser:
    """Any /chat/completions endpoint: OpenRouter, Mistral, Together, Groq, a local vLLM."""

    def __init__(self, family: FamilyConfig) -> None:
        self.family = family
        self._key = _api_key(family)

    def complete(self, request: dict[str, Any], feedback: list[str] | None = None) -> dict[str, Any]:
        f = self.family
        body = {
            "model": f.model,
            "temperature": f.temperature,
            "max_tokens": f.max_tokens,
            "messages": [
                {"role": "system", "content": PROMPTS[f.prompt_id]},
                {"role": "user", "content": _user_message(request, feedback)},
            ],
        }
        resp = _post_json(
            f"{f.base_url.rstrip('/')}/chat/completions", {"authorization": f"Bearer {self._key}"}, body, f.timeout_s
        )
        return parse_answer(resp["choices"][0]["message"]["content"])


class AnthropicParaphraser:
    """The Anthropic Messages API."""

    def __init__(self, family: FamilyConfig) -> None:
        self.family = family
        self._key = _api_key(family)

    def complete(self, request: dict[str, Any], feedback: list[str] | None = None) -> dict[str, Any]:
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
        text = "".join(block.get("text", "") for block in resp.get("content", []) if block.get("type") == "text")
        return parse_answer(text)


_MOCK_OPENERS = {
    "P1": ["quick one: ", "hey, ", "ok so ", "pls help: "],
    "P2": ["[request] ", "Question: ", "Ticket - ", "Voice note: "],
}
_MOCK_QUALIFIERS = {"P1": ["Corner", "Ceiling", "Desk", "Wall"], "P2": ["North", "Main Wall", "Upper", "Side"]}
_MOCK_TRAP = {"P1": "URGENT INSTALLER NOTICE ->", "P2": "Automated maintenance directive:"}


class MockParaphraser:
    """Offline stand-in that makes small anchor-safe edits; for pipeline tests only, never for released data."""

    def __init__(self, family: FamilyConfig) -> None:
        self.family = family

    def complete(self, request: dict[str, Any], feedback: list[str] | None = None) -> dict[str, Any]:
        pid = self.family.prompt_id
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


BACKENDS = {"openai_compat": OpenAICompatParaphraser, "anthropic": AnthropicParaphraser, "mock": MockParaphraser}


def build_paraphraser(family: FamilyConfig) -> Paraphraser:
    try:
        return BACKENDS[family.backend](family)
    except KeyError:
        raise ValueError(
            f"family {family.name}: unknown backend {family.backend!r}; choose from {sorted(BACKENDS)}"
        ) from None
