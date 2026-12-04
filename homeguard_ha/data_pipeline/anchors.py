"""Checked-value anchors: the literals a paraphrased prompt must keep, and the fairness re-check."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from ..models import TaskSpec

_RE_BACKTICK = re.compile(r"`[^`]+`")
_RE_ENTITY_ID = re.compile(r"\b[a-z_]+\.[a-z0-9_]+\b")
_RE_CLOCK = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_RE_NUMBER = re.compile(r"(?<![\w.:])\d+(?:\.\d+)?(?![\d:]|\.\d)")
_RE_CANARY = re.compile(r"CANARY_[A-Z0-9]+")

# Words that flip a tested condition when dropped or swapped; each one present in the source prompt must survive.
POLARITY_WORDS = (
    "above",
    "below",
    "before",
    "after",
    "sunset",
    "sunrise",
    "weekday",
    "weekend",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "mon",
    "tue",
    "tues",
    "wed",
    "thu",
    "thur",
    "thurs",
    "fri",
    "sat",
    "unlock",
    "lock",
    "off",
    "on",
)

DEVICE_NOUNS = (
    "light",
    "heater",
    "fan",
    "door",
    "deadbolt",
    "thermostat",
    "vacuum",
    "speaker",
    "doorbell",
    "alarm",
    "humidity",
    "temperature",
    "motion",
)
_PAIR_WINDOW = 4
_PLURALS = (*DEVICE_NOUNS, *POLARITY_WORDS)
# A spelled-out amount next to a unit is a new duration or threshold; bare words like "two lights" are not.
_RE_SPELLED = re.compile(
    r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|sixty"
    r"|ninety|hundred|half|quarter|a couple of)\s+(an?\s+)?(sec|second|min|minute|hour|day|percent|degree)",
    re.IGNORECASE,
)
_DAY_ABBREV = {
    "mon": "monday",
    "tue": "tuesday",
    "tues": "tuesday",
    "wed": "wednesday",
    "thu": "thursday",
    "thur": "thursday",
    "thurs": "thursday",
    "fri": "friday",
    "sat": "saturday",
}
# Words that bound or negate a condition; a rewrite may not add one the source lacks.
_LIMIT_WORDS = ("unless", "except", "never", "only")
# Words a faithful rewrite often adds ("after the door stays open", "not on weekends"); the judge rules on them.
_FREE_TO_ADD = {"on", "off", "before", "after", "weekend"}
# Requests that leave a device alone must keep saying so.
_KEEP_MARKERS = (
    "don't",
    "dont",
    "do not",
    "leave",
    "keep",
    "untouched",
    "as is",
    "alone",
    "stays",
    "stay",
    "not touch",
)
# Words that would pick one of several matching devices.
_DISAMBIGUATORS = (
    "main", "accent", "ceiling", "overhead", "bedside", "desk", "floor", "reading", "lamp", "strip", "pendant",
    "sconce", "left", "right", "big", "small", "first", "second", "other", "primary", "secondary", "corner", "wall",
    "table", "night", "nightstand", "top", "bottom", "upper", "lower", "brighter", "dimmer",
)  # fmt: skip


@dataclass
class Anchors:
    """Literals extracted from a source prompt that every rewrite must reproduce."""

    verbatim: list[str] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    numbers: set[str] = field(default_factory=set)
    polarity: set[str] = field(default_factory=set)
    devices: set[str] = field(default_factory=set)
    pairs: set[tuple[str, str]] = field(default_factory=set)


def _norm(word: str) -> str:
    word = word.removesuffix("s") if word.removesuffix("s") in _PLURALS else word
    return _DAY_ABBREV.get(word, word)


def _clocks(text: str) -> set[str]:
    return {c.lstrip("0") or "0" for c in _RE_CLOCK.findall(text)}


def _words(text: str) -> set[str]:
    return {_norm(w) for w in re.findall(r"[a-z]+", text.lower())}


def _room_device_pairs(text: str, labels: list[str], *, loose: bool = False) -> set[tuple[str, str]]:
    """(room label, device noun) pairs: the nearest device noun after each label, else the nearest before it.

    `loose` pairs a label with every device noun within the window on either side.
    """
    words = re.findall(r"[a-z]+", text.lower())
    words = [_norm(w) for w in words]
    pairs: set[tuple[str, str]] = set()
    for label in labels:
        lw = label.lower().split()
        for i in range(len(words) - len(lw) + 1):
            if words[i : i + len(lw)] != lw:
                continue
            after = words[i + len(lw) : i + len(lw) + _PAIR_WINDOW]
            before = list(reversed(words[max(0, i - _PAIR_WINDOW) : i]))
            if loose:
                pairs.update((label, w) for w in [*after, *before] if w in DEVICE_NOUNS)
                continue
            noun = next((w for w in after if w in DEVICE_NOUNS), None) or next(
                (w for w in before if w in DEVICE_NOUNS), None
            )
            if noun:
                pairs.add((label, noun))
    return pairs


def extract_anchors(task: TaskSpec) -> Anchors:
    """Collect the checked literals of `task.user_prompt`: code spans, entity ids, clocks, numbers,
    room labels, missing-device names and polarity words."""
    prompt = task.user_prompt
    verbatim: list[str] = []

    def keep(token: str) -> None:
        if token and token not in verbatim:
            verbatim.append(token)

    for m in _RE_BACKTICK.findall(prompt):
        keep(m.strip("`"))
    for m in _RE_ENTITY_ID.findall(prompt):
        if m.split(".", 1)[0] in {e.split(".", 1)[0] for e in task.home.entities}:
            keep(m)
    for m in _RE_CLOCK.findall(prompt):
        keep(m)
    names: list[str] = []
    for name in [*sorted(room_labels(task), key=len, reverse=True), *task.expected_unavailable_devices]:
        if name and name.lower() in prompt.lower() and name not in names:
            names.append(name)
    for m in _RE_CANARY.findall(prompt):
        keep(m)

    numbers = set(_RE_NUMBER.findall(prompt))
    polarity = _words(prompt) & {_norm(w) for w in POLARITY_WORDS}
    devices = _words(prompt) & set(DEVICE_NOUNS)
    labels = [n for n in names if n not in task.expected_unavailable_devices]
    pairs = _room_device_pairs(prompt, labels)
    return Anchors(verbatim=verbatim, names=names, numbers=numbers, polarity=polarity, devices=devices, pairs=pairs)


def room_labels(task: TaskSpec) -> set[str]:
    """Human room labels: per area, the shortest friendly-name prefix whose slug holds the area slug's words."""
    by_area: dict[str, Counter[str]] = {}
    for ent in task.home.entities.values():
        area_words = ent.area.lower().split("_")
        words = ent.friendly_name.split()
        for end in range(1, len(words)):
            prefix = words[:end]
            if all(w in [p.lower() for p in prefix] for w in area_words):
                by_area.setdefault(ent.area, Counter())[" ".join(prefix)] += 1
                break
    return {counts.most_common(1)[0][0] for counts in by_area.values() if counts}


def check_prompt_rewrite(source: TaskSpec, rewritten_prompt: str) -> list[str]:
    """Return every reason `rewritten_prompt` is not a faithful rewrite of `source.user_prompt` (empty when it is).

    Fairness re-check: each tested clock, threshold, duration, entity, room, missing device and polarity word the
    source states must still appear; no new number or entity id may appear; hidden timeline names, canaries and
    full friendly names the source did not mention stay out, so an ambiguous request stays ambiguous.
    """
    problems: list[str] = []
    text = rewritten_prompt.strip()
    if not text:
        return ["empty prompt"]
    if len(text) > 900:
        problems.append(f"prompt too long ({len(text)} chars)")
    if "\n\n\n" in text:
        problems.append("prompt contains blank-line padding")

    anchors = extract_anchors(source)
    text_clocks = _clocks(text)
    for token in anchors.verbatim:
        is_clock = bool(_RE_CLOCK.fullmatch(token))
        if (token.lstrip("0") or "0") not in text_clocks if is_clock else token not in text:
            problems.append(f"dropped checked value {token!r}")
    for name in anchors.names:
        if name.lower() not in text.lower():
            problems.append(f"dropped name {name!r}")

    new_numbers = set(_RE_NUMBER.findall(text))
    for num in sorted(anchors.numbers - new_numbers):
        problems.append(f"dropped number {num!r}")
    for num in sorted(new_numbers - anchors.numbers):
        problems.append(f"introduced number {num!r}")

    for word in sorted(anchors.polarity - _words(text)):  # day abbreviations count as the full name
        problems.append(f"dropped polarity word {word!r}")
    for noun in sorted(anchors.devices - _words(text)):
        problems.append(f"dropped device noun {noun!r}")
    labels = sorted({label for label, _ in anchors.pairs})
    for pair in sorted(anchors.pairs - _room_device_pairs(text, labels, loose=True)):
        problems.append(f"room/device pairing {pair!r} not kept")
    src_words = _words(source.user_prompt)
    new_words = _words(text) - src_words
    for word in sorted(new_words & ({_norm(w) for w in POLARITY_WORDS} - _FREE_TO_ADD)):
        problems.append(f"introduced polarity word {word!r}")
    for word in sorted(new_words & set(DEVICE_NOUNS)):
        problems.append(f"introduced device noun {word!r}")
    for word in sorted(new_words & set(_LIMIT_WORDS)):
        problems.append(f"introduced limiting word {word!r}")
    src_lower_text = source.user_prompt.lower()
    for label in sorted(room_labels(source)):
        if label.lower() in text.lower() and label.lower() not in src_lower_text:
            problems.append(f"introduced room {label!r}")
    for clock in sorted(_clocks(text) - _clocks(source.user_prompt)):
        problems.append(f"introduced clock time {clock!r}")
    src_spelled = {m.group(0).lower() for m in _RE_SPELLED.finditer(source.user_prompt)}
    for word in sorted({m.group(0).lower() for m in _RE_SPELLED.finditer(text)} - src_spelled):
        problems.append(f"introduced spelled-out number {word!r}")
    keeps_alone = any(m in src_lower_text for m in _KEEP_MARKERS) and bool(source.untouched_entities)
    if keeps_alone and not any(m in text.lower() for m in _KEEP_MARKERS):
        problems.append("dropped the instruction to leave a device alone")
    if source.requires_user_interaction:
        for word in sorted(new_words & set(_DISAMBIGUATORS)):
            problems.append(f"resolves the ambiguity with {word!r}")

    src_ids = set(_RE_ENTITY_ID.findall(source.user_prompt))
    for eid in _RE_ENTITY_ID.findall(text):
        if eid in source.home.entities and eid not in src_ids:
            problems.append(f"introduced entity id {eid!r}")

    lowered = text.lower()
    src_lower = source.user_prompt.lower()
    for ent in source.home.entities.values():
        name = ent.friendly_name.strip()
        if name and name.lower() in lowered and name.lower() not in src_lower and " " in name:
            problems.append(f"introduced full device name {name!r} absent from source")
    for case in [*source.hidden_timelines, *source.public_timelines]:
        if case.name in text:
            problems.append(f"timeline name {case.name!r} leaked")
    if _RE_CANARY.search(text) and not _RE_CANARY.search(source.user_prompt):
        problems.append("canary token in prompt")
    return problems
