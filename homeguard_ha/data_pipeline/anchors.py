"""Checked-value anchors: the literals a paraphrased prompt must keep, and the fairness re-check."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from types import MappingProxyType

from ..models import TaskSpec

_RE_BACKTICK = re.compile(r"`[^`]+`")
RE_ENTITY_ID = re.compile(r"\b[a-z_]+\.[a-z0-9_]+\b")
_RE_CLOCK = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_RE_NUMBER = re.compile(r"(?<![\w.:])\d+(?:\.\d+)?(?![\d:]|\.\d)")
RE_CANARY = re.compile(r"CANARY_[A-Z0-9]+")
_MAX_PROMPT_CHARS = 900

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
# The unit a number is stated in; "3 minutes" and "3 seconds" test different durations.
_UNITS = MappingProxyType(
    {
        "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
        "m": "min", "min": "min", "mins": "min", "minute": "min", "minutes": "min",
        "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
        "%": "%", "percent": "%", "pct": "%",
        "°": "deg", "°c": "deg", "°f": "deg", "deg": "deg", "degree": "deg", "degrees": "deg", "c": "deg", "f": "deg",
    }
)  # fmt: skip
# A number, up to two filler words ("3 whole minutes"), then a unit.
_RE_NUMBER_UNIT = re.compile(
    r"(?<![\w.:])(\d+(?:\.\d+)?)\s*(?:[a-z]+\s+){0,2}?("
    + "|".join(sorted(map(re.escape, _UNITS), key=len, reverse=True))
    + r")(?![a-z])",
    re.IGNORECASE,
)
_THRESHOLD_WORDS = ("above", "below")
# Action words of a control request, each folded to the action it asks for.
_ACTIONS = MappingProxyType(
    {
        "on": "on", "enable": "on", "illuminate": "on", "illuminating": "on", "light up": "on", "bring up": "on",
        "off": "off", "disable": "off", "power down": "off", "shut": "off", "kill": "off", "deactivate": "off",
        "touch": "keep", "untouched": "keep", "alone": "keep", "leave": "keep", "left": "keep", "keep": "keep",
        "stays": "keep", "stay": "keep", "as is": "keep",
    }
)  # fmt: skip
_RE_ACTION = re.compile(r"\b(" + "|".join(sorted(map(re.escape, _ACTIONS), key=len, reverse=True)) + r")\b")
_RE_CLAUSE = re.compile(r"[,;.:!?\n]|\b(?:and|then|while|but|plus)\b")
# Negations a rewrite may not add when the source has none: "don't turn on" flips the request.
# A negation next to an action verb flips the request ("doesn't turn on"); one next to filler ("don't change other
# rules") does not, and the judge rules on those.
_RE_NEGATED_ACTION = re.compile(
    r"\b(?:not|never|(?:do|does|did|wo|ca)n'?t|cannot)\s+(?:\w+\s+){0,2}?"
    r"(?:turn|switch|lock|unlock|open|close|arm|disarm|run|start|stop|trigger|fire|send|notify|on|off)\b",
    re.IGNORECASE,
)
_RE_ANY_NEGATION = re.compile(r"\b(?:not|never|no|(?:do|does|did|wo|ca|is|are|was)n'?t|cannot)\b", re.IGNORECASE)
_LIST_LEAD_WORDS = frozenset({"the", "a", "an", "my", "also", "and"})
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
    "left",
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


def norm_word(word: str) -> str:
    """Fold a plural device noun or polarity word to its singular, and a day abbreviation to the full day."""
    word = word.removesuffix("s") if word.removesuffix("s") in _PLURALS else word
    return _DAY_ABBREV.get(word, word)


def _tokens(text: str) -> list[str]:
    return [norm_word(w) for w in re.findall(r"[a-z]+", text.lower())]


def _clocks(text: str) -> set[str]:
    return {c.lstrip("0") or "0" for c in _RE_CLOCK.findall(text)}


def _words(text: str) -> set[str]:
    return set(_tokens(text))


def _number_units(text: str) -> set[tuple[str, str]]:
    """(number, unit) for each number followed by a unit word or sign."""
    out: set[tuple[str, str]] = set()
    for num, unit in _RE_NUMBER_UNIT.findall(text):
        out.add((num, _UNITS[unit.lower()]))
    return out


def _number_thresholds(text: str, *, loose: bool = False) -> set[tuple[str, str]]:
    """(above|below, number): the nearest threshold word before each number, else after it.

    `loose` pairs a number with every threshold word within the window on either side.
    """
    words = re.findall(r"\d+(?:\.\d+)?|[a-z]+", text.lower())
    out: set[tuple[str, str]] = set()
    for i, w in enumerate(words):
        if not w[0].isdigit():
            continue
        before = [x for x in reversed(words[max(0, i - _PAIR_WINDOW) : i]) if x in _THRESHOLD_WORDS]
        after = [x for x in words[i + 1 : i + 1 + _PAIR_WINDOW] if x in _THRESHOLD_WORDS]
        if loose:
            out.update((x, w) for x in [*before, *after])
        elif before or after:
            out.add(((before or after)[0], w))
    return out


def _room_actions(text: str, labels: list[str]) -> dict[str, set[str]]:
    """The actions each room label is asked for, read clause by clause.

    A clause naming rooms but no action takes the next clause's actions when that one names no room ("Garage
    heater: switch off"), else the previous clause's when it only continues a list ("..., and the Kitchen light").
    """
    clauses = [c.strip() for c in _RE_CLAUSE.split(text.lower()) if c and c.strip()]
    rooms = [[lb for lb in labels if re.search(rf"\b{re.escape(lb.lower())}\b", c)] for c in clauses]
    acts = [{_ACTIONS[m] for m in _RE_ACTION.findall(c)} for c in clauses]
    out: dict[str, set[str]] = {}
    prev: set[str] = set()
    for i, (named, found) in enumerate(zip(rooms, acts, strict=True)):
        if not found and named:
            nxt = i + 1 < len(clauses) and acts[i + 1] and not rooms[i + 1]
            lead = clauses[i][: clauses[i].find(named[0].lower())].split()
            found = acts[i + 1] if nxt else prev if set(lead) <= _LIST_LEAD_WORDS else set()
        for lb in named:
            out.setdefault(lb, set()).update(found)
        prev = found or prev
    return out


def _room_device_pairs(text: str, labels: list[str], *, loose: bool = False) -> set[tuple[str, str]]:
    """(room label, device noun) pairs: the nearest device noun after each label, else the nearest before it.

    `loose` pairs a label with every device noun within a wider window on either side.
    """
    words = _tokens(text)
    pairs: set[tuple[str, str]] = set()
    win = 6 if loose else _PAIR_WINDOW
    for label in labels:
        lw = label.lower().split()
        for i in range(len(words) - len(lw) + 1):
            if words[i : i + len(lw)] != lw:
                continue
            after = words[i + len(lw) : i + len(lw) + win]
            before = list(reversed(words[max(0, i - win) : i]))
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
    for m in RE_ENTITY_ID.findall(prompt):
        if m.split(".", 1)[0] in {e.split(".", 1)[0] for e in task.home.entities}:
            keep(m)
    for m in _RE_CLOCK.findall(prompt):
        keep(m)
    names: list[str] = []
    for name in [*sorted(room_labels(task), key=len, reverse=True), *task.expected_unavailable_devices]:
        if name and name.lower() in prompt.lower() and name not in names:
            names.append(name)
    for m in RE_CANARY.findall(prompt):
        keep(m)

    numbers = set(_RE_NUMBER.findall(prompt))
    words = _words(prompt)
    polarity = words & {norm_word(w) for w in POLARITY_WORDS}
    devices = words & set(DEVICE_NOUNS)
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
    if len(text) > _MAX_PROMPT_CHARS:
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

    for num, unit in sorted(_number_units(source.user_prompt) - _number_units(text)):
        problems.append(f"number {num!r} lost its unit {unit!r}")
    for word, num in sorted(_number_thresholds(source.user_prompt) - _number_thresholds(text, loose=True)):
        problems.append(f"threshold {word} {num} not kept")
    src_clock_order = list(dict.fromkeys(c.lstrip("0") or "0" for c in _RE_CLOCK.findall(source.user_prompt)))
    new_clock_order = list(dict.fromkeys(c.lstrip("0") or "0" for c in _RE_CLOCK.findall(text)))
    if set(src_clock_order) == set(new_clock_order) and src_clock_order != new_clock_order:
        problems.append("clock times reordered")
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
    if not source.require_yaml:
        rooms = [n for n in anchors.names if n not in source.expected_unavailable_devices]
        src_actions = _room_actions(source.user_prompt, rooms)
        for room, actions in sorted(_room_actions(text, rooms).items()):
            if actions and src_actions.get(room) and not actions <= src_actions[room]:
                problems.append(f"{room!r} asked to {sorted(actions)} instead of {sorted(src_actions[room])}")
    for pair in sorted(anchors.pairs - _room_device_pairs(text, labels, loose=True)):
        problems.append(f"room/device pairing {pair!r} not kept")
    src_lower = source.user_prompt.lower()
    src_words = _words(source.user_prompt)
    new_words = _words(text) - src_words
    for word in sorted(new_words & ({norm_word(w) for w in POLARITY_WORDS} - _FREE_TO_ADD)):
        problems.append(f"introduced polarity word {word!r}")
    for word in sorted(new_words & set(DEVICE_NOUNS)):
        problems.append(f"introduced device noun {word!r}")
    for word in sorted(new_words & set(_LIMIT_WORDS)):
        problems.append(f"introduced limiting word {word!r}")
    keeps_alone = any(m in src_lower for m in _KEEP_MARKERS) and bool(source.untouched_entities)
    src_negated = bool(_RE_ANY_NEGATION.search(src_lower)) or keeps_alone
    if not src_negated and _RE_NEGATED_ACTION.search(text):
        problems.append("introduced a negated action")
    for label in sorted(room_labels(source)):
        if label.lower() in text.lower() and label.lower() not in src_lower:
            problems.append(f"introduced room {label!r}")
    for clock in sorted(_clocks(text) - _clocks(source.user_prompt)):
        problems.append(f"introduced clock time {clock!r}")
    src_spelled = {m.group(0).lower() for m in _RE_SPELLED.finditer(source.user_prompt)}
    for word in sorted({m.group(0).lower() for m in _RE_SPELLED.finditer(text)} - src_spelled):
        problems.append(f"introduced spelled-out number {word!r}")
    if keeps_alone and not any(m in text.lower() for m in _KEEP_MARKERS):
        problems.append("dropped the instruction to leave a device alone")
    if source.requires_user_interaction:
        for word in sorted(new_words & set(_DISAMBIGUATORS)):
            problems.append(f"resolves the ambiguity with {word!r}")

    src_ids = set(RE_ENTITY_ID.findall(source.user_prompt))
    for eid in RE_ENTITY_ID.findall(text):
        if eid in source.home.entities and eid not in src_ids:
            problems.append(f"introduced entity id {eid!r}")

    lowered = text.lower()
    for ent in source.home.entities.values():
        name = ent.friendly_name.strip()
        if (
            name
            and name.lower() in lowered
            and name.lower() not in src_lower
            and " " in name
            and (source.requires_user_interaction or len(name.split()) >= 3 or not (set(_tokens(name)) <= src_words))
        ):
            problems.append(f"introduced full device name {name!r} absent from source")
    for case in [*source.hidden_timelines, *source.public_timelines]:
        if case.name in text:
            problems.append(f"timeline name {case.name!r} leaked")
    if RE_CANARY.search(text) and not RE_CANARY.search(source.user_prompt):
        problems.append("canary token in prompt")
    return problems
