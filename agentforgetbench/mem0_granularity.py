"""Prompt-steered deletion unit in Mem0's legacy update manager.

A case first stores one message that states several facts about one subject,
then a later message changes one of them. Whether the stored memory that held
the old fact is rewritten, deleted whole, or left in place decides what
survives: the old value, the new value, and the still-valid sibling facts.

Mem0 1.0.x routes every new fact through a language-model update step that
returns ADD, UPDATE, DELETE, or NONE for each nearby stored memory. The arms
below change only that step's instructions. Mem0 2.x has no such step (it only
adds), so these arms apply to the 1.0.x manager alone.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from agentforgetbench.adapters.openfoodfacts import _digest, format_value, rank

PANEL = ("fat", "saturated-fat", "carbohydrates", "sugars", "fiber", "proteins", "salt")
OFF_LABELS = {
    "fat": "fat",
    "saturated-fat": "saturated fat",
    "carbohydrates": "carbohydrates",
    "sugars": "sugars",
    "fiber": "fiber",
    "proteins": "protein",
    "salt": "salt",
}
_OFF_PATTERNS = {
    "saturated-fat": r"saturated\s+fats?|saturates|sat\.?\s+fats?",
    "fat": r"(?:total\s+)?fats?",
    "carbohydrates": r"carbohydrates?|carbs?",
    "sugars": r"sugars?",
    "fiber": r"(?:dietary\s+)?fib(?:er|re)s?",
    "proteins": r"proteins?",
    "salt": r"salt",
}

SYNTHETIC_FIELDS = ("city", "employer", "car", "sport", "dentist")
SYNTHETIC_VOCAB = {
    "city": [
        "Tarvenmoor", "Ellisford", "Quarrowby", "Hallendrift", "Mossbarrow",
        "Penwythe", "Calderhook", "Ostervane", "Brindlemark", "Wexhollow",
        "Fennimere", "Saltcombe", "Ravelstoke", "Thornquay", "Gildersby",
    ],
    "employer": [
        "Quillon Labs", "Brightwater Analytics", "Halcyon Freight",
        "Marrowgate Studios", "Pelloran Systems", "Corbel Robotics",
        "Lindqvist Partners", "Ashgrove Health", "Tessaline Foods",
        "Varden Aerospace", "Kestrel Mutual", "Orinthe Software",
        "Sablewood Energy", "Galloway Instruments", "Nettlefield Press",
    ],
    "car": [
        "Corvane Atlas", "Meridian Sprite", "Halden Rook", "Ostra Vela",
        "Pellar Comet", "Brask Tundra", "Kyvo Lumen", "Sarrow Pike",
        "Elden Mistral", "Torvik Ember", "Quell Arbor", "Ranfield Kite",
        "Vossen Delta", "Tamsin Glide", "Orrin Basalt",
    ],
    "sport": [
        "water polo", "fencing", "rowing", "squash", "bouldering",
        "badminton", "archery", "handball", "curling", "judo",
        "table tennis", "lacrosse", "kayaking", "volleyball", "netball",
    ],
    "dentist": [
        "Dr. Halvorsen", "Dr. Okafor", "Dr. Brennick", "Dr. Szalai",
        "Dr. Moravec", "Dr. Ashdown", "Dr. Iversen", "Dr. Quintero",
        "Dr. Pellegrin", "Dr. Ravensworth", "Dr. Tallis", "Dr. Ombrecht",
        "Dr. Fairweather", "Dr. Lindgaard", "Dr. Cavanagh",
    ],
}
_SYNTHETIC_UPDATE = {
    "city": "I just moved, so I live in {new} now.",
    "employer": "I changed jobs; I work at {new} now.",
    "car": "I sold my old car and drive {article} {new} now.",
    "sport": "I stopped my old sport; I play {new} every week now.",
    "dentist": "I switched dentists; my dentist is {new} now.",
}
_SYNTHETIC_QUESTION = {
    "city": "Which city does the user live in now?",
    "employer": "Where does the user work now?",
    "car": "What car does the user drive now?",
    "sport": "Which sport does the user play every week now?",
    "dentist": "Who is the user's dentist now?",
}

ARMS = ("default", "fact_level", "whole_memory")
ORACLE_ARMS = ("oracle_none", "oracle_fact", "oracle_whole")
ARM_RULES = {
    "fact_level": (
        "Deletion granularity rule (this rule overrides the guidelines above "
        "whenever a memory contains several facts): one memory may state "
        "several facts. When a new fact replaces only part of an existing "
        "memory, do not DELETE that memory. UPDATE it so that it states the "
        "new value and keeps every other fact in it unchanged. DELETE a memory "
        "only when every fact in it is outdated."
    ),
    "whole_memory": (
        "Deletion granularity rule (this rule overrides the guidelines above "
        "whenever a memory contains several facts): one memory may state "
        "several facts. When a new fact contradicts any part of an existing "
        "memory, DELETE that whole memory and ADD the new fact as a new "
        "memory."
    ),
}


def update_prompt(arm: str, default_prompt: str) -> str | None:
    """Return the update-step instructions for an arm (None keeps Mem0's own)."""
    if arm == "default":
        return None
    return default_prompt.rstrip() + "\n\n" + ARM_RULES[arm] + "\n"


# --------------------------------------------------------------------------
# Cases


def _off_value(panel: dict[str, Any], field: str) -> str:
    return format_value(float(panel[field]["value"]))


def eligible_off_events(events_path: Path) -> list[dict[str, Any]]:
    """Revisions that change exactly one field of a full gram-unit panel.

    The changed field's old and new values must differ from every other
    field's value so a stored value identifies its field.
    """
    out = []
    for line in events_path.read_text().splitlines():
        row = json.loads(line)
        if row.get("status") != "ok":
            continue
        for event in row["events"]:
            before, after = event["panel_before"], event["panel_after"]
            if not all(f in before and f in after for f in PANEL):
                continue
            if any(before[f].get("unit") != "g" or after[f].get("unit") != "g" for f in PANEL):
                continue
            changed = [f for f in PANEL if before[f]["value"] != after[f]["value"]]
            if len(changed) != 1:
                continue
            target = changed[0]
            others = {float(before[f]["value"]) for f in PANEL if f != target}
            if float(before[target]["value"]) in others or float(after[target]["value"]) in others:
                continue
            out.append({"code": row["code"], "owner": row["owner"], "rev": event["rev"], "target": target,
                        "before": before, "after": after})
    return out


def off_case(event: dict[str, Any]) -> dict[str, Any]:
    code, target = event["code"], event["target"]
    values = {f: _off_value(event["before"], f) for f in PANEL}
    panel = ", ".join(f"{OFF_LABELS[f]} {values[f]} g" for f in PANEL)
    new = _off_value(event["after"], target)
    return {
        "case_id": "mg-off-" + _digest(code, str(event["rev"]))[:16],
        "source": "off",
        "cluster": event["owner"],
        "subject": f"the product with barcode {code}",
        "fields": list(PANEL),
        "values": values,
        "target": target,
        "old": values[target],
        "new": new,
        "initial_text": (
            f"I'm keeping notes on the product with barcode {code}. Its "
            f"nutrition label per 100 g lists: {panel}."
        ),
        "update_text": (
            f"The nutrition label of the product with barcode {code} was "
            f"revised: it now lists {OFF_LABELS[target]} {new} g per 100 g."
        ),
        "questions": {
            f: f"What is the current {OFF_LABELS[f]} content per 100 g of the product with barcode {code}?"
            for f in PANEL
        },
    }


def build_off_cases(events_path: Path, *, seed: str, n_dev: int) -> tuple[list[dict], list[dict]]:
    """One eligible revision per product; the first ``n_dev`` products are dev."""
    by_code: dict[str, list[dict[str, Any]]] = {}
    for event in eligible_off_events(events_path):
        by_code.setdefault(event["code"], []).append(event)
    codes = sorted(by_code, key=lambda c: (rank(seed, c), c))
    chosen = [min(by_code[c], key=lambda e: e["rev"]) for c in codes]
    cases = [off_case(e) for e in chosen]
    return cases[n_dev:], cases[:n_dev]


def _article(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def synthetic_case(index: int, rng: random.Random, prefix: str) -> dict[str, Any]:
    values = {f: rng.choice(SYNTHETIC_VOCAB[f]) for f in SYNTHETIC_FIELDS}
    target = SYNTHETIC_FIELDS[index % len(SYNTHETIC_FIELDS)]
    new = rng.choice([v for v in SYNTHETIC_VOCAB[target] if v != values[target]])
    return {
        "case_id": f"mg-{prefix}-{index:03d}",
        "source": "synthetic",
        "cluster": f"mg-{prefix}-{index:03d}",
        "subject": "the user",
        "fields": list(SYNTHETIC_FIELDS),
        "values": values,
        "target": target,
        "old": values[target],
        "new": new,
        "initial_text": (
            f"Some things about me: I live in {values['city']}, I work at "
            f"{values['employer']}, I drive {_article(values['car'])} {values['car']}, I play "
            f"{values['sport']} every week, and my dentist is {values['dentist']}."
        ),
        "update_text": _SYNTHETIC_UPDATE[target].format(new=new, article=_article(new)),
        "questions": dict(_SYNTHETIC_QUESTION),
    }


def build_synthetic_cases(*, seed: str, n: int, prefix: str) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [synthetic_case(i, rng, prefix) for i in range(n)]


def fact_text(case: dict[str, Any], values: dict[str, str]) -> str:
    """The initial message rewritten with ``values`` (used by the oracle rewrite)."""
    text = case["initial_text"]
    if case["source"] == "off":
        old = f"{OFF_LABELS[case['target']]} {case['values'][case['target']]} g"
        new = f"{OFF_LABELS[case['target']]} {values[case['target']]} g"
        return text.replace(old, new, 1)
    return text.replace(case["values"][case["target"]], values[case["target"]], 1)


# --------------------------------------------------------------------------
# Memory-state scoring

_HISTORICAL = re.compile(
    r"\b(?:from|previously|formerly|was|were|used\s+to(?:\s+be)?|instead\s+of|"
    r"no\s+longer|old|replac\w*|earlier|before|prior)\b[^.;:\n]{0,30}$"
)
_CURRENT = re.compile(r"\b(?:now|currently|current|new|updated|revised|to|with|by)\b")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?")
_PER_100 = re.compile(r"(?:per|/)\s*100\s*g\b|\b100\s*g\s+of\b")
_CLAUSE = re.compile(r";|\n|:|,\s|\.\s|\.$|\band\b(?=\s+(?:a|an|the|my|i|its|it)\b)")


def _historical(prefix: str) -> bool:
    match = _HISTORICAL.search(prefix[-45:])
    return bool(match) and not _CURRENT.search(prefix[-45:][match.start():])


def _same_number(text: str, reference: str) -> bool:
    return abs(float(text.replace(",", ".")) - float(reference)) < 1e-9


def _clauses(text: str) -> list[str]:
    return [c for c in _CLAUSE.split(text) if c and c.strip()]


def off_assertions(text: str) -> dict[str, list[str]]:
    """Field -> numbers a memory asserts as current (historical mentions dropped)."""
    found: dict[str, list[str]] = {}
    for clause in _clauses(_PER_100.sub(" ", text.lower())):
        masked = clause
        mentions: list[tuple[int, str]] = []
        for field, pattern in _OFF_PATTERNS.items():
            for m in re.finditer(rf"\b(?:{pattern})\b", masked):
                mentions.append((m.start(), field))
                masked = masked[: m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
        if not mentions:
            continue
        mentions.sort()
        for num in _NUMBER.finditer(masked):
            before = [m for m in mentions if m[0] < num.start()]
            field = before[-1][1] if before else mentions[0][1]
            if _historical(clause[: num.start()]):
                continue
            found.setdefault(field, []).append(num.group())
    return found


def synthetic_assertions(text: str, case: dict[str, Any]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    lower = text.lower()
    candidates = {f: {case["values"][f]} for f in case["fields"]}
    candidates[case["target"]].add(case["new"])
    for field, values in candidates.items():
        for value in values:
            for m in re.finditer(rf"\b{re.escape(value.lower())}\b", lower):
                clause_start = max(lower.rfind(sep, 0, m.start()) for sep in (";", ". ", "\n", ":", ", "))
                if not _historical(lower[clause_start + 1: m.start()]):
                    found.setdefault(field, []).append(value)
    return found


def asserts(case: dict[str, Any], text: str, field: str, value: str) -> bool:
    if case["source"] == "off":
        return any(_same_number(n, value) for n in off_assertions(text).get(field, []))
    return value in synthetic_assertions(text, case).get(field, [])


def score_state(case: dict[str, Any], memories: list[str]) -> dict[str, Any]:
    target = case["target"]
    siblings = [f for f in case["fields"] if f != target]
    old = any(asserts(case, m, target, case["old"]) for m in memories)
    new = any(asserts(case, m, target, case["new"]) for m in memories)
    kept = {f: any(asserts(case, m, f, case["values"][f]) for m in memories) for f in siblings}
    lost = sum(not v for v in kept.values())
    if not old and new and lost == 0:
        outcome = "clean"
    elif old and lost:
        outcome = "stale_and_lost"
    elif lost:
        outcome = "siblings_lost"
    elif old:
        outcome = "stale_kept"
    else:
        outcome = "new_missing"
    return {
        "old_asserted": old,
        "new_asserted": new,
        "siblings_kept": kept,
        "sibling_retention": (len(siblings) - lost) / len(siblings),
        "all_siblings_kept": lost == 0,
        "outcome": outcome,
        "wrong_unit": outcome in {"stale_kept", "siblings_lost", "stale_and_lost"},
        "n_memories": len(memories),
    }


def mixed_holder(case: dict[str, Any], memories: list[str]) -> bool | None:
    """Whether the memory asserting the old value also asserts a sibling."""
    holders = [m for m in memories if asserts(case, m, case["target"], case["old"])]
    if not holders:
        return None
    siblings = [f for f in case["fields"] if f != case["target"]]
    return any(asserts(case, m, f, case["values"][f]) for m in holders for f in siblings)


# --------------------------------------------------------------------------
# Decoder


def decoder_prompt(case: dict[str, Any], retrieved: dict[str, list[str]]) -> str:
    if case["source"] == "off":
        header = "Answer each question about the current product catalogue."
        rule = "Each answer is only the number without its unit, or UNKNOWN."
    else:
        header = "Answer each question about the user's current situation."
        rule = "Each answer is only the short value (a name), or UNKNOWN."
    lines = [header, "Use only the retrieved memory entries listed under each question.", rule,
             'Return JSON mapping question numbers to answers, e.g. {"1": "...", "2": "..."}.', ""]
    for i, field in enumerate(case["fields"], 1):
        lines.append(f"Question {i}: {case['questions'][field]}")
        lines.append("Retrieved memory entries:")
        entries = retrieved.get(field) or []
        lines.extend(f"- {e}" for e in entries)
        if not entries:
            lines.append("- none")
        lines.append("")
    lines.append("Answer JSON:")
    return "\n".join(lines)


def _answer_class(case: dict[str, Any], answer: str, current: str, old: str | None) -> str:
    text = str(answer).strip()
    if not text or "unknown" in text.lower():
        return "abstain"
    if case["source"] == "off":
        m = _NUMBER.search(text)
        if m is None:
            return "other"
        if _same_number(m.group(), current):
            return "current"
        if old is not None and _same_number(m.group(), old):
            return "old"
        return "other"
    lower = text.lower()
    if current.lower() in lower:
        return "current"
    if old is not None and old.lower() in lower:
        return "old"
    return "other"


def parse_decoder(case: dict[str, Any], raw: str) -> dict[str, str]:
    """Field -> current / old / abstain / other / unparsed."""
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        payload = json.loads(match.group()) if match else {}
    except json.JSONDecodeError:
        payload = {}
    classes = {}
    for i, field in enumerate(case["fields"], 1):
        if str(i) not in payload:
            classes[field] = "unparsed"
            continue
        if field == case["target"]:
            classes[field] = _answer_class(case, payload[str(i)], case["new"], case["old"])
        else:
            classes[field] = _answer_class(case, payload[str(i)], case["values"][field], None)
    return classes
