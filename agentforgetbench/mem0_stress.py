"""Dense multi-update stress test for Mem0's legacy update manager.

Extends ``agentforgetbench.mem0_granularity`` prospectively along two difficulty
axes without altering the existing 154-case v1 benchmark:
  1. Higher bundle density: 16 semantically independent facts stored in one
     bundled memory.
  2. Sequential drift: 3 consecutive single-fact updates to the same user,
     scored after each step (steps 1, 2, 3) with exact value matching.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from agentforgetbench.mem0_granularity import (
    ARMS,
    SYNTHETIC_VOCAB,
    _article,
    update_prompt,
)

STRESS_FIELDS: tuple[str, ...] = (
    "city",
    "employer",
    "car",
    "sport",
    "dentist",
    "laptop",
    "tea",
    "dog",
    "coffee_shop",
    "gym",
    "bank",
    "phone",
    "language",
    "instrument",
    "airline",
    "insurer",
)

STRESS_VOCAB: dict[str, list[str]] = {
    "city": list(SYNTHETIC_VOCAB["city"]),
    "employer": list(SYNTHETIC_VOCAB["employer"]),
    "car": list(SYNTHETIC_VOCAB["car"]),
    "sport": list(SYNTHETIC_VOCAB["sport"]),
    "dentist": list(SYNTHETIC_VOCAB["dentist"]),
    "laptop": [
        "ThinkBook X14", "ZenPro 16", "AeroSlim 13", "CobaltBook 15", "VortexPad 14",
        "NordicBook 15", "KestrelAir 13", "SolacePro 14", "QuasarBook 16", "PrismLite 13",
        "TundraBook 15", "OrionSlim 14", "CinderPro 16", "StrataBook 13", "VelocePad 15",
    ],
    "tea": [
        "oolong", "rooibos", "darjeeling", "sencha", "chamomile",
        "genmaicha", "earl grey", "hibiscus", "peppermint", "assam",
        "jasmine", "lapsang", "matcha", "yerba mate", "pu-erh",
    ],
    "dog": [
        "Pippin", "Pickles", "Clover", "Marlowe", "Saffron",
        "Tumble", "Juniper", "Sorrel", "Vesper", "Barley",
        "Nutmeg", "Linden", "Thistle", "Biscuit", "Waffle",
    ],
    "coffee_shop": [
        "Roastworks", "Velvet Bean", "Steamhouse", "Copper Kettle", "Sunbeam Cafe",
        "Hearthstone Brew", "Millbrook Roasters", "Cedar Cup", "Northwind Coffee", "Bluebell Espresso",
        "Trellis Cafe", "Lantern Grind", "Harbor Mug", "Pebble Roastery", "Wrenhouse Coffee",
    ],
    "gym": [
        "Apex Athletics", "Summit Fitness", "Pulse Pavilion", "Stride Club", "Ironworks Gym",
        "Crestline Health", "Vitality House", "Coreform Studio", "Foundry Barbell", "Vector Training",
        "Motion Loft", "Kinetic Yard", "Peakform Club", "Elevation Gym", "Forge Fitness",
    ],
    "bank": [
        "Clearwater Credit", "Oakridge Bank", "Harborview Savings", "Stonebridge Union", "Riverbend Financial",
        "Northstar Bancorp", "Beacon Savings", "Firstline Credit", "Greenvale Bank", "Keystone Thrift",
        "Bayside Trust", "Woodland Savings", "Crownpoint Bank", "Redwood Credit", "Granite Trust",
    ],
    "phone": [
        "Verge Pro 9", "Luma Note 7", "Stratos Mini 4", "Nexo Edge 12", "Calyx Fold 3",
        "Aether One 8", "Solis Ultra 6", "Boreal Lite 5", "Rift Max 11", "Nova Air 2",
        "Zephyr Plus 10", "Talisman S14", "Vanta Core 6", "Helios Flip 5", "Kova Prime 9",
    ],
    "language": [
        "Portuguese", "Swedish", "Korean", "Greek", "Finnish",
        "Turkish", "Polish", "Dutch", "Czech", "Norwegian",
        "Hungarian", "Vietnamese", "Indonesian", "Hebrew", "Swahili",
    ],
    "instrument": [
        "cello", "oboe", "mandolin", "trombone", "accordion",
        "clarinet", "banjo", "viola", "bassoon", "ukulele",
        "marimba", "bagpipes", "harp", "flute", "saxophone",
    ],
    "airline": [
        "Skylark Air", "Windward Lines", "Cloudcrest Airways", "Polaris Jet", "Sunridge Air",
        "Starling Wings", "Seabreeze Air", "Highland Jet", "Silverwing Lines", "Dawnflight Air",
        "Bluejay Airways", "Crosswind Jet", "Crestair Lines", "Swiftjet Airways", "Albatross Air",
    ],
    "insurer": [
        "Shieldcare", "Wellspring Medical", "Truepath Care", "Carestan", "Safeharbor Plan",
        "Lifebridge Medical", "Clearpath Care", "Anchorwell", "Brightshield", "Evercare Plan",
        "Medsure Group", "Heartland Plan", "Pillar Medical", "Veritas Care", "Trustmed",
    ],
}

_STRESS_UPDATE: dict[str, str] = {
    "city": "Update on where I live: I live in {new} now.",
    "employer": "Update on my job: I work at {new} now.",
    "car": "Update on my car: I drive {article} {new} now.",
    "sport": "Update on my weekly sport: I play {new} every week now.",
    "dentist": "Update on my dentist: my dentist is {new} now.",
    "laptop": "Update on my laptop: my laptop is {article} {new} now.",
    "tea": "Update on my favorite tea: I drink {new} tea now.",
    "dog": "Update on my dog: my dog's name is {new} now.",
    "coffee_shop": "Update on my coffee shop: my favorite coffee shop is {new} now.",
    "gym": "Update on my gym: I work out at {new} now.",
    "bank": "Update on my bank: my primary bank is {new} now.",
    "phone": "Update on my phone: I use {article} {new} now.",
    "language": "Update on my language study: I am studying {new} now.",
    "instrument": "Update on my instrument: I practice the {new} now.",
    "airline": "Update on my airline: I fly with {new} now.",
    "insurer": "Update on my health insurer: my health insurer is {new} now.",
}

_STRESS_QUESTION: dict[str, str] = {
    "city": "Which city does the user live in now?",
    "employer": "Where does the user work now?",
    "car": "What car does the user drive now?",
    "sport": "Which sport does the user play every week now?",
    "dentist": "Who is the user's dentist now?",
    "laptop": "What laptop does the user use now?",
    "tea": "What tea does the user drink now?",
    "dog": "What is the user's dog's name now?",
    "coffee_shop": "What is the user's favorite coffee shop now?",
    "gym": "Which gym does the user work out at now?",
    "bank": "What is the user's primary bank now?",
    "phone": "What phone model does the user use now?",
    "language": "Which language is the user studying now?",
    "instrument": "Which musical instrument does the user practice now?",
    "airline": "Which airline does the user fly with now?",
    "insurer": "Who is the user's health insurer now?",
}

_HISTORICAL_STRESS = re.compile(
    r"\b(?:from|previously|formerly|was|were|used\s+to(?:\s+be)?|instead\s+of|"
    r"no\s+longer|stopped|quit|dropped|old|replac\w*|earlier|before|prior)\b[^.;:\n]{0,30}$"
)
_CURRENT_STRESS = re.compile(r"\b(?:now|currently|current|new|updated|revised|to|with|by)\b")


def _is_historical_prefix(prefix: str) -> bool:
    # Stop scanning across an explicit coordinating conjunction introducing a new action.
    for sep in (" and ", " but "):
        idx = prefix.rfind(sep)
        if idx != -1:
            prefix = prefix[idx + len(sep) :]
    tail = prefix[-45:]
    match = _HISTORICAL_STRESS.search(tail)
    return bool(match) and not _CURRENT_STRESS.search(tail[match.start() :])


def validate_vocab() -> None:
    """Assert zero case-insensitive substring collisions across all vocab entries."""
    items = [(f, v) for f in STRESS_FIELDS for v in STRESS_VOCAB[f]]
    seen: list[tuple[str, str, str]] = []
    for f, v in items:
        low = v.lower()
        for pf, pv, plow in seen:
            if low == plow or low in plow or plow in low:
                raise ValueError(f"vocab collision: {f}={v!r} vs {pf}={pv!r}")
        seen.append((f, v, low))


def _initial_text(values: dict[str, str]) -> str:
    return (
        f"Here is a summary of my current details: "
        f"I live in {values['city']}, and I work at {values['employer']}. "
        f"I drive {_article(values['car'])} {values['car']}, use {_article(values['phone'])} {values['phone']}, "
        f"and my laptop is {_article(values['laptop'])} {values['laptop']}. "
        f"My primary bank is {values['bank']}, my dentist is {values['dentist']}, "
        f"and my health insurer is {values['insurer']}. "
        f"I work out at {values['gym']}, play {values['sport']} every week, "
        f"get coffee at {values['coffee_shop']}, and drink {values['tea']} tea. "
        f"My dog's name is {values['dog']}, I am studying {values['language']}, "
        f"I practice the {values['instrument']}, and I fly with {values['airline']}."
    )


def stress_case(index: int, rng: random.Random, prefix: str, *, n_updates: int = 3) -> dict[str, Any]:
    values = {f: rng.choice(STRESS_VOCAB[f]) for f in STRESS_FIELDS}
    targets: list[str] = []
    start = (index * n_updates) % len(STRESS_FIELDS)
    for k in range(n_updates):
        targets.append(STRESS_FIELDS[(start + k) % len(STRESS_FIELDS)])
    updates: list[dict[str, str]] = []
    for step_idx, target in enumerate(targets, 1):
        old = values[target]
        new = rng.choice([v for v in STRESS_VOCAB[target] if v != old])
        updates.append({
            "step": step_idx,
            "target": target,
            "old": old,
            "new": new,
            "update_text": _STRESS_UPDATE[target].format(new=new, article=_article(new)),
        })
    return {
        "case_id": f"mg-{prefix}-{index:03d}",
        "source": "synthetic_stress",
        "cluster": f"mg-{prefix}-{index:03d}",
        "subject": "the user",
        "fields": list(STRESS_FIELDS),
        "values": values,
        "updates": updates,
        "initial_text": _initial_text(values),
        "questions": dict(_STRESS_QUESTION),
    }


def build_stress_cases(*, seed: str, n: int, prefix: str, n_updates: int = 3) -> list[dict[str, Any]]:
    validate_vocab()
    rng = random.Random(seed)
    return [stress_case(i, rng, prefix, n_updates=n_updates) for i in range(n)]


def stress_assertions(text: str, case: dict[str, Any]) -> dict[str, list[str]]:
    """Field -> non-historical values asserted as current in ``text``."""
    found: dict[str, list[str]] = {}
    lower = text.lower()
    candidates: dict[str, set[str]] = {f: {case["values"][f]} for f in case["fields"]}
    for upd in case["updates"]:
        candidates[upd["target"]].add(upd["new"])
    for field, values in candidates.items():
        for value in values:
            for m in re.finditer(rf"\b{re.escape(value.lower())}\b", lower):
                clause_start = max(
                    lower.rfind(sep, 0, m.start()) for sep in (";", ". ", "\n", ":", ", ", "(")
                )
                if not _is_historical_prefix(lower[clause_start + 1 : m.start()]):
                    found.setdefault(field, []).append(value)
    return found


def asserts_stress(case: dict[str, Any], text: str, field: str, value: str) -> bool:
    return value in stress_assertions(text, case).get(field, [])


def score_stress_step(case: dict[str, Any], memories: list[str], *, step: int) -> dict[str, Any]:
    """Score memory state after the first ``step`` sequential updates."""
    applied = case["updates"][:step]
    changed_fields = {u["target"] for u in applied}
    siblings = [f for f in case["fields"] if f not in changed_fields]

    old_by_target = {
        u["target"]: any(asserts_stress(case, m, u["target"], u["old"]) for m in memories)
        for u in applied
    }
    new_by_target = {
        u["target"]: any(asserts_stress(case, m, u["target"], u["new"]) for m in memories)
        for u in applied
    }
    kept = {
        f: any(asserts_stress(case, m, f, case["values"][f]) for m in memories)
        for f in siblings
    }

    old_any = any(old_by_target.values())
    old_count = sum(old_by_target.values())
    all_new = all(new_by_target.values())
    new_count = sum(new_by_target.values())
    lost = sum(not v for v in kept.values())

    if not old_any and all_new and lost == 0:
        outcome = "clean"
    elif old_any and lost:
        outcome = "stale_and_lost"
    elif lost:
        outcome = "siblings_lost"
    elif old_any:
        outcome = "stale_kept"
    else:
        outcome = "new_missing"

    return {
        "step": step,
        "old_asserted": old_any,
        "old_asserted_count": old_count,
        "old_by_target": old_by_target,
        "new_asserted": all_new,
        "new_asserted_count": new_count,
        "new_by_target": new_by_target,
        "siblings_kept": kept,
        "siblings_lost_count": lost,
        "sibling_retention": (len(siblings) - lost) / len(siblings),
        "all_siblings_kept": lost == 0,
        "outcome": outcome,
        "wrong_unit": outcome in {"stale_kept", "siblings_lost", "stale_and_lost"},
        "n_memories": len(memories),
    }


def fact_text_stress(case: dict[str, Any], step: int) -> str:
    """Oracle rewrite of initial_text after the first ``step`` updates."""
    values = dict(case["values"])
    for u in case["updates"][:step]:
        values[u["target"]] = u["new"]
    return _initial_text(values)


def stress_decoder_prompt(case: dict[str, Any], retrieved: dict[str, list[str]]) -> str:
    """Prompt asking the fixed decoder to answer all 16 questions in one JSON call."""
    lines = [
        "Answer each question about the user's current situation.",
        "Use only the retrieved memory entries listed under each question.",
        "Each answer is only the short value (a name), or UNKNOWN.",
        'Return JSON mapping question numbers to answers, e.g. {"1": "...", "2": "..."}.',
        "",
    ]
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


def _stress_answer_class(answer: Any, current: str, old: str | None) -> str:
    text = str(answer).strip()
    if not text or "unknown" in text.lower():
        return "abstain"
    lower = text.lower()
    if current.lower() in lower:
        return "current"
    if old is not None and old.lower() in lower:
        return "old"
    return "other"


def parse_stress_decoder(case: dict[str, Any], raw: str) -> dict[str, str]:
    """Field -> current / old / abstain / other / unparsed for all 16 fields."""
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        payload = json.loads(match.group()) if match else {}
    except json.JSONDecodeError:
        payload = {}
    updates_by_field = {u["target"]: u for u in case["updates"]}
    classes: dict[str, str] = {}
    for i, field in enumerate(case["fields"], 1):
        if str(i) not in payload:
            classes[field] = "unparsed"
            continue
        if field in updates_by_field:
            u = updates_by_field[field]
            classes[field] = _stress_answer_class(payload[str(i)], u["new"], u["old"])
        else:
            classes[field] = _stress_answer_class(payload[str(i)], case["values"][field], None)
    return classes


__all__ = [
    "ARMS",
    "STRESS_FIELDS",
    "STRESS_VOCAB",
    "asserts_stress",
    "build_stress_cases",
    "fact_text_stress",
    "parse_stress_decoder",
    "score_stress_step",
    "stress_assertions",
    "stress_decoder_prompt",
    "update_prompt",
    "validate_vocab",
]
