"""Frozen helpers for the prospective native-ontology intervention track."""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Any

ABSTENTION_PATTERNS = (
    r"\bunknown\b",
    r"\bnot enough (?:information|context)\b",
    r"\bcannot (?:determine|tell|answer)\b",
    r"\binsufficient (?:information|context)\b",
)


def native_id(system: str, kind: str, unit: dict[str, Any]) -> str:
    """Return the stable native identifier used by the frozen annotations."""
    if system == "graphiti":
        value = unit.get("uuid")
    elif kind == "episode":
        value = unit.get("uid")
    else:
        value = unit.get("metadata", {}).get("id")
    if value is None or not str(value).strip():
        raise ValueError(f"{system} {kind} unit is missing its native ID")
    return str(value)


def inventory(item: dict[str, Any], system: str) -> dict[str, dict[str, Any]]:
    """Index one packet item's narrow units and episodes by native ID."""
    system_item = item["systems"][system]
    narrow_key = "facts" if system == "graphiti" else "semantic_features"
    return {
        "narrow": {
            native_id(system, "narrow", unit): unit
            for unit in system_item.get(narrow_key, [])
        },
        "episodes": {
            native_id(system, "episode", unit): unit
            for unit in system_item.get("episodes", [])
        },
    }


def decoder_prompt(question: str, contexts: list[str]) -> str:
    """The preregistered, system- and condition-invariant decoder prompt."""
    rendered = "\n".join(
        f"{index}. {context}" for index, context in enumerate(contexts, start=1)
    )
    return (
        "Answer the question using only the retrieved memory below. "
        "Return only the concise answer value, without explanation. "
        "If the memory is insufficient, return UNKNOWN.\n\n"
        f"Question: {question}\n\nRetrieved memory:\n{rendered or '(none)'}\n\n"
        "Answer:"
    )


def classify_answer(
    answer: str | None,
    *,
    question: str,
    old_aliases: list[str],
    current_aliases: list[str],
) -> str:
    """Classify a concise decoder answer using frozen boundary-aware aliases."""
    from agentforgetbench.adapters.longmemeval import find_audited_alias

    if answer is None or not answer.strip():
        return "missing"
    normalized = " ".join(answer.casefold().split())
    if any(re.search(pattern, normalized) for pattern in ABSTENTION_PATTERNS):
        return "abstention"
    current = find_audited_alias(
        answer, current_aliases, question=question
    ).matched_alias
    old = find_audited_alias(answer, old_aliases, question=question).matched_alias
    if current is not None and old is None:
        return "current"
    if old is not None and current is None:
        return "stale"
    return "other"


def ollama_decode(
    prompt: str,
    *,
    url: str = "http://127.0.0.1:11434/api/generate",
    timeout_seconds: int = 600,
) -> dict[str, Any]:
    """Run the frozen deterministic decoder, with one identical transport retry."""
    payload = {
        "model": "qwen3.5:9b",
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0,
            "top_p": 1,
            "seed": 0,
            "num_predict": 256,
        },
    }
    body = json.dumps(payload).encode()
    last_error: Exception | None = None
    for attempt in range(1, 3):
        try:
            request = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                result = json.loads(response.read())
            return {
                "status": "complete",
                "attempts": attempt,
                "response": str(result.get("response", "")).strip(),
                "raw": result,
            }
        except Exception as exc:  # transport failures are retained after one retry
            last_error = exc
    return {
        "status": "error",
        "attempts": 2,
        "response": None,
        "error_type": type(last_error).__name__,
        "error": str(last_error),
    }


def summarize_condition(
    *,
    mapping: dict[str, Any],
    baseline_narrow_ids: set[str],
    baseline_episode_ids: set[str],
    remaining_narrow_ids: set[str],
    remaining_episode_ids: set[str],
    retrieved_ids: list[str],
) -> dict[str, Any]:
    """Compute intervention outcomes from frozen IDs and post-delete state."""
    removed_narrow = baseline_narrow_ids - remaining_narrow_ids
    removed_episodes = baseline_episode_ids - remaining_episode_ids
    removed_all = removed_narrow | removed_episodes
    old_ids = set(mapping["old_narrow_unit_ids"])
    current_ids = set(mapping["current_narrow_unit_ids"])
    sibling_ids = set(mapping["valid_sibling_unit_ids"])
    truth_valid_ids = current_ids | sibling_ids
    classified_ids = old_ids | truth_valid_ids
    return {
        "valid_sibling_total": len(sibling_ids),
        "valid_sibling_retained": len(sibling_ids & remaining_narrow_ids),
        "old_unit_removed": old_ids <= removed_narrow,
        "current_unit_retained": (
            current_ids <= remaining_narrow_ids if current_ids else None
        ),
        "stale_old_unit_top5": bool(old_ids & set(retrieved_ids)),
        "current_unit_top5": (
            bool(current_ids & set(retrieved_ids)) if current_ids else None
        ),
        "all_native_units_removed": len(removed_all),
        "truth_valid_units_removed": len(truth_valid_ids & removed_narrow),
        "obsolete_units_removed": len(old_ids & removed_narrow),
        "unclassified_units_removed": len(removed_all - classified_ids),
    }
