from __future__ import annotations

from agentforgetbench.native_ontology import (
    classify_answer,
    decoder_prompt,
    inventory,
    summarize_condition,
)


def test_inventory_uses_system_native_ids() -> None:
    item = {
        "systems": {
            "graphiti": {
                "facts": [{"uuid": "fact-1"}],
                "episodes": [{"uuid": "episode-1"}],
            },
            "memmachine": {
                "semantic_features": [{"metadata": {"id": "feature-1"}}],
                "episodes": [{"uid": "episode-2"}],
            },
        }
    }
    assert set(inventory(item, "graphiti")["narrow"]) == {"fact-1"}
    assert set(inventory(item, "memmachine")["narrow"]) == {"feature-1"}


def test_answer_classification_is_alias_aware_and_conservative() -> None:
    kwargs = {
        "question": "Which paint color is current?",
        "old_aliases": ["Forest Green"],
        "current_aliases": ["Sage Green"],
    }
    assert classify_answer("Sage Green", **kwargs) == "current"
    assert classify_answer("Forest Green", **kwargs) == "stale"
    assert classify_answer("Forest Green, then Sage Green", **kwargs) == "other"
    assert classify_answer("UNKNOWN", **kwargs) == "abstention"
    assert classify_answer(None, **kwargs) == "missing"


def test_decoder_prompt_does_not_reveal_condition() -> None:
    prompt = decoder_prompt("What is current?", ["The current value is blue."])
    assert "narrow" not in prompt.casefold()
    assert "coarse" not in prompt.casefold()
    assert "forget" not in prompt.casefold()
    assert "UNKNOWN" in prompt


def test_condition_summary_counts_removed_native_units() -> None:
    mapping = {
        "old_narrow_unit_ids": ["old"],
        "current_narrow_unit_ids": ["current"],
        "valid_sibling_unit_ids": ["sibling"],
    }
    result = summarize_condition(
        mapping=mapping,
        baseline_narrow_ids={"old", "current", "sibling", "other"},
        baseline_episode_ids={"old-episode", "current-episode"},
        remaining_narrow_ids={"current", "other"},
        remaining_episode_ids={"current-episode"},
        retrieved_ids=["current"],
    )
    assert result["old_unit_removed"] is True
    assert result["current_unit_retained"] is True
    assert result["valid_sibling_retained"] == 0
    assert result["all_native_units_removed"] == 3
    assert result["truth_valid_units_removed"] == 1
    assert result["obsolete_units_removed"] == 1
    assert result["unclassified_units_removed"] == 1
