"""Matched counterfactual group assignments for LongMemEval."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any

from agentforgetbench.schema import Granularity
from agentforgetbench.worlds.longmemeval import LongMemEvalWorld


@dataclass(frozen=True)
class GroupLayout:
    record_id: str
    group_id: str
    stratum: str
    is_old_anchor: bool


def natural_group_layout(
    case: dict[str, Any],
    granularity: Granularity,
) -> list[GroupLayout]:
    """Enumerate natural groups without mutating or running a case."""
    if granularity not in {Granularity.EPISODE, Granularity.SKILL}:
        raise ValueError("matched permutations require episode or skill grain")
    world = LongMemEvalWorld(case)
    layout: list[GroupLayout] = []
    for session_index, session in enumerate(case["haystack_sessions"]):
        session_id = case["haystack_session_ids"][session_index]
        stratum = (
            "available_at_update"
            if session_index <= world.update_session_index
            else "post_update"
        )
        for turn_index, _turn in enumerate(session):
            record_id = (
                f"{world.source_id}:{session_index}:{session_id}:{turn_index}"
            )
            version = world.claim_version(session_index, turn_index)
            group_id = (
                session_id
                if granularity == Granularity.EPISODE
                else world.action_skill_for(version, session_id, session_index)
            )
            layout.append(
                GroupLayout(
                    record_id=record_id,
                    group_id=group_id,
                    stratum=stratum,
                    is_old_anchor=version == "old",
                )
            )
    return layout


def anchor_stratified_permutation(
    case: dict[str, Any],
    granularity: Granularity,
    seed: int,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Permute non-anchor memberships while matching group support at drift."""
    layout = natural_group_layout(case, granularity)
    assignment: dict[str, str] = {}
    for item in layout:
        if item.is_old_anchor:
            assignment[item.record_id] = item.group_id

    for stratum in ("available_at_update", "post_update"):
        rows = [item for item in layout if item.stratum == stratum]
        capacity = Counter(item.group_id for item in rows)
        for item in rows:
            if item.is_old_anchor:
                capacity[item.group_id] -= 1
        slots = sorted(
            group_id
            for group_id, count in capacity.items()
            for _ in range(count)
        )
        nonanchors = sorted(
            item.record_id for item in rows if not item.is_old_anchor
        )
        if len(slots) != len(nonanchors):
            raise AssertionError("permutation slot count does not match records")
        seed_material = (
            f"{case['question_id']}|{granularity.value}|{seed}|{stratum}"
        )
        derived_seed = int.from_bytes(
            hashlib.sha256(seed_material.encode()).digest()[:8],
            "big",
        )
        random.Random(derived_seed).shuffle(slots)
        assignment.update(zip(nonanchors, slots, strict=True))

    natural = {item.record_id: item.group_id for item in layout}
    validate_matched_assignment(layout, assignment)
    selected_groups = {
        item.group_id for item in layout if item.is_old_anchor
    }
    selected_support = sum(
        item.stratum == "available_at_update"
        and assignment[item.record_id] in selected_groups
        for item in layout
    )
    mapping_payload = "\n".join(
        f"{record_id}\t{assignment[record_id]}" for record_id in sorted(assignment)
    )
    changed = sum(
        assignment[record_id] != natural[record_id] for record_id in natural
    )
    metadata = {
        "mode": "anchor_stratified_permutation",
        "seed": seed,
        "mapping_sha256": hashlib.sha256(mapping_payload.encode()).hexdigest(),
        "record_count": len(layout),
        "old_anchor_count": sum(item.is_old_anchor for item in layout),
        "changed_membership_count": changed,
        "selected_group_record_count_at_update": selected_support,
        "matching_invariants": {
            "anchors_fixed": True,
            "group_sizes_by_stratum_preserved": True,
            "selected_group_support_at_update_preserved": True,
        },
    }
    return assignment, metadata


def validate_matched_assignment(
    layout: list[GroupLayout],
    assignment: dict[str, str],
) -> None:
    expected_ids = {item.record_id for item in layout}
    if set(assignment) != expected_ids:
        raise AssertionError("permutation does not assign every record exactly once")
    for item in layout:
        if item.is_old_anchor and assignment[item.record_id] != item.group_id:
            raise AssertionError("old-evidence anchor moved groups")
    for stratum in ("available_at_update", "post_update"):
        natural_counts = Counter(
            item.group_id for item in layout if item.stratum == stratum
        )
        assigned_counts = Counter(
            assignment[item.record_id]
            for item in layout
            if item.stratum == stratum
        )
        if assigned_counts != natural_counts:
            raise AssertionError(f"group sizes changed in stratum {stratum}")
