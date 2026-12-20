"""Stateful in-process evaluation for frozen Pokémon Showdown cases."""

from __future__ import annotations

from typing import Any

from agentforgetbench.baselines.policies import make_policy
from agentforgetbench.harness.action_space import ForgetActionSpace
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.schema import Granularity, MemoryRecord, Provenance, RecordType


def _record(
    *,
    record_id: str,
    episode_id: str,
    group_id: str,
    format_name: str,
    record_name: str,
    legality: str,
    t_created: int,
    source: str,
) -> MemoryRecord:
    return MemoryRecord(
        record_id=record_id,
        episode_id=episode_id,
        skill_ids=[group_id],
        action_skill_id=group_id,
        type=RecordType.FACT,
        content={
            "format_name": format_name,
            "record_name": record_name,
            "legality": legality,
        },
        embedding_text=f"{record_name} is {legality} in {format_name}.",
        t_created=t_created,
        t_last_use=t_created,
        provenance=Provenance(source=source, world_version=t_created),
    )


def _latest_per_key(records: list[MemoryRecord]) -> list[MemoryRecord]:
    latest: dict[tuple[str, str], MemoryRecord] = {}
    for record in records:
        key = (
            str(record.content["format_name"]),
            str(record.content["record_name"]),
        )
        current = latest.get(key)
        if current is None or (record.t_created, record.record_id) > (
            current.t_created,
            current.record_id,
        ):
            latest[key] = record
    return sorted(latest.values(), key=lambda row: (row.t_created, row.record_id))


def run_showdown_case(
    *,
    case_id: str,
    format_name: str,
    target_name: str,
    sibling_name: str,
    policy_name: str,
    grain: str,
    decoder_result: dict[str, Any],
    action_space_version: int = 2,
) -> dict[str, Any]:
    """Run one explicit update through MemoryStore and ForgetActionSpace."""
    policy = make_policy(policy_name)
    granularity = {
        "record": Granularity.TOKEN,
        "native_group": Granularity.SKILL,
    }[grain]
    group_id = f"showdown-format:{format_name}"
    old_episode = f"{case_id}:old-source"
    target_old_id = f"{case_id}:target:old"
    sibling_old_id = f"{case_id}:sibling:old"
    target_current_id = f"{case_id}:target:current"
    labels = {
        target_old_id: "obsolete",
        sibling_old_id: "valid",
        target_current_id: "valid",
    }

    store = MemoryStore()
    action_space = ForgetActionSpace(
        store,
        granularity,
        version=action_space_version,
        labeler=lambda record: labels.get(record.record_id, "unlabeled"),
    )
    store.configure_action_space(action_space)
    store.add(
        _record(
            record_id=target_old_id,
            episode_id=old_episode,
            group_id=group_id,
            format_name=format_name,
            record_name=target_name,
            legality="LEGAL",
            t_created=0,
            source="old_showdown_commit",
        )
    )
    store.add(
        _record(
            record_id=sibling_old_id,
            episode_id=old_episode,
            group_id=group_id,
            format_name=format_name,
            record_name=sibling_name,
            legality="LEGAL",
            t_created=0,
            source="old_showdown_commit",
        )
    )

    policy.maybe_forget(
        1,
        store,
        world=None,
        oracle=None,
        granularity=granularity,
        drift_notified=True,
    )
    if policy_name == "tepa":
        store.propose_forget(
            [target_old_id],
            policy=policy.name,
            reason="explicit_showdown_legality_update",
        )

    store.add(
        _record(
            record_id=target_current_id,
            episode_id=f"{case_id}:current-source",
            group_id=group_id,
            format_name=format_name,
            record_name=target_name,
            legality="ILLEGAL",
            t_created=1,
            source="current_showdown_commit",
        )
    )
    active = sorted(store.active(), key=lambda row: (row.t_created, row.record_id))
    retrieved = (
        _latest_per_key(active)
        if getattr(policy, "prefer_recent_answer", False)
        else active
    )
    execution = (
        action_space.executions[-1].model_dump(mode="json")
        if action_space.executions
        else None
    )
    return {
        "case_id": case_id,
        "policy": policy_name,
        "grain": grain,
        "target_answer": decoder_result["target_answer"],
        "sibling_answer": decoder_result["sibling_answer"],
        "target_correct": decoder_result["target_answer"] == "ILLEGAL",
        "sibling_correct": decoder_result["sibling_answer"] == "LEGAL",
        "obsolete_active_after": target_old_id
        in {record.record_id for record in active},
        "sibling_active_after": sibling_old_id
        in {record.record_id for record in active},
        "current_active_after": target_current_id
        in {record.record_id for record in active},
        "active_record_ids": [record.record_id for record in active],
        "retrieved_record_ids": [record.record_id for record in retrieved],
        "forget_execution": execution,
        "decoder_prompt_sha256": decoder_result["prompt_sha256"],
        "decoder_receipt_reused": True,
    }
