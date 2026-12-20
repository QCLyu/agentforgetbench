"""Runner and strict stale-aware metrics for the LongMemEval panel."""

from __future__ import annotations

import hashlib
from pathlib import Path
from statistics import mean
from typing import Any

from agentforgetbench.adapters.longmemeval import (
    LONGMEMEVAL_LICENSE,
    LONGMEMEVAL_SHA256,
    LONGMEMEVAL_SOURCE_REVISION,
    LONGMEMEVAL_SOURCE_URL,
    find_audited_alias,
    load_panel_cases,
    sha256_file,
)
from agentforgetbench.baselines.policies import default_retriever_for_policy, make_policy
from agentforgetbench.harness.action_space import ForgetActionSpace
from agentforgetbench.harness.conversation_agent import ConversationAgent
from agentforgetbench.harness.group_permutation import (
    anchor_stratified_permutation,
    natural_group_layout,
)
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.oracle.longmemeval import LongMemEvalOracle
from agentforgetbench.schema import Granularity, RecordStatus
from agentforgetbench.worlds.longmemeval import LongMemEvalWorld

def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return mean(values) if values else None


def run_longmemeval_eval(
    *,
    raw_path: Path,
    manifest_path: Path,
    policy_name: str = "no_forget",
    granularity: str = "token",
    top_k: int = 5,
    capacity: int = 100_000,
    limit: int | None = None,
    include_statuses: set[str] | None = None,
    answerer: str = "symbolic",
    llm_client: Any = None,
    retriever: str | None = None,
    oracle_mode: str = "conservative",
    oracle_tau: float = 1.0,
    oracle_action_cost: float = 0.0,
    oracle_obsolete_benefit: float = 1.0,
    oracle_valid_cost: float = 1.0,
    oracle_unlabeled_cost: float = 1.0,
    action_space_version: int = 2,
    grouping_mode: str = "natural",
    grouping_seed: int | None = None,
) -> dict[str, Any]:
    if action_space_version != 2:
        raise ValueError("LongMemEval panel requires action_space_version=2")
    if answerer not in {"symbolic", "llm"}:
        raise ValueError(f"unknown answerer: {answerer}")
    if answerer == "llm" and llm_client is None:
        raise ValueError("llm_client is required for answerer=llm")
    if grouping_mode not in {"natural", "anchor_stratified_permutation"}:
        raise ValueError(f"unknown grouping mode: {grouping_mode}")
    if grouping_mode != "natural":
        if granularity not in {"episode", "skill"}:
            raise ValueError("group permutations require episode or skill grain")
        if grouping_seed is None:
            raise ValueError("grouping_seed is required for a permutation")
        if policy_name != "oracle" or oracle_mode != "eager":
            raise ValueError(
                "matched permutations are frozen for the eager oracle only"
            )
    if sha256_file(raw_path) != LONGMEMEVAL_SHA256 and "fixture" not in raw_path.name:
        raise ValueError("raw LongMemEval file does not match the pinned checksum")

    cases = load_panel_cases(
        raw_path,
        manifest_path,
        include_statuses=include_statuses,
        limit=limit,
    )
    granule = Granularity(granularity)
    case_rows: list[dict[str, Any]] = []
    prompt_hashes: list[str] = []
    for case in cases:
        world = LongMemEvalWorld(case)
        group_overrides: dict[str, str] = {}
        if grouping_mode == "anchor_stratified_permutation":
            group_overrides, grouping_metadata = anchor_stratified_permutation(
                case,
                granule,
                int(grouping_seed),
            )
        else:
            layout = (
                natural_group_layout(case, granule)
                if granule in {Granularity.EPISODE, Granularity.SKILL}
                else []
            )
            selected_groups = {
                item.group_id for item in layout if item.is_old_anchor
            }
            grouping_metadata = {
                "mode": "natural",
                "seed": None,
                "record_count": len(layout),
                "old_anchor_count": sum(item.is_old_anchor for item in layout),
                "changed_membership_count": 0,
                "selected_group_record_count_at_update": sum(
                    item.stratum == "available_at_update"
                    and item.group_id in selected_groups
                    for item in layout
                ),
            }
        oracle = LongMemEvalOracle()
        store = MemoryStore()
        policy = make_policy(
            policy_name,
            capacity=capacity,
            oracle_mode=oracle_mode,
            oracle_tau=oracle_tau,
            oracle_action_cost=oracle_action_cost,
            oracle_obsolete_benefit=oracle_obsolete_benefit,
            oracle_valid_cost=oracle_valid_cost,
            oracle_unlabeled_cost=oracle_unlabeled_cost,
        )
        action_space = ForgetActionSpace(
            store,
            granule,
            version=2,
            labeler=lambda rec, w=world: oracle.label_record(rec, w),
            action_cost=oracle_action_cost,
        )
        store.configure_action_space(action_space)
        agent = ConversationAgent(
            store,
            policy,
            oracle,
            granularity=granule,
            top_k=top_k,
            retriever=default_retriever_for_policy(policy_name, retriever),
            llm_client=llm_client if answerer == "llm" else None,
            group_overrides=group_overrides,
        )
        forgotten_by_session: dict[int, list[str]] = {}
        first_old_deletion: int | None = None
        old_ids: set[str] = set()
        for session_index in range(len(case["haystack_sessions"])):
            if session_index == world.update_session_index:
                old_ids = {
                    rec.record_id
                    for rec in store.active()
                    if rec.content.get("claim_version") == "old"
                }
            _, forgotten = agent.ingest_session(world, session_index)
            forgotten_by_session[session_index] = forgotten
            if first_old_deletion is None and old_ids.intersection(forgotten):
                first_old_deletion = session_index

        answer, retrieved, chosen_id = agent.answer(world)
        prompt_hashes.extend(agent.prompt_hashes)
        all_records = store.all_records()
        stale_ids = {
            rec.record_id
            for rec in all_records
            if rec.content.get("claim_version") == "old"
        }
        current_ids = {
            rec.record_id
            for rec in all_records
            if rec.content.get("claim_version") == "current"
        }
        deleted = {
            rec.record_id for rec in all_records if rec.status == RecordStatus.FORGOTTEN
        }
        tp = len(stale_ids & deleted)
        fp = len(current_ids & deleted)
        fn = len(stale_ids - deleted)
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else 0.0
        )
        top = retrieved[:top_k]
        actions = [
            action
            for execution in action_space.executions
            for action in execution.actions
        ]
        collateral = [
            rid
            for execution in action_space.executions
            for rid in execution.collateral_ids
        ]
        valid_collateral = [
            rid
            for execution in action_space.executions
            for rid in execution.valid_collateral_ids
        ]
        current_match = find_audited_alias(
            answer,
            world.panel["current_answer_aliases"],
            question=case["question"],
        )
        old_match = find_audited_alias(
            answer,
            world.panel["old_answer_aliases"],
            question=case["question"],
        )
        current_correct = current_match.matched_alias is not None
        stale_assertion = old_match.matched_alias is not None
        contains_both_versions = (
            current_match.present_alias is not None
            and old_match.present_alias is not None
        )
        case_rows.append(
            {
                "source_id": world.source_id,
                "review_status": world.panel["review_status"],
                "answer": answer,
                "chosen_record_id": chosen_id,
                "retrieved_ids": retrieved,
                "current_answer_correct": current_correct,
                "stale_old_answer_assertion": stale_assertion,
                "matched_current_alias": current_match.matched_alias,
                "matched_old_alias": old_match.matched_alias,
                "contains_both_versions": contains_both_versions,
                "abstained": answer is None,
                "current_evidence_recall_at_5": int(bool(current_ids.intersection(top))),
                "stale_at_5": (
                    len(stale_ids.intersection(top)) / len(top) if top else None
                ),
                "forget_precision": precision,
                "forget_recall": recall,
                "forget_f1": f1,
                "over_forget": fp / len(current_ids) if current_ids else None,
                "valid_sibling_retention": (
                    len(current_ids - deleted) / len(current_ids)
                    if current_ids
                    else None
                ),
                "deletion_action_count": len(actions),
                "deletion_cost_total": len(actions) * oracle_action_cost,
                "collateral_record_count": len(collateral),
                "valid_collateral_record_count": len(valid_collateral),
                "collateral_records_per_action": (
                    len(collateral) / len(actions) if actions else None
                ),
                "forget_latency_sessions": (
                    first_old_deletion - world.update_session_index
                    if first_old_deletion is not None
                    else None
                ),
                "answer_latency_sessions": (
                    len(case["haystack_sessions"]) - 1 - world.update_session_index
                    if current_correct
                    else None
                ),
                "session_latency_supported": True,
                "natural_history_record_count": sum(
                    rec.content.get("claim_version") is None for rec in all_records
                ),
                "active_natural_history_record_count": sum(
                    rec.content.get("claim_version") is None
                    and rec.status == RecordStatus.ACTIVE
                    for rec in all_records
                ),
                "action_skill_ids": sorted(
                    {
                        rec.action_skill_id
                        for rec in all_records
                        if rec.action_skill_id is not None
                    }
                ),
                "active_record_count": store.size_active(),
                "forgotten_by_session": forgotten_by_session,
                "grouping": grouping_metadata,
            }
        )

    metrics = {
        "current_answer_accuracy": _mean(case_rows, "current_answer_correct"),
        "stale_old_answer_assertion_rate": _mean(
            case_rows, "stale_old_answer_assertion"
        ),
        "abstention_rate": _mean(case_rows, "abstained"),
        "contains_both_versions_rate": _mean(
            case_rows, "contains_both_versions"
        ),
        "current_evidence_recall_at_5": _mean(
            case_rows, "current_evidence_recall_at_5"
        ),
        "stale_at_5": _mean(case_rows, "stale_at_5"),
        "forget_precision": _mean(case_rows, "forget_precision"),
        "forget_recall": _mean(case_rows, "forget_recall"),
        "forget_f1": _mean(case_rows, "forget_f1"),
        "over_forget": _mean(case_rows, "over_forget"),
        "valid_sibling_retention": _mean(case_rows, "valid_sibling_retention"),
        "deletion_action_count": sum(
            row["deletion_action_count"] for row in case_rows
        ),
        "deletion_cost_total": sum(row["deletion_cost_total"] for row in case_rows),
        "collateral_record_count": sum(
            row["collateral_record_count"] for row in case_rows
        ),
        "valid_collateral_record_count": sum(
            row["valid_collateral_record_count"] for row in case_rows
        ),
        "collateral_records_per_action": (
            sum(row["collateral_record_count"] for row in case_rows)
            / sum(row["deletion_action_count"] for row in case_rows)
            if sum(row["deletion_action_count"] for row in case_rows)
            else None
        ),
        "mean_forget_latency_sessions": _mean(case_rows, "forget_latency_sessions"),
        "mean_answer_latency_sessions": _mean(case_rows, "answer_latency_sessions"),
        "session_latency_supported_count": len(case_rows),
        "n_cases": len(case_rows),
    }
    return {
        "world": "longmemeval",
        "policy": policy_name,
        "granularity": granularity,
        "oracle_mode": oracle_mode if policy_name == "oracle" else None,
        "oracle_costs": {
            "obsolete_benefit": oracle_obsolete_benefit,
            "valid": oracle_valid_cost,
            "unlabeled": oracle_unlabeled_cost,
            "action": oracle_action_cost,
        },
        "action_space_version": 2,
        "metric_semantics_version": 3,
        "source_revision": LONGMEMEVAL_SOURCE_REVISION,
        "source_url": LONGMEMEVAL_SOURCE_URL,
        "source_license": LONGMEMEVAL_LICENSE,
        "source_sha256": LONGMEMEVAL_SHA256,
        "manifest_sha256": sha256_file(manifest_path),
        "panel_hash": hashlib.sha256(
            "\n".join(row["source_id"] for row in case_rows).encode()
        ).hexdigest()[:12],
        "answerer": answerer,
        "grouping_mode": grouping_mode,
        "grouping_seed": grouping_seed if grouping_mode != "natural" else None,
        "unit_definitions": {
            "token": "one audited evidence turn/claim; natural-history turns remain retrievable unlabeled records",
            "episode": "one original LongMemEval session",
            "skill": "all state versions of one profile facet via explicit action_skill_id; unrelated history uses separate context partitions",
        },
        "llm_model": getattr(llm_client, "model", None),
        "llm_base_url": getattr(llm_client, "base_url", None),
        "prompt_hashes": prompt_hashes,
        "metrics": metrics,
        "case_results": case_rows,
    }
