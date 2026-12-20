"""Eval runner for API / tool drift world."""

from __future__ import annotations

import random
from collections import OrderedDict
from typing import Any

from agentforgetbench.baselines.policies import default_retriever_for_policy, make_policy
from agentforgetbench.harness.api_agent import ApiAgent
from agentforgetbench.harness.action_space import ForgetActionSpace
from agentforgetbench.harness.llm import make_answerer
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.harness.runner import (
    execution_log_fields,
    forget_horizon_for_delay,
    valid_siblings_for_drift,
)
from agentforgetbench.metrics.core import DriftEventScore, summarize_run, compute_recovery_curve
from agentforgetbench.oracle.api import ApiOracle
from agentforgetbench.schema import ApiChange, Granularity, TimestepLog
from agentforgetbench.worlds.api import ApiWorld, skill_for_tool


def run_api_eval(
    seed: int = 0,
    policy_name: str = "no_forget",
    granularity: str = "token",
    n_tools: int = 8,
    T: int = 500,
    drift_rate: float = 0.03,
    scheduled_frac: float = 0.7,
    capacity: int = 48,
    top_k: int = 5,
    relearn_delay: int = 1,
    n_protected: int = 2,
    tools_per_episode: int = 1,
    answerer: str = "symbolic",
    llm_client: Any = None,
    retriever: str | None = None,
    mem0_budget: int | None = None,
    working_frac: float = 0.5,
    probe_budget_frac: float = 0.5,
    action_space_version: int = 1,
    oracle_mode: str = "conservative",
    oracle_tau: float = 1.0,
    oracle_obsolete_benefit: float = 1.0,
    oracle_valid_cost: float = 1.0,
    oracle_unlabeled_cost: float = 1.0,
    oracle_action_cost: float = 0.0,
    latency_min_support: int | None = None,
) -> dict[str, Any]:
    world = ApiWorld(
        n_tools=n_tools,
        T=T,
        drift_rate=drift_rate,
        scheduled_frac=scheduled_frac,
        n_protected=n_protected,
        tools_per_episode=tools_per_episode,
        seed=seed,
    )
    world.setup()
    g = Granularity(granularity)
    oracle = ApiOracle(tau=oracle_tau)
    store = MemoryStore()
    policy = make_policy(
        policy_name,
        capacity=capacity,
        mem0_budget=mem0_budget,
        working_frac=working_frac,
        oracle_mode=oracle_mode,
        oracle_tau=oracle_tau,
        oracle_obsolete_benefit=oracle_obsolete_benefit,
        oracle_valid_cost=oracle_valid_cost,
        oracle_unlabeled_cost=oracle_unlabeled_cost,
        oracle_action_cost=oracle_action_cost,
    )
    action_space = ForgetActionSpace(
        store,
        g,
        version=action_space_version,
        labeler=lambda rec: oracle.label_record(rec, world),
        action_cost=oracle_action_cost,
    )
    store.configure_action_space(action_space)
    decoder = make_answerer(answerer, llm_client)
    ret_name = default_retriever_for_policy(policy_name, retriever)
    agent = ApiAgent(
        store,
        policy,
        oracle,
        granularity=g,
        top_k=top_k,
        relearn_delay=relearn_delay,
        answerer=decoder,
        retriever=ret_name,
    )
    agent.seed_from_world(world)

    logs: list[TimestepLog] = []
    obsolete_by_t: dict[int, set[str]] = {}
    forgotten_by_t: dict[int, list[str]] = {}
    drift_events: list[DriftEventScore] = []
    probe_quota: OrderedDict[tuple[str, str], int] = OrderedDict()
    probes_per_drift = relearn_delay + 1  # post-write probe (match factual SPEC §6.3 / §8.3)

    # Admit a random sample of drifted tools when probe demand exceeds the
    # budget; see the note in runner.py. Seeded from the world seed only, so the
    # admitted set is identical across policies.
    est_hits = sum(len(e.changes) for e in world.drifts.values())
    est_probes = est_hits * probes_per_drift
    probe_budget = max(1, int(probe_budget_frac * world.T))
    probe_accept = 1.0 if est_probes <= probe_budget else probe_budget / est_probes
    probe_rng = random.Random(f"forgetbench-probe|{seed}")
    probes_admitted = 0
    probes_declined = 0

    for t in range(1, world.T + 1):
        active_before = {r.record_id for r in store.active()}
        obs_before = oracle.obsolete_record_ids(store, world)
        event = world.apply_drift(t)
        drift_id = event.drift_id if event else None
        drift_notified = bool(event and event.mode == "scheduled")

        newly_obs: set[str] = set()
        if event is not None:
            obs_after = oracle.obsolete_record_ids(store, world)
            valid_after = oracle.valid_record_ids(store, world)
            newly_obs = obs_after - obs_before
            drifted_keys: set[tuple[str, str]] = set()
            kinds: set[str] = set()
            for ch in event.changes:
                assert isinstance(ch, ApiChange)
                kinds.add(ch.kind)
                # Additive: no obsolescence — exclude from latency/probe quota.
                if ch.kind == "api_additive":
                    continue
                drifted_keys.add((ch.tool_name, "family"))
            if drifted_keys:
                drift_events.append(
                    DriftEventScore(
                        t_d=t,
                        newly_obsolete_ids=newly_obs,
                        valid_ids_at_td=valid_after,
                        active_before=active_before,
                        drifted_keys=drifted_keys,
                        change_kinds=kinds,
                        valid_sibling_ids=valid_siblings_for_drift(
                            store.active(),
                            newly_obs,
                            valid_after,
                            g,
                            action_space_version,
                        ),
                    )
                )
                for key in sorted(drifted_keys):
                    if probe_rng.random() > probe_accept:
                        probes_declined += 1
                        continue
                    probes_admitted += 1
                    if key in probe_quota:
                        probe_quota[key] += probes_per_drift
                    else:
                        probe_quota[key] = probes_per_drift
            elif newly_obs or kinds:
                # Breaking with empty keys shouldn't happen; still record O(d).
                # Additive-only events land here (kinds set, no drifted_keys).
                drift_events.append(
                    DriftEventScore(
                        t_d=t,
                        newly_obsolete_ids=newly_obs,
                        valid_ids_at_td=valid_after,
                        active_before=active_before,
                        drifted_keys=set(),
                        change_kinds=kinds,
                        valid_sibling_ids=valid_siblings_for_drift(
                            store.active(),
                            newly_obs,
                            valid_after,
                            g,
                            action_space_version,
                        ),
                    )
                )

        query = world.queries[t - 1]
        # Pending drift probes preempt retention (same as factual runner).
        if probe_quota:
            query.is_retention_probe = False
            tool, ver_s = next(iter(probe_quota))
            probe_quota[(tool, ver_s)] -= 1
            if probe_quota[(tool, ver_s)] <= 0:
                del probe_quota[(tool, ver_s)]
            st = world.current_tool(tool)
            query.required_tool = tool
            query.required_version = st.version if st else None
            query.skill_id = skill_for_tool(tool, st.version if st else 1)
            query.task = f"Perform {tool} on input"
        elif query.is_retention_probe:
            tool = world.pick_retention_tool()
            if tool is None:
                query.is_retention_probe = False
                st = world.current_tool(query.required_tool or "search")
                query.required_version = st.version if st else None
            else:
                st = world.current_tool(tool)
                query.required_tool = tool
                query.required_version = st.version if st else None
                query.skill_id = skill_for_tool(tool, st.version if st else 1)
                query.task = f"Perform {tool} on input"
        else:
            st = world.current_tool(query.required_tool or "search")
            query.required_version = st.version if st else None
            if st:
                query.skill_id = skill_for_tool(st.tool_name, st.version)

        # O_t is evaluated under W_t at *retrieval* time (SPEC §6.1); see the
        # note in runner.py on why this must precede the step.
        obsolete_by_t[t] = oracle.obsolete_record_ids(store, world)

        execution_start = len(action_space.executions)
        action, retrieved, forgotten, correct, stale_action = agent.step(
            t, query, world, drift_notified
        )
        step_executions = action_space.executions[execution_start:]
        forgotten_by_t[t] = list(forgotten)

        # Encode tool family into subject/attribute for shared latency metrics.
        subj = query.required_tool
        attr = "family"

        logs.append(
            TimestepLog(
                t=t,
                world_version=world.world_version,
                drift_id=drift_id,
                query_id=query.query_id,
                subject=subj,
                attribute=attr,
                required_tool=query.required_tool,
                required_version=query.required_version,
                retrieved_ids=retrieved,
                action=action,
                correct=correct,
                stale_action=stale_action,
                is_retention_probe=query.is_retention_probe,
                forgotten_ids=forgotten,
                memory_size_active=store.size_active(),
                newly_obsolete_ids=sorted(newly_obs),
                **execution_log_fields(step_executions),
            )
        )

    horizon = forget_horizon_for_delay(relearn_delay)
    metrics = summarize_run(
        logs=logs,
        obsolete_by_t=obsolete_by_t,
        forgotten_by_t=forgotten_by_t,
        drift_events=drift_events,
        k=top_k,
        forget_horizon=horizon,
        latency_min_support=latency_min_support,
        action_space_version=action_space_version,
    )
    return {
        "seed": seed,
        "world": "api",
        "policy": policy_name,
        "granularity": granularity,
        "action_space_version": action_space_version,
        "oracle_mode": oracle_mode,
        "oracle_tau": oracle_tau,
        "oracle_costs": {
            "obsolete_benefit": oracle_obsolete_benefit,
            "valid": oracle_valid_cost,
            "unlabeled": oracle_unlabeled_cost,
            "action": oracle_action_cost,
        },
        "world_config_hash": world.config_hash(),
        "drift_schedule_hash": world.drift_schedule_hash(),
        "capacity": capacity,
        "relearn_delay": relearn_delay,
        "forget_horizon": horizon,
        "latency_min_support": latency_min_support,
        "metrics": metrics.as_dict(),
        "n_drift_events": len(drift_events),
        "probe_quota_remaining": sum(probe_quota.values()),
        "est_atom_hits": est_hits,
        "est_probe_demand": est_probes,
        "probe_budget_frac": probe_budget_frac,
        "probe_accept_rate": probe_accept,
        "probes_admitted": probes_admitted,
        "probes_declined": probes_declined,
        "mem0_budget": mem0_budget if policy_name == "mem0_lite" else None,
        "working_frac": working_frac if policy_name == "dual_buffer" else None,
        "recovery": compute_recovery_curve(logs, drift_events),
        "answerer": answerer,
        "llm_model": getattr(getattr(decoder, "client", None), "model", None),
        "retriever": getattr(agent, "retriever_name", ret_name),
        **(
            {"timestep_logs": [log.model_dump(mode="json") for log in logs]}
            if action_space_version == 2
            else {}
        ),
    }
