"""Eval runner for factual world smoke tests."""

from __future__ import annotations

import json
import random
from collections import OrderedDict
from pathlib import Path
from typing import Any

from agentforgetbench.baselines.policies import default_retriever_for_policy, make_policy
from agentforgetbench.harness.agent import FactAgent
from agentforgetbench.harness.action_space import ForgetActionSpace, stable_action_skill_id
from agentforgetbench.harness.llm import make_answerer
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.metrics.core import DriftEventScore, summarize_run, compute_recovery_curve
from agentforgetbench.oracle.factual import FactualOracle
from agentforgetbench.oracle.observed import LabelCorruption, ObservedLabelOracle
from agentforgetbench.schema import ForgetExecution, Granularity, MemoryRecord, TimestepLog
from agentforgetbench.worlds.factual import FactualWorld, skill_for_attribute


def forget_horizon_for_delay(relearn_delay: int, base: int = 20) -> int:
    """Scale P/R horizon so delayed revoke can still count (SPEC §6.4 / §8.3)."""
    return max(base, int(relearn_delay) * 15)


def valid_siblings_for_drift(
    records: list[MemoryRecord],
    newly_obsolete_ids: set[str],
    valid_ids: set[str],
    granularity: Granularity,
    action_space_version: int,
) -> set[str]:
    """Valid records exposed to the coarse groups containing new obsolete IDs."""
    if action_space_version == 1 or granularity == Granularity.TOKEN:
        return set()

    def group(rec: MemoryRecord) -> str:
        if granularity == Granularity.EPISODE:
            return rec.episode_id
        return stable_action_skill_id(rec)

    selected_groups = {
        group(rec) for rec in records if rec.record_id in newly_obsolete_ids
    }
    return {
        rec.record_id
        for rec in records
        if rec.record_id in valid_ids and group(rec) in selected_groups
    }


def execution_log_fields(executions: list[ForgetExecution]) -> dict[str, Any]:
    """Flatten a per-step execution snapshot into stable audit fields."""
    actions = [action for execution in executions for action in execution.actions]
    return {
        "forget_executions": executions,
        "forget_action_count": len(actions),
        "forget_action_ids": [action.action_id for action in actions],
        "forget_action_groups": [action.group_id for action in actions],
        "proposed_forget_ids": sorted({
            rid
            for execution in executions
            for rid in execution.proposal.proposed_record_ids
        }),
        "obsolete_forgotten_ids": sorted({
            rid
            for execution in executions
            for rid in execution.obsolete_forgotten_ids
        }),
        "valid_forgotten_ids": sorted({
            rid
            for execution in executions
            for rid in execution.valid_forgotten_ids
        }),
        "unlabeled_forgotten_ids": sorted({
            rid
            for execution in executions
            for rid in execution.unlabeled_forgotten_ids
        }),
        "collateral_ids": sorted({
            rid for execution in executions for rid in execution.collateral_ids
        }),
        "valid_collateral_ids": sorted({
            rid for execution in executions for rid in execution.valid_collateral_ids
        }),
        "unlabeled_collateral_ids": sorted({
            rid
            for execution in executions
            for rid in execution.unlabeled_collateral_ids
        }),
        "configured_action_cost": (
            executions[-1].configured_action_cost if executions else 0.0
        ),
    }


def run_factual_eval(
    seed: int = 0,
    policy_name: str = "no_forget",
    granularity: str = "token",
    n_entities: int = 100,
    n_attributes: int = 5,
    T: int = 500,
    drift_rate: float = 0.05,
    scheduled_frac: float = 0.7,
    capacity: int = 256,
    top_k: int = 5,
    relearn_delay: int = 1,
    facts_per_episode: int = 1,
    conflict_mode: str = "explicit",
    rendering: str = "identifiers",
    implicit_hard_extra: int | None = None,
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
    label_corruption: dict[str, Any] | None = None,
) -> dict[str, Any]:
    world = FactualWorld(
        n_entities=n_entities,
        n_attributes=n_attributes,
        T=T,
        drift_rate=drift_rate,
        scheduled_frac=scheduled_frac,
        facts_per_episode=facts_per_episode,
        conflict_mode=conflict_mode,  # type: ignore[arg-type]
        rendering=rendering,  # type: ignore[arg-type]
        seed=seed,
    )
    world.setup()
    g = Granularity(granularity)
    truth_oracle = FactualOracle(tau=oracle_tau)
    corruption = LabelCorruption.from_mapping(label_corruption)
    observed_oracle = ObservedLabelOracle(
        truth_oracle, corruption=corruption, seed=seed
    )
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
        labeler=lambda rec: truth_oracle.label_record(rec, world),
        action_cost=oracle_action_cost,
    )
    store.configure_action_space(action_space)
    decoder = make_answerer(answerer, llm_client)
    hard_extra = relearn_delay if implicit_hard_extra is None else implicit_hard_extra
    ret_name = default_retriever_for_policy(policy_name, retriever)
    agent = FactAgent(
        store,
        policy,
        observed_oracle,
        granularity=g,
        top_k=top_k,
        relearn_delay=relearn_delay,
        answerer=decoder,
        conflict_mode=conflict_mode,
        implicit_hard_extra=hard_extra,
        retriever=ret_name,
    )
    agent.seed_from_world(world)

    logs: list[TimestepLog] = []
    obsolete_by_t: dict[int, set[str]] = {}
    forgotten_by_t: dict[int, list[str]] = {}
    drift_events: list[DriftEventScore] = []
    # Per-key remaining drift probes (FIFO). Always include +1 after the
    # last failure so a post-write probe can score non-stale (otherwise
    # adaptation latency is almost always censored under quota preemption,
    # and an implicit soft→hard run that uses +1 looks spuriously *faster*).
    probe_quota: OrderedDict[tuple[str, str], int] = OrderedDict()
    if conflict_mode == "implicit":
        probes_per_drift = relearn_delay + max(0, int(hard_extra)) + 1
    else:
        probes_per_drift = relearn_delay + 1

    # Coverage sanity: soft→hard needs more probes/hit than explicit.
    est_hits = sum(len(e.changes) for e in world.drifts.values())
    est_probes = est_hits * probes_per_drift
    coverage_ok = est_probes <= world.T

    # Probe demand can exceed T several times over at paper scale (r=0.01, K=3
    # ⇒ ~1920 probes over T=2000), which starves retention probes and biases
    # latency toward early events, since a new drift queues behind the backlog.
    # Admit a random sample of drifted keys instead, so probed events are a
    # uniform sample of all events and the rest of the stream stays organic.
    # Seeded from the world seed only: the decision must not depend on policy.
    probe_budget = max(1, int(probe_budget_frac * world.T))
    probe_accept = 1.0 if est_probes <= probe_budget else probe_budget / est_probes
    probe_rng = random.Random(f"forgetbench-probe|{seed}")
    probes_admitted = 0
    probes_declined = 0

    for t in range(1, world.T + 1):
        active_before = {r.record_id for r in store.active()}
        obs_before = truth_oracle.obsolete_record_ids(store, world)
        event = world.apply_drift(t)
        observed_oracle.set_timestep(t)
        drift_id = event.drift_id if event else None
        # Implicit: never ring the drift bell (policies must infer from evidence).
        if conflict_mode == "implicit":
            drift_notified = False
        else:
            drift_notified = bool(event and event.mode == "scheduled")

        newly_obs: set[str] = set()
        if event is not None:
            obs_after = truth_oracle.obsolete_record_ids(store, world)
            valid_after = truth_oracle.valid_record_ids(store, world)
            newly_obs = obs_after - obs_before
            drifted_keys = {(ch.subject, ch.attribute) for ch in event.changes}
            drift_events.append(
                DriftEventScore(
                    t_d=t,
                    newly_obsolete_ids=newly_obs,
                    valid_ids_at_td=valid_after,
                    active_before=active_before,
                    drifted_keys=drifted_keys,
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
                    # Unprobed drift: still scored for stale/forget P&R, just
                    # not eligible for adaptation latency (SPEC §6.3 skip).
                    probes_declined += 1
                    continue
                probes_admitted += 1
                # Add probes per drift; keep FIFO order (do not bump existing
                # keys to the end — avoids starvation).
                if key in probe_quota:
                    probe_quota[key] += probes_per_drift
                else:
                    probe_quota[key] = probes_per_drift

        query = world.queries[t - 1]
        # Pending drift probes preempt retention (SPEC §8.3): otherwise dense
        # paper-scale drift starves relearn_delay coverage.
        if probe_quota:
            query.is_retention_probe = False
            subj, attr = next(iter(probe_quota))
            probe_quota[(subj, attr)] -= 1
            if probe_quota[(subj, attr)] <= 0:
                del probe_quota[(subj, attr)]
            query.subject = subj
            query.attribute = attr
            query.skill_id = skill_for_attribute(attr)
        elif query.is_retention_probe:
            picked = world.pick_retention_key()
            if picked is not None:
                subj, attr = picked
                query.subject = subj
                query.attribute = attr
                query.skill_id = skill_for_attribute(attr)
            else:
                query.is_retention_probe = False

        # O_t is evaluated under W_t at *retrieval* time (SPEC §6.1). Snapshot
        # before the step: keyed revocation deletes records later in the same
        # step, which would otherwise erase them from Stale@k's numerator.
        obsolete_by_t[t] = truth_oracle.obsolete_record_ids(store, world)

        execution_start = len(action_space.executions)
        action, retrieved, forgotten, correct, stale_action = agent.step(
            t, query, world, drift_notified
        )
        step_executions = action_space.executions[execution_start:]
        forgotten_by_t[t] = list(forgotten)

        logs.append(
            TimestepLog(
                t=t,
                world_version=world.world_version,
                drift_id=drift_id,
                query_id=query.query_id,
                subject=query.subject,
                attribute=query.attribute,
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

    # Horizon must cover soft→hard path under implicit mode.
    effective_delay = relearn_delay
    if conflict_mode == "implicit":
        effective_delay = relearn_delay + max(0, int(hard_extra))
    horizon = forget_horizon_for_delay(effective_delay)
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
    metric_values = metrics.as_dict()
    if label_corruption is not None:
        obsolete_forgotten = sum(
            len(execution.obsolete_forgotten_ids)
            for execution in action_space.executions
        )
        valid_forgotten = sum(
            len(execution.valid_forgotten_ids)
            for execution in action_space.executions
        )
        unlabeled_forgotten = sum(
            len(execution.unlabeled_forgotten_ids)
            for execution in action_space.executions
        )
        labeled_forgotten = obsolete_forgotten + valid_forgotten
        metric_values.update(
            {
                "truth_obsolete_forgotten_count": obsolete_forgotten,
                "truth_valid_forgotten_count": valid_forgotten,
                "truth_unlabeled_forgotten_count": unlabeled_forgotten,
                "truth_labeled_forget_precision": (
                    obsolete_forgotten / labeled_forgotten
                    if labeled_forgotten
                    else None
                ),
            }
        )
    return {
        "seed": seed,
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
        "conflict_mode": conflict_mode,
        **({"rendering": rendering} if rendering != "identifiers" else {}),
        "world_config_hash": world.config_hash(),
        "drift_schedule_hash": world.drift_schedule_hash(),
        "capacity": capacity,
        "relearn_delay": relearn_delay,
        "implicit_hard_extra": hard_extra if conflict_mode == "implicit" else None,
        "forget_horizon": horizon,
        "latency_min_support": latency_min_support,
        "metrics": metric_values,
        "n_drift_events": len(drift_events),
        "probe_quota_remaining": sum(probe_quota.values()),
        "est_atom_hits": est_hits,
        "est_probe_demand": est_probes,
        "probe_coverage_ok": coverage_ok,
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
            {"label_corruption": corruption.as_dict()}
            if label_corruption is not None
            else {}
        ),
        **(
            {"timestep_logs": [log.model_dump(mode="json") for log in logs]}
            if action_space_version == 2
            else {}
        ),
    }


def run_smoke(
    seeds: list[int] | None = None,
    policies: list[str] | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    seeds = seeds or [0, 1, 2]
    policies = policies or ["no_forget", "fifo", "lww", "tepa", "oracle"]
    return [run_factual_eval(seed=s, policy_name=p, **kwargs) for s in seeds for p in policies]


def write_json_schemas(out_dir: Path) -> None:
    from agentforgetbench.schema import export_json_schemas

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, schema in export_json_schemas().items():
        path = out_dir / f"{name}.json"
        path.write_text(json.dumps(schema, indent=2) + "\n")
