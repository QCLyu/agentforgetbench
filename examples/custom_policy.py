#!/usr/bin/env python3
"""Minimal example: implement and benchmark a custom ForgettingPolicy.

Run directly:
    python examples/custom_policy.py

Or invoke via the unified CLI:
    agentforgetbench run synthetic --world factual \
        --custom-policy examples.custom_policy:RecencyCapPolicy \
        --policies no_forget,keyed_revoke,recency_cap \
        --granularities token,episode,skill --seeds 0,1
"""

from __future__ import annotations

from typing import Any

from agentforgetbench.baselines.policies import ForgettingPolicy, register_policy
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.harness.runner import run_factual_eval
from agentforgetbench.schema import ForgetProposal, Granularity, RecordType


class RecencyCapPolicy(ForgettingPolicy):
    """Example custom policy: keyed supersession on fact writes + recency eviction."""

    name = "recency_cap"

    def __init__(self, capacity: int = 128) -> None:
        self.capacity = capacity

    def on_write_fact(
        self,
        store: MemoryStore,
        subject: str,
        attribute: str,
        value: Any,
        new_record_id: str,
    ) -> list[str]:
        # Mark older records for the same (subject, attribute) as obsolete targets.
        targets = [
            rec.record_id
            for rec in store.active()
            if rec.record_id != new_record_id
            and rec.type == RecordType.FACT
            and rec.content.get("subject") == subject
            and rec.content.get("attribute") == attribute
            and rec.content.get("value") != value
        ]
        if not targets:
            return []
        return store.propose_forget(targets, policy=self.name, reason="recency_cap_supersede")

    def maybe_forget(
        self,
        t: int,
        store: MemoryStore,
        world: Any,
        oracle: Any,
        granularity: Granularity,
        drift_notified: bool,
    ) -> list[str]:
        active = store.active()
        if len(active) <= self.capacity:
            return []
        overflow = len(active) - self.capacity
        oldest = sorted(active, key=lambda r: (r.t_last_use, r.t_created, r.record_id))[:overflow]
        return store.propose_forget(
            [r.record_id for r in oldest],
            policy=self.name,
            reason="recency_cap_overflow",
        )


def main() -> int:
    register_policy(RecencyCapPolicy.name, RecencyCapPolicy)
    print(f"{'Policy':<16} {'Granularity':<12} {'StaleAct':>9} {'Stale@k':>8} {'OverFgt':>8} {'Retain':>8}")
    for g in ("token", "episode", "skill"):
        for pol in ("no_forget", "keyed_revoke", RecencyCapPolicy.name):
            row = run_factual_eval(
                seed=0,
                policy_name=pol,
                granularity=g,
                n_entities=24,
                n_attributes=3,
                T=160,
                drift_rate=0.05,
                facts_per_episode=3,
                action_space_version=2,
            )
            m = row["metrics"]
            print(
                f"{row['policy']:<16} {row['granularity']:<12} "
                f"{m['stale_action_rate']:>9.3f} {m['stale_at_k']:>8.3f} "
                f"{m['over_forget']:>8.3f} {m['retention']:>8.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
