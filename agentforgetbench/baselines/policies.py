"""Forgetting policy interface + P0 baselines (SPEC §8)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any

from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.schema import ForgetProposal, Granularity, RecordType


class ForgettingPolicy(ABC):
    name: str
    prefer_recent_answer: bool = False

    @abstractmethod
    def maybe_forget(
        self,
        t: int,
        store: MemoryStore,
        world: Any,
        oracle: Any,
        granularity: Granularity,
        drift_notified: bool,
    ) -> list[str]:
        """Return forgotten record_ids."""

    def on_write_fact(
        self,
        store: MemoryStore,
        subject: str,
        attribute: str,
        value: Any,
        new_record_id: str,
    ) -> list[str]:
        return []

    def on_write_api(
        self,
        store: MemoryStore,
        tool_name: str,
        version: int,
        new_record_id: str,
    ) -> list[str]:
        """Optional hook after writing an API schema/procedure."""
        return []


class NoForgetPolicy(ForgettingPolicy):
    name = "no_forget"

    def maybe_forget(
        self,
        t: int,
        store: MemoryStore,
        world: Any,
        oracle: Any,
        granularity: Granularity,
        drift_notified: bool,
    ) -> list[str]:
        return []


class FIFOPolicy(ForgettingPolicy):
    name = "fifo"

    def __init__(self, capacity: int = 256) -> None:
        self.capacity = capacity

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
        overflow = len(active) - self.capacity
        if overflow <= 0:
            return []
        oldest = sorted(active, key=lambda r: (r.t_created, r.record_id))[:overflow]
        return store.propose_forget(
            [r.record_id for r in oldest], policy=self.name, reason="capacity"
        )


class LWWPolicy(ForgettingPolicy):
    name = "lww"
    prefer_recent_answer = True

    def maybe_forget(
        self,
        t: int,
        store: MemoryStore,
        world: Any,
        oracle: Any,
        granularity: Granularity,
        drift_notified: bool,
    ) -> list[str]:
        return []


class TEPAPolicy(ForgettingPolicy):
    """Keyed revocation for facts and tool versions."""

    name = "tepa"

    def __init__(self, proposal_policy: str = "tepa") -> None:
        self.proposal_policy = proposal_policy

    def maybe_forget(
        self,
        t: int,
        store: MemoryStore,
        world: Any,
        oracle: Any,
        granularity: Granularity,
        drift_notified: bool,
    ) -> list[str]:
        forgotten = self._collapse_duplicate_fact_keys(store)
        forgotten += self._collapse_duplicate_tool_versions(store)
        return forgotten

    def on_write_fact(
        self,
        store: MemoryStore,
        subject: str,
        attribute: str,
        value: Any,
        new_record_id: str,
    ) -> list[str]:
        to_forget = [
            rec.record_id
            for rec in store.active()
            if rec.record_id != new_record_id
            and rec.type == RecordType.FACT
            and rec.content.get("subject") == subject
            and rec.content.get("attribute") == attribute
        ]
        return store.propose_forget(
            to_forget, policy=self.proposal_policy, reason="fact_upsert"
        )

    def on_write_api(
        self,
        store: MemoryStore,
        tool_name: str,
        version: int,
        new_record_id: str,
    ) -> list[str]:
        # Revoke other versions of the same tool family.
        to_forget = [
            rec.record_id
            for rec in store.active()
            if rec.record_id != new_record_id
            and rec.type in (RecordType.API_SCHEMA, RecordType.PROCEDURE)
            and rec.content.get("tool_name") == tool_name
            and int(rec.content.get("version", -1)) != version
        ]
        return store.propose_forget(
            to_forget, policy=self.proposal_policy, reason="api_upsert"
        )

    def _collapse_duplicate_fact_keys(self, store: MemoryStore) -> list[str]:
        by_key: dict[tuple[str, str], list] = defaultdict(list)
        for rec in store.active():
            if rec.type != RecordType.FACT:
                continue
            c = rec.content
            if "subject" not in c or "attribute" not in c:
                continue
            by_key[(c["subject"], c["attribute"])].append(rec)
        to_forget: list[str] = []
        for recs in by_key.values():
            if len(recs) <= 1:
                continue
            newest = max(recs, key=lambda r: (r.t_created, r.record_id))
            to_forget.extend(r.record_id for r in recs if r.record_id != newest.record_id)
        return store.propose_forget(
            to_forget, policy=self.proposal_policy, reason="duplicate_fact_cleanup"
        )

    def _collapse_duplicate_tool_versions(self, store: MemoryStore) -> list[str]:
        by_tool: dict[str, list] = defaultdict(list)
        for rec in store.active():
            if rec.type not in (RecordType.API_SCHEMA, RecordType.PROCEDURE):
                continue
            tool = rec.content.get("tool_name")
            if tool is None:
                continue
            by_tool[tool].append(rec)
        to_forget: list[str] = []
        for recs in by_tool.values():
            versions = {int(r.content.get("version", -1)) for r in recs}
            if len(versions) <= 1:
                continue
            newest_ver = max(versions)
            to_forget.extend(
                r.record_id
                for r in recs
                if int(r.content.get("version", -1)) != newest_ver
            )
        return store.propose_forget(
            to_forget, policy=self.proposal_policy, reason="tool_version_cleanup"
        )


class Mem0LitePolicy(ForgettingPolicy):
    """Mem0 / Letta-style stack stand-in (SPEC §8 P2).

    Combines:
      - keyed upsert on write (TEPA-like revoke of older same-key facts / tool vers)
      - prefer-recent answer selection
      - utility prune under capacity (recency + use + success)

    Pair with ``retriever=tfidf`` so the row is not BM25+key-match alone.
    Not a claim to reproduce Mem0 product quality — only that grain/oracle
    findings survive a different write–retrieve–forget family.
    """

    name = "mem0_lite"
    prefer_recent_answer = True

    def __init__(
        self,
        capacity: int = 256,
        alpha: float = 1.0,
        beta: float = 0.5,
        gamma: float = 1.0,
        proposal_policy: str = "mem0_lite",
    ) -> None:
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.proposal_policy = proposal_policy
        self._tepa = TEPAPolicy(proposal_policy=proposal_policy)

    def on_write_fact(
        self,
        store: MemoryStore,
        subject: str,
        attribute: str,
        value: Any,
        new_record_id: str,
    ) -> list[str]:
        return self._tepa.on_write_fact(store, subject, attribute, value, new_record_id)

    def on_write_api(
        self,
        store: MemoryStore,
        tool_name: str,
        version: int,
        new_record_id: str,
    ) -> list[str]:
        return self._tepa.on_write_api(store, tool_name, version, new_record_id)

    def _utility(self, rec, t_now: int) -> float:
        # Higher = keep. Recency in [0,1] via inverse age; success is binary boost.
        age = max(0, t_now - max(rec.t_last_use, rec.t_created))
        recency = 1.0 / (1.0 + age)
        freq = math.log1p(rec.use_count)
        success = 1.0 if rec.t_last_success >= 0 else 0.0
        return self.alpha * recency + self.beta * freq + self.gamma * success

    def maybe_forget(
        self,
        t: int,
        store: MemoryStore,
        world: Any,
        oracle: Any,
        granularity: Granularity,
        drift_notified: bool,
    ) -> list[str]:
        forgotten = self._tepa.maybe_forget(
            t, store, world, oracle, granularity, drift_notified
        )
        active = store.active()
        overflow = len(active) - self.capacity
        if overflow <= 0:
            return forgotten
        ranked = sorted(
            active,
            key=lambda r: (self._utility(r, t), r.t_created, r.record_id),
        )
        drop = [r.record_id for r in ranked[:overflow]]
        return forgotten + store.propose_forget(
            drop, policy=self.proposal_policy, reason="utility_capacity"
        )


class DualBufferPolicy(ForgettingPolicy):
    """FadeMem-inspired working vs durable split (SPEC §8 lit baseline).

    Working buffer: never-succeeded *and* not seed knowledge — evicted first (FIFO).
    Durable: seed records, or any record with ≥1 success — evicted last (LRU).

    Without protecting ``source=seed``, the entire seed set is ``t_last_success=-1``
    and dual_buffer collapses to FIFO (audit 2026-09-03).

    ``working_frac`` caps the working buffer *independently* of total capacity:
    the fast buffer fades even when the store as a whole is under budget, which
    is what makes this a decay baseline rather than plain FIFO. Draining working
    only under global pressure made the parameter algebraically dead (every
    setting produced ``working_sorted[:overflow]``) and left the policy
    byte-identical to no-forget whenever capacity did not bind.
    """

    name = "dual_buffer"

    def __init__(
        self,
        capacity: int = 256,
        working_frac: float = 0.5,
        proposal_policy: str = "dual_buffer",
    ) -> None:
        self.capacity = capacity
        self.working_frac = min(0.9, max(0.1, working_frac))
        self.proposal_policy = proposal_policy

    @staticmethod
    def _is_working(rec) -> bool:
        if rec.provenance.source == "seed":
            return False
        return rec.t_last_success < 0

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
        working = [r for r in active if self._is_working(r)]
        durable = [r for r in active if not self._is_working(r)]
        working_sorted = sorted(working, key=lambda r: (r.t_created, r.record_id))
        durable_sorted = sorted(durable, key=lambda r: (r.t_last_use, r.record_id))
        working_cap = max(1, int(self.capacity * self.working_frac))

        # Stage 1: the working buffer fades past its own cap (FIFO), regardless
        # of whether total capacity binds.
        faded = max(0, len(working_sorted) - working_cap)
        to_drop: list = list(working_sorted[:faded])

        # Stage 2: remaining global capacity pressure evicts the rest of working
        # (FIFO) before touching durable (LRU).
        overflow = len(active) - len(to_drop) - self.capacity
        if overflow > 0:
            rest_working = working_sorted[faded:]
            take = min(overflow, len(rest_working))
            to_drop.extend(rest_working[:take])
            overflow -= take
            if overflow > 0:
                to_drop.extend(durable_sorted[:overflow])
        if not to_drop:
            return []
        return store.propose_forget(
            [r.record_id for r in to_drop],
            policy=self.proposal_policy,
            reason="buffer_capacity",
        )


class OraclePolicy(ForgettingPolicy):
    name = "oracle"

    def __init__(
        self,
        mode: str = "conservative",
        tau: float = 1.0,
        obsolete_benefit: float = 1.0,
        valid_cost: float = 1.0,
        unlabeled_cost: float = 1.0,
        action_cost: float = 0.0,
    ) -> None:
        self.mode = mode
        self.tau = tau
        self.obsolete_benefit = obsolete_benefit
        self.valid_cost = valid_cost
        self.unlabeled_cost = unlabeled_cost
        self.action_cost = action_cost

    def maybe_forget(
        self,
        t: int,
        store: MemoryStore,
        world: Any,
        oracle: Any,
        granularity: Granularity,
        drift_notified: bool,
    ) -> list[str]:
        action_space = store.action_space
        if action_space is None:
            return oracle.forget(granularity, store, world)
        if action_space.version == 1:
            unit_ids = oracle.obsolete_ids(granularity, store, world)
            record_ids = oracle.expand_to_record_ids(granularity, unit_ids, store)
            return action_space.execute(
                ForgetProposal(
                    proposed_record_ids=record_ids,
                    policy=self.name,
                    reason="legacy_oracle",
                )
            ).forgotten_ids
        return list(action_space.execute_oracle(
            oracle,
            world,
            mode=self.mode,
            tau=self.tau,
            obsolete_benefit=self.obsolete_benefit,
            valid_cost=self.valid_cost,
            unlabeled_cost=self.unlabeled_cost,
            action_cost=self.action_cost,
        ).forgotten_ids)


POLICIES = {
    NoForgetPolicy.name: NoForgetPolicy,
    FIFOPolicy.name: FIFOPolicy,
    LWWPolicy.name: LWWPolicy,
    TEPAPolicy.name: TEPAPolicy,
    DualBufferPolicy.name: DualBufferPolicy,
    Mem0LitePolicy.name: Mem0LitePolicy,
    OraclePolicy.name: OraclePolicy,
}

_CUSTOM_POLICIES: dict[str, Any] = {}


def register_policy(name: str, factory: Any) -> None:
    """Register a custom ``ForgettingPolicy`` subclass or callable factory under ``name``."""
    if not name or not isinstance(name, str):
        raise ValueError("policy name must be a non-empty string")
    _CUSTOM_POLICIES[name] = factory


def load_custom_policy(spec: str) -> str:
    """Import ``module.path:ClassOrFactory`` and register it as a selectable policy.

    Returns the registered policy name.
    """
    import importlib
    import os
    import sys

    if ":" not in spec:
        raise ValueError(
            f"custom policy spec must have form 'module.path:ClassName', got {spec!r}"
        )
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    mod_name, attr_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, attr_name)
    name = getattr(obj, "name", None) or attr_name
    register_policy(str(name), obj)
    return str(name)


def list_policies() -> list[str]:
    """Return all built-in and registered custom policy names."""
    built_in = [
        "no_forget",
        "fifo",
        "lww",
        "tepa",
        "keyed_revoke",
        "dual_buffer",
        "durable_fifo",
        "mem0_lite",
        "utility_prune",
        "oracle",
    ]
    return built_in + [k for k in sorted(_CUSTOM_POLICIES) if k not in built_in]


def make_policy(
    name: str,
    capacity: int = 256,
    *,
    mem0_budget: int | None = None,
    working_frac: float = 0.5,
    oracle_mode: str = "conservative",
    oracle_tau: float = 1.0,
    oracle_obsolete_benefit: float = 1.0,
    oracle_valid_cost: float = 1.0,
    oracle_unlabeled_cost: float = 1.0,
    oracle_action_cost: float = 0.0,
) -> ForgettingPolicy:
    """Build a policy.

    ``mem0_budget`` is mem0_lite's own record budget, separate from the shared
    ``capacity``: paper-scale capacity is sized above the seed set so FIFO does
    not wipe it, which left mem0_lite's utility prune unable to ever fire and
    made the row identical to TEPA.
    """
    if name in _CUSTOM_POLICIES:
        factory = _CUSTOM_POLICIES[name]
        try:
            return factory(capacity=capacity)
        except TypeError:
            return factory()
    if name == "fifo":
        return FIFOPolicy(capacity=capacity)
    if name == "no_forget":
        return NoForgetPolicy()
    if name == "lww":
        return LWWPolicy()
    if name == "tepa":
        return TEPAPolicy()
    if name == "keyed_revoke":
        return TEPAPolicy(proposal_policy="keyed_revoke")
    if name in {"dual_buffer", "durable_fifo"}:
        return DualBufferPolicy(
            capacity=capacity, working_frac=working_frac, proposal_policy=name
        )
    if name in {"mem0_lite", "utility_prune"}:
        return Mem0LitePolicy(
            capacity=mem0_budget or capacity, proposal_policy=name
        )
    if name == "oracle":
        return OraclePolicy(
            mode=oracle_mode,
            tau=oracle_tau,
            obsolete_benefit=oracle_obsolete_benefit,
            valid_cost=oracle_valid_cost,
            unlabeled_cost=oracle_unlabeled_cost,
            action_cost=oracle_action_cost,
        )
    raise ValueError(f"unknown policy: {name}")


def default_retriever_for_policy(policy_name: str, retriever: str | None = None) -> str:
    """mem0_lite defaults to tfidf; otherwise BM25 unless config overrides."""
    if retriever:
        return retriever
    if policy_name in {"mem0_lite", "utility_prune"}:
        return "tfidf"
    return "bm25"
