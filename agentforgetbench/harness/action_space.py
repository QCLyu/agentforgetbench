"""Protocol v0.6 constrained forgetting action space."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.schema import (
    ForgetAction,
    ForgetExecution,
    ForgetProposal,
    Granularity,
    MemoryRecord,
)

RecordLabel = Literal["obsolete", "valid", "unlabeled"]
Labeler = Callable[[MemoryRecord], RecordLabel | str]


def stable_action_skill_id(record: MemoryRecord) -> str:
    """Return a deterministic primary skill identifier for audit consumers."""
    return record.action_skill_id or sorted(set(record.skill_ids))[0]


class ForgetActionSpace:
    """Project record proposals to complete action groups and execute once."""

    def __init__(
        self,
        store: MemoryStore,
        granularity: Granularity,
        *,
        version: int = 2,
        labeler: Labeler | None = None,
        action_cost: float = 0.0,
    ) -> None:
        if version not in (1, 2):
            raise ValueError("action_space_version must be 1 or 2")
        self.store = store
        self.granularity = granularity
        self.version = version
        self.labeler = labeler
        self.action_cost = float(action_cost)
        self.executions: list[ForgetExecution] = []

    def _groups(self) -> list[tuple[str, tuple[str, ...]]]:
        active = self.store.active()
        if self.version == 1 or self.granularity == Granularity.TOKEN:
            return [(r.record_id, (r.record_id,)) for r in active]

        grouped: dict[str, set[str]] = {}
        if self.granularity == Granularity.EPISODE:
            for rec in active:
                grouped.setdefault(rec.episode_id, set()).add(rec.record_id)
        else:
            for rec in active:
                group_id = stable_action_skill_id(rec)
                grouped.setdefault(group_id, set()).add(rec.record_id)

        return [
            (group_id, tuple(sorted(record_ids)))
            for group_id, record_ids in sorted(grouped.items())
        ]

    def project(self, proposal: ForgetProposal) -> list[ForgetAction]:
        proposed = set(proposal.proposed_record_ids)
        actions: list[ForgetAction] = []
        for group_id, record_ids in self._groups():
            hits = sorted(proposed.intersection(record_ids))
            if not hits:
                continue
            action_granularity = (
                Granularity.TOKEN if self.version == 1 else self.granularity
            )
            actions.append(
                ForgetAction(
                    action_id=f"{action_granularity.value}:{group_id}",
                    granularity=action_granularity,
                    group_id=group_id,
                    action_skill_id=(
                        group_id
                        if action_granularity == Granularity.SKILL
                        else None
                    ),
                    record_ids=list(record_ids),
                    proposed_record_ids=hits,
                )
            )
        return actions

    def execute(
        self,
        proposal: ForgetProposal,
        *,
        actions: list[ForgetAction] | None = None,
    ) -> ForgetExecution:
        selected = self.project(proposal) if actions is None else actions
        record_ids = sorted({rid for action in selected for rid in action.record_ids})
        forgotten = self.store._forget_atomic(record_ids)
        proposed = set(proposal.proposed_record_ids)
        collateral = sorted(set(forgotten) - proposed) if self.labeler else []
        obsolete_forgotten: list[str] = []
        valid_forgotten: list[str] = []
        unlabeled_forgotten: list[str] = []
        valid_collateral: list[str] = []
        unlabeled_collateral: list[str] = []
        if self.labeler:
            collateral_set = set(collateral)
            for rid in forgotten:
                rec = self.store.get(rid)
                if rec is None:
                    continue
                label = self.labeler(rec)
                if label == "obsolete":
                    obsolete_forgotten.append(rid)
                elif label == "valid":
                    valid_forgotten.append(rid)
                    if rid in collateral_set:
                        valid_collateral.append(rid)
                elif label == "unlabeled":
                    unlabeled_forgotten.append(rid)
                    if rid in collateral_set:
                        unlabeled_collateral.append(rid)
        execution = ForgetExecution(
            proposal=proposal,
            actions=selected,
            configured_action_cost=self.action_cost,
            forgotten_ids=forgotten,
            obsolete_forgotten_ids=obsolete_forgotten,
            valid_forgotten_ids=valid_forgotten,
            unlabeled_forgotten_ids=unlabeled_forgotten,
            collateral_ids=collateral,
            valid_collateral_ids=valid_collateral,
            unlabeled_collateral_ids=unlabeled_collateral,
        )
        self.executions.append(execution)
        return execution

    def execute_oracle(
        self,
        oracle: object,
        world: object,
        *,
        mode: str = "conservative",
        tau: float = 1.0,
        obsolete_benefit: float = 1.0,
        valid_cost: float = 1.0,
        unlabeled_cost: float = 1.0,
        action_cost: float = 0.0,
    ) -> ForgetExecution:
        if mode not in {"conservative", "eager", "utility"}:
            raise ValueError(f"unknown oracle_mode: {mode}")
        labels = {
            rec.record_id: oracle.label_record(rec, world)  # type: ignore[attr-defined]
            for rec in self.store.active()
        }
        proposal = ForgetProposal(
            proposed_record_ids=sorted(
                rid for rid, label in labels.items() if label == "obsolete"
            ),
            policy="oracle",
            reason=f"oracle_{mode}",
        )
        actions = self.project(proposal)
        selected: list[ForgetAction] = []
        for action in actions:
            counts = {"obsolete": 0, "valid": 0, "unlabeled": 0}
            for rid in action.record_ids:
                label = labels.get(rid, "unlabeled")
                counts[label if label in counts else "unlabeled"] += 1
            if mode == "eager":
                choose = counts["obsolete"] > 0
            elif mode == "utility":
                utility = (
                    obsolete_benefit * counts["obsolete"]
                    - valid_cost * counts["valid"]
                    - unlabeled_cost * counts["unlabeled"]
                    - action_cost
                )
                choose = utility > 0
            else:
                choose = (
                    counts["obsolete"] / max(1, len(action.record_ids)) >= tau
                )
            if choose:
                selected.append(action)
        execution = self.execute(proposal, actions=selected)
        # The oracle override is the configured utility cost for this proposal.
        execution.configured_action_cost = float(action_cost)
        return execution
