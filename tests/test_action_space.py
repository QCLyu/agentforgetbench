"""Focused protocol v0.6 constrained-action tests."""

from __future__ import annotations

import pytest

from agentforgetbench.baselines.policies import (
    DualBufferPolicy,
    FIFOPolicy,
    Mem0LitePolicy,
    OraclePolicy,
    TEPAPolicy,
)
from agentforgetbench.harness.action_space import ForgetActionSpace
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.schema import (
    ForgetProposal,
    Granularity,
    MemoryRecord,
    Provenance,
    RecordType,
)


def _record(
    rid: str,
    *,
    episode: str = "ep",
    skills: list[str] | None = None,
    value: str | None = None,
    subject: str = "S",
    source: str = "feedback",
    success: int = -1,
) -> MemoryRecord:
    return MemoryRecord(
        record_id=rid,
        episode_id=episode,
        skill_ids=skills or ["skill_a"],
        type=RecordType.FACT,
        content={"subject": subject, "attribute": "a", "value": value or rid},
        embedding_text=rid,
        t_created=int(rid.removeprefix("r") or 0),
        t_last_use=0,
        t_last_success=success,
        provenance=Provenance(source=source, world_version=0),
    )


def _space(
    records: list[MemoryRecord],
    granularity: Granularity,
    labels: dict[str, str] | None = None,
) -> tuple[MemoryStore, ForgetActionSpace]:
    store = MemoryStore()
    for record in records:
        store.add(record)
    space = ForgetActionSpace(
        store,
        granularity,
        labeler=(lambda rec: labels[rec.record_id]) if labels else None,
    )
    store.configure_action_space(space)
    return store, space


def test_token_projection_is_identity():
    store, space = _space([_record("r1"), _record("r2")], Granularity.TOKEN)
    result = space.execute(ForgetProposal(
        proposed_record_ids=["r2"], policy="test", reason="identity"
    ))
    assert result.forgotten_ids == ["r2"]
    assert [r.record_id for r in store.active()] == ["r1"]


def test_policy_return_list_cannot_mutate_execution_snapshot():
    store, space = _space([_record("r1"), _record("r2")], Granularity.TOKEN)
    returned = store.propose_forget(["r1"], policy="test", reason="snapshot")
    returned += store.propose_forget(["r2"], policy="test", reason="later")
    assert returned == ["r1", "r2"]
    assert space.executions[0].forgotten_ids == ["r1"]
    assert space.executions[1].forgotten_ids == ["r2"]


@pytest.mark.parametrize(
    ("granularity", "records"),
    [
        (
            Granularity.EPISODE,
            [
                _record("r1", episode="ep1"),
                _record("r2", episode="ep1"),
                _record("r3", episode="ep2"),
            ],
        ),
        (
            Granularity.SKILL,
            [
                _record("r1", skills=["skill_a"]),
                _record("r2", skills=["skill_a"]),
                _record("r3", skills=["skill_b"]),
            ],
        ),
    ],
)
def test_projection_expands_complete_group_and_deduplicates(granularity, records):
    _, space = _space(records, granularity)
    proposal = ForgetProposal(
        proposed_record_ids=["r1", "r2"], policy="test", reason="coarse"
    )
    actions = space.project(proposal)
    assert len(actions) == 1
    assert actions[0].record_ids == ["r1", "r2"]


def test_skill_projection_uses_one_action_partition_for_multitag_records():
    records = [
        _record("r1", skills=["retrieval_shared", "skill_a"]),
        _record("r2", skills=["retrieval_shared", "skill_b"]),
    ]
    records[0].action_skill_id = "skill_a"
    records[1].action_skill_id = "skill_b"
    _, space = _space(records, Granularity.SKILL)
    actions = space.project(ForgetProposal(
        proposed_record_ids=["r1"], policy="test", reason="primary_skill"
    ))
    assert len(actions) == 1
    assert actions[0].group_id == "skill_a"
    assert actions[0].record_ids == ["r1"]


class _LabelOracle:
    def __init__(self, labels: dict[str, str]) -> None:
        self.labels = labels

    def label_record(self, record, world):
        return self.labels[record.record_id]


@pytest.mark.parametrize(
    ("mode", "kwargs", "expected"),
    [
        ("conservative", {"tau": 1.0}, []),
        ("eager", {}, ["r1", "r2", "r3"]),
        (
            "utility",
            {
                "obsolete_benefit": 4.0,
                "valid_cost": 1.0,
                "unlabeled_cost": 1.0,
                "action_cost": 1.0,
            },
            ["r1", "r2", "r3"],
        ),
        (
            "utility",
            {
                "obsolete_benefit": 2.0,
                "valid_cost": 1.0,
                "unlabeled_cost": 1.0,
                "action_cost": 1.0,
            },
            [],
        ),
    ],
)
def test_oracle_action_selection(mode, kwargs, expected):
    labels = {"r1": "obsolete", "r2": "valid", "r3": "unlabeled"}
    _, space = _space(
        [_record("r1"), _record("r2"), _record("r3")],
        Granularity.EPISODE,
        labels,
    )
    result = space.execute_oracle(_LabelOracle(labels), object(), mode=mode, **kwargs)
    assert result.forgotten_ids == expected


def test_execution_logs_labeled_collateral():
    labels = {"r1": "obsolete", "r2": "valid", "r3": "unlabeled"}
    _, space = _space(
        [_record("r1"), _record("r2"), _record("r3")],
        Granularity.EPISODE,
        labels,
    )
    result = space.execute(ForgetProposal(
        proposed_record_ids=["r1"], policy="test", reason="collateral"
    ))
    assert result.collateral_ids == ["r2", "r3"]
    assert result.valid_collateral_ids == ["r2"]
    assert result.unlabeled_collateral_ids == ["r3"]


@pytest.mark.parametrize("policy", [
    FIFOPolicy(capacity=2),
    DualBufferPolicy(capacity=2, working_frac=0.5),
])
def test_capacity_policies_use_coarse_actions(policy):
    store, _ = _space(
        [
            _record("r1", episode="old"),
            _record("r2", episode="old", source="seed"),
            _record("r3", episode="new"),
        ],
        Granularity.EPISODE,
    )
    forgotten = policy.maybe_forget(3, store, None, None, Granularity.EPISODE, False)
    assert set(forgotten) == {"r1", "r2"}


@pytest.mark.parametrize("policy", [TEPAPolicy(), Mem0LitePolicy(capacity=10)])
def test_upsert_policies_use_coarse_actions(policy):
    store, _ = _space(
        [
            _record("r1", episode="old", value="old"),
            _record("r2", episode="old", value="collateral", subject="X"),
            _record("r3", episode="new", value="new"),
        ],
        Granularity.EPISODE,
    )
    forgotten = policy.on_write_fact(store, "S", "a", "new", "r3")
    assert set(forgotten) == {"r1", "r2"}


def test_oracle_conservative_tau_one_matches_legacy_complete_set():
    labels = {"r1": "obsolete", "r2": "obsolete", "r3": "valid"}
    store, space = _space(
        [
            _record("r1", episode="old"),
            _record("r2", episode="old"),
            _record("r3", episode="current"),
        ],
        Granularity.EPISODE,
        labels,
    )
    policy = OraclePolicy(mode="conservative", tau=1.0)
    forgotten = policy.maybe_forget(
        1, store, object(), _LabelOracle(labels), Granularity.EPISODE, True
    )
    assert forgotten == ["r1", "r2"]
    assert len(space.executions) == 1
