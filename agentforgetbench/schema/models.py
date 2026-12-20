"""Pydantic models matching docs/SPEC.md §§3–4, §7.4, §10."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Union

from pydantic import BaseModel, Field, field_validator


class RecordType(str, Enum):
    FACT = "fact"
    API_SCHEMA = "api_schema"
    PROCEDURE = "procedure"
    PREFERENCE = "preference"
    OTHER = "other"


class RecordStatus(str, Enum):
    ACTIVE = "active"
    FORGOTTEN = "forgotten"
    COMPACTED = "compacted"


class Granularity(str, Enum):
    TOKEN = "token"
    EPISODE = "episode"
    SKILL = "skill"


class ForgetProposal(BaseModel):
    """Record-level deletion intent emitted by a policy."""

    proposed_record_ids: list[str] = Field(default_factory=list)
    policy: str
    reason: str


class ForgetAction(BaseModel):
    """One executable action-group after granularity projection."""

    action_id: str
    granularity: Granularity
    group_id: str
    action_skill_id: str | None = None
    record_ids: list[str]
    proposed_record_ids: list[str] = Field(default_factory=list)


class ForgetExecution(BaseModel):
    """Auditable result of atomically executing projected actions."""

    proposal: ForgetProposal
    actions: list[ForgetAction] = Field(default_factory=list)
    configured_action_cost: float = 0.0
    forgotten_ids: list[str] = Field(default_factory=list)
    obsolete_forgotten_ids: list[str] = Field(default_factory=list)
    valid_forgotten_ids: list[str] = Field(default_factory=list)
    unlabeled_forgotten_ids: list[str] = Field(default_factory=list)
    collateral_ids: list[str] = Field(default_factory=list)
    valid_collateral_ids: list[str] = Field(default_factory=list)
    unlabeled_collateral_ids: list[str] = Field(default_factory=list)


class Provenance(BaseModel):
    source: str = "observe"
    world_version: int
    compacted_from: list[str] | None = None


class MemoryRecord(BaseModel):
    record_id: str
    episode_id: str
    skill_ids: list[str] = Field(min_length=1)
    # One executable skill partition for coarse forget actions.  ``skill_ids``
    # may still contain overlapping retrieval/evaluation tags.
    action_skill_id: str | None = None
    type: RecordType
    content: dict[str, Any]
    embedding_text: str
    t_created: int
    t_last_use: int
    t_last_success: int = -1
    use_count: int = 0
    provenance: Provenance
    status: RecordStatus = RecordStatus.ACTIVE

    @field_validator("skill_ids")
    @classmethod
    def non_empty_skills(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("skill_ids must be non-empty")
        return v


class FactChange(BaseModel):
    change_id: str
    kind: Literal["fact_update", "fact_delete"]
    subject: str
    attribute: str
    old_value: Any | None = None
    new_value: Any | None = None


class ApiChange(BaseModel):
    change_id: str
    kind: Literal["api_breaking", "api_deprecated", "api_additive"]
    tool_name: str
    old_version: int
    new_version: int | None = None
    replacement: str | None = None
    param_rename: dict[str, str] = Field(default_factory=dict)
    removed_params: list[str] = Field(default_factory=list)
    added_params: dict[str, str] = Field(default_factory=dict)


class EnvChange(BaseModel):
    """Language-map remap: a named exit now leads somewhere else."""

    change_id: str
    kind: Literal["edge_reroute", "region_remap"]
    from_room: str
    direction: str
    old_to: str | None = None
    new_to: str | None = None
    region: str | None = None


ChangeEvent = Union[FactChange, ApiChange, EnvChange]


class DriftEvent(BaseModel):
    t: int
    drift_id: str
    drift_type: Literal["factual", "api", "environment"]
    mode: Literal["scheduled", "surprise"]
    changes: list[ChangeEvent]
    invalidation: Literal["partial", "full"] = "partial"


class SkillSpec(BaseModel):
    skill_id: str
    granule: str = "fact_domain"
    canonical_keys: list[dict[str, Any]] = Field(default_factory=list)
    subjects: list[str] = Field(default_factory=list)
    attributes: list[str] = Field(default_factory=list)
    tool_names: list[str] = Field(default_factory=list)


class Query(BaseModel):
    query_id: str
    episode_id: str
    skill_id: str
    is_retention_probe: bool = False
    # Factual fields
    subject: str | None = None
    attribute: str | None = None
    # API fields
    task: str | None = None
    required_tool: str | None = None
    required_version: int | None = None


class Action(BaseModel):
    type: Literal["answer", "tool_call"] = "answer"
    value: Any | None = None
    tool_name: str | None = None
    version: int | None = None
    params: dict[str, Any] | None = None


class TimestepLog(BaseModel):
    t: int
    world_version: int
    drift_id: str | None
    query_id: str
    subject: str | None = None
    attribute: str | None = None
    required_tool: str | None = None
    required_version: int | None = None
    retrieved_ids: list[str]
    action: Action
    correct: bool
    stale_action: bool
    is_retention_probe: bool
    forgotten_ids: list[str]
    memory_size_active: int
    newly_obsolete_ids: list[str] = Field(default_factory=list)
    forget_executions: list[ForgetExecution] = Field(default_factory=list)
    forget_action_count: int = 0
    forget_action_ids: list[str] = Field(default_factory=list)
    forget_action_groups: list[str] = Field(default_factory=list)
    proposed_forget_ids: list[str] = Field(default_factory=list)
    obsolete_forgotten_ids: list[str] = Field(default_factory=list)
    valid_forgotten_ids: list[str] = Field(default_factory=list)
    unlabeled_forgotten_ids: list[str] = Field(default_factory=list)
    collateral_ids: list[str] = Field(default_factory=list)
    valid_collateral_ids: list[str] = Field(default_factory=list)
    unlabeled_collateral_ids: list[str] = Field(default_factory=list)
    configured_action_cost: float = 0.0
