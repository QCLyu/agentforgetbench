"""Re-export schema models."""

from agentforgetbench.schema.models import (
    Action,
    ApiChange,
    DriftEvent,
    EnvChange,
    FactChange,
    ForgetAction,
    ForgetExecution,
    ForgetProposal,
    Granularity,
    MemoryRecord,
    Provenance,
    Query,
    RecordStatus,
    RecordType,
    SkillSpec,
    TimestepLog,
)

__all__ = [
    "Action",
    "ApiChange",
    "DriftEvent",
    "EnvChange",
    "FactChange",
    "ForgetAction",
    "ForgetExecution",
    "ForgetProposal",
    "Granularity",
    "MemoryRecord",
    "Provenance",
    "Query",
    "RecordStatus",
    "RecordType",
    "SkillSpec",
    "TimestepLog",
]


def export_json_schemas() -> dict:
    return {
        "MemoryRecord": MemoryRecord.model_json_schema(),
        "ForgetProposal": ForgetProposal.model_json_schema(),
        "ForgetAction": ForgetAction.model_json_schema(),
        "ForgetExecution": ForgetExecution.model_json_schema(),
        "DriftEvent": DriftEvent.model_json_schema(),
        "SkillSpec": SkillSpec.model_json_schema(),
        "TimestepLog": TimestepLog.model_json_schema(),
        "ApiChange": ApiChange.model_json_schema(),
        "EnvChange": EnvChange.model_json_schema(),
    }
