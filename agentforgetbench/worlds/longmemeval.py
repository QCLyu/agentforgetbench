"""Conversation world for audited LongMemEval knowledge updates."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from agentforgetbench.schema import MemoryRecord, RecordType


@dataclass
class LongMemEvalWorld:
    case: dict[str, Any]
    current_session_index: int = -1

    @property
    def panel(self) -> dict[str, Any]:
        return self.case["panel"]

    @property
    def source_id(self) -> str:
        return self.case["question_id"]

    @property
    def facet_id(self) -> str:
        return self.panel["profile_facet_id"]

    @property
    def update_session_index(self) -> int:
        return int(self.panel["update_location"]["session_index"])

    def advance_to(self, session_index: int) -> None:
        if session_index < self.current_session_index:
            raise ValueError("sessions must be ingested chronologically")
        self.current_session_index = session_index

    def claim_version(self, session_index: int, turn_index: int) -> str | None:
        evidence = self.panel["evidence_turns"]
        for index, turn in enumerate(evidence):
            if (
                turn["session_index"] == session_index
                and turn["turn_index"] == turn_index
            ):
                return "current" if index == len(evidence) - 1 else "old"
        return None

    def aliases_for(self, version: str) -> list[str]:
        key = (
            "current_evidence_aliases"
            if version == "current"
            else "old_answer_aliases"
        )
        return list(self.panel[key])

    def action_skill_for(
        self, version: str | None, session_id: str, session_index: int
    ) -> str:
        """Group only state-version evidence under the audited profile facet."""
        if version is not None:
            return self.facet_id
        payload = f"{self.source_id}|{session_index}|{session_id}"
        digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
        return f"history_context_{digest}"

    def label_record(self, record: MemoryRecord) -> str:
        if record.type != RecordType.FACT:
            return "unlabeled"
        version = record.content.get("claim_version")
        if version == "current":
            return "valid"
        if version == "old":
            return (
                "obsolete"
                if self.current_session_index >= self.update_session_index
                else "valid"
            )
        return "unlabeled"

    def config_hash(self) -> str:
        payload = {
            "source_id": self.source_id,
            "sessions": self.case["haystack_session_ids"],
            "facet": self.facet_id,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
