"""Deterministic corruption of labels exposed to a policy.

The wrapped oracle remains the source of truth for evaluation. This adapter is
only the policy-facing observation channel.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping

from agentforgetbench.schema import MemoryRecord


@dataclass(frozen=True)
class LabelCorruption:
    false_negative_rate: float = 0.0
    false_positive_rate: float = 0.0
    detection_delay_steps: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("false_negative_rate", self.false_negative_rate),
            ("false_positive_rate", self.false_positive_rate),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.detection_delay_steps < 0:
            raise ValueError("detection_delay_steps must be >= 0")

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any] | None
    ) -> "LabelCorruption":
        value = value or {}
        return cls(
            false_negative_rate=float(value.get("false_negative_rate", 0.0)),
            false_positive_rate=float(value.get("false_positive_rate", 0.0)),
            detection_delay_steps=int(value.get("detection_delay_steps", 0)),
        )

    def as_dict(self) -> dict[str, float | int]:
        return {
            "false_negative_rate": self.false_negative_rate,
            "false_positive_rate": self.false_positive_rate,
            "detection_delay_steps": self.detection_delay_steps,
        }


class ObservedLabelOracle:
    """Expose deterministically corrupted record labels from a truth oracle."""

    def __init__(
        self,
        truth_oracle: Any,
        *,
        corruption: LabelCorruption,
        seed: int,
    ) -> None:
        self.truth_oracle = truth_oracle
        self.corruption = corruption
        self.seed = int(seed)
        self.t = 0
        self._last_truth: dict[str, str] = {}
        self._obsolete_since: dict[str, int] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.truth_oracle, name)

    def set_timestep(self, t: int) -> None:
        self.t = int(t)

    def _draw(self, channel: str, record_id: str) -> float:
        payload = f"{self.seed}|{channel}|{record_id}".encode()
        value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        return value / 2**64

    def label_record(self, rec: MemoryRecord, world: Any) -> str:
        truth = str(self.truth_oracle.label_record(rec, world))
        previous = self._last_truth.get(rec.record_id)
        if truth == "obsolete":
            if previous != "obsolete":
                self._obsolete_since[rec.record_id] = self.t
        else:
            self._obsolete_since.pop(rec.record_id, None)
        self._last_truth[rec.record_id] = truth

        if truth == "unlabeled":
            return truth
        if truth == "obsolete":
            since = self._obsolete_since.get(rec.record_id, self.t)
            if self.t < since + self.corruption.detection_delay_steps:
                return "valid"
            if (
                self._draw("false_negative", rec.record_id)
                < self.corruption.false_negative_rate
            ):
                return "valid"
            return truth
        if (
            self._draw("false_positive", rec.record_id)
            < self.corruption.false_positive_rate
        ):
            return "obsolete"
        return truth
