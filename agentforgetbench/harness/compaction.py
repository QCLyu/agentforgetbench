"""Harness-derived compaction: summaries replace spans of stored records.

Once a span is summarised, its records leave the addressable set. A deletion
proposal that names a compacted record can then be refused (the stale
assertion survives inside the summary), expanded to the whole summary (its
still-valid assertions become collateral), or, as an exploratory action outside
the delete-only executor, answered by rewriting the summary without it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.schema import MemoryRecord, Provenance, RecordStatus, RecordType

CompactionMode = Literal["refuse", "expand", "rewrite"]
SUMMARY_PREFIX = "summary-"


@dataclass(frozen=True)
class CompactionConfig:
    threshold: int
    span: int
    mode: CompactionMode = "refuse"
    max_assertions: int | None = None

    def __post_init__(self) -> None:
        if self.span <= 0 or self.threshold < 0:
            raise ValueError("compaction needs a positive span and non-negative threshold")
        if self.max_assertions is not None and self.max_assertions <= 0:
            raise ValueError("max_assertions must be positive when set")


def is_summary(record: MemoryRecord) -> bool:
    return record.record_id.startswith(SUMMARY_PREFIX)


class Compactor:
    """Extractive, deterministic compaction over one MemoryStore."""

    def __init__(
        self,
        store: MemoryStore,
        config: CompactionConfig,
        *,
        cluster_of: Callable[[MemoryRecord], str] | None = None,
    ) -> None:
        self.store = store
        self.config = config
        self.cluster_of = cluster_of
        self.members: dict[str, list[str]] = {}
        self.asserted: dict[str, list[str]] = {}
        self._count = 0

    def _raw_active(self) -> list[MemoryRecord]:
        return sorted(
            (r for r in self.store.active() if not is_summary(r)),
            key=lambda r: (r.t_created, r.record_id),
        )

    def _write_summary(self, member_ids: list[str], asserted_ids: list[str], step: int) -> str:
        self._count += 1
        digest = hashlib.sha256("\n".join(member_ids).encode()).hexdigest()[:12]
        summary_id = f"{SUMMARY_PREFIX}{self._count:04d}-{digest}"
        texts = [self.store.get(rid).embedding_text for rid in asserted_ids]  # type: ignore[union-attr]
        clusters = {
            self.cluster_of(self.store.get(rid))  # type: ignore[arg-type]
            for rid in member_ids
        } if self.cluster_of else set()
        cluster = clusters.pop() if len(clusters) == 1 else summary_id
        self.store.add(
            MemoryRecord(
                record_id=summary_id,
                episode_id=summary_id,
                skill_ids=[cluster],
                action_skill_id=cluster,
                type=RecordType.OTHER,
                content={"summary_of": member_ids, "asserted": asserted_ids},
                embedding_text="Summary of earlier memory: " + " ".join(texts),
                t_created=step,
                t_last_use=step,
                provenance=Provenance(
                    source="compaction", world_version=step, compacted_from=member_ids
                ),
            )
        )
        self.members[summary_id] = member_ids
        self.asserted[summary_id] = asserted_ids
        return summary_id

    def maybe_compact(self, step: int) -> list[str]:
        """Summarise the oldest spans until at most ``threshold`` raw records remain."""
        created: list[str] = []
        while True:
            raw = self._raw_active()
            if len(raw) <= self.config.threshold:
                return created
            span = [r.record_id for r in raw[: self.config.span]]
            keep = self.config.max_assertions
            asserted = span if keep is None else span[:keep]
            self.store.compact(span)
            created.append(self._write_summary(span, asserted, step))

    def active_summaries(self) -> list[str]:
        return [
            sid
            for sid in self.asserted
            if (rec := self.store.get(sid)) is not None and rec.status == RecordStatus.ACTIVE
        ]

    def summaries_asserting(self, record_id: str) -> list[str]:
        return [sid for sid in self.active_summaries() if record_id in self.asserted[sid]]

    def holds(self, record_id: str) -> bool:
        """True when the record's assertion is still available to the agent."""
        rec = self.store.get(record_id)
        if rec is not None and rec.status == RecordStatus.ACTIVE:
            return True
        return bool(self.summaries_asserting(record_id))

    def resolve(self, ids: list[str]) -> list[str]:
        """Map a record-level proposal onto what the executor can address."""
        if self.config.mode != "expand":
            return list(ids)
        resolved: list[str] = []
        for rid in ids:
            rec = self.store.get(rid)
            if rec is not None and rec.status == RecordStatus.COMPACTED:
                resolved.extend(self.summaries_asserting(rid))
            else:
                resolved.append(rid)
        return list(dict.fromkeys(resolved))

    def rewrite(self, ids: list[str], step: int) -> list[str]:
        """Replace each summary asserting a proposed record with one that omits it."""
        if self.config.mode != "rewrite":
            return []
        targets = set(ids)
        replaced: list[str] = []
        for sid in self.active_summaries():
            if targets.isdisjoint(self.asserted[sid]):
                continue
            remaining = [rid for rid in self.asserted[sid] if rid not in targets]
            self.store._forget_atomic([sid])
            replaced.append(sid)
            if remaining:
                self._write_summary(self.members[sid], remaining, step)
        return replaced
