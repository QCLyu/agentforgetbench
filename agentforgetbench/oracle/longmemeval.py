"""Strict record oracle for LongMemEval update cases."""

from __future__ import annotations

from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.schema import Granularity, MemoryRecord
from agentforgetbench.worlds.longmemeval import LongMemEvalWorld


class LongMemEvalOracle:
    def label_record(self, rec: MemoryRecord, world: LongMemEvalWorld) -> str:
        return world.label_record(rec)

    def obsolete_record_ids(
        self, store: MemoryStore, world: LongMemEvalWorld
    ) -> set[str]:
        return {
            rec.record_id
            for rec in store.active()
            if self.label_record(rec, world) == "obsolete"
        }

    def valid_record_ids(
        self, store: MemoryStore, world: LongMemEvalWorld
    ) -> set[str]:
        return {
            rec.record_id
            for rec in store.active()
            if self.label_record(rec, world) == "valid"
        }

    def obsolete_ids(
        self, granularity: Granularity, store: MemoryStore, world: LongMemEvalWorld
    ) -> set[str]:
        obsolete = self.obsolete_record_ids(store, world)
        if granularity == Granularity.TOKEN:
            return obsolete
        if granularity == Granularity.EPISODE:
            return {
                rec.episode_id
                for rec in store.active()
                if rec.record_id in obsolete
            }
        return {
            rec.action_skill_id
            for rec in store.active()
            if rec.record_id in obsolete and rec.action_skill_id is not None
        }

    def expand_to_record_ids(
        self, granularity: Granularity, ids: set[str], store: MemoryStore
    ) -> list[str]:
        if granularity == Granularity.TOKEN:
            return sorted(ids)
        if granularity == Granularity.EPISODE:
            return sorted(rec.record_id for rec in store.active() if rec.episode_id in ids)
        return sorted(
            rec.record_id
            for rec in store.active()
            if rec.action_skill_id in ids
        )

    def forget(
        self, granularity: Granularity, store: MemoryStore, world: LongMemEvalWorld
    ) -> list[str]:
        return store.forget(
            self.expand_to_record_ids(
                granularity, self.obsolete_ids(granularity, store, world), store
            )
        )
