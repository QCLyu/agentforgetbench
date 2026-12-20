"""Oracle labeling for factual drift (SPEC §5)."""

from __future__ import annotations

from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.schema import Granularity, MemoryRecord, RecordType
from agentforgetbench.worlds.factual import FactualWorld


class FactualOracle:
    def __init__(self, tau: float = 1.0) -> None:
        self.tau = tau

    def label_record(self, rec: MemoryRecord, world: FactualWorld) -> str:
        """Return 'obsolete' | 'valid' | 'unlabeled'."""
        if rec.type != RecordType.FACT:
            return "unlabeled"
        content = rec.content
        if not {"subject", "attribute", "value"} <= set(content):
            return "unlabeled"
        current = world.current_value(content["subject"], content["attribute"])
        if current is None or current != content["value"]:
            return "obsolete"
        return "valid"

    def obsolete_record_ids(self, store: MemoryStore, world: FactualWorld) -> set[str]:
        return {
            r.record_id
            for r in store.active()
            if self.label_record(r, world) == "obsolete"
        }

    def valid_record_ids(self, store: MemoryStore, world: FactualWorld) -> set[str]:
        return {
            r.record_id
            for r in store.active()
            if self.label_record(r, world) == "valid"
        }

    def obsolete_ids(
        self,
        g: Granularity,
        store: MemoryStore,
        world: FactualWorld,
    ) -> set[str]:
        obs_recs = self.obsolete_record_ids(store, world)
        if g == Granularity.TOKEN:
            return obs_recs
        if g == Granularity.EPISODE:
            by_ep: dict[str, list[MemoryRecord]] = {}
            for r in store.active():
                by_ep.setdefault(r.episode_id, []).append(r)
            out: set[str] = set()
            for ep, recs in by_ep.items():
                if recs and all(r.record_id in obs_recs for r in recs):
                    out.add(ep)
            return out
        if g == Granularity.SKILL:
            by_skill: dict[str, list[MemoryRecord]] = {}
            for r in store.active():
                for sid in r.skill_ids:
                    by_skill.setdefault(sid, []).append(r)
            out = set()
            for sid, recs in by_skill.items():
                if not recs:
                    continue
                n_obs = sum(1 for r in recs if r.record_id in obs_recs)
                if n_obs / len(recs) >= self.tau:
                    out.add(sid)
            return out
        raise ValueError(f"unknown granularity: {g}")

    def valid_ids(
        self,
        g: Granularity,
        store: MemoryStore,
        world: FactualWorld,
    ) -> set[str]:
        val_recs = self.valid_record_ids(store, world)
        if g == Granularity.TOKEN:
            return val_recs
        obs = self.obsolete_ids(g, store, world)
        if g == Granularity.EPISODE:
            return {r.episode_id for r in store.active() if r.episode_id not in obs}
        if g == Granularity.SKILL:
            return {
                sid
                for r in store.active()
                for sid in r.skill_ids
                if sid not in obs
            }
        raise ValueError(f"unknown granularity: {g}")

    def expand_to_record_ids(
        self,
        g: Granularity,
        ids: set[str],
        store: MemoryStore,
    ) -> list[str]:
        if g == Granularity.TOKEN:
            return sorted(ids)
        if g == Granularity.EPISODE:
            return sorted(r.record_id for r in store.active() if r.episode_id in ids)
        if g == Granularity.SKILL:
            return sorted(
                r.record_id
                for r in store.active()
                if any(s in ids for s in r.skill_ids)
            )
        raise ValueError(f"unknown granularity: {g}")

    def forget(
        self,
        g: Granularity,
        store: MemoryStore,
        world: FactualWorld,
    ) -> list[str]:
        ids = self.obsolete_ids(g, store, world)
        record_ids = self.expand_to_record_ids(g, ids, store)
        return store.forget(record_ids)
