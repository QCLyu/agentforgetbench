"""Oracle labeling for API drift (SPEC §5.3)."""

from __future__ import annotations

from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.schema import Granularity, MemoryRecord, RecordType
from agentforgetbench.worlds.api import ApiWorld


class ApiOracle:
    def __init__(self, tau: float = 1.0) -> None:
        self.tau = tau

    def label_record(self, rec: MemoryRecord, world: ApiWorld) -> str:
        if rec.type not in (RecordType.API_SCHEMA, RecordType.PROCEDURE):
            return "unlabeled"
        c = rec.content
        tool = c.get("tool_name")
        version = c.get("version")
        if tool is None or version is None:
            return "unlabeled"
        if world.is_current(tool, int(version)):
            return "valid"
        return "obsolete"

    def obsolete_record_ids(self, store: MemoryStore, world: ApiWorld) -> set[str]:
        return {
            r.record_id
            for r in store.active()
            if self.label_record(r, world) == "obsolete"
        }

    def valid_record_ids(self, store: MemoryStore, world: ApiWorld) -> set[str]:
        return {
            r.record_id
            for r in store.active()
            if self.label_record(r, world) == "valid"
        }

    def obsolete_ids(
        self,
        g: Granularity,
        store: MemoryStore,
        world: ApiWorld,
    ) -> set[str]:
        obs_recs = self.obsolete_record_ids(store, world)
        if g == Granularity.TOKEN:
            return obs_recs
        if g == Granularity.EPISODE:
            by_ep: dict[str, list[MemoryRecord]] = {}
            for r in store.active():
                by_ep.setdefault(r.episode_id, []).append(r)
            return {
                ep
                for ep, recs in by_ep.items()
                if recs and all(r.record_id in obs_recs for r in recs)
            }
        if g == Granularity.SKILL:
            # Skill obsolete when its (tool, version) is no longer current (SPEC §5.3).
            out: set[str] = set()
            for r in store.active():
                for sid in r.skill_ids:
                    if "_v" not in sid:
                        continue
                    tool, _, ver_s = sid.replace("skill_", "", 1).rpartition("_v")
                    try:
                        ver = int(ver_s)
                    except ValueError:
                        continue
                    if world.is_current(tool, ver):
                        continue
                    tagged = [x for x in store.active() if sid in x.skill_ids]
                    if not tagged:
                        out.add(sid)
                    else:
                        n_obs = sum(1 for x in tagged if x.record_id in obs_recs)
                        if n_obs / len(tagged) >= self.tau:
                            out.add(sid)
            return out
        raise ValueError(f"unknown granularity: {g}")

    def valid_ids(
        self,
        g: Granularity,
        store: MemoryStore,
        world: ApiWorld,
    ) -> set[str]:
        if g == Granularity.TOKEN:
            return self.valid_record_ids(store, world)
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
        world: ApiWorld,
    ) -> list[str]:
        ids = self.obsolete_ids(g, store, world)
        return store.forget(self.expand_to_record_ids(g, ids, store))
