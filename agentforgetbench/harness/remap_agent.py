"""Retrieve-then-answer agent for the language-map remap world."""

from __future__ import annotations

from collections import defaultdict

from agentforgetbench.baselines.policies import ForgettingPolicy
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.harness.retriever import BM25Retriever
from agentforgetbench.oracle.remap import RemapOracle
from agentforgetbench.schema import (
    Action,
    Granularity,
    MemoryRecord,
    Provenance,
    Query,
    RecordType,
)
from agentforgetbench.worlds.remap import RemapWorld, edge_text, skill_for_region


class RemapAgent:
    def __init__(
        self,
        store: MemoryStore,
        policy: ForgettingPolicy,
        oracle: RemapOracle,
        granularity: Granularity = Granularity.TOKEN,
        top_k: int = 5,
        relearn_delay: int = 1,
    ) -> None:
        self.store = store
        self.policy = policy
        self.oracle = oracle
        self.granularity = granularity
        self.top_k = top_k
        self.relearn_delay = max(1, relearn_delay)
        self._fail_counts: dict[tuple[str, str], int] = defaultdict(int)
        self.retriever = BM25Retriever()

    def seed_from_world(self, world: RemapWorld) -> None:
        for (frm, d), dest in world.edges.items():
            self._write_edge(
                from_room=frm,
                direction=d,
                to_room=dest,
                t=0,
                episode_id=world.seed_episode_id(frm, d),
                world_version=world.world_version,
                source="seed",
                region=world.region_of[frm],
            )

    def _write_edge(
        self,
        from_room: str,
        direction: str,
        to_room: str,
        t: int,
        episode_id: str,
        world_version: int,
        source: str,
        region: str,
    ) -> tuple[MemoryRecord, list[str]]:
        rid = self.store.new_id()
        rec = MemoryRecord(
            record_id=rid,
            episode_id=episode_id,
            skill_ids=[skill_for_region(region)],
            type=RecordType.FACT,
            content={
                "subject": from_room,
                "attribute": direction,
                "value": to_room,
                "from_room": from_room,
                "direction": direction,
                "to_room": to_room,
            },
            embedding_text=edge_text(from_room, direction, to_room),
            t_created=t,
            t_last_use=t,
            t_last_success=-1,
            use_count=0,
            provenance=Provenance(source=source, world_version=world_version),
        )
        self.store.add(rec)
        revoked = self.policy.on_write_fact(
            self.store, from_room, direction, to_room, new_record_id=rid
        )
        return rec, revoked

    def _select_answer(
        self,
        retrieved: list[str],
        from_room: str,
        direction: str,
    ) -> tuple[object | None, str | None]:
        matches: list[tuple[object, str, int]] = []
        seen: set[str] = set()
        candidate_ids = list(retrieved)
        if self.policy.prefer_recent_answer:
            for rec in self.store.active():
                if rec.record_id not in seen:
                    candidate_ids.append(rec.record_id)
        for rid in candidate_ids:
            if rid in seen:
                continue
            seen.add(rid)
            rec = self.store.get(rid)
            if rec is None:
                continue
            c = rec.content
            if c.get("subject") == from_room and c.get("attribute") == direction:
                matches.append((c.get("value"), rid, rec.t_created))
        if not matches:
            return None, None
        if self.policy.prefer_recent_answer:
            value, rid, _ = max(matches, key=lambda x: (x[2], x[1]))
            return value, rid
        value, rid, _ = matches[0]
        return value, rid

    def step(
        self,
        t: int,
        query: Query,
        world: RemapWorld,
        drift_notified: bool,
    ) -> tuple[Action, list[str], list[str], bool, bool]:
        forgotten = self.policy.maybe_forget(
            t=t,
            store=self.store,
            world=world,
            oracle=self.oracle,
            granularity=self.granularity,
            drift_notified=drift_notified,
        )

        frm = query.subject or ""
        d = query.attribute or ""
        q_text = query.task or f"From the {frm}, the {d} exit leads to which room?"
        retrieved = self.retriever.retrieve(q_text, self.store, k=self.top_k)
        answer_value, chosen_id = self._select_answer(retrieved, frm, d)

        truth = world.current_value(frm, d)
        correct = answer_value == truth and truth is not None
        if answer_value is None:
            stale_action = False
        elif truth is None:
            stale_action = True
        else:
            stale_action = answer_value != truth

        if chosen_id is not None:
            self.store.mark_used([chosen_id], t=t, success=correct)

        key = (frm, d)
        if correct:
            self._fail_counts[key] = 0
        elif truth is not None:
            self._fail_counts[key] += 1
            if self._fail_counts[key] >= self.relearn_delay:
                _, revoked = self._write_edge(
                    from_room=frm,
                    direction=d,
                    to_room=str(truth),
                    t=t,
                    episode_id=query.episode_id,
                    world_version=world.world_version,
                    source="feedback",
                    region=world.region_of[frm],
                )
                forgotten += revoked
                forgotten += self.policy.maybe_forget(
                    t=t,
                    store=self.store,
                    world=world,
                    oracle=self.oracle,
                    granularity=self.granularity,
                    drift_notified=drift_notified,
                )
                self._fail_counts[key] = 0

        return Action(value=answer_value), retrieved, forgotten, correct, stale_action
