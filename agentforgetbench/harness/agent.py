"""Simple retrieve-then-answer agent with pluggable forgetting policy."""

from __future__ import annotations

from collections import defaultdict
import hashlib

from agentforgetbench.baselines.policies import ForgettingPolicy
from agentforgetbench.harness.llm import LLMAnswerer
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.harness.retriever import BM25Retriever, make_retriever
from agentforgetbench.oracle.factual import FactualOracle
from agentforgetbench.schema import (
    Action,
    Granularity,
    MemoryRecord,
    Provenance,
    Query,
    RecordType,
)
from agentforgetbench.worlds.factual import FactualWorld, fact_text, skill_for_attribute
from agentforgetbench.worlds.implicit import implying_observation


class FactAgent:
    def __init__(
        self,
        store: MemoryStore,
        policy: ForgettingPolicy,
        oracle: FactualOracle,
        granularity: Granularity = Granularity.TOKEN,
        top_k: int = 5,
        relearn_delay: int = 1,
        answerer: LLMAnswerer | None = None,
        conflict_mode: str = "explicit",
        implicit_hard_extra: int | None = None,
        retriever: str | object = "bm25",
    ) -> None:
        """
        relearn_delay: write ground-truth feedback only after this many
        consecutive incorrect/missing answers on a (subject, attribute) key.
        1 = immediate feedback (default); higher = delayed relearn (hardening).

        conflict_mode:
          explicit — keyed fact write after relearn_delay failures
          implicit — Type-I soft observation at relearn_delay, then keyed
                     write after relearn_delay + implicit_hard_extra failures
        """
        self.store = store
        self.policy = policy
        self.oracle = oracle
        self.granularity = granularity
        self.top_k = top_k
        self.relearn_delay = max(1, relearn_delay)
        self.answerer = answerer
        self.conflict_mode = conflict_mode
        # Default: soft evidence arrives at K; hard keyed write at 2K.
        self.implicit_hard_extra = (
            self.relearn_delay if implicit_hard_extra is None else max(0, implicit_hard_extra)
        )
        self._fail_counts: dict[tuple[str, str], int] = defaultdict(int)
        self._soft_written: set[tuple[str, str]] = set()
        if isinstance(retriever, str):
            self.retriever = make_retriever(retriever)
        else:
            self.retriever = retriever or BM25Retriever()
        self.retriever_name = (
            retriever if isinstance(retriever, str) else type(self.retriever).__name__
        )

    def seed_from_world(self, world: FactualWorld) -> None:
        for (subj, attr), value in world.facts.items():
            self._write_fact(
                subject=subj,
                attribute=attr,
                value=value,
                t=0,
                episode_id=world.seed_episode_id(subj, attr),
                world_version=world.world_version,
                source="seed",
            )

    def _write_fact(
        self,
        subject: str,
        attribute: str,
        value,
        t: int,
        episode_id: str,
        world_version: int,
        source: str,
    ) -> tuple[MemoryRecord, list[str]]:
        rid = self.store.new_id()
        rec = MemoryRecord(
            record_id=rid,
            episode_id=episode_id,
            skill_ids=[skill_for_attribute(attribute)],
            type=RecordType.FACT,
            content={"subject": subject, "attribute": attribute, "value": value},
            embedding_text=fact_text(subject, attribute, value),
            t_created=t,
            t_last_use=t,
            t_last_success=-1,
            use_count=0,
            provenance=Provenance(source=source, world_version=world_version),
        )
        self.store.add(rec)
        revoked = self.policy.on_write_fact(
            self.store, subject, attribute, value, new_record_id=rid
        )
        return rec, revoked

    def _write_implying_observation(
        self,
        subject: str,
        attribute: str,
        value,
        t: int,
        episode_id: str,
        world_version: int,
    ) -> MemoryRecord:
        """Type-I soft evidence: implies new value without keyed fact restatement.

        Stored as OTHER so oracle leaves it unlabeled and TEPA does not revoke.
        """
        rid = self.store.new_id()
        # Stable across processes (do not use built-in hash() — PYTHONHASHSEED).
        digest = hashlib.md5(
            f"{subject}|{attribute}|{value}".encode(), usedforsecurity=False
        ).hexdigest()
        tmpl_idx = int(digest[:8], 16) % 5
        text = implying_observation(subject, attribute, value, template_idx=tmpl_idx)
        rec = MemoryRecord(
            record_id=rid,
            episode_id=episode_id,
            skill_ids=[skill_for_attribute(attribute)],
            type=RecordType.OTHER,
            content={
                "kind": "type_i_implication",
                "subject": subject,
                "implies_attribute": attribute,
                "implies_value": value,
            },
            embedding_text=text,
            t_created=t,
            t_last_use=t,
            t_last_success=-1,
            use_count=0,
            provenance=Provenance(source="implicit_observe", world_version=world_version),
        )
        self.store.add(rec)
        return rec

    def _invalidate_stale_soft(self, subject: str, attribute: str, truth) -> list[str]:
        """Drop soft evidence that implies an outdated value after re-drift.

        Returns the forgotten record ids (empty if none). The caller must log
        them (SPEC §10.1: every deletion is logged) and restart the fail counter
        for the new world value.
        """
        key = (subject, attribute)
        stale_ids = [
            r.record_id
            for r in self.store.active()
            if r.type == RecordType.OTHER
            and r.content.get("kind") == "type_i_implication"
            and r.content.get("subject") == subject
            and r.content.get("implies_attribute") == attribute
            and r.content.get("implies_value") != truth
        ]
        if not stale_ids:
            return []
        forgotten = self.store.propose_forget(
            stale_ids, policy="implicit_cleanup", reason="stale_soft_evidence"
        )
        self._soft_written.discard(key)
        return forgotten
    def _select_answer(
        self,
        retrieved: list[str],
        subject: str,
        attribute: str,
    ) -> tuple[object | None, str | None]:
        matches: list[tuple[object, str, int]] = []
        seen: set[str] = set()
        candidate_ids = list(retrieved)
        if self.policy.prefer_recent_answer:
            # LWW must see all in-memory values for this key, not only BM25 hits
            # (otherwise LWW ≈ no_forget when top-k holds a single match).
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
            if c.get("subject") == subject and c.get("attribute") == attribute:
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
        world: FactualWorld,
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

        q_text = f"What is the {query.attribute} of {query.subject}?"
        retrieved = self.retriever.retrieve(q_text, self.store, k=self.top_k)
        if self.answerer is not None:
            extra = []
            if self.policy.prefer_recent_answer:
                extra = [
                    r.record_id
                    for r in self.store.active()
                    if r.content.get("subject") == query.subject
                    and r.content.get("attribute") == query.attribute
                ]
            answer_value, chosen_id = self.answerer.decode_fact(
                retrieved,
                self.store,
                query.subject,
                query.attribute,
                prefer_recent=self.policy.prefer_recent_answer,
                extra_ids=extra,
            )
        else:
            answer_value, chosen_id = self._select_answer(
                retrieved, query.subject, query.attribute
            )

        truth = world.current_value(query.subject, query.attribute)
        correct = answer_value == truth and truth is not None
        if answer_value is None:
            stale_action = False
        elif truth is None:
            stale_action = True
        else:
            stale_action = answer_value != truth

        if chosen_id is not None:
            self.store.mark_used([chosen_id], t=t, success=correct)

        key = (query.subject, query.attribute)
        if correct:
            self._fail_counts[key] = 0
        elif truth is not None:
            if self.conflict_mode == "implicit":
                dropped = self._invalidate_stale_soft(
                    query.subject, query.attribute, truth
                )
                if dropped:
                    forgotten += dropped
                    self._fail_counts[key] = 0
            self._fail_counts[key] += 1
            fails = self._fail_counts[key]
            if self.conflict_mode == "implicit":
                # Soft Type-I evidence first (no TEPA revoke); keyed write later.
                if fails >= self.relearn_delay and key not in self._soft_written:
                    self._write_implying_observation(
                        subject=query.subject,
                        attribute=query.attribute,
                        value=truth,
                        t=t,
                        episode_id=query.episode_id,
                        world_version=world.world_version,
                    )
                    self._soft_written.add(key)
                hard_at = self.relearn_delay + self.implicit_hard_extra
                if fails >= hard_at:
                    _, revoked = self._write_fact(
                        subject=query.subject,
                        attribute=query.attribute,
                        value=truth,
                        t=t,
                        episode_id=query.episode_id,
                        world_version=world.world_version,
                        source="feedback",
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
                    self._soft_written.discard(key)
            elif fails >= self.relearn_delay:
                _, revoked = self._write_fact(
                    subject=query.subject,
                    attribute=query.attribute,
                    value=truth,
                    t=t,
                    episode_id=query.episode_id,
                    world_version=world.world_version,
                    source="feedback",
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
