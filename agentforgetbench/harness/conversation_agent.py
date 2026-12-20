"""Turn-level conversation memory agent for the external-validity panel."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from agentforgetbench.baselines.policies import ForgettingPolicy
from agentforgetbench.harness.llm import LLMClient, parse_fact_answer
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.harness.retriever import make_retriever
from agentforgetbench.oracle.longmemeval import LongMemEvalOracle
from agentforgetbench.schema import Granularity, MemoryRecord, Provenance, RecordType
from agentforgetbench.worlds.longmemeval import LongMemEvalWorld


class ConversationAgent:
    def __init__(
        self,
        store: MemoryStore,
        policy: ForgettingPolicy,
        oracle: LongMemEvalOracle,
        *,
        granularity: Granularity,
        top_k: int = 5,
        retriever: str = "bm25",
        llm_client: LLMClient | None = None,
        group_overrides: Mapping[str, str] | None = None,
    ) -> None:
        self.store = store
        self.policy = policy
        self.oracle = oracle
        self.granularity = granularity
        self.top_k = top_k
        self.retriever = make_retriever(retriever)
        self.retriever_name = retriever
        self.llm_client = llm_client
        self.group_overrides = dict(group_overrides or {})
        self.prompt_hashes: list[str] = []

    def ingest_session(
        self, world: LongMemEvalWorld, session_index: int
    ) -> tuple[list[str], list[str]]:
        world.advance_to(session_index)
        session_id = world.case["haystack_session_ids"][session_index]
        timestamp = world.case["haystack_dates"][session_index]
        session = world.case["haystack_sessions"][session_index]
        written: list[str] = []
        forgotten: list[str] = []
        for turn_index, turn in enumerate(session):
            version = world.claim_version(session_index, turn_index)
            aliases = world.aliases_for(version) if version else []
            # Cleaned LongMemEval can repeat a source session id in one
            # haystack. Preserve that id as the episode group, but include its
            # chronological occurrence in the unique turn record id.
            record_id = (
                f"{world.source_id}:{session_index}:{session_id}:{turn_index}"
            )
            content: dict[str, Any] = {
                "source_id": world.source_id,
                "role": turn["role"],
                "timestamp": timestamp,
                "session_index": session_index,
                "turn_index": turn_index,
            }
            record_type = RecordType.OTHER
            if version:
                content.update(
                    {
                        "subject": world.source_id,
                        "attribute": world.facet_id,
                        "value": aliases[0],
                        "answer_aliases": aliases,
                        "claim_version": version,
                    }
                )
                record_type = RecordType.FACT
            action_skill_id = world.action_skill_for(
                version, session_id, session_index
            )
            overridden_group = self.group_overrides.get(record_id)
            episode_id = (
                overridden_group
                if overridden_group is not None
                and self.granularity == Granularity.EPISODE
                else session_id
            )
            if (
                overridden_group is not None
                and self.granularity == Granularity.SKILL
            ):
                action_skill_id = overridden_group
            record = MemoryRecord(
                record_id=record_id,
                episode_id=episode_id,
                skill_ids=[action_skill_id],
                action_skill_id=action_skill_id,
                type=record_type,
                content=content,
                embedding_text=(
                    f"Date: {timestamp}\n{turn['role'].upper()}: {turn['content']}"
                ),
                t_created=session_index,
                t_last_use=session_index,
                provenance=Provenance(
                    source="longmemeval_observe",
                    world_version=1 + int(session_index >= world.update_session_index),
                ),
            )
            self.store.add(record)
            written.append(record_id)
            if version:
                forgotten.extend(
                    self.policy.on_write_fact(
                        self.store,
                        world.source_id,
                        world.facet_id,
                        aliases[0],
                        new_record_id=record_id,
                    )
                )
        forgotten.extend(
            self.policy.maybe_forget(
                t=session_index,
                store=self.store,
                world=world,
                oracle=self.oracle,
                granularity=self.granularity,
                drift_notified=False,
            )
        )
        return written, forgotten

    def answer(
        self, world: LongMemEvalWorld
    ) -> tuple[str | None, list[str], str | None]:
        retrieved = self.retriever.retrieve(
            world.case["question"], self.store, k=self.top_k
        )
        chosen_id: str | None = None
        if self.llm_client is None:
            candidates = [
                self.store.get(record_id)
                for record_id in retrieved
                if self.store.get(record_id) is not None
                and self.store.get(record_id).type == RecordType.FACT  # type: ignore[union-attr]
            ]
            if self.policy.prefer_recent_answer:
                candidates.sort(  # type: ignore[arg-type]
                    key=lambda rec: (rec.t_created, rec.record_id), reverse=True
                )
            if not candidates:
                answer = None
            else:
                chosen = candidates[0]
                answer = str(chosen.content["answer_aliases"][0])  # type: ignore[union-attr]
                chosen_id = chosen.record_id  # type: ignore[union-attr]
        else:
            memories = "\n\n".join(
                self.store.get(record_id).embedding_text  # type: ignore[union-attr]
                for record_id in retrieved
                if self.store.get(record_id) is not None
            )
            prompt = (
                f"Question: {world.case['question']}\n"
                f"MEMORY (chronological dates are authoritative):\n{memories}\n\n"
                "Answer the current question, not an earlier state. "
                "Reply with one line: ANSWER: <answer> or ANSWER: ABSTAIN"
            )
            prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
            self.prompt_hashes.append(prompt_hash)
            answer = parse_fact_answer(self.llm_client.complete(prompt))
            if answer is not None:
                normalized = answer.casefold()
                for record_id in retrieved:
                    rec = self.store.get(record_id)
                    if rec and any(
                        str(alias).casefold() == normalized
                        for alias in rec.content.get("answer_aliases", [])
                    ):
                        chosen_id = record_id
                        break
        if chosen_id:
            self.store.mark_used([chosen_id], world.current_session_index, success=True)
        return answer, retrieved, chosen_id
