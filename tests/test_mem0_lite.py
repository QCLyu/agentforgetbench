"""Mem0-lite stack: TF–IDF retriever + keyed upsert + utility prune."""

from __future__ import annotations

from agentforgetbench.baselines.policies import Mem0LitePolicy, default_retriever_for_policy, make_policy
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.harness.retriever import TfidfCosineRetriever, make_retriever
from agentforgetbench.harness.runner import run_factual_eval
from agentforgetbench.schema import MemoryRecord, Provenance, RecordType


def test_default_retriever_mem0_is_tfidf():
    assert default_retriever_for_policy("mem0_lite") == "tfidf"
    assert default_retriever_for_policy("tepa") == "bm25"
    assert default_retriever_for_policy("tepa", "tfidf") == "tfidf"


def test_make_retriever_tfidf():
    r = make_retriever("tfidf")
    assert isinstance(r, TfidfCosineRetriever)


def test_mem0_upsert_on_write():
    store = MemoryStore()
    p = make_policy("mem0_lite", capacity=32)
    assert isinstance(p, Mem0LitePolicy)
    for i, val in enumerate(["A", "B"]):
        rid = f"r{i}"
        store.add(
            MemoryRecord(
                record_id=rid,
                episode_id="e0",
                skill_ids=["skill_x"],
                type=RecordType.FACT,
                content={"subject": "S", "attribute": "a", "value": val},
                embedding_text=f"The a of S is {val}.",
                t_created=i,
                t_last_use=i,
                t_last_success=-1,
                use_count=0,
                provenance=Provenance(source="feedback", world_version=i),
            )
        )
        forgotten = p.on_write_fact(store, "S", "a", val, new_record_id=rid)
        if i == 1:
            assert "r0" in forgotten
    active = [r for r in store.active() if r.content.get("subject") == "S"]
    assert len(active) == 1
    assert active[0].content["value"] == "B"


def test_tfidf_retrieves_overlapping_doc():
    store = MemoryStore()
    store.add(
        MemoryRecord(
            record_id="hit",
            episode_id="e0",
            skill_ids=["skill_color"],
            type=RecordType.FACT,
            content={"subject": "Entity_7", "attribute": "color", "value": "blue"},
            embedding_text="The color of Entity_7 is blue.",
            t_created=0,
            t_last_use=0,
            t_last_success=-1,
            use_count=0,
            provenance=Provenance(source="seed", world_version=0),
        )
    )
    store.add(
        MemoryRecord(
            record_id="miss",
            episode_id="e0",
            skill_ids=["skill_size"],
            type=RecordType.FACT,
            content={"subject": "Other", "attribute": "size", "value": "1"},
            embedding_text="The size of Other is 1.",
            t_created=0,
            t_last_use=0,
            t_last_success=-1,
            use_count=0,
            provenance=Provenance(source="seed", world_version=0),
        )
    )
    hits = TfidfCosineRetriever().retrieve("What is the color of Entity_7?", store, k=1)
    assert hits == ["hit"]


def test_mem0_smoke_oracle_clears_stale():
    row = run_factual_eval(
        seed=0,
        policy_name="mem0_lite",
        n_entities=20,
        n_attributes=3,
        T=80,
        drift_rate=0.05,
        capacity=48,
        relearn_delay=3,
        retriever="tfidf",
    )
    assert row["retriever"] == "tfidf"
    assert row["policy"] == "mem0_lite"
    # Under hard K, mem0_lite is evidence-driven like TEPA — not the oracle.
    # Smoke only checks the stack runs and records retriever.
    assert "stale_action_rate" in row["metrics"]

    ora = run_factual_eval(
        seed=0,
        policy_name="oracle",
        n_entities=20,
        n_attributes=3,
        T=80,
        drift_rate=0.05,
        capacity=48,
        relearn_delay=3,
        retriever="tfidf",
    )
    assert ora["metrics"]["stale_action_rate"] == 0.0
