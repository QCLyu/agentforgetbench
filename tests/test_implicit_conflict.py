"""Phase 1: Type-I implicit conflict mode on factual world."""

from __future__ import annotations

from agentforgetbench.harness.agent import FactAgent
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.harness.runner import run_factual_eval
from agentforgetbench.oracle.factual import FactualOracle
from agentforgetbench.schema import Granularity, Query, RecordType
from agentforgetbench.baselines.policies import NoForgetPolicy
from agentforgetbench.worlds.factual import FactualWorld, fact_text
from agentforgetbench.worlds.implicit import (
    IMPLICIT_TEMPLATES,
    implying_observation,
    is_canonical_fact_text,
)


def test_implying_templates_avoid_canonical_fact_text():
    for attr, tmpls in IMPLICIT_TEMPLATES.items():
        for i, _ in enumerate(tmpls):
            text = implying_observation("Entity_001", attr, "VAL", template_idx=i)
            assert not is_canonical_fact_text(text, "Entity_001", attr, "VAL")
            assert "Entity_001" in text
            assert "VAL" in text
            assert fact_text("Entity_001", attr, "VAL") not in text


def test_implicit_forces_surprise_but_keeps_key_schedule():
    """Same seed → same drifted keys/times; only mode forced to surprise."""
    ex = FactualWorld(
        n_entities=40, n_attributes=3, T=200, seed=7, conflict_mode="explicit"
    )
    im = FactualWorld(
        n_entities=40, n_attributes=3, T=200, seed=7, conflict_mode="implicit"
    )
    ex.setup()
    im.setup()
    assert sorted(ex.drifts.keys()) == sorted(im.drifts.keys())
    for t in ex.drifts:
        ek = sorted((c.subject, c.attribute) for c in ex.drifts[t].changes)
        ik = sorted((c.subject, c.attribute) for c in im.drifts[t].changes)
        assert ek == ik
        assert im.drifts[t].mode == "surprise"
    # At least one scheduled event exists under explicit (with default frac).
    assert any(e.mode == "scheduled" for e in ex.drifts.values())


def test_implicit_soft_write_is_other_not_keyed_fact():
    world = FactualWorld(
        n_entities=5, n_attributes=2, T=80, seed=0, conflict_mode="implicit"
    )
    world.setup()
    store = MemoryStore()
    agent = FactAgent(
        store,
        NoForgetPolicy(),
        FactualOracle(),
        granularity=Granularity.TOKEN,
        relearn_delay=1,
        conflict_mode="implicit",
        implicit_hard_extra=5,  # delay hard write
    )
    agent.seed_from_world(world)
    # Force one failure path on a known key.
    subj, attr = next(iter(world.facts))
    # Corrupt memory so answer is wrong.
    for r in list(store.active()):
        if r.content.get("subject") == subj and r.content.get("attribute") == attr:
            store.forget([r.record_id])
            break
    q = Query(
        query_id="q",
        episode_id="ep",
        skill_id=f"skill_fact_{attr}",
        subject=subj,
        attribute=attr,
    )
    agent.step(1, q, world, drift_notified=False)
    soft = [
        r
        for r in store.active()
        if r.type == RecordType.OTHER
        and r.content.get("kind") == "type_i_implication"
    ]
    assert soft, "expected soft Type-I observation after first failure"
    assert soft[0].content.get("implies_attribute") == attr
    # Soft write must not use canonical restatement.
    assert not is_canonical_fact_text(
        soft[0].embedding_text, subj, attr, soft[0].content["implies_value"]
    )
    # No keyed FACT with the true value yet (hard write deferred).
    truth = world.current_value(subj, attr)
    keyed = [
        r
        for r in store.active()
        if r.type == RecordType.FACT
        and r.content.get("subject") == subj
        and r.content.get("attribute") == attr
        and r.content.get("value") == truth
        and r.provenance.source == "feedback"
    ]
    assert not keyed


def test_implicit_oracle_clears_stale_tepa_lags():
    common = dict(
        seed=0,
        T=200,
        n_entities=40,
        n_attributes=3,
        drift_rate=0.08,
        relearn_delay=2,
        capacity=512,
        conflict_mode="implicit",
        implicit_hard_extra=2,
    )
    oc = run_factual_eval(policy_name="oracle", **common)
    tp = run_factual_eval(policy_name="tepa", **common)
    nf = run_factual_eval(policy_name="no_forget", **common)
    assert oc["metrics"]["stale_action_rate"] == 0.0
    # Soft evidence delays keyed revoke → TEPA should not match oracle on stale.
    assert tp["metrics"]["stale_action_rate"] > oc["metrics"]["stale_action_rate"]
    assert nf["metrics"]["stale_action_rate"] > 0.0


def test_implicit_paper_config_probe_coverage():
    """soft→hard must not oversubscribe T (audit fix)."""
    from pathlib import Path
    import json
    from agentforgetbench.worlds.factual import FactualWorld

    cfg = json.loads(
        Path("benchmarks/synthetic/factual_paper_implicit.json").read_text()
    )
    w = FactualWorld(
        n_entities=cfg["n_entities"],
        n_attributes=cfg["n_attributes"],
        T=cfg["T"],
        drift_rate=cfg["drift_rate"],
        conflict_mode="implicit",
        seed=0,
    )
    w.setup()
    hits = sum(len(e.changes) for e in w.drifts.values())
    per = cfg["relearn_delay"] + cfg["implicit_hard_extra"] + 1
    assert hits * per <= cfg["T"], (hits, per, hits * per, cfg["T"])


def test_soft_refreshes_after_redrift():
    world = FactualWorld(
        n_entities=8, n_attributes=2, T=120, seed=0, conflict_mode="implicit"
    )
    world.setup()
    store = MemoryStore()
    agent = FactAgent(
        store,
        NoForgetPolicy(),
        FactualOracle(),
        Granularity.TOKEN,
        relearn_delay=2,
        conflict_mode="implicit",
        implicit_hard_extra=20,
    )
    agent.seed_from_world(world)
    subj, attr = sorted(world.facts.keys())[0]
    for r in list(store.active()):
        if r.content.get("subject") == subj and r.content.get("attribute") == attr:
            store.forget([r.record_id])

    def ask(t: int) -> None:
        q = Query(
            query_id=f"q{t}",
            episode_id=f"e{t}",
            skill_id=f"skill_fact_{attr}",
            subject=subj,
            attribute=attr,
        )
        agent.step(t, q, world, False)

    ask(1)
    ask(2)
    soft = [
        r
        for r in store.active()
        if r.type == RecordType.OTHER and r.content.get("kind") == "type_i_implication"
    ]
    assert soft
    v1 = soft[0].content["implies_value"]
    from agentforgetbench.worlds.factual import VALUE_POOLS

    v2 = next(v for v in VALUE_POOLS[attr] if v != v1)
    world.facts[(subj, attr)] = v2
    world.world_version += 1
    ask(3)  # invalidates stale soft, restarts counter (fails=1)
    ask(4)  # fails=2 → new soft with v2
    soft2 = [
        r
        for r in store.active()
        if r.type == RecordType.OTHER
        and r.content.get("kind") == "type_i_implication"
        and r.content.get("implies_attribute") == attr
    ]
    assert soft2
    assert all(r.content["implies_value"] == v2 for r in soft2)
    assert not any(r.content["implies_value"] == v1 for r in soft2)


def test_template_idx_stable_across_hash_seed():
    """template choice must not depend on PYTHONHASHSEED."""
    import hashlib
    import inspect

    from agentforgetbench.harness.agent import FactAgent

    # Mirror agent digest logic
    def idx(subject, attribute, value):
        digest = hashlib.md5(
            f"{subject}|{attribute}|{value}".encode(), usedforsecurity=False
        ).hexdigest()
        return int(digest[:8], 16) % 5

    a = idx("Entity_001", "capital", "City_5")
    b = idx("Entity_001", "capital", "City_5")
    assert a == b
    src = inspect.getsource(FactAgent._write_implying_observation)
    assert "hashlib.md5" in src
    assert "hash((" not in src


def test_implicit_vs_explicit_tepa_stale_gap():
    """Delayed hard write should not make TEPA *better* than under explicit."""
    base = dict(
        seed=1,
        T=250,
        n_entities=50,
        n_attributes=3,
        drift_rate=0.08,
        relearn_delay=2,
        capacity=512,
    )
    ex = run_factual_eval(policy_name="tepa", conflict_mode="explicit", **base)
    im = run_factual_eval(
        policy_name="tepa",
        conflict_mode="implicit",
        implicit_hard_extra=2,
        **base,
    )
    assert im["metrics"]["stale_action_rate"] >= ex["metrics"]["stale_action_rate"] - 1e-9
    oc = run_factual_eval(
        policy_name="oracle",
        conflict_mode="implicit",
        implicit_hard_extra=2,
        **base,
    )
    assert oc["metrics"]["stale_action_rate"] == 0.0
    assert im["metrics"]["stale_action_rate"] > oc["metrics"]["stale_action_rate"]
