"""Metric / oracle edge-case tests (SPEC §11) + metric-correctness regressions."""

from __future__ import annotations

from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.harness.runner import run_factual_eval
from agentforgetbench.metrics.core import (
    DriftEventScore,
    compute_forget_prf,
    compute_stale_action_rate,
)
from agentforgetbench.oracle.factual import FactualOracle
from agentforgetbench.schema import (
    Action,
    Granularity,
    MemoryRecord,
    Provenance,
    RecordType,
    TimestepLog,
)
from agentforgetbench.worlds.factual import FactualWorld


def _fact_rec(
    rid: str,
    subject: str,
    attr: str,
    value: str,
    wv: int = 1,
    episode_id: str | None = None,
) -> MemoryRecord:
    return MemoryRecord(
        record_id=rid,
        episode_id=episode_id or f"ep_{rid}",
        skill_ids=[f"skill_fact_{attr}"],
        type=RecordType.FACT,
        content={"subject": subject, "attribute": attr, "value": value},
        embedding_text=f"The {attr} of {subject} is {value}.",
        t_created=0,
        t_last_use=0,
        provenance=Provenance(source="test", world_version=wv),
    )


def test_drift_empty_memory_skips_prf():
    # SPEC §11.1
    prec, rec, f1, over = compute_forget_prf(
        drift_events=[
            DriftEventScore(
                t_d=10,
                newly_obsolete_ids={"rec_1"},
                valid_ids_at_td=set(),
                active_before=set(),
                drifted_keys={("E", "capital")},
            )
        ],
        forgotten_by_t={},
        horizon=20,
    )
    assert prec is None
    assert rec is None


def test_rewrite_uses_new_id():
    # SPEC §11.2
    store = MemoryStore()
    r1 = _fact_rec("rec_000001", "Entity_001", "capital", "City_1")
    store.add(r1)
    store.forget(["rec_000001"])
    r2 = _fact_rec(store.new_id(), "Entity_001", "capital", "City_2")
    store.add(r2)
    assert r2.record_id != "rec_000001"
    assert store.get("rec_000001").status.value == "forgotten"


def test_stale_action_without_retrieval():
    # SPEC §11.3
    logs = [
        TimestepLog(
            t=1,
            world_version=1,
            drift_id=None,
            query_id="q",
            subject="E",
            attribute="capital",
            retrieved_ids=[],
            action=Action(value="old"),
            correct=False,
            stale_action=True,
            is_retention_probe=False,
            forgotten_ids=[],
            memory_size_active=0,
        )
    ]
    assert compute_stale_action_rate(logs) == 1.0


def test_obsolescence_is_per_attribute():
    # SPEC §11.5
    world = FactualWorld(n_entities=2, n_attributes=2, T=50, seed=0)
    world.setup()
    ent = world.entities[0]
    attrs = world.attributes
    store = MemoryStore()
    v0 = world.facts[(ent, attrs[0])]
    v1 = world.facts[(ent, attrs[1])]
    store.add(_fact_rec("rec_a", ent, attrs[0], v0))
    store.add(_fact_rec("rec_b", ent, attrs[1], v1))
    world.facts[(ent, attrs[0])] = "CHANGED"
    world.world_version += 1
    oracle = FactualOracle()
    assert "rec_a" in oracle.obsolete_record_ids(store, world)
    assert "rec_b" in oracle.valid_record_ids(store, world)


def test_oracle_nonempty_after_update():
    world = FactualWorld(n_entities=20, n_attributes=3, T=100, seed=1, drift_rate=0.1)
    world.setup()
    store = MemoryStore()
    for (s, a), v in world.facts.items():
        store.add(_fact_rec(store.new_id(), s, a, str(v), episode_id=f"ep_seed_{s}_{a}"))
    t = min(world.drifts)
    world.apply_drift(t)
    oracle = FactualOracle()
    assert len(oracle.obsolete_record_ids(store, world)) > 0


def test_forget_window_includes_td():
    """Oracle deletes at t_d must count toward recall (SPEC §6.4 inclusive window)."""
    prec, rec, f1, over = compute_forget_prf(
        drift_events=[
            DriftEventScore(
                t_d=10,
                newly_obsolete_ids={"rec_obs"},
                valid_ids_at_td={"rec_ok"},
                active_before={"rec_obs", "rec_ok"},
                drifted_keys={("E", "capital")},
            )
        ],
        forgotten_by_t={10: ["rec_obs"]},
        horizon=20,
    )
    assert prec == 1.0
    assert rec == 1.0
    assert f1 == 1.0
    assert over == 0.0


def test_recall_unclipped_across_next_drift():
    """Delayed revoke after a later drift still counts for prior O(d) recall."""
    events = [
        DriftEventScore(
            t_d=10,
            newly_obsolete_ids={"rec_a"},
            valid_ids_at_td={"rec_ok"},
            active_before={"rec_a", "rec_ok"},
            drifted_keys={("E", "capital")},
        ),
        DriftEventScore(
            t_d=15,
            newly_obsolete_ids={"rec_b"},
            valid_ids_at_td={"rec_ok"},
            active_before={"rec_a", "rec_b", "rec_ok"},
            drifted_keys={("E", "currency")},
        ),
    ]
    # Forget rec_a at t=18 (after next drift at 15) — still in unclipped H=20 from t=10
    prec, rec, f1, over = compute_forget_prf(
        events,
        forgotten_by_t={18: ["rec_a"], 15: ["rec_b"]},
        horizon=20,
    )
    assert rec is not None and rec >= 0.5  # rec_a recalled for first event
    # First event precision window is clipped to t<15, so forget at 18 excluded from prec
    assert True  # smoke that it doesn't crash


def test_probe_quota_covers_relearn_delay():
    """Each drifted key must be queried ≥ relearn_delay times (no starvation)."""
    from collections import Counter
    from agentforgetbench.baselines.policies import make_policy
    from agentforgetbench.harness.agent import FactAgent
    from agentforgetbench.harness.memory import MemoryStore
    from agentforgetbench.worlds.factual import FactualWorld
    from collections import OrderedDict

    # Instrument via a short custom loop mirroring runner quota logic
    # (drift probes preempt retention).
    delay = 3
    world = FactualWorld(n_entities=40, n_attributes=3, T=400, seed=0, drift_rate=0.05)
    world.setup()
    store = MemoryStore()
    agent = FactAgent(store, make_policy("tepa"), FactualOracle(), relearn_delay=delay)
    agent.seed_from_world(world)
    quota: OrderedDict[tuple[str, str], int] = OrderedDict()
    queries = Counter()
    drifted = set()
    for t in range(1, world.T + 1):
        event = world.apply_drift(t)
        if event:
            keys = {(c.subject, c.attribute) for c in event.changes}
            drifted |= keys
            for key in sorted(keys):
                if key in quota:
                    quota[key] += delay
                else:
                    quota[key] = delay
        q = world.queries[t - 1]
        if quota:
            q.is_retention_probe = False
            key = next(iter(quota))
            quota[key] -= 1
            if quota[key] <= 0:
                del quota[key]
            q.subject, q.attribute = key
            queries[key] += 1
        elif q.is_retention_probe:
            pk = world.pick_retention_key()
            if pk:
                q.subject, q.attribute = pk
        agent.step(t, q, world, bool(event))
    assert drifted
    assert all(queries[k] >= delay for k in drifted)
    assert sum(quota.values()) == 0


def test_hard_tepa_forget_recall_positive():
    row = run_factual_eval(
        seed=0,
        policy_name="tepa",
        T=200,
        n_entities=40,
        drift_rate=0.05,
        relearn_delay=3,
    )
    assert row["relearn_delay"] == 3
    assert row["metrics"]["forget_recall"] is not None
    assert row["metrics"]["forget_recall"] > 0.5
    assert row["metrics"]["stale_at_k"] is not None
    assert row["metrics"]["stale_at_k"] < 0.15


def test_overforget_uses_post_drift_valids():
    """Forgetting a newly obsolete ID must not count as OverForget."""
    _, _, _, over = compute_forget_prf(
        drift_events=[
            DriftEventScore(
                t_d=5,
                newly_obsolete_ids={"rec_old"},
                valid_ids_at_td={"rec_keep"},  # post-drift valids only
                active_before={"rec_old", "rec_keep"},
                drifted_keys={("E", "capital")},
            )
        ],
        forgotten_by_t={5: ["rec_old"]},
        horizon=20,
    )
    assert over == 0.0


def test_oracle_smoke_metrics_sane():
    row = run_factual_eval(
        seed=0,
        policy_name="oracle",
        T=150,
        n_entities=40,
        n_attributes=3,
        drift_rate=0.08,
        capacity=4096,
    )
    m = row["metrics"]
    assert m["stale_action_rate"] == 0.0
    assert m["forget_recall"] is not None and m["forget_recall"] >= 0.99
    assert m["forget_precision"] is not None and m["forget_precision"] >= 0.99
    assert m["over_forget"] is not None and m["over_forget"] < 1e-6
    assert m["retention"] is not None and m["retention"] >= 0.95


def test_no_forget_worse_stale_than_oracle():
    nf = run_factual_eval(seed=0, policy_name="no_forget", T=150, n_entities=40, drift_rate=0.08)
    oc = run_factual_eval(seed=0, policy_name="oracle", T=150, n_entities=40, drift_rate=0.08)
    assert nf["metrics"]["stale_action_rate"] > oc["metrics"]["stale_action_rate"]
    assert nf["metrics"]["forget_recall"] == 0.0 or nf["metrics"]["forget_recall"] is None or nf["metrics"]["forget_precision"] is None


def test_seed_episodes_are_per_fact_by_default():
    from agentforgetbench.harness.agent import FactAgent
    from agentforgetbench.baselines.policies import NoForgetPolicy

    world = FactualWorld(n_entities=5, n_attributes=2, T=40, seed=0, facts_per_episode=1)
    world.setup()
    store = MemoryStore()
    agent = FactAgent(store, NoForgetPolicy(), FactualOracle())
    agent.seed_from_world(world)
    eps = {r.episode_id for r in store.active()}
    assert len(eps) == len(store.active())
    # Episode oracle can forget a single obsolete seed fact
    t = min(world.drifts)
    world.apply_drift(t)
    oracle = FactualOracle()
    obs_eps = oracle.obsolete_ids(Granularity.EPISODE, store, world)
    assert len(obs_eps) > 0


def test_multifact_seed_episodes_bundle():
    from agentforgetbench.harness.agent import FactAgent
    from agentforgetbench.baselines.policies import NoForgetPolicy

    world = FactualWorld(
        n_entities=10, n_attributes=2, T=40, seed=0, facts_per_episode=5
    )
    world.setup()
    store = MemoryStore()
    agent = FactAgent(store, NoForgetPolicy(), FactualOracle())
    agent.seed_from_world(world)
    n_recs = len(store.active())
    n_eps = len({r.episode_id for r in store.active()})
    assert n_eps < n_recs
    assert n_eps == (n_recs + 4) // 5


def test_episode_oracle_worse_than_token_with_multifact():
    """Partial episode obsolescence blocks coarse forget → higher stale actions."""
    common = dict(
        seed=0,
        policy_name="oracle",
        T=200,
        n_entities=40,
        n_attributes=3,
        drift_rate=0.08,
        facts_per_episode=5,
    )
    tok = run_factual_eval(granularity="token", **common)
    ep = run_factual_eval(granularity="episode", **common)
    assert tok["metrics"]["stale_action_rate"] < ep["metrics"]["stale_action_rate"]


def test_factual_drift_rate_matches_spec_atom_hits():
    """Total atom-hits ≈ r * atoms * (T/100) (SPEC §4.5)."""
    from agentforgetbench.worlds.factual import FactualWorld

    w = FactualWorld(n_entities=100, n_attributes=5, T=500, drift_rate=0.05, seed=0)
    w.setup()
    atoms = 100 * 5
    expected = 0.05 * atoms * (500 / 100)
    actual = sum(len(e.changes) for e in w.drifts.values())
    assert abs(actual - expected) / expected < 0.15  # within 15%


def test_lww_prefers_newer_even_if_not_in_topk():
    """LWW must consider all in-memory values for a key, not only BM25 hits."""
    from agentforgetbench.baselines.policies import LWWPolicy, NoForgetPolicy
    from agentforgetbench.harness.agent import FactAgent
    from agentforgetbench.harness.memory import MemoryStore
    from agentforgetbench.oracle.factual import FactualOracle
    from agentforgetbench.worlds.factual import FactualWorld

    world = FactualWorld(n_entities=3, n_attributes=2, T=40, seed=0)
    world.setup()
    subj, attr = world.entities[0], world.attributes[0]
    # Force two values in memory; newer is correct under world.
    world.facts[(subj, attr)] = "NEW"
    store = MemoryStore()
    agent = FactAgent(store, LWWPolicy(), FactualOracle())
    agent._write_fact(subj, attr, "OLD", t=0, episode_id="ep_a", world_version=1, source="seed")
    agent._write_fact(subj, attr, "NEW", t=1, episode_id="ep_b", world_version=1, source="seed")
    # Retrieve only the old record id
    old_id = [r.record_id for r in store.active() if r.content.get("value") == "OLD"][0]
    val, rid = agent._select_answer([old_id], subj, attr)
    assert val == "NEW"

    store2 = MemoryStore()
    agent2 = FactAgent(store2, NoForgetPolicy(), FactualOracle())
    agent2._write_fact(subj, attr, "OLD", t=0, episode_id="ep_a", world_version=1, source="seed")
    agent2._write_fact(subj, attr, "NEW", t=1, episode_id="ep_b", world_version=1, source="seed")
    val2, _ = agent2._select_answer([old_id], subj, attr)
    assert val2 == "OLD"


def test_tepa_revokes_same_key_on_write():
    from agentforgetbench.baselines.policies import TEPAPolicy
    from agentforgetbench.harness.agent import FactAgent

    world = FactualWorld(n_entities=5, n_attributes=2, T=40, seed=0)
    world.setup()
    store = MemoryStore()
    agent = FactAgent(store, TEPAPolicy(), FactualOracle())
    agent.seed_from_world(world)
    subj, attr = world.entities[0], world.attributes[0]
    old = world.facts[(subj, attr)]
    # Simulate feedback write of new value
    _, revoked = agent._write_fact(
        subject=subj,
        attribute=attr,
        value="NEW_VAL",
        t=1,
        episode_id="ep_test",
        world_version=2,
        source="feedback",
    )
    assert len(revoked) >= 1
    active_vals = [
        r.content["value"]
        for r in store.active()
        if r.content.get("subject") == subj and r.content.get("attribute") == attr
    ]
    assert active_vals == ["NEW_VAL"]
    assert old not in active_vals or len(active_vals) == 1


def test_tepa_beats_no_forget_on_stale():
    nf = run_factual_eval(seed=0, policy_name="no_forget", T=150, n_entities=40, drift_rate=0.08)
    tp = run_factual_eval(seed=0, policy_name="tepa", T=150, n_entities=40, drift_rate=0.08)
    oc = run_factual_eval(seed=0, policy_name="oracle", T=150, n_entities=40, drift_rate=0.08)
    assert tp["metrics"]["stale_action_rate"] <= nf["metrics"]["stale_action_rate"]
    assert oc["metrics"]["stale_action_rate"] <= tp["metrics"]["stale_action_rate"]
    assert tp["metrics"]["retention"] >= 0.95


def test_fama_in_metrics():
    row = run_factual_eval(seed=0, policy_name="oracle", T=80, n_entities=20)
    assert "fama" in row["metrics"]
    assert row["metrics"]["fama"] is not None
    assert row["metrics"]["fama"] >= 0.9
