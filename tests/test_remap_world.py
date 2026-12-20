"""Language-map remap world: regions, oracles, retention, episode bundling."""

from __future__ import annotations

from agentforgetbench.baselines.policies import NoForgetPolicy
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.harness.remap_agent import RemapAgent
from agentforgetbench.harness.remap_runner import run_remap_eval
from agentforgetbench.oracle.remap import RemapOracle
from agentforgetbench.schema import EnvChange, Granularity, MemoryRecord, Provenance, RecordType
from agentforgetbench.worlds.remap import RemapWorld, edge_text, skill_for_region


def test_region_remap_makes_skill_oracle_nonempty():
    world = RemapWorld(
        n_rooms=16, n_regions=4, T=80, seed=0, region_remap_frac=1.0, drift_rate=0.1
    )
    world.setup()
    store = MemoryStore()
    for (frm, d), dest in world.edges.items():
        store.add(
            MemoryRecord(
                record_id=store.new_id(),
                episode_id=f"ep_{frm}_{d}",
                skill_ids=[skill_for_region(world.region_of[frm])],
                type=RecordType.FACT,
                content={"subject": frm, "attribute": d, "value": dest},
                embedding_text=edge_text(frm, d, dest),
                t_created=0,
                t_last_use=0,
                provenance=Provenance(source="seed", world_version=1),
            )
        )
    t = min(world.drifts)
    region = world._mutable_regions()[0]
    keys = [(frm, d) for (frm, d) in world.edges if world.region_of[frm] == region]
    world.drifts[t] = world.drifts[t].model_copy(
        update={
            "changes": [
                EnvChange(
                    change_id=f"force_{j}",
                    kind="region_remap",
                    from_room=frm,
                    direction=d,
                    region=region,
                )
                for j, (frm, d) in enumerate(keys)
            ],
            "invalidation": "full",
        }
    )
    world.apply_drift(t)
    oracle = RemapOracle(tau=1.0)
    assert len(oracle.obsolete_record_ids(store, world)) > 0
    assert skill_for_region(region) in oracle.obsolete_ids(Granularity.SKILL, store, world)


def test_single_edge_reroute_leaves_skill_vacuous():
    world = RemapWorld(
        n_rooms=16, n_regions=4, T=80, seed=1, region_remap_frac=0.0, drift_rate=0.05
    )
    world.setup()
    store = MemoryStore()
    for (frm, d), dest in world.edges.items():
        store.add(
            MemoryRecord(
                record_id=store.new_id(),
                episode_id=f"ep_{frm}_{d}",
                skill_ids=[skill_for_region(world.region_of[frm])],
                type=RecordType.FACT,
                content={"subject": frm, "attribute": d, "value": dest},
                embedding_text=edge_text(frm, d, dest),
                t_created=0,
                t_last_use=0,
                provenance=Provenance(source="seed", world_version=1),
            )
        )
    victim = next(k for k in world._mutable_keys())
    t = min(world.drifts)
    world.drifts[t] = world.drifts[t].model_copy(
        update={
            "changes": [
                EnvChange(
                    change_id="force",
                    kind="edge_reroute",
                    from_room=victim[0],
                    direction=victim[1],
                    region=world.region_of[victim[0]],
                )
            ],
            "invalidation": "partial",
        }
    )
    world.apply_drift(t)
    oracle = RemapOracle(tau=1.0)
    assert len(oracle.obsolete_record_ids(store, world)) == 1
    assert oracle.obsolete_ids(Granularity.SKILL, store, world) == set()


def test_remap_drift_rate_affects_schedule():
    a = RemapWorld(n_rooms=16, T=500, seed=0, drift_rate=0.02)
    a.setup()
    b = RemapWorld(n_rooms=16, T=500, seed=0, drift_rate=0.2)
    b.setup()
    assert a.drift_schedule_hash() != b.drift_schedule_hash()


def test_retention_never_uses_mutable_regions():
    world = RemapWorld(n_rooms=16, n_regions=4, T=100, seed=2, drift_rate=0.1)
    world.setup()
    for _ in range(20):
        key = world.pick_retention_key()
        assert key is not None
        assert key in world.protected_keys
        assert world.region_of[key[0]] in world.protected_regions


def test_protected_region_never_in_drift_schedule():
    world = RemapWorld(n_rooms=16, n_regions=4, T=400, seed=3, drift_rate=0.1)
    world.setup()
    for ev in world.drifts.values():
        for ch in ev.changes:
            assert isinstance(ch, EnvChange)
            assert world.region_of[ch.from_room] not in world.protected_regions


def test_edges_per_episode_does_not_change_drift_schedule():
    a = RemapWorld(n_rooms=16, T=200, seed=0, edges_per_episode=1)
    a.setup()
    b = RemapWorld(n_rooms=16, T=200, seed=0, edges_per_episode=3)
    b.setup()
    assert a.drift_schedule_hash() == b.drift_schedule_hash()
    assert a.protected_regions == b.protected_regions


def test_multiedge_seed_episodes_bundle():
    world = RemapWorld(n_rooms=12, n_regions=4, T=50, seed=0, edges_per_episode=3)
    world.setup()
    store = MemoryStore()
    agent = RemapAgent(store, NoForgetPolicy(), RemapOracle())
    agent.seed_from_world(world)
    n_edges = len(world.edges)
    n_eps = len({r.episode_id for r in store.active()})
    assert n_eps == (n_edges + 2) // 3


def test_oracle_better_than_no_forget():
    common = dict(seed=0, T=120, n_rooms=16, drift_rate=0.08, region_remap_frac=0.5)
    nf = run_remap_eval(policy_name="no_forget", **common)
    oc = run_remap_eval(policy_name="oracle", **common)
    assert oc["metrics"]["stale_action_rate"] <= nf["metrics"]["stale_action_rate"]


def test_skill_oracle_clears_under_region_remap():
    common = dict(
        seed=1,
        T=150,
        n_rooms=16,
        drift_rate=0.1,
        region_remap_frac=1.0,
        edges_per_episode=1,
    )
    nf = run_remap_eval(policy_name="no_forget", granularity="skill", **common)
    oc = run_remap_eval(policy_name="oracle", granularity="skill", **common)
    assert oc["metrics"]["stale_action_rate"] < nf["metrics"]["stale_action_rate"]


def test_episode_oracle_worse_than_token_with_multiedge():
    common = dict(
        seed=0,
        policy_name="oracle",
        T=200,
        n_rooms=16,
        drift_rate=0.08,
        edges_per_episode=3,
        region_remap_frac=0.0,
    )
    tok = run_remap_eval(granularity="token", **common)
    ep = run_remap_eval(granularity="episode", **common)
    assert tok["metrics"]["stale_action_rate"] < ep["metrics"]["stale_action_rate"]
