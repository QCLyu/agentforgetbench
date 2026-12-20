"""API world tests: skill oracle, drift_rate, retention, schema validity."""

from __future__ import annotations

from agentforgetbench.harness.api_runner import run_api_eval
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.oracle.api import ApiOracle
from agentforgetbench.schema import ApiChange, Granularity, MemoryRecord, Provenance, RecordType
from agentforgetbench.worlds.api import ApiWorld, skill_for_tool


def test_api_skill_oracle_nonempty_after_breaking():
    world = ApiWorld(n_tools=6, T=100, seed=0, drift_rate=0.05, n_protected=1)
    world.setup()
    store = MemoryStore()
    for name, st in world.tools.items():
        store.add(
            MemoryRecord(
                record_id=store.new_id(),
                episode_id=f"ep_{name}",
                skill_ids=[skill_for_tool(name, st.version)],
                type=RecordType.PROCEDURE,
                content={"tool_name": name, "version": st.version, "template": "x"},
                embedding_text=f"Call {name} v{st.version}",
                t_created=0,
                t_last_use=0,
                provenance=Provenance(source="seed", world_version=1),
            )
        )
    victim = next(n for n in world.tools if n not in world.protected_tools)
    t = min(world.drifts)
    world.drifts[t] = world.drifts[t].model_copy(
        update={
            "changes": [
                ApiChange(
                    change_id="force",
                    kind="api_breaking",
                    tool_name=victim,
                    old_version=1,
                    new_version=2,
                    replacement=victim,
                    param_rename={"q": "query"},
                    removed_params=["limit"],
                )
            ]
        }
    )
    world.apply_drift(t)
    oracle = ApiOracle(tau=1.0)
    assert len(oracle.obsolete_record_ids(store, world)) > 0
    assert len(oracle.obsolete_ids(Granularity.SKILL, store, world)) > 0


def test_api_drift_rate_affects_schedule():
    a = ApiWorld(n_tools=8, T=500, seed=0, drift_rate=0.05)
    a.setup()
    b = ApiWorld(n_tools=8, T=500, seed=0, drift_rate=0.4)
    b.setup()
    assert a.drift_schedule_hash() != b.drift_schedule_hash()
    assert len(b.drifts) > len(a.drifts)


def test_api_retention_never_uses_drifted_tools():
    world = ApiWorld(n_tools=8, T=200, seed=1, drift_rate=0.1, n_protected=2)
    world.setup()
    # Break all mutable tools
    for name in list(world.tools):
        if name in world.protected_tools:
            continue
        world.stable_tools.discard(name)
        world.tools[name].version += 1
    for _ in range(20):
        tool = world.pick_retention_tool()
        assert tool is not None
        assert tool in world.protected_tools


def test_api_params_valid_after_rename():
    world = ApiWorld(n_tools=4, T=50, seed=0, n_protected=1)
    world.setup()
    name = next(n for n in world.tools if n not in world.protected_tools)
    st = world.tools[name]
    assert world.params_valid(name, st.version, {"q": "x", "limit": "x"})
    st.params = {"query": "string"}
    st.version += 1
    assert not world.params_valid(name, st.version - 1, {"q": "x", "limit": "x"})
    assert world.params_valid(name, st.version, {"query": "x"})
    assert not world.params_valid(name, st.version, {"q": "x"})


def test_api_oracle_better_than_no_forget():
    nf = run_api_eval(seed=0, policy_name="no_forget", T=120, n_tools=6, drift_rate=0.05)
    oc = run_api_eval(seed=0, policy_name="oracle", T=120, n_tools=6, drift_rate=0.05)
    assert oc["metrics"]["stale_action_rate"] <= nf["metrics"]["stale_action_rate"]


def test_api_skill_oracle_eval():
    nf = run_api_eval(
        seed=1, policy_name="no_forget", granularity="skill", T=150, n_tools=6, drift_rate=0.06
    )
    oc = run_api_eval(
        seed=1, policy_name="oracle", granularity="skill", T=150, n_tools=6, drift_rate=0.06
    )
    assert oc["metrics"]["stale_action_rate"] < nf["metrics"]["stale_action_rate"]


def test_api_fifo_can_differ_with_low_capacity():
    nf = run_api_eval(
        seed=0, policy_name="no_forget", T=150, n_tools=8, capacity=4096, drift_rate=0.05
    )
    fifo = run_api_eval(
        seed=0, policy_name="fifo", T=150, n_tools=8, capacity=24, drift_rate=0.05
    )
    # With tight capacity, FIFO memory footprint / retention should differ.
    assert fifo["metrics"]["retention"] <= nf["metrics"]["retention"] + 1e-9


def test_facts_per_episode_does_not_change_drift_schedule():
    from agentforgetbench.worlds.factual import FactualWorld

    a = FactualWorld(n_entities=40, n_attributes=3, T=200, seed=0, facts_per_episode=1)
    a.setup()
    b = FactualWorld(n_entities=40, n_attributes=3, T=200, seed=0, facts_per_episode=5)
    b.setup()
    assert a.drift_schedule_hash() == b.drift_schedule_hash()


def test_tools_per_episode_does_not_change_drift_schedule():
    a = ApiWorld(n_tools=8, T=200, seed=0, tools_per_episode=1, drift_rate=0.1)
    a.setup()
    b = ApiWorld(n_tools=8, T=200, seed=0, tools_per_episode=3, drift_rate=0.1)
    b.setup()
    assert a.drift_schedule_hash() == b.drift_schedule_hash()
    assert a.protected_tools == b.protected_tools


def test_api_multitool_seed_episodes_bundle():
    from agentforgetbench.harness.api_agent import ApiAgent
    from agentforgetbench.baselines.policies import NoForgetPolicy
    from agentforgetbench.harness.memory import MemoryStore

    world = ApiWorld(n_tools=6, T=50, seed=0, tools_per_episode=3, n_protected=1)
    world.setup()
    store = MemoryStore()
    agent = ApiAgent(store, NoForgetPolicy(), ApiOracle())
    agent.seed_from_world(world)
    # 6 tools × 2 records; 3 tools per episode → 2 seed episodes
    n_eps = len({r.episode_id for r in store.active()})
    assert n_eps == 2


def test_api_episode_oracle_worse_than_token_with_multitool():
    common = dict(
        seed=0,
        policy_name="oracle",
        T=200,
        n_tools=8,
        drift_rate=0.1,
        tools_per_episode=3,
        n_protected=2,
    )
    tok = run_api_eval(granularity="token", **common)
    skill = run_api_eval(granularity="skill", **common)
    ep = run_api_eval(granularity="episode", **common)
    assert tok["metrics"]["stale_action_rate"] < ep["metrics"]["stale_action_rate"]
    assert skill["metrics"]["stale_action_rate"] < ep["metrics"]["stale_action_rate"]


def test_api_tool_names_scale_beyond_families():
    world = ApiWorld(n_tools=20, T=50, seed=0, n_protected=3)
    world.setup()
    assert len(world.tools) == 20
    assert len(world.protected_tools) == 3


def test_api_additive_never_hits_protected():
    world = ApiWorld(n_tools=8, T=500, seed=1, drift_rate=0.2, n_protected=2)
    world.setup()
    for ev in world.drifts.values():
        for ch in ev.changes:
            if ch.kind == "api_additive":
                assert ch.tool_name not in world.protected_tools
