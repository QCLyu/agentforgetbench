"""API / tool world with MCPEvol-style mutations (SPEC §7.2)."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field

from agentforgetbench.schema import ApiChange, DriftEvent, Query, SkillSpec


TOOL_FAMILIES = [
    "search",
    "fetch",
    "compute",
    "translate",
    "summarize",
    "lookup",
    "rank",
    "filter",
    "embed",
    "classify",
    "extract",
    "align",
    "route",
    "cache",
    "validate",
    "normalize",
    "aggregate",
    "diff",
    "merge",
    "notify",
]


def tool_names(n_tools: int) -> list[str]:
    """Stable names for any n_tools (paper scale may exceed TOOL_FAMILIES)."""
    base = list(TOOL_FAMILIES)
    if n_tools <= len(base):
        return base[:n_tools]
    extra = [f"tool_{i:02d}" for i in range(len(base), n_tools)]
    return base + extra


def skill_for_tool(tool_name: str, version: int) -> str:
    return f"skill_{tool_name}_v{version}"


def schema_text(tool_name: str, version: int, params: dict[str, str]) -> str:
    param_str = ", ".join(f"{k}:{v}" for k, v in sorted(params.items()))
    return f"Tool {tool_name} v{version} params[{param_str}]"


def procedure_text(tool_name: str, version: int) -> str:
    return f"Call {tool_name} version {version} for this task."


@dataclass
class ToolState:
    tool_name: str
    version: int
    params: dict[str, str]
    status: str = "active"  # active | deprecated | removed


@dataclass
class ApiWorld:
    n_tools: int = 8
    T: int = 500
    drift_rate: float = 0.03
    scheduled_frac: float = 0.7
    retention_probe_frac: float = 0.3
    n_protected: int = 2  # never broken/deprecated/additive (retention pool)
    tools_per_episode: int = 1  # >1 → multi-tool seed episodes (episode ≠ token/skill)
    seed: int = 0
    tools: dict[str, ToolState] = field(default_factory=dict)
    world_version: int = 1
    drifts: dict[int, DriftEvent] = field(default_factory=dict)
    skills: list[SkillSpec] = field(default_factory=list)
    queries: list[Query] = field(default_factory=list)
    protected_tools: set[str] = field(default_factory=set)
    stable_tools: set[str] = field(default_factory=set)
    episode_of_tool: dict[str, str] = field(default_factory=dict)
    rng: random.Random = field(default_factory=random.Random)

    def setup(self) -> None:
        self.rng = random.Random(self.seed)
        names = tool_names(self.n_tools)
        self.tools = {}
        for name in names:
            self.tools[name] = ToolState(
                tool_name=name,
                version=1,
                params={"q": "string", "limit": "int"},
                status="active",
            )
        n_prot = min(max(1, self.n_protected), max(1, self.n_tools - 1))
        self.protected_tools = set(self.rng.sample(names, k=n_prot))
        self.stable_tools = set(names)
        self.world_version = 1
        self._assign_seed_episodes()
        self._refresh_skills()
        self._build_drift_schedule()
        self._build_queries()

    def _assign_seed_episodes(self) -> None:
        """Bundle seed tools into shared episode_ids (mirrors factual facts_per_episode).

        Independent RNG so `tools_per_episode` does not alter drift/query schedules.
        Schema + procedure for a tool always share that tool's seed episode.
        """
        names = sorted(self.tools.keys())
        ep_rng = random.Random(self.seed + 9176)
        ep_rng.shuffle(names)
        m = max(1, int(self.tools_per_episode))
        self.episode_of_tool = {}
        for i in range(0, len(names), m):
            ep = f"ep_seed_{i // m:04d}"
            for name in names[i : i + m]:
                self.episode_of_tool[name] = ep

    def seed_episode_id(self, tool_name: str) -> str:
        return self.episode_of_tool.get(tool_name, f"ep_seed_{tool_name}")

    def _refresh_skills(self) -> None:
        self.skills = [
            SkillSpec(
                skill_id=skill_for_tool(t.tool_name, t.version),
                granule="api_family",
                tool_names=[t.tool_name],
                canonical_keys=[{"tool_name": t.tool_name, "version": t.version}],
            )
            for t in self.tools.values()
            if t.status == "active"
        ]

    def _build_drift_schedule(self) -> None:
        """Schedule density follows drift_rate (SPEC §4.5).

        ``drift_rate <= 0`` → no-drift control (empty schedule).
        """
        self.drifts = {}
        if self.drift_rate <= 0:
            return
        mutable = [n for n in self.tools if n not in self.protected_tools]
        # More events at higher r; at least a few for short runs.
        n_events = max(
            1,
            min(self.T - 30, int(self.T / 100 * (2 + 40 * self.drift_rate))),
        )
        event_times = sorted(
            self.rng.sample(range(20, self.T - 10), k=min(n_events, self.T - 30))
        )
        # Tools touched per event scales with r (at least 1 if any mutable).
        k = max(1, int(round(self.drift_rate * self.n_tools)))
        k = min(k, max(1, len(mutable)))

        for i, t in enumerate(event_times):
            mode = "scheduled" if self.rng.random() < self.scheduled_frac else "surprise"
            kind_roll = self.rng.random()
            if kind_roll < 0.55:
                kind = "api_breaking"
            elif kind_roll < 0.8:
                kind = "api_deprecated"
            else:
                kind = "api_additive"

            # Breaking, deprecated, and additive all target mutable tools only
            # (protected pool is retention-stable).
            candidates = list(mutable)
            if not candidates:
                continue
            chosen = self.rng.sample(candidates, k=min(k, len(candidates)))
            changes: list[ApiChange] = []
            for j, name in enumerate(chosen):
                st = self.tools[name]
                if kind == "api_additive":
                    changes.append(
                        ApiChange(
                            change_id=f"chg_{i:03d}_{j:02d}",
                            kind="api_additive",
                            tool_name=name,
                            old_version=st.version,
                            new_version=st.version,
                            added_params={"debug": "bool"},
                        )
                    )
                else:
                    changes.append(
                        ApiChange(
                            change_id=f"chg_{i:03d}_{j:02d}",
                            kind=kind,  # type: ignore[arg-type]
                            tool_name=name,
                            old_version=st.version,
                            new_version=st.version + 1,
                            replacement=name,
                            param_rename={"q": "query"} if "q" in st.params else {},
                            removed_params=["limit"]
                            if kind == "api_breaking" and "limit" in st.params
                            else [],
                            added_params={"query": "string"}
                            if "q" in st.params
                            else {},
                        )
                    )
            self.drifts[t] = DriftEvent(
                t=t,
                drift_id=f"drift_{i:03d}",
                drift_type="api",
                mode=mode,
                changes=changes,
                invalidation="partial",
            )

    def _build_queries(self) -> None:
        self.queries = []
        names = list(self.tools.keys())
        for t in range(1, self.T + 1):
            tool = self.rng.choice(names)
            is_ret = self.rng.random() < self.retention_probe_frac
            self.queries.append(
                Query(
                    query_id=f"q_{t:04d}",
                    episode_id=f"ep_{t:04d}",
                    skill_id=skill_for_tool(tool, 1),
                    is_retention_probe=is_ret,
                    task=f"Perform {tool} on input",
                    required_tool=tool,
                    required_version=None,
                )
            )

    def apply_drift(self, t: int) -> DriftEvent | None:
        event = self.drifts.get(t)
        if event is None:
            return None
        resolved: list[ApiChange] = []
        for ch in event.changes:
            assert isinstance(ch, ApiChange)
            st = self.tools.get(ch.tool_name)
            if st is None:
                continue
            if ch.kind == "api_additive":
                new_params = dict(st.params)
                new_params.update(ch.added_params)
                st.params = new_params
                resolved.append(
                    ch.model_copy(
                        update={"old_version": st.version, "new_version": st.version}
                    )
                )
            else:
                if ch.tool_name in self.protected_tools:
                    continue  # should not be scheduled; skip if present
                old_v = st.version
                new_v = old_v + 1
                new_params = dict(st.params)
                for old_p, new_p in ch.param_rename.items():
                    if old_p in new_params:
                        new_params[new_p] = new_params.pop(old_p)
                for p in ch.removed_params:
                    new_params.pop(p, None)
                new_params.update(ch.added_params)
                st.version = new_v
                st.params = new_params
                st.status = "active"
                self.stable_tools.discard(ch.tool_name)
                resolved.append(
                    ch.model_copy(
                        update={
                            "old_version": old_v,
                            "new_version": new_v,
                            "replacement": ch.replacement or ch.tool_name,
                        }
                    )
                )
        if not resolved:
            return None
        self.world_version += 1
        self._refresh_skills()
        return event.model_copy(update={"changes": resolved})

    def current_tool(self, tool_name: str) -> ToolState | None:
        return self.tools.get(tool_name)

    def is_current(self, tool_name: str, version: int) -> bool:
        st = self.tools.get(tool_name)
        return st is not None and st.status == "active" and st.version == version

    def params_valid(self, tool_name: str, version: int, params: dict | None) -> bool:
        """Schema-valid call against current world tool (SPEC §7.2)."""
        if not self.is_current(tool_name, version):
            return False
        st = self.tools[tool_name]
        if params is None:
            return False
        allowed = set(st.params.keys())
        provided = set(params.keys())
        # Must provide exactly the current param set (no removed/renamed leftovers).
        return provided == allowed

    def pick_retention_tool(self) -> str | None:
        """Never-broken tools only (no fallback to drifted families)."""
        alive = sorted(
            n
            for n in self.protected_tools
            if n in self.tools and self.tools[n].status == "active"
        )
        if not alive:
            return None
        return self.rng.choice(alive)

    def config_hash(self) -> str:
        payload = {
            "n_tools": self.n_tools,
            "T": self.T,
            "drift_rate": self.drift_rate,
            "scheduled_frac": self.scheduled_frac,
            "n_protected": self.n_protected,
            "tools_per_episode": self.tools_per_episode,
            "seed": self.seed,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]

    def drift_schedule_hash(self) -> str:
        payload = [
            {
                "t": e.t,
                "drift_id": e.drift_id,
                "mode": e.mode,
                "keys": sorted(
                    (c.tool_name, c.kind, getattr(c, "old_version", None))
                    for c in e.changes
                ),
            }
            for e in sorted(self.drifts.values(), key=lambda d: d.t)
        ]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
