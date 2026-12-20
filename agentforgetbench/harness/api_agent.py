"""Retrieve-then-tool-call agent for the API world."""

from __future__ import annotations

from collections import defaultdict

from agentforgetbench.baselines.policies import ForgettingPolicy
from agentforgetbench.harness.llm import LLMAnswerer
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.harness.retriever import BM25Retriever, make_retriever
from agentforgetbench.oracle.api import ApiOracle
from agentforgetbench.schema import (
    Action,
    Granularity,
    MemoryRecord,
    Provenance,
    Query,
    RecordType,
)
from agentforgetbench.worlds.api import (
    ApiWorld,
    procedure_text,
    schema_text,
    skill_for_tool,
)


class ApiAgent:
    def __init__(
        self,
        store: MemoryStore,
        policy: ForgettingPolicy,
        oracle: ApiOracle,
        granularity: Granularity = Granularity.TOKEN,
        top_k: int = 5,
        relearn_delay: int = 1,
        answerer: LLMAnswerer | None = None,
        retriever: str | object = "bm25",
    ) -> None:
        self.store = store
        self.policy = policy
        self.oracle = oracle
        self.granularity = granularity
        self.top_k = top_k
        self.relearn_delay = max(1, relearn_delay)
        self.answerer = answerer
        self._fail_counts: dict[str, int] = defaultdict(int)
        if isinstance(retriever, str):
            self.retriever = make_retriever(retriever)
        else:
            self.retriever = retriever or BM25Retriever()
        self.retriever_name = (
            retriever if isinstance(retriever, str) else type(self.retriever).__name__
        )

    def seed_from_world(self, world: ApiWorld) -> None:
        for name, st in world.tools.items():
            ep = world.seed_episode_id(name)
            self._write_schema(
                tool_name=name,
                version=st.version,
                params=dict(st.params),
                t=0,
                episode_id=ep,
                world_version=world.world_version,
                source="seed",
            )
            self._write_procedure(
                tool_name=name,
                version=st.version,
                t=0,
                episode_id=ep,
                world_version=world.world_version,
                source="seed",
            )

    def _write_schema(
        self,
        tool_name: str,
        version: int,
        params: dict,
        t: int,
        episode_id: str,
        world_version: int,
        source: str,
    ) -> tuple[MemoryRecord, list[str]]:
        rid = self.store.new_id()
        rec = MemoryRecord(
            record_id=rid,
            episode_id=episode_id,
            skill_ids=[skill_for_tool(tool_name, version)],
            type=RecordType.API_SCHEMA,
            content={"tool_name": tool_name, "version": version, "params": params},
            embedding_text=schema_text(tool_name, version, params),
            t_created=t,
            t_last_use=t,
            provenance=Provenance(source=source, world_version=world_version),
        )
        self.store.add(rec)
        revoked = self.policy.on_write_api(self.store, tool_name, version, rid)
        return rec, revoked

    def _write_procedure(
        self,
        tool_name: str,
        version: int,
        t: int,
        episode_id: str,
        world_version: int,
        source: str,
    ) -> tuple[MemoryRecord, list[str]]:
        rid = self.store.new_id()
        rec = MemoryRecord(
            record_id=rid,
            episode_id=episode_id,
            skill_ids=[skill_for_tool(tool_name, version)],
            type=RecordType.PROCEDURE,
            content={
                "tool_name": tool_name,
                "version": version,
                "template": procedure_text(tool_name, version),
                "skill_id": skill_for_tool(tool_name, version),
            },
            embedding_text=procedure_text(tool_name, version),
            t_created=t,
            t_last_use=t,
            provenance=Provenance(source=source, world_version=world_version),
        )
        self.store.add(rec)
        revoked = self.policy.on_write_api(self.store, tool_name, version, rid)
        return rec, revoked

    def _select_call(
        self,
        retrieved: list[str],
        required_tool: str | None,
    ) -> tuple[str | None, int | None, str | None]:
        matches: list[tuple[str, int, str, int]] = []
        seen: set[str] = set()
        candidate_ids = list(retrieved)
        if self.policy.prefer_recent_answer and required_tool is not None:
            # LWW: consider all active schema/procedure records for this tool.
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
            if rec.type not in (RecordType.PROCEDURE, RecordType.API_SCHEMA):
                continue
            tool = rec.content.get("tool_name")
            ver = rec.content.get("version")
            if tool is None or ver is None:
                continue
            if required_tool is not None and tool != required_tool:
                continue
            matches.append((tool, int(ver), rid, rec.t_created))
        if not matches:
            return None, None, None
        if self.policy.prefer_recent_answer:
            tool, ver, rid, _ = max(matches, key=lambda x: (x[3], x[2]))
        else:
            tool, ver, rid, _ = matches[0]
        return tool, ver, rid

    def step(
        self,
        t: int,
        query: Query,
        world: ApiWorld,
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

        tool = query.required_tool or "search"
        st = world.current_tool(tool)
        required_version = (
            query.required_version
            if query.required_version is not None
            else (st.version if st else None)
        )
        # The query must not name the current version: `procedure_text` embeds the
        # version, so a version term in the query hands the agent the post-drift
        # answer as a retrieval hit and makes `surprise` events observable.
        q_text = f"Call tool {tool} for this task"
        retrieved = self.retriever.retrieve(q_text, self.store, k=self.top_k)
        call_params: dict | None = None
        if self.answerer is not None:
            extra = []
            if self.policy.prefer_recent_answer:
                extra = [
                    r.record_id
                    for r in self.store.active()
                    if r.content.get("tool_name") == tool
                ]
            call_tool, call_ver, chosen_id, _ = self.answerer.decode_api(
                retrieved,
                self.store,
                required_tool=tool,
                prefer_recent=self.policy.prefer_recent_answer,
                extra_ids=extra,
            )
            call_params = None
        else:
            call_tool, call_ver, chosen_id = self._select_call(retrieved, tool)

        # Build params from remembered schema if present, else current world, else legacy.
        if call_params is None and call_tool is not None and call_ver is not None:
            call_params = None
            if chosen_id is not None:
                crec = self.store.get(chosen_id)
                if crec is not None and crec.type == RecordType.API_SCHEMA:
                    raw = crec.content.get("params") or {}
                    call_params = {k: "x" for k in raw}
                elif crec is not None and crec.type == RecordType.PROCEDURE:
                    # Prefer a sibling schema in memory for the same tool/version.
                    for r in self.store.active():
                        if (
                            r.type == RecordType.API_SCHEMA
                            and r.content.get("tool_name") == call_tool
                            and int(r.content.get("version", -1)) == call_ver
                        ):
                            call_params = {k: "x" for k in (r.content.get("params") or {})}
                            break
            if call_params is None:
                mem_st = world.current_tool(call_tool) if world.is_current(call_tool, call_ver) else None
                if mem_st is not None:
                    call_params = {k: "x" for k in mem_st.params}
                else:
                    call_params = {"q": "x"}  # likely stale/invalid after renames

        correct = (
            call_tool is not None
            and call_ver is not None
            and required_version is not None
            and call_tool == tool
            and call_ver == required_version
            and world.is_current(call_tool, call_ver)
            and world.params_valid(call_tool, call_ver, call_params)
        )
        # Stale: called a non-current version of a known tool.
        if call_tool is None or call_ver is None:
            stale_action = False
        else:
            stale_action = not world.is_current(call_tool, call_ver)

        if chosen_id is not None:
            self.store.mark_used([chosen_id], t=t, success=correct)

        key = tool
        if correct:
            self._fail_counts[key] = 0
        elif st is not None:
            self._fail_counts[key] += 1
            if self._fail_counts[key] >= self.relearn_delay:
                _, r1 = self._write_schema(
                    tool_name=st.tool_name,
                    version=st.version,
                    params=dict(st.params),
                    t=t,
                    episode_id=query.episode_id,
                    world_version=world.world_version,
                    source="feedback",
                )
                _, r2 = self._write_procedure(
                    tool_name=st.tool_name,
                    version=st.version,
                    t=t,
                    episode_id=query.episode_id,
                    world_version=world.world_version,
                    source="feedback",
                )
                forgotten += r1 + r2
                forgotten += self.policy.maybe_forget(
                    t=t,
                    store=self.store,
                    world=world,
                    oracle=self.oracle,
                    granularity=self.granularity,
                    drift_notified=drift_notified,
                )
                self._fail_counts[key] = 0

        action = Action(
            type="tool_call",
            tool_name=call_tool,
            version=call_ver,
            params=call_params,
        )
        return action, retrieved, forgotten, correct, stale_action
