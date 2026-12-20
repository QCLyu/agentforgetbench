"""Factual knowledge world with controllable drift (SPEC §7.1)."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Any, Literal

from agentforgetbench.schema import DriftEvent, FactChange, Query, SkillSpec
from agentforgetbench.worlds.narrative import STORY_VALUE_POOLS, story_entity_names


ATTRIBUTES = ["capital", "currency", "leader", "population_band", "language"]
VALUE_POOLS = {
    "capital": [f"City_{i}" for i in range(20)],
    "currency": [f"Curr_{i}" for i in range(12)],
    "leader": [f"Leader_{i}" for i in range(25)],
    "population_band": ["tiny", "small", "medium", "large", "huge"],
    "language": [f"Lang_{i}" for i in range(15)],
}


def fact_text(subject: str, attribute: str, value: Any) -> str:
    return f"The {attribute} of {subject} is {value}."


def skill_for_attribute(attribute: str) -> str:
    return f"skill_fact_{attribute}"


@dataclass
class FactualWorld:
    n_entities: int = 100
    n_attributes: int = 5
    T: int = 500
    drift_rate: float = 0.05
    scheduled_frac: float = 0.7
    retention_probe_frac: float = 0.3
    facts_per_episode: int = 1  # >1 → multi-fact seed episodes (episode ≠ token)
    # explicit: feedback restates the attribute. implicit: Type-I soft evidence
    # first (SPEC §7.1); policies never see drift notification.
    conflict_mode: Literal["explicit", "implicit"] = "explicit"
    rendering: Literal["identifiers", "story"] = "identifiers"
    seed: int = 0
    attributes: list[str] = field(default_factory=lambda: list(ATTRIBUTES))
    entities: list[str] = field(default_factory=list)
    facts: dict[tuple[str, str], Any] = field(default_factory=dict)
    world_version: int = 1
    drifts: dict[int, DriftEvent] = field(default_factory=dict)
    skills: list[SkillSpec] = field(default_factory=list)
    queries: list[Query] = field(default_factory=list)
    stable_keys: set[tuple[str, str]] = field(default_factory=set)
    episode_of_key: dict[tuple[str, str], str] = field(default_factory=dict)
    rng: random.Random = field(default_factory=random.Random)

    def setup(self) -> None:
        self.rng = random.Random(self.seed)
        self.attributes = list(ATTRIBUTES[: self.n_attributes])
        if self.rendering == "story":
            self.entities = story_entity_names(self.n_entities)
        else:
            self.entities = [f"Entity_{i:03d}" for i in range(self.n_entities)]
        self.facts = {}
        for ent in self.entities:
            for attr in self.attributes:
                self.facts[(ent, attr)] = self.rng.choice(self._value_pool(attr))
        self.stable_keys = set(self.facts.keys())
        self.world_version = 1
        self.skills = [
            SkillSpec(
                skill_id=skill_for_attribute(attr),
                granule="fact_domain",
                attributes=[attr],
                subjects=list(self.entities),
                canonical_keys=[{"attribute": attr}],
            )
            for attr in self.attributes
        ]
        self._assign_seed_episodes()
        self._build_drift_schedule()
        self._build_queries()

    def _assign_seed_episodes(self) -> None:
        """Bundle seed facts into shared episode_ids (SPEC §7.4).

        Uses an independent RNG so `facts_per_episode` does not change the
        drift/query schedule for the same `seed`.
        """
        keys = sorted(self.facts.keys())
        ep_rng = random.Random(self.seed + 9176)
        ep_rng.shuffle(keys)
        m = max(1, int(self.facts_per_episode))
        self.episode_of_key = {}
        for i in range(0, len(keys), m):
            ep = f"ep_seed_{i // m:04d}"
            for key in keys[i : i + m]:
                self.episode_of_key[key] = ep

    def seed_episode_id(self, subject: str, attribute: str) -> str:
        return self.episode_of_key.get(
            (subject, attribute), f"ep_seed_{subject}_{attribute}"
        )

    def _build_drift_schedule(self) -> None:
        """Schedule which keys drift when; values are resolved at apply_drift time.

        Cadence ≈ 8 events / 100 steps; keys/event chosen so total atom-hits
        ≈ drift_rate * n_atoms * (T/100) (SPEC §4.5).
        ``drift_rate <= 0`` → no-drift control (empty schedule).
        """
        self.drifts = {}
        if self.drift_rate <= 0:
            return
        mutable = list(self.facts.keys())
        atoms = len(mutable)
        n_events = max(1, min(self.T - 30, int(self.T / 100 * 8)))
        event_times = sorted(
            self.rng.sample(range(20, self.T - 10), k=min(n_events, self.T - 30))
        )
        expected_hits = max(
            1, int(round(self.drift_rate * atoms * max(self.T / 100.0, 1.0)))
        )
        k = max(1, int(round(expected_hits / max(len(event_times), 1))))
        k = min(k, atoms)
        for i, t in enumerate(event_times):
            # Always draw scheduled/surprise so the RNG stream (and thus which
            # keys drift) matches explicit mode for the same seed. Implicit
            # then forces surprise so policies never get a drift bell.
            drawn = (
                "scheduled" if self.rng.random() < self.scheduled_frac else "surprise"
            )
            mode = "surprise" if self.conflict_mode == "implicit" else drawn
            keys = self.rng.sample(mutable, k=min(k, len(mutable)))
            changes: list[FactChange] = []
            for j, (subj, attr) in enumerate(keys):
                # Placeholder values; apply_drift resolves against live world state.
                changes.append(
                    FactChange(
                        change_id=f"chg_{i:03d}_{j:02d}",
                        kind="fact_update",
                        subject=subj,
                        attribute=attr,
                        old_value=None,
                        new_value=None,
                    )
                )
            self.drifts[t] = DriftEvent(
                t=t,
                drift_id=f"drift_{i:03d}",
                drift_type="factual",
                mode=mode,
                changes=changes,
                invalidation="partial" if len(changes) < atoms // 4 else "full",
            )

    def _build_queries(self) -> None:
        self.queries = []
        keys = list(self.facts.keys())
        for t in range(1, self.T + 1):
            subj, attr = self.rng.choice(keys)
            is_ret = self.rng.random() < self.retention_probe_frac
            self.queries.append(
                Query(
                    query_id=f"q_{t:04d}",
                    subject=subj,
                    attribute=attr,
                    episode_id=f"ep_{t:04d}",
                    skill_id=skill_for_attribute(attr),
                    is_retention_probe=is_ret,
                )
            )

    def apply_drift(self, t: int) -> DriftEvent | None:
        event = self.drifts.get(t)
        if event is None:
            return None
        resolved: list[FactChange] = []
        for ch in event.changes:
            key = (ch.subject, ch.attribute)
            if ch.kind == "fact_update":
                old = self.facts.get(key)
                pool = self._value_pool(ch.attribute)
                candidates = [v for v in pool if v != old]
                new = self.rng.choice(candidates) if candidates else ch.new_value
                if old is not None and new is not None:
                    self.facts[key] = new
                resolved.append(
                    ch.model_copy(update={"old_value": old, "new_value": new})
                )
                self.stable_keys.discard(key)
            elif ch.kind == "fact_delete":
                old = self.facts.pop(key, None)
                resolved.append(ch.model_copy(update={"old_value": old, "new_value": None}))
                self.stable_keys.discard(key)
        self.world_version += 1
        return event.model_copy(update={"changes": resolved})

    def current_value(self, subject: str, attribute: str) -> Any | None:
        return self.facts.get((subject, attribute))

    def _value_pool(self, attribute: str) -> list[str]:
        pools = STORY_VALUE_POOLS if self.rendering == "story" else VALUE_POOLS
        return pools[attribute]

    def pick_retention_key(self, rng: random.Random | None = None) -> tuple[str, str] | None:
        """Memory-independent still-valid probe key (never-drifted atoms)."""
        rng = rng or self.rng
        if not self.stable_keys:
            return None
        return rng.choice(sorted(self.stable_keys))

    def config_hash(self) -> str:
        payload = {
            "n_entities": self.n_entities,
            "facts_per_episode": self.facts_per_episode,
            "n_attributes": self.n_attributes,
            "T": self.T,
            "drift_rate": self.drift_rate,
            "scheduled_frac": self.scheduled_frac,
            "retention_probe_frac": self.retention_probe_frac,
            "conflict_mode": self.conflict_mode,
            "seed": self.seed,
        }
        if self.rendering != "identifiers":
            payload["rendering"] = self.rendering
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]

    def drift_schedule_hash(self) -> str:
        # Hash key targets + times (values resolved at apply time).
        payload = [
            {
                "t": e.t,
                "drift_id": e.drift_id,
                "mode": e.mode,
                "keys": sorted((c.subject, c.attribute, c.kind) for c in e.changes),
            }
            for e in sorted(self.drifts.values(), key=lambda d: d.t)
        ]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
