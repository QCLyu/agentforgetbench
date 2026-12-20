"""Thin language-map world: named rooms and exits, remapped in text (SPEC §7.3).

Not MiniGrid / pixels. Queries are English lookup of directed exits:
"From the Archive, the north exit leads to which room?"
Drift rewires exits (edge) or a whole named region (skill).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Any, Literal

from agentforgetbench.schema import DriftEvent, EnvChange, Query, SkillSpec
from agentforgetbench.worlds.narrative import STORY_ROOMS_BY_REGION


DIRECTIONS = ["north", "south", "east", "west"]

ROOMS_BY_REGION: dict[str, list[str]] = {
    "public": ["Lobby", "Atrium", "Courtyard", "Gallery"],
    "research": ["Lab", "Studio", "Observatory", "Greenhouse"],
    "ops": ["Workshop", "Dock", "Office", "Kitchen"],
    "archive": ["Archive", "Library", "Vault", "Stacks"],
}

REGION_ORDER = list(ROOMS_BY_REGION.keys())


def edge_text(from_room: str, direction: str, to_room: str) -> str:
    return f"From the {from_room}, the {direction} exit leads to the {to_room}."


def skill_for_region(region: str) -> str:
    return f"skill_region_{region}"


def _room_pool(
    n_rooms: int,
    n_regions: int,
    rendering: Literal["identifiers", "story"] = "identifiers",
) -> dict[str, list[str]]:
    """Slice or extend the named-room pool to exactly n_rooms across n_regions."""
    n_regions = max(1, min(n_regions, n_rooms))
    base_per = n_rooms // n_regions
    extra = n_rooms % n_regions
    out: dict[str, list[str]] = {}
    used: set[str] = set()
    for i, region in enumerate(REGION_ORDER[:n_regions]):
        need = base_per + (1 if i < extra else 0)
        source = STORY_ROOMS_BY_REGION if rendering == "story" else ROOMS_BY_REGION
        names = list(source[region])
        k = 0
        while len(names) < need:
            cand = f"{region.title()}_{k:02d}"
            k += 1
            if cand not in used and cand not in names:
                names.append(cand)
        chosen = []
        for name in names:
            if len(chosen) >= need:
                break
            if name not in used:
                chosen.append(name)
                used.add(name)
        out[region] = chosen
    return out


@dataclass
class RemapWorld:
    n_rooms: int = 16
    n_regions: int = 4
    n_exits_per_room: int = 2
    T: int = 500
    drift_rate: float = 0.05
    scheduled_frac: float = 0.7
    retention_probe_frac: float = 0.3
    n_protected_regions: int = 1
    edges_per_episode: int = 1  # >1 → mixed seed episodes (episode ≠ token)
    region_remap_frac: float = 0.5  # rest are edge_reroute
    rendering: Literal["identifiers", "story"] = "identifiers"
    seed: int = 0
    rooms: list[str] = field(default_factory=list)
    region_of: dict[str, str] = field(default_factory=dict)
    edges: dict[tuple[str, str], str] = field(default_factory=dict)
    world_version: int = 1
    drifts: dict[int, DriftEvent] = field(default_factory=dict)
    skills: list[SkillSpec] = field(default_factory=list)
    queries: list[Query] = field(default_factory=list)
    protected_regions: set[str] = field(default_factory=set)
    protected_keys: set[tuple[str, str]] = field(default_factory=set)
    stable_keys: set[tuple[str, str]] = field(default_factory=set)
    episode_of_key: dict[tuple[str, str], str] = field(default_factory=dict)
    rng: random.Random = field(default_factory=random.Random)

    def setup(self) -> None:
        self.rng = random.Random(self.seed)
        pool = _room_pool(self.n_rooms, self.n_regions, self.rendering)
        self.region_of = {}
        self.rooms = []
        for region, names in pool.items():
            for name in names:
                self.region_of[name] = region
                self.rooms.append(name)
        n_prot = min(
            max(1, self.n_protected_regions),
            max(1, len(pool) - 1) if len(pool) > 1 else 1,
        )
        region_names = list(pool.keys())
        self.protected_regions = set(self.rng.sample(region_names, k=n_prot))
        self._build_edges()
        self.protected_keys = {
            k for k in self.edges if self.region_of[k[0]] in self.protected_regions
        }
        self.stable_keys = set(self.edges.keys())
        self.world_version = 1
        self._assign_seed_episodes()
        self._refresh_skills()
        self._build_drift_schedule()
        self._build_queries()

    def _build_edges(self) -> None:
        """Directed named exits; no grid geometry (language map, not MiniGrid)."""
        self.edges = {}
        n_exits = max(1, min(len(DIRECTIONS), self.n_exits_per_room))
        for room in self.rooms:
            others = [r for r in self.rooms if r != room]
            dirs = list(DIRECTIONS[:n_exits])
            self.rng.shuffle(dirs)
            self.rng.shuffle(others)
            for d, dest in zip(dirs, others):
                self.edges[(room, d)] = dest

    def _assign_seed_episodes(self) -> None:
        """Bundle seed edges; independent RNG so M does not change drift/queries."""
        keys = sorted(self.edges.keys())
        ep_rng = random.Random(self.seed + 9176)
        ep_rng.shuffle(keys)
        m = max(1, int(self.edges_per_episode))
        self.episode_of_key = {}
        for i in range(0, len(keys), m):
            ep = f"ep_seed_{i // m:04d}"
            for key in keys[i : i + m]:
                self.episode_of_key[key] = ep

    def seed_episode_id(self, from_room: str, direction: str) -> str:
        return self.episode_of_key.get(
            (from_room, direction), f"ep_seed_{from_room}_{direction}"
        )

    def _refresh_skills(self) -> None:
        by_region: dict[str, list[tuple[str, str]]] = {}
        for (frm, d) in self.edges:
            by_region.setdefault(self.region_of[frm], []).append((frm, d))
        self.skills = [
            SkillSpec(
                skill_id=skill_for_region(region),
                granule="env_region",
                subjects=sorted({frm for frm, _ in keys}),
                canonical_keys=[
                    {"from_room": frm, "direction": d} for frm, d in sorted(keys)
                ],
            )
            for region, keys in sorted(by_region.items())
        ]

    def _mutable_keys(self) -> list[tuple[str, str]]:
        return [k for k in self.edges if k not in self.protected_keys]

    def _mutable_regions(self) -> list[str]:
        return sorted(
            r for r in set(self.region_of.values()) if r not in self.protected_regions
        )

    def _build_drift_schedule(self) -> None:
        """Atom-hits ≈ drift_rate * n_edges * (T/100), like factual (SPEC §4.5).

        Small maps (few exits) cannot raise keys/event, so shrink n_events
        until the scheduled hit count tracks r.

        A ``region_remap`` invalidates *every* mutable edge in its region — that
        is the point of the region grain — so it lands far more atom-hits than an
        ``edge_reroute``. The event count is therefore derived from the expected
        hits of the region/edge *mix*, not from ``k`` alone. Without this,
        raising ``region_remap_frac`` from 0 to 1 multiplied realized drift by
        ~8x, confounding the token-vs-skill alignment panel with drift volume.
        """
        self.drifts = {}
        mutable = self._mutable_keys()
        atoms = max(1, len(mutable))
        n_events = max(1, min(self.T - 30, int(self.T / 100 * 8)))
        expected_hits = max(
            1, int(round(self.drift_rate * len(self.edges) * max(self.T / 100.0, 1.0)))
        )
        k = max(1, int(round(expected_hits / max(n_events, 1))))
        k = min(k, atoms)
        if k <= 1:
            n_events = max(1, min(self.T - 30, expected_hits))
            k = max(1, int(round(expected_hits / max(n_events, 1))))
            k = min(k, atoms)
        mutable_regions = self._mutable_regions()

        # Rescale the event count by expected hits per event under the mix.
        region_frac = self.region_remap_frac if mutable_regions else 0.0
        if region_frac > 0.0:
            sizes = [
                sum(1 for key in mutable if self.region_of[key[0]] == region)
                for region in mutable_regions
            ]
            avg_region = (sum(sizes) / len(sizes)) if sizes else float(k)
            hits_per_event = region_frac * avg_region + (1.0 - region_frac) * k
            if hits_per_event > 0:
                n_events = max(
                    1,
                    min(self.T - 30, int(round(expected_hits / hits_per_event))),
                )
        event_times = sorted(
            self.rng.sample(range(20, self.T - 10), k=min(n_events, self.T - 30))
        )

        for i, t in enumerate(event_times):
            mode = (
                "scheduled" if self.rng.random() < self.scheduled_frac else "surprise"
            )
            use_region = (
                bool(mutable_regions)
                and self.rng.random() < self.region_remap_frac
            )
            if use_region:
                region = self.rng.choice(mutable_regions)
                keys = [
                    key
                    for key in mutable
                    if self.region_of[key[0]] == region
                ]
                kind = "region_remap"
                invalidation = "full"
            else:
                keys = self.rng.sample(mutable, k=min(k, len(mutable)))
                kind = "edge_reroute"
                invalidation = "partial"
                region = None
            if not keys:
                continue
            changes: list[EnvChange] = []
            for j, (frm, d) in enumerate(keys):
                changes.append(
                    EnvChange(
                        change_id=f"chg_{i:03d}_{j:02d}",
                        kind=kind,  # type: ignore[arg-type]
                        from_room=frm,
                        direction=d,
                        old_to=None,
                        new_to=None,
                        region=region or self.region_of[frm],
                    )
                )
            self.drifts[t] = DriftEvent(
                t=t,
                drift_id=f"drift_{i:03d}",
                drift_type="environment",
                mode=mode,
                changes=changes,
                invalidation=invalidation,
            )

    def _build_queries(self) -> None:
        self.queries = []
        keys = list(self.edges.keys())
        for t in range(1, self.T + 1):
            frm, d = self.rng.choice(keys)
            is_ret = self.rng.random() < self.retention_probe_frac
            self.queries.append(
                Query(
                    query_id=f"q_{t:04d}",
                    subject=frm,
                    attribute=d,
                    episode_id=f"ep_{t:04d}",
                    skill_id=skill_for_region(self.region_of[frm]),
                    is_retention_probe=is_ret,
                    task=f"From the {frm}, the {d} exit leads to which room?",
                )
            )

    def _rewire(self, frm: str, direction: str) -> tuple[str | None, str | None]:
        old = self.edges.get((frm, direction))
        others = [r for r in self.rooms if r != frm and r != old]
        if not others:
            others = [r for r in self.rooms if r != frm]
        if not others:
            return old, old
        new = self.rng.choice(others)
        self.edges[(frm, direction)] = new
        self.stable_keys.discard((frm, direction))
        return old, new

    def apply_drift(self, t: int) -> DriftEvent | None:
        event = self.drifts.get(t)
        if event is None:
            return None
        resolved: list[EnvChange] = []
        for ch in event.changes:
            assert isinstance(ch, EnvChange)
            key = (ch.from_room, ch.direction)
            if key in self.protected_keys:
                continue
            if key not in self.edges:
                continue
            old, new = self._rewire(ch.from_room, ch.direction)
            resolved.append(
                ch.model_copy(
                    update={
                        "old_to": old,
                        "new_to": new,
                        "region": ch.region or self.region_of[ch.from_room],
                    }
                )
            )
        if not resolved:
            return None
        self.world_version += 1
        return event.model_copy(update={"changes": resolved})

    def current_value(self, subject: str, attribute: str) -> Any | None:
        """Exit destination; same keying as factual (from_room, direction)."""
        return self.edges.get((subject, attribute))

    def pick_retention_key(
        self, rng: random.Random | None = None
    ) -> tuple[str, str] | None:
        """Protected-region exits only (never remapped)."""
        rng = rng or self.rng
        alive = sorted(self.protected_keys)
        if not alive:
            return None
        return rng.choice(alive)

    def config_hash(self) -> str:
        payload = {
            "n_rooms": self.n_rooms,
            "n_regions": self.n_regions,
            "n_exits_per_room": self.n_exits_per_room,
            "T": self.T,
            "drift_rate": self.drift_rate,
            "scheduled_frac": self.scheduled_frac,
            "n_protected_regions": self.n_protected_regions,
            "edges_per_episode": self.edges_per_episode,
            "region_remap_frac": self.region_remap_frac,
            "seed": self.seed,
        }
        if self.rendering != "identifiers":
            payload["rendering"] = self.rendering
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]

    def drift_schedule_hash(self) -> str:
        payload = [
            {
                "t": e.t,
                "drift_id": e.drift_id,
                "mode": e.mode,
                "keys": sorted(
                    (c.from_room, c.direction, c.kind, c.region)
                    for c in e.changes
                ),
            }
            for e in sorted(self.drifts.values(), key=lambda d: d.t)
        ]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
