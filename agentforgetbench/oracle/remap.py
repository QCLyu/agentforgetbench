"""Oracle labeling for language-map remaps (SPEC §5 / §7.3).

Transition memories are stored as facts (from_room, direction, to_room).
Labeling reuses the factual obsolete/valid rule against RemapWorld.current_value.
Skill IDs are regions (`skill_region_*`), so τ=1.0 skill forget is non-vacuous
after a full region_remap and vacuous after a partial edge_reroute.
"""

from __future__ import annotations

from agentforgetbench.oracle.factual import FactualOracle


class RemapOracle(FactualOracle):
    """Same token/episode/skill expansion as factual; world is RemapWorld."""
