from __future__ import annotations

from agentforgetbench.worlds.factual import FactualWorld
from agentforgetbench.worlds.remap import RemapWorld


def test_factual_story_rendering_removes_identifier_values():
    world = FactualWorld(
        n_entities=20,
        n_attributes=5,
        T=80,
        seed=4,
        rendering="story",
    )
    world.setup()
    assert all(not entity.startswith("Entity_") for entity in world.entities)
    rendered_values = {str(value) for value in world.facts.values()}
    assert all(
        not value.startswith(("City_", "Curr_", "Leader_", "Lang_"))
        for value in rendered_values
    )


def test_factual_story_rendering_preserves_hidden_schedule_geometry():
    identifiers = FactualWorld(n_entities=20, T=80, seed=7)
    story = FactualWorld(n_entities=20, T=80, seed=7, rendering="story")
    identifiers.setup()
    story.setup()

    assert list(identifiers.drifts) == list(story.drifts)
    for timestep in identifiers.drifts:
        left = identifiers.drifts[timestep]
        right = story.drifts[timestep]
        assert left.mode == right.mode
        assert [change.attribute for change in left.changes] == [
            change.attribute for change in right.changes
        ]
        assert len(left.changes) == len(right.changes)


def test_map_story_rendering_uses_named_game_locations():
    world = RemapWorld(
        n_rooms=48,
        n_regions=4,
        T=80,
        seed=2,
        rendering="story",
    )
    world.setup()
    assert "Repair Workshop" in world.rooms
    assert "Main Archive" in world.rooms
    assert all("_" not in room for room in world.rooms)
