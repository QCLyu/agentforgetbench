"""Protocol-v0.7 grain vocabulary.

The frozen v0.6 values remain serialized as token/episode/skill.  New tracks
use mechanism-neutral names and record the legacy alias only when applicable.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel

from agentforgetbench.schema.models import Granularity


class GrainKind(str, Enum):
    RECORD = "record"
    SOURCE_BUNDLE = "source_bundle"
    NATIVE_GROUP = "native_group"


class GrainCoordinate(BaseModel):
    kind: GrainKind
    native_label: str
    legacy_v06: Granularity | None = None


V06_GRAIN_ALIASES = {
    Granularity.TOKEN: GrainKind.RECORD,
    Granularity.EPISODE: GrainKind.SOURCE_BUNDLE,
    Granularity.SKILL: GrainKind.NATIVE_GROUP,
}


def from_v06(
    granularity: Granularity,
    *,
    native_label: str | None = None,
) -> GrainCoordinate:
    """Translate a frozen coordinate without changing its stored v0.6 value."""
    return GrainCoordinate(
        kind=V06_GRAIN_ALIASES[granularity],
        native_label=native_label or granularity.value,
        legacy_v06=granularity,
    )
