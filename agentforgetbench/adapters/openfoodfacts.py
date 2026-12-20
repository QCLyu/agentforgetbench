"""Shared Open Food Facts trace models and formatting helpers.

Traces are built from per-product revision history by
``agentforgetbench.adapters.openfoodfacts_revisions``.
"""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel

NUTRIENT_NAMES = {
    "fat": "fat",
    "saturated-fat": "saturated fat",
    "carbohydrates": "carbohydrate",
    "sugars": "sugars",
    "salt": "salt",
    "proteins": "protein",
    "fiber": "fibre",
}


class CatalogRecord(BaseModel):
    record_id: str
    episode_id: str
    code: str
    owner: str
    brand: str
    field: str
    value: float | bool
    observed: str
    text: str


class CatalogEpisode(BaseModel):
    episode_id: str
    code: str
    observed: str
    step: int
    record_ids: list[str]


class CatalogDriftCase(BaseModel):
    case_id: str
    profile_id: str
    owner: str
    code: str
    step: int
    query_field: str
    question: str
    current_answer: str
    old_answers: list[str]
    selected_episode_id: str
    newly_obsolete_record_ids: list[str]
    valid_sibling_record_ids: list[str]
    bystander_record_ids: list[str]
    sibling_probe_record_id: str | None
    bystander_probe_record_id: str | None
    alignment: Literal["full", "partial"]
    arm: str = "producer"
    included: bool = True
    exclusion: str | None = None
    unit_size: int | None = None
    not_world_changed_record_ids: list[str] = []
    magnitude: dict[str, float | None] | None = None


class CatalogTrace(BaseModel):
    schema_version: int = 1
    profile_id: str
    owner: str
    t0: str
    t1: str
    records: list[CatalogRecord]
    episodes: list[CatalogEpisode]
    cases: list[CatalogDriftCase]


def _digest(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def rank(seed: str, *parts: str) -> int:
    return int(_digest(seed, *parts), 16)


def clean_number(value: float) -> float:
    """Undo float32 storage noise (3.5999999 -> 3.6)."""
    return round(float(value), 3)


def format_value(value: float | bool) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{clean_number(value):g}"


def label_name(tag: str) -> str:
    return tag.split(":", 1)[-1].replace("-", " ")
