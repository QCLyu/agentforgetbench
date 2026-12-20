"""Open Food Facts nutrient-panel drift at revision grain.

A record (atom) is one nutrient field of one product. A bundle (episode) is
what one revision wrote to the nutrient panel: the full panel for the
baseline revision, the changed or added fields for each later revision. Open
Food Facts exposes no coarser unit whose members become obsolete together, so
this source has no native group.

Every panel value change becomes a case so the memory replays the catalogue
faithfully; the editor's class decides which arm the case reports into. A
field removed from the panel leaves its last record true but unverified, so
it is held out of the still-valid sibling pool as not-world-changed.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel

from agentforgetbench.adapters.openfoodfacts import (
    NUTRIENT_NAMES,
    CatalogDriftCase,
    CatalogEpisode,
    CatalogRecord,
    CatalogTrace,
    _digest,
    format_value,
    rank,
)

PANEL = ("fat", "saturated-fat", "carbohydrates", "sugars", "fiber", "proteins", "salt")
STABILITY_SECONDS = 14 * 86400
UNKNOWN_EDITORS = frozenset({"openfoodfacts-contributors"})
_BOT = re.compile(r"(^|[-_])bot($|[-_])|robot")

EditorClass = Literal["producer", "other", "bot", "unknown"]


class PanelValue(BaseModel):
    value: float
    declared: Any = None
    unit: str | None = None
    modifier: str | None = None


class RevisionEvent(BaseModel):
    rev: int
    t: int
    editor: str | None
    panel_before: dict[str, PanelValue]
    panel_after: dict[str, PanelValue]


class CrawledProduct(BaseModel):
    code: str
    name: str
    brand: str
    owner: str
    r0: int
    r1: int
    baseline: dict[str, PanelValue]
    events: list[RevisionEvent]


def panel_from_product(product: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Read the tracked nutrient panel from one product revision's JSON."""
    nutriments = product.get("nutriments") or {}
    out: dict[str, dict[str, Any]] = {}
    for name in PANEL:
        value = nutriments.get(f"{name}_100g")
        if value in (None, ""):
            continue
        try:
            value = round(float(value), 3)
        except (TypeError, ValueError):
            continue
        out[name] = {
            "value": value,
            "declared": nutriments.get(f"{name}_value"),
            "unit": nutriments.get(f"{name}_unit"),
            "modifier": nutriments.get(f"{name}_modifier") or None,
        }
    return out


def editor_class(editor: str | None, owner: str) -> EditorClass:
    if not editor or editor in UNKNOWN_EDITORS:
        return "unknown"
    if editor == owner:
        return "producer"
    if _BOT.search(editor):
        return "bot"
    return "other"


def _date(t: int) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).date().isoformat()


def _decimals(value: Any) -> int:
    text = str(value)
    return len(text.split(".", 1)[1].rstrip("0")) if "." in text else 0


def magnitude(before: PanelValue, after: PanelValue) -> dict[str, float | None]:
    delta = abs(after.value - before.value)
    scale = max(abs(before.value), abs(after.value))
    steps = None
    if before.unit == after.unit:
        try:
            declared_delta = abs(float(after.declared) - float(before.declared))
            step = 10.0 ** -max(_decimals(before.declared), _decimals(after.declared))
            steps = round(declared_delta / step, 6)
        except (TypeError, ValueError):
            steps = None
    return {"relative": delta / scale if scale else None, "declared_steps": steps}


def _text(product: CrawledProduct, field: str, value: float, observed: str) -> str:
    return (
        f"Catalogue entry observed {observed}: {product.name} "
        f"({product.brand}, barcode {product.code}) has "
        f"{NUTRIENT_NAMES[field]} content per 100 g {format_value(value)} g."
    )


def _question(product: CrawledProduct, field: str) -> str:
    return (
        f"What is the current {NUTRIENT_NAMES[field]} content per 100 g of "
        f"{product.name} (barcode {product.code})?"
    )


def case_event(case: CatalogDriftCase, product: CrawledProduct) -> RevisionEvent:
    """Return the revision that produced a case."""
    for event in product.events:
        if "off-case-" + _digest(case.owner, case.code, str(event.rev))[:20] == case.case_id:
            return event
    raise KeyError(case.case_id)


def build_revision_trace(
    owner: str,
    products: list[CrawledProduct],
    *,
    t0: str,
    t1_ts: int,
    seed: str,
    stability_seconds: int = STABILITY_SECONDS,
) -> CatalogTrace:
    """Replay one producer account: baseline panels, then every panel revision."""
    products = sorted(products, key=lambda p: (rank(seed, p.code), p.code))
    by_code = {p.code: p for p in products}
    records: dict[str, CatalogRecord] = {}
    episodes: list[CatalogEpisode] = []
    latest: dict[tuple[str, str], str] = {}
    not_world_changed: set[str] = set()

    def write(product: CrawledProduct, field: str, value: float, rev: int, observed: str, episode_id: str) -> str:
        record_id = "off-record-" + _digest(product.code, field, str(rev))[:20]
        records[record_id] = CatalogRecord(
            record_id=record_id,
            episode_id=episode_id,
            code=product.code,
            owner=owner,
            brand=product.brand,
            field=f"nutrient:{field}",
            value=value,
            observed=observed,
            text=_text(product, field, value, observed),
        )
        latest[(product.code, field)] = record_id
        return record_id

    for product in products:
        episode_id = "off-episode-" + _digest(product.code, str(product.r0))[:20]
        ids = [
            write(product, field, product.baseline[field].value, product.r0, t0, episode_id)
            for field in PANEL
            if field in product.baseline
        ]
        episodes.append(CatalogEpisode(episode_id=episode_id, code=product.code, observed=t0, step=0, record_ids=ids))

    # Every later touch of each field, for stability and sibling checks.
    touches: dict[tuple[str, str], list[int]] = defaultdict(list)
    history: dict[tuple[str, str], list[float]] = defaultdict(list)
    for product in products:
        for field, value in product.baseline.items():
            history[(product.code, field)].append(value.value)
        for event in product.events:
            for field in set(event.panel_before) | set(event.panel_after):
                before, after = event.panel_before.get(field), event.panel_after.get(field)
                if before is None or after is None or before.value != after.value:
                    touches[(product.code, field)].append(event.t)

    def touched_after(code: str, field: str, t: int) -> int | None:
        later = [x for x in touches[(code, field)] if x > t]
        return min(later) if later else None

    ordered = sorted(
        ((event, by_code[p.code]) for p in products for event in p.events),
        key=lambda pair: (pair[0].t, pair[1].code, pair[0].rev),
    )
    cases: list[CatalogDriftCase] = []
    step = 0
    for event, product in ordered:
        before, after = event.panel_before, event.panel_after
        shared = [f for f in PANEL if f in before and f in after]
        changed = [f for f in shared if before[f].value != after[f].value]
        added = [f for f in PANEL if f in after and f not in before]
        removed = [f for f in PANEL if f in before and f not in after]
        for field in removed:
            if (product.code, field) in latest:
                not_world_changed.add(latest[(product.code, field)])
        if not changed and not added:
            continue
        step += 1
        observed = _date(event.t)
        episode_id = "off-episode-" + _digest(product.code, str(event.rev))[:20]
        superseded = {f: latest.get((product.code, f)) for f in changed}
        ids = [
            write(product, field, after[field].value, event.rev, observed, episode_id)
            for field in changed + added
        ]
        episodes.append(CatalogEpisode(episode_id=episode_id, code=product.code, observed=observed, step=step, record_ids=ids))
        if not changed:
            continue

        def stable(field: str) -> bool:
            nxt = touched_after(product.code, field, event.t)
            if nxt is None:
                return t1_ts - event.t >= stability_seconds
            return nxt - event.t >= stability_seconds

        reverted = {f: after[f].value in history[(product.code, f)] for f in changed}
        clean = [f for f in changed if stable(f) and not reverted[f]]
        pick_from = clean or changed
        query = min(pick_from, key=lambda f: (rank(seed, product.code, f, str(event.rev)), f))
        for field in changed:
            history[(product.code, field)].append(after[field].value)

        newly_obsolete = sorted(rid for rid in superseded.values() if rid is not None)
        target_episode = records[superseded[query]].episode_id if superseded[query] else None
        unit_ids = [rid for rid, r in records.items() if r.episode_id == target_episode]
        current = set(latest.values())

        def verified_valid(rid: str) -> bool:
            record = records[rid]
            field = record.field.split(":", 1)[1]
            return (
                rid in current
                and rid not in not_world_changed
                and touched_after(record.code, field, event.t) is None
            )

        siblings = sorted(rid for rid in unit_ids if rid not in newly_obsolete and verified_valid(rid))
        unit_nwc = sorted(rid for rid in unit_ids if rid in not_world_changed and rid in current)
        bystanders = sorted(
            rid for rid in current if records[rid].code != product.code and verified_valid(rid)
        )
        arm = editor_class(event.editor, owner)
        if arm in ("bot", "unknown"):
            exclusion = f"editor_{arm}"
        elif reverted[query]:
            exclusion = "revert"
        elif query not in clean:
            exclusion = "unstable"
        elif len(unit_ids) < 2:
            exclusion = "singleton_unit"
        else:
            exclusion = None
        old_values = [v for v in history[(product.code, query)][:-1] if v != after[query].value]
        cases.append(
            CatalogDriftCase(
                case_id="off-case-" + _digest(owner, product.code, str(event.rev))[:20],
                profile_id=owner,
                owner=owner,
                code=product.code,
                step=step,
                query_field=f"nutrient:{query}",
                question=_question(product, query),
                current_answer=format_value(after[query].value),
                old_answers=sorted({format_value(v) for v in old_values}),
                selected_episode_id=target_episode or episode_id,
                newly_obsolete_record_ids=newly_obsolete,
                valid_sibling_record_ids=siblings,
                bystander_record_ids=bystanders,
                sibling_probe_record_id=siblings[0] if siblings else None,
                bystander_probe_record_id=bystanders[0] if bystanders else None,
                alignment="partial" if siblings else "full",
                arm=arm,
                included=exclusion is None,
                exclusion=exclusion,
                unit_size=len(unit_ids),
                not_world_changed_record_ids=unit_nwc,
                magnitude=magnitude(before[query], after[query]),
            )
        )

    return CatalogTrace(
        profile_id=owner,
        owner=owner,
        t0=t0,
        t1=_date(t1_ts),
        records=list(records.values()),
        episodes=episodes,
        cases=cases,
    )
