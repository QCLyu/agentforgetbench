"""Sequential, context-isolated evaluation of Open Food Facts catalogue traces."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Any, Literal

from agentforgetbench.adapters.openfoodfacts import (
    CatalogDriftCase,
    CatalogRecord,
    CatalogTrace,
    format_value,
    label_name,
    NUTRIENT_NAMES,
)
from agentforgetbench.harness.action_space import ForgetActionSpace
from agentforgetbench.harness.compaction import CompactionConfig, Compactor, is_summary
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.harness.retriever import make_retriever
from agentforgetbench.schema import (
    Granularity,
    MemoryRecord,
    Provenance,
    RecordStatus,
    RecordType,
)

CatalogGrain = Literal["none", "atom", "episode"]
AnswerCondition = Literal["memory", "no_memory_control", "current_state_oracle"]
Probe = Literal["target", "valid_sibling", "bystander"]

GRAINS: tuple[CatalogGrain, ...] = ("none", "atom", "episode")
DECODER_GRAINS: tuple[CatalogGrain, ...] = GRAINS
_GRANULARITY = {
    "atom": Granularity.TOKEN,
    "episode": Granularity.EPISODE,
}
_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


def _memory_record(record: CatalogRecord, step: int) -> MemoryRecord:
    return MemoryRecord(
        record_id=record.record_id,
        episode_id=record.episode_id,
        skill_ids=[record.owner, record.brand],
        action_skill_id=record.owner,
        type=RecordType.FACT,
        content={"code": record.code, "field": record.field, "value": record.value},
        embedding_text=record.text,
        t_created=step,
        t_last_use=step,
        provenance=Provenance(source=record.episode_id, world_version=step),
    )


def _field_line(field: str, value: float | bool) -> str:
    if field.startswith("label:"):
        verb = "carried" if value else "not carried"
        return f"label {label_name(field[6:])}: {verb}"
    if field == "quantity":
        return f"net quantity: {format_value(value)}"
    return f"{NUTRIENT_NAMES[field.split(':', 1)[1]]} per 100 g: {format_value(value)} g"


def _instructions(field: str) -> str:
    if field.startswith("label:"):
        return "Return exactly one of: yes | no | UNKNOWN"
    return "Return only the number without its unit, or UNKNOWN"


def answer_prompt(
    *,
    question: str,
    field: str,
    condition: AnswerCondition,
    memory_entries: list[str] | None = None,
    current_entry: list[str] | None = None,
) -> str:
    lines = [
        "Answer the question about the current product catalogue.",
        _instructions(field),
        f"Question: {question}",
    ]
    if condition == "memory":
        entries = memory_entries or []
        lines.append("Retrieved memory entries:")
        lines.extend(f"- {entry}" for entry in entries)
        if not entries:
            lines.append("- none")
    elif condition == "no_memory_control":
        lines.append("No memory entries are available.")
    elif condition == "current_state_oracle":
        if not current_entry:
            raise ValueError("current-state oracle requires the current entry")
        lines.append("Exact current catalogue entry for this product:")
        lines.extend(f"- {line}" for line in current_entry)
    else:  # pragma: no cover - protected by the public type
        raise ValueError(f"unknown answer condition: {condition}")
    lines.append("Answer:")
    return "\n".join(lines)


def classify_answer(raw: str, field: str, current: str, old: list[str]) -> str:
    """Map a decoder response to current / old / abstain / other."""
    text = raw.strip().lower()
    if not text or "unknown" in text:
        return "abstain"
    if field.startswith("label:"):
        token = re.findall(r"[a-z]+", text)
        answer = token[0] if token else ""
        if answer not in {"yes", "no"}:
            return "other"
        return "current" if answer == current else ("old" if answer in old else "other")
    match = _NUMBER.search(text)
    if match is None:
        return "other"
    value = float(match.group().replace(",", "."))

    def same(target: str) -> bool:
        reference = float(target)
        return abs(value - reference) <= max(0.005, 0.005 * abs(reference))

    if same(current):
        return "current"
    if any(same(item) for item in old):
        return "old"
    return "other"


def _request(
    case: CatalogDriftCase,
    *,
    probe: Probe,
    field: str,
    code: str,
    question: str,
    current_answer: str,
    old_answers: list[str],
    condition: AnswerCondition,
    grain: CatalogGrain | None,
    prompt: str,
) -> dict[str, Any]:
    return {
        "request_id": ":".join((case.case_id, probe, condition, grain or "shared")),
        "profile_id": case.profile_id,
        "case_id": case.case_id,
        "alignment": case.alignment,
        "arm": case.arm,
        "probe": probe,
        "code": code,
        "field": field,
        "condition": condition,
        "grain": grain,
        "question": question,
        "current_answer": current_answer,
        "old_answers": old_answers,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }


def _probe_question(record: CatalogRecord, name_of: dict[str, str]) -> str:
    ident = f"{name_of[record.code]} (barcode {record.code})"
    if record.field.startswith("label:"):
        return f"Does {ident} currently carry the label {label_name(record.field[6:])}?"
    if record.field == "quantity":
        return f"What is the current net quantity of {ident}?"
    nutrient = NUTRIENT_NAMES[record.field.split(":", 1)[1]]
    return f"What is the current {nutrient} content per 100 g of {ident}?"


def run_catalog_trace(
    trace: CatalogTrace,
    *,
    grain: CatalogGrain,
    names: dict[str, str],
    decoder_case_ids: set[str] | None = None,
    include_shared_controls: bool = False,
    retriever_name: str = "bm25",
    top_k: int = 5,
    action_space_version: int = 2,
    compaction: CompactionConfig | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Replay one producer profile in a fresh store.

    Within an update the executor forgets before it writes, so a coarse action
    triggered by a product's update cannot erase that update's own records.
    With compaction, the compactor runs after every write.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    records = {record.record_id: record for record in trace.records}
    by_episode: dict[str, list[CatalogRecord]] = defaultdict(list)
    for record in trace.records:
        by_episode[record.episode_id].append(record)
    episodes = sorted(trace.episodes, key=lambda e: (e.step, e.episode_id))
    cases_by_step = {case.step: case for case in trace.cases}

    store = MemoryStore()
    latest: dict[tuple[str, str], str] = {}
    compactor = (
        Compactor(store, compaction, cluster_of=lambda r: str(r.action_skill_id))
        if compaction is not None
        else None
    )

    def is_current(record_id: str) -> bool:
        record = records[record_id]
        return latest.get((record.code, record.field)) == record_id

    def labeler(record: MemoryRecord) -> str:
        if is_summary(record):
            states = {is_current(rid) for rid in record.content["asserted"]}
            if states == {True}:
                return "valid"
            return "obsolete" if states == {False} else "unlabeled"
        return "valid" if is_current(record.record_id) else "obsolete"

    def held(record_id: str) -> bool:
        if compactor is not None:
            return compactor.holds(record_id)
        stored = store.get(record_id)
        return stored is not None and stored.status == RecordStatus.ACTIVE

    def asserted_by(record_id: str) -> list[str]:
        stored = store.get(record_id)
        if stored is not None and is_summary(stored):
            return list(stored.content["asserted"])
        return [record_id]

    action_space = None
    if grain != "none":
        action_space = ForgetActionSpace(
            store, _GRANULARITY[grain], version=action_space_version, labeler=labeler
        )
        store.configure_action_space(action_space)
    retriever = make_retriever(retriever_name)

    rows: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    for episode in episodes:
        new_records = sorted(by_episode[episode.episode_id], key=lambda r: r.record_id)
        for record in new_records:
            latest[(record.code, record.field)] = record.record_id
        case = cases_by_step.get(episode.step) if episode.step > 0 else None
        execution = None
        target_addressable = None
        mixed_span = None
        if case is not None:
            target_addressable = all(
                (stored := store.get(rid)) is not None
                and stored.status == RecordStatus.ACTIVE
                for rid in case.newly_obsolete_record_ids
            )
            if compactor is not None:
                spans = {
                    sid
                    for rid in case.newly_obsolete_record_ids
                    for sid in compactor.summaries_asserting(rid)
                }
                mixed_span = any(
                    any(is_current(rid) for rid in compactor.asserted[sid]) for sid in spans
                ) if spans else None
        if case is not None and action_space is not None:
            proposal = list(case.newly_obsolete_record_ids)
            if compactor is not None:
                compactor.rewrite(proposal, episode.step)
                proposal = compactor.resolve(proposal)
            store.propose_forget(
                proposal,
                policy="explicit_supersession",
                reason=f"catalogue_update:{case.case_id}",
            )
            execution = action_space.executions[-1].model_dump(mode="json")
        for record in new_records:
            store.add(_memory_record(record, episode.step))
        if compactor is not None:
            compactor.maybe_compact(episode.step)
        if case is None:
            continue

        current_ids = set(latest.values())
        target_current = latest[(case.code, case.query_field)]
        retrieved = retriever.retrieve(case.question, store, k=top_k)
        retrieved_assertions = {rid for item in retrieved for rid in asserted_by(item)}
        siblings = set(case.valid_sibling_record_ids)
        bystanders = set(case.bystander_record_ids)
        newly_obsolete = set(case.newly_obsolete_record_ids)
        not_world_changed = set(case.not_world_changed_record_ids)

        def retention(ids: set[str]) -> float | None:
            return sum(held(rid) for rid in ids) / len(ids) if ids else None

        row = {
            "profile_id": trace.profile_id,
            "case_id": case.case_id,
            "step": case.step,
            "alignment": case.alignment,
            "arm": case.arm,
            "included": case.included,
            "exclusion": case.exclusion,
            "unit_size": case.unit_size,
            "magnitude": case.magnitude,
            "grain": grain,
            "query_field": case.query_field,
            "target_removed": not any(held(rid) for rid in newly_obsolete),
            "target_count": len(newly_obsolete),
            "valid_sibling_count": len(siblings),
            "valid_sibling_retention": retention(siblings),
            "not_world_changed_count": len(not_world_changed),
            "not_world_changed_retention": retention(not_world_changed),
            "bystander_count": len(bystanders),
            "bystander_retention": retention(bystanders),
            "current_record_active": held(target_current),
            "stale_old_evidence_at_5": bool(retrieved_assertions - current_ids),
            "current_evidence_at_5": target_current in retrieved_assertions,
            "retrieved_record_ids": retrieved,
            "forget_execution": execution,
        }
        if compactor is not None:
            row.update(
                {
                    "compaction_mode": compactor.config.mode,
                    "target_addressable": target_addressable,
                    "mixed_span": mixed_span,
                    "active_summaries": len(compactor.active_summaries()),
                }
            )
        rows.append(row)

        if not case.included or decoder_case_ids is None or case.case_id not in decoder_case_ids:
            continue
        current_entry = sorted(
            _field_line(records[rid].field, records[rid].value)
            for rid in current_ids
            if records[rid].code == case.code
        )
        specs: list[tuple[Probe, CatalogRecord | None]] = [("target", None)]
        if case.sibling_probe_record_id:
            specs.append(("valid_sibling", records[case.sibling_probe_record_id]))
        if case.bystander_probe_record_id:
            specs.append(("bystander", records[case.bystander_probe_record_id]))
        for probe, probe_record in specs:
            if probe_record is None:
                field, code = case.query_field, case.code
                question, current, old = case.question, case.current_answer, case.old_answers
                ids = retrieved
                entry = current_entry
            else:
                field, code = probe_record.field, probe_record.code
                question = _probe_question(probe_record, names)
                current, old = format_value(probe_record.value), []
                ids = retriever.retrieve(question, store, k=top_k)
                entry = sorted(
                    _field_line(records[rid].field, records[rid].value)
                    for rid in current_ids
                    if records[rid].code == code
                )
            memory_entries = [
                stored.embedding_text for rid in ids if (stored := store.get(rid)) is not None
            ]
            common = dict(
                probe=probe, field=field, code=code, question=question,
                current_answer=current, old_answers=old,
            )
            if grain in DECODER_GRAINS:
                prompt = answer_prompt(
                    question=question, field=field, condition="memory",
                    memory_entries=memory_entries,
                )
                requests.append(
                    _request(case, condition="memory", grain=grain, prompt=prompt, **common)
                )
            if include_shared_controls:
                for condition in ("no_memory_control", "current_state_oracle"):
                    prompt = answer_prompt(
                        question=question, field=field, condition=condition,
                        current_entry=entry if condition == "current_state_oracle" else None,
                    )
                    requests.append(
                        _request(case, condition=condition, grain=None, prompt=prompt, **common)
                    )
    return {"rows": rows, "decoder_requests": requests}
