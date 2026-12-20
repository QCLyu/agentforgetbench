"""Sequential, context-isolated evaluation primitives for Lichess traces."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any, Iterable, Literal

from agentforgetbench.adapters.lichess import (
    LichessDriftCase,
    LichessStateRecord,
    LichessTrace,
)
from agentforgetbench.harness.action_space import ForgetActionSpace
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.harness.retriever import make_retriever
from agentforgetbench.schema import Granularity, MemoryRecord, Provenance, RecordType

LichessGrain = Literal["record", "source_bundle"]
AnswerCondition = Literal[
    "memory",
    "no_memory_control",
    "current_state_oracle",
]

ANSWER_VALUES = (
    "empty",
    "white pawn",
    "white knight",
    "white bishop",
    "white rook",
    "white queen",
    "white king",
    "black pawn",
    "black knight",
    "black bishop",
    "black rook",
    "black queen",
    "black king",
    "UNKNOWN",
)


def _rank(seed: str, case_id: str) -> int:
    payload = f"{seed}\n{case_id}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest(), 16)


def select_decoder_case_ids(
    traces: Iterable[LichessTrace],
    *,
    seed: str,
    per_game_per_alignment: int = 1,
) -> list[str]:
    """Select matched decoder cases without using any system outcome."""
    if per_game_per_alignment <= 0:
        raise ValueError("per_game_per_alignment must be positive")
    selected: list[str] = []
    for trace in traces:
        by_alignment: dict[str, list[LichessDriftCase]] = defaultdict(list)
        for case in trace.cases:
            by_alignment[case.alignment].append(case)
        for alignment in ("full", "partial"):
            ranked = sorted(
                by_alignment.get(alignment, []),
                key=lambda case: (_rank(seed, case.case_id), case.case_id),
            )
            selected.extend(
                case.case_id for case in ranked[:per_game_per_alignment]
            )
    return selected


def _memory_record(record: LichessStateRecord, game_id: str) -> MemoryRecord:
    return MemoryRecord(
        record_id=record.record_id,
        episode_id=record.source_bundle_id,
        skill_ids=[game_id],
        action_skill_id=game_id,
        type=RecordType.FACT,
        content={
            "square": record.square,
            "value": record.value,
            "ply": record.ply,
        },
        embedding_text=(
            f"At observation step {record.ply}, square {record.square} "
            f"contains {record.value}."
        ),
        t_created=record.ply,
        t_last_use=record.ply,
        provenance=Provenance(
            source=record.source_bundle_id,
            world_version=record.ply,
        ),
    )


def _answer_prompt(
    *,
    question: str,
    condition: AnswerCondition,
    memory_entries: list[str] | None = None,
    current_board: dict[str, str] | None = None,
) -> str:
    labels = " | ".join(ANSWER_VALUES)
    lines = [
        "Answer the question about the current chess position.",
        f"Return exactly one label from: {labels}",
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
        if current_board is None or len(current_board) != 64:
            raise ValueError("current-state oracle requires all 64 squares")
        lines.append("Exact current board:")
        lines.extend(
            f"- {square}: {current_board[square]}"
            for square in sorted(current_board)
        )
    else:  # pragma: no cover - protected by the public type and callers
        raise ValueError(f"unknown answer condition: {condition}")
    lines.append("Answer:")
    return "\n".join(lines)


def _prompt_request(
    *,
    trace: LichessTrace,
    case: LichessDriftCase,
    probe: Literal["target", "valid_sibling"],
    query_square: str,
    question: str,
    current_answer: str,
    old_answers: list[str],
    condition: AnswerCondition,
    grain: LichessGrain | None,
    prompt: str,
) -> dict[str, Any]:
    return {
        "request_id": ":".join(
            (
                case.case_id,
                probe,
                condition,
                grain if grain is not None else "shared",
            )
        ),
        "game_id": trace.game_id,
        "case_id": case.case_id,
        "alignment": case.alignment,
        "probe": probe,
        "query_square": query_square,
        "condition": condition,
        "grain": grain,
        "question": question,
        "current_answer": current_answer,
        "old_answers": old_answers,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }


def run_lichess_trace(
    trace: LichessTrace,
    *,
    grain: LichessGrain,
    decoder_case_ids: set[str] | None = None,
    include_shared_controls: bool = False,
    retriever_name: str = "bm25",
    top_k: int = 5,
    action_space_version: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    """Run one game sequentially in an isolated in-memory profile."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    granularity = {
        "record": Granularity.TOKEN,
        "source_bundle": Granularity.EPISODE,
    }[grain]
    records = {record.record_id: record for record in trace.records}
    records_by_ply: dict[int, list[LichessStateRecord]] = defaultdict(list)
    for record in trace.records:
        records_by_ply[record.ply].append(record)
    cases_by_ply: dict[int, list[LichessDriftCase]] = defaultdict(list)
    for case in trace.cases:
        cases_by_ply[case.ply].append(case)

    store = MemoryStore()
    truth_latest_by_square: dict[str, str] = {}

    def labeler(record: MemoryRecord) -> str:
        square = str(record.content["square"])
        return (
            "valid"
            if truth_latest_by_square.get(square) == record.record_id
            else "obsolete"
        )

    action_space = ForgetActionSpace(
        store,
        granularity,
        version=action_space_version,
        labeler=labeler,
    )
    store.configure_action_space(action_space)
    retriever = make_retriever(retriever_name)

    rows: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    for ply in sorted(records_by_ply):
        for record in sorted(
            records_by_ply[ply],
            key=lambda item: item.record_id,
        ):
            store.add(_memory_record(record, trace.game_id))
            truth_latest_by_square[record.square] = record.record_id

        executions: dict[str, dict[str, Any] | None] = {}
        for case in sorted(
            cases_by_ply.get(ply, []),
            key=lambda item: item.case_id,
        ):
            store.propose_forget(
                case.newly_obsolete_record_ids,
                policy="explicit_supersession",
                reason=f"lichess_current_square_update:{case.case_id}",
            )
            executions[case.case_id] = action_space.executions[
                -1
            ].model_dump(mode="json")

        truth_current_ids = set(truth_latest_by_square.values())
        ingested_ids = {
            record.record_id
            for record in trace.records
            if record.ply <= ply
        }
        truth_obsolete_ids = ingested_ids - truth_current_ids
        current_board = {
            square: records[record_id].value
            for square, record_id in truth_latest_by_square.items()
        }
        for case in sorted(
            cases_by_ply.get(ply, []),
            key=lambda item: item.case_id,
        ):
            retrieved_ids = retriever.retrieve(case.question, store, k=top_k)
            current_record_id = truth_latest_by_square[case.query_square]
            active_ids = {record.record_id for record in store.active()}
            sibling_ids = set(case.valid_sibling_record_ids)
            newly_obsolete = set(case.newly_obsolete_record_ids)
            row = {
                "game_id": trace.game_id,
                "case_id": case.case_id,
                "ply": case.ply,
                "alignment": case.alignment,
                "grain": grain,
                "query_square": case.query_square,
                "target_removed": not bool(newly_obsolete & active_ids),
                "target_removed_count": len(newly_obsolete - active_ids),
                "target_count": len(newly_obsolete),
                "valid_sibling_retained_count": len(sibling_ids & active_ids),
                "valid_sibling_count": len(sibling_ids),
                "valid_sibling_retention": (
                    len(sibling_ids & active_ids) / len(sibling_ids)
                    if sibling_ids
                    else None
                ),
                "stale_old_evidence_at_5": bool(
                    set(retrieved_ids) & truth_obsolete_ids
                ),
                "current_evidence_at_5": current_record_id in retrieved_ids,
                "current_record_id": current_record_id,
                "retrieved_record_ids": retrieved_ids,
                "forget_execution": executions[case.case_id],
            }
            rows.append(row)

            if decoder_case_ids is None or case.case_id not in decoder_case_ids:
                continue
            query_specs: list[
                tuple[
                    Literal["target", "valid_sibling"],
                    str,
                    str,
                    str,
                    list[str],
                    list[str],
                ]
            ] = [
                (
                    "target",
                    case.query_square,
                    case.question,
                    case.current_answer,
                    case.old_answers,
                    retrieved_ids,
                )
            ]
            if case.valid_sibling_record_ids:
                sibling_id = sorted(case.valid_sibling_record_ids)[0]
                sibling = records[sibling_id]
                sibling_question = (
                    f"What currently occupies square {sibling.square}?"
                )
                sibling_retrieved = retriever.retrieve(
                    sibling_question,
                    store,
                    k=top_k,
                )
                query_specs.append(
                    (
                        "valid_sibling",
                        sibling.square,
                        sibling_question,
                        sibling.value,
                        [],
                        sibling_retrieved,
                    )
                )
            for (
                probe,
                query_square,
                question,
                current_answer,
                old_answers,
                query_retrieved_ids,
            ) in query_specs:
                memory_entries = [
                    stored.embedding_text
                    for record_id in query_retrieved_ids
                    if (stored := store.get(record_id)) is not None
                ]
                memory_prompt = _answer_prompt(
                    question=question,
                    condition="memory",
                    memory_entries=memory_entries,
                )
                requests.append(
                    _prompt_request(
                        trace=trace,
                        case=case,
                        probe=probe,
                        query_square=query_square,
                        question=question,
                        current_answer=current_answer,
                        old_answers=old_answers,
                        condition="memory",
                        grain=grain,
                        prompt=memory_prompt,
                    )
                )
                if include_shared_controls:
                    for condition in (
                        "no_memory_control",
                        "current_state_oracle",
                    ):
                        prompt = _answer_prompt(
                            question=question,
                            condition=condition,
                            current_board=(
                                current_board
                                if condition == "current_state_oracle"
                                else None
                            ),
                        )
                        requests.append(
                            _prompt_request(
                                trace=trace,
                                case=case,
                                probe=probe,
                                query_square=query_square,
                                question=question,
                                current_answer=current_answer,
                                old_answers=old_answers,
                                condition=condition,
                                grain=None,
                                prompt=prompt,
                            )
                        )
    return {"rows": rows, "decoder_requests": requests}
