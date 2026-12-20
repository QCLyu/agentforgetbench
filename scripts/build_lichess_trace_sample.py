#!/usr/bin/env python3
"""Select a deterministic prospective sample from an uncompressed Lichess PGN."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentforgetbench.adapters.lichess import (
    LichessTrace,
    build_trace,
    count_drift_cases,
    game_id_for,
    iter_eligible_games,
)


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = "scripts/build_lichess_trace_sample.py"


def _rank(seed: str, game_id: str) -> int:
    return int(hashlib.sha256(f"{seed}\n{game_id}".encode()).hexdigest(), 16)


def _config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _open_stream(path: str) -> tuple[TextIO, bool]:
    if path == "-":
        return sys.stdin, False
    if path.endswith(".zst"):
        raise ValueError(
            "Pass decompressed PGN on stdin, for example: "
            "zstd -dc lichess_db_standard_rated_2026-09.pgn.zst | "
            "python scripts/build_lichess_trace_sample.py --input - ..."
        )
    return Path(path).open(encoding="utf-8", errors="replace"), True


def select_sample(
    stream: TextIO,
    *,
    collection_month: str,
    sample_size: int,
    seed: str,
    min_cases_per_game: int,
    not_before: str | None = None,
) -> tuple[list[LichessTrace], dict[str, int]]:
    """Keep the globally lowest content-hash ranks without loading the corpus."""
    heap: list[tuple[int, str, Any]] = []
    counts = {"eligible_games": 0, "case_eligible_games": 0}
    for game in iter_eligible_games(
        stream,
        collection_month=collection_month,
        not_before=not_before,
    ):
        counts["eligible_games"] += 1
        if count_drift_cases(game) < min_cases_per_game:
            continue
        counts["case_eligible_games"] += 1
        game_id = game_id_for(game)
        rank = _rank(seed, game_id)
        item = (-rank, game_id, game)
        if len(heap) < sample_size:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    selected = []
    for _, _, game in sorted(heap, key=lambda item: -item[0]):
        trace = build_trace(
            game,
            collection_month=collection_month,
            not_before=not_before,
        )
        if trace is None:  # pragma: no cover - already filtered above
            raise RuntimeError("selected eligible game failed trace construction")
        selected.append(trace)
    return selected, counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Uncompressed PGN path or -")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--collection-month", default="2026-09")
    parser.add_argument(
        "--not-before",
        default="2026-09-26T06:00:00+00:00",
        help="Inclusive UTC lower bound for prospective games",
    )
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--selection-seed", default="forgetbench-lichess-v1")
    parser.add_argument("--min-cases-per-game", type=int, default=4)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument(
        "--protocol-frozen-at",
        default="2026-09-25T22:39:00-07:00",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.sample_size <= 0:
        raise ValueError("sample size must be positive")
    if len(args.archive_sha256) != 64:
        raise ValueError("archive SHA-256 must contain 64 hexadecimal characters")
    int(args.archive_sha256, 16)
    frozen_at = datetime.fromisoformat(args.protocol_frozen_at)
    if frozen_at.tzinfo is None:
        raise ValueError("protocol freeze timestamp must include a timezone")
    not_before = datetime.fromisoformat(args.not_before)
    if not_before.tzinfo is None:
        raise ValueError("not-before timestamp must include a timezone")
    not_before_utc = not_before.astimezone(timezone.utc)
    if not_before_utc <= frozen_at.astimezone(timezone.utc):
        raise ValueError("not-before timestamp must follow the protocol freeze")
    if not_before_utc.strftime("%Y-%m") != args.collection_month:
        raise ValueError("not-before timestamp must fall in the collection month")

    config = {
        "protocol_version": "0.7-lichess",
        "collection_month": args.collection_month,
        "not_before": not_before_utc.isoformat(),
        "sample_size": args.sample_size,
        "selection_seed": args.selection_seed,
        "min_cases_per_game": args.min_cases_per_game,
        "source_url": args.source_url,
        "archive_sha256": args.archive_sha256,
        "protocol_frozen_at": args.protocol_frozen_at,
        "eligibility": {
            "variant": "standard",
            "rated_only": True,
            "exclude_custom_start": True,
            "exclude_titled_and_bot_accounts": True,
            "primary_grains": ["record", "source_bundle"],
            "source_bundle_native_label": "lichess_move",
            "exclude_setup_bundle_from_primary": True,
        },
        "evaluation_contract": {
            "fresh_answer_session": True,
            "observation_history_available_only_through_tested_memory": True,
            "forbidden_answer_context": [
                "fen",
                "board_diagram",
                "move_history",
                "prior_conversation_turns",
                "pgn_headers",
                "current_changed_square_records",
            ],
            "conditions": [
                "memory",
                "no_memory_control",
                "current_state_oracle",
            ],
            "memory_necessity_metric": "memory_minus_no_memory_answer_accuracy",
        },
    }
    stream, should_close = _open_stream(args.input)
    try:
        selected, counts = select_sample(
            stream,
            collection_month=args.collection_month,
            sample_size=args.sample_size,
            seed=args.selection_seed,
            min_cases_per_game=args.min_cases_per_game,
            not_before=not_before_utc.isoformat(),
        )
    finally:
        if should_close:
            stream.close()

    if len(selected) != args.sample_size:
        raise RuntimeError(
            f"only {len(selected)} games met the frozen criteria; "
            f"required {args.sample_size}"
        )
    payload = {
        "schema_version": 1,
        "generator": GENERATOR,
        "config": config,
        "config_hash": _config_hash(config),
        "counts": counts,
        "selected_game_ids": [trace.game_id for trace in selected],
        "traces": [trace.model_dump(mode="json") for trace in selected],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
