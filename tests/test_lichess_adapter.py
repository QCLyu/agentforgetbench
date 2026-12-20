from __future__ import annotations

import io

from agentforgetbench.adapters.lichess import (
    count_drift_cases,
    iter_eligible_games,
    traces_from_text,
)
from scripts.build_lichess_trace_sample import select_sample


PGN = """
[Event "rated blitz game"]
[Site "https://lichess.org/future001"]
[Date "2026.09.27"]
[UTCDate "2026.09.27"]
[UTCTime "12:00:00"]
[White "PrivateWhite"]
[Black "PrivateBlack"]
[Result "*"]

1. Nf3 a6 2. Ng1 h6 3. e4 d6 4. e5 *
"""


def test_lichess_replay_derives_full_and_partial_move_alignment():
    traces = traces_from_text(PGN, collection_month="2026-09")
    assert len(traces) == 1
    trace = traces[0]
    assert {case.alignment for case in trace.cases} == {"full", "partial"}

    full = next(case for case in trace.cases if case.alignment == "full")
    partial = next(case for case in trace.cases if case.alignment == "partial")
    assert full.valid_sibling_record_ids == []
    assert len(full.newly_obsolete_record_ids) == 2
    assert len(partial.newly_obsolete_record_ids) == 1
    assert len(partial.valid_sibling_record_ids) == 1
    assert partial.question.startswith("What currently occupies square")


def test_released_trace_does_not_contain_identity_or_result_headers():
    trace = traces_from_text(PGN, collection_month="2026-09")[0]
    payload = trace.model_dump_json()
    assert "PrivateWhite" not in payload
    assert "PrivateBlack" not in payload
    assert "future001" not in payload
    assert "headers" not in trace.model_dump()


def test_collection_month_and_standard_rated_filters_are_enforced():
    assert traces_from_text(PGN, collection_month="2026-11") == []
    casual = PGN.replace("rated blitz game", "casual blitz game")
    assert traces_from_text(casual, collection_month="2026-09") == []
    titled = PGN.replace(
        '[White "PrivateWhite"]',
        '[White "PrivateWhite"]\n[WhiteTitle "GM"]',
    )
    assert traces_from_text(titled, collection_month="2026-09") == []


def test_post_freeze_timestamp_filter_is_enforced():
    cutoff = "2026-09-26T06:00:00+00:00"
    assert len(
        traces_from_text(
            PGN,
            collection_month="2026-09",
            not_before=cutoff,
        )
    ) == 1
    pre_freeze = PGN.replace("2026.09.27", "2026.09.26").replace(
        '12:00:00', '05:59:59'
    )
    assert (
        traces_from_text(
            pre_freeze,
            collection_month="2026-09",
            not_before=cutoff,
        )
        == []
    )


def test_streaming_selection_is_deterministic():
    second = PGN.replace("future001", "future002").replace(
        "2026.09.27", "2026.09.28"
    )
    text = PGN + "\n" + second
    first, counts_a = select_sample(
        io.StringIO(text),
        collection_month="2026-09",
        sample_size=1,
        seed="fixed",
        min_cases_per_game=2,
    )
    second_run, counts_b = select_sample(
        io.StringIO(text),
        collection_month="2026-09",
        sample_size=1,
        seed="fixed",
        min_cases_per_game=2,
    )
    assert [trace.game_id for trace in first] == [
        trace.game_id for trace in second_run
    ]
    assert counts_a == counts_b == {
        "eligible_games": 2,
        "case_eligible_games": 2,
    }


def test_lightweight_case_count_matches_materialized_trace():
    game = next(iter_eligible_games(io.StringIO(PGN), collection_month="2026-09"))
    trace = traces_from_text(PGN, collection_month="2026-09")[0]
    assert count_drift_cases(game) == len(trace.cases)


def test_special_move_square_changes_are_exact():
    special = PGN.replace(
        "1. Nf3 a6 2. Ng1 h6 3. e4 d6 4. e5 *",
        "1. e4 a6 2. e5 d5 3. exd6 exd6 4. Nf3 Nc6 5. Be2 Nf6 6. O-O *",
    )
    game = next(
        iter_eligible_games(io.StringIO(special), collection_month="2026-09")
    )
    trace = traces_from_text(special, collection_month="2026-09")[0]
    assert len(trace.bundles[5].record_ids) == 3  # En passant.
    assert len(trace.bundles[11].record_ids) == 4  # Castling.
    assert count_drift_cases(game) == len(trace.cases)
