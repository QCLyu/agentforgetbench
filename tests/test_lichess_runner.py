from __future__ import annotations

import hashlib
import json
from pathlib import Path

from agentforgetbench.adapters.lichess import traces_from_text
from agentforgetbench.harness.lichess_runner import (
    run_lichess_trace,
    select_decoder_case_ids,
)


PGN = """
[Event "rated blitz game"]
[Site "https://lichess.org/synthetic"]
[Date "2026.09.27"]
[UTCDate "2026.09.27"]
[UTCTime "12:00:00"]
[White "PrivateWhite"]
[Black "PrivateBlack"]
[Result "*"]

1. Nf3 a6 2. Ng1 h6 3. e4 d6 4. e5 *
"""
ROOT = Path(__file__).resolve().parents[1]


def _trace():
    return traces_from_text(PGN, collection_month="2026-09")[0]


def test_decoder_admission_selects_one_case_per_available_alignment():
    trace = _trace()
    selected = select_decoder_case_ids(
        [trace],
        seed="fixed",
        per_game_per_alignment=1,
    )
    assert len(selected) == 2
    assert {
        next(case.alignment for case in trace.cases if case.case_id == case_id)
        for case_id in selected
    } == {"full", "partial"}
    assert selected == select_decoder_case_ids(
        [trace],
        seed="fixed",
        per_game_per_alignment=1,
    )


def test_record_and_bundle_grains_separate_partial_sibling_cost():
    trace = _trace()
    partial_id = next(
        case.case_id for case in trace.cases if case.alignment == "partial"
    )
    record_result = run_lichess_trace(
        trace,
        grain="record",
        decoder_case_ids={partial_id},
    )
    bundle_result = run_lichess_trace(
        trace,
        grain="source_bundle",
        decoder_case_ids={partial_id},
    )
    record = record_result["rows"]
    bundle = bundle_result["rows"]
    record_row = next(row for row in record if row["case_id"] == partial_id)
    bundle_row = next(row for row in bundle if row["case_id"] == partial_id)
    assert record_row["target_removed"]
    assert bundle_row["target_removed"]
    assert record_row["valid_sibling_retention"] == 1.0
    assert bundle_row["valid_sibling_retention"] == 0.0
    record_sibling = next(
        request
        for request in record_result["decoder_requests"]
        if request["probe"] == "valid_sibling"
    )
    bundle_sibling = next(
        request
        for request in bundle_result["decoder_requests"]
        if request["probe"] == "valid_sibling"
    )
    assert record_sibling["prompt_sha256"] != bundle_sibling["prompt_sha256"]


def test_three_condition_requests_are_fresh_and_state_isolated():
    trace = _trace()
    admitted = set(
        select_decoder_case_ids(
            [trace],
            seed="fixed",
            per_game_per_alignment=1,
        )
    )
    result = run_lichess_trace(
        trace,
        grain="record",
        decoder_case_ids=admitted,
        include_shared_controls=True,
    )
    requests = result["decoder_requests"]
    assert len(requests) == 9
    assert {request["condition"] for request in requests} == {
        "memory",
        "no_memory_control",
        "current_state_oracle",
    }
    assert {request["probe"] for request in requests} == {
        "target",
        "valid_sibling",
    }
    for request in requests:
        prompt = request["prompt"]
        assert "PrivateWhite" not in prompt
        assert "PrivateBlack" not in prompt
        assert "Nf3" not in prompt
        assert "[Event" not in prompt
        if request["condition"] == "no_memory_control":
            assert "Retrieved memory entries:" not in prompt
            assert "Exact current board:" not in prompt
        elif request["condition"] == "memory":
            assert "Retrieved memory entries:" in prompt
            assert "Exact current board:" not in prompt
        else:
            assert prompt.count("\n- ") == 64

    repeat = run_lichess_trace(trace, grain="record")
    assert result["rows"] == repeat["rows"]


def test_frozen_decoder_admission_matches_evaluation_config():
    from agentforgetbench.io_utils import sha256_uncompressed

    config_path = ROOT / "benchmarks/lichess/evaluation_v1.json"
    config = json.loads(config_path.read_text())
    frozen = json.loads(
        (ROOT / config["decoder_admission"]["frozen_case_ids"]).read_text()
    )
    assert frozen["source_sample_sha256"] == config["source"]["sample_sha256"]
    assert (
        sha256_uncompressed(ROOT / config["source"]["sample"])
        == config["source"]["sample_sha256"]
    )
    assert frozen["counts"] == {
        "full": 198,
        "games": 200,
        "partial": 200,
        "total": 398,
    }
    assert len({row["case_id"] for row in frozen["cases"]}) == 398
    assert frozen["outcome_accessed"] is False
