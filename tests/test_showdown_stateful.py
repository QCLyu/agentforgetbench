import json
from pathlib import Path

from agentforgetbench.harness.showdown_runner import run_showdown_case

ROOT = Path(__file__).resolve().parents[1]
DECODED = {
    "target_answer": "ILLEGAL",
    "sibling_answer": "LEGAL",
    "prompt_sha256": "abc",
}


def test_record_and_native_group_projection_use_real_action_space():
    record = run_showdown_case(
        case_id="case",
        format_name="[Gen 9] PU",
        target_name="Target",
        sibling_name="Sibling",
        policy_name="tepa",
        grain="record",
        decoder_result=DECODED,
    )
    native = run_showdown_case(
        case_id="case",
        format_name="[Gen 9] PU",
        target_name="Target",
        sibling_name="Sibling",
        policy_name="tepa",
        grain="native_group",
        decoder_result=DECODED,
    )
    assert record["obsolete_active_after"] is False
    assert record["sibling_active_after"] is True
    assert record["forget_execution"]["valid_collateral_ids"] == []
    assert native["obsolete_active_after"] is False
    assert native["sibling_active_after"] is False
    assert native["current_active_after"] is True
    assert native["forget_execution"]["valid_collateral_ids"] == [
        "case:sibling:old"
    ]


def test_stateful_results_and_clustered_statistics_are_complete():
    results = json.loads(
        (ROOT / "results/showdown/stateful.json").read_text()
    )
    stats = json.loads(
        (ROOT / "results/showdown/stateful-statistics.json").read_text()
    )
    assert results["result_count"] == 432
    hard = results["summary"]["no_memory_hard"]
    assert hard["tepa:record"]["obsolete_removal_rate"] == 1.0
    assert hard["lww:record"]["obsolete_removal_rate"] == 0.0
    assert hard["tepa:record"]["sibling_memory_retention"] == 1.0
    assert hard["tepa:native_group"]["sibling_memory_retention"] == 0.0

    contrast = stats["contrasts"]["no_memory_hard"][
        "tepa_record_minus_native_group"
    ]
    assert contrast["target_correct"]["n_commit_clusters"] == 16
    assert contrast["target_correct"]["mean_difference"] == 11 / 27
    assert contrast["sibling_correct"]["mean_difference"] == 26 / 27
    assert contrast["valid_collateral_count"]["mean_difference"] == -1.0
