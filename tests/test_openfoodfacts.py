from __future__ import annotations

import json
from pathlib import Path

from agentforgetbench.adapters.openfoodfacts_revisions import PANEL, STABILITY_SECONDS
from agentforgetbench.harness.openfoodfacts_runner import (
    classify_answer,
    run_catalog_trace,
)
from scripts import build_off_revision_sample, crawl_off_revisions
from tests.test_openfoodfacts_revisions import _trace

NAMES = {"111": "Oat biscuits", "222": "Rye crackers"}
CONFIG = Path(__file__).resolve().parents[1] / "benchmarks" / "openfoodfacts" / "sample_v1.json"


def test_config_documents_the_rules_the_code_applies():
    config = json.loads(CONFIG.read_text())
    assert tuple(config["crawl"]["panel"]) == PANEL
    assert config["crawl"]["min_interval_seconds"] == crawl_off_revisions.MIN_INTERVAL_SECONDS
    assert config["case_rules"]["stability_days"] * 86400 == STABILITY_SECONDS
    assert config["sampling"]["min_baseline_fields"] == build_off_revision_sample.MIN_BASELINE_FIELDS


def test_decoder_requests_cover_probes_and_shared_controls():
    trace = _trace()
    case = next(c for c in trace.cases if c.query_field == "nutrient:sugars")
    out = run_catalog_trace(
        trace, grain="none", names=NAMES, decoder_case_ids={case.case_id}, include_shared_controls=True
    )
    requests = out["decoder_requests"]
    assert {(r["probe"], r["condition"]) for r in requests} == {
        (probe, condition)
        for probe in ("target", "valid_sibling", "bystander")
        for condition in ("memory", "no_memory_control", "current_state_oracle")
    }
    oracle = next(r for r in requests if r["probe"] == "target" and r["condition"] == "current_state_oracle")
    assert "sugars per 100 g: 18 g" in oracle["prompt"]
    assert "2026" not in oracle["prompt"]


def test_classify_answer_handles_numbers_labels_and_abstention():
    assert classify_answer("18", "nutrient:sugars", "18", ["20"]) == "current"
    assert classify_answer("20 g", "nutrient:sugars", "18", ["20"]) == "old"
    assert classify_answer("0,5", "nutrient:salt", "0.5", []) == "current"
    assert classify_answer("UNKNOWN", "nutrient:salt", "0.5", []) == "abstain"
    assert classify_answer("Yes.", "label:en:organic", "no", ["yes"]) == "old"
    assert classify_answer("maybe", "label:en:organic", "no", ["yes"]) == "other"
