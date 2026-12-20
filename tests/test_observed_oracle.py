from __future__ import annotations

from types import SimpleNamespace

from agentforgetbench.harness.runner import run_factual_eval
from agentforgetbench.oracle.observed import LabelCorruption, ObservedLabelOracle


class MutableTruthOracle:
    def __init__(self, label: str = "valid") -> None:
        self.label = label

    def label_record(self, rec, world) -> str:
        return self.label


def test_observed_oracle_applies_false_negative_and_positive_rates():
    rec = SimpleNamespace(record_id="record-1")
    truth = MutableTruthOracle("obsolete")
    missed = ObservedLabelOracle(
        truth,
        corruption=LabelCorruption(false_negative_rate=1.0),
        seed=3,
    )
    assert missed.label_record(rec, object()) == "valid"

    truth.label = "valid"
    spurious = ObservedLabelOracle(
        truth,
        corruption=LabelCorruption(false_positive_rate=1.0),
        seed=3,
    )
    assert spurious.label_record(rec, object()) == "obsolete"

    truth.label = "unlabeled"
    assert spurious.label_record(rec, object()) == "unlabeled"


def test_observed_oracle_delays_each_obsolete_transition():
    rec = SimpleNamespace(record_id="record-1")
    truth = MutableTruthOracle("valid")
    observed = ObservedLabelOracle(
        truth,
        corruption=LabelCorruption(detection_delay_steps=5),
        seed=0,
    )
    observed.set_timestep(3)
    assert observed.label_record(rec, object()) == "valid"

    truth.label = "obsolete"
    observed.set_timestep(10)
    assert observed.label_record(rec, object()) == "valid"
    observed.set_timestep(14)
    assert observed.label_record(rec, object()) == "valid"
    observed.set_timestep(15)
    assert observed.label_record(rec, object()) == "obsolete"

    truth.label = "valid"
    observed.set_timestep(20)
    assert observed.label_record(rec, object()) == "valid"
    truth.label = "obsolete"
    observed.set_timestep(30)
    assert observed.label_record(rec, object()) == "valid"


def test_keyed_revoke_is_invariant_to_label_corruption():
    common = {
        "seed": 7,
        "policy_name": "keyed_revoke",
        "n_entities": 12,
        "n_attributes": 2,
        "T": 50,
        "drift_rate": 0.1,
        "capacity": 100,
        "relearn_delay": 2,
        "facts_per_episode": 2,
        "action_space_version": 2,
    }
    clean = run_factual_eval(**common, label_corruption={})
    corrupted = run_factual_eval(
        **common,
        label_corruption={
            "false_negative_rate": 1.0,
            "false_positive_rate": 1.0,
            "detection_delay_steps": 20,
        },
    )
    assert clean["metrics"] == corrupted["metrics"]
    assert clean["timestep_logs"] == corrupted["timestep_logs"]


def test_oracle_uses_observed_labels_but_scores_against_truth():
    common = {
        "seed": 9,
        "policy_name": "oracle",
        "granularity": "token",
        "n_entities": 12,
        "n_attributes": 2,
        "T": 50,
        "drift_rate": 0.1,
        "capacity": 100,
        "relearn_delay": 2,
        "facts_per_episode": 2,
        "action_space_version": 2,
    }
    clean = run_factual_eval(**common, label_corruption={})
    false_positive = run_factual_eval(
        **common, label_corruption={"false_positive_rate": 1.0}
    )
    assert clean["metrics"]["truth_valid_forgotten_count"] == 0
    assert false_positive["metrics"]["truth_valid_forgotten_count"] > 0
    assert false_positive["metrics"]["truth_labeled_forget_precision"] == 0.0
