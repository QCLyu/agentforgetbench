from __future__ import annotations

import math

import pytest

from agentforgetbench.metrics.clustered import (
    clustered_mean,
    cr2_interval,
    design_effect,
    difference_of_means,
    icc_anova,
    sign_flip_p,
    t_quantile,
)


def test_t_quantile_matches_tables():
    assert t_quantile(0.975, 2) == pytest.approx(4.303, abs=0.05)
    assert t_quantile(0.975, 5) == pytest.approx(2.571, abs=0.002)
    assert t_quantile(0.975, 22) == pytest.approx(2.074, abs=0.001)


def test_icc_is_one_when_clusters_are_homogeneous_and_low_when_mixed():
    homogeneous = {"a": [1, 1, 1], "b": [0, 0, 0], "c": [1, 1, 1], "d": [0, 0, 0]}
    assert icc_anova(homogeneous) == pytest.approx(1.0)
    mixed = {"a": [1, 0, 1, 0], "b": [0, 1, 0, 1], "c": [1, 0, 0, 1]}
    assert icc_anova(mixed) < 0


def test_design_effect_uses_size_weighted_cluster_size():
    assert design_effect([6, 6, 6], 0.2) == pytest.approx(1 + 5 * 0.2)
    assert design_effect([10, 2], 0.0) == 1.0
    assert design_effect([6, 6], -0.1) == 1.0


def test_cr2_reduces_to_hc2_for_singletons():
    values = [1, 0, 1, 1, 0, 1, 1, 0]
    groups = {str(i): [v] for i, v in enumerate(values)}
    n = len(values)
    mean = sum(values) / n
    hc2 = math.sqrt(sum((v - mean) ** 2 for v in values) / (n**2 * (1 - 1 / n)))
    out = cr2_interval(groups)
    assert out["se"] == pytest.approx(hc2)
    assert out["df"] == pytest.approx(n - 1, rel=0.05)


def test_sign_flip_is_exact_for_small_cluster_counts():
    groups = {str(i): [1.0] for i in range(5)}
    out = sign_flip_p(groups)
    assert out["method"] == "exact" and out["p"] == pytest.approx(2 / 32) == out["floor"]
    assert sign_flip_p({"a": [1.0], "b": [-1.0]})["p"] == 1.0
    many = {str(i): [1.0 if i % 3 else -1.0] for i in range(40)}
    assert sign_flip_p(many, draws=5000)["method"] == "monte_carlo"


def test_clustered_mean_reports_side_by_side_inference_without_cluster_rates():
    groups = {f"acct{i}": [1, 1, 0, 1, 1, 0] if i % 2 else [1, 1, 1, 1, 1, 1] for i in range(23)}
    out = clustered_mean(groups, draws=2000, paired=True)
    assert out["n"] == 138 and out["clusters"] == 23
    naive, boot = out["naive_ci95"], out["cluster_bootstrap_ci95"]
    assert naive[0] < out["mean"] < naive[1] and boot[0] < out["mean"] < boot[1]
    assert out["n_eff"] <= out["n"]
    assert out["sign_flip"]["method"] == "exact"
    assert not any(key.startswith("acct") for key in out)


def test_difference_of_means_widens_under_clustering():
    a = {f"p{i}": [1, 1, 1, 1, 0] if i % 4 else [0, 0, 1, 0, 0] for i in range(20)}
    b = {f"o{i}": [0, 0, 1] if i % 3 else [1, 1, 1] for i in range(30)}
    out = difference_of_means(a, b, draws=2000)
    assert out["difference"] > 0
    assert abs(out["design_effect_adjusted"]["z"]) <= abs(out["naive"]["z"])
