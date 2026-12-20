"""Inference for case-level outcomes nested in a small number of clusters.

Every estimate is a case-weighted mean of per-case values grouped by cluster
(an account, a game, a commit). Naive intervals treat cases as independent
and are reported only beside the clustered ones. The cluster bootstrap
resamples whole clusters; CR2 with Bell-McCaffrey (Satterthwaite) degrees of
freedom is the small-cluster correction for the same mean. The sign-flip test
is exact up to ``EXACT_MAX_CLUSTERS`` clusters and Monte Carlo above it.
Per-cluster estimates are never returned.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Mapping, Sequence

import numpy as np

Groups = Mapping[str, Sequence[float]]
EXACT_MAX_CLUSTERS = 24
BOOTSTRAP_DRAWS = 10_000
SIGN_FLIP_DRAWS = 200_000


def _arrays(groups: Groups) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    values = [np.asarray(groups[key], dtype=float) for key in sorted(groups) if len(groups[key])]
    sizes = np.array([len(v) for v in values], dtype=float)
    sums = np.array([v.sum() for v in values], dtype=float)
    return sizes, sums, values


def t_quantile(p: float, df: float) -> float:
    """Student t quantile by Cornish-Fisher expansion (error below 0.01 for df >= 2)."""
    z = NormalDist().inv_cdf(p)
    terms = (
        (z**3 + z) / 4,
        (5 * z**5 + 16 * z**3 + 3 * z) / 96,
        (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384,
        (79 * z**9 + 776 * z**7 + 1482 * z**5 - 1920 * z**3 - 945 * z) / 92160,
    )
    return z + sum(term / df ** (k + 1) for k, term in enumerate(terms))


def icc_anova(groups: Groups) -> float | None:
    """One-way ANOVA intraclass correlation for unequal cluster sizes."""
    sizes, sums, values = _arrays(groups)
    n, g = sizes.sum(), len(sizes)
    if g < 2 or n <= g:
        return None
    grand = sums.sum() / n
    means = sums / sizes
    msb = float((sizes * (means - grand) ** 2).sum() / (g - 1))
    msw = float(sum(((v - m) ** 2).sum() for v, m in zip(values, means)) / (n - g))
    n0 = (n - (sizes**2).sum() / n) / (g - 1)
    denominator = msb + (n0 - 1) * msw
    return float((msb - msw) / denominator) if denominator > 0 else None


def design_effect(sizes: Sequence[float], icc: float | None) -> float | None:
    """Kish design effect 1 + (m - 1) rho with m = sum(n_g^2) / N, rho floored at 0."""
    if icc is None:
        return None
    sizes = np.asarray(sizes, dtype=float)
    m = float((sizes**2).sum() / sizes.sum())
    return 1 + (m - 1) * max(icc, 0.0)


def cr2_interval(groups: Groups, level: float = 0.95) -> dict[str, float] | None:
    """CR2 standard error of the mean with Bell-McCaffrey degrees of freedom."""
    sizes, sums, _ = _arrays(groups)
    n, g = sizes.sum(), len(sizes)
    if g < 2:
        return None
    mean = float(sums.sum() / n)
    residual_sums = sums - sizes * mean
    weights = 1 / (n**2 * (1 - sizes / n))
    variance = float((weights * residual_sums**2).sum())
    working = np.diag(sizes) - np.outer(sizes, sizes) / n
    product = np.diag(weights) @ working
    df = float(np.trace(product) ** 2 / np.trace(product @ product))
    se = math.sqrt(variance)
    half = t_quantile(0.5 + level / 2, df) * se
    return {"se": se, "df": df, "ci95": [mean - half, mean + half]}


def cluster_bootstrap(
    groups: Groups, *, draws: int = BOOTSTRAP_DRAWS, seed: int = 0, level: float = 0.95
) -> list[float] | None:
    sizes, sums, _ = _arrays(groups)
    if len(sizes) < 2:
        return None
    rng = np.random.default_rng(seed)
    index = rng.integers(len(sizes), size=(draws, len(sizes)))
    means = sums[index].sum(axis=1) / sizes[index].sum(axis=1)
    tail = (1 - level) / 2
    return [float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))]


def sign_flip_p(groups: Groups, *, seed: int = 0, draws: int = SIGN_FLIP_DRAWS) -> dict[str, object]:
    """Two-sided test that paired differences are centred on zero, flipping whole clusters."""
    _, sums, _ = _arrays(groups)
    g = len(sums)
    observed = abs(sums.sum()) - 1e-12
    if g <= EXACT_MAX_CLUSTERS:
        bits = np.arange(g)
        hits = 0
        chunk = 1 << 16
        for start in range(0, 1 << g, chunk):
            codes = np.arange(start, min(start + chunk, 1 << g))
            signs = 1 - 2 * ((codes[:, None] >> bits) & 1)
            hits += int((np.abs(signs @ sums) >= observed).sum())
        return {"p": hits / (1 << g), "method": "exact", "floor": 2 / (1 << g), "clusters": g}
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(draws, g))
    hits = int((np.abs(signs @ sums) >= observed).sum())
    return {"p": (hits + 1) / (draws + 1), "method": "monte_carlo", "draws": draws, "clusters": g}


def _wilson(successes: float, n: float, z: float = 1.959963984540054) -> list[float]:
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return [centre - half, centre + half]


def naive_interval(groups: Groups) -> list[float] | None:
    """Independent-case interval: Wilson for 0/1 values, normal otherwise."""
    _, _, values = _arrays(groups)
    flat = np.concatenate(values) if values else np.array([])
    if len(flat) < 2:
        return None
    if set(np.unique(flat)) <= {0.0, 1.0}:
        return _wilson(float(flat.sum()), float(len(flat)))
    half = 1.959963984540054 * float(flat.std(ddof=1)) / math.sqrt(len(flat))
    return [float(flat.mean()) - half, float(flat.mean()) + half]


def clustered_mean(
    groups: Groups, *, seed: int = 0, draws: int = BOOTSTRAP_DRAWS, paired: bool = False
) -> dict[str, object] | None:
    """Case-weighted mean with naive, clustered and small-cluster inference."""
    sizes, sums, _ = _arrays(groups)
    if not len(sizes):
        return None
    n = float(sizes.sum())
    icc = icc_anova(groups)
    deff = design_effect(sizes, icc)
    means = sums / sizes
    leave_one_out = [
        float((sums.sum() - sums[k]) / (n - sizes[k])) for k in range(len(sizes)) if n > sizes[k]
    ]
    largest = int(np.argmax(sizes))
    out: dict[str, object] = {
        "n": int(n),
        "clusters": len(sizes),
        "largest_cluster_share": float(sizes[largest] / n),
        "mean": float(sums.sum() / n),
        "naive_ci95": naive_interval(groups),
        "cluster_bootstrap_ci95": cluster_bootstrap(groups, draws=draws, seed=seed),
        "cr2": cr2_interval(groups),
        "icc": icc,
        "design_effect": deff,
        "n_eff": float(n / deff) if deff else None,
        "equal_cluster_weight_mean": float(means.mean()),
        "leave_one_cluster_out_range": [min(leave_one_out), max(leave_one_out)] if leave_one_out else None,
        "drop_largest_cluster_mean": (
            float((sums.sum() - sums[largest]) / (n - sizes[largest])) if n > sizes[largest] else None
        ),
    }
    if paired:
        out["sign_flip"] = sign_flip_p(groups, seed=seed)
    return out


def difference_of_means(
    a: Groups, b: Groups, *, seed: int = 0, draws: int = BOOTSTRAP_DRAWS
) -> dict[str, object] | None:
    """Mean of ``a`` minus mean of ``b`` for independent clustered samples of 0/1 values."""
    sa, ta, _ = _arrays(a)
    sb, tb, _ = _arrays(b)
    if len(sa) < 2 or len(sb) < 2:
        return None
    na, nb = float(sa.sum()), float(sb.sum())
    ma, mb = float(ta.sum() / na), float(tb.sum() / nb)
    diff = ma - mb

    def wald(deff_a: float, deff_b: float) -> tuple[float, list[float]]:
        se = math.sqrt(ma * (1 - ma) / na * deff_a + mb * (1 - mb) / nb * deff_b)
        z = diff / se if se else math.copysign(math.inf, diff)
        return z, [diff - 1.959963984540054 * se, diff + 1.959963984540054 * se]

    deff_a = design_effect(sa, icc_anova(a)) or 1.0
    deff_b = design_effect(sb, icc_anova(b)) or 1.0
    z_naive, ci_naive = wald(1.0, 1.0)
    z_deff, ci_deff = wald(deff_a, deff_b)
    rng = np.random.default_rng(seed)
    ia = rng.integers(len(sa), size=(draws, len(sa)))
    ib = rng.integers(len(sb), size=(draws, len(sb)))
    boot = ta[ia].sum(1) / sa[ia].sum(1) - tb[ib].sum(1) / sb[ib].sum(1)
    return {
        "difference": diff,
        "naive": {"z": z_naive, "ci95": ci_naive},
        "design_effect_adjusted": {"z": z_deff, "ci95": ci_deff, "design_effects": [deff_a, deff_b]},
        "cluster_bootstrap_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
    }
