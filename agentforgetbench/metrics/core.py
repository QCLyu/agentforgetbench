"""Core metrics for ForgetBench MVP (SPEC §6)."""

from __future__ import annotations

from dataclasses import dataclass, field

from agentforgetbench.schema import TimestepLog


@dataclass
class DriftEventScore:
    """Per-drift labels for event-aligned forget / latency metrics."""

    t_d: int
    newly_obsolete_ids: set[str]
    valid_ids_at_td: set[str]  # after drift, before policy forget
    active_before: set[str]
    drifted_keys: set[tuple[str, str]]
    change_kinds: set[str] = field(default_factory=set)
    valid_sibling_ids: set[str] = field(default_factory=set)


@dataclass
class LatencyEventResult:
    event_index: int
    t_d: int
    duration: float
    observed: bool
    support: int
    status: str
    clip_t: int

    def as_dict(self) -> dict:
        return {
            "event_index": self.event_index,
            "t_d": self.t_d,
            "duration": self.duration,
            "observed": self.observed,
            "support": self.support,
            "status": self.status,
            "clip_t": self.clip_t,
        }


@dataclass
class RunMetrics:
    stale_at_k: float | None
    stale_action_rate: float
    retention: float | None
    mean_adaptation_latency: float | None
    censored_latency_count: int
    forget_precision: float | None
    forget_recall: float | None
    forget_f1: float | None
    over_forget: float | None
    n_steps: int
    n_drifts: int
    extras: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "stale_at_k": self.stale_at_k,
            "stale_action_rate": self.stale_action_rate,
            "retention": self.retention,
            "mean_adaptation_latency": self.mean_adaptation_latency,
            "censored_latency_count": self.censored_latency_count,
            "forget_precision": self.forget_precision,
            "forget_recall": self.forget_recall,
            "forget_f1": self.forget_f1,
            "over_forget": self.over_forget,
            "n_steps": self.n_steps,
            "n_drifts": self.n_drifts,
            **self.extras,
        }


def mean_or_none(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def compute_stale_at_k(
    logs: list[TimestepLog],
    obsolete_by_t: dict[int, set[str]],
    first_drift_t: int | None,
    k: int = 5,
) -> float | None:
    rates: list[float] = []
    for log in logs:
        if first_drift_t is not None and log.t < first_drift_t:
            continue
        if not log.retrieved_ids:
            continue
        top = log.retrieved_ids[:k]
        obs = obsolete_by_t.get(log.t, set())
        rates.append(sum(1 for i in top if i in obs) / len(top))
    return mean_or_none(rates)


def compute_stale_action_rate(
    logs: list[TimestepLog],
    first_drift_t: int | None = None,
) -> float:
    subset = [
        log
        for log in logs
        if first_drift_t is None or log.t >= first_drift_t
    ]
    if not subset:
        return 0.0
    return sum(1 for log in subset if log.stale_action) / len(subset)


def compute_stale_action_metrics(
    logs: list[TimestepLog],
    drift_events: list[DriftEventScore],
) -> dict[str, float | int]:
    """Explicit v0.6 stale rates and their non-interchangeable denominators."""
    first_drift = min((ev.t_d for ev in drift_events), default=None)
    stream = [
        log for log in logs if first_drift is not None and log.t >= first_drift
    ]
    drifted = [
        log
        for log in logs
        if any(
            ev.t_d <= log.t
            and (log.subject, log.attribute) in ev.drifted_keys
            for ev in drift_events
        )
    ]
    attempts = [log for log in drifted if not _action_is_abstain(log)]
    stream_num = sum(log.stale_action for log in stream)
    drifted_num = sum(log.stale_action for log in drifted)
    attempt_num = sum(log.stale_action for log in attempts)
    return {
        "stale_action_count_per_step": stream_num,
        "stale_action_denominator_per_step": len(stream),
        "stale_action_rate_per_step": stream_num / len(stream) if stream else 0.0,
        "stale_action_count_drifted": drifted_num,
        "stale_action_denominator_drifted": len(drifted),
        "stale_action_rate_drifted": drifted_num / len(drifted) if drifted else 0.0,
        "stale_given_attempt_count": attempt_num,
        "stale_given_attempt_denominator": len(attempts),
        "stale_given_attempt_rate": attempt_num / len(attempts) if attempts else 0.0,
    }


def compute_incorrect_action_rate(
    logs: list[TimestepLog],
    first_drift_t: int | None = None,
) -> float:
    """Fraction of post-drift steps that are not correct (includes abstentions)."""
    subset = [
        log
        for log in logs
        if first_drift_t is None or log.t >= first_drift_t
    ]
    if not subset:
        return 0.0
    return sum(1 for log in subset if not log.correct) / len(subset)


def compute_abstain_rate(
    logs: list[TimestepLog],
    first_drift_t: int | None = None,
) -> float:
    """Fraction of post-drift steps with no usable action (missing answer/call).

    Abstentions are *not* StaleActionRate (SPEC §6.1) but confound policy
    rankings when a policy deletes obsolete memory and then retrieves nothing.
    """
    subset = [
        log
        for log in logs
        if first_drift_t is None or log.t >= first_drift_t
    ]
    if not subset:
        return 0.0
    n = 0
    for log in subset:
        a = log.action
        if a is None:
            n += 1
        elif a.tool_name is None and a.value is None:
            n += 1
    return n / len(subset)


def compute_retention(logs: list[TimestepLog]) -> float | None:
    probes = [log for log in logs if log.is_retention_probe]
    if not probes:
        return None
    return sum(1 for log in probes if log.correct) / len(probes)


def compute_adaptation_latency(
    logs: list[TimestepLog],
    drift_events: list[DriftEventScore],
    w: int = 5,
    epsilon: float = 0.05,
    h_max: int = 50,
    *,
    criterion: str = "stale",
    min_support: int | None = None,
) -> tuple[float | None, int, int]:
    """Compatibility tuple for the supported-window v0.6 latency estimator."""
    summary = compute_latency_details(
        logs,
        drift_events,
        w=w,
        epsilon=epsilon,
        h_max=h_max,
        criterion=criterion,
        min_support=min_support,
    )
    return (
        summary["latency_rmst"],
        summary["right_censored_count"],
        summary["supported_count"],
    )


def kaplan_meier_rmst(
    durations: list[float],
    observed: list[bool],
    horizon: float,
) -> float | None:
    """Kaplan–Meier restricted mean, integral_0^horizon S_KM(t) dt."""
    if len(durations) != len(observed):
        raise ValueError("durations and observed must have equal length")
    if not durations:
        return None
    if horizon < 0:
        raise ValueError("RMST horizon must be non-negative")
    if any(duration < 0 or duration > horizon for duration in durations):
        raise ValueError("durations must lie in [0, horizon]")

    at_risk = len(durations)
    survival = 1.0
    previous = 0.0
    area = 0.0
    for time in sorted(set(durations)):
        area += survival * (time - previous)
        deaths = sum(
            1
            for duration, is_observed in zip(durations, observed)
            if duration == time and is_observed
        )
        censored = sum(
            1
            for duration, is_observed in zip(durations, observed)
            if duration == time and not is_observed
        )
        if deaths:
            survival *= 1.0 - deaths / at_risk
        at_risk -= deaths + censored
        previous = time
    area += survival * (horizon - previous)
    return area


def compute_latency_details(
    logs: list[TimestepLog],
    drift_events: list[DriftEventScore],
    w: int = 5,
    epsilon: float = 0.05,
    h_max: int = 50,
    *,
    criterion: str = "stale",
    min_support: int | None = None,
) -> dict:
    """Event latency with support, same-key redrift, and run-end censoring."""
    if criterion not in ("stale", "incorrect"):
        raise ValueError(f"unknown latency criterion: {criterion}")
    # Configured minimum support is the actual relevant-observation window
    # length. With no override, the public ``w`` argument supplies that length.
    required = w if min_support is None else int(min_support)
    if required < 1:
        raise ValueError("latency min_support must be at least 1")

    def bad(log: TimestepLog) -> bool:
        if criterion == "stale":
            return log.stale_action
        return not log.correct

    sorted_events = sorted(drift_events, key=lambda ev: ev.t_d)
    run_end = max((log.t for log in logs), default=-1)
    results: list[LatencyEventResult] = []
    for event_index, ev in enumerate(sorted_events):
        if not ev.active_before or not ev.drifted_keys:
            continue
        same_key_redrift = next(
            (
                later.t_d
                for later in sorted_events[event_index + 1 :]
                if ev.drifted_keys & later.drifted_keys
            ),
            None,
        )
        clip_t = min(ev.t_d + h_max, run_end)
        if same_key_redrift is not None:
            clip_t = min(clip_t, same_key_redrift - 1)
        duration = float(max(0, clip_t - ev.t_d))
        relevant = [
            log
            for log in logs
            if ev.t_d <= log.t <= clip_t
            and (log.subject, log.attribute) in ev.drifted_keys
        ]
        relevant.sort(key=lambda log: log.t)
        found: float | None = None
        observed_support = 0
        max_support = min(len(relevant), required)
        for start in range(0, len(relevant) - required + 1):
            window = relevant[start : start + required]
            rate = sum(1 for log in window if bad(log)) / len(window)
            if rate <= epsilon:
                # Duration is wall-clock time to the first observation in the
                # first qualifying consecutive-relevant-observation window.
                found = float(window[0].t - ev.t_d)
                observed_support = len(window)
                break
        if max_support < required:
            status = "unsupported"
            observed = False
            support = max_support
            result_duration = duration
        elif found is None:
            status = "right_censored"
            observed = False
            support = max_support
            result_duration = duration
        else:
            status = "observed"
            observed = True
            support = observed_support
            result_duration = found
        results.append(
            LatencyEventResult(
                event_index=event_index,
                t_d=ev.t_d,
                duration=result_duration,
                observed=observed,
                support=support,
                status=status,
                clip_t=clip_t,
            )
        )

    supported = [r for r in results if r.status != "unsupported"]
    observed = [r for r in supported if r.observed]
    analysis_horizon = (
        min(float(h_max), max(r.duration for r in supported))
        if supported
        else None
    )
    rmst = (
        kaplan_meier_rmst(
            [r.duration for r in supported],
            [r.observed for r in supported],
            analysis_horizon,
        )
        if analysis_horizon is not None
        else None
    )
    return {
        "criterion": criterion,
        "window": required,
        "nominal_window": w,
        "epsilon": epsilon,
        "h_max": h_max,
        "min_support": required,
        "analysis_horizon": analysis_horizon,
        "latency_rmst": rmst,
        "naive_supported_duration_mean": mean_or_none(
            [r.duration for r in supported]
        ),
        "observed_mean": mean_or_none([r.duration for r in observed]),
        "supported_count": len(supported),
        "observed_count": len(observed),
        "right_censored_count": sum(
            r.status == "right_censored" for r in results
        ),
        "unsupported_count": sum(r.status == "unsupported" for r in results),
        "events": [r.as_dict() for r in results],
    }


def _compute_adaptation_latency_v1(
    logs: list[TimestepLog],
    drift_events: list[DriftEventScore],
    w: int = 5,
    epsilon: float = 0.05,
    h_max: int = 50,
    *,
    criterion: str = "stale",
) -> tuple[float | None, int, int]:
    """Frozen v0.5 estimator retained only for action_space_version=1."""
    def bad(log: TimestepLog) -> bool:
        return log.stale_action if criterion == "stale" else not log.correct

    latencies: list[float] = []
    censored = 0
    for ev in drift_events:
        if not ev.active_before or not ev.drifted_keys:
            continue
        relevant = [
            log
            for log in logs
            if ev.t_d <= log.t <= ev.t_d + h_max
            and (log.subject, log.attribute) in ev.drifted_keys
        ]
        if not relevant:
            continue
        found = None
        for delta in range(h_max + 1):
            window = [
                log
                for log in relevant
                if ev.t_d + delta <= log.t < ev.t_d + delta + w
            ]
            if not window:
                continue
            if sum(bad(log) for log in window) / len(window) <= epsilon:
                found = float(delta)
                break
        if found is None:
            latencies.append(float(h_max))
            censored += 1
        else:
            latencies.append(found)
    return mean_or_none(latencies), censored, len(latencies)


def compute_forget_prf(
    drift_events: list[DriftEventScore],
    forgotten_by_t: dict[int, list[str]],
    horizon: int = 20,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compatibility tuple; F1 is the v0.6 macro mean of event-level F1."""
    metrics = compute_forget_metrics(drift_events, forgotten_by_t, horizon)
    return (
        metrics["forget_precision"],
        metrics["forget_recall"],
        metrics["forget_f1"],
        metrics["over_forget"],
    )


def compute_forget_metrics(
    drift_events: list[DriftEventScore],
    forgotten_by_t: dict[int, list[str]],
    horizon: int = 20,
) -> dict:
    """Compute labeled event PRF, micro PRF, over-forget, and sibling retention."""
    precs: list[float] = []
    recs: list[float] = []
    event_f1s: list[float] = []
    overs: list[float] = []
    event_rows: list[dict] = []
    micro_tp = micro_fp = micro_fn = 0
    sibling_candidates = sibling_deleted = 0
    sorted_events = sorted(drift_events, key=lambda e: e.t_d)
    for i, ev in enumerate(sorted_events):
        if not ev.active_before:
            continue
        newly_obs = ev.newly_obsolete_ids
        valid_ids = ev.valid_ids_at_td
        if not newly_obs:
            continue

        t_rec_end = ev.t_d + horizon
        t_prec_end = t_rec_end
        # Clip before the next event that labels something obsolete. Events that
        # obsolete nothing (e.g. `api_additive`) cannot pollute this event's
        # false positives, so clipping at them would discard valid evidence.
        next_labeling = next(
            (e.t_d for e in sorted_events[i + 1 :] if e.newly_obsolete_ids),
            None,
        )
        if next_labeling is not None:
            t_prec_end = min(t_prec_end, next_labeling - 1)

        forgotten_rec: set[str] = set()
        for t in range(ev.t_d, t_rec_end + 1):
            forgotten_rec.update(forgotten_by_t.get(t, []))
        forgotten_rec &= ev.active_before

        forgotten_prec: set[str] = set()
        for t in range(ev.t_d, t_prec_end + 1):
            forgotten_prec.update(forgotten_by_t.get(t, []))
        forgotten_prec &= ev.active_before

        # Exclude IDs that became newly obsolete at a *later* drift before the
        # forget time — those forgets are credited to the later event for Prec.
        later_obs: set[str] = set()
        for j in range(i + 1, len(sorted_events)):
            if sorted_events[j].t_d > t_rec_end:
                break
            later_obs |= sorted_events[j].newly_obsolete_ids

        rec = len(forgotten_rec & newly_obs) / len(newly_obs)
        recs.append(rec)

        # Precision: forgets in clipped window that are not solely later-drift O.
        # Restricted to records this event labeled (SPEC §5.4: unlabeled records
        # are excluded from P/R, so a policy cannot be punished for evicting
        # them, nor game the metric by emitting them). This also drops records
        # left obsolete by an *earlier* drift, which belong to that event.
        labeled = newly_obs | valid_ids
        prec_candidates = (forgotten_prec & labeled) - (later_obs - newly_obs)
        if not prec_candidates:
            prec = None
        else:
            prec = len(prec_candidates & newly_obs) / len(prec_candidates)
            precs.append(prec)

        tp = len(forgotten_rec & newly_obs)
        fp = len(prec_candidates & valid_ids)
        fn = len(newly_obs - forgotten_rec)
        micro_tp += tp
        micro_fp += fp
        micro_fn += fn
        event_f1 = (
            0.0
            if prec is None or (prec + rec) == 0
            else 2 * prec * rec / (prec + rec)
        )
        event_f1s.append(event_f1)

        if valid_ids:
            overs.append(len(forgotten_prec & valid_ids) / len(valid_ids))
        else:
            overs.append(0.0)

        sibling_candidates += len(ev.valid_sibling_ids)
        deleted_siblings = len(forgotten_prec & ev.valid_sibling_ids)
        sibling_deleted += deleted_siblings
        event_rows.append({
            "t_d": ev.t_d,
            "precision": prec,
            "recall": rec,
            "f1": event_f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "valid_sibling_candidates": len(ev.valid_sibling_ids),
            "valid_sibling_deleted": deleted_siblings,
        })

    prec_m = mean_or_none(precs)
    rec_m = mean_or_none(recs)
    if prec_m is None or rec_m is None or (prec_m + rec_m) == 0:
        legacy_f1 = None
    else:
        legacy_f1 = 2 * prec_m * rec_m / (prec_m + rec_m)
    micro_precision = (
        micro_tp / (micro_tp + micro_fp) if micro_tp + micro_fp else None
    )
    micro_recall = (
        micro_tp / (micro_tp + micro_fn) if micro_tp + micro_fn else None
    )
    micro_f1 = (
        2 * micro_tp / (2 * micro_tp + micro_fp + micro_fn)
        if micro_tp + micro_fp + micro_fn
        else None
    )
    return {
        "forget_precision": prec_m,
        "forget_recall": rec_m,
        "forget_f1": mean_or_none(event_f1s),
        "forget_f1_legacy": legacy_f1,
        "forget_micro_precision": micro_precision,
        "forget_micro_recall": micro_recall,
        "forget_micro_f1": micro_f1,
        "forget_micro_tp": micro_tp,
        "forget_micro_fp": micro_fp,
        "forget_micro_fn": micro_fn,
        "over_forget": mean_or_none(overs),
        "valid_sibling_retention": (
            1.0 - sibling_deleted / sibling_candidates
            if sibling_candidates
            else None
        ),
        "valid_sibling_candidate_count": sibling_candidates,
        "valid_sibling_deleted_count": sibling_deleted,
        "forget_events": event_rows,
    }


def compute_action_metrics(
    logs: list[TimestepLog],
    forget_metrics: dict,
) -> dict[str, float | int | None]:
    """Aggregate actual projected deletion actions, collateral, and cost."""
    action_count = sum(log.forget_action_count for log in logs)
    collateral_count = sum(len(log.collateral_ids) for log in logs)
    deletion_cost = sum(
        len(execution.actions) * execution.configured_action_cost
        for log in logs
        for execution in log.forget_executions
    )
    true_forgets = int(forget_metrics["forget_micro_tp"])
    return {
        "deletion_action_count": action_count,
        "deletion_cost_total": deletion_cost,
        "action_over_forget": (
            action_count / true_forgets if true_forgets else None
        ),
        "collateral_records_per_action": (
            collateral_count / action_count if action_count else None
        ),
        "collateral_record_count": collateral_count,
        "valid_collateral_record_count": sum(
            len(log.valid_collateral_ids) for log in logs
        ),
        "unlabeled_collateral_record_count": sum(
            len(log.unlabeled_collateral_ids) for log in logs
        ),
    }


def summarize_run(
    logs: list[TimestepLog],
    obsolete_by_t: dict[int, set[str]],
    forgotten_by_t: dict[int, list[str]],
    drift_events: list[DriftEventScore],
    k: int = 5,
    forget_horizon: int = 20,
    latency_min_support: int | None = None,
    action_space_version: int = 1,
) -> RunMetrics:
    drift_times = [ev.t_d for ev in drift_events]
    first_drift = min(drift_times) if drift_times else None
    forget_metrics = compute_forget_metrics(
        drift_events, forgotten_by_t, horizon=forget_horizon
    )
    stale_latency = compute_latency_details(
        logs,
        drift_events,
        criterion="stale",
        min_support=latency_min_support,
    )
    correct_latency = compute_latency_details(
        logs,
        drift_events,
        criterion="incorrect",
        min_support=latency_min_support,
    )
    retention = compute_retention(logs)
    stale_metrics = compute_stale_action_metrics(logs, drift_events)
    stale_action = float(stale_metrics["stale_action_rate_per_step"])
    incorrect = compute_incorrect_action_rate(logs, first_drift)
    abstain = compute_abstain_rate(logs, first_drift)
    if action_space_version == 1:
        lat, censored, eligible = _compute_adaptation_latency_v1(
            logs, drift_events, criterion="stale"
        )
        lat_c, censored_c, eligible_c = _compute_adaptation_latency_v1(
            logs, drift_events, criterion="incorrect"
        )
        selected_f1 = forget_metrics["forget_f1_legacy"]
        extras = {
            "fama": fama_score(retention, stale_action),
            "forget_horizon": forget_horizon,
            "incorrect_action_rate": incorrect,
            "abstain_rate": abstain,
            "mean_correct_latency": lat_c,
            "censored_correct_latency_count": censored_c,
            "latency_events_eligible": eligible,
            "latency_events_eligible_correct": eligible_c,
            "latency_events_total": len(
                [ev for ev in drift_events if ev.active_before and ev.drifted_keys]
            ),
            **_metrics_by_change_kind(
                logs, forgotten_by_t, drift_events, forget_horizon
            ),
        }
    else:
        lat = stale_latency["latency_rmst"]
        censored = stale_latency["right_censored_count"]
        selected_f1 = forget_metrics["forget_f1"]
        extras = {
            "fama": fama_score(
                retention, float(stale_metrics["stale_action_rate_drifted"])
            ),
            "metric_semantics_version": 2,
            "action_space_version": action_space_version,
            "paper_stale_action_rate": stale_metrics["stale_action_rate_drifted"],
            "forget_horizon": forget_horizon,
            "incorrect_action_rate": incorrect,
            "abstain_rate": abstain,
            "mean_correct_latency": correct_latency["latency_rmst"],
            "latency_rmst": stale_latency["latency_rmst"],
            "correct_latency_rmst": correct_latency["latency_rmst"],
            "latency_analysis_horizon": stale_latency["analysis_horizon"],
            "correct_latency_analysis_horizon": correct_latency["analysis_horizon"],
            "naive_mean_adaptation_latency": stale_latency[
                "naive_supported_duration_mean"
            ],
            "naive_mean_correct_latency": correct_latency[
                "naive_supported_duration_mean"
            ],
            "observed_mean_adaptation_latency": stale_latency["observed_mean"],
            "observed_mean_correct_latency": correct_latency["observed_mean"],
            "censored_correct_latency_count": correct_latency["right_censored_count"],
            "unsupported_latency_count": stale_latency["unsupported_count"],
            "unsupported_correct_latency_count": correct_latency["unsupported_count"],
            "observed_latency_count": stale_latency["observed_count"],
            "observed_correct_latency_count": correct_latency["observed_count"],
            "latency_events_eligible": stale_latency["supported_count"],
            "latency_events_eligible_correct": correct_latency["supported_count"],
            "latency_events_total": len(
                [ev for ev in drift_events if ev.active_before and ev.drifted_keys]
            ),
            "latency_min_support": stale_latency["min_support"],
            "latency_events": stale_latency["events"],
            "correct_latency_events": correct_latency["events"],
            **stale_metrics,
            **forget_metrics,
            **compute_action_metrics(logs, forget_metrics),
            **_metrics_by_change_kind(
                logs,
                forgotten_by_t,
                drift_events,
                forget_horizon,
                latency_min_support,
            ),
        }
    return RunMetrics(
        stale_at_k=compute_stale_at_k(logs, obsolete_by_t, first_drift, k=k),
        stale_action_rate=stale_action,
        retention=retention,
        mean_adaptation_latency=lat,
        censored_latency_count=censored,
        forget_precision=forget_metrics["forget_precision"],
        forget_recall=forget_metrics["forget_recall"],
        forget_f1=selected_f1,
        over_forget=forget_metrics["over_forget"],
        n_steps=len(logs),
        n_drifts=len(drift_times),
        extras=extras,
    )


def _metrics_by_change_kind(
    logs: list[TimestepLog],
    forgotten_by_t: dict[int, list[str]],
    drift_events: list[DriftEventScore],
    forget_horizon: int,
    latency_min_support: int | None = None,
) -> dict:
    """Split latency / forget F1 by ApiChange kind when tagged (Phase 2)."""
    kinds = sorted({k for ev in drift_events for k in ev.change_kinds})
    if not kinds:
        return {}
    out: dict = {}
    for kind in kinds:
        subset = [ev for ev in drift_events if kind in ev.change_kinds]
        if not subset:
            continue
        lat_s, cen_s, elig_s = compute_adaptation_latency(
            logs, subset, criterion="stale", min_support=latency_min_support
        )
        lat_c, cen_c, elig_c = compute_adaptation_latency(
            logs, subset, criterion="incorrect", min_support=latency_min_support
        )
        details_s = compute_latency_details(
            logs, subset, criterion="stale", min_support=latency_min_support
        )
        details_c = compute_latency_details(
            logs, subset, criterion="incorrect", min_support=latency_min_support
        )
        fm = compute_forget_metrics(subset, forgotten_by_t, horizon=forget_horizon)
        out[kind] = {
            "n_drifts": len(subset),
            "mean_adaptation_latency": lat_s,
            "latency_rmst": details_s["latency_rmst"],
            "latency_analysis_horizon": details_s["analysis_horizon"],
            "naive_mean_adaptation_latency": details_s[
                "naive_supported_duration_mean"
            ],
            "censored_latency_count": cen_s,
            "mean_correct_latency": lat_c,
            "correct_latency_rmst": details_c["latency_rmst"],
            "correct_latency_analysis_horizon": details_c["analysis_horizon"],
            "naive_mean_correct_latency": details_c[
                "naive_supported_duration_mean"
            ],
            "censored_correct_latency_count": cen_c,
            "latency_events_eligible": elig_s,
            "latency_events_eligible_correct": elig_c,
            "forget_f1": fm["forget_f1"],
            "forget_f1_legacy": fm["forget_f1_legacy"],
        }
    return {"by_change_kind": out}


def fama_score(
    retention: float | None,
    stale_action_rate: float,
    lam: float = 1.0,
) -> float | None:
    """Memora-style bridge metric (SPEC §6.5); secondary / non-ranking."""
    if retention is None:
        return None
    return max(0.0, retention - lam * stale_action_rate)


def _action_is_abstain(log: TimestepLog) -> bool:
    a = log.action
    if a is None:
        return True
    return a.tool_name is None and a.value is None


def compute_recovery_curve(
    logs: list[TimestepLog],
    drift_events: list[DriftEventScore],
    h_max: int = 40,
) -> dict[str, list[float | int | None]]:
    """Mean stale / abstain on drifted-key queries at lag Δ after each drift.

    Stale curve first-hitting time is adaptation latency (SPEC §6.3).
    Abstain is the companion: oracle can sit at stale=0 while still missing.
    """
    from collections import defaultdict

    stale_b: dict[int, list[float]] = defaultdict(list)
    abstain_b: dict[int, list[float]] = defaultdict(list)
    incorrect_b: dict[int, list[float]] = defaultdict(list)
    sorted_events = sorted(drift_events, key=lambda ev: ev.t_d)
    run_end = max((log.t for log in logs), default=-1)
    for i, ev in enumerate(sorted_events):
        if not ev.active_before or not ev.drifted_keys:
            continue
        next_redrift = next(
            (
                later.t_d
                for later in sorted_events[i + 1 :]
                if ev.drifted_keys & later.drifted_keys
            ),
            None,
        )
        clip_t = min(ev.t_d + h_max, run_end)
        if next_redrift is not None:
            clip_t = min(clip_t, next_redrift - 1)
        for log in logs:
            delta = log.t - ev.t_d
            if delta < 0 or log.t > clip_t:
                continue
            if (log.subject, log.attribute) not in ev.drifted_keys:
                continue
            stale_b[delta].append(1.0 if log.stale_action else 0.0)
            abstain_b[delta].append(1.0 if _action_is_abstain(log) else 0.0)
            incorrect_b[delta].append(0.0 if log.correct else 1.0)
    stale_means: list[float | None] = []
    abstain_means: list[float | None] = []
    incorrect_means: list[float | None] = []
    ns: list[int] = []
    for d in range(h_max + 1):
        xs = stale_b.get(d, [])
        ns.append(len(xs))
        stale_means.append(sum(xs) / len(xs) if xs else None)
        ys = abstain_b.get(d, [])
        abstain_means.append(sum(ys) / len(ys) if ys else None)
        zs = incorrect_b.get(d, [])
        incorrect_means.append(sum(zs) / len(zs) if zs else None)
    return {
        "h_max": h_max,
        "stale_mean": stale_means,
        "abstain_mean": abstain_means,
        "incorrect_mean": incorrect_means,
        "correct_mean": [
            None if value is None else 1.0 - value for value in incorrect_means
        ],
        "n": ns,
    }
