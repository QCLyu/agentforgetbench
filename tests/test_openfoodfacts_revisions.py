from __future__ import annotations

from agentforgetbench.adapters.openfoodfacts_revisions import (
    CrawledProduct,
    PanelValue,
    RevisionEvent,
    build_revision_trace,
    editor_class,
    magnitude,
)
from agentforgetbench.harness.openfoodfacts_runner import run_catalog_trace

DAY = 86400
T0 = 1775001600  # 2026-04-01
T1 = T0 + 199 * DAY
OWNER = "org-acme"


def _panel(**values: float) -> dict[str, PanelValue]:
    return {
        name.replace("_", "-"): PanelValue(value=value, declared=value, unit="g")
        for name, value in values.items()
    }


A0 = dict(fat=12.0, sugars=20.0, salt=0.5, proteins=5.0, fiber=3.0, carbohydrates=60.0)
B0 = dict(fat=4.0, saturated_fat=1.0, sugars=2.0, proteins=9.0, fiber=11.0)


def _event(rev: int, t: int, editor: str, before: dict, after: dict) -> RevisionEvent:
    return RevisionEvent(rev=rev, t=t, editor=editor, panel_before=_panel(**before), panel_after=_panel(**after))


def _products() -> list[CrawledProduct]:
    a1 = dict(A0, sugars=18.0)
    a2 = {k: v for k, v in dict(a1, salt=0.6).items() if k != "fiber"}
    a3 = dict(a2, proteins=6.0)
    b1 = dict(B0, fat=4.5)
    a = CrawledProduct(
        code="111", name="Oat biscuits", brand="Acme", owner=OWNER, r0=10, r1=14,
        baseline=_panel(**A0),
        events=[
            _event(11, T0 + 10 * DAY, OWNER, A0, a1),
            _event(12, T0 + 20 * DAY, "someone", a1, a2),
            _event(14, T1 - 3 * DAY, OWNER, a2, a3),
        ],
    )
    b = CrawledProduct(
        code="222", name="Rye crackers", brand="Acme", owner=OWNER, r0=3, r1=4,
        baseline=_panel(**B0),
        events=[_event(4, T0 + 21 * DAY, "new-nutrition-bot", B0, b1)],
    )
    return [a, b]


def _trace():
    return build_revision_trace(OWNER, _products(), t0="2026-04-01", t1_ts=T1, seed="test-seed")


def _fields(trace, ids):
    records = {r.record_id: r for r in trace.records}
    return {(records[i].code, records[i].field) for i in ids}


def test_editor_classes():
    assert editor_class(OWNER, OWNER) == "producer"
    assert editor_class("new-nutrition-bot", OWNER) == "bot"
    assert editor_class("openfoodfacts-contributors", OWNER) == "unknown"
    assert editor_class(None, OWNER) == "unknown"
    assert editor_class("kiliweb", OWNER) == "other"


def test_every_value_change_is_a_case_with_its_arm_and_exclusion():
    cases = {c.query_field + "@" + c.code: c for c in _trace().cases}
    sugars = cases["nutrient:sugars@111"]
    assert (sugars.arm, sugars.included, sugars.unit_size) == ("producer", True, 6)
    assert sugars.current_answer == "18" and sugars.old_answers == ["20"]
    salt = cases["nutrient:salt@111"]
    assert (salt.arm, salt.included) == ("other", True)
    assert cases["nutrient:fat@222"].exclusion == "editor_bot"
    assert cases["nutrient:proteins@111"].exclusion == "unstable"


def test_siblings_exclude_later_touched_and_removed_fields():
    trace = _trace()
    cases = {c.query_field: c for c in trace.cases if c.code == "111"}
    sugars = cases["nutrient:sugars"]
    # salt is corrected later, fiber is removed later, proteins change later.
    assert _fields(trace, sugars.valid_sibling_record_ids) == {
        ("111", "nutrient:fat"), ("111", "nutrient:carbohydrates"),
    }
    assert sugars.alignment == "partial"
    assert ("222", "nutrient:fat") not in _fields(trace, sugars.bystander_record_ids)
    assert len(sugars.bystander_record_ids) == 4
    salt = cases["nutrient:salt"]
    assert _fields(trace, salt.not_world_changed_record_ids) == {("111", "nutrient:fiber")}


def test_reverting_to_an_earlier_value_is_excluded():
    a = _products()[0]
    back = dict(A0)
    a.events = [
        _event(11, T0 + 10 * DAY, OWNER, A0, dict(A0, sugars=18.0)),
        _event(12, T0 + 40 * DAY, OWNER, dict(A0, sugars=18.0), back),
    ]
    trace = build_revision_trace(OWNER, [a], t0="2026-04-01", t1_ts=T1, seed="s")
    by_rev = {c.step: c for c in trace.cases}
    assert by_rev[1].included and by_rev[2].exclusion == "revert"


def test_magnitude_reports_declared_steps():
    m = magnitude(PanelValue(value=19.0, declared="19", unit="g"), PanelValue(value=18.0, declared="18", unit="g"))
    assert m["declared_steps"] == 1.0 and round(m["relative"], 4) == round(1 / 19, 4)


def test_runner_scores_atom_and_episode_and_not_world_changed():
    trace = _trace()
    names = {"111": "Oat biscuits", "222": "Rye crackers"}
    atom = {r["query_field"]: r for r in run_catalog_trace(trace, grain="atom", names=names)["rows"]}
    episode = {r["query_field"]: r for r in run_catalog_trace(trace, grain="episode", names=names)["rows"]}
    assert atom["nutrient:sugars"]["target_removed"] and atom["nutrient:sugars"]["valid_sibling_retention"] == 1.0
    assert atom["nutrient:salt"]["not_world_changed_retention"] == 1.0
    assert episode["nutrient:sugars"]["valid_sibling_retention"] == 0.0
    assert episode["nutrient:sugars"]["bystander_retention"] == 1.0


def test_decoder_requests_only_for_included_cases():
    trace = _trace()
    ids = {c.case_id for c in trace.cases}
    out = run_catalog_trace(trace, grain="atom", names={"111": "x", "222": "y"}, decoder_case_ids=ids)
    asked = {r["case_id"] for r in out["decoder_requests"]}
    assert asked == {c.case_id for c in trace.cases if c.included}
    assert all(r["arm"] in ("producer", "other") for r in out["decoder_requests"])
