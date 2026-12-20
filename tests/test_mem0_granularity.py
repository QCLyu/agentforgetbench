from pathlib import Path

from agentforgetbench.mem0_granularity import (
    PANEL,
    build_off_cases,
    build_synthetic_cases,
    decoder_prompt,
    fact_text,
    mixed_holder,
    off_assertions,
    parse_decoder,
    score_state,
    synthetic_assertions,
    update_prompt,
)

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "benchmarks" / "openfoodfacts" / "revision-events-v1.jsonl"


def _off_case():
    return {
        "case_id": "c", "source": "off", "cluster": "o", "subject": "p",
        "fields": list(PANEL),
        "values": {"fat": "32", "saturated-fat": "4.9", "carbohydrates": "0.5", "sugars": "0.5",
                   "fiber": "0", "proteins": "19", "salt": "1"},
        "target": "saturated-fat", "old": "4.9", "new": "5",
        "initial_text": "I'm keeping notes on the product with barcode 316. Its nutrition label per 100 g lists: "
                        "fat 32 g, saturated fat 4.9 g, carbohydrates 0.5 g, sugars 0.5 g, fiber 0 g, protein 19 g, salt 1 g.",
        "update_text": "", "questions": {f: f"q {f}" for f in PANEL},
    }


def _syn_case():
    return build_synthetic_cases(seed="t", n=2, prefix="t")[1]


def test_off_assertions_assign_fields_and_skip_history():
    found = off_assertions(_off_case()["initial_text"])
    assert found["fat"] == ["32"] and found["saturated-fat"] == ["4.9"]
    assert found["proteins"] == ["19"] and found["salt"] == ["1"]
    moved = off_assertions("Saturated fat changed from 4.9 g to 5 g per 100 g")
    assert moved["saturated-fat"] == ["5"]
    assert off_assertions("Saturated fat is 5 g (previously 4.9 g)")["saturated-fat"] == ["5"]


def test_score_state_outcomes():
    case = _off_case()
    bundle = case["initial_text"]
    assert score_state(case, [bundle])["outcome"] == "stale_kept"
    rewritten = fact_text(case, {"saturated-fat": "5"})
    assert "saturated fat 5 g" in rewritten
    clean = score_state(case, [rewritten])
    assert clean["outcome"] == "clean" and clean["sibling_retention"] == 1.0
    lost = score_state(case, ["Saturated fat is 5 g per 100 g"])
    assert lost["outcome"] == "siblings_lost" and lost["wrong_unit"]
    assert mixed_holder(case, [bundle]) is True


def test_synthetic_scoring():
    case = _syn_case()
    old, new, f = case["old"], case["new"], case["target"]
    assert old in synthetic_assertions(case["initial_text"], case)[f]
    moved = f"Changed from {old} to {new}"
    found = synthetic_assertions(moved, case)
    assert found.get(f) == [new]
    state = score_state(case, [fact_text(case, {f: new})])
    assert state["outcome"] == "clean"


def test_prompts_and_decoder():
    assert update_prompt("default", "BASE") is None
    assert update_prompt("fact_level", "BASE").startswith("BASE")
    case = _off_case()
    prompt = decoder_prompt(case, {"fat": ["fat 32 g"]})
    assert "Question 7" in prompt and "- none" in prompt
    classes = parse_decoder(case, '{"1": "32", "2": "4.9", "3": "UNKNOWN", "4": "0.5", "5": "0", "6": "19", "7": "2"}')
    assert classes["saturated-fat"] == "old" and classes["fat"] == "current"
    assert classes["carbohydrates"] == "abstain" and classes["salt"] == "other"


def test_off_case_builder_is_deterministic():
    eval_a, dev_a = build_off_cases(EVENTS, seed="s", n_dev=5)
    eval_b, dev_b = build_off_cases(EVENTS, seed="s", n_dev=5)
    assert [c["case_id"] for c in eval_a] == [c["case_id"] for c in eval_b]
    assert len(dev_a) == 5 and len(eval_a) + len(dev_a) == len({c["case_id"] for c in eval_a + dev_a})
    for case in eval_a:
        assert score_state(case, [case["initial_text"]])["outcome"] == "stale_kept"
        assert score_state(case, [fact_text(case, {case["target"]: case["new"]})])["outcome"] == "clean"
