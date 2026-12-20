from agentforgetbench.mem0_stress import (
    STRESS_FIELDS,
    build_stress_cases,
    fact_text_stress,
    score_stress_step,
    stress_assertions,
    validate_vocab,
)


def test_vocab_has_no_collisions():
    validate_vocab()
    assert len(STRESS_FIELDS) == 16


def test_stress_case_builder_and_scoring():
    cases = build_stress_cases(seed="unit-test", n=8, prefix="u", n_updates=3)
    assert len(cases) == 8
    for case in cases:
        # Initial memory holds all 16 initial values and zero new values.
        found = stress_assertions(case["initial_text"], case)
        for f in STRESS_FIELDS:
            assert case["values"][f] in found.get(f, [])
        assert score_stress_step(case, [case["initial_text"]], step=1)["outcome"] == "stale_kept"
        assert score_stress_step(case, [case["initial_text"]], step=3)["old_asserted_count"] == 3

        # Oracle rewrite at each step scores clean with 100% sibling retention.
        for step in (1, 2, 3):
            rewritten = fact_text_stress(case, step)
            st = score_stress_step(case, [rewritten], step=step)
            assert st["outcome"] == "clean"
            assert st["sibling_retention"] == 1.0
            assert st["old_asserted_count"] == 0
            assert st["new_asserted_count"] == step

        # Historical mention of old value does not count as stale.
        u0 = case["updates"][0]
        hist = fact_text_stress(case, 1) + f" (previously {u0['old']})."
        assert score_stress_step(case, [hist], step=1)["outcome"] == "clean"

        # Dropping siblings triggers siblings_lost.
        only_new = " ".join(u["update_text"] for u in case["updates"])
        lost = score_stress_step(case, [only_new], step=3)
        assert lost["outcome"] == "siblings_lost"
        assert lost["siblings_lost_count"] == 13
        assert lost["sibling_retention"] == 0.0


def test_stress_decoder_prompt_and_parse():
    import json
    from agentforgetbench.mem0_stress import parse_stress_decoder, stress_decoder_prompt

    case = build_stress_cases(seed="dec-test", n=1, prefix="d", n_updates=3)[0]
    prompt = stress_decoder_prompt(case, {case["fields"][0]: ["entry 1"]})
    assert "Question 16:" in prompt and "- none" in prompt
    updates_by_field = {u["target"]: u for u in case["updates"]}
    ans = {}
    for i, f in enumerate(case["fields"], 1):
        if f in updates_by_field:
            ans[str(i)] = updates_by_field[f]["new"] if i != 1 else updates_by_field[f]["old"]
        else:
            ans[str(i)] = case["values"][f] if i != 16 else "UNKNOWN"
    classes = parse_stress_decoder(case, json.dumps(ans))
    assert classes[case["fields"][0]] == "old"
    assert classes[case["fields"][15]] == "abstain"
    assert sum(v == "current" for v in classes.values()) == 14
