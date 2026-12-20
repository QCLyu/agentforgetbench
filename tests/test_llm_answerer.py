"""Tests for the LLM decoder (scripted client; no network)."""

from __future__ import annotations

import re

from agentforgetbench.harness.llm import (
    LLMAnswerer,
    ScriptedClient,
    parse_api_call,
    parse_fact_answer,
)
from agentforgetbench.harness.runner import run_factual_eval


def test_parse_fact_answer():
    assert parse_fact_answer("ANSWER: City_9") == "City_9"
    assert parse_fact_answer("ANSWER: ABSTAIN") is None
    assert parse_fact_answer("noise") is None
    assert parse_fact_answer("<think>ignore me</think>\nANSWER: City_9") == "City_9"


def test_parse_api_call():
    tool, ver, params = parse_api_call("TOOL: search\nVERSION: 3\nPARAMS: {\"q\": \"x\"}")
    assert tool == "search"
    assert ver == 3
    assert params == {"q": "x"}
    assert parse_api_call("ABSTAIN") == (None, None, None)


def _echo_asked_value(prompt: str) -> str:
    q = re.search(r"Question: What is the (\S+) of (\S+)\?", prompt)
    if not q:
        return "ANSWER: ABSTAIN"
    attr, subj = q.group(1), q.group(2)
    hits = re.findall(
        rf"The {re.escape(attr)} of {re.escape(subj)} is ([A-Za-z0-9_]+)\.",
        prompt,
    )
    if not hits:
        return "ANSWER: ABSTAIN"
    return f"ANSWER: {hits[-1]}"


def test_llm_answerer_on_tiny_factual():
    client = ScriptedClient(_echo_asked_value)
    row = run_factual_eval(
        seed=0,
        policy_name="oracle",
        n_entities=20,
        n_attributes=2,
        T=80,
        drift_rate=0.08,
        capacity=64,
        relearn_delay=1,
        answerer="llm",
        llm_client=client,
    )
    assert row["answerer"] == "llm"
    assert row["metrics"]["stale_action_rate"] == 0.0
    assert row["metrics"]["retention"] == 1.0
